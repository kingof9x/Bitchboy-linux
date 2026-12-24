//! Minimal QuickTime / ISO-BMFF demuxer.
//!
//! Only reads what playback needs from the first video track: the codec
//! fourcc, the frame size, the timing and the byte range of every sample.
//! Sample data is read on demand, so a multi-gigabyte clip costs only its
//! sample table in memory.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MovError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a QuickTime/MP4 file: {0}")]
    NotMov(&'static str),
    #[error("malformed atom `{0}`")]
    Malformed(&'static str),
    #[error("no video track")]
    NoVideoTrack,
}

/// One video sample (= one frame) inside the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sample {
    pub offset: u64,
    pub size: u32,
}

/// The first video track of a QuickTime file.
#[derive(Debug, Clone)]
pub struct VideoTrack {
    /// Sample description fourcc, e.g. `Hap1`, `HapY`, `DXD3`, `avc1`.
    pub fourcc: [u8; 4],
    pub width: u32,
    pub height: u32,
    /// Media timescale (ticks per second).
    pub timescale: u32,
    /// Duration of each sample in timescale ticks.
    pub durations: Vec<u32>,
    pub samples: Vec<Sample>,
}

impl VideoTrack {
    pub fn fourcc_str(&self) -> String {
        String::from_utf8_lossy(&self.fourcc).into_owned()
    }

    pub fn frame_count(&self) -> usize {
        self.samples.len()
    }

    /// Nominal frame rate (frames divided by duration).
    pub fn fps(&self) -> f64 {
        let total: u64 = self.durations.iter().map(|&d| d as u64).sum();
        if total == 0 || self.timescale == 0 {
            return 30.0;
        }
        self.samples.len() as f64 * self.timescale as f64 / total as f64
    }

    pub fn duration_secs(&self) -> f64 {
        let total: u64 = self.durations.iter().map(|&d| d as u64).sum();
        if self.timescale == 0 {
            0.0
        } else {
            total as f64 / self.timescale as f64
        }
    }
}

/// An open QuickTime file positioned for random-access sample reads.
pub struct MovFile {
    file: File,
    pub track: VideoTrack,
}

impl MovFile {
    pub fn open(path: &Path) -> Result<Self, MovError> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let moov =
            find_top_level(&mut file, len, *b"moov")?.ok_or(MovError::NotMov("no moov atom"))?;
        let track = parse_moov(&moov)?;
        Ok(Self { file, track })
    }

    /// Read sample `index` into `buf` (resized as needed).
    pub fn read_sample(&mut self, index: usize, buf: &mut Vec<u8>) -> Result<(), MovError> {
        let s = self.track.samples[index];
        buf.resize(s.size as usize, 0);
        self.file.seek(SeekFrom::Start(s.offset))?;
        self.file.read_exact(buf)?;
        Ok(())
    }
}

/// Scan top-level atoms for `want` and return its body.
fn find_top_level(file: &mut File, len: u64, want: [u8; 4]) -> Result<Option<Vec<u8>>, MovError> {
    let mut pos = 0u64;
    while pos + 8 <= len {
        file.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr[..8])?;
        let size32 = u32::from_be_bytes(hdr[0..4].try_into().unwrap()) as u64;
        let kind: [u8; 4] = hdr[4..8].try_into().unwrap();
        let (size, hdr_len) = match size32 {
            0 => (len - pos, 8),
            1 => {
                file.read_exact(&mut hdr[8..16])?;
                (u64::from_be_bytes(hdr[8..16].try_into().unwrap()), 16)
            }
            n => (n, 8),
        };
        if size < hdr_len || pos + size > len {
            if pos == 0 {
                return Err(MovError::NotMov("bad first atom"));
            }
            return Err(MovError::Malformed("top level"));
        }
        if kind == want {
            let mut body = vec![0u8; (size - hdr_len) as usize];
            file.read_exact(&mut body)?;
            return Ok(Some(body));
        }
        pos += size;
    }
    Ok(None)
}

/// Iterator over child atoms in a buffer: yields (fourcc, body).
struct Atoms<'a> {
    buf: &'a [u8],
}

impl<'a> Iterator for Atoms<'a> {
    type Item = Result<([u8; 4], &'a [u8]), MovError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.buf.len() < 8 {
            return None;
        }
        let size32 = u32::from_be_bytes(self.buf[0..4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = self.buf[4..8].try_into().unwrap();
        let (size, hdr) = match size32 {
            0 => (self.buf.len(), 8),
            1 => {
                if self.buf.len() < 16 {
                    return Some(Err(MovError::Malformed("largesize")));
                }
                (
                    u64::from_be_bytes(self.buf[8..16].try_into().unwrap()) as usize,
                    16,
                )
            }
            n => (n, 8),
        };
        if size < hdr || size > self.buf.len() {
            self.buf = &[];
            return Some(Err(MovError::Malformed("child atom")));
        }
        let body = &self.buf[hdr..size];
        self.buf = &self.buf[size..];
        Some(Ok((kind, body)))
    }
}

fn atoms(buf: &[u8]) -> Atoms<'_> {
    Atoms { buf }
}

fn child<'a>(buf: &'a [u8], want: &[u8; 4]) -> Result<Option<&'a [u8]>, MovError> {
    for a in atoms(buf) {
        let (k, b) = a?;
        if &k == want {
            return Ok(Some(b));
        }
    }
    Ok(None)
}

fn be32(b: &[u8], at: usize) -> Result<u32, MovError> {
    b.get(at..at + 4)
        .map(|s| u32::from_be_bytes(s.try_into().unwrap()))
        .ok_or(MovError::Malformed("short read"))
}

fn be64(b: &[u8], at: usize) -> Result<u64, MovError> {
    b.get(at..at + 8)
        .map(|s| u64::from_be_bytes(s.try_into().unwrap()))
        .ok_or(MovError::Malformed("short read"))
}

fn be16(b: &[u8], at: usize) -> Result<u16, MovError> {
    b.get(at..at + 2)
        .map(|s| u16::from_be_bytes(s.try_into().unwrap()))
        .ok_or(MovError::Malformed("short read"))
}

fn parse_moov(moov: &[u8]) -> Result<VideoTrack, MovError> {
    for a in atoms(moov) {
        let (k, trak) = a?;
        if &k != b"trak" {
            continue;
        }
        let Some(mdia) = child(trak, b"mdia")? else {
            continue;
        };
        let Some(hdlr) = child(mdia, b"hdlr")? else {
            continue;
        };
        // version/flags(4) + component type(4) + subtype(4)
        if hdlr.get(8..12) != Some(b"vide") {
            continue;
        }
        return parse_video_mdia(mdia);
    }
    Err(MovError::NoVideoTrack)
}

fn parse_video_mdia(mdia: &[u8]) -> Result<VideoTrack, MovError> {
    let mdhd = child(mdia, b"mdhd")?.ok_or(MovError::Malformed("mdhd"))?;
    let timescale = if mdhd.first() == Some(&1) {
        be32(mdhd, 20)?
    } else {
        be32(mdhd, 12)?
    };

    let minf = child(mdia, b"minf")?.ok_or(MovError::Malformed("minf"))?;
    let stbl = child(minf, b"stbl")?.ok_or(MovError::Malformed("stbl"))?;

    // stsd: version/flags(4), count(4), then first entry: size(4) fourcc(4)
    // reserved(6) dref(2) version(2) revision(2) vendor(4) tq(4) sq(4) width(2) height(2)
    let stsd = child(stbl, b"stsd")?.ok_or(MovError::Malformed("stsd"))?;
    let entry = stsd.get(8..).ok_or(MovError::Malformed("stsd"))?;
    let fourcc: [u8; 4] = entry
        .get(4..8)
        .ok_or(MovError::Malformed("stsd"))?
        .try_into()
        .unwrap();
    let width = be16(entry, 32)? as u32;
    let height = be16(entry, 34)? as u32;

    // stts: run-length sample durations
    let stts = child(stbl, b"stts")?.ok_or(MovError::Malformed("stts"))?;
    let n = be32(stts, 4)? as usize;
    let mut durations = Vec::new();
    for i in 0..n {
        let count = be32(stts, 8 + i * 8)?;
        let delta = be32(stts, 12 + i * 8)?;
        durations.extend(std::iter::repeat_n(delta, count as usize));
    }

    // stsz: sample sizes
    let stsz = child(stbl, b"stsz")?.ok_or(MovError::Malformed("stsz"))?;
    let fixed = be32(stsz, 4)?;
    let count = be32(stsz, 8)? as usize;
    let sizes: Vec<u32> = if fixed != 0 {
        vec![fixed; count]
    } else {
        (0..count)
            .map(|i| be32(stsz, 12 + i * 4))
            .collect::<Result<_, _>>()?
    };

    // stco / co64: chunk offsets
    let chunk_offsets: Vec<u64> = if let Some(stco) = child(stbl, b"stco")? {
        let n = be32(stco, 4)? as usize;
        (0..n)
            .map(|i| be32(stco, 8 + i * 4).map(u64::from))
            .collect::<Result<_, _>>()?
    } else if let Some(co64) = child(stbl, b"co64")? {
        let n = be32(co64, 4)? as usize;
        (0..n)
            .map(|i| be64(co64, 8 + i * 8))
            .collect::<Result<_, _>>()?
    } else {
        return Err(MovError::Malformed("stco"));
    };

    // stsc: (first_chunk, samples_per_chunk, desc_id) runs
    let stsc = child(stbl, b"stsc")?.ok_or(MovError::Malformed("stsc"))?;
    let n = be32(stsc, 4)? as usize;
    let mut runs = Vec::with_capacity(n);
    for i in 0..n {
        runs.push((
            be32(stsc, 8 + i * 12)? as usize,
            be32(stsc, 12 + i * 12)? as usize,
        ));
    }

    let mut samples = Vec::with_capacity(count);
    let mut si = 0usize;
    for (ri, &(first, per_chunk)) in runs.iter().enumerate() {
        let last = runs
            .get(ri + 1)
            .map(|r| r.0)
            .unwrap_or(chunk_offsets.len() + 1);
        for chunk in first..last {
            let Some(&base) = chunk_offsets.get(chunk.wrapping_sub(1)) else {
                return Err(MovError::Malformed("stsc chunk index"));
            };
            let mut off = base;
            for _ in 0..per_chunk {
                let Some(&size) = sizes.get(si) else { break };
                samples.push(Sample { offset: off, size });
                off += size as u64;
                si += 1;
            }
        }
    }
    if samples.len() != count {
        return Err(MovError::Malformed("sample table mismatch"));
    }
    durations.resize(count, durations.last().copied().unwrap_or(1));

    Ok(VideoTrack {
        fourcc,
        width,
        height,
        timescale,
        durations,
        samples,
    })
}
