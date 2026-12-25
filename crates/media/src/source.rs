//! Clip sources: HAP and DXV read natively, everything else through ffmpeg.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};

use crate::dxv;
use crate::frame::{Frame, TexFormat, TexturePlane};
use crate::hap;
use crate::mov::MovFile;

/// What we know about a clip before playing it.
#[derive(Debug, Clone)]
pub struct ClipInfo {
    pub path: PathBuf,
    /// Codec name for people, e.g. "HAP Q" or "dxv".
    pub codec: String,
    /// Container fourcc or ffmpeg codec tag.
    pub fourcc: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frame_count: usize,
    /// True when frames go to the GPU still compressed (HAP, native DXV).
    pub gpu_native: bool,
}

impl ClipInfo {
    pub fn duration_secs(&self) -> f64 {
        if self.fps > 0.0 {
            self.frame_count as f64 / self.fps
        } else {
            0.0
        }
    }
}

/// A clip that can produce any frame by index.
pub trait VideoSource: Send {
    fn info(&self) -> &ClipInfo;
    /// Decode frame `index` (0-based, less than `frame_count`).
    fn decode(&mut self, index: usize) -> Result<Frame>;
    /// Cheap random access (true for HAP, false for streamed ffmpeg decode).
    fn random_access(&self) -> bool;
}

/// Open a clip with the best available decoder.
pub fn open_clip(path: &Path) -> Result<Box<dyn VideoSource>> {
    if let Ok(mov) = MovFile::open(path)
        && hap::is_hap_fourcc(&mov.track.fourcc)
    {
        return Ok(Box::new(HapSource::new(path, mov)?));
    }
    if let Ok(mov) = MovFile::open(path)
        && dxv::is_dxv_fourcc(&mov.track.fourcc)
        && !dxv::forced_to_ffmpeg()
    {
        match dxv::DxvSource::new(path, mov) {
            Ok(s) => return Ok(Box::new(s)),
            Err(e) => log::warn!("{}: {e:#}; using ffmpeg instead", path.display()),
        }
    }
    Ok(Box::new(FfmpegSource::open(path)?))
}

/// Probe a clip without starting a decoder.
pub fn probe_clip(path: &Path) -> Result<ClipInfo> {
    if let Ok(mov) = MovFile::open(path)
        && hap::is_hap_fourcc(&mov.track.fourcc)
    {
        return Ok(hap_info(path, &mov));
    }
    if let Ok(mut mov) = MovFile::open(path)
        && dxv::is_dxv_fourcc(&mov.track.fourcc)
        && !dxv::forced_to_ffmpeg()
        && let Ok(info) = dxv::dxv_info(path, &mut mov)
    {
        return Ok(info);
    }
    ffprobe(path)
}

fn hap_info(path: &Path, mov: &MovFile) -> ClipInfo {
    let t = &mov.track;
    ClipInfo {
        path: path.to_path_buf(),
        codec: hap::hap_variant_name(&t.fourcc).to_string(),
        fourcc: t.fourcc_str(),
        width: t.width,
        height: t.height,
        fps: t.fps(),
        frame_count: t.frame_count(),
        gpu_native: true,
    }
}

/// HAP in a QuickTime container: read sample, undo Snappy, done.
pub struct HapSource {
    mov: MovFile,
    info: ClipInfo,
    buf: Vec<u8>,
}

impl HapSource {
    pub fn new(path: &Path, mov: MovFile) -> Result<Self> {
        if mov.track.frame_count() == 0 {
            bail!("{} has no frames", path.display());
        }
        let info = hap_info(path, &mov);
        Ok(Self {
            mov,
            info,
            buf: Vec::new(),
        })
    }
}

impl VideoSource for HapSource {
    fn info(&self) -> &ClipInfo {
        &self.info
    }

    fn decode(&mut self, index: usize) -> Result<Frame> {
        self.mov.read_sample(index, &mut self.buf)?;
        let planes = hap::decode_frame(&self.buf, self.info.width, self.info.height)
            .with_context(|| format!("frame {index} of {}", self.info.path.display()))?;
        Ok(Frame::from_planes(
            index,
            self.info.width,
            self.info.height,
            planes,
        ))
    }

    fn random_access(&self) -> bool {
        true
    }
}

/// Frames of slack before the end at which the looping ffmpeg starts.
const QUEUE_AHEAD: usize = 15;

/// Any codec ffmpeg can read (DXV, ProRes, H.264, ...), decoded to RGBA on
/// the CPU by an `ffmpeg` child process.
pub struct FfmpegSource {
    info: ClipInfo,
    child: Option<(Child, ChildStdout)>,
    /// A second ffmpeg already started at frame 0, so looping does not stall.
    standby: Option<(Child, ChildStdout)>,
    next: usize,
}

impl FfmpegSource {
    pub fn open(path: &Path) -> Result<Self> {
        let info = ffprobe(path)?;
        Ok(Self {
            info,
            child: None,
            standby: None,
            next: 0,
        })
    }

    fn spawn(&mut self, start: usize) -> Result<()> {
        self.stop();
        if start == 0
            && let Some(ready) = self.standby.take()
        {
            self.child = Some(ready);
            self.next = 0;
            return Ok(());
        }
        self.child = Some(self.start_process(start)?);
        self.next = start;
        Ok(())
    }

    fn start_process(&self, start: usize) -> Result<(Child, ChildStdout)> {
        let secs = start as f64 / self.info.fps;
        let mut child = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-nostdin",
                "-ss",
                &format!("{secs:.6}"),
                "-i",
            ])
            .arg(&self.info.path)
            .args([
                "-an", "-sn", "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgba", "-",
            ])
            .stdout(Stdio::piped())
            .stdin(Stdio::null())
            // Killing a warmed-up ffmpeg makes it complain about a broken
            // pipe; open problems are already reported by ffprobe.
            .stderr(Stdio::null())
            .spawn()
            .context("could not start ffmpeg; is it installed?")?;
        let out = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("no ffmpeg stdout"))?;
        Ok((child, out))
    }

    fn stop(&mut self) {
        if let Some((mut c, _)) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn read_one(&mut self) -> Result<Option<Vec<u8>>> {
        let size = TexFormat::Rgba8.byte_size(self.info.width, self.info.height);
        let (_, out) = self
            .child
            .as_mut()
            .ok_or_else(|| anyhow!("ffmpeg not running"))?;
        let mut buf = vec![0u8; size];
        let mut got = 0;
        while got < size {
            match out.read(&mut buf[got..])? {
                0 => return Ok(None),
                n => got += n,
            }
        }
        self.next += 1;
        Ok(Some(buf))
    }
}

impl Drop for FfmpegSource {
    fn drop(&mut self) {
        self.stop();
        if let Some((mut c, _)) = self.standby.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl VideoSource for FfmpegSource {
    fn info(&self) -> &ClipInfo {
        &self.info
    }

    fn decode(&mut self, index: usize) -> Result<Frame> {
        let near = index >= self.next && index - self.next < 30;
        if self.child.is_none() || !near {
            self.spawn(index)?;
        }
        while self.next < index {
            if self.read_one()?.is_none() {
                break;
            }
        }
        let data = match self.read_one()? {
            Some(d) => d,
            None => {
                // Ran out before the expected end: the frame count was an
                // estimate. Shrink it and start again from the top.
                if index > 0 {
                    self.info.frame_count = self.info.frame_count.min(index.max(1));
                }
                self.spawn(0)?;
                self.read_one()?
                    .ok_or_else(|| anyhow!("ffmpeg produced no frames"))?
            }
        };
        // Near the end: start the next loop's ffmpeg now so it is warmed up.
        if self.standby.is_none() && self.next + 2 * QUEUE_AHEAD >= self.info.frame_count {
            self.standby = self.start_process(0).ok();
        }
        let plane = TexturePlane {
            padded: None,
            format: TexFormat::Rgba8,
            width: self.info.width,
            height: self.info.height,
            data,
        };
        Ok(Frame::from_planes(
            self.next - 1,
            self.info.width,
            self.info.height,
            vec![plane],
        ))
    }

    fn random_access(&self) -> bool {
        false
    }
}

fn parse_rate(s: &str) -> Option<f64> {
    let (n, d) = s.split_once('/').unwrap_or((s, "1"));
    let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
    (d > 0.0 && n > 0.0).then_some(n / d)
}

/// Ask `ffprobe` about the first video stream.
pub fn ffprobe(path: &Path) -> Result<ClipInfo> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-of", "json"])
        .args(["-show_entries", "stream=codec_name,codec_tag_string,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration"])
        .arg(path)
        .output()
        .context("could not run ffprobe; is ffmpeg installed?")?;
    if !out.status.success() {
        bail!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let s = v["streams"]
        .get(0)
        .ok_or_else(|| anyhow!("{} has no video stream", path.display()))?;
    let width = s["width"].as_u64().unwrap_or(0) as u32;
    let height = s["height"].as_u64().unwrap_or(0) as u32;
    if width == 0 || height == 0 {
        bail!("{} has no picture size", path.display());
    }
    let fps = s["avg_frame_rate"]
        .as_str()
        .and_then(parse_rate)
        .or_else(|| s["r_frame_rate"].as_str().and_then(parse_rate))
        .unwrap_or(30.0);
    let duration: f64 = v["format"]["duration"]
        .as_str()
        .and_then(|d| d.parse().ok())
        .unwrap_or(0.0);
    let frame_count = s["nb_frames"]
        .as_str()
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| (duration * fps).round() as usize)
        .max(1);
    Ok(ClipInfo {
        path: path.to_path_buf(),
        codec: s["codec_name"].as_str().unwrap_or("unknown").to_string(),
        fourcc: s["codec_tag_string"].as_str().unwrap_or("").to_string(),
        width,
        height,
        fps,
        frame_count,
        gpu_native: false,
    })
}

/// Video file extensions we try when given a folder.
pub fn is_video_path(p: &Path) -> bool {
    matches!(
        p.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("mov" | "mp4" | "m4v" | "avi" | "mkv" | "webm" | "mxf")
    )
}

/// Expand files and folders (searched recursively) into a list of video
/// files, folders sorted by path.
pub fn collect_clips(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                walk(&p, out)?;
            } else if is_video_path(&p) {
                out.push(p);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            walk(p, &mut out)?;
        } else if p.is_file() {
            out.push(p.clone());
        } else {
            bail!("{} not found", p.display());
        }
    }
    Ok(out)
}
