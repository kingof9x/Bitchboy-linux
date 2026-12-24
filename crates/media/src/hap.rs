//! HAP frame decoder.
//!
//! A HAP frame is one or two GPU-compressed textures (DXT/BC) wrapped in
//! Snappy, optionally split into chunks. Decoding only undoes the Snappy
//! step; the BC blocks go to the GPU as they are. Spec:
//! <https://github.com/Vidvox/hap/blob/master/documentation/HapVideoDRAFT.md>

use rayon::prelude::*;
use thiserror::Error;

use crate::frame::{TexFormat, TexturePlane};

#[derive(Debug, Error)]
pub enum HapError {
    #[error("truncated HAP frame")]
    Truncated,
    #[error("unknown HAP section type 0x{0:02x}")]
    UnknownSection(u8),
    #[error("unknown HAP texture format 0x{0:x}")]
    UnknownFormat(u8),
    #[error("snappy: {0}")]
    Snappy(#[from] snap::Error),
    #[error("decoded texture is {got} bytes, expected {want}")]
    SizeMismatch { got: usize, want: usize },
}

/// Is this QuickTime fourcc a HAP variant?
pub fn is_hap_fourcc(fourcc: &[u8; 4]) -> bool {
    matches!(
        fourcc,
        b"Hap1" | b"Hap5" | b"HapY" | b"HapM" | b"HapA" | b"Hap7" | b"HapH"
    )
}

/// Human-readable name for a HAP fourcc.
pub fn hap_variant_name(fourcc: &[u8; 4]) -> &'static str {
    match fourcc {
        b"Hap1" => "HAP",
        b"Hap5" => "HAP Alpha",
        b"HapY" => "HAP Q",
        b"HapM" => "HAP Q Alpha",
        b"HapA" => "HAP Alpha-Only",
        b"Hap7" => "HAP R",
        b"HapH" => "HAP HDR",
        _ => "not HAP",
    }
}

/// Section header: returns (body length, type byte, header length).
fn section_header(buf: &[u8]) -> Result<(usize, u8, usize), HapError> {
    if buf.len() < 4 {
        return Err(HapError::Truncated);
    }
    let size = u32::from_le_bytes([buf[0], buf[1], buf[2], 0]) as usize;
    let ty = buf[3];
    if size == 0 {
        if buf.len() < 8 {
            return Err(HapError::Truncated);
        }
        let size = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        Ok((size, ty, 8))
    } else {
        Ok((size, ty, 4))
    }
}

/// Split a buffer into consecutive sections: (type, body).
fn sections(mut buf: &[u8]) -> Result<Vec<(u8, &[u8])>, HapError> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let (size, ty, hl) = section_header(buf)?;
        let body = buf.get(hl..hl + size).ok_or(HapError::Truncated)?;
        out.push((ty, body));
        buf = &buf[hl + size..];
    }
    Ok(out)
}

fn format_of(ty: u8) -> Result<TexFormat, HapError> {
    Ok(match ty & 0x0F {
        0xB => TexFormat::Bc1,
        0xE => TexFormat::Bc3,
        0xF => TexFormat::Bc3YCoCg,
        0x1 => TexFormat::Bc4,
        0xC => TexFormat::Bc7,
        0x2 => TexFormat::Bc6hUfloat,
        0x3 => TexFormat::Bc6hSfloat,
        f => return Err(HapError::UnknownFormat(f)),
    })
}

/// Decode one HAP frame into its texture planes.
///
/// `width`/`height` are the clip's pixel size; textures are padded up to
/// multiples of 4 as BC requires.
pub fn decode_frame(frame: &[u8], width: u32, height: u32) -> Result<Vec<TexturePlane>, HapError> {
    let (size, ty, hl) = section_header(frame)?;
    let body = frame.get(hl..hl + size).ok_or(HapError::Truncated)?;
    if ty == 0x0D {
        // Multiple images (HAP Q Alpha): each child is a full texture section.
        sections(body)?
            .into_iter()
            .map(|(t, b)| decode_texture(t, b, width, height))
            .collect()
    } else {
        Ok(vec![decode_texture(ty, body, width, height)?])
    }
}

fn decode_texture(ty: u8, body: &[u8], width: u32, height: u32) -> Result<TexturePlane, HapError> {
    let format = format_of(ty)?;
    let want = format.byte_size(width, height);
    let data = match ty & 0xF0 {
        0xA0 => body.to_vec(),
        0xB0 => snap::raw::Decoder::new().decompress_vec(body)?,
        0xC0 => decode_chunked(body, want)?,
        _ => return Err(HapError::UnknownSection(ty)),
    };
    if data.len() < want {
        return Err(HapError::SizeMismatch {
            got: data.len(),
            want,
        });
    }
    Ok(TexturePlane {
        format,
        width,
        height,
        data,
    })
}

/// "Complex" storage: a decode-instructions section, then chunk data.
fn decode_chunked(body: &[u8], want: usize) -> Result<Vec<u8>, HapError> {
    let (size, ty, hl) = section_header(body)?;
    if ty != 0x01 {
        return Err(HapError::UnknownSection(ty));
    }
    let instr = body.get(hl..hl + size).ok_or(HapError::Truncated)?;
    let data = &body[hl + size..];

    let mut compressors: &[u8] = &[];
    let mut sizes: Vec<usize> = Vec::new();
    let mut offsets: Option<Vec<usize>> = None;
    for (t, b) in sections(instr)? {
        match t {
            0x02 => compressors = b,
            0x03 => {
                sizes = b
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
                    .collect()
            }
            0x04 => {
                offsets = Some(
                    b.chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
                        .collect(),
                )
            }
            _ => {}
        }
    }
    if compressors.len() != sizes.len() {
        return Err(HapError::Truncated);
    }
    let offsets = offsets.unwrap_or_else(|| {
        sizes
            .iter()
            .scan(0usize, |acc, &s| {
                let o = *acc;
                *acc += s;
                Some(o)
            })
            .collect()
    });

    let chunks: Vec<Vec<u8>> = (0..sizes.len())
        .into_par_iter()
        .map(|i| {
            let src = data
                .get(offsets[i]..offsets[i] + sizes[i])
                .ok_or(HapError::Truncated)?;
            match compressors[i] {
                0x0A => Ok(src.to_vec()),
                0x0B => Ok(snap::raw::Decoder::new().decompress_vec(src)?),
                c => Err(HapError::UnknownSection(c)),
            }
        })
        .collect::<Result<_, HapError>>()?;

    let mut out = Vec::with_capacity(want);
    for c in chunks {
        out.extend_from_slice(&c);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(ty: u8, body: &[u8]) -> Vec<u8> {
        let mut v = (body.len() as u32).to_le_bytes()[..3].to_vec();
        v.push(ty);
        v.extend_from_slice(body);
        v
    }

    #[test]
    fn uncompressed_dxt1() {
        let tex = vec![7u8; 8 * 4]; // 8x8 px = 4 blocks of 8 bytes
        let frame = section(0xAB, &tex);
        let planes = decode_frame(&frame, 8, 8).unwrap();
        assert_eq!(planes.len(), 1);
        assert_eq!(planes[0].format, TexFormat::Bc1);
        assert_eq!(planes[0].data, tex);
    }

    #[test]
    fn snappy_dxt5() {
        let tex: Vec<u8> = (0..16 * 4).map(|i| i as u8).collect();
        let comp = snap::raw::Encoder::new().compress_vec(&tex).unwrap();
        let frame = section(0xBE, &comp);
        let planes = decode_frame(&frame, 8, 8).unwrap();
        assert_eq!(planes[0].format, TexFormat::Bc3);
        assert_eq!(planes[0].data, tex);
    }

    #[test]
    fn chunked_mixed() {
        let tex: Vec<u8> = (0..16 * 4).map(|i| (i * 3) as u8).collect();
        let (a, b) = tex.split_at(32);
        let ca = snap::raw::Encoder::new().compress_vec(a).unwrap();
        let mut instr = section(0x02, &[0x0B, 0x0A]);
        let mut sizes = (ca.len() as u32).to_le_bytes().to_vec();
        sizes.extend((b.len() as u32).to_le_bytes());
        instr.extend(section(0x03, &sizes));
        let mut body = section(0x01, &instr);
        body.extend(&ca);
        body.extend(b);
        let frame = section(0xCF, &body);
        let planes = decode_frame(&frame, 8, 8).unwrap();
        assert_eq!(planes[0].format, TexFormat::Bc3YCoCg);
        assert_eq!(planes[0].data, tex);
    }

    #[test]
    fn multi_image() {
        let ycocg = vec![1u8; 16];
        let alpha = vec![2u8; 8];
        let mut body = section(0xAF, &ycocg);
        body.extend(section(0xA1, &alpha));
        let frame = section(0x0D, &body);
        let planes = decode_frame(&frame, 4, 4).unwrap();
        assert_eq!(planes.len(), 2);
        assert_eq!(planes[1].format, TexFormat::Bc4);
    }

    #[test]
    fn truncated_is_error() {
        assert!(decode_frame(&[1, 0, 0, 0xAB], 4, 4).is_err());
    }
}
