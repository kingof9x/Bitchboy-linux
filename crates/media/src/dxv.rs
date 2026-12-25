//! Native Resolume DXV playback.
//!
//! The `bitchboy-dxv` crate undoes DXV's packing; this module turns the
//! result into texture planes, which go to the GPU still compressed, as HAP
//! frames do.

use std::path::Path;

use anyhow::{Context, Result, bail};
use bitchboy_dxv::{DxvFormat, chroma_blocks, coded_size};

use crate::frame::{ColorMode, Frame, TexFormat, TexturePlane};
use crate::mov::MovFile;
use crate::source::{ClipInfo, VideoSource};

/// Is this QuickTime fourcc DXV (DXV3 or the older DXV2)?
pub fn is_dxv_fourcc(fourcc: &[u8; 4]) -> bool {
    matches!(fourcc, b"DXD3" | b"DXDI")
}

/// `BITCHBOY_DXV=ffmpeg` sends DXV clips through ffmpeg, as before native
/// DXV existed. A way out if a clip decodes wrongly.
pub fn forced_to_ffmpeg() -> bool {
    std::env::var("BITCHBOY_DXV").is_ok_and(|v| v.eq_ignore_ascii_case("ffmpeg"))
}

/// Read the first frame's header to name the DXV flavour.
pub fn dxv_info(path: &Path, mov: &mut MovFile) -> Result<ClipInfo> {
    let t = &mov.track;
    if t.frame_count() == 0 {
        bail!("{} has no frames", path.display());
    }
    let mut buf = Vec::new();
    mov.read_sample(0, &mut buf)?;
    let format = bitchboy_dxv::peek_format(&buf)
        .with_context(|| format!("{}: unknown DXV frame header", path.display()))?;
    let t = &mov.track;
    Ok(ClipInfo {
        path: path.to_path_buf(),
        codec: format.name().to_string(),
        fourcc: t.fourcc_str(),
        width: t.width,
        height: t.height,
        fps: t.fps(),
        frame_count: t.frame_count(),
        gpu_native: true,
    })
}

/// Turn one decompressed DXV frame into planes and a colour mode.
pub fn frame_planes(
    f: bitchboy_dxv::DxvFrame,
    width: u32,
    height: u32,
) -> (ColorMode, Vec<TexturePlane>) {
    let (cw, ch) = coded_size(width, height);
    let full = |format, data| TexturePlane {
        format,
        width,
        height,
        padded: Some((cw as u32, ch as u32)),
        data,
    };
    match f.format {
        DxvFormat::Dxt1 => (ColorMode::Rgba, vec![full(TexFormat::Bc1, f.texture)]),
        DxvFormat::Dxt5 => (
            ColorMode::Premultiplied,
            vec![full(TexFormat::Bc3, f.texture)],
        ),
        DxvFormat::Ycg6 | DxvFormat::Yg10 => {
            // Half-size chroma. FFmpeg rounds its block count down, so on
            // odd block counts the plane stops a row short.
            let (bw, bh) = chroma_blocks(width, height);
            let (pw, ph) = (bw as u32 * 4, bh as u32 * 4);
            let chroma = TexturePlane {
                format: TexFormat::Bc5,
                width: width.div_ceil(2).min(pw),
                height: height.div_ceil(2).min(ph),
                padded: Some((pw, ph)),
                data: f.chroma.unwrap_or_default(),
            };
            let (mode, luma) = if f.format == DxvFormat::Ycg6 {
                (ColorMode::YCoCgPlanar, TexFormat::Bc4)
            } else {
                (ColorMode::YCoCgPlanarAlpha, TexFormat::Bc5)
            };
            (mode, vec![full(luma, f.texture), chroma])
        }
    }
}

/// DXV in a QuickTime container: read the sample, unpack, done.
pub struct DxvSource {
    mov: MovFile,
    info: ClipInfo,
    buf: Vec<u8>,
}

impl DxvSource {
    pub fn new(path: &Path, mut mov: MovFile) -> Result<Self> {
        let info = dxv_info(path, &mut mov)?;
        let mut src = Self {
            mov,
            info,
            buf: Vec::new(),
        };
        // Fail now, so the caller can fall back to ffmpeg, rather than on
        // every frame during a show.
        src.decode(0)?;
        Ok(src)
    }
}

impl VideoSource for DxvSource {
    fn info(&self) -> &ClipInfo {
        &self.info
    }

    fn decode(&mut self, index: usize) -> Result<Frame> {
        self.mov.read_sample(index, &mut self.buf)?;
        let (w, h) = (self.info.width, self.info.height);
        let f = bitchboy_dxv::decode_frame(&self.buf, w, h)
            .with_context(|| format!("frame {index} of {}", self.info.path.display()))?;
        let (color, planes) = frame_planes(f, w, h);
        Ok(Frame::with_color(index, w, h, color, planes))
    }

    fn random_access(&self) -> bool {
        true
    }
}
