//! Decoded frame types shared by the decoders and the renderer.

/// GPU texture formats a decoder can hand to the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexFormat {
    /// DXT1 / BC1 RGB (HAP).
    Bc1,
    /// DXT5 / BC3 RGBA (HAP Alpha).
    Bc3,
    /// Scaled YCoCg stored in DXT5 (HAP Q); needs a colour conversion in the shader.
    Bc3YCoCg,
    /// RGTC1 / BC4 single channel (HAP Alpha-Only, alpha plane of HAP Q Alpha,
    /// DXV high-quality luma).
    Bc4,
    /// RGTC2 / BC5 two channels (DXV high-quality Co/Cg, or luma+alpha).
    Bc5,
    /// BPTC / BC7 RGBA (HAP R).
    Bc7,
    /// BC6H unsigned float (HAP HDR).
    Bc6hUfloat,
    /// BC6H signed float (HAP HDR).
    Bc6hSfloat,
    /// Plain 8-bit RGBA, from the ffmpeg fallback or the CPU BC decoder.
    Rgba8,
    /// Plain 8-bit BGRA, from the CPU BC decoder.
    Bgra8,
}

impl TexFormat {
    pub fn is_block_compressed(self) -> bool {
        !matches!(self, TexFormat::Rgba8 | TexFormat::Bgra8)
    }

    /// Bytes per 4x4 block for BC formats, bytes per pixel otherwise.
    pub fn unit_bytes(self) -> usize {
        match self {
            TexFormat::Bc1 | TexFormat::Bc4 => 8,
            TexFormat::Rgba8 | TexFormat::Bgra8 => 4,
            _ => 16,
        }
    }

    /// Size in bytes of a full texture of `width` x `height` pixels.
    pub fn byte_size(self, width: u32, height: u32) -> usize {
        if self.is_block_compressed() {
            let bw = width.div_ceil(4) as usize;
            let bh = height.div_ceil(4) as usize;
            bw * bh * self.unit_bytes()
        } else {
            width as usize * height as usize * 4
        }
    }
}

/// One texture of a frame. BC data covers the size rounded up to 4, or
/// `padded` when the codec pads further (DXV pads widths to 16).
#[derive(Debug, Clone)]
pub struct TexturePlane {
    pub format: TexFormat,
    /// Visible size of this plane.
    pub width: u32,
    pub height: u32,
    /// Size of the stored texture, when larger than `width`/`height`
    /// rounded up to whole blocks.
    pub padded: Option<(u32, u32)>,
    pub data: Vec<u8>,
}

impl TexturePlane {
    /// Texture size actually stored (BC rounds up to whole blocks).
    pub fn stored_size(&self) -> (u32, u32) {
        if let Some(p) = self.padded {
            p
        } else if self.format.is_block_compressed() {
            (self.width.div_ceil(4) * 4, self.height.div_ceil(4) * 4)
        } else {
            (self.width, self.height)
        }
    }

    /// Decode BC data on the CPU, for GPUs without BC texture support.
    /// Returns a BGRA8 plane covering the stored (padded) size, with the
    /// same visible size.
    pub fn to_bgra8(&self) -> Option<TexturePlane> {
        use texture2ddecoder as t2d;
        if !self.format.is_block_compressed() {
            return None;
        }
        let (w, h) = self.stored_size();
        let mut px = vec![0u32; (w * h) as usize];
        let (w_, h_) = (w as usize, h as usize);
        let r = match self.format {
            TexFormat::Bc1 => t2d::decode_bc1(&self.data, w_, h_, &mut px),
            TexFormat::Bc3 | TexFormat::Bc3YCoCg => t2d::decode_bc3(&self.data, w_, h_, &mut px),
            TexFormat::Bc4 => t2d::decode_bc4(&self.data, w_, h_, &mut px),
            TexFormat::Bc5 => t2d::decode_bc5(&self.data, w_, h_, &mut px),
            TexFormat::Bc7 => t2d::decode_bc7(&self.data, w_, h_, &mut px),
            TexFormat::Bc6hUfloat => t2d::decode_bc6(&self.data, w_, h_, &mut px, false),
            TexFormat::Bc6hSfloat => t2d::decode_bc6(&self.data, w_, h_, &mut px, true),
            TexFormat::Rgba8 | TexFormat::Bgra8 => unreachable!(),
        };
        r.ok()?;
        let data = px.iter().flat_map(|p| p.to_le_bytes()).collect();
        Some(TexturePlane {
            format: TexFormat::Bgra8,
            width: self.width,
            height: self.height,
            padded: Some((w, h)),
            data,
        })
    }
}

/// How the renderer should turn the planes into colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// Plane 0 is RGB(A).
    Rgba,
    /// Plane 0 is scaled YCoCg (HAP Q).
    YCoCg,
    /// Plane 0 is scaled YCoCg, plane 1 is alpha (HAP Q Alpha).
    YCoCgAlpha,
    /// Plane 0 is a single alpha channel (HAP Alpha-Only).
    AlphaOnly,
    /// Plane 0 is RGB already multiplied by alpha (DXV with alpha).
    Premultiplied,
    /// Plane 0 is luma (R), plane 1 is half-size Co (R) and Cg (G)
    /// (DXV high quality).
    YCoCgPlanar,
    /// Plane 0 is luma (R) and alpha (G), plane 1 is half-size Co (R) and
    /// Cg (G) (DXV high quality with alpha).
    YCoCgPlanarAlpha,
}

/// A decoded video frame ready for upload.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Frame number in the clip.
    pub index: usize,
    /// Visible size of the picture.
    pub width: u32,
    pub height: u32,
    pub color: ColorMode,
    pub planes: Vec<TexturePlane>,
}

impl Frame {
    pub fn from_planes(index: usize, width: u32, height: u32, planes: Vec<TexturePlane>) -> Self {
        let color = match planes.as_slice() {
            [p] if p.format == TexFormat::Bc3YCoCg => ColorMode::YCoCg,
            [p] if p.format == TexFormat::Bc4 => ColorMode::AlphaOnly,
            [p, _] if p.format == TexFormat::Bc3YCoCg => ColorMode::YCoCgAlpha,
            _ => ColorMode::Rgba,
        };
        Self {
            index,
            width,
            height,
            color,
            planes,
        }
    }

    pub fn with_color(
        index: usize,
        width: u32,
        height: u32,
        color: ColorMode,
        planes: Vec<TexturePlane>,
    ) -> Self {
        Self {
            index,
            width,
            height,
            color,
            planes,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.planes.iter().map(|p| p.data.len()).sum()
    }
}
