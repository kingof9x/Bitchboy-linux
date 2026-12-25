//! GPU side of clip playback: upload decoded frames and draw them.
//!
//! [`ClipRenderer`] draws into any texture view, so the same code serves a
//! window today and Advanced Output slices later. HAP textures are uploaded
//! (and native DXV) still BC-compressed when the GPU supports it (every desktop GPU does);
//! otherwise they are expanded on the CPU first.

use bitchboy_media::{ColorMode, Frame, TexFormat, TexturePlane};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    scale: [f32; 2],
    uv0: [f32; 2],
    uv1: [f32; 2],
    mode: u32,
    /// Bit 0: layer output (premultiplied alpha, transparent outside the picture).
    flags: u32,
}

struct PlaneTex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    size: (u32, u32),
}

/// Texture format of layers, the composition and thumbnails.
pub const LAYER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

mod compositor;
pub use compositor::{BlendMode, Blitter, Compositor, LayerInput, OffscreenTarget};

/// Map a decoder texture format to a wgpu one.
pub fn wgpu_format(f: TexFormat) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as W;
    match f {
        TexFormat::Bc1 => W::Bc1RgbaUnorm,
        TexFormat::Bc3 | TexFormat::Bc3YCoCg => W::Bc3RgbaUnorm,
        TexFormat::Bc4 => W::Bc4RUnorm,
        TexFormat::Bc5 => W::Bc5RgUnorm,
        TexFormat::Bc7 => W::Bc7RgbaUnorm,
        TexFormat::Bc6hUfloat => W::Bc6hRgbUfloat,
        TexFormat::Bc6hSfloat => W::Bc6hRgbFloat,
        TexFormat::Rgba8 => W::Rgba8Unorm,
        TexFormat::Bgra8 => W::Bgra8Unorm,
    }
}

/// Fraction of the output a picture covers when fitted inside it,
/// keeping its aspect ratio (letterbox or pillarbox).
pub fn fit_scale(src: (u32, u32), dst: (u32, u32)) -> [f32; 2] {
    if src.0 == 0 || src.1 == 0 || dst.0 == 0 || dst.1 == 0 {
        return [1.0, 1.0];
    }
    let src_aspect = src.0 as f32 / src.1 as f32;
    let dst_aspect = dst.0 as f32 / dst.1 as f32;
    if src_aspect > dst_aspect {
        [1.0, dst_aspect / src_aspect]
    } else {
        [src_aspect / dst_aspect, 1.0]
    }
}

pub struct ClipRenderer {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniforms: wgpu::Buffer,
    dummy: PlaneTex,
    planes: [Option<PlaneTex>; 2],
    bind_group: Option<wgpu::BindGroup>,
    mode: ColorMode,
    frame_size: (u32, u32),
    uv: [[f32; 2]; 2],
    bc_supported: bool,
    /// Draw as a layer: keep alpha and clear to transparent.
    layer: bool,
}

impl ClipRenderer {
    /// Features to request from the adapter: BC textures when available.
    pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
        adapter.features() & wgpu::Features::TEXTURE_COMPRESSION_BC
    }

    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clip shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clip bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clip pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("clip pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("clip sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy = create_plane(device, wgpu::TextureFormat::Rgba8Unorm, (4, 4));
        let bc_supported = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        Self {
            pipeline,
            layout,
            sampler,
            uniforms,
            dummy,
            planes: [None, None],
            bind_group: None,
            mode: ColorMode::Rgba,
            frame_size: (0, 0),
            uv: [[1.0, 1.0]; 2],
            bc_supported,
            layer: false,
        }
    }

    /// A renderer for one composition layer: draws into an
    /// [`LAYER_FORMAT`] texture with premultiplied alpha and leaves the
    /// area outside the picture transparent.
    pub fn new_layer(device: &wgpu::Device) -> Self {
        let mut r = Self::new(device, LAYER_FORMAT);
        r.layer = true;
        r
    }

    /// True once a frame has been uploaded.
    pub fn has_frame(&self) -> bool {
        self.bind_group.is_some()
    }

    /// Forget the current frame (draws nothing until the next upload).
    pub fn clear(&mut self) {
        self.bind_group = None;
        self.planes = [None, None];
    }

    /// True when HAP frames go to the GPU without CPU decompression.
    pub fn bc_supported(&self) -> bool {
        self.bc_supported
    }

    /// Upload a frame's planes, (re)creating textures when the format or size changes.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame) {
        let mut rebind = false;
        for (i, plane) in frame.planes.iter().take(2).enumerate() {
            let expanded;
            let plane: &TexturePlane = if plane.format.is_block_compressed() && !self.bc_supported {
                match plane.to_bgra8() {
                    Some(p) => {
                        expanded = p;
                        &expanded
                    }
                    None => continue,
                }
            } else {
                plane
            };
            let format = wgpu_format(plane.format);
            let size = plane.stored_size();
            let fits = matches!(&self.planes[i], Some(p) if p.format == format && p.size == size);
            if !fits {
                self.planes[i] = Some(create_plane(device, format, size));
                rebind = true;
            }
            let tex = self.planes[i].as_ref().unwrap();
            write_plane(queue, &tex.texture, plane);
            self.uv[i] = [
                plane.width as f32 / size.0 as f32,
                plane.height as f32 / size.1 as f32,
            ];
        }
        if frame.planes.len() < 2 && self.planes[1].is_some() {
            self.planes[1] = None;
            rebind = true;
        }
        if rebind || self.bind_group.is_none() {
            self.bind_group = Some(self.make_bind_group(device));
        }
        self.mode = frame.color;
        self.frame_size = (frame.width, frame.height);
    }

    fn make_bind_group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        let v0 = &self.planes[0].as_ref().unwrap_or(&self.dummy).view;
        let v1 = &self.planes[1].as_ref().unwrap_or(&self.dummy).view;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clip bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(v0),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(v1),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Clear `view` (to black, or transparent for a layer renderer) and draw
    /// the current frame fitted inside it.
    pub fn draw(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        target_size: (u32, u32),
    ) {
        let mode = match self.mode {
            ColorMode::Rgba => 0,
            ColorMode::YCoCg => 1,
            ColorMode::YCoCgAlpha => 2,
            ColorMode::AlphaOnly => 3,
            ColorMode::Premultiplied => 4,
            ColorMode::YCoCgPlanar => 5,
            ColorMode::YCoCgPlanarAlpha => 6,
        };
        let u = Uniforms {
            scale: fit_scale(self.frame_size, target_size),
            uv0: self.uv[0],
            uv1: self.uv[1],
            mode,
            flags: self.layer as u32,
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clip pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if self.layer {
                        wgpu::Color::TRANSPARENT
                    } else {
                        wgpu::Color::BLACK
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(bg) = &self.bind_group {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..4, 0..1);
        }
    }
}

fn create_plane(device: &wgpu::Device, format: wgpu::TextureFormat, size: (u32, u32)) -> PlaneTex {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("clip plane"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    PlaneTex {
        texture,
        view,
        format,
        size,
    }
}

fn write_plane(queue: &wgpu::Queue, texture: &wgpu::Texture, plane: &TexturePlane) {
    let (w, h) = plane.stored_size();
    let (bytes_per_row, rows) = if plane.format.is_block_compressed() {
        (w / 4 * plane.format.unit_bytes() as u32, h / 4)
    } else {
        (w * 4, h)
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &plane.data[..(bytes_per_row * rows) as usize],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(rows),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_letterbox_and_pillarbox() {
        assert_eq!(fit_scale((1920, 1080), (1920, 1080)), [1.0, 1.0]);
        let s = fit_scale((1920, 1080), (1024, 768)); // wide clip on 4:3: bars top and bottom
        assert_eq!(s[0], 1.0);
        assert!((s[1] - 0.75).abs() < 1e-4);
        let s = fit_scale((1080, 1080), (1920, 1080)); // square on 16:9: bars at the sides
        assert!((s[0] - 0.5625).abs() < 1e-4);
        assert_eq!(s[1], 1.0);
    }
}
