//! Layer compositing: stack layer textures with opacity and blend modes into
//! one composition texture, then show that texture on any surface.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::{LAYER_FORMAT, fit_scale};

/// How a layer mixes with the layers under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BlendMode {
    /// Covers what is underneath, by its alpha.
    #[default]
    Normal,
    /// Brightens: adds its light to what is underneath.
    Add,
    /// Darkens: multiplies with what is underneath.
    Multiply,
    /// Brightens softly: the inverse of multiply.
    Screen,
}

impl BlendMode {
    pub const ALL: [BlendMode; 4] = [
        BlendMode::Normal,
        BlendMode::Add,
        BlendMode::Multiply,
        BlendMode::Screen,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Add => "Add",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
        }
    }

    /// Fixed-function blending for a premultiplied source.
    fn state(self) -> wgpu::BlendState {
        use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
        let comp = |src, dst| C {
            src_factor: src,
            dst_factor: dst,
            operation: Op::Add,
        };
        let color = match self {
            BlendMode::Normal => comp(F::One, F::OneMinusSrcAlpha),
            BlendMode::Add => comp(F::One, F::One),
            // s*d + d*(1 - sa): multiply where the layer is, untouched elsewhere.
            BlendMode::Multiply => comp(F::Dst, F::OneMinusSrcAlpha),
            // s + d - s*d.
            BlendMode::Screen => comp(F::One, F::OneMinusSrc),
        };
        wgpu::BlendState {
            color,
            alpha: comp(F::One, F::OneMinusSrcAlpha),
        }
    }
}

/// A texture that can be drawn into and sampled, in [`LAYER_FORMAT`].
pub struct OffscreenTarget {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub size: (u32, u32),
}

impl OffscreenTarget {
    pub fn new(device: &wgpu::Device, size: (u32, u32), label: &str) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LAYER_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self {
            texture,
            view,
            size,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawUniforms {
    /// Half-size of the quad in clip space.
    scale: [f32; 2],
    /// Multiplies the sampled (premultiplied) colour.
    opacity: f32,
    _pad: f32,
}

const SHADER: &str = r#"
struct U { scale: vec2<f32>, opacity: f32, _pad: f32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let c = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    var o: VsOut;
    o.pos = vec4<f32>((c.x * 2.0 - 1.0) * u.scale.x, (1.0 - c.y * 2.0) * u.scale.y, 0.0, 1.0);
    o.uv = c;
    return o;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv) * u.opacity;
}
// Opaque output for screens: the composition is already over black.
@fragment
fn fs_opaque(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(tex, samp, in.uv).rgb * u.opacity, 1.0);
}
"#;

fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("composite layout"),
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
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    entry: &str,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("composite shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("composite pipeline layout"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("composite pipeline"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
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
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("composite sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// One draw: its own uniform buffer, so several draws can share a submit.
struct DrawSlot {
    uniforms: wgpu::Buffer,
}

impl DrawSlot {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("composite uniforms"),
                size: std::mem::size_of::<DrawUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    fn bind(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        view: &wgpu::TextureView,
        u: DrawUniforms,
    ) -> wgpu::BindGroup {
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }
}

/// One layer to stack, bottom first.
pub struct LayerInput<'a> {
    pub view: &'a wgpu::TextureView,
    pub opacity: f32,
    pub blend: BlendMode,
}

/// Stacks layer textures into the composition texture.
pub struct Compositor {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipelines: Vec<(BlendMode, wgpu::RenderPipeline)>,
    slots: Vec<DrawSlot>,
    pub target: OffscreenTarget,
}

impl Compositor {
    pub fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let layout = layout(device);
        let pipelines = BlendMode::ALL
            .iter()
            .map(|&m| {
                (
                    m,
                    pipeline(device, &layout, LAYER_FORMAT, "fs_main", Some(m.state())),
                )
            })
            .collect();
        Self {
            sampler: sampler(device),
            pipelines,
            slots: Vec::new(),
            target: OffscreenTarget::new(device, size, "composition"),
            layout,
        }
    }

    pub fn size(&self) -> (u32, u32) {
        self.target.size
    }

    /// Clear to black, then stack `layers` (bottom first) with each one's
    /// opacity times `master`.
    pub fn compose(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        layers: &[LayerInput],
        master: f32,
    ) {
        while self.slots.len() < layers.len() {
            self.slots.push(DrawSlot::new(device));
        }
        let groups: Vec<wgpu::BindGroup> = layers
            .iter()
            .zip(&self.slots)
            .map(|(l, slot)| {
                slot.bind(
                    device,
                    queue,
                    &self.layout,
                    &self.sampler,
                    l.view,
                    DrawUniforms {
                        scale: [1.0, 1.0],
                        opacity: (l.opacity * master).clamp(0.0, 1.0),
                        _pad: 0.0,
                    },
                )
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("composite pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for (l, g) in layers.iter().zip(&groups) {
            if l.opacity * master <= 0.0 {
                continue;
            }
            let p = &self
                .pipelines
                .iter()
                .find(|(m, _)| *m == l.blend)
                .unwrap()
                .1;
            pass.set_pipeline(p);
            pass.set_bind_group(0, g, &[]);
            pass.draw(0..4, 0..1);
        }
    }
}

/// Draws a texture letterboxed onto a surface (the output window).
pub struct Blitter {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipeline: wgpu::RenderPipeline,
    slot: DrawSlot,
}

impl Blitter {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let layout = layout(device);
        Self {
            pipeline: pipeline(device, &layout, format, "fs_opaque", None),
            sampler: sampler(device),
            slot: DrawSlot::new(device),
            layout,
        }
    }

    /// Clear `view` to black and draw `src` fitted inside it.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src: &OffscreenTarget,
        view: &wgpu::TextureView,
        target_size: (u32, u32),
    ) {
        let group = self.slot.bind(
            device,
            queue,
            &self.layout,
            &self.sampler,
            &src.view,
            DrawUniforms {
                scale: fit_scale(src.size, target_size),
                opacity: 1.0,
                _pad: 0.0,
            },
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("output pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..4, 0..1);
    }
}
