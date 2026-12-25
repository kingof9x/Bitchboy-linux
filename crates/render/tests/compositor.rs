//! Layer compositing: blend modes, opacity, master and bypass on the GPU.
//!
//! Skips itself when no GPU (or software Vulkan driver) is available.

use bitchboy_render::{BlendMode, Compositor, LayerInput, OffscreenTarget};

const SIZE: (u32, u32) = (64, 64);

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&Default::default())).ok()
}

/// A layer filled with one premultiplied colour (r, g, b, a in 0..=1).
fn solid(dev: &wgpu::Device, queue: &wgpu::Queue, rgba: [f64; 4]) -> OffscreenTarget {
    let t = OffscreenTarget::new(dev, SIZE, "solid");
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &t.view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: rgba[0],
                    g: rgba[1],
                    b: rgba[2],
                    a: rgba[3],
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    queue.submit([enc.finish()]);
    t
}

/// Composite the layers and return the centre pixel.
fn compose(
    dev: &wgpu::Device,
    queue: &wgpu::Queue,
    layers: &[(&OffscreenTarget, f32, BlendMode)],
    master: f32,
) -> [u8; 4] {
    let mut comp = Compositor::new(dev, SIZE);
    let inputs: Vec<LayerInput> = layers
        .iter()
        .map(|(t, opacity, blend)| LayerInput {
            view: &t.view,
            opacity: *opacity,
            blend: *blend,
        })
        .collect();
    let row = (SIZE.0 * 4).div_ceil(256) * 256;
    let readback = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * SIZE.1) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    comp.compose(dev, queue, &mut enc, &inputs, master);
    enc.copy_texture_to_buffer(
        comp.target.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE.1),
            },
        },
        wgpu::Extent3d {
            width: SIZE.0,
            height: SIZE.1,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    let at = (row * SIZE.1 / 2 + SIZE.0 / 2 * 4) as usize;
    [mapped[at], mapped[at + 1], mapped[at + 2], mapped[at + 3]]
}

fn assert_rgb(got: [u8; 4], want: [f32; 3], what: &str) {
    for i in 0..3 {
        let w = (want[i] * 255.0).round() as i32;
        assert!(
            (got[i] as i32 - w).abs() <= 2,
            "{what}: got {got:?}, want rgb {:?}",
            want.map(|v| (v * 255.0).round() as i32)
        );
    }
}

#[test]
fn blend_modes_opacity_and_master() {
    let Some((dev, queue)) = device() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let base = solid(&dev, &queue, [0.2, 0.4, 0.6, 1.0]);
    let top = solid(&dev, &queue, [0.5, 0.25, 0.0, 1.0]);
    // Premultiplied: colour (1, 0, 0) at 50% alpha.
    let half = solid(&dev, &queue, [0.5, 0.0, 0.0, 0.5]);
    let n = BlendMode::Normal;

    assert_rgb(compose(&dev, &queue, &[], 1.0), [0.0; 3], "nothing playing");
    assert_rgb(
        compose(&dev, &queue, &[(&base, 1.0, n)], 1.0),
        [0.2, 0.4, 0.6],
        "one layer",
    );
    assert_rgb(
        compose(&dev, &queue, &[(&base, 1.0, n), (&top, 1.0, n)], 1.0),
        [0.5, 0.25, 0.0],
        "normal covers",
    );
    assert_rgb(
        compose(&dev, &queue, &[(&base, 1.0, n), (&top, 0.5, n)], 1.0),
        [0.35, 0.325, 0.3],
        "normal at 50%",
    );
    assert_rgb(
        compose(&dev, &queue, &[(&base, 1.0, n), (&half, 1.0, n)], 1.0),
        [0.6, 0.2, 0.3],
        "clip alpha",
    );
    assert_rgb(
        compose(
            &dev,
            &queue,
            &[(&base, 1.0, n), (&top, 1.0, BlendMode::Add)],
            1.0,
        ),
        [0.7, 0.65, 0.6],
        "add",
    );
    assert_rgb(
        compose(
            &dev,
            &queue,
            &[(&base, 1.0, n), (&top, 1.0, BlendMode::Multiply)],
            1.0,
        ),
        [0.1, 0.1, 0.0],
        "multiply",
    );
    assert_rgb(
        compose(
            &dev,
            &queue,
            &[(&base, 1.0, n), (&top, 1.0, BlendMode::Screen)],
            1.0,
        ),
        [0.6, 0.55, 0.6],
        "screen",
    );
    assert_rgb(
        compose(&dev, &queue, &[(&base, 1.0, n), (&top, 0.0, n)], 1.0),
        [0.2, 0.4, 0.6],
        "opacity 0 hides",
    );
    assert_rgb(
        compose(&dev, &queue, &[(&base, 1.0, n)], 0.5),
        [0.1, 0.2, 0.3],
        "master fades to black",
    );
}
