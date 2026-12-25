//! Render HAP frames on a real (or software) GPU and compare the picture
//! with ffmpeg's decode. Skipped when there is no GPU adapter or no ffmpeg,
//! so it runs on a desktop or with Mesa's lavapipe installed.
//!
//! DXV: the DXT1 clips in `crates/media/tests/data`, plus every `.mov` in
//! `DXV_SAMPLES` when set (see `crates/media/tests/dxv_vs_ffmpeg.rs`).

use std::path::{Path, PathBuf};
use std::process::Command;

use bitchboy_media::{open_clip, probe_clip};
use bitchboy_render::ClipRenderer;

const W: u32 = 256;
const H: u32 = 144;

fn make_clip(dir: &Path, name: &str, format: &str) -> Option<PathBuf> {
    let out = dir.join(format!("{name}.mov"));
    let ok = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={W}x{H}:rate=30:duration=0.1"),
        ])
        .args(["-c:v", "hap", "-format", format])
        .arg(&out)
        .status()
        .ok()?
        .success();
    ok.then_some(out)
}

fn ffmpeg_rgba(path: &Path) -> Vec<u8> {
    Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .output()
        .unwrap()
        .stdout
}

fn device(with_bc: bool) -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let mut features = ClipRenderer::wanted_features(&adapter);
    if !with_bc {
        features = wgpu::Features::empty();
    } else if features.is_empty() {
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        ..Default::default()
    }))
    .ok()
}

fn render(dev: &wgpu::Device, queue: &wgpu::Queue, clip: &Path, (w, h): (u32, u32)) -> Vec<u8> {
    let mut renderer = ClipRenderer::new(dev, wgpu::TextureFormat::Rgba8Unorm);
    let frame = open_clip(clip).unwrap().decode(0).unwrap();
    renderer.upload(dev, queue, &frame);
    let target = dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    // Copies need rows padded to 256 bytes.
    let row = (w * 4).div_ceil(256) * 256;
    let readback = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let view = target.create_view(&Default::default());
    let mut enc = dev.create_command_encoder(&Default::default());
    renderer.draw(queue, &mut enc, &view, (w, h));
    enc.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    mapped
        .chunks(row as usize)
        .flat_map(|r| r[..(w * 4) as usize].to_vec())
        .collect()
}

fn check(name: &str, format: &str, with_bc: bool) {
    let Some((dev, queue)) = device(with_bc) else {
        eprintln!("no suitable GPU adapter; skipping {name}");
        return;
    };
    let dir = std::env::temp_dir().join(format!("bitchboy-gpu-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(clip) = make_clip(&dir, name, format) else {
        eprintln!("ffmpeg not available; skipping {name}");
        return;
    };
    compare(name, &dev, &queue, &clip);
    std::fs::remove_dir_all(&dir).ok();
}

/// Render the clip's first frame at its own size and compare with ffmpeg.
fn compare(name: &str, dev: &wgpu::Device, queue: &wgpu::Queue, clip: &Path) {
    let info = probe_clip(clip).unwrap();
    let (w, h) = (info.width, info.height);
    let reference = ffmpeg_rgba(clip);
    let ours = render(dev, queue, clip, (w, h));
    // Compare RGB only; we draw alpha over black and output is opaque.
    let mut worst = 0u8;
    let mut total = 0u64;
    for (o, r) in ours
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.as_chunks::<4>().0)
    {
        let a = r[3] as f32 / 255.0;
        for c in 0..3 {
            let want = (r[c] as f32 * a).round() as u8;
            let d = o[c].abs_diff(want);
            worst = worst.max(d);
            total += d as u64;
        }
    }
    let mean = total as f64 / (w * h * 3) as f64;
    assert!(
        mean < 1.0 && worst <= 8,
        "{name}: mean diff {mean:.2}, worst {worst}"
    );
}

#[test]
fn hap_on_gpu() {
    check("hap-bc", "hap", true);
}

#[test]
fn hap_q_on_gpu() {
    check("hapq-bc", "hap_q", true);
}

#[test]
fn hap_alpha_on_gpu() {
    check("hapa-bc", "hap_alpha", true);
}

#[test]
fn hap_q_cpu_fallback() {
    check("hapq-cpu", "hap_q", false);
}

fn dxv_clips() -> Vec<PathBuf> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../media/tests/data");
    let mut clips = vec![
        data.join("dxv-dxt1-200x116.mov"),
        data.join("dxv-dxt1-70x38.mov"),
    ];
    if let Some(dir) = std::env::var_os("DXV_SAMPLES") {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("mov")) {
                clips.push(p);
            }
        }
    }
    clips
}

fn check_dxv(with_bc: bool) {
    let Some((dev, queue)) = device(with_bc) else {
        eprintln!("no suitable GPU adapter; skipping DXV");
        return;
    };
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("ffmpeg not available; skipping DXV");
        return;
    }
    for clip in dxv_clips() {
        compare(&clip.display().to_string(), &dev, &queue, &clip);
    }
}

#[test]
fn dxv_on_gpu() {
    check_dxv(true);
}

#[test]
fn dxv_cpu_fallback() {
    check_dxv(false);
}
