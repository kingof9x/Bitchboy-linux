//! Render HAP frames on a real (or software) GPU and compare the picture
//! with ffmpeg's decode. Skipped when there is no GPU adapter or no ffmpeg,
//! so it runs on a desktop or with Mesa's lavapipe installed.
//!
//! DXV: the DXT1 clips in `crates/media/tests/data`, plus every `.mov` in
//! `DXV_SAMPLES` when set (see `crates/media/tests/dxv_vs_ffmpeg.rs`).

use std::path::{Path, PathBuf};
use std::process::Command;

use bitchboy_media::{ColorMode, open_clip, probe_clip};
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

fn ffmpeg_raw(path: &Path, pix_fmt: &str) -> Vec<u8> {
    Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output()
        .unwrap()
        .stdout
}

fn ffmpeg_rgba(path: &Path) -> Vec<u8> {
    ffmpeg_raw(path, "rgba")
}

/// Reference RGBA for DXV high-quality clips. ffmpeg's own RGB conversion
/// of YCoCg is wrong (it treats it like BT.601 YUV), so take its decoded
/// Y, Cg, Co (and A) planes and convert them as YCoCg is defined.
fn ycocg_reference(path: &Path, (w, h): (u32, u32), alpha: bool) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let raw = ffmpeg_raw(path, if alpha { "yuva420p" } else { "yuv420p" });
    let (y, rest) = raw.split_at(w * h);
    let (cg, rest) = rest.split_at(cw * ch);
    let (co, a) = rest.split_at(cw * ch);
    // The renderer samples the half-size chroma with linear filtering, so
    // the reference does too.
    let bilinear = |p: &[u8], x: usize, row: usize| -> f32 {
        let fx = ((x as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (cw - 1) as f32);
        let fy = ((row as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (ch - 1) as f32);
        let (x0, y0) = (fx as usize, fy as usize);
        let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let at = |xx: usize, yy: usize| p[yy * cw + xx] as f32;
        let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
        let bot = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
        top * (1.0 - ty) + bot * ty
    };
    let mut out = Vec::with_capacity(w * h * 4);
    for row in 0..h {
        for x in 0..w {
            let l = y[row * w + x] as f32;
            let co = bilinear(co, x, row) - 128.0;
            let cg = bilinear(cg, x, row) - 128.0;
            let rgb = [l + co - cg, l + cg, l - co - cg];
            out.extend(rgb.map(|v| v.round().clamp(0.0, 255.0) as u8));
            out.push(if alpha { a[row * w + x] } else { 255 });
        }
    }
    out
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
    let mode = open_clip(clip).unwrap().decode(0).unwrap().color;
    let reference = match mode {
        ColorMode::YCoCgPlanar => ycocg_reference(clip, (w, h), false),
        ColorMode::YCoCgPlanarAlpha => ycocg_reference(clip, (w, h), true),
        _ => ffmpeg_rgba(clip),
    };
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
