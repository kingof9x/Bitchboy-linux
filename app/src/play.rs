//! The fullscreen player window.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bitchboy_media::{ClipPlayer, collect_clips, open_clip};
use bitchboy_render::ClipRenderer;
use clap::Args;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::monitor::MonitorHandle;
use winit::window::{Fullscreen, Window, WindowId};

#[derive(Args)]
pub struct PlayArgs {
    /// Clip files or folders.
    #[arg(required = true)]
    paths: Vec<PathBuf>,
    /// Play in a window instead of fullscreen.
    #[arg(long)]
    windowed: bool,
    /// Display number to go fullscreen on (see `bitchboy displays`).
    #[arg(long)]
    display: Option<usize>,
    /// Do not wait for vertical blank (for measuring; may tear).
    #[arg(long)]
    no_vsync: bool,
    /// Seconds between stats lines on the terminal.
    #[arg(long, default_value_t = 2.0)]
    stats_every: f64,
}

pub fn run(args: PlayArgs) -> Result<()> {
    let clips = collect_clips(&args.paths)?;
    if clips.is_empty() {
        bail!("no video files found in the paths given");
    }
    let event_loop =
        EventLoop::new().context("could not open a display; is a desktop session running?")?;
    let mut app = App::new(args, clips);
    event_loop.run_app(&mut app)?;
    match app.fatal.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

pub fn list_displays() -> Result<()> {
    struct Lister;
    impl ApplicationHandler for Lister {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            let primary = el.primary_monitor();
            for (i, m) in el.available_monitors().enumerate() {
                println!(
                    "{i}: {}{}",
                    describe(&m),
                    if Some(&m) == primary.as_ref() {
                        " (primary)"
                    } else {
                        ""
                    }
                );
            }
            el.exit();
        }
        fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
    }
    EventLoop::new()?.run_app(&mut Lister)?;
    Ok(())
}

fn describe(m: &MonitorHandle) -> String {
    let s = m.size();
    let hz = m
        .refresh_rate_millihertz()
        .map(|r| format!(" @ {:.2} Hz", r as f64 / 1000.0))
        .unwrap_or_default();
    format!(
        "{} {}x{}{}",
        m.name().unwrap_or_else(|| "unnamed".into()),
        s.width,
        s.height,
        hz
    )
}

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: ClipRenderer,
    adapter_name: String,
}

impl Gpu {
    fn new(el: &ActiveEventLoop, window: Arc<Window>, vsync: bool) -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(el.owned_display_handle()),
            ));
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .context("no usable GPU found")?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("bitchboy"),
                required_features: ClipRenderer::wanted_features(&adapter),
                ..Default::default()
            }))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        // Video is already gamma-encoded: draw to a plain (non-sRGB) surface
        // so values pass through unchanged.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.has_srgb_suffix())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| anyhow!("surface has no formats"))?;
        let present_mode = if vsync {
            wgpu::PresentMode::Fifo
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow!("surface not supported by this GPU"))?;
        config.format = format;
        config.present_mode = present_mode;
        config.desired_maximum_frame_latency = 1;
        surface.configure(&device, &config);
        let renderer = ClipRenderer::new(&device, format);
        Ok(Self {
            surface,
            device,
            queue,
            config,
            renderer,
            adapter_name,
        })
    }

    fn resize(&mut self, w: u32, h: u32) {
        if w > 0 && h > 0 {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn present(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.renderer.draw(
            &self.queue,
            &mut enc,
            &view,
            (self.config.width, self.config.height),
        );
        self.queue.submit([enc.finish()]);
        self.queue.present(frame);
    }
}

#[derive(Default)]
struct WindowStats {
    presents: u64,
    upload_ms_total: f64,
    uploads: u64,
}

struct App {
    args: PlayArgs,
    clips: Vec<PathBuf>,
    current: usize,
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    player: Option<ClipPlayer>,
    stats: WindowStats,
    stats_since: Instant,
    fatal: Option<anyhow::Error>,
}

impl App {
    fn new(args: PlayArgs, clips: Vec<PathBuf>) -> Self {
        Self {
            args,
            clips,
            current: 0,
            window: None,
            gpu: None,
            player: None,
            stats: WindowStats::default(),
            stats_since: Instant::now(),
            fatal: None,
        }
    }

    fn fail(&mut self, el: &ActiveEventLoop, e: anyhow::Error) {
        self.fatal = Some(e);
        el.exit();
    }

    fn load_clip(&mut self, index: usize) {
        self.current = index % self.clips.len();
        let path = &self.clips[self.current];
        // Drop the old player first so its decoder stops.
        self.player = None;
        match open_clip(path) {
            Ok(src) => {
                let i = src.info();
                log::info!(
                    "clip {}/{}: {} | {} {}x{} @ {:.2} fps, {} frames{}",
                    self.current + 1,
                    self.clips.len(),
                    path.file_name()
                        .map(|n| n.to_string_lossy())
                        .unwrap_or_default(),
                    i.codec,
                    i.width,
                    i.height,
                    i.fps,
                    i.frame_count,
                    if i.gpu_native { "" } else { " (ffmpeg decode)" },
                );
                if let Some(w) = &self.window {
                    w.set_title(&format!("bitchboy: {}", path.display()));
                }
                self.player = Some(ClipPlayer::start(src));
            }
            Err(e) => log::error!("cannot open {}: {e:#}", path.display()),
        }
        self.reset_stats();
    }

    fn reset_stats(&mut self) {
        self.stats = WindowStats::default();
        self.stats_since = Instant::now();
        if let Some(p) = &mut self.player {
            p.stats = Default::default();
        }
    }

    fn step_clip(&mut self, delta: isize) {
        let n = self.clips.len() as isize;
        self.load_clip(((self.current as isize + delta).rem_euclid(n)) as usize);
    }

    fn report(&mut self) {
        let secs = self.stats_since.elapsed().as_secs_f64();
        if secs < self.args.stats_every {
            return;
        }
        if let Some(p) = &self.player {
            let s = &p.stats;
            log::info!(
                "display {:.1} fps | video {:.1} fps shown (clip {:.2}), {} dropped | decode avg {:.1} ms, max {:.1} ms | upload avg {:.2} ms{}",
                self.stats.presents as f64 / secs,
                s.shown as f64 / secs,
                p.info().fps,
                s.dropped,
                s.decode_ms_avg(),
                s.decode_ms_max,
                if self.stats.uploads > 0 {
                    self.stats.upload_ms_total / self.stats.uploads as f64
                } else {
                    0.0
                },
                if p.is_paused() { " | paused" } else { "" },
            );
            if let Some(e) = &p.error {
                log::error!("decoder stopped: {e}");
            }
        }
        self.reset_stats();
    }

    fn redraw(&mut self) {
        let (Some(gpu), Some(window)) = (&mut self.gpu, &self.window) else {
            return;
        };
        if let Some(player) = &mut self.player
            && let Some(d) = player.poll()
        {
            let t = Instant::now();
            gpu.renderer.upload(&gpu.device, &gpu.queue, &d.frame);
            self.stats.upload_ms_total += t.elapsed().as_secs_f64() * 1000.0;
            self.stats.uploads += 1;
        }
        window.pre_present_notify();
        gpu.present();
        self.stats.presents += 1;
        window.request_redraw();
        self.report();
    }

    fn toggle_fullscreen(&self) {
        if let Some(w) = &self.window {
            let full = w.fullscreen().is_none();
            w.set_fullscreen(full.then(|| Fullscreen::Borderless(w.current_monitor())));
            w.set_cursor_visible(!full);
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let monitor = match self.args.display {
            Some(n) => match el.available_monitors().nth(n) {
                Some(m) => Some(m),
                None => {
                    return self.fail(
                        el,
                        anyhow!("there is no display {n}; run `bitchboy displays` to list them"),
                    );
                }
            },
            None => el.primary_monitor(),
        };
        let mut attrs = Window::default_attributes().with_title("bitchboy");
        if self.args.windowed {
            attrs = attrs.with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        } else {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(monitor.clone())));
        }
        let window = match el.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => return self.fail(el, e.into()),
        };
        if !self.args.windowed {
            window.set_cursor_visible(false);
        }
        if let Some(m) = &monitor {
            log::info!("output: {}", describe(m));
        }
        match Gpu::new(el, window.clone(), !self.args.no_vsync) {
            Ok(gpu) => {
                log::info!(
                    "GPU: {} | HAP and DXV textures: {} | present mode {:?}",
                    gpu.adapter_name,
                    if gpu.renderer.bc_supported() {
                        "uploaded compressed"
                    } else {
                        "expanded on CPU (no BC support)"
                    },
                    gpu.config.present_mode,
                );
                self.gpu = Some(gpu);
            }
            Err(e) => return self.fail(el, e),
        }
        self.window = Some(window.clone());
        log::info!("keys: Esc/Q quit | Space pause | Left/Right previous/next clip | F fullscreen");
        self.load_clip(0);
        window.request_redraw();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key,
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match logical_key.as_ref() {
                Key::Named(NamedKey::Escape) | Key::Character("q" | "Q") => el.exit(),
                Key::Named(NamedKey::Space) => {
                    if let Some(p) = &mut self.player {
                        let paused = !p.is_paused();
                        p.set_paused(paused);
                    }
                }
                Key::Named(NamedKey::ArrowRight) => self.step_clip(1),
                Key::Named(NamedKey::ArrowLeft) => self.step_clip(-1),
                Key::Character("f" | "F") => self.toggle_fullscreen(),
                _ => {}
            },
            _ => {}
        }
    }
}
