//! The interface: a control window with the clip grid, layers, library and
//! preview, plus an output window that shows the composition.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use bitchboy_media::{ClipPlayer, collect_clips, open_clip};
use bitchboy_render::{BlendMode, Blitter, ClipRenderer, Compositor, LayerInput, OffscreenTarget};
use clap::Args;
use egui::{Color32, CornerRadius, Rect, Sense, Stroke, StrokeKind, Vec2, pos2, vec2};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::monitor::MonitorHandle;
use winit::window::{Fullscreen, Window, WindowId};

use crate::deck::{COLUMNS, Deck, LAYERS};

/// Size of the composition every layer is drawn at.
const COMP_SIZE: (u32, u32) = (1920, 1080);
/// Size of clip thumbnails.
const THUMB_SIZE: (u32, u32) = (192, 108);

#[derive(Args, Default)]
pub struct UiArgs {
    /// A folder of clips to show in the library (default: the last one used).
    pub folder: Option<PathBuf>,
    /// Do not open the output window.
    #[arg(long)]
    pub no_output: bool,
    /// Deck file to load and save (default: ~/.config/bitchboy/deck.json).
    #[arg(long)]
    pub deck: Option<PathBuf>,
}

pub fn run(args: UiArgs) -> Result<()> {
    let event_loop =
        EventLoop::new().context("could not open a display; is a desktop session running?")?;
    let mut app = App {
        args,
        studio: None,
        fatal: None,
    };
    event_loop.run_app(&mut app)?;
    if let Some(s) = &mut app.studio {
        s.save_deck();
    }
    match app.fatal.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

// ---- Colours ---------------------------------------------------------------

const ACCENT: Color32 = Color32::from_rgb(0, 229, 255);
const BG: Color32 = Color32::from_rgb(18, 20, 24);
const PANEL: Color32 = Color32::from_rgb(26, 29, 35);
const CELL: Color32 = Color32::from_rgb(34, 38, 46);
const CELL_EMPTY: Color32 = Color32::from_rgb(28, 31, 38);
const MUTED: Color32 = Color32::from_rgb(140, 148, 160);
const WARN: Color32 = Color32::from_rgb(255, 120, 90);

// ---- GPU and windows -------------------------------------------------------

struct WindowSurface {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

impl WindowSurface {
    fn configure(
        surface: wgpu::Surface<'static>,
        window: Arc<Window>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        present_mode: wgpu::PresentMode,
    ) -> Result<Self> {
        let size = window.inner_size();
        let caps = surface.get_capabilities(adapter);
        // Video values are already gamma-encoded: use a plain surface.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| anyhow!("surface has no formats"))?;
        let mut config = surface
            .get_default_config(adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow!("surface not supported by this GPU"))?;
        config.format = format;
        config.present_mode = if caps.present_modes.contains(&present_mode) {
            present_mode
        } else {
            wgpu::PresentMode::Fifo
        };
        config.desired_maximum_frame_latency = 1;
        surface.configure(device, &config);
        Ok(Self {
            window,
            surface,
            config,
        })
    }

    fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if w > 0 && h > 0 {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(device, &self.config);
        }
    }

    fn acquire(&mut self, device: &wgpu::Device) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => Some(f),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(device, &self.config);
                None
            }
            _ => None,
        }
    }

    fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }
}

// ---- What the interface shows ----------------------------------------------

/// What a clip slot shows: its thumbnail and a short description.
#[derive(Default, Clone)]
struct ThumbView {
    tex: Option<egui::TextureId>,
    /// e.g. "DXV · 1920×1080 · 60 fps".
    label: String,
    error: Option<String>,
}

/// A layer's playback, as the interface shows it.
#[derive(Default, Clone)]
struct LayerStatus {
    active: Option<usize>,
    error: Option<String>,
    decode_ms: f32,
    dropped: u64,
}

/// Something the person asked for, applied after the interface is drawn.
enum Action {
    Trigger(usize, usize),
    TriggerColumn(usize),
    StopLayer(usize),
    StopAll,
    Assign(usize, usize, PathBuf),
    Move((usize, usize), (usize, usize)),
    Remove(usize, usize),
    LoadLibrary(PathBuf),
    FillGrid,
    ClearGrid,
    Output(Option<usize>),
}

/// What a drag carries.
#[derive(Clone)]
enum Payload {
    Library(PathBuf),
    Slot(usize, usize),
}

/// Everything the interface reads and edits, kept apart from the GPU state
/// so it can be borrowed while drawing.
struct Model {
    deck: Deck,
    deck_dirty: bool,
    library: Vec<PathBuf>,
    library_input: String,
    thumbs: HashMap<PathBuf, ThumbView>,
    layers: Vec<LayerStatus>,
    monitors: Vec<String>,
    /// None = in a window, Some(n) = fullscreen on monitor n.
    output: Option<usize>,
    has_output: bool,
    comp_tex: egui::TextureId,
    ui_fps: f32,
    gpu_name: String,
    status: String,
}

fn file_name(p: &Path) -> String {
    p.file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.display().to_string())
}

fn draw_ui(ui: &mut egui::Ui, m: &mut Model, actions: &mut Vec<Action>) {
    top_bar(ui, m, actions);
    library_panel(ui, m, actions);
    output_panel(ui, m, actions);
    egui::CentralPanel::default_margins()
        .frame(egui::Frame::new().fill(BG).inner_margin(12))
        .show(ui, |ui| clip_grid(ui, m, actions));

    // Keys 1-8 trigger columns, Escape stops everything.
    if !ui.ctx().egui_wants_keyboard_input() {
        ui.input(|i| {
            for (n, key) in [
                egui::Key::Num1,
                egui::Key::Num2,
                egui::Key::Num3,
                egui::Key::Num4,
                egui::Key::Num5,
                egui::Key::Num6,
                egui::Key::Num7,
                egui::Key::Num8,
            ]
            .into_iter()
            .enumerate()
            {
                if i.key_pressed(key) {
                    actions.push(Action::TriggerColumn(n));
                }
            }
            if i.key_pressed(egui::Key::Escape) {
                actions.push(Action::StopAll);
            }
        });
    }

    // Folders or clips dropped on the window.
    let dropped: Vec<PathBuf> = ui.input(|i| {
        i.raw
            .dropped_files
            .iter()
            .map(|f| f.path().to_path_buf())
            .filter(|p| !p.as_os_str().is_empty())
            .collect()
    });
    if let Some(p) = dropped.first() {
        let folder = if p.is_dir() {
            p.clone()
        } else {
            p.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        actions.push(Action::LoadLibrary(folder));
    }
}

fn top_bar(ui: &mut egui::Ui, m: &mut Model, actions: &mut Vec<Action>) {
    egui::Panel::top("top")
        .frame(
            egui::Frame::new()
                .fill(PANEL)
                .inner_margin(egui::Margin::symmetric(12, 8)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("BITCHBOY")
                        .color(ACCENT)
                        .strong()
                        .size(18.0),
                );
                ui.add_space(16.0);
                ui.label("Clip folder");
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut m.library_input)
                        .desired_width(360.0)
                        .hint_text("/path/to/your/clips  (or drop a folder here)"),
                );
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("Load").clicked() || enter {
                    actions.push(Action::LoadLibrary(PathBuf::from(m.library_input.trim())));
                }
                ui.separator();
                if ui
                    .button("Fill empty slots")
                    .on_hover_text("Put library clips into the empty slots, layer 1 first")
                    .clicked()
                {
                    actions.push(Action::FillGrid);
                }
                if ui.button("Clear grid").clicked() {
                    actions.push(Action::ClearGrid);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.0} fps · {}", m.ui_fps, m.gpu_name))
                            .color(MUTED)
                            .small(),
                    );
                });
            });
            if !m.status.is_empty() {
                ui.label(egui::RichText::new(&m.status).color(MUTED).small());
            }
        });
}

fn library_panel(ui: &mut egui::Ui, m: &mut Model, actions: &mut Vec<Action>) {
    egui::Panel::left("library")
        .resizable(true)
        .default_size(250.0)
        .frame(egui::Frame::new().fill(PANEL).inner_margin(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Library");
                ui.label(egui::RichText::new(format!("{} clips", m.library.len())).color(MUTED));
            });
            if let Some(dir) = &m.deck.library {
                ui.label(
                    egui::RichText::new(dir.display().to_string())
                        .color(MUTED)
                        .small(),
                );
            }
            ui.label(
                egui::RichText::new("Drag a clip onto a slot.")
                    .color(MUTED)
                    .small(),
            );
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                for path in m.library.clone() {
                    let thumb = m.thumbs.get(&path).cloned().unwrap_or_default();
                    let id = ui.scope_id().with(("lib", &path));
                    let resp = ui
                        .dnd_drag_source(id, Payload::Library(path.clone()), |ui| {
                            ui.horizontal(|ui| {
                                let (rect, _) =
                                    ui.allocate_exact_size(vec2(64.0, 36.0), Sense::hover());
                                paint_thumb(ui, rect, &thumb);
                                ui.vertical(|ui| {
                                    ui.label(file_name(&path));
                                    ui.label(
                                        egui::RichText::new(&thumb.label).color(MUTED).small(),
                                    );
                                });
                            });
                        })
                        .response;
                    resp.on_hover_text(path.display().to_string());
                }
                if m.library.is_empty() {
                    ui.label(
                        egui::RichText::new("No clips yet. Type a folder above and press Load.")
                            .color(MUTED),
                    );
                }
            });
        });
    let _ = actions;
}

fn output_panel(ui: &mut egui::Ui, m: &mut Model, actions: &mut Vec<Action>) {
    egui::Panel::right("output")
        .resizable(true)
        .default_size(400.0)
        .frame(egui::Frame::new().fill(PANEL).inner_margin(10))
        .show(ui, |ui| {
            ui.heading("Output");
            let w = ui.available_width();
            let size = vec2(w, w * COMP_SIZE.1 as f32 / COMP_SIZE.0 as f32);
            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
            ui.painter().image(
                m.comp_tex,
                rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
            ui.painter()
                .rect_stroke(rect, 0, Stroke::new(1.0, CELL), StrokeKind::Outside);
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label("Master");
                if ui
                    .add(egui::Slider::new(&mut m.deck.master, 0.0..=1.0).show_value(true))
                    .changed()
                {
                    m.deck_dirty = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Show on");
                let current = match m.output {
                    None => "Window".to_string(),
                    Some(n) => m.monitors.get(n).cloned().unwrap_or_default(),
                };
                egui::ComboBox::from_id_salt("output-display")
                    .selected_text(current)
                    .width(ui.available_width() - 8.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(m.output.is_none(), "Window").clicked() {
                            actions.push(Action::Output(None));
                        }
                        for (i, name) in m.monitors.iter().enumerate() {
                            if ui
                                .selectable_label(
                                    m.output == Some(i),
                                    format!("Fullscreen: {name}"),
                                )
                                .clicked()
                            {
                                actions.push(Action::Output(Some(i)));
                            }
                        }
                    });
            });
            if !m.has_output {
                ui.label(egui::RichText::new("Output window is closed.").color(MUTED));
            }
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [ui.available_width(), 28.0],
                    egui::Button::new("Stop all  (Esc)"),
                )
                .clicked()
            {
                actions.push(Action::StopAll);
            }
            ui.add_space(8.0);
            ui.separator();
            ui.heading("Now playing");
            for l in (0..LAYERS).rev() {
                let st = &m.layers[l];
                let name = &m.deck.layers[l].name;
                let text = match st.active.and_then(|c| m.deck.clip(l, c)) {
                    Some(p) => {
                        let t = m.thumbs.get(p).map(|t| t.label.clone()).unwrap_or_default();
                        format!(
                            "{name}: {}  ·  {t}  ·  decode {:.1} ms{}",
                            file_name(p),
                            st.decode_ms,
                            if st.dropped > 0 {
                                format!(" · {} dropped", st.dropped)
                            } else {
                                String::new()
                            }
                        )
                    }
                    None => format!("{name}: stopped"),
                };
                ui.label(
                    egui::RichText::new(text)
                        .small()
                        .color(if st.active.is_some() {
                            Color32::WHITE
                        } else {
                            MUTED
                        }),
                );
                if let Some(e) = &st.error {
                    ui.label(egui::RichText::new(e).small().color(WARN));
                }
            }
        });
}

fn paint_thumb(ui: &egui::Ui, rect: Rect, thumb: &ThumbView) {
    let p = ui.painter();
    match thumb.tex {
        Some(tex) => {
            p.image(
                tex,
                rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        None => {
            p.rect_filled(rect, 2, Color32::from_rgb(10, 11, 14));
            if thumb.error.is_some() {
                p.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "can't read",
                    egui::FontId::proportional(11.0),
                    WARN,
                );
            }
        }
    }
}

const HEADER_W: f32 = 210.0;

fn clip_grid(ui: &mut egui::Ui, m: &mut Model, actions: &mut Vec<Action>) {
    let spacing = 6.0;
    let cell_w = ((ui.available_width() - HEADER_W - spacing * COLUMNS as f32) / COLUMNS as f32)
        .clamp(60.0, 220.0);
    let thumb_h = cell_w * 9.0 / 16.0;
    let cell_h = thumb_h + 20.0;

    // Column triggers.
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = spacing;
        ui.add_sized([HEADER_W, 24.0], egui::Label::new(""));
        for c in 0..COLUMNS {
            let lit = (0..LAYERS).any(|l| m.layers[l].active == Some(c));
            let b = egui::Button::new(
                egui::RichText::new(format!("Column {}", c + 1)).color(if lit {
                    BG
                } else {
                    Color32::WHITE
                }),
            )
            .fill(if lit { ACCENT } else { CELL });
            if ui
                .add_sized([cell_w, 24.0], b)
                .on_hover_text(format!(
                    "Play column {} on every layer (key {})",
                    c + 1,
                    c + 1
                ))
                .clicked()
            {
                actions.push(Action::TriggerColumn(c));
            }
        }
    });
    ui.add_space(4.0);

    // Layers, top of the stack first.
    for l in (0..LAYERS).rev() {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = spacing;
            layer_header(ui, m, actions, l, cell_h);
            for c in 0..COLUMNS {
                clip_slot(ui, m, actions, l, c, vec2(cell_w, cell_h), thumb_h);
            }
        });
        ui.add_space(spacing);
    }
}

fn layer_header(ui: &mut egui::Ui, m: &mut Model, actions: &mut Vec<Action>, l: usize, h: f32) {
    let layer = &mut m.deck.layers[l];
    let playing = m.layers[l].active.is_some();
    egui::Frame::new()
        .fill(PANEL)
        .corner_radius(4)
        .inner_margin(6)
        .stroke(Stroke::new(1.0, if playing { ACCENT } else { CELL }))
        .show(ui, |ui| {
            ui.set_width(HEADER_W - 12.0 - 2.0);
            ui.set_height(h - 12.0 - 2.0);
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&layer.name).strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Stop")
                            .on_hover_text("Stop this layer")
                            .clicked()
                        {
                            actions.push(Action::StopLayer(l));
                        }
                        let b = ui
                            .selectable_label(layer.bypass, "B")
                            .on_hover_text("Bypass: hide this layer without stopping it");
                        if b.clicked() {
                            layer.bypass = !layer.bypass;
                            m.deck_dirty = true;
                        }
                    });
                });
                ui.spacing_mut().slider_width = HEADER_W - 70.0;
                if ui
                    .add(egui::Slider::new(&mut layer.opacity, 0.0..=1.0).show_value(true))
                    .on_hover_text("Opacity")
                    .changed()
                {
                    m.deck_dirty = true;
                }
                egui::ComboBox::from_id_salt(("blend", l))
                    .selected_text(layer.blend.name())
                    .width(HEADER_W - 24.0)
                    .show_ui(ui, |ui| {
                        for mode in BlendMode::ALL {
                            if ui
                                .selectable_value(&mut layer.blend, mode, mode.name())
                                .changed()
                            {
                                m.deck_dirty = true;
                            }
                        }
                    });
            });
        });
}

fn clip_slot(
    ui: &mut egui::Ui,
    m: &mut Model,
    actions: &mut Vec<Action>,
    l: usize,
    c: usize,
    size: Vec2,
    thumb_h: f32,
) {
    let path = m.deck.clip(l, c).cloned();
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let active = m.layers[l].active == Some(c);
    let hovering_drop = resp.dnd_hover_payload::<Payload>().is_some();
    let p = ui.painter();
    p.rect_filled(rect, 4, if path.is_some() { CELL } else { CELL_EMPTY });

    let thumb_rect =
        Rect::from_min_size(rect.min + vec2(3.0, 3.0), vec2(size.x - 6.0, thumb_h - 6.0));
    if let Some(path) = &path {
        let thumb = m.thumbs.get(path).cloned().unwrap_or_default();
        paint_thumb(ui, thumb_rect, &thumb);
        let name_pos = pos2(rect.min.x + 5.0, rect.max.y - 17.0);
        let galley = ui.painter().layout_no_wrap(
            file_name(path),
            egui::FontId::proportional(12.0),
            if active { ACCENT } else { Color32::WHITE },
        );
        ui.painter()
            .with_clip_rect(rect.shrink(2.0))
            .galley(name_pos, galley, Color32::WHITE);
        resp.dnd_set_drag_payload(Payload::Slot(l, c));
    } else {
        ui.painter().text(
            rect.center() - vec2(0.0, 6.0),
            egui::Align2::CENTER_CENTER,
            "+",
            egui::FontId::proportional(18.0),
            Color32::from_rgb(60, 66, 78),
        );
    }

    let stroke = if hovering_drop {
        Stroke::new(2.0, Color32::WHITE)
    } else if active {
        Stroke::new(2.0, ACCENT)
    } else if resp.hovered() {
        Stroke::new(1.0, MUTED)
    } else {
        Stroke::new(1.0, Color32::from_rgb(44, 49, 58))
    };
    ui.painter()
        .rect_stroke(rect, CornerRadius::same(4), stroke, StrokeKind::Inside);

    if let Some(payload) = resp.dnd_release_payload::<Payload>() {
        match payload.as_ref() {
            Payload::Library(p) => actions.push(Action::Assign(l, c, p.clone())),
            Payload::Slot(fl, fc) if (*fl, *fc) != (l, c) => {
                actions.push(Action::Move((*fl, *fc), (l, c)))
            }
            _ => {}
        }
    } else if resp.clicked() && path.is_some() {
        actions.push(Action::Trigger(l, c));
    }
    let resp = match &path {
        Some(p) => resp.on_hover_text(format!(
            "{}\nClick to play on {}. Drag to move. Right-click to remove.",
            p.display(),
            m.deck.layers[l].name
        )),
        None => resp,
    };
    if path.is_some() {
        resp.context_menu(|ui| {
            if ui.button("Play").clicked() {
                actions.push(Action::Trigger(l, c));
                ui.close();
            }
            if ui.button("Remove from slot").clicked() {
                actions.push(Action::Remove(l, c));
                ui.close();
            }
        });
    }
}

// ---- Runtime state -----------------------------------------------------------

struct LayerRt {
    renderer: ClipRenderer,
    target: OffscreenTarget,
    player: Option<ClipPlayer>,
}

struct Studio {
    device: wgpu::Device,
    queue: wgpu::Queue,
    control: WindowSurface,
    output: Option<(WindowSurface, Blitter)>,
    monitors: Vec<MonitorHandle>,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    compositor: Compositor,
    layers: Vec<LayerRt>,
    thumb_renderer: ClipRenderer,
    thumb_targets: Vec<OffscreenTarget>,
    thumb_queue: VecDeque<PathBuf>,
    model: Model,
    deck_path: Option<PathBuf>,
    last_save: Instant,
    frames: u32,
    fps_since: Instant,
}

impl Studio {
    fn new(el: &ActiveEventLoop, args: &UiArgs) -> Result<Self> {
        let control_window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("Bitchboy")
                    .with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0)),
            )?,
        );
        let output_window = if args.no_output {
            None
        } else {
            Some(Arc::new(
                el.create_window(
                    Window::default_attributes()
                        .with_title("Bitchboy output")
                        .with_inner_size(winit::dpi::LogicalSize::new(960.0, 540.0)),
                )?,
            ))
        };

        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(el.owned_display_handle()),
            ));
        let control_surface = instance.create_surface(control_window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&control_surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .context("no usable GPU found")?;
        let info = adapter.get_info();
        let gpu_name = info.name.clone();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("bitchboy"),
                required_features: ClipRenderer::wanted_features(&adapter),
                ..Default::default()
            }))?;
        log::info!("GPU: {} ({:?})", info.name, info.backend);

        // The interface never needs to wait for vsync; the output does.
        let control = WindowSurface::configure(
            control_surface,
            control_window.clone(),
            &adapter,
            &device,
            wgpu::PresentMode::AutoNoVsync,
        )?;
        let output = match output_window {
            Some(w) => {
                let s = instance.create_surface(w.clone())?;
                let ws =
                    WindowSurface::configure(s, w, &adapter, &device, wgpu::PresentMode::Fifo)?;
                let blit = Blitter::new(&device, ws.config.format);
                Some((ws, blit))
            }
            None => None,
        };

        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(visuals());
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*control_window,
            Some(control_window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let mut egui_renderer = egui_wgpu::Renderer::new(
            &device,
            control.config.format,
            egui_wgpu::RendererOptions::default(),
        );

        let compositor = Compositor::new(&device, COMP_SIZE);
        let comp_tex = egui_renderer.register_native_texture(
            &device,
            &compositor.target.view,
            wgpu::FilterMode::Linear,
        );
        let layers = (0..LAYERS)
            .map(|i| LayerRt {
                renderer: ClipRenderer::new_layer(&device),
                target: OffscreenTarget::new(&device, COMP_SIZE, &format!("layer {}", i + 1)),
                player: None,
            })
            .collect();

        let deck_path = args.deck.clone().or_else(Deck::default_path);
        let deck = match &deck_path {
            Some(p) if p.exists() => Deck::load(p).unwrap_or_else(|e| {
                log::warn!("{e:#}; starting with an empty deck");
                Deck::default()
            }),
            _ => Deck::default(),
        };
        let monitors: Vec<MonitorHandle> = el.available_monitors().collect();
        let monitor_names = monitors
            .iter()
            .enumerate()
            .map(|(i, m)| describe(i, m))
            .collect();

        let mut studio = Self {
            thumb_renderer: ClipRenderer::new_layer(&device),
            device,
            queue,
            control,
            output,
            monitors,
            egui_ctx,
            egui_state,
            egui_renderer,
            compositor,
            layers,
            thumb_targets: Vec::new(),
            thumb_queue: VecDeque::new(),
            model: Model {
                library_input: deck
                    .library
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                deck,
                deck_dirty: false,
                library: Vec::new(),
                thumbs: HashMap::new(),
                layers: vec![LayerStatus::default(); LAYERS],
                monitors: monitor_names,
                output: None,
                has_output: !args.no_output,
                comp_tex,
                ui_fps: 0.0,
                gpu_name,
                status: String::new(),
            },
            deck_path,
            last_save: Instant::now(),
            frames: 0,
            fps_since: Instant::now(),
        };
        let folder = args
            .folder
            .clone()
            .or_else(|| studio.model.deck.library.clone());
        if let Some(f) = folder {
            studio.load_library(f);
        }
        studio.queue_deck_thumbs();
        Ok(studio)
    }

    fn save_deck(&mut self) {
        if let Some(p) = &self.deck_path
            && let Err(e) = self.model.deck.save(p)
        {
            log::warn!("could not save the deck to {}: {e:#}", p.display());
        }
        self.model.deck_dirty = false;
        self.last_save = Instant::now();
    }

    fn queue_thumb(&mut self, p: &Path) {
        if !self.model.thumbs.contains_key(p) && !self.thumb_queue.iter().any(|q| q == p) {
            self.thumb_queue.push_back(p.to_path_buf());
        }
    }

    fn queue_deck_thumbs(&mut self) {
        let paths: Vec<PathBuf> = self
            .model
            .deck
            .layers
            .iter()
            .flat_map(|l| l.clips.iter().flatten().cloned())
            .collect();
        for p in paths {
            self.queue_thumb(&p);
        }
    }

    fn load_library(&mut self, folder: PathBuf) {
        match collect_clips(std::slice::from_ref(&folder)) {
            Ok(clips) => {
                self.model.status = format!("{} clips in {}", clips.len(), folder.display());
                self.model.library_input = folder.display().to_string();
                self.model.deck.library = Some(folder);
                self.model.deck_dirty = true;
                for c in &clips {
                    self.queue_thumb(c);
                }
                self.model.library = clips;
            }
            Err(e) => self.model.status = format!("Can't open that folder: {e:#}"),
        }
    }

    /// Make one thumbnail per frame so the interface stays responsive.
    fn make_one_thumb(&mut self) {
        let Some(path) = self.thumb_queue.pop_front() else {
            return;
        };
        let view = match open_clip(&path).and_then(|mut src| {
            let info = src.info().clone();
            let frame = src.decode(0)?;
            Ok((info, frame))
        }) {
            Ok((info, frame)) => {
                self.thumb_renderer
                    .upload(&self.device, &self.queue, &frame);
                let target = OffscreenTarget::new(&self.device, THUMB_SIZE, "thumbnail");
                let mut enc = self.device.create_command_encoder(&Default::default());
                self.thumb_renderer
                    .draw(&self.queue, &mut enc, &target.view, THUMB_SIZE);
                self.queue.submit([enc.finish()]);
                let tex = self.egui_renderer.register_native_texture(
                    &self.device,
                    &target.view,
                    wgpu::FilterMode::Linear,
                );
                self.thumb_targets.push(target);
                let codec = info
                    .codec
                    .split(" (")
                    .next()
                    .unwrap_or(&info.codec)
                    .to_string();
                ThumbView {
                    tex: Some(tex),
                    label: format!(
                        "{codec} · {}×{} · {:.0} fps",
                        info.width, info.height, info.fps
                    ),
                    error: None,
                }
            }
            Err(e) => {
                log::warn!("{}: {e:#}", path.display());
                ThumbView {
                    tex: None,
                    label: "can't read this file".into(),
                    error: Some(format!("{e:#}")),
                }
            }
        };
        self.model.thumbs.insert(path, view);
    }

    fn trigger(&mut self, l: usize, c: usize) {
        let Some(path) = self.model.deck.clip(l, c).cloned() else {
            return;
        };
        let rt = &mut self.layers[l];
        rt.player = None;
        match open_clip(&path) {
            Ok(src) => {
                rt.player = Some(ClipPlayer::start(src));
                rt.renderer.clear();
                self.model.layers[l] = LayerStatus {
                    active: Some(c),
                    ..Default::default()
                };
            }
            Err(e) => {
                rt.renderer.clear();
                self.model.layers[l] = LayerStatus {
                    active: None,
                    error: Some(format!("{}: {e:#}", file_name(&path))),
                    ..Default::default()
                };
            }
        }
    }

    fn stop(&mut self, l: usize) {
        self.layers[l].player = None;
        self.layers[l].renderer.clear();
        self.model.layers[l] = LayerStatus::default();
    }

    fn set_output(&mut self, target: Option<usize>) {
        let Some((ws, _)) = &self.output else {
            return;
        };
        match target.and_then(|n| self.monitors.get(n).cloned()) {
            Some(m) => {
                ws.window
                    .set_fullscreen(Some(Fullscreen::Borderless(Some(m))));
                ws.window.set_cursor_visible(false);
                self.model.output = target;
            }
            None => {
                ws.window.set_fullscreen(None);
                ws.window.set_cursor_visible(true);
                self.model.output = None;
            }
        }
    }

    fn apply(&mut self, action: Action) {
        let deck = &mut self.model.deck;
        match action {
            Action::Trigger(l, c) => self.trigger(l, c),
            Action::TriggerColumn(c) => {
                for l in 0..LAYERS {
                    if self.model.deck.clip(l, c).is_some() {
                        self.trigger(l, c);
                    }
                }
            }
            Action::StopLayer(l) => self.stop(l),
            Action::StopAll => (0..LAYERS).for_each(|l| self.stop(l)),
            Action::Assign(l, c, p) => {
                deck.layers[l].clips[c] = Some(p.clone());
                self.model.deck_dirty = true;
                self.queue_thumb(&p);
            }
            Action::Move(from, to) => {
                let a = deck.layers[from.0].clips[from.1].take();
                let b = deck.layers[to.0].clips[to.1].take();
                deck.layers[to.0].clips[to.1] = a;
                deck.layers[from.0].clips[from.1] = b;
                self.model.deck_dirty = true;
                // A playing clip keeps playing; its highlight follows it.
                for (l, c) in [from, to] {
                    if self.model.layers[l].active == Some(c) {
                        self.stop(l);
                    }
                }
            }
            Action::Remove(l, c) => {
                deck.layers[l].clips[c] = None;
                self.model.deck_dirty = true;
                if self.model.layers[l].active == Some(c) {
                    self.stop(l);
                }
            }
            Action::LoadLibrary(p) => self.load_library(p),
            Action::FillGrid => {
                let lib = self.model.library.clone();
                let n = self.model.deck.fill_empty(&lib);
                self.model.status = format!("Put {n} clips into empty slots.");
                self.model.deck_dirty = true;
            }
            Action::ClearGrid => {
                for l in 0..LAYERS {
                    self.stop(l);
                    self.model.deck.layers[l].clips = vec![None; COLUMNS];
                }
                self.model.deck_dirty = true;
            }
            Action::Output(t) => self.set_output(t),
        }
    }

    fn frame(&mut self) {
        // New frames from every playing layer.
        for (l, rt) in self.layers.iter_mut().enumerate() {
            if let Some(p) = &mut rt.player {
                if let Some(d) = p.poll() {
                    rt.renderer.upload(&self.device, &self.queue, &d.frame);
                    self.model.layers[l].decode_ms = d.decode_ms;
                }
                self.model.layers[l].dropped = p.stats.dropped;
                if let Some(e) = &p.error {
                    self.model.layers[l].error = Some(e.clone());
                }
            }
        }

        // The interface.
        let raw = self.egui_state.take_egui_input(&self.control.window);
        let mut actions = Vec::new();
        let model = &mut self.model;
        let mut out = self
            .egui_ctx
            .run_ui(raw, |ui| draw_ui(ui, model, &mut actions));
        self.egui_state
            .handle_platform_output(&self.control.window, out.platform_output);
        for a in actions {
            self.apply(a);
        }
        self.make_one_thumb();

        let mut enc = self.device.create_command_encoder(&Default::default());

        // Layers, then the composition.
        for rt in &self.layers {
            if rt.renderer.has_frame() {
                rt.renderer
                    .draw(&self.queue, &mut enc, &rt.target.view, COMP_SIZE);
            }
        }
        let inputs: Vec<LayerInput> = self
            .layers
            .iter()
            .zip(&self.model.deck.layers)
            .filter(|(rt, st)| rt.renderer.has_frame() && !st.bypass)
            .map(|(rt, st)| LayerInput {
                view: &rt.target.view,
                opacity: st.opacity,
                blend: st.blend,
            })
            .collect();
        self.compositor.compose(
            &self.device,
            &self.queue,
            &mut enc,
            &inputs,
            self.model.deck.master,
        );

        // The output window.
        let mut presents = Vec::new();
        if let Some((ws, blit)) = &mut self.output
            && let Some(frame) = ws.acquire(&self.device)
        {
            let view = frame.texture.create_view(&Default::default());
            blit.draw(
                &self.device,
                &self.queue,
                &mut enc,
                &self.compositor.target,
                &view,
                ws.size(),
            );
            presents.push((ws.window.clone(), frame));
        }

        // The control window.
        let ppp = out.pixels_per_point;
        let jobs = self.egui_ctx.tessellate(out.shapes, ppp);
        for (id, deltas) in &out.textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.control.config.width, self.control.config.height],
            pixels_per_point: ppp,
        };
        let extra =
            self.egui_renderer
                .update_buffers(&self.device, &self.queue, &mut enc, &jobs, &screen);
        if let Some(frame) = self.control.acquire(&self.device) {
            let view = frame.texture.create_view(&Default::default());
            {
                let mut pass = enc
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("egui"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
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
                    })
                    .forget_lifetime();
                self.egui_renderer.render(&mut pass, &jobs, &screen);
            }
            presents.push((self.control.window.clone(), frame));
        }
        self.queue
            .submit(extra.into_iter().chain(std::iter::once(enc.finish())));
        for (window, frame) in presents {
            window.pre_present_notify();
            self.queue.present(frame);
        }
        for id in &out.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        out.textures_delta.clear();

        if self.model.deck_dirty && self.last_save.elapsed().as_secs_f32() > 1.0 {
            self.save_deck();
        }
        self.frames += 1;
        let secs = self.fps_since.elapsed().as_secs_f32();
        if secs >= 1.0 {
            self.model.ui_fps = self.frames as f32 / secs;
            self.frames = 0;
            self.fps_since = Instant::now();
        }
    }
}

fn describe(i: usize, m: &MonitorHandle) -> String {
    let s = m.size();
    format!(
        "{}: {} {}×{}",
        i + 1,
        m.name().unwrap_or_else(|| "display".into()),
        s.width,
        s.height
    )
}

fn visuals() -> egui::Visuals {
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = Color32::from_rgb(12, 13, 16);
    v.selection.bg_fill = Color32::from_rgb(0, 120, 140);
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    v.widgets.inactive.bg_fill = CELL;
    v.widgets.inactive.weak_bg_fill = CELL;
    v
}

// ---- Event loop ----------------------------------------------------------------

struct App {
    args: UiArgs,
    studio: Option<Studio>,
    fatal: Option<anyhow::Error>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.studio.is_some() {
            return;
        }
        match Studio::new(el, &self.args) {
            Ok(s) => {
                s.control.window.request_redraw();
                self.studio = Some(s);
            }
            Err(e) => {
                self.fatal = Some(e);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.studio else {
            return;
        };
        if id == s.control.window.id() {
            let resp = s.egui_state.on_window_event(&s.control.window, &event);
            match event {
                WindowEvent::CloseRequested => {
                    s.save_deck();
                    el.exit();
                }
                WindowEvent::Resized(size) => s.control.resize(&s.device, size.width, size.height),
                WindowEvent::RedrawRequested => s.frame(),
                _ => {}
            }
            if resp.repaint {
                s.control.window.request_redraw();
            }
        } else if let Some((ws, _)) = &mut s.output
            && id == ws.window.id()
        {
            match event {
                WindowEvent::CloseRequested => {
                    s.output = None;
                    s.model.has_output = false;
                    s.model.output = None;
                }
                WindowEvent::Resized(size) => ws.resize(&s.device, size.width, size.height),
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            logical_key,
                            state: ElementState::Pressed,
                            ..
                        },
                    ..
                } => match logical_key.as_ref() {
                    Key::Named(NamedKey::Escape) => s.set_output(None),
                    Key::Character("f" | "F") => {
                        let target = if s.model.output.is_some() {
                            None
                        } else {
                            let current = ws.window.current_monitor();
                            Some(
                                s.monitors
                                    .iter()
                                    .position(|m| Some(m) == current.as_ref())
                                    .unwrap_or(0),
                            )
                        };
                        s.set_output(target);
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        // Video plays continuously, so draw continuously.
        if let Some(s) = &self.studio {
            s.control.window.request_redraw();
        }
    }
}
