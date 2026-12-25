//! bitchboy: Linux-native clip player for the Bitchboy controller.
//!
//! Milestone 1: play HAP and DXV natively (and anything else through ffmpeg)
//! fullscreen at the display's refresh rate.

mod deck;
mod play;
mod tools;
mod ui;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "bitchboy",
    version,
    about = "Linux-native VJ clip player for the Bitchboy controller"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    ui: ui::UiArgs,
}

#[derive(Subcommand)]
enum Command {
    /// Open the interface (the default when no command is given).
    Ui(ui::UiArgs),
    /// Play clips fullscreen. Give files or folders (folders are searched for videos).
    Play(play::PlayArgs),
    /// Show the codec, size, frame rate and length of each clip.
    Probe {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
    },
    /// Decode clips as fast as possible without a window and report frames per second.
    Bench {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Frames to decode per clip (default: the whole clip).
        #[arg(long)]
        frames: Option<usize>,
        /// Also expand BC textures on the CPU, as on a GPU without BC support.
        #[arg(long)]
        cpu_expand: bool,
    },
    /// List connected displays and their numbers for `play --display`.
    Displays,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .format_timestamp(None)
    .init();
    let cli = Cli::parse();
    match cli.command {
        None => ui::run(cli.ui),
        Some(Command::Ui(args)) => ui::run(args),
        Some(Command::Play(args)) => play::run(args),
        Some(Command::Probe { paths }) => tools::probe(&paths),
        Some(Command::Bench {
            paths,
            frames,
            cpu_expand,
        }) => tools::bench(&paths, frames, cpu_expand),
        Some(Command::Displays) => play::list_displays(),
    }
}
