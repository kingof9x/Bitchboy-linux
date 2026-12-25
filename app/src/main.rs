//! bitchboy: Linux-native clip player for the Bitchboy controller.
//!
//! Milestone 1: play HAP and DXV natively (and anything else through ffmpeg)
//! fullscreen at the display's refresh rate.

mod play;
mod tools;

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
    command: Command,
}

#[derive(Subcommand)]
enum Command {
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
    match Cli::parse().command {
        Command::Play(args) => play::run(args),
        Command::Probe { paths } => tools::probe(&paths),
        Command::Bench {
            paths,
            frames,
            cpu_expand,
        } => tools::bench(&paths, frames, cpu_expand),
        Command::Displays => play::list_displays(),
    }
}
