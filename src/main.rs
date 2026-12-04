//! Dynamic (subprocess) entrypoint for the ollama plugin.
//!
//! Builds the typed `Plugin` and serves it over the orca socket. The plugin is
//! a `[[bin]]`, owns no runtime, and reaches orca only through the socket.
plugin_toolkit::instrument::bootstrap!();
#[allow(unused_imports)]
use ollama::tools as _;
use ollama::{Gpu, OllamaBackend};
use plugin_toolkit::clap::ValueEnum;
use plugin_toolkit::plugin::Plugin;

/// Host GPU vendor from `OLLAMA_GPU` (none/amd/nvidia, default none).
fn gpu() -> plugin_toolkit::anyhow::Result<Gpu> {
    match std::env::var("OLLAMA_GPU") {
        Ok(v) => {
            Gpu::from_str(&v, true).map_err(|e| plugin_toolkit::anyhow::anyhow!("OLLAMA_GPU: {e}"))
        }
        Err(_) => Ok(Gpu::None),
    }
}

fn main() -> plugin_toolkit::anyhow::Result<()> {
    Plugin::named("ollama")
        .version(env!("CARGO_PKG_VERSION"))
        .tools(["ollama."])
        .service(OllamaBackend::new("ollama").with_gpu(gpu()?))
        .serve()
}
