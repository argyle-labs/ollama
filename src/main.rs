//! Dynamic (subprocess) entrypoint for the ollama plugin.
//!
//! Builds the typed `Plugin` and serves it over the orca socket. The plugin is
//! a `[[bin]]`, owns no runtime, and reaches orca only through the socket.
plugin_toolkit::instrument::bootstrap!();
#[allow(unused_imports)]
use ollama::tools as _;
use ollama::{Gpu, OllamaBackend};
use plugin_toolkit::plugin::Plugin;

fn main() -> plugin_toolkit::anyhow::Result<()> {
    Plugin::named("ollama")
        .version(env!("CARGO_PKG_VERSION"))
        .tools(["ollama."])
        .service(
            OllamaBackend::new("ollama").with_gpu(
                Gpu::from_setting(std::env::var("OLLAMA_GPU").ok().as_deref())
                    .map_err(plugin_toolkit::anyhow::Error::msg)?,
            ),
        )
        .serve(&plugin_toolkit::tool_registry::INVENTORY_DISPATCHER)
}
