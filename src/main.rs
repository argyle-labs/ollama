plugin_toolkit::instrument::bootstrap!();
use ollama::{Gpu, OllamaServiceBackend};
use plugin_toolkit::plugin::PluginServer;

fn main() -> plugin_toolkit::anyhow::Result<()> {
    PluginServer::named(ollama::PROVIDER, plugin_toolkit::plugin_version!())
        .service(
            OllamaServiceBackend::new(ollama::PROVIDER).with_gpu(
                Gpu::from_setting(std::env::var("OLLAMA_GPU").ok().as_deref())
                    .map_err(plugin_toolkit::anyhow::Error::msg)?,
            ),
        )
        .model_backend(ollama::model::OllamaModels)
        .instance_config::<ollama::instance::OllamaInstance>()
        .serve()
}
