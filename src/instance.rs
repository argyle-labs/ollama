use plugin_toolkit::anyhow::{anyhow, Result};
use plugin_toolkit::contract::config::OrcaEnv;
use plugin_toolkit::instances::{instances, InstanceConfig, PluginInstance};
use plugin_toolkit::prelude::orca;
use plugin_toolkit::secrets::get_required;
use plugin_toolkit::tool_manifest::minimal_ctx;

use crate::api::{validate_base_url, Ollama};
use crate::PROVIDER;

#[orca::object]
pub struct OllamaInstance {
    pub base_url: String,
}

impl InstanceConfig for OllamaInstance {
    const PLUGIN: &'static str = PROVIDER;
}

pub struct Connected {
    pub name: String,
    pub client: Ollama,
}

pub fn enabled() -> Result<Vec<PluginInstance<OllamaInstance>>> {
    let mut ctx = minimal_ctx(OrcaEnv::default());
    ctx.set_plugin_principal(PROVIDER);
    let mut all: Vec<_> = instances::<OllamaInstance>(&ctx)?
        .into_iter()
        .filter(|i| i.enabled)
        .collect();
    all.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(all)
}

pub fn connect(instance: &PluginInstance<OllamaInstance>) -> Result<Connected> {
    let origin = validate_base_url(&instance.config.base_url)
        .map_err(|reason| anyhow!("instance `{}`: {reason}", instance.name))?;
    let api_key = instance
        .secrets
        .get("api_key")
        .map(|decl| get_required(&decl.path.to_string()))
        .transpose()?;
    Ok(Connected {
        name: instance.name.clone(),
        client: Ollama::new(&origin, api_key)?,
    })
}

pub fn named(name: &str) -> Result<Connected> {
    let all = enabled()?;
    let instance = all
        .iter()
        .find(|i| i.name == name)
        .ok_or_else(|| anyhow!("no enabled ollama instance `{name}`"))?;
    connect(instance)
}
