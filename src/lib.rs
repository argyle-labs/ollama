//! ollama service backend — Local LLM runner.
//!
//! Implements `ServiceBackend` so the generic `service.*` tools
//! (deploy/backup/restore/configure/status/connect/sync) drive ollama, and
//! registers many named Ollama instances, each reached by its https origin.
//! The only orca dep is `plugin-toolkit`. See orca/docs/PLUGIN-PROGRAM.md.
#![allow(clippy::disallowed_types)]

pub mod api;
pub mod tools;

use plugin_toolkit::clap;

use std::time::Duration;

use plugin_toolkit::serde::Deserialize;
use plugin_toolkit::service::{
    BoxFuture, EnvVar, Mount, Routes, Runtime, ServiceBackend, ServiceCapability, ServiceError,
    ServiceStatus, WorkloadSpec,
};

use crate::api::{Ollama, PullError};

pub const PORT: u16 = 11434;
pub const DATA_PATH: &str = "/root/.ollama";
pub const IMAGE: &str = "ollama/ollama";
pub const ROCM_IMAGE: &str = "ollama/ollama:rocm";
const KEEP_ALIVE: &str = "5m";
const PULL_TIMEOUT: Duration = Duration::from_secs(60 * 60);

/// GPU vendor of the deploy host. The toolkit exposes no host GPU facts, so
/// this is set by the operator rather than detected.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Gpu {
    #[default]
    None,
    Amd,
    Nvidia,
}

impl Gpu {
    /// Parse the `OLLAMA_GPU` setting; unset means [`Gpu::None`].
    pub fn from_setting(value: Option<&str>) -> Result<Self, String> {
        match value {
            None => Ok(Gpu::None),
            Some(v) => {
                <Gpu as clap::ValueEnum>::from_str(v, true).map_err(|e| format!("OLLAMA_GPU: {e}"))
            }
        }
    }

    pub fn image(self) -> &'static str {
        match self {
            Gpu::Amd => ROCM_IMAGE,
            Gpu::None | Gpu::Nvidia => IMAGE,
        }
    }
}

/// `service.configure` payload: models to pull onto the instance.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(crate = "plugin_toolkit::serde", deny_unknown_fields)]
pub struct OllamaConfig {
    #[serde(default)]
    pub models: Vec<ModelName>,
}

/// A non-blank model reference such as `llama3.1:8b`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(crate = "plugin_toolkit::serde", try_from = "String")]
pub struct ModelName(String);

impl TryFrom<String> for ModelName {
    type Error = String;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        if name.trim().is_empty() {
            return Err("model name must not be blank".to_string());
        }
        Ok(Self(name))
    }
}

impl std::fmt::Display for ModelName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// ollama backend. Holds the provider name and host GPU vendor; per-instance
/// endpoint comes from the `Routes` the generic `service.*` tools hand each op.
#[derive(Debug, Clone)]
pub struct OllamaBackend {
    provider: &'static str,
    gpu: Gpu,
}

impl OllamaBackend {
    pub fn new(provider: &'static str) -> Self {
        Self {
            provider,
            gpu: Gpu::None,
        }
    }

    pub fn with_gpu(mut self, gpu: Gpu) -> Self {
        self.gpu = gpu;
        self
    }
}

// TODO(orca#1292): pass the GPU devices (/dev/kfd + /dev/dri for amd, the
// nvidia runtime for nvidia) once WorkloadSpec can carry devices.
/// `<lan_v4 ip>:<port>:11434`. The API is unauthenticated, so it is bound to
/// the LAN address only; with no IP `lan_v4` route there is nothing safe to bind.
fn publish(routes: &Routes) -> Result<String, ServiceError> {
    let lan = routes.find_kind("lan_v4").ok_or_else(|| {
        ServiceError::Other("ollama needs a lan_v4 route to bind its API to".to_string())
    })?;
    let ip = lan
        .value
        .parse::<std::net::Ipv4Addr>()
        .ok()
        .filter(|ip| !(ip.is_unspecified() || ip.is_multicast() || ip.is_broadcast()))
        .ok_or_else(|| {
            ServiceError::Other(format!(
                "ollama lan_v4 route host `{}` is not a unicast IPv4 address",
                lan.value
            ))
        })?;
    Ok(format!("{ip}:{}:{PORT}", lan.port.unwrap_or(PORT)))
}

pub fn workload(gpu: Gpu, instance: &str, routes: &Routes) -> Result<WorkloadSpec, ServiceError> {
    let env = |key: &str, value: String| EnvVar {
        key: key.to_string(),
        value,
    };
    Ok(WorkloadSpec {
        name: instance.to_string(),
        image: Some(gpu.image().to_string()),
        env: vec![
            env("OLLAMA_HOST", format!("0.0.0.0:{PORT}")),
            env("OLLAMA_KEEP_ALIVE", KEEP_ALIVE.to_string()),
        ],
        mounts: vec![Mount::bind(format!("/opt/{instance}/ollama"), DATA_PATH)],
        ports: vec![publish(routes)?],
    })
}

fn client(routes: &Routes, timeout: Option<Duration>) -> Result<Ollama, ServiceError> {
    let url = routes.primary_url();
    if url.is_empty() {
        return Err(ServiceError::Other(
            "ollama instance has no route".to_string(),
        ));
    }
    let made = match timeout {
        Some(t) => Ollama::with_timeout(&url, None, t),
        None => Ollama::new(&url, None),
    };
    made.map_err(|e| ServiceError::Other(e.to_string()))
}

/// Pulls in order and stops at the first failure, naming what was pulled,
/// the model that failed and what was never attempted.
pub async fn apply_config(routes: &Routes, config: &str) -> Result<(), ServiceError> {
    let config: OllamaConfig = plugin_toolkit::serde_json::from_str(config)
        .map_err(|e| ServiceError::Other(format!("invalid ollama config: {e}")))?;
    let client = client(routes, Some(PULL_TIMEOUT))?;
    for (i, model) in config.models.iter().enumerate() {
        let Err(err) = client.pull(&model.0).await else {
            continue;
        };
        let (reason, caller_error) = match err {
            PullError::UnknownModel(m) => (m, true),
            PullError::Failed(m) => (m, false),
        };
        let list = |names: &[ModelName]| {
            names
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let msg = format!(
            "pull of `{model}` failed: {reason}; pulled: [{}]; not attempted: [{}]",
            list(&config.models[..i]),
            list(&config.models[i + 1..]),
        );
        return Err(if caller_error {
            ServiceError::Other(msg)
        } else {
            ServiceError::Transport(msg)
        });
    }
    Ok(())
}

pub async fn health(routes: &Routes) -> Result<ServiceStatus, ServiceError> {
    let status = match client(routes, None)?.models().await {
        Ok(models) => ServiceStatus {
            healthy: true,
            detail: format!("{} models", models.len()),
            ..Default::default()
        },
        Err(e) => ServiceStatus {
            healthy: false,
            detail: e.to_string(),
            ..Default::default()
        },
    };
    Ok(status)
}

impl ServiceBackend for OllamaBackend {
    fn provider(&self) -> &str {
        self.provider
    }

    /// Container runtimes only: the workload is an OCI image.
    fn runtimes(&self) -> Vec<Runtime> {
        vec![Runtime::Docker, Runtime::Podman]
    }

    fn capabilities(&self) -> Vec<ServiceCapability> {
        vec![
            ServiceCapability::Deploy,
            ServiceCapability::Backup,
            ServiceCapability::Restore,
            ServiceCapability::Configure,
            ServiceCapability::Status,
        ]
    }

    fn default_port(&self) -> u16 {
        PORT
    }

    /// In-workload paths holding config/data. This is ALL ollama declares for
    /// backup — the generic pluggable backup snapshots these.
    fn data_paths(&self) -> Vec<String> {
        vec![DATA_PATH.to_string()]
    }

    fn workload_spec<'a>(
        &'a self,
        runtime: Runtime,
        instance: &'a str,
        routes: &'a Routes,
    ) -> BoxFuture<'a, Result<WorkloadSpec, ServiceError>> {
        Box::pin(async move {
            match runtime {
                Runtime::Docker | Runtime::Podman => workload(self.gpu, instance, routes),
                other => Err(ServiceError::Unsupported(
                    format!("workload_spec({})", other.as_str()),
                    self.provider.to_string(),
                )),
            }
        })
    }

    fn configure<'a>(
        &'a self,
        _instance: &'a str,
        routes: &'a Routes,
        config: &'a str,
    ) -> BoxFuture<'a, Result<(), ServiceError>> {
        Box::pin(apply_config(routes, config))
    }

    fn status<'a>(
        &'a self,
        _instance: &'a str,
        routes: &'a Routes,
    ) -> BoxFuture<'a, Result<ServiceStatus, ServiceError>> {
        Box::pin(health(routes))
    }
}

#[plugin_toolkit::endpoint_resource(plugin = "ollama", skip = "create,update")]
pub struct OllamaEndpoint {
    pub name: String,
    pub base_url: String,
    #[secret]
    pub api_key: Option<String>,
    pub enabled: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    use plugin_toolkit::serde_json::{self, json, Value};
    use plugin_toolkit::service::Route;
    use std::sync::{Arc, Mutex};

    type Seen = Vec<(String, String, Value)>;

    fn serve<T>(
        route: impl Fn(&str, &str) -> (u16, String) + 'static,
        body: impl FnOnce() -> T,
    ) -> (T, Seen) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let mut out = None;
        plugin_toolkit::capsink::with_cap_sink(
            Box::new(move |cap: &str, req: &str| {
                assert_eq!(cap, "http.request");
                let req: Value = serde_json::from_str(req).unwrap();
                let method = req["method"].as_str().unwrap_or_default().to_string();
                let url = req["url"].as_str().unwrap().to_string();
                let sent = req["body"]
                    .as_array()
                    .map(|b| {
                        b.iter()
                            .map(|x| x.as_u64().unwrap() as u8)
                            .collect::<Vec<_>>()
                    })
                    .and_then(|b| serde_json::from_slice(&b).ok())
                    .unwrap_or(Value::Null);
                log.lock()
                    .unwrap()
                    .push((method.clone(), url.clone(), sent));
                let (status, body) = route(&method, &url);
                Ok(json!({"status": status, "headers": [], "body": body.into_bytes()}).to_string())
            }),
            || out = Some(body()),
        );
        let seen = seen.lock().unwrap().clone();
        (out.unwrap(), seen)
    }

    fn block<T>(f: impl std::future::Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    fn routes() -> Routes {
        vec![Route::new("lan_v4", "http", "10.0.0.5", Some(21434))].into()
    }

    #[test]
    fn declares_provider() {
        let b = OllamaBackend::new("ollama");
        assert_eq!(b.provider(), "ollama");
    }

    #[test]
    fn data_lives_in_root_ollama() {
        assert_eq!(
            OllamaBackend::new("ollama").data_paths(),
            vec!["/root/.ollama"]
        );
    }

    #[test]
    fn image_follows_gpu_vendor() {
        assert_eq!(Gpu::Amd.image(), "ollama/ollama:rocm");
        assert_eq!(Gpu::Nvidia.image(), "ollama/ollama");
        assert_eq!(Gpu::None.image(), "ollama/ollama");
        assert_eq!(Gpu::default(), Gpu::None);
    }

    #[test]
    fn docker_spec_is_the_ollama_workload() {
        let b = OllamaBackend::new("ollama").with_gpu(Gpu::Amd);
        let spec = block(b.workload_spec(Runtime::Docker, "llm", &routes())).unwrap();
        assert_eq!(spec.name, "llm");
        assert_eq!(spec.image.as_deref(), Some("ollama/ollama:rocm"));
        assert_eq!(spec.ports, vec!["10.0.0.5:21434:11434".to_string()]);
        let env: Vec<_> = spec
            .env
            .iter()
            .map(|e| (e.key.as_str(), e.value.as_str()))
            .collect();
        assert_eq!(
            env,
            vec![
                ("OLLAMA_HOST", "0.0.0.0:11434"),
                ("OLLAMA_KEEP_ALIVE", "5m")
            ]
        );
        assert_eq!(spec.mounts.len(), 1);
        assert_eq!(spec.mounts[0].source, "/opt/llm/ollama");
        assert_eq!(spec.mounts[0].target, "/root/.ollama");
    }

    #[test]
    fn podman_defaults_port_and_plain_image() {
        let b = OllamaBackend::new("ollama");
        let routes: Routes = vec![Route::new("lan_v4", "http", "10.0.0.7", None)].into();
        let spec = block(b.workload_spec(Runtime::Podman, "ollama", &routes)).unwrap();
        assert_eq!(spec.image.as_deref(), Some("ollama/ollama"));
        assert_eq!(spec.ports, vec!["10.0.0.7:11434:11434".to_string()]);
    }

    #[test]
    fn refuses_to_publish_on_all_interfaces() {
        let b = OllamaBackend::new("ollama");
        let fqdn: Routes = vec![Route::new("lan_v4", "http", "ollama.lan", Some(11434))].into();
        let none = Routes::new();
        let any: Routes = vec![Route::new("lan_v4", "http", "0.0.0.0", Some(11434))].into();
        for (routes, want) in [
            (fqdn, "not a unicast IPv4 address"),
            (any, "not a unicast IPv4 address"),
            (none, "needs a lan_v4 route"),
        ] {
            let err = block(b.workload_spec(Runtime::Docker, "ollama", &routes)).unwrap_err();
            assert!(err.to_string().contains(want), "{err}");
        }
    }

    #[test]
    fn lxc_and_vm_are_unsupported() {
        let b = OllamaBackend::new("ollama");
        for rt in [Runtime::Lxc, Runtime::Vm] {
            let err = block(b.workload_spec(rt, "ollama", &routes())).unwrap_err();
            assert!(matches!(err, ServiceError::Unsupported(..)), "{err}");
        }
    }

    #[test]
    fn status_reads_tags() {
        let (st, seen) = serve(
            |_, _| {
                (
                    200,
                    json!({"models": [{"name": "a"}, {"name": "b"}]}).to_string(),
                )
            },
            || block(health(&routes())).unwrap(),
        );
        assert!(st.healthy);
        assert_eq!(st.detail, "2 models");
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].1, "http://10.0.0.5:21434/api/tags");
    }

    #[test]
    fn status_reports_unhealthy_on_http_error() {
        let (st, _) = serve(
            |_, _| (500, "boom".into()),
            || block(health(&routes())).unwrap(),
        );
        assert!(!st.healthy);
        assert!(st.detail.contains("HTTP 500"), "{}", st.detail);
    }

    #[test]
    fn status_without_route_is_an_error() {
        assert!(block(health(&Routes::new())).is_err());
    }

    #[test]
    fn configure_pulls_each_model() {
        let (res, seen) = serve(
            |_, _| (200, json!({"status": "success"}).to_string()),
            || {
                block(apply_config(
                    &routes(),
                    r#"{"models": ["llama3.1:8b", "qwen2.5-coder:7b"]}"#,
                ))
            },
        );
        res.unwrap();
        let pulled: Vec<_> = seen
            .iter()
            .map(|(m, u, b)| {
                (
                    m.as_str(),
                    u.as_str(),
                    b["model"].clone(),
                    b["stream"].clone(),
                )
            })
            .collect();
        let url = "http://10.0.0.5:21434/api/pull";
        assert_eq!(
            pulled,
            vec![
                ("POST", url, json!("llama3.1:8b"), json!(false)),
                ("POST", url, json!("qwen2.5-coder:7b"), json!(false)),
            ]
        );
    }

    #[test]
    fn configure_stops_on_failed_pull() {
        let (res, seen) = serve(
            |_, _| (404, "pull model manifest: file does not exist".into()),
            || block(apply_config(&routes(), r#"{"models": ["nope", "later"]}"#)),
        );
        let err = res.unwrap_err();
        assert!(matches!(err, ServiceError::Other(_)), "{err:?}");
        let err = err.to_string();
        assert!(err.contains("pull of `nope` failed"), "{err}");
        assert!(err.contains("HTTP 404"), "{err}");
        assert!(err.contains("pulled: []; not attempted: [later]"), "{err}");
        assert_eq!(seen.len(), 1);
    }

    #[test]
    fn configure_rejects_untyped_config() {
        let (res, seen) = serve(
            |_, _| (200, String::new()),
            || block(apply_config(&routes(), r#"{"model": "x"}"#)),
        );
        assert!(res
            .unwrap_err()
            .to_string()
            .contains("invalid ollama config"));
        assert!(seen.is_empty());
    }

    #[test]
    fn configure_rejects_blank_model_names() {
        for config in [
            r#"{"models": [""]}"#,
            r#"{"models": ["llama3.1:8b", "  "]}"#,
        ] {
            let (res, seen) = serve(
                |_, _| (200, String::new()),
                || block(apply_config(&routes(), config)),
            );
            let err = res.unwrap_err().to_string();
            assert!(err.contains("model name must not be blank"), "{err}");
            assert!(seen.is_empty());
        }
    }

    #[test]
    fn gpu_setting_parses() {
        assert_eq!(Gpu::from_setting(None), Ok(Gpu::None));
        assert_eq!(Gpu::from_setting(Some("amd")), Ok(Gpu::Amd));
        assert_eq!(Gpu::from_setting(Some("NVIDIA")), Ok(Gpu::Nvidia));
        assert_eq!(Gpu::from_setting(Some("none")), Ok(Gpu::None));
        let err = Gpu::from_setting(Some("intel")).unwrap_err();
        assert!(err.starts_with("OLLAMA_GPU:"), "{err}");
    }

    #[test]
    fn configure_reports_progress_when_a_later_pull_fails() {
        let calls = Arc::new(Mutex::new(0));
        let count = calls.clone();
        let (res, seen) = serve(
            move |_, _| {
                let mut n = count.lock().unwrap();
                *n += 1;
                match *n {
                    2 => (500, "disk full".into()),
                    _ => (200, json!({"status": "success"}).to_string()),
                }
            },
            || {
                block(apply_config(
                    &routes(),
                    r#"{"models": ["a", "b", "c", "d"]}"#,
                ))
            },
        );
        let err = res.unwrap_err();
        assert!(matches!(err, ServiceError::Transport(_)), "{err:?}");
        let err = err.to_string();
        assert!(err.contains("pull of `b` failed"), "{err}");
        assert!(err.contains("HTTP 500 disk full"), "{err}");
        assert!(err.contains("pulled: [a]; not attempted: [c, d]"), "{err}");
        assert_eq!(seen.len(), 2);
    }
}
