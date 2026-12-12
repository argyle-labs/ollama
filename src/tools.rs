use plugin_toolkit::logging::Redacted;
use plugin_toolkit::prelude::*;
use plugin_toolkit::secrets::{self, MissingSecret};
use std::time::Duration;

use crate::api::{openai_base_url, validate_base_url, LoadedModel, Model, Ollama};
use crate::{endpoint_db, EndpointEntry, EndpointRow};

pub const PROVIDER: &str = "ollama";

/// A registered instance resolved to what a client needs.
#[derive(Debug)]
pub struct Instance {
    pub name: String,
    pub origin: String,
    pub api_key: Option<Redacted<String>>,
}

impl Instance {
    fn client(&self) -> Result<Ollama> {
        Ollama::new(
            &self.origin,
            self.api_key.as_ref().map(|k| k.expose().as_str()),
        )
    }

    fn aggregate_client(&self) -> Result<Ollama> {
        Ollama::with_timeout(
            &self.origin,
            self.api_key.as_ref().map(|k| k.expose().as_str()),
            AGGREGATE_TIMEOUT,
        )
    }
}

fn api_key(name: &str) -> Result<Option<Redacted<String>>> {
    match secrets::resolve_scoped(PROVIDER, name, "api_key") {
        Ok(key) => Ok(Some(Redacted::new(key.expose_secret().clone()))),
        Err(e) if e.downcast_ref::<MissingSecret>().is_some() => Ok(None),
        Err(e) => Err(e),
    }
}

fn instance(row: EndpointRow) -> Result<Instance> {
    Ok(Instance {
        api_key: api_key(&row.name)?,
        name: row.name,
        origin: row.base_url,
    })
}

fn enabled_rows() -> Result<Vec<EndpointRow>> {
    let mut rows: Vec<EndpointRow> = endpoint_db::list()?
        .into_iter()
        .filter(|r| r.enabled)
        .collect();
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(rows)
}

/// Every enabled instance; a row whose key fails to resolve carries the error
/// instead of failing the whole fleet.
fn enabled_instances() -> Result<Vec<std::result::Result<Instance, InstanceModels>>> {
    Ok(enabled_rows()?
        .into_iter()
        .map(|row| {
            let (name, origin) = (row.name.clone(), row.base_url.clone());
            instance(row).map_err(|e| InstanceModels {
                instance: name,
                base_url: openai_base_url(&origin),
                models: Vec::new(),
                error: Some(format!("resolving api_key: {e:#}")),
            })
        })
        .collect())
}

fn entry(row: &EndpointRow) -> Result<EndpointEntry> {
    Ok(EndpointEntry {
        name: row.name.clone(),
        base_url: row.base_url.clone(),
        has_api_key: secrets::exists(
            secrets::scoped_name(PROVIDER, &row.name, "api_key")?.as_str(),
        )?,
        routes: row.routes.clone(),
        enabled: row.enabled,
    })
}

fn checked(base_url: &str) -> Result<String> {
    validate_base_url(base_url).map_err(|reason| anyhow!("invalid base_url: {reason}"))
}

#[orca_struct(args)]
pub struct CreateArgs {
    #[orca(description = "Instance name.")]
    #[arg(long)]
    pub name: String,
    #[orca(
        description = "Instance origin, `https://<fqdn>[:port]`. The OpenAI-compatible API is `<origin>/v1`."
    )]
    #[arg(long)]
    pub base_url: String,
    #[orca(description = "Bearer token the instance's proxy requires, if any.")]
    #[arg(long)]
    pub api_key: Option<String>,
    #[orca(
        description = "Reachable path(s), tried in order. Repeatable: `--route kind=url` or a JSON object. e.g. `--route lan=http://10.0.0.5:8989`."
    )]
    #[arg(long = "route", value_parser = route::parse_route, action = clap::ArgAction::Append)]
    #[serde(default)]
    pub routes: Vec<Route>,
}

#[orca_struct]
pub struct EndpointOutput {
    pub endpoint: EndpointEntry,
}

#[orca_tool(
    id = "01a267d5-3186-7bd4-b9ba-34a2ac2b6c35",
    domain = "ollama",
    verb = "create",
    description = "Register an Ollama instance."
)]
async fn ollama_create(args: CreateArgs, _ctx: &ToolCtx) -> Result<EndpointOutput> {
    plugin_toolkit::runtime::validate_endpoint_name(&args.name)?;
    let row = EndpointRow {
        name: args.name,
        base_url: checked(&args.base_url)?,
        api_key: args.api_key.filter(|k| !k.is_empty()),
        routes: Routes::from(args.routes),
        enabled: true,
    };
    endpoint_db::insert(&row)
        .map_err(|e| plugin_toolkit::runtime::map_insert_conflict(e, PROVIDER, &row.name))?;
    if let Err(e) = endpoint_db::store_secrets(&row) {
        return Err(match endpoint_db::remove(&row.name) {
            Ok(_) => e,
            Err(rb) => anyhow!("{e:#}; rollback of row also failed: {rb:#}"),
        });
    }
    Ok(EndpointOutput {
        endpoint: entry(&row)?,
    })
}

#[orca_struct(args)]
pub struct UpdateArgs {
    #[orca(description = "Instance name.")]
    #[arg(long)]
    pub name: String,
    #[orca(description = "New origin, `https://<fqdn>[:port]`.")]
    #[arg(long)]
    pub base_url: Option<String>,
    #[orca(description = "New bearer token.")]
    #[arg(long)]
    pub api_key: Option<String>,
    #[orca(
        description = "Replace the reachable-path set. Repeatable: `--route kind=url` or a JSON object. Omit to leave routes unchanged."
    )]
    #[arg(long = "route", value_parser = route::parse_route, action = clap::ArgAction::Append)]
    #[serde(default)]
    pub routes: Vec<Route>,
    #[arg(long)]
    pub enabled: Option<bool>,
}

#[orca_struct]
pub struct UpdateOutput {
    pub endpoint: EndpointEntry,
    pub applied: Vec<String>,
}

#[orca_tool(
    id = "01a267d5-3186-77c0-b675-7f9b63a8a95b",
    domain = "ollama",
    verb = "update",
    description = "Change a registered Ollama instance."
)]
async fn ollama_update(args: UpdateArgs, _ctx: &ToolCtx) -> Result<UpdateOutput> {
    plugin_toolkit::runtime::validate_endpoint_name(&args.name)?;
    let mut row = endpoint_db::get(&args.name)?
        .ok_or_else(|| plugin_toolkit::runtime::missing_row_error(PROVIDER, &args.name))?;
    let mut applied = Vec::new();
    if let Some(url) = &args.base_url {
        row.base_url = checked(url)?;
        applied.push("base_url".to_string());
    }
    if let Some(key) = args.api_key.filter(|k| !k.is_empty()) {
        row.api_key = Some(key);
        applied.push("api_key".to_string());
    }
    if !args.routes.is_empty() {
        row.routes = Routes::from(args.routes);
        applied.push("routes".to_string());
    }
    if let Some(v) = args.enabled {
        row.enabled = v;
        applied.push("enabled".to_string());
    }
    if applied.is_empty() {
        bail!("no fields to update; pass at least one flag");
    }
    if !endpoint_db::update(&row)? {
        bail!("update reported no row change for `{}`", row.name);
    }
    endpoint_db::store_secrets(&row)?;
    Ok(UpdateOutput {
        endpoint: entry(&row)?,
        applied,
    })
}

#[orca_struct]
#[derive(Debug, Clone, PartialEq)]
pub struct InstanceModels {
    pub instance: String,
    pub base_url: String,
    pub models: Vec<Model>,
    pub error: Option<String>,
}

/// Per-instance budget when fanning out. `http.request` is a synchronous
/// round-trip on the plugin's single capability socket, so instances are
/// queried one after another and the total is bounded by N x this, enforced
/// core-side via `timeout_ms`.
const AGGREGATE_TIMEOUT: Duration = Duration::from_secs(5);

/// Query every instance; one instance failing is reported in its row.
pub async fn models_by_instance(instances: &[Instance]) -> Vec<InstanceModels> {
    let mut out = Vec::with_capacity(instances.len());
    for inst in instances {
        let (models, error) = match async { inst.aggregate_client()?.models().await }.await {
            Ok(m) => (m, None),
            Err(e) => (Vec::new(), Some(format!("{e:#}"))),
        };
        out.push(InstanceModels {
            instance: inst.name.clone(),
            base_url: openai_base_url(&inst.origin),
            models,
            error,
        });
    }
    out
}

#[orca_struct]
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderModels {
    pub provider: String,
    pub base_url: String,
    pub models: Vec<String>,
}

/// Per-instance OpenAI-compatible provider list for the core LLM-provider
/// seam to consume. Instances that fail to answer are omitted.
pub async fn provider_models(instances: &[Instance]) -> Vec<ProviderModels> {
    models_by_instance(instances)
        .await
        .into_iter()
        .filter(|i| i.error.is_none())
        .map(|i| ProviderModels {
            provider: format!("{PROVIDER}-{}", i.instance),
            base_url: i.base_url,
            models: i.models.into_iter().map(|m| m.id).collect(),
        })
        .collect()
}

/// [`provider_models`] over every enabled registered instance.
pub async fn published_providers() -> Result<Vec<ProviderModels>> {
    let instances: Vec<Instance> = enabled_instances()?.into_iter().flatten().collect();
    Ok(provider_models(&instances).await)
}

#[orca_struct(args)]
pub struct ModelsArgs {
    #[orca(description = "Instance name. Omit to query every enabled instance.")]
    #[arg(long)]
    pub name: Option<String>,
}

#[orca_struct]
pub struct ModelsOutput {
    pub instances: Vec<InstanceModels>,
}

#[orca_tool(
    id = "01a267d5-3186-779a-955e-42a1d17e6403",
    domain = "ollama",
    verb = "models.list",
    role = "read",
    description = "Models pulled on one instance, or on every enabled instance."
)]
async fn ollama_models_list(args: ModelsArgs, _ctx: &ToolCtx) -> Result<ModelsOutput> {
    match &args.name {
        Some(name) => {
            let inst = instance(endpoint_db::require(name)?)?;
            let models = inst.client()?.models().await?;
            Ok(ModelsOutput {
                instances: vec![InstanceModels {
                    instance: inst.name,
                    base_url: openai_base_url(&inst.origin),
                    models,
                    error: None,
                }],
            })
        }
        None => {
            let mut out = Vec::new();
            for inst in enabled_instances()? {
                match inst {
                    Ok(inst) => out.extend(models_by_instance(&[inst]).await),
                    Err(row) => out.push(row),
                }
            }
            Ok(ModelsOutput { instances: out })
        }
    }
}

#[orca_struct]
#[derive(Debug, Clone, PartialEq)]
pub struct Status {
    pub instance: String,
    pub base_url: String,
    pub version: String,
    pub loaded: Vec<LoadedModel>,
}

pub async fn status(inst: &Instance) -> Result<Status> {
    let client = inst.client()?;
    Ok(Status {
        instance: inst.name.clone(),
        base_url: openai_base_url(&inst.origin),
        version: client.version().await?,
        loaded: client.loaded().await?,
    })
}

#[orca_struct(args)]
pub struct StatusArgs {
    #[orca(description = "Instance name.")]
    #[arg(long)]
    pub name: String,
}

#[orca_tool(
    id = "01a267d5-3186-7b1d-a2b9-973f1a1303fa",
    domain = "ollama",
    verb = "status",
    role = "read",
    description = "Ollama version and currently loaded models on one instance."
)]
async fn ollama_status(args: StatusArgs, _ctx: &ToolCtx) -> Result<Status> {
    status(&instance(endpoint_db::require(&args.name)?)?).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use plugin_toolkit::serde_json::{self, json, Value};
    use std::sync::{Arc, Mutex};

    type Reply = Option<(u16, String)>;

    fn serve<F: FnOnce()>(
        route: impl Fn(&str) -> Reply + 'static,
        body: F,
    ) -> Vec<(String, String)> {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        plugin_toolkit::capsink::with_cap_sink(
            Box::new(move |cap: &str, req: &str| {
                assert_eq!(cap, "http.request");
                let req: Value = serde_json::from_str(req).unwrap();
                let url = req["url"].as_str().unwrap().to_string();
                log.lock()
                    .unwrap()
                    .push((url.clone(), req["headers"].to_string()));
                let (status, body) = route(&url).unwrap_or((404, "Not Found".into()));
                Ok(
                    plugin_toolkit::serde_json::to_string(&plugin_toolkit::abi::HttpResponse {
                        status,
                        headers: vec![],
                        body: body.into_bytes(),
                    })
                    .unwrap(),
                )
            }),
            body,
        );
        let out = seen.lock().unwrap().clone();
        out
    }

    fn block<T>(f: impl std::future::Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    fn inst(name: &str, origin: &str, key: Option<&str>) -> Instance {
        Instance {
            name: name.into(),
            origin: origin.into(),
            api_key: key.map(|k| Redacted::new(k.to_string())),
        }
    }

    fn tags() -> String {
        json!({"models": [{
            "name": "qwen2.5-coder:7b",
            "size": 4683087332u64,
            "modified_at": "2026-11-01T10:00:00Z",
            "details": {"family": "qwen2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}
        }, {
            "name": "llama3.1:8b",
            "size": 4920753328u64,
            "modified_at": "2026-10-01T10:00:00Z",
            "details": {}
        }]})
        .to_string()
    }

    #[test]
    fn create_and_update_store_normalized_origin() {
        assert_eq!(
            checked("HTTPS://A.Example.COM.:8443/").unwrap(),
            "https://a.example.com:8443"
        );
    }

    #[test]
    fn models_parse_tags_details() {
        let mut got = None;
        let calls = serve(
            |url| (url == "https://a.example.com/api/tags").then(|| (200, tags())),
            || {
                got = Some(block(
                    inst("a", "https://a.example.com", Some("k-123"))
                        .client()
                        .unwrap()
                        .models(),
                ))
            },
        );
        let models = got.unwrap().unwrap();
        assert_eq!(
            models[0],
            Model {
                id: "qwen2.5-coder:7b".into(),
                size: 4683087332,
                modified: "2026-11-01T10:00:00Z".into(),
                family: Some("qwen2".into()),
                parameter_size: Some("7.6B".into()),
                quantization: Some("Q4_K_M".into()),
            }
        );
        assert_eq!(models[1].family, None);
        assert!(calls[0].1.contains("Bearer k-123"), "{}", calls[0].1);
    }

    #[test]
    fn status_reads_version_and_loaded() {
        let mut got = None;
        serve(
            |url| match url {
                "https://a.example.com/api/version" => Some((200, r#"{"version":"0.5.7"}"#.into())),
                "https://a.example.com/api/ps" => Some((
                    200,
                    json!({"models": [{"name": "llama3.1:8b", "size": 6000, "size_vram": 5000,
                                       "expires_at": "2026-12-01T00:05:00Z"}]})
                    .to_string(),
                )),
                _ => None,
            },
            || got = Some(block(status(&inst("a", "https://a.example.com", None)))),
        );
        let s = got.unwrap().unwrap();
        assert_eq!(s.version, "0.5.7");
        assert_eq!(s.base_url, "https://a.example.com/v1");
        assert_eq!(
            s.loaded,
            vec![LoadedModel {
                id: "llama3.1:8b".into(),
                size: 6000,
                size_vram: 5000,
                expires_at: Some("2026-12-01T00:05:00Z".into()),
            }]
        );
    }

    #[test]
    fn debug_never_prints_api_key() {
        let out = format!(
            "{:?}",
            inst("a", "https://a.example.com", Some("sk-secret-9"))
        );
        assert!(!out.contains("sk-secret-9"), "{out}");
    }

    #[test]
    fn aggregate_error_never_contains_api_key() {
        let mut got = None;
        serve(
            |_| Some((401, "unauthorized".into())),
            || {
                got = Some(block(models_by_instance(&[inst(
                    "a",
                    "https://a.example.com",
                    Some("sk-secret-9"),
                )])))
            },
        );
        let err = got.unwrap()[0].error.clone().unwrap();
        assert!(err.contains("HTTP 401"), "{err}");
        assert!(!err.contains("sk-secret-9"), "{err}");
    }

    #[test]
    fn http_error_is_reported() {
        let mut got = None;
        serve(
            |_| Some((500, "boom".into())),
            || got = Some(block(status(&inst("a", "https://a.example.com", None)))),
        );
        let err = format!("{:#}", got.unwrap().unwrap_err());
        assert!(err.contains("HTTP 500 boom"), "{err}");
    }

    #[test]
    fn aggregate_tags_rows_and_keeps_going_on_error() {
        let mut got = None;
        serve(
            |url| (url == "https://a.example.com/api/tags").then(|| (200, tags())),
            || {
                got = Some(block(models_by_instance(&[
                    inst("willow", "https://a.example.com", None),
                    inst("bragi", "https://b.example.com", None),
                ])))
            },
        );
        let rows = got.unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].instance, "willow");
        assert_eq!(rows[0].base_url, "https://a.example.com/v1");
        assert_eq!(rows[0].models.len(), 2);
        assert_eq!(rows[0].error, None);
        assert_eq!(rows[1].instance, "bragi");
        assert!(rows[1].models.is_empty());
        assert!(rows[1].error.as_deref().unwrap().contains("HTTP 404"));
    }

    #[test]
    fn aggregate_bounds_each_instance_and_reports_timeouts() {
        let budgets = Arc::new(Mutex::new(Vec::new()));
        let log = budgets.clone();
        let mut got = None;
        plugin_toolkit::capsink::with_cap_sink(
            Box::new(move |_: &str, req: &str| {
                let req: Value = serde_json::from_str(req).unwrap();
                log.lock().unwrap().push(req["timeout_ms"].as_u64());
                if req["url"] == "https://good.example.com/api/tags" {
                    return Ok(plugin_toolkit::serde_json::to_string(
                        &plugin_toolkit::abi::HttpResponse {
                            status: 200,
                            headers: vec![],
                            body: tags().into_bytes(),
                        },
                    )
                    .unwrap());
                }
                Err("\u{1e}http_timeout\u{1e}request timed out after 5000ms".into())
            }),
            || {
                got = Some(block(models_by_instance(&[
                    inst("slow1", "https://slow1.example.com", None),
                    inst("good", "https://good.example.com", None),
                    inst("slow2", "https://slow2.example.com", None),
                ])))
            },
        );
        assert_eq!(*budgets.lock().unwrap(), vec![Some(5000); 3]);
        let rows = got.unwrap();
        let names: Vec<_> = rows.iter().map(|r| r.instance.as_str()).collect();
        assert_eq!(names, ["slow1", "good", "slow2"]);
        assert_eq!(rows[1].models.len(), 2);
        assert_eq!(rows[1].error, None);
        for row in [&rows[0], &rows[2]] {
            assert!(row.models.is_empty());
            let err = row.error.as_deref().unwrap();
            assert!(err.contains("timed out"), "{err}");
        }
    }

    #[test]
    fn single_instance_keeps_the_full_budget() {
        let mut out = None;
        plugin_toolkit::capsink::with_cap_sink(
            Box::new(|_: &str, req: &str| {
                let req: Value = serde_json::from_str(req).unwrap();
                Err(format!("budget={}", req["timeout_ms"]))
            }),
            || {
                out = Some(block(
                    inst("a", "https://a.example.com", None)
                        .client()
                        .unwrap()
                        .models(),
                ))
            },
        );
        let err = format!("{:#}", out.unwrap().unwrap_err());
        assert!(err.contains("budget=30000"), "{err}");
    }

    #[test]
    fn provider_models_names_each_instance() {
        let mut got = None;
        serve(
            |url| (url == "https://a.example.com/api/tags").then(|| (200, tags())),
            || {
                got = Some(block(provider_models(&[
                    inst("willow", "https://a.example.com", None),
                    inst("bragi", "https://b.example.com", None),
                ])))
            },
        );
        assert_eq!(
            got.unwrap(),
            vec![ProviderModels {
                provider: "ollama-willow".into(),
                base_url: "https://a.example.com/v1".into(),
                models: vec!["qwen2.5-coder:7b".into(), "llama3.1:8b".into()],
            }]
        );
    }

    #[derive(Default)]
    struct Store {
        rows: Vec<plugin_toolkit::abi::DbRow>,
        secrets: std::collections::HashMap<String, String>,
        sealed: Vec<String>,
        http: std::collections::HashMap<String, String>,
    }

    fn handle(store: &mut Store, cap: &str, req: &str) -> std::result::Result<String, String> {
        use plugin_toolkit::abi::{DbOp, DbReply, DbValue, SecretOp, SecretReply};
        let reply = match cap {
            "db.op" => {
                let mut reply = DbReply::default();
                match serde_json::from_str(req).map_err(|e| e.to_string())? {
                    DbOp::List { .. } => reply.rows = store.rows.clone(),
                    DbOp::Get { key_col, key, .. } => {
                        let key = DbValue::Text(key);
                        reply.rows = store
                            .rows
                            .iter()
                            .filter(|r| r.get(&key_col) == Some(&key))
                            .cloned()
                            .collect()
                    }
                    DbOp::Insert { row, .. } => {
                        if store.rows.iter().any(|r| r.get("name") == row.get("name")) {
                            return Err("UNIQUE constraint failed: endpoints.name".into());
                        }
                        store.rows.push(row);
                        reply.affected = 1;
                    }
                    DbOp::Update { key_col, row, .. } => {
                        if let Some(r) = store
                            .rows
                            .iter_mut()
                            .find(|r| r.get(&key_col) == row.get(&key_col))
                        {
                            *r = row;
                            reply.affected = 1;
                        }
                    }
                    DbOp::Delete { key_col, key, .. } => {
                        let key = DbValue::Text(key);
                        let before = store.rows.len();
                        store.rows.retain(|r| r.get(&key_col) != Some(&key));
                        reply.affected = (before - store.rows.len()) as u64;
                    }
                    other => return Err(format!("unexpected db op {}", other.kind())),
                }
                serde_json::to_string(&reply)
            }
            "secret.op" => {
                let mut reply = SecretReply::default();
                let op: SecretOp = serde_json::from_str(req).map_err(|e| e.to_string())?;
                if let SecretOp::Set { name, .. } | SecretOp::Get { name } = &op {
                    if store.sealed.iter().any(|s| name.contains(s.as_str())) {
                        return Err("vault sealed".into());
                    }
                }
                match op {
                    SecretOp::Set { name, value, .. } => {
                        store.secrets.insert(name, value);
                    }
                    SecretOp::Get { name } => reply.value = store.secrets.get(&name).cloned(),
                    SecretOp::Exists { name } => reply.found = store.secrets.contains_key(&name),
                    SecretOp::Delete { name } => {
                        store.secrets.remove(&name);
                    }
                }
                serde_json::to_string(&reply)
            }
            "http.request" => {
                let req: Value = serde_json::from_str(req).map_err(|e| e.to_string())?;
                let url = req["url"].as_str().unwrap_or_default();
                let (status, body) = match store.http.get(url) {
                    Some(b) => (200, b.clone()),
                    None => (404, "Not Found".to_string()),
                };
                return Ok(plugin_toolkit::serde_json::to_string(
                    &plugin_toolkit::abi::HttpResponse {
                        status,
                        headers: vec![],
                        body: body.into_bytes(),
                    },
                )
                .unwrap());
            }
            other => return Err(format!("unexpected capability {other}")),
        };
        reply.map_err(|e| e.to_string())
    }

    fn with_store<R>(store: &Arc<Mutex<Store>>, body: impl FnOnce() -> R) -> R {
        let s = store.clone();
        plugin_toolkit::capsink::with_cap_sink(
            Box::new(move |cap: &str, req: &str| handle(&mut s.lock().unwrap(), cap, req)),
            body,
        )
    }

    fn ctx() -> ToolCtx {
        use plugin_toolkit::contract::config::{Config, Model};
        ToolCtx::new(Arc::new(Config {
            anthropic_api_key: None,
            lmstudio_url: String::new(),
            ollama_url: String::new(),
            default_model: Model::LMStudio {
                id: String::new(),
                url: String::new(),
            },
            app_dir: std::env::temp_dir(),
            memory_root: std::env::temp_dir(),
            db_path: std::env::temp_dir().join("orca-ollama-test.db"),
            ports: Default::default(),
        }))
    }

    fn routes(specs: &[&str]) -> Vec<Route> {
        specs
            .iter()
            .map(|s| route::parse_route(s).unwrap())
            .collect()
    }

    fn create(name: &str, specs: &[&str]) -> CreateArgs {
        CreateArgs {
            name: name.into(),
            base_url: "https://gpu.example.com".into(),
            api_key: None,
            routes: routes(specs),
        }
    }

    fn row(name: &str, base_url: &str) -> EndpointRow {
        EndpointRow {
            name: name.into(),
            base_url: base_url.into(),
            api_key: None,
            routes: Default::default(),
            enabled: true,
        }
    }

    #[test]
    fn create_stores_routes() {
        let store = Arc::new(Mutex::new(Store::default()));
        let want = Routes::from(routes(&["lan=http://10.0.0.5:11434"]));
        let out = with_store(&store, || {
            block(ollama_create(
                create("gpu", &["lan=http://10.0.0.5:11434"]),
                &ctx(),
            ))
            .unwrap()
        });
        assert_eq!(out.endpoint.routes, want);
        let stored = with_store(&store, || endpoint_db::get("gpu"))
            .unwrap()
            .unwrap();
        assert_eq!(stored.routes, want);
    }

    #[test]
    fn update_applies_routes_in_generated_order() {
        let store = Arc::new(Mutex::new(Store::default()));
        let want = Routes::from(routes(&["wg=http://10.9.0.5:11434"]));
        let out = with_store(&store, || {
            block(ollama_create(create("gpu", &[]), &ctx())).unwrap();
            block(ollama_update(
                UpdateArgs {
                    name: "gpu".into(),
                    base_url: Some("https://gpu2.example.com".into()),
                    api_key: Some("k".into()),
                    routes: routes(&["wg=http://10.9.0.5:11434"]),
                    enabled: Some(false),
                },
                &ctx(),
            ))
            .unwrap()
        });
        assert_eq!(out.applied, ["base_url", "api_key", "routes", "enabled"]);
        assert_eq!(out.endpoint.routes, want);
        let stored = with_store(&store, || endpoint_db::get("gpu"))
            .unwrap()
            .unwrap();
        assert_eq!(stored.routes, want);
    }

    #[test]
    fn update_rejects_invalid_name() {
        let store = Arc::new(Mutex::new(Store::default()));
        let err = with_store(&store, || {
            block(ollama_update(
                UpdateArgs {
                    name: "Bad Name".into(),
                    enabled: Some(true),
                    ..Default::default()
                },
                &ctx(),
            ))
        });
        let Err(err) = err else {
            panic!("bad name accepted")
        };
        assert!(err.to_string().contains("invalid endpoint name"), "{err}");
    }

    #[test]
    fn create_keeps_store_error_when_rollback_fails() {
        use plugin_toolkit::abi::{DbOp, DbReply};
        let err = plugin_toolkit::capsink::with_cap_sink(
            Box::new(|cap: &str, req: &str| match cap {
                "db.op" => match serde_json::from_str(req).map_err(|e| e.to_string())? {
                    DbOp::Insert { .. } => serde_json::to_string(&DbReply {
                        affected: 1,
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string()),
                    _ => Err("delete exploded".into()),
                },
                "secret.op" => Err("vault sealed".into()),
                other => Err(format!("unexpected capability {other}")),
            }),
            || {
                block(ollama_create(
                    CreateArgs {
                        name: "gpu".into(),
                        base_url: "https://gpu.example.com".into(),
                        api_key: Some("k".into()),
                        routes: vec![],
                    },
                    &ctx(),
                ))
                .err()
                .expect("create must fail")
            },
        );
        let msg = format!("{err:#}");
        assert!(
            err.chain().any(|c| c.to_string().contains("vault sealed")),
            "{msg}"
        );
        assert!(msg.contains("rollback of row also failed"), "{msg}");
        assert!(msg.contains("delete exploded"), "{msg}");
    }

    #[test]
    fn fleet_survives_one_instance_secret_failure() {
        let store = Arc::new(Mutex::new(Store {
            sealed: vec![".bragi.".into()],
            http: [("https://a.example.com/api/tags".to_string(), tags())].into(),
            ..Default::default()
        }));
        with_store(&store, || {
            endpoint_db::insert(&row("bragi", "https://b.example.com")).unwrap();
            endpoint_db::insert(&row("willow", "https://a.example.com")).unwrap();
        });
        let (listed, providers) = with_store(&store, || {
            let listed = block(ollama_models_list(
                ModelsArgs { name: None },
                &plugin_toolkit::tool_manifest::minimal_ctx(),
            ));
            let providers = block(published_providers());
            let single = block(ollama_models_list(
                ModelsArgs {
                    name: Some("bragi".into()),
                },
                &plugin_toolkit::tool_manifest::minimal_ctx(),
            ));
            assert!(format!("{:#}", single.err().unwrap()).contains("vault sealed"));
            (listed.unwrap().instances, providers.unwrap())
        });
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].instance, "bragi");
        assert!(listed[0].models.is_empty());
        assert!(listed[0].error.as_deref().unwrap().contains("vault sealed"));
        assert_eq!(listed[1].instance, "willow");
        assert_eq!(listed[1].models.len(), 2);
        assert_eq!(listed[1].error, None);
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].provider, "ollama-willow");
    }

    fn create_err(store: &Arc<Mutex<Store>>, args: CreateArgs) -> String {
        let err = with_store(store, || block(ollama_create(args, &ctx())))
            .err()
            .expect("create must fail");
        format!("{err:#}")
    }

    #[test]
    fn create_rejects_invalid_base_url() {
        let store = Arc::new(Mutex::new(Store::default()));
        let msg = create_err(
            &store,
            CreateArgs {
                base_url: "ftp://gpu.example.com".into(),
                ..create("gpu", &[])
            },
        );
        assert!(msg.contains("invalid base_url"), "{msg}");
        assert!(store.lock().unwrap().rows.is_empty());
    }

    #[test]
    fn create_normalizes_base_url() {
        let store = Arc::new(Mutex::new(Store::default()));
        let out = with_store(&store, || {
            block(ollama_create(
                CreateArgs {
                    base_url: "https://GPU.Example.com/".into(),
                    ..create("gpu", &[])
                },
                &ctx(),
            ))
            .unwrap()
        });
        assert_eq!(out.endpoint.base_url, "https://gpu.example.com");
    }

    #[test]
    fn create_duplicate_name_maps_to_conflict() {
        let store = Arc::new(Mutex::new(Store::default()));
        with_store(&store, || {
            block(ollama_create(create("gpu", &[]), &ctx())).unwrap()
        });
        let msg = create_err(&store, create("gpu", &[]));
        assert!(
            msg.contains("ollama endpoint 'gpu' already exists; use ollama.update"),
            "{msg}"
        );
        assert_eq!(store.lock().unwrap().rows.len(), 1);
    }

    #[test]
    fn create_rolls_back_row_when_secret_store_fails() {
        let store = Arc::new(Mutex::new(Store {
            sealed: vec![".gpu.".into()],
            ..Default::default()
        }));
        let msg = create_err(
            &store,
            CreateArgs {
                api_key: Some("k".into()),
                ..create("gpu", &[])
            },
        );
        assert!(msg.contains("vault sealed"), "{msg}");
        assert!(!msg.contains("rollback of row also failed"), "{msg}");
        assert!(store.lock().unwrap().rows.is_empty());
    }

    #[test]
    fn update_applies_only_given_fields() {
        let store = Arc::new(Mutex::new(Store::default()));
        let out = with_store(&store, || {
            block(ollama_create(create("gpu", &[]), &ctx())).unwrap();
            block(ollama_update(
                UpdateArgs {
                    name: "gpu".into(),
                    enabled: Some(false),
                    ..Default::default()
                },
                &ctx(),
            ))
            .unwrap()
        });
        assert_eq!(out.applied, ["enabled"]);
        assert!(!out.endpoint.enabled);
        assert_eq!(out.endpoint.base_url, "https://gpu.example.com");
    }

    #[test]
    fn update_rejects_invalid_base_url() {
        let store = Arc::new(Mutex::new(Store::default()));
        let err = with_store(&store, || {
            block(ollama_create(create("gpu", &[]), &ctx())).unwrap();
            block(ollama_update(
                UpdateArgs {
                    name: "gpu".into(),
                    base_url: Some("not a url".into()),
                    ..Default::default()
                },
                &ctx(),
            ))
            .err()
            .expect("update must fail")
        });
        assert!(format!("{err:#}").contains("invalid base_url"), "{err:#}");
    }

    #[test]
    fn update_refuses_empty_change() {
        let store = Arc::new(Mutex::new(Store::default()));
        let err = with_store(&store, || {
            block(ollama_create(create("gpu", &[]), &ctx())).unwrap();
            block(ollama_update(
                UpdateArgs {
                    name: "gpu".into(),
                    api_key: Some(String::new()),
                    ..Default::default()
                },
                &ctx(),
            ))
            .err()
            .expect("update must fail")
        });
        assert!(err.to_string().contains("no fields to update"), "{err}");
    }

    #[test]
    fn models_list_missing_instance_is_not_found() {
        let store = Arc::new(Mutex::new(Store::default()));
        let err = with_store(&store, || {
            block(ollama_models_list(
                ModelsArgs {
                    name: Some("ghost".into()),
                },
                &ctx(),
            ))
            .err()
            .expect("missing instance must fail")
        });
        assert!(
            format!("{err:#}").contains("ollama endpoint 'ghost' not registered"),
            "{err:#}"
        );
    }
}
