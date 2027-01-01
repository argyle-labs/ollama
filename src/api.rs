use plugin_toolkit::api_client::ApiClientBuilder;
use plugin_toolkit::prelude::*;
use plugin_toolkit::reqwest::Client as HttpClient;
use plugin_toolkit::secrets::Secret;
use plugin_toolkit::serde::de::DeserializeOwned;
use std::net::IpAddr;
use std::time::Duration;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
pub const ERROR_EXCERPT: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PullError {
    UnknownModel(String),
    Failed(String),
}

pub struct Ollama {
    origin: String,
    api_key: Option<Secret<String>>,
    http: HttpClient,
}

#[orca::object(eq)]
pub struct OllamaModel {
    pub id: String,
    pub size: u64,
    pub modified: String,
    pub family: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
}

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
struct OllamaTags {
    #[orca(default)]
    models: Vec<TagModel>,
}

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
struct TagModel {
    name: String,
    #[orca(default)]
    size: u64,
    #[orca(default)]
    modified_at: String,
    #[orca(default)]
    details: Details,
}

#[orca::object(deserialize_only, no_schema, no_clone, default, rename_all = "snake_case")]
struct Details {
    family: Option<String>,
    parameter_size: Option<String>,
    quantization_level: Option<String>,
}

impl Ollama {
    pub fn new(origin: &str, api_key: Option<Secret<String>>) -> Result<Self> {
        Self::with_timeout(origin, api_key, REQUEST_TIMEOUT)
    }

    pub fn with_timeout(
        origin: &str,
        api_key: Option<Secret<String>>,
        timeout: Duration,
    ) -> Result<Self> {
        let api_key = api_key.filter(|k| !k.expose_secret().is_empty());
        let mut builder = ApiClientBuilder::new().timeout(timeout);
        if let Some(key) = &api_key {
            builder = builder.bearer(key);
        }
        Ok(Self {
            origin: origin.trim_end_matches('/').to_string(),
            api_key,
            http: builder.build()?,
        })
    }

    async fn read<T: DeserializeOwned>(
        &self,
        op: &str,
        req: plugin_toolkit::reqwest::RequestBuilder,
    ) -> Result<T> {
        let resp = req
            .send()
            .await
            .map_err(|e| anyhow!("{op}: {}", self.excerpt(&e.to_string())))?;
        let status = resp.status().as_u16();
        let body = resp
            .text()
            .await
            .map_err(|e| anyhow!("{op}: {}", self.excerpt(&e.to_string())))?;
        if !(200..300).contains(&status) {
            bail!("{op}: HTTP {status} {}", self.excerpt(&body));
        }
        plugin_toolkit::serde_json::from_str(&body)
            .map_err(|e| anyhow!("{op}: unexpected response: {e}"))
    }

    pub async fn pull(&self, model: &str) -> Result<(), PullError> {
        let op = format!("POST /api/pull {model}");
        let body = plugin_toolkit::serde_json::json!({"model": model, "stream": false});
        let resp = self
            .http
            .post(format!("{}/api/pull", self.origin))
            .json(&body)
            .send()
            .await
            .map_err(|e| PullError::Failed(format!("{op}: {}", self.excerpt(&e.to_string()))))?;
        let status = resp.status().as_u16();
        if (200..300).contains(&status) {
            return Ok(());
        }
        let body = resp.text().await.unwrap_or_default();
        let msg = format!("{op}: HTTP {status} {}", self.excerpt(&body));
        Err(if status == 404 {
            PullError::UnknownModel(msg)
        } else {
            PullError::Failed(msg)
        })
    }

    pub async fn models(&self) -> Result<Vec<OllamaModel>> {
        let req = self.http.get(format!("{}/api/tags", self.origin));
        let tags: OllamaTags = self.read("GET /api/tags", req).await?;
        Ok(tags
            .models
            .into_iter()
            .map(|m| OllamaModel {
                id: m.name,
                size: m.size,
                modified: m.modified_at,
                family: m.details.family,
                parameter_size: m.details.parameter_size,
                quantization: m.details.quantization_level,
            })
            .collect())
    }

    pub async fn chat_completion<T: DeserializeOwned>(
        &self,
        body: &plugin_toolkit::serde_json::Value,
    ) -> Result<T> {
        let req = self
            .http
            .post(format!("{}/v1/chat/completions", self.origin))
            .json(body);
        self.read("POST /v1/chat/completions", req).await
    }

    fn excerpt(&self, text: &str) -> String {
        let text = match &self.api_key {
            Some(key) => text.trim().replace(
                key.expose_secret().as_str(),
                plugin_toolkit::scrub::REDACTED,
            ),
            None => text.trim().to_string(),
        };
        let text = plugin_toolkit::logging::scrub(&text);
        text.char_indices()
            .nth(ERROR_EXCERPT)
            .map_or(&*text, |(i, _)| &text[..i])
            .to_string()
    }
}

pub fn validate_base_url(url: &str) -> Result<String, String> {
    let rest = url
        .split_once("://")
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("https"))
        .map(|(_, rest)| rest)
        .ok_or_else(|| format!("`{url}` must use the https scheme"))?;
    if url.chars().any(char::is_whitespace) {
        return Err(format!("`{url}` contains whitespace"));
    }
    if url.contains('?') || url.contains('#') {
        return Err(format!("`{url}` must not carry a query or fragment"));
    }
    let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    if !path.is_empty() && path != "/" {
        return Err(format!("`{url}` must be an origin with no path"));
    }
    if authority.contains('@') {
        return Err(format!("`{url}` must not carry credentials"));
    }
    if authority.starts_with('[') {
        return Err(format!("`{url}` uses an IP address, not an FQDN"));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, port)) => {
            let port = port
                .parse::<u16>()
                .map_err(|_| format!("`{url}` has an invalid port"))?;
            if port == 0 {
                return Err(format!("`{url}` has an invalid port"));
            }
            (h, Some(port))
        }
        None => (authority, None),
    };
    if host.parse::<IpAddr>().is_ok() {
        return Err(format!("`{url}` uses an IP address, not an FQDN"));
    }
    let host = host.strip_suffix('.').unwrap_or(host).to_ascii_lowercase();
    let labels: Vec<&str> = host.split('.').collect();
    let valid_label = |l: &&str| {
        !l.is_empty()
            && l.len() <= 63
            && !l.starts_with('-')
            && !l.ends_with('-')
            && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
    };
    if labels.len() < 2 || !labels.iter().all(valid_label) {
        return Err(format!("`{url}` host is not an FQDN"));
    }
    if labels
        .last()
        .is_some_and(|l| l.chars().all(|c| c.is_ascii_digit()))
    {
        return Err(format!("`{url}` uses an IP address, not an FQDN"));
    }
    Ok(match port {
        Some(port) => format!("https://{host}:{port}"),
        None => format!("https://{host}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_https_fqdn_origins() {
        assert_eq!(
            validate_base_url("https://ollama.scottkey.me/").unwrap(),
            "https://ollama.scottkey.me"
        );
        assert!(validate_base_url("https://ollama.example.com:8443").is_ok());
        assert_eq!(
            validate_base_url("https://ollama.example.com.").unwrap(),
            "https://ollama.example.com"
        );
        assert_eq!(
            validate_base_url("HTTPS://ollama.example.com:8443/").unwrap(),
            "https://ollama.example.com:8443"
        );
        assert_eq!(
            validate_base_url("https://Ollama.EXAMPLE.com").unwrap(),
            "https://ollama.example.com"
        );
        assert!(validate_base_url("https://xn--bcher-kva.example.com").is_ok());
    }

    #[test]
    fn rejects_non_origins() {
        for bad in [
            "http://ollama.example.com",
            "https://ollama.example.com/v1",
            "https://ollama.example.com/api",
            "https://ollama.example.com?x=1",
            "https://ollama.example.com#f",
            "https://user:pw@ollama.example.com",
            "https://localhost",
            "https://ollama",
            "https://10.0.0.5",
            "https://10.1",
            "https://[::1]:11434",
            "https://ollama.example.com:0",
            "https://ollama.example.com:x",
            "https://bücher.example.com",
            "https://-bad.example.com",
            "https://ollama .example.com",
            "https://h.example.com..",
            "https://h.example.com..:8443",
            "https://.",
            "https://ollama.example.com:",
            "ftp://ollama.example.com",
            "ollama.example.com",
        ] {
            assert!(validate_base_url(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn excerpt_redacts_key() {
        let c = Ollama::new(
            "https://o.example.com",
            Some(Secret::new("sekrit-key-123".to_string())),
        )
        .unwrap();
        let out = c.excerpt("bad token sekrit-key-123");
        assert!(!out.contains("sekrit-key-123"), "{out}");
    }
}
