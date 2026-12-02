<p align="center">
  <img src="assets/icon-256.png" width="120" alt="ollama" />
</p>

# ollama

Ollama runs large language models locally behind an OpenAI-compatible API.

A first-party [orca](https://github.com/argyle-labs/orca) plugin (service-backend).

This repo is **self-contained** — the steps below run ollama **by hand, without orca**. orca automates exactly this (same image, ports, and data) through one generic surface.

---

## Run it without orca

### Docker Compose

```yaml
# compose.yml
services:
  ollama:
    image: ollama/ollama:latest
    container_name: ollama
    restart: unless-stopped
    ports:
      - "11434:11434/tcp"   # API
    volumes:
      - ./ollama:/root/.ollama   # models
```

```sh
docker compose up -d
```

### Other runtimes

**Podman** — the compose above works with `podman compose up -d`, or run it directly:

```sh
podman run -d --name ollama --restart unless-stopped \
    -p 11434:11434/tcp \
    -v ./ollama:/root/.ollama \
    ollama/ollama:latest
```

**LXC** — on a container-capable LXC (e.g. a Proxmox LXC with nesting enabled) run the same image via Docker/Podman as above, or install ollama from upstream directly on the guest: <https://ollama.com/>.

**VM** — install ollama from upstream (<https://ollama.com/>) or run the same container image inside the VM; expose port `11434`.

**Unraid** — add via *Community Applications*, or *Docker → Add Container* with image `ollama/ollama:latest`, port `11434`, and the volume paths above.

### Ports & data

| | |
|---|---|
| Default port | `11434` |
| Upstream | <https://ollama.com/> |


### Backup & restore

Back up the config/data volume(s) above — that's the whole service state (stop the container first for a clean copy). Restore by putting them back and starting it.

> With orca this is **`service.backup` / `service.restore`** — location-agnostic (docker / podman / lxc / vm), one command regardless of where ollama runs. No per-service backup script.

## With orca

orca drives deployment through the single generic `service.*` surface:

```sh
orca service.deploy ollama      # render + launch on any supported runtime
orca service.status ollama      # health + rich diagnostics (typed payload)
orca service.backup ollama      # location-agnostic backup (tar; PBS on Proxmox)
orca service.configure ollama   # apply config via the upstream API
```

### Instances

orca manages any number of named Ollama instances, each reached by its https
origin through Caddy. The OpenAI-compatible API of an instance is `<origin>/v1`.

| Tool | Source | Behaviour |
|---|---|---|
| `ollama.list` / `ollama.detail` / `ollama.delete` | generated | registry rows |
| `ollama.create` / `ollama.update` | hand-written | `--route kind=url` (repeatable); `base_url` validated (https FQDN origin, no IP/path/query/credentials) and normalized to a lowercase `https://<host>[:port]` origin |
| `ollama.models.list [--name]` | hand-written | `GET /api/tags`; without `--name`, every enabled instance with a 5s budget each, queried sequentially (concurrency blocked on orca#1248); per-instance errors inline |
| `ollama.status --name` | hand-written | `GET /api/version` + `/api/ps` |

```sh
orca ollama.create --name willow --base-url https://ollama.example.com [--api-key …] [--route lan=http://10.0.0.5:11434]
orca ollama.models.list [--name willow]
orca ollama.status --name willow
```

`tools::published_providers()` is a public library function returning
`[{provider: "ollama-<name>", base_url: "<origin>/v1", models}]` for every
enabled, reachable instance whose api_key resolved. Core does not call it yet
(orca#1231/#1232).

## Layout

- `src/` — the plugin (pure Rust): the `ServiceBackend` descriptor, the instance registry and its tools (`tools.rs`), and the HTTP client (`api.rs`).
- [CAPABILITIES.md](CAPABILITIES.md) — the service-backend contract checklist.
- `assets/` — plugin icon.
