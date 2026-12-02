# ollama — ServiceBackend contract

Pure-Rust plugin (**no bash/compose/provision scripts**) driven by the single
generic `service.*` surface, plus `ollama.*` tools for the instance registry. Runtimes: **docker,podman,lxc,vm**.

## Per-plugin code (the only work this repo owns)
- [x] `provider` / `runtimes` / `default_port` / `capabilities` / `data_paths` — declarative descriptor
- [ ] `workload_spec(runtime)` — *what* to run; `deploy_target` renders it to a container / LXC / VM
- [ ] `configure` — apply ollama config via its upstream API
- [ ] `status` — health + rich diagnostics returned in the typed `ServiceStatus.info`

> Declarative descriptor is implemented and the plugin **registers + loads live**
> in orca today (`service.list` shows it). `workload_spec`/`configure`/`status`
> are being filled in per plugin.

## Instance registry tools
- `ollama.list` / `ollama.detail` / `ollama.delete` — generated
- `ollama.create` / `ollama.update` — hand-written; `--route`; `base_url` validated and normalized to a lowercase https origin
- `ollama.models.list [--name]` — one instance, or every enabled instance at 5s each, sequential (concurrency blocked on orca#1248); per-instance errors inline
- `ollama.status --name` — version + loaded models
- `tools::published_providers()` — public library function returning `[{provider: "ollama-<name>", base_url: "<origin>/v1", models}]` for enabled, reachable instances whose key resolved; core does not call it yet (orca#1231/#1232)

## Provided generically by orca (NO code here)
- `deploy` — `service.deploy` → `deploy_target.launch(WorkloadSpec)`
- `backup` / `restore` — pluggable `BackupMethod` (tar; **PBS** for Proxmox guests)
- single `service.*` tool surface, exposed over CLI / REST / MCP
