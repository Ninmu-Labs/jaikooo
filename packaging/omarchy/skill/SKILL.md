---
name: jaikooo
description: Use the local Jaikooo or Jaikooo Braid daemon, check a loaded model, inspect inference speed, or troubleshoot the Omarchy user service.
---

# Jaikooo on Omarchy

Ninmu Labs · London, UK · [jaik.ooo](https://jaik.ooo) · sovereign.ai@jaik.ooo

- Check `systemctl --user status jaikooo.service` and `journalctl --user -u jaikooo.service -n 30` for startup errors. Use `jaikooo doctor` for hardware and `jaikooo list` for installed models.
- Both engines expose `GET /health`, `GET /v1/models` and `POST /v1/chat/completions` at `http://127.0.0.1:11434`. Use the advertised model ID. Never assume a fixed model or infer the package version from the health response.
- Open `jaikooo-chat` for streaming desktop chat. `jaikooo-sanity` runs the same four checks as **Sanity Check**. It sends three short prompts to the loaded model. Exit 0 means all passed.
- Core serves the web UI at `/`, telemetry at `/api/telemetry` and `/metrics`, and final SSE statistics in `jaikooo_stats`. Braid reports active slots, residency and speed in `/health`, and final statistics in `timings`.
- Select a model with `jaikooo use <alias-or-file>`. This rewrites `~/.config/jaikooo/env`. Restarting the service interrupts active work. Keep separate launch settings in `~/.config/jaikooo/serve.env`.
- `jaikooo-startup status` shows which model loads when the computer starts. Change it only when asked, with `jaikooo-startup set <model>` or `jaikooo-startup off`.
- Braid defaults to `--sessions 4 --uma-gib auto`. Set `JAIKOOO_UMA_GIB=max` only when the larger memory budget is intended. `JAIKOOO_TP_LISTEN` configures a rank-zero listener for a separately managed peer. `JAIKOOO_TP_INT8=1` adds `--tp-int8` for matching two-rank deployments.
