# Jaikooo Chat on Omarchy

![Jaikooo Chat showing all four checks with a simulated local model](chat/sanity.png)

The screenshot uses mock data. The timings illustrate the display only.

## Install

Build from the repository root with the normal engine dependencies plus CMake, Qt 6 Base, Declarative, SVG and Wayland. The widget uses curl and wl-clipboard. Run `./packaging/omarchy/jaikooo-setup` as your desktop user to build and install under `~/.local`. Keep `~/.local/bin` on your session PATH.

Alternatively run `makepkg -si` from this directory in a checkout, then run `jaikooo-setup`. The base package contains the engines and user service. The optional `jaikooo-omarchy` package contains the desktop tools. For staged installs use `make install` and `make install-omarchy` with the same `PREFIX` and `DESTDIR`.

Setup keeps existing model settings and user units. An older widget copy is replaced and backed up under `~/.local/state/jaikooo`. An old `~/.config/systemd/user/jaikooo.service` overrides the packaged unit. Check `systemctl --user cat jaikooo.service` and move an obsolete override aside before reloading.

1. Run `jaikooo list` and choose a model with `jaikooo use <alias-or-file>`.
2. Run `systemctl --user start jaikooo.service` and open **Jaikooo Chat**. After changing models, restart the service when active requests have finished.
3. Setup puts the widget on the right of the bar. It shows generation speed while a model is working and turns red with the free RAM when memory runs low. Click it for memory, each server (core/braid/glimmer on port 11434, braid on 11435, nano on 11437, standalone glimmer on 11438) and Start/Stop; right-click opens chat when `jaikooo-chat` is installed. Start/Stop controls whichever unit runs the server: `jaikooo.service` and `jaikooo-nano.service` for your user, or the system units `jaikooo-serve.service` and `jaikooo-braid.service`, which ask for authorization. The widget polls loopback every five seconds, or two while open. Turn off **Live stats in bar** to stop background polling.
4. No model loads when the computer starts unless you ask for it. Turn on **Start on startup** in the widget to pick a model, or use `jaikooo-startup choose`, `jaikooo-startup set <model>` and `jaikooo-startup off`. Only one model is ever set to load, and changing this leaves running servers alone. It covers your user services, not the system units. The main service has one model setting, so `jaikooo use` and the startup choice change the same model (covering `jaikooo`, `jaikooo-braid`, and `jaikooo-glimmer`). Nano is offered when `jaikooo-nano.service` names its model with `-m`, and that unit needs an `[Install]` section.
5. For an optional shortcut, check `omarchy menu keybindings --print` before loading [hypr-jaikooo.lua](hypr-jaikooo.lua) from your bindings file. Use the path under your install prefix.

## Chat and checks

Both engines use `http://127.0.0.1:11434/v1/chat/completions`. Chats stay in memory. Clear discards the local history and cancels a pending request without resetting other sessions. A failed or stopped message returns to the input. The app and CLI accept a different loopback port via `JAIKOOO_PORT` in their environment. The widget uses the default ports.

| Key | Action |
| --- | --- |
| Enter / Shift+Enter | Send / insert a newline |
| Escape | Stop |
| Ctrl+L | Clear conversation |
| Ctrl+R | Run Sanity Check |
| F1 / Ctrl+? | Show shortcuts |
| Ctrl+W / Ctrl+Q | Close |

**Sanity Check** and `jaikooo-sanity` run identical checks. After health and model discovery, they send three independent greedy requests capped at 32 tokens. They check arithmetic, a Python expression and an exact JSON object. Generated code is never executed. Exit 0 means all checks passed, 1 means a check failed, and 2 indicates invalid arguments or port. TTFT measures the first nonempty content delta, including any server-supplied prefix. Live speed estimates one token per content delta. Final speed uses the engine's reported decode rate when available.

## Daemon settings

The hub rewrites `~/.config/jaikooo/env` on model changes. Put persistent overrides in `~/.config/jaikooo/serve.env`. All three `jaikooo.service` engines (`core`, `braid`, and `glimmer`) support `JAIKOOO_CTX`, `JAIKOOO_SESSIONS` (default 4; 1–8 for core, 1–4 for braid and glimmer), and `JAIKOOO_AUTH_TOKEN_FILE` (0600/0400 bearer token file); `core` and `glimmer` also support `JAIKOOO_STATELESS=1` (disable cross-request KV prefix reuse). Braid defaults to `JAIKOOO_VRAM_GIB=2` and `JAIKOOO_UMA_GIB=auto`. `auto` leaves 12 GiB of RAM free and streams the rest of the model from NVMe. While serving, braid also hands memory back when other programs need it. Use `max` only on a dedicated machine: it leaves 4 GiB. For an existing two-rank deployment, set `JAIKOOO_TP_LISTEN` to the intended rank-zero address and port (and `JAIKOOO_TP_INT8=1` for braid, or `JAIKOOO_TP_PEER` + `JAIKOOO_TP_WIRE=q8|bf16|fp32` for glimmer). The service never starts a remote peer.

`jaikooo-tune-strix-halo` previews changes by default. The separate privileged `--memlock` and `--boot` modes affect the invoking account and system boot configuration respectively. Review the preview first. Neither is needed for the desktop client.

## Verify without installing

Run `make verify-omarchy` from the project root. Tests use an isolated loopback server, temporary account files and stub service commands. Run `omarchy agent look plugin packaging/omarchy/plugin` or `omarchy agent look app -- ./packaging/omarchy/chat/build/jaikooo-chat` to inspect the UI.

Ninmu Labs · London, UK · [jaik.ooo](https://jaik.ooo) · sovereign.ai@jaik.ooo
