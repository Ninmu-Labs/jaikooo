# Jaikooo Chat on Omarchy

![Jaikooo Chat showing all four checks with a simulated local model](chat/sanity.png)

The screenshot uses mock data. The timings illustrate the display only.

## Install

Build from the repository root with the normal engine dependencies plus CMake, Qt 6 Base, Declarative, SVG and Wayland. The widget uses curl and wl-clipboard. Run `./packaging/omarchy/jaikooo-setup` as your desktop user to build and install under `~/.local`. Keep `~/.local/bin` on your session PATH.

Alternatively run `makepkg -si` from this directory in a checkout, then run `jaikooo-setup`. The base package contains the engines and user service. The optional `jaikooo-omarchy` package contains the desktop tools. For staged installs use `make install` and `make install-omarchy` with the same `PREFIX` and `DESTDIR`.

Setup keeps existing model settings, user units and plugin copies. An old `~/.config/systemd/user/jaikooo.service` overrides the packaged unit. Check `systemctl --user cat jaikooo.service` and move an obsolete override aside before reloading. To update a customized widget, compare your copy against the installed `share/jaikooo/omarchy-plugin` directory.

1. Run `jaikooo list` and choose a model with `jaikooo use <alias-or-file>`.
2. Run `systemctl --user enable --now jaikooo.service` and open **Jaikooo Chat**. After changing models, restart the service when active requests have finished.
3. Optionally run `omarchy bar put ninmu.jaikooo --section right`. Click for controls or right-click for chat. The widget requests loopback status every two seconds while open. Enable background speed in the popup for five-second updates when closed. Model search and downloads run in the default terminal only on request.
4. For an optional shortcut, check `omarchy menu keybindings --print` before loading [hypr-jaikooo.lua](hypr-jaikooo.lua) from your bindings file. Use the path under your install prefix.

## Chat and checks

Both engines use `http://127.0.0.1:11434/v1/chat/completions`. Chats stay in memory. Clear discards the local history and cancels a pending request without resetting other sessions. A failed or stopped message returns to the input. The app and CLI accept a different loopback port via `JAIKOOO_PORT` in their environment. The widget uses the default port.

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

The hub rewrites `~/.config/jaikooo/env` on model changes. Put persistent overrides in `~/.config/jaikooo/serve.env`. Both engines support `JAIKOOO_CTX` and `JAIKOOO_SESSIONS` (default 4). Braid defaults to `JAIKOOO_VRAM_GIB=2` and `JAIKOOO_UMA_GIB=auto`. Use `max` only if the machine can spare the memory. For an existing two-rank deployment, set `JAIKOOO_TP_LISTEN` to the intended rank-zero address and port and match `JAIKOOO_TP_INT8=1` with the peer. The service never starts a remote peer.

`jaikooo-tune-strix-halo` previews changes by default. The separate privileged `--memlock` and `--boot` modes affect the invoking account and system boot configuration respectively. Review the preview first. Neither is needed for the desktop client.

## Verify without installing

Run `make verify-omarchy` from the project root. Tests use an isolated loopback server, temporary account files and stub service commands. Run `omarchy agent look plugin packaging/omarchy/plugin` or `omarchy agent look app -- ./packaging/omarchy/chat/build/jaikooo-chat` to inspect the UI.

Ninmu Labs · London, UK · [jaik.ooo](https://jaik.ooo) · sovereign.ai@jaik.ooo
