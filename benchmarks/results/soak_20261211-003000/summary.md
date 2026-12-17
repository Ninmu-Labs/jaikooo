# jaikooo Overnight Soak Test Report — **WARN**

- **State:** FINAL | **Duration:** `10800.9 s` (`3.00 h` / target `3.00 h`)
- **Started (UTC):** `2026-12-11T00:30:00.905338+00:00` | **Updated (UTC):** `2026-12-11T03:30:01.868476+00:00`
- **Volume:** `6462` requests (`6462/6462` passed, `0` errors, `0` loops, `0` garbled) | `15,172,834` prompt toks | `572,407` generated toks
- **Stability:** `0` crashes | `0` restarts | `0` health timeouts
- **Artifacts:** `benchmarks/results/soak_20261211-003000`

## Automated Findings & Actionable Leads
- [POLISH] 538/6462 streamed responses contained split-UTF-8 replacement chars (total=4756) — SSE multi-byte UTF-8 buffering opportunity.
- [KV-LEAK] 98 wildcard reset(*) left non-zero kv_pages_used (kv_pages_used=113 after reset(*)).
- [MEMORY] Host RSS upward trend: +708.3 MiB/hr (987.0 -> 3411.48 MiB). Check allocator/mmap page growth.

## System & Silicon Telemetry (Leak & Thermal Audit)

| Metric | First | Last | Min | Max | Mean | Slope (/hr) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Host RSS (MiB) | 987.0 | 3411.48 | 987.0 | 3411.48 | 2524.0 | +708.304 |
| GPU VRAM Used (MiB) | 3218.69 | 3220.68 | 3218.69 | 3220.68 | 3218.82 | +0.238 |
| GPU GTT Used (MiB) | 23920.41 | 23922.41 | 23920.41 | 23922.41 | 23920.54 | +0.239 |
| Open FDs | 11 | 11 | 10 | 18 | 11.76 | -0.013 |
| OS Threads | 5 | 5 | 4 | 12 | 5.76 | -0.013 |
| Paged KV Pages Used | 431 | 95 | 17 | 1430 | 606.85 | -6.878 |
| GPU Temp (°C) | 63.0 | 66.0 | 61.0 | 75.0 | 67.81 | -0.087 |
| GPU Power (W) | 108.27 | 92.89 | 91.03 | 118.94 | 96.87 | -1.114 |
| GPU SCLK (MHz) | 2742.0 | 2871.0 | 2557.0 | 2883.0 | 2744.05 | -1.051 |
| Telemetry Poll (ms) | 1.99 | 2.1 | 0.75 | 5.12 | 1.77 | +0.028 |

## Per-Scenario Performance & Reliability

| Scenario | Pass/Total | Errors | Loops | Avg Decode (tok/s) | Drift (%) | Prefill (pp/s) | p50/p95/Max TTFT (ms) | p95-of-p99 ITL (ms) | Avg AL | Burst Agg (tok/s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `burst_cow_s4` | 524/524 | 0 | 0 | **56.1** | -0.4% | 529.6 | 713 / 970 / 1122 | 85.6 | 3.03 | 140.3 |
| `burst_s4_mix` | 528/528 | 0 | 0 | **63.9** | +0.0% | 389.3 | 242 / 252 / 269 | 70.8 | 3.26 | 169.9 |
| `burst_s8_mix` | 1056/1056 | 0 | 0 | **40.0** | +0.4% | 253.2 | 318 / 334 / 349 | 108.2 | 3.15 | 221.6 |
| `chaos_client_abort` | 395/395 | 0 | 0 | **0.0** | +0.0% | — | 98 / 99 / 100 | 0.0 | 0.00 | — |
| `json_object` | 396/396 | 0 | 0 | **155.6** | -0.1% | — | 324 / 328 / 333 | 0.0 | 5.43 | — |
| `json_schema_pda` | 396/396 | 0 | 0 | **53.8** | -0.1% | 1387.1 | 172 / 1032 / 1041 | 19.1 | 1.00 | — |
| `long_ctx_needle` | 395/395 | 0 | 0 | **66.8** | -0.9% | 2035.4 | 7395 / 7436 / 7472 | 42.0 | 2.68 | — |
| `multi_turn_t1` | 396/396 | 0 | 0 | **113.6** | -0.2% | 2167.3 | 2430 / 2459 / 2482 | 38.5 | 4.00 | — |
| `multi_turn_t2` | 396/396 | 0 | 0 | **119.9** | -0.3% | 468.3 | 68 / 69 / 69 | 38.2 | 4.60 | — |
| `multi_turn_t3` | 396/396 | 0 | 0 | **96.9** | -0.3% | 458.9 | 67 / 68 / 68 | 38.1 | 3.71 | — |
| `multi_turn_t4` | 396/396 | 0 | 0 | **190.4** | -0.3% | 522.4 | 77 / 77 / 79 | 38.7 | 7.33 | — |
| `single_code_greedy` | 396/396 | 0 | 0 | **114.8** | +0.1% | 663.9 | 76 / 82 / 169 | 34.6 | 3.49 | — |
| `stochastic_spec` | 396/396 | 0 | 0 | **63.3** | +2.8% | 661.8 | 77 / 85 / 102 | 45.8 | 2.58 | — |
| `tools_call` | 396/396 | 0 | 0 | **76.7** | -0.3% | — | 789 / 794 / 801 | 0.0 | 0.00 | — |

## Hour-by-Hour Drift Table

| Hour | Reqs | Fails | Errors | Code tok/s | All tok/s | Needle pp/s | RSS End (MiB) | VRAM End (MiB) | Max FDs | Avg Temp (°C) | Avg Power (W) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 2151 | 0 | 0 | 114.8 | 86.1 | 2044.1 | 2247.5 | 3218.7 | 18 | 67.4 | 97.8 |
| H2 | 2154 | 0 | 0 | 114.8 | 85.8 | 2031.4 | 2928.0 | 3218.7 | 18 | 68.0 | 96.4 |
| H3 | 2153 | 0 | 0 | 114.9 | 86.0 | 2030.7 | 3411.5 | 3220.7 | 18 | 67.7 | 96.2 |
| H4 | 4 | 0 | 0 | 0.0 | 130.1 | 0.0 | None | None | None | None | None |
