# Contributing to `jaikooo`

Thank you for your interest in contributing to `jaikooo` (Ninmu Labs, London, UK).

## Design Contracts

Every pull request must uphold `jaikooo`'s core engineering invariants:

1. **Zero Bloat / Binary Size Budget:**
   - `build/jaikooo` must remain **`<= 360.0 KB`** (`make all`).
   - `build/libjaikooo.so` must remain **`<= 295.0 KB`** (`make lib`) with only `jko_*` exported symbols.
2. **Zero Compiler Warnings:**
   - Must compile cleanly with `-Wall -Wextra` under both `OMARCHY=1` and `OMARCHY=0`.
3. **Zero GPU Scratch Spills:**
   - Every compiled `gfx1151` kernel in `build/*.s` must have `private_segment_fixed_size == 0`.
4. **Formal Verification & Hardware Oracles (`make verify`):**
   - Any change to ring buffers, Paged KV, continuous batching, or `gfx1151` kernels must pass `make verify`:
     - Exhaustive BFS state-machine checks (`verify_invariants.py`, `verify_cbatch_bfs.c`)
     - Z3 SMT universal theorem proofs (`tests/formal/verify_z3.py`)
     - ASan/UBSan parser & sampler fuzzing (`tests/formal/fuzz_parsers.c`)
     - Live `gfx1151` GPU FP64 differential oracles (`tests/formal/verify_gpu_oracle.c`)
5. **Measured Performance Discipline:**
   - Performance PRs should include reproducible before/after numbers from `tools/bench_agentic.py` and/or `tools/bench_harness.py --rigorous` on AMD Strix Halo hardware with `temperature=0.0`.
6. **Clean Hygiene:**
   - No hardcoded `/home/<user>` paths, secrets, or proprietary weights in commits.

## Local Build & Verification (AMD Strix Halo Linux)

```bash
make all lib verify
make OMARCHY=0 all lib
```
