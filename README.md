# qwen4-gsq-128k

**952 tok/s prefill · 4 × 128K concurrent slots · 83.6 % of the expert bytes on the card · a 130,592-token request with 0 OOM · a 108,855-token needle recovered · 7/7 streaming tool-calling gates** — Qwen4-35B-A3B on a single RTX 3060 12 GB with 15 GB of host RAM.

This is the recipe that is actually deployed, not a benchmark prototype: a hybrid `llama-swap`
gateway in front of two engines. **Strata v0.2.29** (`strata-q4-lite` 0.1.77) serves the 4-slot
128K serving profile; the **`llama.cpp` `qwen4exp` fork** serves the 1M long-context fallback. Both
run on one consumer card with `q4_0` KV, an `engram-IQ4_NL` per-layer-embedding table, and 938 MiB
of NVML headroom left under full concurrency.

Every number here was measured on 2026-12-09 on the machine described in
[Hardware](#hardware). Raw tables, including the rejected arms: [`benchmarks/results.md`](benchmarks/results.md).

---

## TL;DR

| | |
|---|---|
| Serving profile | `qwen4-gsq-128k` — Strata v0.2.29, `--parallel 4`, 4 × 131072 ctx, resident (`ttl: 0`) |
| Long-context fallback | `qwen4-gsq-1m` — `llama.cpp` fork, 1 × 1048576 ctx, `ttl: 300`, ~52 s to load |
| Prefill | **952 tok/s** at a 15,895-token prompt; 957 tok/s at a 4k shared prompt |
| Decode | 62.7 tok/s single-stream; 36.9 tok/s aggregate at concurrency 4 (44.9 on short requests) |
| Expert residency | **83.6 %** of expert bytes in VRAM (7022 of 8189 MiB) — up from 71.6 % |
| KV cache | `q4_0`, 0.70 GiB at 131072 tokens (was 1.00 GiB with `k8v4`) |
| Worst-case VRAM free | **938 MiB** NVML minimum at c=4 and at a 130,592-token request |
| Long-context recall | needle `ZX-4471-QQ` recovered at 108,855 tokens |
| Tools | 7/7 gates: stream + non-stream tool calls, `tool` role round-trip, code/JSON quality |
| Host RAM | 15 GB, 0 B swap |

The whole design comes out of one observation: on a 12 GB card the binding constraint is not
compute and not DRAM bandwidth — it is **how many expert bytes you can keep resident**. Every
decision below is that number moving up.

---

## What changed, and what it bought

Four stages, each measured with the same harness (see [Method](#method)). Prefill, decode and
aggregate are tok/s; the `c4` column is four concurrent requests against a shared 4k system prompt.

| Stage | Engine | PLE table | c1 prefill | c1 decode | c4 aggregate | VRAM free |
|---|---|---|---|---|---|---|
| Baseline `llama.cpp`, `-ub 128` | `llama.cpp` fork, `--moe-cache-mib 4400`, `--op-offload` | BF16 n-gram, 38.15 GiB | 284.2 | 42.1 | 32.6 | 332 MiB |
| Tuned `llama.cpp`, `-ub 512` | same, ubatch raised | BF16 n-gram, 38.15 GiB | 417.5 | 42.7 | 44.4 | 406 MiB |
| Tuned `llama.cpp` + `engram-IQ4_NL` | same | **`engram-IQ4_NL`, 10.7 GiB** | 440.8 | **56.4** | 46.4 | 418 MiB |
| **Shipped hybrid: Strata v0.2.29** | Strata, `--kv q4_0`, `--vision-reserve-mib 380` | `engram-IQ4_NL` | **957.3** | **62.7** | 36.9 | **938 MiB** |
| 1M fallback: `llama.cpp` | fork, `-ub 16 --no-op-offload --moe-cache-mib 448` | `engram-IQ4_NL` | 53 (4k) | **39.9** | — | 52–56 MiB |
| 1M from Strata (rejected) | `--max-ctx 1048576 --parallel 1` | `engram-IQ4_NL` | 541.8 (812k prompt) | 34.75 | — | 928 MiB |

Three separate wins, in the order they were found:

1. **`-ub 512` buys prefill, not decode** (+47 % prefill, decode flat). Prefill is a batched GEMM;
   that is the one place the GPU has spare SMs on this card.
2. **Swapping the BF16 n-gram PLE table for the `engram-IQ4_NL` variant is a pure win**: 3.6×
   smaller on disk (38.15 → 10.7 GiB) and +32 % single-stream decode, because per-layer embedding
   lookups stop dominating the fault path.
3. **Strata's expert placement beats `llama.cpp`'s static sizing.** Two flags — `--kv q4_0` and
   `--vision-reserve-mib 380` — move 0.8 GiB of experts onto the card and leave 938 MiB of headroom
   where the `llama.cpp` arms had ~400.

The one thing it does *not* win is concurrency on long shared prompts (32.2 tok/s aggregate in the
S1 sweep vs 46.4 for `llama.cpp`). On the short-request serving path that this gateway actually
serves, the same profile posts **44.9 tok/s aggregate** — see [§8](benchmarks/results.md). Both
figures are in the raw data; neither is hidden.

---

## Architecture

```
                                  llama-swap  (:8080, capacity router, gpu0 = 12200 MiB)
                                              │
              ┌───────────────────────────────┴───────────────────────────────┐
              │                                                               │
   qwen4-gsq-128k  (resident, ttl: 0, preloaded)                qwen4-gsq-1m  (ttl: 300)
   Strata v0.2.29 / strata-q4-lite 0.1.77                       llama.cpp qwen4exp fork
   4 slots × 131072, --parallel 4                              1 slot × 1048576
   --kv q4_0, --vision-reserve-mib 380                          -ub 16 --no-op-offload
   83.6 % experts in VRAM                                       --moe-cache-mib 448
   938 MiB free under c=4                                       load ~52 s, 52–56 MiB free
   proxy → 127.0.0.1:8140                                      proxy → 127.0.0.1:8128
```

* **One endpoint, two model names.** Clients ask for `qwen4-gsq-128k` (aliases `qwen4-128k`,
  `qwen4-strata-128k`) or `qwen4-gsq-1m` (aliases `qwen4-1m`, `qwen4-gsq`). `llama-swap` rewrites
  the name, starts the backend if needed, and proxies.
* **The 128k profile is resident.** `ttl: 0`, `evict_cost: 150`, and `hooks.on_startup.preload`
  so the first request never pays a model load. It is the profile the gateway routes by default.
* **The 1M profile is a fallback, not a serving profile.** `ttl: 300`, ~52 s to load, ~6–13 tok/s
  cold. It exists for the workloads that genuinely need a million tokens, not for chat.
* **The two profiles are mutually exclusive in practice** (128k uses ~10.6 GB, 1M uses ~12.2 GB),
  which is why a single 12200 MiB capacity pool is enough.

Configs in this repo:

* [`config/llama-swap.yaml`](config/llama-swap.yaml) — the gateway, both profiles.
* [`config/strata-compact-128k.json`](config/strata-compact-128k.json) — the Strata run config the
  128k profile points at. This is the file that carries the two tuning flags.

### Storage requirement: local SSD, never a network mount

The PLE / engram table is host-resident and `mmap`ed. During decode it is faulted in
**fine-grained random accesses**, and every one of those becomes a network round trip on NFS. Model
weights and the engram table must live on a local disk:

* `/models-cache` — local SSD. Main GGUF 14.47 GiB + `engram-IQ4_NL` 10.7 GiB + optional BF16
  `mmproj` ≈ 30 GB.
* `/srv/llm` — the host side of the container bind mounts (`/config`, `/logs`, `/opt/llama`).
* A network mount is fine for bulk storage but must not appear in any `cmd` or model path here.

A SATA SSD works; the PLE faults then become visible in TTFT. A spinning disk makes the profile
effectively unusable. 15 GB of RAM with **0 B swap** was sufficient at 10.7 GiB engram residency;
with the 38.15 GiB BF16 table, host page-cache pressure dominates everything else.

### Keeping the serving profile warm

The 1M profile carries `ttl: 300`. When it expires, nothing is loaded and the next request pays a
full 128k engine start. [`systemd/qwen4-keepalive.timer`](systemd/qwen4-keepalive.timer) closes
that hole: a user timer every 5 minutes runs
[`scripts/keepalive.sh`](scripts/keepalive.sh), which reads `GET /running` and — **only when nothing
is loaded** — sends a 1-token request to re-arm the 128k profile.

Both states were verified on the reference host: `ok: 1 model(s) already loaded`, and
`reloaded qwen4-gsq-128k: http 200` in 20 s.

```bash
install -m 0755 scripts/keepalive.sh /usr/local/bin/qwen4-keepalive.sh   # or %h/.local/bin
mkdir -p ~/.config/systemd/user
cp systemd/qwen4-keepalive.service systemd/qwen4-keepalive.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now qwen4-keepalive.timer
loginctl enable-linger "$USER"          # keep the timer alive without an active session
systemctl --user list-timers qwen4-keepalive.timer
journalctl --user -u qwen4-keepalive.service -n 20
```

---

## Hardware

| Component | Detail |
|---|---|
| GPU | 1 × NVIDIA GeForce RTX 3060, 12 GB, **sm_86** (GA106) |
| CPU | 8 vCPU KVM guest on AMD Zen 4 (AVX-512); 7 threads for inference |
| RAM | **15 GB**, 0 B swap, 57.9 GB/s measured sequential read |
| Model | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (MoE, 3B active, arch tag `qwen4exp`), 14.47 GiB |
| PLE / engram | `engram-IQ4_NL`, 10.7 GiB, `--ple`, `mmap`ed from local disk |
| Vision | BF16 `mmproj`, `--no-mmproj-offload` (host side), optional |
| KV | `q4_0` K and V, 8.9 KiB/token for the `llama.cpp` profiles, 0.70 GiB at 131072 for Strata |
| Orchestration | `llama-swap`, capacity routing, one 12200 MiB pool |

The CPU is the hard ceiling on expert throughput: ~984 scattered `IQ2/IQ3` expert `GEMV`s per token
are issued from host memory in the `llama.cpp` profiles. Strata's contribution is to stop paying
that cost for 83.6 % of the expert bytes.

---

## Quickstart

Paths below are placeholders; the shipped configs use `/models-cache` for weights and `/opt/llama`
for binaries. Set them once.

### 1. Files

```
/models-cache/qwen4-strata/
├── Qwen4-35B-A3B-Compact.strata            # Strata-served expert weights
├── Qwen4-35B-A3B-PLE-Q4.gguf               # PLE table for the Strata profile
├── Qwen4-35B-A3B-Vision.strata             # vision tower (optional)
└── data/packs/qwen4-35b-a3b-compact/tokenizer

/models-cache/qwen4-gsq-rco/
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
├── engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
└── mmproj-Qwen4-35B-A3B-BF16.gguf          # optional
```

### 2. Engines

```bash
# llama.cpp fork with the qwen4exp extensions — stock upstream will not run any of this
/opt/llama/llama-cpp-qwen4-opt-sm86-znver4/llama-server --help \
  | grep -cE -- '--ple|--lzm|--moe-cache-mib|--op-offload|--no-mmproj-offload'
# 5+ matches required; 0 means you have stock llama.cpp

# Strata v0.2.29 (strata-q4-lite 0.1.77)
/opt/llama/strata-v0.2.29/control/bin/strata --version
```

### 3. Strata run config

[`config/strata-compact-128k.json`](config/strata-compact-128k.json) is the tuned file. Install it
where the `cmd` in the gateway config points:

```bash
install -m 0644 config/strata-compact-128k.json \
  /opt/llama/strata-v0.2.29/config/compact-128k.container.json
```

The two flags that matter, and why:

| Flag | Effect |
|---|---|
| `--kv q4_0` | KV at 131072 tokens drops 1.00 GiB → **0.70 GiB** for the same prefill and decode |
| `--vision-reserve-mib 380` | expert floor = `640 + reserve`, so the engine keeps 1020 MiB free of experts instead of 1777 |

`--vram-reserve-mib`, `--vram-budget`, `--vram-cap-mib`, `--expert-frac` and `--expert-order` are
accepted and **ignored** by this build; only `--vision-reserve-mib` moves the split.

### 4. Gateway

```bash
cp config/llama-swap.yaml ./llama-swap.local.yaml
$EDITOR ./llama-swap.local.yaml     # binary paths, model paths, LD_LIBRARY_PATH, capacities
llama-swap --config ./llama-swap.local.yaml --listen 127.0.0.1:8080

curl -s http://127.0.0.1:8080/v1/models | jq -r '.data[].id'
# qwen4-gsq-128k  qwen4-gsq-1m
```

Three fields are yours to change in that file: the `cmd` paths, `env.LD_LIBRARY_PATH`, and
`routing.router.settings.capacity.pools.gpu0` (your VRAM in MiB minus ~90).

### 5. Smoke test

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-128k","messages":[{"role":"user","content":"Reply with the single word: ready"}],
       "max_tokens":16,"temperature":0}' | jq -r '.choices[0].message.content'

nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

Pass criteria: the alias resolves to the 128k profile, the answer is coherent, and free VRAM sits
near **938 MiB** with the 4-slot profile loaded. Well below that, the engine is over budget — raise
`--vision-reserve-mib` by 128 and restart the profile.

### 6. Measure your own numbers

Do not trust tok/s from someone else's card:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-128k","messages":[{"role":"user","content":"Write 3 paragraphs about tides."}],
  "max_tokens":160,"temperature":0.7}' | jq -r '.timings.predicted_per_second'
```

Then re-run with `--vision-reserve-mib` lowered by 128 MiB. Keep going while `nvidia-smi` still
reports ≥ 900 MiB free under a 130k-token request; that is the margin this profile was tuned to.

---

## What Didn't Work (and Why)

Everything here was measured, then rejected. This is the part most recipes omit, and on a 12 GB
card it is where the hours actually go.

| Attempt | Result | Verdict |
|---|---|---|
| **ExLlamaV3** for the 128k profile | OOM at **810 tokens** of context on 15 GB RAM; the loader needs multiple full-precision copies of the expert set | Dead on this host. No tuning recovered it. |
| **MTP speculative decoding** in Strata (`--mtp --spec 2/3`) | Drafter loads fine (203.4 MiB fp32 weights, 249 MiB scratch + KV, 1.5 s) and then **`drafts_offered: 0`, `drafts_accepted: 0`** at both `temperature 0.7` and `temperature 0`. The 2159 MiB reserve costs 21 points of experts; decode falls to 54.6 tok/s (`--spec 2`) and 44.7 tok/s (`--spec 3`) | Removed. It pays nothing and costs 21 % of the residency. |
| **MTP on the `llama.cpp` side** | The Dec-7 GGUF patch accepted drafts but with **lower acceptance** than the plain path, and the 1M profile OOMs during load regardless of cache size | Not shipped. The 256k/512k single-slot arms are retired with it. |
| **Custom RAM PLE-LRU cache** (`--ple-cache-mib 128/512`) | A **regression**: c4 decode 21.1 → 13.0 / 12.2 tok/s (−38 % / −42 %), `c1 long` 60.4 → 41.4 / 42.8. Caching 128–512 MiB of a 10.7 GiB table evicts MoE experts from the same VRAM pool; on a 15 GB host with 0 B swap the PLE is already served from page cache. Above 512 MiB the fork refuses to allocate and silently disables the cache | Shipped **without** `--ple-cache-mib`. Numbers: [§6](benchmarks/results.md). |
| **`gpu-unlock` (raising the card's power/clock cap)** | +3–8 % prefill, at the cost of a **VFIO FLR wedge** on reset — the GPU sometimes fails to come back after a driver reload, which on a single-GPU host means a physical reboot | Risk/reward rejected. A serving box does not trade reboot-ability for 5 % prefill. |
| **Strata at 1M instead of `llama.cpp`** | It works (`--max-ctx 1048576 --parallel 1`, 812,404-token request completed, 0 OOM) but decodes at **34.75 tok/s** against **39.9 tok/s** for the `llama.cpp` 1M profile | Strata stays at 128k. No reason to run one engine for a job the other does 13 % faster. |
| **`--expert-frac` / `--expert-order` / `--vram-*`** | Accepted and ignored — the floor stayed at 640 MiB and the split at 87.7 % for any value, including 0.94 and 94 | Only `--vision-reserve-mib` is a real lever. |

---

## Reproducing the numbers

* Each arm is a fresh backend process — `llama-swap` is stopped for engine-level sweeps so no proxy
  shares the GPU.
* Multislot scenarios (`c1`, `c2`, `c4`, `c1 long`) send 256 generated tokens at `temp 0.7`; each
  run starts with a warm-up on a **different** corpus so the expert cache is hot but no measured
  prefix is reused.
* NVML is sampled every 50 ms and the reported free VRAM is the **minimum** observed, not the idle
  value.
* Serving-contract gates (S2) are separate pass/fail checks, not throughput measurements.

Method detail, all tables, T0–T4 tuning sweep, the 812k-token run and the needle tests:
[`benchmarks/results.md`](benchmarks/results.md).

## Files

```
README.md
config/llama-swap.yaml            gateway: qwen4-gsq-128k (Strata) + qwen4-gsq-1m (llama.cpp)
config/strata-compact-128k.json   Strata run config: --kv q4_0, --vision-reserve-mib 380
benchmarks/results.md             measured tables, rejected arms, tuning sweep
systemd/qwen4-keepalive.service   oneshot reload of the resident 128k profile
systemd/qwen4-keepalive.timer     every 5 min + 3 min after boot
scripts/keepalive.sh              reads /running, re-arms qwen4-gsq-128k only when idle
LICENSE                           MIT
```

## License

MIT — see [LICENSE](LICENSE).
