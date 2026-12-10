# qwen4-gsq-128k

**951 tok/s prefill · 4 × 128K concurrent slots · 83.4 % of the expert bytes on the card · a 130,592-token request with 0 OOM · a 108,855-token needle recovered at 935 tok/s · 7/7 streaming tool-calling gates · zero CUDA faults on real agent traffic** — Qwen4-35B-A3B on a single RTX 3060 12 GB with 15 GB of host RAM.

This is the recipe that is actually deployed, not a benchmark prototype: a hybrid `llama-swap`
gateway in front of two engines. **Strata v0.2.29**, serving the 4-slot 128K profile from a
**patched `strata-q4-lite`**, and **`llama.cpp`** serving the 1M long-context fallback. Both run on
one consumer card with `q4_0` KV, an `engram-IQ4_NL` per-layer-embedding table, and 935 MiB of NVML
headroom left under full concurrency.

**The patch is one line and it is in [`patches/q4-kv-elastic-page-align.patch`](patches/q4-kv-elastic-page-align.patch).**
For two days this recipe shipped the stock **0.1.77** engine because the **0.1.78** `Q4LITE_BW_Q4=ON`
rebuild — +4.5 % prefill, 91.4 % of the experts on the card, byte-identical output — died on real
agent traffic with

```
forward: logits D2H: an illegal memory access was encountered
```

and `Xid 31 / FAULT_PDE ACCESS_TYPE_VIRT_WRITE` in `journalctl -k`. §17 of
[`benchmarks/results.md`](benchmarks/results.md) recorded that as a negative result: the A/B was
solid, the mechanism was not, and the fault could not be reproduced on demand. **It is reproduced
now, and it is not a 0.1.78 problem.** `KvElastic::chunks_for()` maps `ceil(cells * per_cell / 2 MiB)`
chunks but the q4_0 writer stores whole **4-cell pages**; at `per_cell = 288 B` a chunk holds
`2097152 / 288 = 7281.77` cells, so crossing **7281 / 14563 / 21845 / 29127 / 36409** cells writes up
to 432 B past the last mapped chunk. Rounding the cell count up to whole pages fixes it at a cost of
at most one extra 2 MiB chunk. See §18 for the before/after, the kernel logs and the real `pi`
session that now crosses 38 k tokens with zero faults.

Every number here was measured on the machine in [Hardware](#hardware): waves 1–4A on 2026-12-09 with
the stock 0.1.77 engine, the engine A/B on 2026-12-10 (which is also where the fault appeared). Raw
tables, including the rejected arms: [`benchmarks/results.md`](benchmarks/results.md).

---

## TL;DR

| | |
|---|---|
| Serving profile | `qwen4-gsq-128k` — Strata v0.2.29 + the **patched** `strata-q4-lite` (one-line `chunks_for()` page alignment, [§18](benchmarks/results.md), no `STRATA_NV_Q4`), `--parallel 4`, 4 × 131072 ctx, resident (`ttl: 0`) |
| Long-context fallback | `qwen4-gsq-1m` — `llama.cpp`, 1 × 1048576 ctx, `ttl: 300`, ~52 s to load |
| Prefill | **951.0 tok/s** at 2k; **955.5 tok/s** at a 15,895-token prompt; 912.8 tok/s at 130,592 tokens |
| Decode | **61.6 tok/s** single-stream; 36.7 tok/s aggregate at concurrency 4 (TTFT median 11.07 s) |
| Expert residency | **83.4 %** of expert bytes in VRAM — 71.6 % before `--kv q4_0` + `--vision-reserve-mib 380` |
| Output | reproducible greedy output on code/JSON/math |
| KV cache | `q4_0`, 0.70 GiB at 131072 tokens (was 1.00 GiB with `k8v4`) |
| Worst-case VRAM free | **935 MiB** NVML minimum on the deployed patched binary (938 MiB on the unpatched route), under c=4 and at a 130,592-token request |
| Long-context recall | needle `ZX-4471-QQ` recovered at 108,855 tokens, 935 tok/s prefill |
| Tools | 7/7 gates: stream + non-stream tool calls, `tool` role round-trip, code/JSON quality |
| Stability | zero CUDA faults across every elastic-KV boundary and a real 38 k-token `pi` session (patched engine, §18) |
| Host RAM | 15 GB, 0 B swap |

The whole design comes out of one observation: on a 12 GB card the binding constraint is not
compute and not DRAM bandwidth — it is **how many expert bytes you can keep resident**. Every
decision below is that number moving up.

---

## What changed, and what it bought

Four stages, each measured with the same harness (see [Method](benchmarks/results.md#method)).
Prefill, decode and aggregate are tok/s; the `c4` column is four concurrent requests against a
shared 4k system prompt.

| Stage | Engine | PLE table | c1 prefill | c1 decode | c4 aggregate | VRAM free |
|---|---|---|---|---|---|---|
| Baseline `llama.cpp`, `-ub 128` | `llama.cpp`, `--moe-cache-mib 4400`, `--op-offload` | BF16 n-gram, 38.15 GiB | 284.2 | 42.1 | 32.6 | 332 MiB |
| Tuned `llama.cpp`, `-ub 512` | same, ubatch raised | BF16 n-gram, 38.15 GiB | 417.5 | 42.7 | 44.4 | 406 MiB |
| Tuned `llama.cpp` + `engram-IQ4_NL` | same | **`engram-IQ4_NL`, 10.7 GiB** | 440.8 | **56.4** | 46.4 | 418 MiB |
| **Shipped: Strata v0.2.29, patched q4-lite** | Strata, `--kv q4_0`, `--vision-reserve-mib 380`, `chunks_for()` page alignment (§18) | `engram-IQ4_NL` | 957.3 † | 62.7 † | 36.9 † | 935 MiB |
| ~~0.1.78 `EXACT`~~ (measured, **pulled**) | Strata 0.1.78, `STRATA_NV_Q4=1` + `STRATA_NV_Q4_EXACT=1`, same flags | `engram-IQ4_NL` | 993.8 | ~60 | 37.2 | 421.7 MiB |
| ~~0.1.78 `FAST`~~ (measured, **pulled**) | same binary, `STRATA_NV_Q4=1` only | `engram-IQ4_NL` | 1120.0 | 60.7 | **40.8** | 373.7 MiB |
| 1M fallback: `llama.cpp` | `-ub 16 --no-op-offload --moe-cache-mib 448` | `engram-IQ4_NL` | 53 (4k) | **39.9** | — | 52–56 MiB |
| 1M from Strata (rejected) | `--max-ctx 1048576 --parallel 1` | `engram-IQ4_NL` | 541.8 (812k prompt) | 34.75 | — | 928 MiB |

† Throughput measured on the stock-route wave-4A tuning stage (§9 `FINAL` in
[`benchmarks/results.md`](benchmarks/results.md)); the page-align patch changes only how many KV chunks
`chunks_for()` maps, not prefill, decode or output. The **935 MiB** headroom is the patched binary's
live state under load (§18).

Four separate wins, in the order they were found:

1. **`-ub 512` buys prefill, not decode** (+47 % prefill, decode flat). Prefill is a batched GEMM;
   that is the one place the GPU has spare SMs on this card.
2. **Swapping the BF16 n-gram PLE table for the `engram-IQ4_NL` variant is a pure win**: 3.6×
   smaller on disk (38.15 → 10.7 GiB) and +32 % single-stream decode, because per-layer embedding
   lookups stop dominating the fault path.
3. **Strata's expert placement beats `llama.cpp`'s static sizing.** Two flags — `--kv q4_0` and
   `--vision-reserve-mib 380` — move 0.8 GiB of experts onto the card and leave 938 MiB of headroom
   where the `llama.cpp` arms had ~400.
4. **Rebuilding the engine with `-DQ4LITE_BW_Q4=ON` buys expert residency and a CUDA fault.**
   The mixers state arena shrinks 1236.5 → 596.5 MiB and that room becomes experts (83.4 → 91.1 %
   on the card), *and* the expert-prefetch path widens in `EXACT` mode: +4.5 % prefill at 2k, +1.0 %
   at 16k, decode flat, output byte-identical to stock. `FAST` — drop `STRATA_NV_Q4_EXACT=1` — goes
   to +17.8 % prefill at 2k, +17.1 % at 16k, +11.2 % aggregate at c=4 for 88.6 % residency, at the
   price of numerics that are not bit-reproducible. The bill for either mode is the headroom:
   937.7 → **421.7 MiB** in `EXACT` (373.7 in `FAST`) of NVML margin, a fixed reservation rather
   than a collapse — and that margin turns out to be load-bearing. With 421 MiB free the elastic KV
   never grows out of spare card memory: every growth in the engine log reads `KV grows to N cells
   (0 chunks from free card memory, 20 taken from the experts)`, i.e. it carves 2 MiB chunks out of
   the live expert arena on every step of a growing conversation (stock 0.1.77 does the same steal at
   938 MiB free — what the 0.1.78 build adds is a different kernel set running around that remap with
   no slack at all). On real multi-turn agent traffic that ends in `forward: logits D2H: an illegal
   memory access was encountered` (Xid 31, `ACCESS_TYPE_VIRT_WRITE`) twice in fourteen minutes, with the
   card poisoned until the engine restarts. **Not deployed.** §17 has the logs, the request and the
   A/B against stock. The +4.5 % is real and it is not worth a dead engine.

The one thing it does *not* win is concurrency on long shared prompts (32.2 tok/s aggregate in the
**S1** throughput suite — the `c1`/`c2`/`c4`/`c1 long` scenarios described in
[Method](benchmarks/results.md#method) — against 46.4 for `llama.cpp`). The 0.1.78 rebuild narrowed
that gap without closing it (37.2 tok/s aggregate at c=4 against 36.7 for the stock engine, still
under `llama.cpp`'s 46.4) and is pulled anyway: an engine that faults is not 1 tok/s faster than
anything. The serving-contract gates that accept or reject a profile are the separate **S2** suite.
All of these figures stay in the raw data; none is hidden.

---

## Architecture

```
                                  llama-swap  (:8080, capacity router, gpu0 = 12200 MiB)
                                              │
              ┌───────────────────────────────┴───────────────────────────────┐
              │                                                               │
   qwen4-gsq-128k  (resident, ttl: 0, preloaded)                qwen4-gsq-1m  (ttl: 300)
   Strata v0.2.29 / strata-q4-lite 0.1.77 (patched)             llama.cpp (qwen4exp extensions)
   4 slots × 131072, --parallel 4                              1 slot × 1048576
   --kv q4_0, --vision-reserve-mib 380                          -ub 16 --no-op-offload
   no STRATA_NV_Q4                                              --moe-cache-mib 448
   83.4 % experts in VRAM, 951 tok/s prefill                    load ~52 s, 52–56 MiB free
   935 MiB free under c=4                                       proxy → 127.0.0.1:8128
   proxy → 127.0.0.1:8140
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
  128k profile points at. It carries the two tuning flags *and* the `exe` line, which points at the
  patched `strata-q4-lite` (`/opt/llama/strata-v0.2.29-kvfix/`, i.e. the 0.1.77 component rebuilt with
  the one-line `chunks_for()` fix of [§18](benchmarks/results.md)).
* [`docker/docker-compose.yml.example`](docker/docker-compose.yml.example) — the four bind mounts,
  one reserved GPU, loopback port.

### Storage requirement: local SSD, never a network mount

The PLE / engram table is host-resident and `mmap`ed. During decode it is faulted in
**fine-grained random accesses**, and every one of those becomes a network round trip on NFS. Model
weights and the engram table must live on a local disk:

* `/models-cache` — local SSD. Main GGUF 14.47 GiB + `engram-IQ4_NL` 10.7 GiB + optional BF16
  `mmproj` ≈ 30 GB for the `llama.cpp` profile; the Strata profile is Compact 10.70 GiB +
  PLE-Q4 10.73 GiB + optional Vision 0.83 GiB ≈ 23 GB.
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

The script reports one of two outcomes, and both are reached in normal operation:
`ok: model(s) already loaded` while the profile is warm, and `reloaded qwen4-gsq-128k: http 200`
after an eviction (about 20 s for a cold Strata start).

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

If you install the script anywhere other than `/usr/local/bin/qwen4-keepalive.sh` — including
`%h/.local/bin` — edit `ExecStart=` in
[`systemd/qwen4-keepalive.service`](systemd/qwen4-keepalive.service), or the timer will fire into a
missing binary. `LLAMA_SWAP_URL`, `QWEN4_PROFILE` and `QWEN4_TIMEOUT` are plain `Environment=`
lines; override them in a drop-in (`systemctl --user edit qwen4-keepalive.service`) rather than
editing the shipped unit.

---

## Prerequisites

### Hardware

* **GPU**: one NVIDIA card with 12 GB of VRAM at `sm_86` (RTX 3060). Both engine builds are
  `sm_86`; any other architecture needs a rebuild, and the flags below do not change the compute
  requirement.
* **CPU**: 8 threads with AVX2 at minimum. The expert `GEMV` path is hand-vectorised, so the ISA is
  not cosmetic — the measured build uses Zen 4 / AVX-512.
* **RAM**: ≥ 15 GB with **swap off**. 10.7 GiB of the engram table stays host-resident, and page
  cache is what keeps the PLE lookups cheap.
* **Disk**: a local SSD. Never a network mount — see
  [Storage requirement](#storage-requirement-local-ssd-never-a-network-mount).
* **Space**: ~23.5 GiB for the 128K profile alone (Strata runtime 1.11 GiB, `Compact.strata`
  10.70 GiB, `PLE-Q4.gguf` 10.73 GiB, optional `Vision.strata` 0.83 GiB), or ~51 GiB for both
  profiles (+ `IQ3_XXS` trunk 14.47 GiB, `engram-IQ4_NL` 10.73 GiB, optional `mmproj` 0.84 GiB).
  Every size is in [Sources](#sources).

The measured host, for reference against your own numbers:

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
that cost for 83.4 % of the expert bytes.

### Software

* **NVIDIA driver with CUDA 12.4 support.** The Strata runtime used here is the stock
  `strata-q4-lite` **0.1.77** component that ships inside `v0.2.29`
  (`components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda12/`), with `libcudart.so.12` next
  to the binary and `RUNPATH=$ORIGIN`. The optional 0.1.78 rebuild is a different binary in a
  different directory and is **not** what the shipped run config points at. Either way the
  `llama.cpp` binary has to match the CUDA major.
* **`llama-swap` v272 or newer** (`v280` at the time of writing) — the capacity router, `store`,
  `hooks.on_startup.preload` and `apiKeys` keys used below are from that line.
* **A `llama.cpp` build with the `qwen4exp` extensions.** Upstream since commit `74e7f4465`
  (PR #33626) supports every flag this recipe uses: `--ple`/`--shard`, `-lzm`/`--lazy-mode`,
  `--moe-cache-mib`, `--op-offload`/`--no-op-offload`, `--n-cpu-moe`, `-kvu`/`--kv-unified`,
  `--spec-type draft-mtp`. Build with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`.
* **`systemd --user`** — optional, only for the keepalive timer in
  [Keeping the serving profile warm](#keeping-the-serving-profile-warm).
* `curl` and `jq` for the smoke tests; `docker` and the NVIDIA container toolkit if you take the
  container path.

---

## Sources

Every artefact this recipe needs, with the size the download actually has and the URL it comes
from. All URLs returned HTTP 200 (Hugging Face API for file listings and sizes, GitHub API for
releases) when this file was last checked.

| Artefact | Size | Verified URL |
|---|---|---|
| Strata v0.2.29 — `install.sh`, `SHA256SUMS.txt`, `strata-control-0.1.78`, `strata-q4-lite-0.1.77` CUDA 12 runtime | 1.11 GiB + 92 MiB | <https://github.com/Niko1221/Strata/releases/tag/v0.2.29> |
| `Qwen4-35B-A3B-Compact.strata` — expert weights, Strata pack | 10.70 GiB | <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Compact.strata> |
| `Qwen4-35B-A3B-PLE-Q4.gguf` — PLE table, Strata flavour | 10.73 GiB | <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q4.gguf> |
| `Qwen4-35B-A3B-Vision.strata` — vision tower, optional | 851.8 MiB | <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Vision.strata> |
| `tokenizer.json` (+ `tiktoken.model`, `chat_template.jinja`) — Strata tokenizer pack | 12.7 MiB | <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/tokenizer/tokenizer.json> |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` — trunk | 14.47 GiB | <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf> |
| `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` — PLE table, `llama.cpp` flavour, three parts to concatenate | 10.73 GiB | <https://huggingface.co/inference-snaps/Qwen4-35B-A3B-GGUF-5GB/resolve/main/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file.01> (then `.02`, `.03`) |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` — vision projector, optional | 861 MiB | <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf> |
| `llama.cpp` — `--ple`, `-lzm`, `--moe-cache-mib`, `--op-offload`, `--n-cpu-moe`, `-kvu`, `--spec-type draft-mtp` | source | <https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050> (PR [#33626](https://github.com/ggml-org/llama.cpp/pull/33626)) |
| `llama-swap` v272+ | release | <https://github.com/mostlygeek/llama-swap/releases/tag/v272> |

The two Hugging Face repos worth knowing by name: `strata-engine/Qwen4-35B-A3B-Strata` holds the
Strata packs, the Strata PLE table, the vision tower and the tokenizer pack;
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` holds the `llama.cpp` trunk, the `mmproj`, the BF16/Q8_0
n-gram tables and the MTP patch. The `engram-IQ4_NL` table is a third repo
(`inference-snaps/Qwen4-35B-A3B-GGUF-5GB`), shipped as three `.01`/`.02`/`.03` parts.

**The engine that serves the shipped profile is the published one.** `strata-q4-lite` 0.1.77, from
the `strata-q4-lite-0.1.77` CUDA 12 runtime asset of `v0.2.29`; no build step, no flag. The 0.1.78
variant below (`-DQ4LITE_BW_Q4=ON`, same source @ `3c18849d`) is documented because it was measured
and because it is the fastest way to reproduce the CUDA fault in §17 of
[`benchmarks/results.md`](benchmarks/results.md) — not because it should be deployed.

---

## Quickstart

Paths below are placeholders; the shipped configs use `/models-cache` for weights and `/opt/llama`
for binaries. Set them once, then pick a deployment.

> **Bind to loopback.** `llama-swap` defaults to `0.0.0.0:8080`, i.e. every interface. Every command
> here passes `-listen 127.0.0.1:8080`; do the same, and the gateway answers nothing from the
> network. If you must expose it, add `apiKeys:` to [`config/llama-swap.yaml`](config/llama-swap.yaml)
> — llama-swap then requires an API key in the `Authorization` header — and put it behind a TLS
> reverse proxy that terminates TLS itself.

### Deployment: Docker or bare metal

Same two engines, same config files, same `-listen`; only the paths differ.

| Host path | Container path | Contents |
|---|---|---|
| `/models-cache` | `/models-cache` | weights, PLE tables, tokenizer pack (read-only) |
| `/srv/llm/bin` | `/opt/llama` | Strata runtime + `llama.cpp` build (read-only) |
| `/srv/llm/llama-swap-config` | `/config` | `llama-swap.yaml` + `strata-compact-128k.json` |
| `/srv/llm/logs` | `/logs` | optional SQLite metrics store |

**Docker.** [`docker/docker-compose.yml.example`](docker/docker-compose.yml.example) is the whole
setup: those four bind mounts, one reserved NVIDIA device, `ulimits: core: 0`, and
`127.0.0.1:8080:8080`. `llama-swap` launches the Strata runtime and `llama.cpp` as child processes
**inside that same container**, so all three see the same mounts and the same GPU. Do not split the
engines into separate services and do not give one of them a different model path — the `cmd` in the
gateway config is the only place that decides what gets started. The image has to carry the CUDA
12.4 runtime and both engine trees under `/opt/llama`; a stock `llama-swap` image will not run the
Strata runtime.

```bash
cp docker/docker-compose.yml.example docker/docker-compose.yml
$EDITOR docker/docker-compose.yml            # the four host paths
docker compose -f docker/docker-compose.yml up -d
docker logs -f llama-swap
```

**Bare metal.** Keep the same four directories on the host, at the same absolute paths the configs
already use, and skip the container:

```bash
sudo install -d /config /logs /opt/llama /models-cache
sudo install -m 0644 config/llama-swap.yaml /config/llama-swap.yaml
llama-swap --config /config/llama-swap.yaml --listen 127.0.0.1:8080
```

Every path inside `config/llama-swap.yaml` and `config/strata-compact-128k.json` is then a real host
path; nothing else changes between the two deployments.

Either way, validate before you launch — this catches the `store.path` and `cmd` path mistakes
without starting an engine:

```bash
llama-swap --config /config/llama-swap.yaml --validate
```

### 1. Files

Both profiles need their own engine tree and their own PLE table:

```
/models-cache/qwen4-strata/                              # Strata, resident 128k profile
├── Qwen4-35B-A3B-Compact.strata              10.70 GiB  expert weights (Strata pack)
├── Qwen4-35B-A3B-PLE-Q4.gguf                 10.73 GiB  PLE table — Strata flavour, --ple-gguf
├── Qwen4-35B-A3B-Vision.strata              851.8 MiB   vision tower, optional
└── data/packs/qwen4-35b-a3b-compact/
    └── tokenizer/                                       tokenizer.json + tiktoken.model + chat_template.jinja

/models-cache/qwen4-gsq-rco/                             # llama.cpp, 1M fallback
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   14.47 GiB   trunk, shard 1
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf               trunk, shard 2
├── engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file        10.73 GiB   PLE table — llama.cpp flavour, --ple
└── mmproj-Qwen4-35B-A3B-BF16.gguf                      861 MiB     vision projector, optional
```

**The two PLE tables are not interchangeable.** Both carry the same logical tensor
(`per_layer_token_embd.weight`, 20.48 B parameters) at the same `IQ4_NL` precision, and both weigh
~10.7 GiB, but each is packed for its own loader: Strata loads its table with `--ple-gguf`,
`llama.cpp` with `--ple`. Run one engine and you need one table; run both and you keep one of each,
which is why they are also the two largest files on disk.

`tokenizer.json` comes from the Strata tokenizer pack (`tokenizer/tokenizer.json` in the model repo),
together with `tiktoken.model` and `chat_template.jinja`. Both engines use that vocabulary: the
Strata run config points at the directory, while the `llama.cpp` profile reads the tokenizer embedded
in the GGUF.

The `engram-IQ4_NL` table ships split into three parts and is concatenated once:

```bash
cd /models-cache/qwen4-gsq-rco/engram
cat Qwen4-35B-A3B-engram-IQ4_NL.gguf_file.0{1,2,3} > Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
```

### 2. Engines

```bash
# llama.cpp with the qwen4exp extensions — upstream since 74e7f4465 (PR #33626)
/opt/llama/llama-cpp-qwen4-opt-sm86-znver4/llama-server --help \
  | grep -cE -- '--ple|--lzm|--moe-cache-mib|--op-offload|--no-mmproj-offload'
# 5+ matches required; 0 means the build predates the extensions

# Strata v0.2.29 control wrapper (drives whichever engine binary the run config names)
/opt/llama/strata-v0.2.29/control/bin/strata --version

# the stock 0.1.77 component v0.2.29 ships (reference; the deployed profile runs the patched rebuild)
/opt/llama/strata-v0.2.29/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda12/strata-q4-lite --version   # 0.1.77

# the patched rebuild the 128k profile actually runs (0.1.77 + the one-line chunks_for() fix, §18)
/opt/llama/strata-v0.2.29-kvfix/strata-q4-lite --version   # 0.1.77

# the optional 0.1.78 rebuild, if you reproduced the A/B (or the fault)
/opt/llama/strata-bwq4-sm86/strata-q4-lite --version      # 0.1.78
readelf -d /opt/llama/strata-bwq4-sm86/strata-q4-lite | grep RUNPATH   # [$ORIGIN]
```

A build older than `74e7f4465` still serves the 128k profile — Strata needs none of those flags —
but it rejects `--ple`, `--moe-cache-mib`, `--op-offload`, so the 1M fallback will not start. The
measured binary is a local `sm_86` + `znver4` build; from upstream source:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON
cmake --build build --config Release -j
```

#### The optional Strata engine rebuild (0.1.78, `Q4LITE_BW_Q4=ON`) — measured, not deployed

> Building this gets you +4.5 % prefill and a CUDA fault on real agent traffic (§17 of
> [`benchmarks/results.md`](benchmarks/results.md)). It is here so the A/B is reproducible and so the
> fault is reproducible, not as a recommendation. The shipped `config/strata-compact-128k.json`
> points `exe` at the patched 0.1.77 rebuild (`strata-v0.2.29-kvfix`), never at this one.

```bash
git clone https://github.com/Niko1221/Strata && cd Strata
git checkout 3c18849d1ec6a9d737c05a691b0f339f502da6e5

cmake -S engine/src/q4lite -B build-q4lite-bw -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DQ4LITE_CUDA_ARCH=86 \
  -DQ4LITE_BW_Q4=ON
cmake --build build-q4lite-bw -j6            # ~90 s on 6 cores

# package it like a released component: rpath + the CUDA runtime beside the binary
install -d /opt/llama/strata-bwq4-sm86
install -m 0755 build-q4lite-bw/strata-q4-lite /opt/llama/strata-bwq4-sm86/
cp /usr/local/cuda-12.4/lib64/libcudart.so.12 /opt/llama/strata-bwq4-sm86/
patchelf --set-rpath '$ORIGIN' /opt/llama/strata-bwq4-sm86/strata-q4-lite
```

`$ORIGIN` plus the bundled `libcudart.so.12` is not cosmetic: it is what lets the binary run inside
the container with no `LD_LIBRARY_PATH` and no CUDA toolkit installed in the image, which is exactly
how the published component is packaged. Skip `patchelf` and the engine fails to start with a
`libcudart` resolution error, or worse, silently picks up a host runtime of the wrong major.

Then select the mode through the gateway's `env`, not through the binary:

| Env | Mode | Status |
|---|---|---|
| *(unset)* | stock path | **what is deployed**: on the 0.1.77 component this is the only mode it has; on the 0.1.78 binary it is the 0.1.77 behaviour, for A/B runs |
| `STRATA_NV_Q4=1` `STRATA_NV_Q4_EXACT=1` | `EXACT` (**optional, not deployed**) | measured only: 91.1 % experts, byte-identical to 0.1.77, +4.5 % prefill, 419 MiB free, **pulled for the CUDA fault in §17** — a boundary-free binary: pull only on a card with more headroom |
| `STRATA_NV_Q4=1` | `FAST` (**optional, not deployed**) | measured only: +17.8 % prefill and 88.6 % experts, numerics not bit-reproducible, **pulled for the same reason** |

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

#### `--ssd-experts` and `--no-prefill-borrow` are not flags of this engine

Both are real, and both belong to Strata's **GGUF** engine (`strata generate`,
`engine/src/program/generate.cpp`) — *not* to `strata-q4-lite`, which parses its own arguments
(`engine/src/q4lite/q4_main.cpp`) and rejects them with `unknown option`. Do not add them to
`config/strata-compact-128k.json`.

| Flag | What it does in `strata generate` |
|---|---|
| `--ssd-experts` (`generate.cpp:4481`) | First-class `GPU + SSD` Only mode. Allocates **0** multi-GB host expert arena — only a bounded pinned DMA bounce/prefetch ring — and forces the file tier to unbuffered reads (`set_unbuffered(0, …)`, `generate.cpp:9478`, `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`, 0 swap). Identical to `--ram-experts-gb 0` / `--resident-budget-gib 0`. |
| `--no-prefill-borrow` (`generate.cpp:4253`) | The prompt path normally *borrows* the top expert-cache slots for its buffers and refills them after the prefill (default). With this flag each stage instead reserves its own prompt buffers for the whole session (`pf_borrow = false`, `generate.cpp:7419`), and the prefill-yield sub-pieces stop lending experts to concurrently decoding slots (`prefill_yield.hpp:58`). Costs VRAM, buys a predictable TTFT. |

For reference, Control picks them automatically when the host is too small to hold the expert
complement (`terminal/strata_control/gpu_fit.py:654` `--ssd-experts --ram-experts-gb 0` when available
RAM < 8 GB; `:634` `--expert-cache 0 --no-prefill-borrow` when no expert satisfies the cache).

**The equivalents on this engine.** `strata-q4-lite` already has an SSD tier, configured by numbers
instead of by a flag: `--ram-budget-mib N` (`q4_main.cpp:182` → `ElasticOptions.ram_budget_bytes`,
`q4_elastic.hpp:43`) is the pinned RAM the expert tier may hold — the coldest experts beyond it stay
in the `.strata` file and are read into a pinned ring when a layer selects them. `0` means no limit
(every expert not on the card is in pinned RAM); the default `-1` is *auto*: physical RAM minus
`--ram-reserve-mib` (2048 MiB by default). `--ring-slots` (`:188`) sizes that pinned ring (default
1024 slots, each one expert slab ≤ 1.7 MB).

On the 15 GB host here, the auto budget already covers the whole expert overflow, so the drive is not
on the decode path. **On a host with less host RAM, or with a quant whose overflow exceeds it**, that
is the knob to turn — set `--ram-budget-mib` to the arena you can really keep pinned and leave
`--ring-slots` at its default, so the coldest experts stream instead of the engine OOM-pinning.

**Without the vision tower**, `Qwen4-35B-A3B-Vision.strata` is optional but the `--vision` entry in
`args` is not: remove it, or the engine fails on a path that does not exist. Then re-tune
`--vision-reserve-mib` downward — the shipped `380` assumes the tower is loaded. Start at `256` and
step in `128` MiB while free VRAM still holds **≥ 350 MiB under a 130k-token request** (with the
stock 0.1.77 engine the equivalent floor is **≥ 900 MiB**; §16 of
[`benchmarks/results.md`](benchmarks/results.md) explains why the two differ). It is the same rule
the vision case follows, from a lower starting point.

### 4. Gateway

```bash
cp config/llama-swap.yaml ./llama-swap.local.yaml
$EDITOR ./llama-swap.local.yaml     # binary paths, model paths, LD_LIBRARY_PATH, capacities
llama-swap --config ./llama-swap.local.yaml --listen 127.0.0.1:8080

curl -s http://127.0.0.1:8080/v1/models | jq -r '.data[].id'
# qwen4-gsq-128k  qwen4-gsq-1m
```

There is no `listen` key in the file on purpose — the address is a CLI flag, and the built-in
default is every interface. What you may need to change:

| Field | What it sets |
|---|---|
| `models.*.cmd` | absolute paths to `strata`, `llama-server`, the Strata profile and the model files |
| `models.*.env` | `LD_LIBRARY_PATH` for the `llama.cpp` build; `STRATA_COMPONENTS_DIR` for Strata |
| `models.*.capacities.gpu0` and `routing.router.settings.capacity.pools.gpu0` | your VRAM in MiB minus ~90 (12200 on a 12 GB card) |
| `--port` in each `cmd`, and the matching `proxy:` URL | backend ports (8140 Strata, 8128 `llama.cpp`); change both together |
| `models.*.aliases` | the names your clients ask for |
| `hooks.on_startup.preload` | drop the resident profile from preload if you do not want the 20 s start at boot |
| `store.path` | optional SQLite activity log — uncomment once the path is writable |

### 5. Smoke test

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-128k","messages":[{"role":"user","content":"Reply with the single word: ready"}],
       "max_tokens":16,"temperature":0}' | jq -r '.choices[0].message.content'

nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

Pass criteria: the alias resolves to the 128k profile, the answer is coherent, and free VRAM sits near
**935 MiB** with the 4-slot profile loaded (the patched 0.1.77 binary; 938 MiB on the unpatched
route). Well below that, the profile is
over budget — raise `--vision-reserve-mib` by 128 and restart. A 0.1.78 `EXACT` build would read
**422 MiB** here, and that is exactly the margin whose absence turns the elastic KV into an
expert-arena remap on every growth (§17).

### 6. Measure your own numbers

Do not trust tok/s from someone else's card:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-128k","messages":[{"role":"user","content":"Write 3 paragraphs about tides."}],
  "max_tokens":160,"temperature":0.7}' | jq -r '.timings.predicted_per_second'
```

Then re-run with `--vision-reserve-mib` lowered by 128 MiB. Keep going while free VRAM still holds
**≥ 350 MiB under a 130k-token request** (≥ 900 MiB on the stock 0.1.77 engine); that is the margin
this profile was tuned to.

### 7. Thinking is a switch, not a prompt trick

The profile thinks at `high` by default, and the level is a request field — no `/no_think` suffix in
the message, no system-prompt coaxing. `terminal/serve/frontend.py` (`openai_to_messages`) maps a
client's word onto the four levels the model's `chat_template.jinja` accepts, via the Qwen4 map in
`terminal/serve/qwen4_dialect.py`. On `POST /v1/chat/completions`:

| The request carries | What the engine does |
|---|---|
| `"reasoning_effort": "none"` (also `off`, `minimal`, `disabled`, `false`) | thinking **off** — 0 reasoning tokens, the template renders `off` |
| `"reasoning_effort": "low"` | `low` |
| `"reasoning_effort": "medium"` | **maps to `high`** — the template has no `medium` and would raise on it |
| `"reasoning_effort": "high"`, or the field omitted | `high` (the template default) |
| `"reasoning_effort": "xhigh"` (also `max`, `maximum`) | `xhigh` |
| `"chat_template_kwargs": {"enable_thinking": false}` | thinking **off** — 0 reasoning tokens |
| `"reasoning_budget_tokens": N` (also `thinking_budget`, `thinking_budget_tokens`, `thinking_token_budget`) | flat cap: `</think>` is closed after N thinking tokens and the model answers; `0` means no cap |

The Responses-style `"reasoning": {"effort": "low"}` is read by the same function, and `/v1/messages`
has the Anthropic spellings (a `thinking` block with `budget_tokens`, or `output_config.effort`).

Two things to know before wiring a client to it:

* **`enable_thinking` at the top level of the body is ignored silently.** Only the copy inside
  `chat_template_kwargs` is read, and only `false` has an effect. `{"enable_thinking": false}` next to
  `messages` does nothing at all: the request still thinks at `high` while the client believes it asked
  for none.
* **Neither `/v1/models` nor `llama-swap` v272 advertises reasoning support.** Strata's model object
  reports context, output cap and modalities; there is no `capabilities.reasoning`, and llama-swap
  passes that object through untouched. Clients and gateways that gate their *thinking effort* selector
  on that discovery (Pi among them) will hide the control on a backend that supports it perfectly well.
  Declare it in the client's own config — `reasoning: true` in the model override — and, if the client
  maps its `off` level to "omit the field", map it to `reasoning_effort: "none"` instead: omitting the
  field is `high`, not off.

---

## What Didn't Work (and Why)

Everything here was measured, then rejected. This is the part most recipes omit, and on a 12 GB
card it is where the hours actually go.

| Attempt | Result | Verdict |
|---|---|---|
| **ExLlamaV3** for the 128k profile | OOM at **810 tokens** of context on 15 GB RAM; the loader needs multiple full-precision copies of the expert set | Dead on this host. No tuning recovered it. |
| **MTP speculative decoding** in Strata (`--mtp --spec 2/3`) | The drafter loads fine (203.4 MiB fp32 weights, 249 MiB scratch + KV, 1.5 s) and, measured at `--parallel 1`, it is genuinely **live**: `58.25 %` acceptance at temp 0 and `47.3 %` at temp 0.7. The `drafts_offered: 0` reported by the 4-slot arms was a batch-mode telemetry bug — the batch verifier passes a `nullptr` counter block and writes `0 0` — not a dead drafter. The 2159 MiB reserve still costs 21 points of experts, and decode falls to 54.6 tok/s (`--spec 2`) and 44.7 tok/s (`--spec 3`) | **Not shipped.** On a 12 GB card four slots cannot afford the reserve: K=2 needs ~65–70 % acceptance to break even, which greedy single-slot reaches and sampling loses. The correction, and what it invalidates, is §10 of [`benchmarks/results.md`](benchmarks/results.md). |
| **MTP on the `llama.cpp` side** | A GGUF-side MTP weight patch accepted drafts but with **lower acceptance** than the plain path, and the 1M profile OOMs during load regardless of cache size | Not shipped. The 256k/512k single-slot arms are retired with it. |
| **Custom RAM PLE-LRU cache** (`--ple-cache-mib 128/512`) | A **regression**: c4 decode 21.1 → 13.0 / 12.2 tok/s (−38 % / −42 %), `c1 long` 60.4 → 41.4 / 42.8. Caching 128–512 MiB of a 10.7 GiB table evicts MoE experts from the same VRAM pool; on a 15 GB host with 0 B swap the PLE is already served from page cache. Above 512 MiB the build refuses to allocate and silently disables the cache | Shipped **without** `--ple-cache-mib`. Numbers: §4 of [`benchmarks/results.md`](benchmarks/results.md) |
| **`gpu-unlock` (raising the card's power/clock cap)** | +3–8 % prefill, at the cost of a **VFIO FLR wedge** on reset — the GPU sometimes fails to come back after a driver reload, which on a single-GPU host means a physical reboot | Risk/reward rejected. A serving box does not trade reboot-ability for 5 % prefill. |
| **Strata at 1M instead of `llama.cpp`** | It works (`--max-ctx 1048576 --parallel 1`, 812,404-token request completed, 0 OOM) but decodes at **34.75 tok/s** against **39.9 tok/s** for the `llama.cpp` 1M profile | Strata stays at 128k. No reason to run one engine for a job the other does 13 % faster. |
| **`--expert-frac` / `--expert-order` / `--vram-*`** | Accepted and ignored — the floor stayed at 640 MiB and the split at 87.7 % for any value, including 0.94 and 94 | Only `--vision-reserve-mib` is a real lever. |

---

## Reproducing the numbers

Two suites, and they answer different questions:

* **S1 — throughput suite.** The four multislot scenarios (`c1`, `c2`, `c4`, `c1 long`) measured in
  tok/s, described in [Method](benchmarks/results.md#method).
* **S2 — serving-contract gates.** Pass/fail checks for what an agent client depends on: stream and
  non-stream tool calls, the `tool` role round-trip, concurrency, code/JSON quality.

How the numbers were taken:

* Each arm is a fresh backend process — `llama-swap` is stopped for engine-level sweeps so no proxy
  shares the GPU.
* S1 scenarios send 256 generated tokens at `temp 0.7`; each run starts with a warm-up on a
  **different** corpus so the expert cache is hot but no measured prefix is reused.
* NVML is sampled every 50 ms and the reported free VRAM is the **minimum** observed, not the idle
  value.
* S2 gates are a gate on the serving contract, not a throughput measurement: a profile can win S1
  and still fail S2.

Method detail, all tables, the [T0–T4 tuning sweep](benchmarks/results.md#9-tuning-sweep-t0t4), the
812k-token run and the needle tests: [`benchmarks/results.md`](benchmarks/results.md).

## Files

```
README.md
.gitignore                        local configs, logs, model artefacts
config/llama-swap.yaml            gateway: qwen4-gsq-128k (Strata) + qwen4-gsq-1m (llama.cpp)
config/strata-compact-128k.json   Strata run config: exe → the patched q4-lite, --kv q4_0, --vision-reserve-mib 380
patches/q4-kv-elastic-page-align.patch  the one-line elastic-KV fix: map whole 4-cell pages (§18)
docker/docker-compose.yml.example four bind mounts, one GPU, loopback port
benchmarks/results.md             measured tables, rejected arms, tuning sweep, the KV fix (§18)
systemd/qwen4-keepalive.service   oneshot reload of the resident 128k profile
systemd/qwen4-keepalive.timer     every 5 min + 3 min after boot
scripts/keepalive.sh              reads /running, re-arms qwen4-gsq-128k only when idle
scripts/repro_pi_illegal_mem.py   replays Pi-shaped multi-turn agent traffic; Xid + engine-log detectors (§17)
scripts/test_kv_boundaries.py     hits the exact elastic-KV cell boundaries 7281/14563/21845/29127/36409 (§18)
LICENSE                           MIT
```

## License

MIT — see [LICENSE](LICENSE).
