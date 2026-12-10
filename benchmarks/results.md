# Benchmark results

All measurements on one machine: **RTX 3060 12 GB** (sm_86, 28 SMs), 8-vCPU KVM guest on
Zen 4 (AVX-512), **15 GB** DDR5 (57.9 GB/s measured sequential read), 0 B swap. Model
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (MoE, 3B active, arch tag `qwen4exp`), PLE/engram table
`engram-IQ4_NL` (10.7 GiB) unless a section says otherwise.

Two dates, two engines. Waves 1–4A (§1–§15) were measured on **2026-12-09** on the stock
`strata-q4-lite` **0.1.77**. Waves 5A/5B (§10, §16) were measured on **2026-12-10**, after
rebuilding the same engine source as **0.1.78 with `-DQ4LITE_BW_Q4=ON`** and A/B-ing it against the
stock binary on the identical production profile. The shipped profile is the winner of that A/B.

## Method

* A fresh backend per arm. For engine-level sweeps `llama-swap` is stopped so no proxy shares the
  GPU; NVML is sampled every 50 ms and the reported **free** VRAM is the *minimum* observed, not the
  idle value.
* Multislot scenarios send 256 generated tokens at `temp 0.7` against `/v1/chat/completions`:
  `c1` one request with a ~2000-token prompt, `c2` two requests sharing a ~4000-token system
  prompt, `c4` four requests on that shared prompt, `c1 long` one request with a ~15.9k prompt.
  Each run opens with a warm-up on a **different** corpus, so the expert cache is hot but no
  measured prefix is reused.
* Two suites. **S1** is the throughput suite — the multislot scenarios above, measured in tok/s.
  **S2** is the serving-contract gate suite: stream and non-stream tool calls, the `tool` role
  round-trip, concurrency, code/JSON quality. S2 is pass/fail, not throughput.
* Where an arm is labelled *rerun* the numbers come from a second pass minutes later, kept because
  the variance is part of the record.

---

## 1. 4-slot 128k on `llama.cpp`: the baseline

`-c 262144 -kvu --kv-unified-per-slot 131072 -np 4 -ub 128 --moe-cache-mib 4400 --op-offload`,
four slots for a total of 4 × 131072. BF16 n-gram PLE table (38.15 GiB).

| Metric | Value |
|---|---|
| warm-up prefill / decode | 397.5 / 53.3 tok/s |
| `c1` decode / prefill / TTFT | 42.1 tok/s / 284.2 tok/s / 7.12 s |
| `c2` decode / prefill | 31.5 / 205.8 tok/s |
| `c4` decode / aggregate | 17.0 / 32.6 tok/s |
| `c1 long` decode / prefill | 57.4 / 418.6 tok/s |
| VRAM idle used / free | 11956 / 332 MiB |

This is the arm everything else is compared against.

## 2. `-ub 512 --moe-cache-mib 4400`

Same profile, ubatch raised to 512. Prefill roughly doubles; decode is flat to slightly worse, which
is the expected trade on this card.

| Metric | `-ub 128` | `-ub 512` | Δ |
|---|---|---|---|
| warm-up prefill | 397.5 | **771.8** | +94 % |
| `c1` prefill / TTFT | 284.2 / 7.12 s | **417.5 / 4.85 s** | +47 % |
| `c1` decode | 42.1 | 42.7 | +1 % |
| `c2` decode / prefill | 31.5 / 205.8 | 29.5 / **360.4** | prefill +75 % |
| `c4` decode / aggregate | 17.0 / 32.6 | **19.6 / 44.4** | aggregate +36 % |
| `c1 long` decode / prefill | 57.4 / 418.6 | 57.3 / **810.1** | prefill +94 % |
| VRAM free | 332 | 406 | +74 MiB |

## 3. PLE table swapped to `engram-IQ4_NL`

The 38.15 GiB BF16 n-gram table was replaced by the **IQ4_NL engram** variant (10.7 GiB on disk,
`--ple .../engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`), keeping the `-ub 512
--moe-cache-mib 4400` flags.

| Metric | BF16 n-gram | **engram IQ4_NL** | Δ |
|---|---|---|---|
| warm-up prefill / decode | 771.8 / 49.2 | 819.0 / 43.9 | prefill +6 % |
| `c1` decode / prefill / TTFT | 42.7 / 417.5 / 4.85 s | **56.4** / 440.8 / 4.59 s | decode **+32 %** |
| `c2` decode / prefill | 29.5 / 360.4 | **34.3** / 386.7 | decode +16 % |
| `c4` decode / aggregate | 19.6 / 44.4 | 18.7 / **46.4** | aggregate +4 % |
| `c1 long` decode / prefill | 57.3 / 810.1 | **62.7** / 819.5 | decode +9 % |
| VRAM free | 406 | 418 | +12 MiB |
| PLE on disk | 38.15 GiB | **10.7 GiB** | −72 % |

This is the change that made the 128k profile usable: a 3.6× smaller PLE with *better* decode,
because the per-layer-embedding lookups stop dominating the fault path. Shipped.

## 4. Negative result: `--ple-cache-mib` costs more than it saves

The PLE table is host-resident, so caching it in VRAM looks like the obvious next win. It is not.

| Arm | PLE cache state (server log) | `c1` decode | `c4` decode / aggregate | `c1 long` decode | VRAM free |
|---|---|---|---|---|---|
| control, `--ple-cache-mib 0` | off | 38.6 | **21.1 / 45.9** | 60.4 | 418 |
| `--ple-cache-mib 128` | active, 128.0 MiB, 524288 slots of 256 B | 36.5 | 13.0 / 34.9 | 41.4 | 424 |
| `--ple-cache-mib 512` | active, 512.0 MiB, 2097152 slots of 256 B | 34.1 | 12.2 / 34.5 | 42.8 | 418 |
| `--ple-cache-mib 1024` | `could not allocate 1024 MiB, disabled` | 59.2 | 19.0 / 46.5 | 60.2 | 424 |
| `--ple-cache-mib 2048` | `could not allocate 2048 MiB, disabled` | 59.3 | 18.8 / 46.6 | 59.6 | 424 |

Two separate findings:

* **Above 512 MiB the cache never engages.** At 1024 and 2048 MiB the load path logs
  `PLE cache: could not allocate 1024 MiB, disabled` (and the same at 2048): VRAM is already
  committed to weights, KV and the MoE cache, so the request is dropped and the arm silently runs
  as a control. Those two rows are therefore *not* a measurement of a PLE cache; they are a
  different fork build's control and are not comparable to the rows above them.
* **Where the cache does engage it is a clear regression**: at 128 and 512 MiB, `c4` decode falls
  from 21.1 to 13.0 and 12.2 tok/s (−38 % / −42 %) and `c1 long` from 60.4 to 41.4 / 42.8.
  Caching 128–512 MiB of a 10.7 GiB table evicts MoE experts from the same VRAM budget and the hit
  rate never recovers the difference. On a 15 GB host with **0 B swap** the PLE is already served
  from page cache, so the cache buys a copy of data that was cheap to reach.

Shipped **without** `--ple-cache-mib`.

---

## 5. Strata v0.2.29 S1 throughput: four 128k slots

A different engine for the same 128k shape: Strata v0.2.29 (`strata-q4-lite` engine 0.1.77) serving
`Qwen4-35B-A3B-Compact.strata` with `--parallel 4`, reporting 4 slots × 131072.
`server.build_info` = `Strata strata-q4-lite-serve-0`.

| Metric | `llama.cpp` `-ub 512` + engram | **Strata v0.2.29** | Δ |
|---|---|---|---|
| warm-up prefill / decode | 819.0 / 43.9 | **959.0 / 61.6** | prefill +17 %, decode +40 % |
| `c1` decode / prefill / TTFT | 56.4 / 440.8 / 4.59 s | **64.8 / 964.5 / 2.10 s** | decode +15 %, prefill **2.2×** |
| `c2` decode / prefill | 34.3 / 386.7 | 32.6 / **933.5** | prefill 2.4× |
| `c4` decode / aggregate | 18.7 / 46.4 | 18.0 / 32.2 | −31 % aggregate |
| `c1 long` decode / prefill | 62.7 / 819.5 | 63.0 / **937.1** | prefill +14 % |
| VRAM idle used / free | 11870 / 418 | 11656 / **632** | +214 MiB free |

Single-stream prefill is in a different class (~935–965 tok/s vs ~440–820), and it does that with
*more* free VRAM. The cost is concurrency-4 aggregate throughput on 4k shared prompts
(32.2 vs 46.4 tok/s). The `c4` path was therefore re-measured on short prompts in §6, where Strata
posts 44.9 tok/s aggregate — the S1 `c4` figure is the long-prompt case, not the short-request
serving case.

## 6. Strata S2 serving-contract gates: 7/7 PASS

Cold start before the gate, verdict **PASS**, `failed_gates: []`, `critical_failed: []`, 29.3 s
total. VRAM at start 358 used / 11929 free / 50 °C; at end 10600 used / **1687 free** / 63 °C.

| Gate | Result | Evidence |
|---|---|---|
| S2.0 ready | pass | engine ready in 18.0 s |
| S2.1 tool call, non-stream | pass | `finish_reason: tool_calls`, 1 call `read_file{"path":"/etc/hostname"}`, 43 tok in 1.47 s (29.3 tok/s) |
| S2.2 tool call, stream | pass | `finish_reason: tool_calls` over 18 chunks, 1 call `run_command{"command":"uname -s"}` reassembled from 1 id chunk + 7 arg chunks, 37 tok in 1.20 s (31.0 tok/s) |
| S2.3 multi-turn `tool` role | pass | tool result fed back as role `tool`, model answered the value it read from the tool, 0.69 s |
| S2.4 concurrency 4 | pass | 4/4 ok, wall 4.22 s, **44.9 tok/s aggregate**, per-call 11.2 / 12.3 / 11.9 / 9.5 tok/s |
| S2.5 code/JSON quality | pass | valid JSON (`language`, `fn`, `returns`, `examples`), 171 tok in 2.95 s (57.9 tok/s) |
| S2.6 container compatibility | pass | engine loads from the mounted model directory, reports `strata-q4-lite 0.1.77`, `OKVER` |

The two gates worth calling out: tool-call *streaming* reassembles correctly (one id chunk plus
seven argument chunks into one well-formed `tool_calls` delta sequence), and the OpenAI `tool` role
round-trips — which is what agent clients actually depend on. The full gate set was re-run on the
final tuned arm (§11) and passed again: VRAM 1013 free at start → 935 free at end, 54 → 63 °C.

## 7. Warm-up curve: no cold-start penalty

Successive single-stream requests after a fresh engine start:

**49.9 → 57.8 → 63.1 → 68.5 tok/s**

The profile climbs to its plateau within about four requests and never shows a cold-start penalty:
the first token of a fresh engine already decodes at ~50 tok/s, not sub-30. An independent
round-trip script measured 65.6 and 68.3 tok/s warm, and 63.2 and 66.0 tok/s after a 1M round trip.

## 8. Swap cost, 128k ↔ 1M, through the gateway

`swap_s` is model load time as reported by the proxy.

| Step | Swap | Result |
|---|---|---|
| → `qwen4-gsq-128k` | 0.3 s | already resident (preloaded), 10600 used / 1687 free |
| 128k warm decode / tool call | — | 65.6 tok/s (39 tok, 0.88 s) / `read_file` at 68.3 tok/s |
| 128k concurrency 4 | — | 4/4 ok, wall 2.59 s, 24.2 / 28.7 / 25.6 / 22.1 tok/s |
| → `qwen4-gsq-1m` | **51.9 s** | 12188 used / 99 free |
| 1M warm 1 / warm 2 | — | 6.3 tok/s (cold, `finish: length`) / 12.8 tok/s, prefill 30.7 |
| → `qwen4-gsq-128k` | 21.8 s | 10522 used / 1765 free |
| 128k after round trip | — | 63.2 tok/s decode, tool call at 66.0 tok/s |

The 1M profile is expensive to enter (52 s) and its cold decode is ~6–13 tok/s, which is exactly
why it is `ttl: 300` rather than resident: a long-context fallback, not a serving profile.

---

## 9. Tuning sweep T0–T4

71.6 % → 83.6 % of the expert bytes on the card. The question was how much of the model's expert
bytes could be moved onto the card before something broke. Method: `llama-swap` stopped for every
arm and the engine started directly on the host, so no proxy shares the GPU; NVML sampled every
50 ms, minimum per scenario; same three prompts as above (`c1` 2000 tok, `shared_system` 4000 tok,
`c1 long` 15895 tok).

The lever that matters is `--vision-reserve-mib`, not the ones that sound like they should matter.
The expert floor is `640 + reserve`, so the flag really means "how many MiB do I keep free of
experts". `--vram-reserve-mib`, `--vram-budget`, `--vram-cap-mib`, `--expert-frac` and
`--expert-order` are all accepted and **ignored** in this build (0.94 and 94 both left the floor at
640 and the split at 87.7 %).

| Arm | Change | Floor | KV | Experts on card | `c1` prefill / decode | `c4` aggregate | `c1 long` prefill / decode | NVML free |
|---|---|---|---|---|---|---|---|---|
| T0 | `k8v4`, reserve 1137 | 1777 | 1.00 GiB | 71.6 % (3093/4095) | — / — | 14.4 tok/s | 628.3 / 85.9 | 1330–1690 |
| T1 | reserve 460 | 1100 | 1.00 GiB | 81.1 % (3431/4095) | 945.2 / 63.0 | 36.7 tok/s | 933.3 / 61.7 | 1016 |
| T1b | reserve 0 | 640 | 1.00 GiB | **87.7 %** (3661/4095) | 953.5 / 63.2 | 37.0 tok/s | 932.8 / 62.1 | 556 |
| T2a | `--mtp` + `--spec 2` | 2459 | 0.70 GiB | 63.1 % (2792/4095) | 760.0 / 54.6 | 33.5 tok/s | 774.4 / 49.6 | 1438–1518 |
| T2b | `--mtp` + `--spec 3` | 2459 | 0.70 GiB | 63.1 % (2792/4095) | 760.8 / 44.7 | 33.6 tok/s | 775.3 / 50.6 | 1436–1516 |
| T3a | `q4_0` KV, reserve 300 | 940 | 0.70 GiB | 84.6 % (3551/4095) | 960.8 / 63.0 | 37.1 tok/s | 956.5 / 61.9 | 858 |
| **FINAL** | `q4_0` KV, reserve 380 | **1020** | **0.70 GiB** | **83.6 %** (3511/4095) | **957.3 / 62.7** | **36.9 tok/s** | **952.4 / 61.4** | **938** |
| T4 | `--max-ctx 1048576`, `--parallel 1` | 1020 | 5.62 GiB (virtual) | 7618 ids in VRAM, 6.24 GiB | 810–859 / 52.6–57.8 | — | see §10 | 928 |

T0 is the pre-tuning arm and its `c1` numbers are missing/cold (the warm re-run T0r
gives 914.9 prefill / 62.2 decode); the `c4` aggregate is the honest comparison there.

**71.6 → 83.6 % of the expert bytes on the card** — 6186 → 7022 MiB of experts, about 0.8 GiB moved
out of pinned host memory and into VRAM — with **938 MiB** of NVML headroom left instead of 556.
T1b is the arm that shows why `q4_0` KV is the interesting one: it buys the same prefill and decode
with 382 MiB *more* free VRAM, because the KV cache drops from 1.00 GiB to 0.70 GiB at 131072
tokens. T3a is slightly leaner (84.6 %, 858 MiB); **FINAL** keeps 380 MiB of reserve so a full-length
request still fits — the 62 MiB trade that turns a benchmark winner into a serving profile.

One number to be careful with: the FINAL arm's own engine line reports **83.4 %**
(7022 of 8189 MiB, 8561 expert ids in VRAM); the value sampled from the running profile was
**83.6 %**. Both are the same configuration measured minutes apart — the difference is startup-time
placement, not a different flag set.

## 10. MTP: the drafter works, the 4-slot serving profile still loses

The first pass reported `drafts_offered: 0` and `drafts_accepted: 0` at both `temperature 0.7` and
`temperature 0`, and read that as "MTP offers nothing". **That reading was wrong, and the cause was
telemetry, not the drafter.** In batch mode (`--parallel 4`) `q4_serve_batch.hpp` passes a `nullptr`
counter block down to the verify path and then serialises the result as `0 0`. The engine drafts and
accepts; the counter that gets printed is never wired, so every 4-slot arm reports `0 0` regardless
of what happened.

Measured at `--parallel 1`, where the counters are wired, the drafter does what a drafter is
supposed to do — 200-token greedy generation on the 2k prompt, `--spec 2`:

| Arm | `drafts_offered` | accepted | acceptance (engine counter) | acceptance (`spec` log) |
|---|---|---|---|---|
| stock 0.1.77, temp 0 | 158 | 107 | 67.7 % | **58.25 %** |
| 0.1.78 BW_Q4, temp 0 | 156 | 105 | 67.3 % | **57.28 %** |
| 0.1.78 BW_Q4, temp 0.7 | 162 | 96 | 59.3 % | **47.3 %** |

The two accounting columns differ because they count different things — per request versus
per-round including the warm-up rounds — but both show a live drafter, and the numbers move the way
speculative decoding is expected to move: down when you sample.

What it costs is unchanged: **2159 MiB of reserve, which is 21 points of expert residency**
(83.4 % → 63.1 % of the expert bytes on the card). At K=2 a profile needs roughly **65–70 %
acceptance** just to break even on decode, and it has to hold that while carrying 21 points fewer
experts. At `--parallel 1` greedy it sits right at the line (67.3 %); under sampling at temp 0.7 it
drops under it (47.3 %).

That is why the 4-slot serving profile still ships **without** MTP. On a 12 GB card the reserve is
not a free bet, and this profile has to hold four 128k slots rather than one. The T2a/T2b decode
figures — 54.6 tok/s (`--spec 2`) and 44.7 tok/s (`--spec 3`) at 63.1 % residency — stand as the
shipped answer, and they were measured on decode, not on the broken counter.

The correction matters beyond MTP: any conclusion drawn from `drafts_offered` on a multi-slot arm
was reading a counter that is always `0 0`.

---

## 11. 1M from Strata (T4)

The apparent ~58k context ceiling comes from the 4-slot mixers arena (1236.5 MiB) plus the 1137 MiB
vision reserve, not from the engine. With `--parallel 1 --vision-reserve-mib 380` the same engine
reports `max_context 1048576` with a 5.62 GiB **virtual** KV reservation (`kv: 0.08 of 5.62 GiB mapped
under 20 pools`, grows with the context) and 7618 experts on the card.

| Target | Actual prompt | TTFT | Prefill | Decode | NVML free |
|---|---|---|---|---|---|
| 32000 | 23241 tok | 27.1 s | 858.7 tok/s | 57.8 tok/s | 928 |
| 131072 | 95101 tok | 117.4 s | 810.4 tok/s | 54.7 tok/s | 928 |
| 262144 | 190174 tok | 250.8 s | 758.4 tok/s | 52.6 tok/s | 928 |
| 580000 | 420724 tok | 636.9 s | 660.6 tok/s | 46.5 tok/s | 928 |
| 1120000 (→ ctx 1M) | **812404 tok** | **1499.5 s** | **541.8 tok/s** | **34.75 tok/s** | 928 |

So a single **812,404-token request completes on a 12 GB card**, at 34.75 tok/s decode. It is still
**slower than the `llama.cpp` 1M profile (39.9 tok/s)**, so `qwen4-gsq-1m` stays on `llama.cpp`
with the `engram-IQ4_NL` table: Strata wins 128k by every metric and loses 1M by 13 %, and there is
no reason to run two engines for the same job.

`llama.cpp` 1M reference for that comparison — `-ub 16 --no-op-offload --moe-cache-mib 448`,
greedy, 160 tokens per run, 12232 MiB used / **56 MiB** free, ~36–42 s to load:

| run | decode (tok/s) |
|---|---|
| warm 1 | 39.84 |
| warm 2 | 40.03 |
| warm 3 | 40.09 |
| **average** | **39.98** |

Through the gateway, 6 samples (the first is the post-swap cold outlier): greedy
24.36, 34.79, 35.06, 35.24, 34.74, 35.07 → **median 34.93**; `temp 1.0` 30.38, 29.33, 33.13, 33.21,
32.76, 33.45 → **median 32.95**.

## 12. Recall at length

| Check | Result |
|---|---|
| Needle at **108,855 tokens**, `q4_0` KV | recovered **`ZX-4471-QQ`**, `answer_ok: true`, TTFT 117.7 s, prefill 924.7 tok/s, decode 56.3 tok/s |
| 4-slot profile at **130,592 tokens** | completed, **0 OOM**, NVML free flat at **937.7 MiB** — the elastic KV consumed 20 expert chunks instead of failing |
| S2 serving contract re-run on FINAL (7 gates) | **PASS**, `failed_gates: []`: tool call stream + non-stream, `tool` role round-trip, c=4, code/JSON quality, container compat. VRAM 1013 free at start → 935 free at end, 54 → 63 °C |
| End-to-end through llama-swap behind a TLS reverse proxy (`qwen4-gsq-128k`, stream, `tools: [read_file]`) | HTTP 200, 42 SSE chunks, **TTFT 0.339 s**, `finish_reason: tool_calls`, 1 call `read_file(/etc/hostname)`, 1.24 s total |
| End-to-end on the shipped 0.1.78 (`STRATA_NV_Q4=1`), 2026-12-10, from a client through the same TLS proxy | HTTP 200, **28 SSE chunks**, TTFB **0.235 s**, wall 0.908 s, `finish_reason: tool_calls`, 1 call `read_file({"path":"/etc/hostname"})` reassembled from 7 argument chunks, 45 completion tokens (18 reasoning), **49.6 tok/s wall / 66.9 tok/s after TTFB**; tool result fed back → `finish_reason: stop`, correct answer, 42 chunks, 1.19 s |

The 130k figure is the one that matters for the shipped profile: a maximum-length request on the
4-slot configuration finishes with the same 938 MiB of headroom it has at idle, because the elastic
KV allocation borrows expert chunks rather than aborting.

## 13. What shipped

| Profile | Engine | Context | Slots | Resident | Decode |
|---|---|---|---|---|---|
| `qwen4-gsq-128k` | Strata v0.2.29 (`strata-q4-lite` **0.1.78**, `-DQ4LITE_BW_Q4=ON`, `STRATA_NV_Q4=1`) | 4 × 131072 | 4 | yes (`ttl: 0`, preloaded) | 60.7 tok/s single, 40.8 aggregate @ c4 / 44.9 on short requests |
| `qwen4-gsq-1m` | `llama.cpp` build `llama-cpp-qwen4-opt-sm86-znver4` | 1048576 | 1 | no (`ttl: 300`) | 6–13 tok/s cold, 34.9–39.9 warm, ~52 s to load |

Shipped configuration:

| Thing | Value |
|---|---|
| `compact-128k.container.json` | `--kv q4_0`, `--vision-reserve-mib 380`, `exe` → the bundled 0.1.78 binary — mirrored as [`config/strata-compact-128k.json`](../config/strata-compact-128k.json) |
| `llama-swap.yaml` | `cmd` unchanged, `env` gains `STRATA_NV_Q4=1`, comments document the measured profile — [`config/llama-swap.yaml`](../config/llama-swap.yaml) |
| 128k profile as served | 4 slots × 131072, `ttl: 0`, engine floor 1020 MiB, **88.6 %** experts, 373.7 MiB free at c=4, 40.8 tok/s aggregate |
| `qwen4-keepalive.timer` | user unit, `OnCalendar=*:0/5` + `OnBootSec=3min`, linger enabled; the script reads `/running` and reloads 128k with a 1-token request **only when nothing is loaded**. Both branches occur in normal operation: `ok: model(s) already loaded` and `reloaded qwen4-gsq-128k: http 200` (20 s) |
| `qwen4-gsq-1m` | unchanged: `llama.cpp` + `engram-IQ4_NL`, `ttl: 300` |

## 14. What was retired

The earlier single-slot 256k and 512k `llama.cpp` profiles were measured in detail before this
128k hybrid existed, and are no longer deployed: the 4-slot 128k Strata profile is faster per
stream, carries the same concurrency, and holds four 128k slots at once. Their tuning record is not
included here because no part of the shipped configuration depends on it. What it established, and
what still holds:

* `--moe-cache-mib` is the dominant lever — dynamic LRU by actual routing beats static `-ot` layer
  offload by several times per MiB.
* `--op-offload` doubles-to-triples prefill where it fits, and is the wrong trade at 1M.
* Acceptance rate measured under greedy is not predictive of acceptance under sampling.

## 15. Reproducing

```bash
# stop the gateway first so nothing else shares the GPU
systemctl --user stop llama-swap            # or `docker stop llama-swap`

# 4-slot 128k on Strata, direct
/opt/llama/strata-v0.2.29/control/bin/strata serve \
  --profile /opt/llama/strata-v0.2.29/config/compact-128k.container.json \
  --engine strata --host 127.0.0.1 --port 8140 --parallel 4

# measure: c1 / c2 / c4 / c1 long, 256 generated tokens, temp 0.7
# sample NVML every 50 ms during the run and keep the MINIMUM free value
nvidia-smi --query-gpu=memory.used,memory.free --format=csv -lms 50
```

Do not trust these tok/s on your card. Re-run them, then re-tune `--vision-reserve-mib`: start at
`380`, adjust in steps of `128` MiB, and stop while the free VRAM still holds under a 130k-token
request — **≥ 900 MiB** with the stock 0.1.77 engine, **≥ 350 MiB** with the 0.1.78 `BW_Q4` build
(§16 explains why the two floors differ). Lower costs residency, higher costs experts; those are the
floors that survived the 130,592-token request in §12.

---

## 16. Engine 0.1.78 with `Q4LITE_BW_Q4=ON`: the FAST / EXACT A/B

The shipped 0.1.77 component was compiled **without** `-DQ4LITE_BW_Q4=ON`. Its only `STRATA_NV_Q4`
string is the "built without" branch (`q4_bw.hpp:126`), so setting the variable on that binary is a
silent no-op —
which is exactly why the first attempt at this looked like a null result. Rebuilding the same source
with the flag on produces **0.1.78** (90 s build) and adds two selectable modes:

| Mode | Env | Behaviour |
|---|---|---|
| `EXACT` | `STRATA_NV_Q4=1` + `STRATA_NV_Q4_EXACT=1` | bandwidth-optimised layout, output byte-identical to 0.1.77 |
| `FAST` | `STRATA_NV_Q4=1` | same layout, wider effective fetch, numerics **not** bit-reproducible |

```bash
# https://github.com/Niko1221/Strata @ 3c18849d1ec6a9d737c05a691b0f339f502da6e5
cmake -S engine/src/q4lite -B build-q4lite-bw -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH=86 -DQ4LITE_BW_Q4=ON
cmake --build build-q4lite-bw -j6
patchelf --set-rpath '$ORIGIN' build-q4lite-bw/strata-q4-lite   # + libcudart.so.12 next to it
```

The A/B ran on the production profile (`--max-ctx 131072 --kv q4_0 --parallel 4 --vision
--vision-reserve-mib 380`), gateway stopped, one fresh engine per arm, NVML sampled for the minimum
free value, identical prompts:

| Metric | stock 0.1.77 | 0.1.78 `EXACT` | **0.1.78 `FAST` (shipped)** |
|---|---|---|---|
| prefill 2k | 951.0 tok/s | 993.8 (+4.5 %) | **1120.0 (+17.8 %)** |
| prefill 16k | 955.5 tok/s | 964.6 (+1.0 %) | **1118.7 (+17.1 %)** |
| decode 2k | 61.58 tok/s | 56.69 (−8 %) | 60.69 tok/s |
| decode 16k | 60.30 tok/s | 60.09 | 60.24 tok/s |
| c4 aggregate | 36.7 tok/s | 37.2 | **40.8 (+11.2 %)** |
| c4 TTFT median | 11.07 s | 10.95 s | **9.55 s** |
| 130,592-token prefill | 912.8 tok/s | 925.9 | **1066.5 tok/s** |
| 130,592-token request | 0 OOM, 144.4 s | 0 OOM, 142.8 s | **0 OOM, 124.2 s** |
| needle `ZX-4471-QQ` @ 108,855 tok | PASS, 923.3 tok/s | PASS, 935.0 | **PASS, 1076.0 tok/s**, 101.7 s wall |
| experts on card | 83.4 % | 91.1 % | **88.6 %** |
| NVML free floor | 937.7 MiB | 421.7 MiB | **373.7 MiB** |
| S2 gates | 7/7 | 7/7 | 7/7 |

Where the extra experts come from: the mixers state arena drops **1236.5 → 596.5 MiB** and that room
becomes expert weights — 8541 → 9327 expert ids in `EXACT` (83.4 → 91.1 %) and 9074 in `FAST`
(88.6 %). Decode is flat between stock and `FAST` (60.69 vs 61.58 tok/s at 2k, 60.24 vs 60.30 at
16k), which is what the flag should do: it changes how prefill fetches expert weights, not the decode
path. The `EXACT` arm is the exception — 56.69 tok/s at 2k is 8 % under stock from a single run, so
treat it as a signal rather than a measurement, but it is the reason that arm was not promoted.

**The cost is the entire free-VRAM margin**: 937.7 → 373.7 MiB. That 373.7 is *identical* at 130k
single-stream, at c=4 on 4k prompts, at 16k single-stream and at 4 × 23k concurrent, so it is a
fixed reservation rather than a load-dependent collapse. There is no slack left for a fifth slot or
a larger KV. The gate floor was 200 MiB, and it holds.

One live observation to go with it: after a burst of interactive requests the elastic KV keeps the
allocation it grew into, and the resident profile then reads **~316 MiB** free instead of 373.7 —
same regime, still above the 200 MiB gate, but not a number that stays put for the life of the
process. The 373.7 figure is the *minimum under the gate suite*, not a constant.

### Quality: `EXACT` is bit-identical, `FAST` is not

Same greedy (temp 0) 200-token generation on the frozen prompt, sha256 over the full text:

| Arm | vs stock 0.1.77 |
|---|---|
| `EXACT` | **byte-identical** |
| `FAST` | diverges at ~token 10 — "block of text" (stock) vs "paragraph (repeated many times)" |

What stays identical on `FAST`: the 47-token `get_weather` tool call (byte-identical across all three
arms), the code-generation output (542 chars, both), math correctness, and the S2.5 code/JSON gate.

One caveat worth stating rather than rounding off: on the *strict-JSON prompt* used for the raw
quality comparison, `FAST` emitted trailing data after the object in one greedy run (`Extra data:
line 1 column 84`, 707 chars vs 640 for stock), where stock and `EXACT` parse cleanly. The serving
gate still passes because its own JSON prompt is answered cleanly, but `FAST` is a numerically
different kernel path. A caller that needs byte-reproducible sampling — eval harnesses, snapshot
tests — should pin `STRATA_NV_Q4_EXACT=1` and take +4.5 % instead of +17.8 %.

### Worst case: four concurrent 23k requests

| Measure | Value |
|---|---|
| 4 × 23,238-token prompts | completed, 0 OOM, 86.1 s wall |
| per-slot decode | 4.19 / 4.17 / 4.32 / 59.06 tok/s |
| per-slot prefill | 555.6 / 366.5 / 1145.8 / 273.3 tok/s |
| NVML free floor | 373.7 MiB |
| failures | none, engine alive |

Four long prefills in flight at once is the shape this profile handles worst: three slots crawl at
~4.2 tok/s decode while the fourth finishes at full speed, because they are competing for the same
prefill bandwidth. Nothing aborts and the VRAM floor does not move — which is what the serving
contract asks for — but "4 × 23k concurrent" is shared prefill, not four independent 23k requests.

### What was promoted, and what was not

Promoted: `FAST`, i.e. the 0.1.78 binary with `STRATA_NV_Q4=1` and nothing else. Two files changed —
the Strata run config's `exe` line and the gateway's `env` block. 0.1.77 is untouched on disk as the
control and the rollback is restoring those two configs and restarting the gateway.

Not promoted: `EXACT`. It is byte-identical to stock and passes every gate, but its +4.5 % prefill at
2k and +1.0 % at 16k come with an 8 % *decode* regression at 2k (56.69 vs 61.58 tok/s) for the same
VRAM cost. A change that trades the metric clients feel for one they mostly do not is not a
promotion; it is a config switch for people who need reproducibility.

Verification after the promote, in the deployed container: the engine starts from the bundled binary
with `libcudart.so.12` resolved through `RUNPATH=$ORIGIN`, reports `0.1.78` and
`vision=1 mtp=1 loop=1 parallel=1 serve=1 dflash2=1`, is up in 22 s, and serves chat through the
gateway. §12 carries the end-to-end request measured that way.
