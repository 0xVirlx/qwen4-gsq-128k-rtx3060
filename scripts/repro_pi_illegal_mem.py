#!/usr/bin/env python3
"""repro_pi_illegal_mem.py - faithful reproduction of Pi's multi-turn agent traffic.

Targets a llama-swap endpoint in front of Strata q4-lite and reproduces
    forward: logits D2H: an illegal memory access was encountered
which production Pi traffic hit at ~38k input tokens on turn 9 of a real session.

What the reproducer mirrors from the real Pi session (see the llama-swap activity
table, 2026-12-10 09:45:58 -> 09:53:49, input_tokens 11181 -> 37931 -> crash):
  * a long system prompt (~4.5k tokens) and 9 tool definitions in every request,
  * consecutive turns of ONE conversation, each request re-sending the whole
    history, so the prefix cache is reused and the KV pool has to grow,
  * assistant turns that answer with `tool_calls` followed by `role: tool` results,
  * several conversations at once (c=2 / c=4) so more than one KV slot is live,
  * streaming SSE, temperature 0.

Detection is deliberately independent of the HTTP layer, because llama-swap
answers 200 with an empty stream when the engine dies (that is exactly what the
production log shows at 09:53:49: status 200, 0 input, 0 output, 35.59 s):
  1. the kernel ring buffer (Xid 31 = MMU fault, the ground truth),
  2. the engine log inside the container ("illegal memory access"),
  3. an empty/truncated stream on a request that had real prompt tokens.

Usage:
  python3 repro_pi_illegal_mem.py --passes 2 --concurrency 4
  python3 repro_pi_illegal_mem.py --base-url http://127.0.0.1:11434 --turns 10
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

try:
    import pynvml
except ImportError:                       # the sampler is optional
    pynvml = None

ENGINE_LOG = "/tmp/strata-compact-128k.engine.log"
CONTAINER = "llama-swap"
MODEL = "qwen4-gsq-128k"   # the id Pi sends; llama-swap maps it to qwen4-35b-a3b-compact upstream

# ---------------------------------------------------------------- prompt material

PARA = (
    "The workspace keeps the build notes for the quantiser in "
    "`tools/q4/notes/`; every note is a Markdown file with a YAML front matter "
    "block that lists the calibration set, the block size and the tolerance used "
    "for the round-trip check. When a note disagrees with the manifest, the "
    "manifest wins, because the manifest is generated from the same run that "
    "produced the tensors and the notes are written afterwards by hand. "
    "Record every decision you take in `decisions.md`, newest entry first, with "
    "the reason, the alternative you rejected and the exact command you ran. "
)

SYSTEM_TAIL = (
    "You are Pi, a coding agent working in a terminal on the user's machine. You "
    "act, you do not lecture. Read a file before you edit it, keep the diff small, "
    "run the tests before you claim anything works, and stop when the requested "
    "outcome is reached. Use the tools you have; never invent their output. When a "
    "step fails twice, change approach instead of retrying."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command and return its stdout and stderr.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command to run."},
            "timeout": {"type": "integer", "description": "Seconds before the command is stopped."}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file with an optional line offset and limit.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a UTF-8 file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit", "description": "Exact string replacement in a file.",
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"}, "old_string": {"type": "string"},
            "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}},
            "required": ["file_path", "old_string", "new_string"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search the tree for a regular expression.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"},
            "glob": {"type": "string"}, "context_lines": {"type": "integer"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "glob", "description": "List the files matching a glob pattern.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "todo", "description": "Track the task list of the session.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["read", "write"]},
            "todos": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "content": {"type": "string"},
                "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]}}}}},
            "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "task", "description": "Delegate a self-contained search to a child agent.",
        "parameters": {"type": "object", "properties": {
            "description": {"type": "string"}, "prompt": {"type": "string"},
            "subagent_type": {"type": "string"}},
            "required": ["description", "prompt", "subagent_type"]}}},
    {"type": "function", "function": {
        "name": "web_fetch", "description": "Fetch a public URL and return its text.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}, "max_chars": {"type": "integer"}},
            "required": ["url"]}}},
]


def build_system(reps):
    """A long agent system prompt, the way Pi's own prompt grows with the repo rules."""
    blocks = ["# Project rules\n", SYSTEM_TAIL, "\n\n## Workspace notes\n"]
    for i in range(reps):
        blocks.append(f"\n### Note {i + 1}\n\n{PARA}")
    return "".join(blocks)


TURN_TASKS = [
    "Find the file that defines the quantiser's block size and tell me the value.",
    "The round-trip tolerance in note 3 disagrees with the manifest. Which one wins, and why?",
    "Add a `--check` flag to the round-trip tool that only reports, without writing.",
    "Run the round-trip check on the two smallest calibration shards and report the worst error.",
    "Write the decision you just took into decisions.md, newest entry first.",
    "Now grep the tree for any other place that hardcodes the tolerance.",
    "Refactor those call sites to read the manifest instead, keeping the diff small.",
    "Run the tests, then tell me exactly which ones fail and why.",
    "Summarise the whole change in five bullets with the commands you ran.",
    "Finally, check whether the build notes mention the block size anywhere else.",
]


def tool_result_for(i, text_tokens):
    body = ("".join(f"line {n:04d}: {PARA[:60]} tolerance=0.00390625 blocksize=64\n"
                    for n in range(1, text_tokens // 12 + 1)))
    return f"exit 0\n{body}"


# ---------------------------------------------------------------- http plumbing

def auth_headers(key, accept=None):
    """The request headers; the gateway's token, when one is configured, goes in Authorization."""
    headers = {"Content-Type": "application/json"}
    if accept:
        headers["Accept"] = accept
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def post_stream(base, key, payload, timeout):
    """POST one streaming chat completion. Returns (text, usage, ok, err, ttft)."""
    headers = auth_headers(key, "text/event-stream")
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                data=json.dumps(payload).encode(),
                                headers=headers, method="POST")
    t0 = time.perf_counter()
    ttft = None
    parts, usage, done = [], {}, False
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    return "".join(parts), usage, False, json.dumps(obj["error"])[:300], ttft
                if obj.get("usage"):
                    usage = obj["usage"]
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                # Pi sees tool_calls in the stream too; count them so the turn is
                # shaped like a real agent turn and not like plain chat
                for tc in (delta.get("tool_calls") or []):
                    fn = (tc.get("function") or {}).get("name")
                    if fn:
                        parts.append(f"<tool_call {fn}>")
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(piece)
    except urllib.error.HTTPError as e:
        return "".join(parts), usage, False, f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}", ttft
    except Exception as e:                                   # noqa: BLE001 - a dead engine
        return "".join(parts), usage, False, f"{type(e).__name__}: {e}"[:300], ttft
    ok = done and bool(usage.get("prompt_tokens") or parts)
    return "".join(parts), usage, ok, "" if ok else "stream ended without [DONE]", ttft


def health_probe(base, key):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": "Reply with OK only."}],
               "max_tokens": 8, "temperature": 0.0, "stream": False}
    headers = auth_headers(key)
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            json.loads(r.read().decode())
        return True, ""
    except Exception as e:                                   # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:200]


# ---------------------------------------------------------------- nvml sampler

class VramSampler(threading.Thread):
    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period = period
        self.min_free = None
        self.max_used = None
        self.samples = 0
        self.stop = threading.Event()

    def run(self):
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:                                    # noqa: BLE001
            return
        while not self.stop.is_set():
            try:
                m = pynvml.nvmlDeviceGetMemoryInfo(h)
                if self.min_free is None or m.free < self.min_free:
                    self.min_free = m.free
                if self.max_used is None or m.used > self.max_used:
                    self.max_used = m.used
                self.samples += 1
            except Exception:                                # noqa: BLE001
                pass
            time.sleep(self.period)


# ---------------------------------------------------------------- ground truth

def xid_count(since_epoch):
    try:
        out = subprocess.run(["journalctl", "-k", "--since", f"@{int(since_epoch)}", "--no-pager"],
                             capture_output=True, text=True, timeout=60).stdout
        xids = [ln for ln in out.splitlines() if "Xid" in ln]
        return len(xids), xids[-4:]
    except Exception as e:                                   # noqa: BLE001
        return -1, [f"journalctl failed: {e}"]


def engine_illegal(since_epoch):
    try:
        out = subprocess.run(["docker", "exec", CONTAINER, "cat", ENGINE_LOG],
                             capture_output=True, text=True, timeout=120).stdout
        hits = [ln for ln in out.splitlines() if "illegal memory access" in ln]
        recent = [ln for ln in hits if _log_epoch(ln) >= since_epoch - 5]
        return len(recent), recent[-4:]
    except Exception as e:                                   # noqa: BLE001
        return -1, [f"engine log failed: {e}"]


def _log_epoch(line):
    # [strata] 2026-12-10 09:53:49 native ERR forward: ...
    try:
        stamp = line.split("[strata] ")[1][:19]
        return time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M:%S")) - time.timezone
    except Exception:                                        # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------- the conversation

class Conversation(threading.Thread):
    """One Pi conversation: system + tools + growing history with tool_calls/tool roles."""

    def __init__(self, cid, args, shared):
        super().__init__(daemon=True)
        self.cid = cid
        self.args = args
        self.shared = shared
        self.messages = [{"role": "system", "content": shared["system"]}]
        self.log = []
        self.crashed = False
        self.failed_turn = None
        self.error = ""

    def run(self):
        for turn in range(self.args.turns):
            if self.shared["abort"].is_set():
                break
            self.messages.append({"role": "user", "content":
                                  f"[conversation {self.cid} turn {turn + 1}] {TURN_TASKS[turn % len(TURN_TASKS)]}"})
            payload = {"model": MODEL, "messages": self.messages, "tools": TOOLS,
                       "max_tokens": self.args.max_tokens, "temperature": 0.0, "stream": True,
                       "stream_options": {"include_usage": True}}
            t0 = time.perf_counter()
            text, usage, ok, err, ttft = post_stream(self.args.base_url, self.args.key,
                                                     payload, self.args.request_timeout)
            dt = time.perf_counter() - t0
            ptok = usage.get("prompt_tokens", 0)
            ctok = usage.get("completion_tokens", 0)
            self.log.append({"turn": turn + 1, "prompt_tokens": ptok, "completion_tokens": ctok,
                             "seconds": round(dt, 2), "ttft": round(ttft, 2) if ttft else None,
                             "ok": ok, "error": err})
            print(f"[c{self.cid} t{turn + 1}] in={ptok:6d} out={ctok:5d} {dt:6.2f}s "
                  f"ttft={'-' if ttft is None else f'{ttft:.2f}'} {'ok' if ok else 'FAIL ' + err}",
                  flush=True)
            if not ok:
                self.crashed = True
                self.failed_turn = turn + 1
                self.error = err
                self.shared["abort"].set()
                break
            # the assistant turn of a real agent: a tool call, then its result
            name = ["bash", "read_file", "grep", "edit", "write_file", "glob"][turn % 6]
            call_id = f"call_{self.cid}_{turn}"
            self.messages.append({"role": "assistant", "content": text[:400] or None,
                                  "tool_calls": [{"id": call_id, "type": "function",
                                                  "function": {"name": name,
                                                               "arguments": json.dumps(
                                                                   {"command": "python3 -m tools.q4.roundtrip --check",
                                                                    "path": "tools/q4/notes/03-tolerance.md",
                                                                    "pattern": "tolerance"})}}]})
            self.messages.append({"role": "tool", "tool_call_id": call_id,
                                  "name": name, "content": tool_result_for(turn, self.args.tool_result_tokens)})


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:11434",
                    help="llama-swap directly (port 8080/11434) or the gateway in front of it")
    ap.add_argument("--key-env", default="LLAMA_SWAP_TOKEN",
                    help="env var holding the bearer token (value is never printed)")
    ap.add_argument("--env-file", default="",
                    help="optional KEY=VALUE file to read the token from when the env var is unset")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--system-reps", type=int, default=62, help="agent rules; 62 -> first prompt ~11k tokens, as in the Pi session")
    ap.add_argument("--tool-result-tokens", type=int, default=2400, help="tokens of each `role: tool` result (Pi returns big file/command output)")
    ap.add_argument("--request-timeout", type=int, default=1800)
    ap.add_argument("--probe-each-pass", action="store_true", default=True)
    ap.add_argument("--model", default=MODEL, help="model id the client sends (Pi sends qwen4-gsq-128k)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    key = None
    if args.key_env:
        key = os.environ.get(args.key_env)
        if not key and os.path.exists(args.env_file):
            with open(args.env_file) as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith(args.key_env + "="):
                        key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
    args.key = key or ""
    MODEL = args.model

    system = build_system(args.system_reps)
    print(f"repro: base={args.base_url} model={MODEL} passes={args.passes} "
          f"c={args.concurrency} turns={args.turns} system_chars={len(system)} auth={'yes' if key else 'none'}",
          flush=True)

    report = {"base_url": args.base_url, "model": MODEL, "system_chars": len(system),
              "concurrency": args.concurrency, "turns": args.turns, "passes": []}
    total_crashes = 0

    for p in range(args.passes):
        t_start = time.time()
        vram = VramSampler()
        vram.start()
        shared = {"system": system, "abort": threading.Event()}
        convs = [Conversation(i + 1, args, shared) for i in range(args.concurrency)]
        for c in convs:
            c.start()
        for c in convs:
            c.join()
        vram.stop.set()
        time.sleep(1.0)

        probe_ok, probe_err = health_probe(args.base_url, args.key) if args.probe_each_pass else (True, "")
        nxid, xid_lines = xid_count(t_start)
        nill, ill_lines = engine_illegal(t_start)
        crashed = any(c.crashed for c in convs)
        if crashed or nxid > 0 or nill > 0:
            total_crashes += 1
        entry = {"pass": p + 1, "seconds": round(time.time() - t_start, 1),
                 "crashed_stream": crashed,
                 "failed_conversations": [{"cid": c.cid, "turn": c.failed_turn, "error": c.error}
                                          for c in convs if c.crashed],
                 "xid31_count": nxid, "xid_lines": xid_lines,
                 "engine_illegal_count": nill, "engine_illegal_lines": ill_lines,
                 "vram_min_free_mib": round(vram.min_free / 2**20, 1) if vram.min_free else None,
                 "vram_max_used_mib": round(vram.max_used / 2**20, 1) if vram.max_used else None,
                 "vram_samples": vram.samples,
                 "health_after": {"ok": probe_ok, "error": probe_err},
                 "conversations": [{"cid": c.cid, "turns": c.log} for c in convs]}
        report["passes"].append(entry)
        print(f"== pass {p + 1}: crashed_stream={crashed} xid31={nxid} engine_illegal={nill} "
              f"vram_min_free={entry['vram_min_free_mib']} MiB health={'ok' if probe_ok else probe_err}",
              flush=True)
        if crashed or nxid > 0:
            print(f"   !!! illegal memory access reproduced on pass {p + 1}", flush=True)
            for ln in (xid_lines + ill_lines)[-6:]:
                print("   " + ln, flush=True)
            break

    report["verdict"] = "CRASH" if total_crashes else "CLEAN"
    report["crashed_passes"] = total_crashes
    out = args.out or os.path.join(os.getcwd(),
                                  f"repro_pi_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nVERDICT: {report['verdict']}  (crashed passes {total_crashes}/{args.passes})")
    print(f"report: {out}")
    return 0 if not total_crashes else 3


if __name__ == "__main__":
    sys.exit(main())
