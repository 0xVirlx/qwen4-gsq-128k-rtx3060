#!/usr/bin/env python3
"""Deterministic reproducer for the Strata q4-lite elastic-KV 2 MiB chunk boundary fault.

Root cause (Niko1221/Strata #8005, #8666):

  engine/src/q4lite/q4_kv_elastic.cu:24-28

      int64_t chunks_for(int64_t cells, uint64_t gran) const {
          const uint64_t b = static_cast<uint64_t>(std::max<int64_t>(cells, 0)) * per_cell + extra;
          return std::min<int64_t>(total_chunks, static_cast<int64_t>((b + gran - 1) / gran));
      }

maps ceil(cells * per_cell / gran) chunks. For q4_0 on Qwen4-35B-A3B
per_cell = nkv(4) * (hd(128)/32) * sizeof(block_q4_0)(18) = 288 B, so

      2 MiB / 288 B = 7281.77... cells per VMM chunk

but the KV writer writes whole 4-cell QSA pages (4 * 288 = 1152 B), and a
1152 B page does not divide the 2 MiB chunk either. Crossing any boundary
(7281, 14563, 21845, 29127, 36409) writes up to 432 B past the last mapped
chunk -> Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_WRITE -> "forward: ... an illegal
memory access was encountered".

The harness pins the exact token counts around each dangerous cell count,
because prompt_tokens == KV cells for a fresh (non-cached) request.

Filler calibration: the literal " the" is exactly 1 token and the chat
template adds 22 tokens, so " the" * (target - 22) is exactly `target` tokens.
Every probe verifies the engine's reported prompt_tokens and records a
mismatch instead of silently testing the wrong boundary.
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

TEMPLATE_OVERHEAD = 22
UNIT = " the"

# The exact dangerous cell counts (2 MiB / 288 B per chunk, 4-cell pages).
DANGEROUS = [7281, 14563, 21845, 29127, 36409]


def filler(n_tokens):
    """A user message whose prompt_tokens is exactly n_tokens (verified by caller)."""
    return UNIT * max(0, n_tokens - TEMPLATE_OVERHEAD)


def xid_count():
    """Total Xid entries in the kernel ring buffer (needs passwordless sudo)."""
    try:
        out = subprocess.run(
            ["sudo", "-n", "journalctl", "-k", "-q"],
            capture_output=True, text=True, timeout=60,
        ).stdout
    except Exception:
        return None
    return sum(1 for ln in out.splitlines() if "Xid" in ln)


def xid_tail(n=4):
    try:
        out = subprocess.run(
            ["sudo", "-n", "journalctl", "-k", "-q"],
            capture_output=True, text=True, timeout=60,
        ).stdout
    except Exception:
        return []
    return [ln for ln in out.splitlines() if "Xid" in ln][-n:]


def post(url, payload, timeout):
    """POST one chat completion. Returns (http_status, parsed_or_text, seconds)."""
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = body
        return e.code, parsed, time.time() - t0
    except Exception as e:                       # connection reset, timeout, engine death
        return 0, {"transport": repr(e)}, time.time() - t0


def err_text(parsed):
    if isinstance(parsed, dict):
        if "error" in parsed:
            e = parsed["error"]
            return e.get("message", str(e)) if isinstance(e, dict) else str(e)
        if "transport" in parsed:
            return parsed["transport"]
        return ""
    return str(parsed)


def classify(status, parsed):
    """-> (ok, verdict) where verdict is a short machine tag."""
    msg = err_text(parsed).lower()
    if status == 200:
        return True, "200"
    if "illegal memory access" in msg:
        return False, "illegal-memory-access"
    if "engine stopped" in msg or "process exited" in msg:
        return False, "engine-died"
    if status == 0:
        return False, "transport"
    return False, "http-%d" % status


class Runner:
    def __init__(self, url, model, max_tokens, timeout, out_path, tools, stream):
        self.url = url
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.out_path = out_path
        self.tools = tools
        self.stream = stream
        self.lock = threading.Lock()
        self.rows = []
        self.xid0 = xid_count()

    def probe(self, label, target_tokens, messages=None, extra=None):
        """One request pinned to `target_tokens` prompt tokens (if messages is None)."""
        if messages is None:
            messages = [{"role": "system", "content": "You are a coding agent. Be terse."},
                        {"role": "user", "content": filler(target_tokens)}]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "stream": self.stream,
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = True
        if extra:
            payload.update(extra)

        before = xid_count()
        status, parsed, dt = post(self.url, payload, self.timeout)
        after = xid_count()

        ok, verdict = classify(status, parsed)
        got = None
        if isinstance(parsed, dict):
            got = parsed.get("usage", {}).get("prompt_tokens")
        new_xid = (after - before) if (before is not None and after is not None) else None

        row = {
            "label": label,
            "target": target_tokens,
            "prompt_tokens": got,
            "exact": (got == target_tokens) if got is not None else None,
            "http": status,
            "ok": ok,
            "verdict": verdict,
            "new_xid": new_xid,
            "seconds": round(dt, 2),
            "err": err_text(parsed)[:300],
        }
        with self.lock:
            self.rows.append(row)
            with open(self.out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        flag = "OK " if ok else "FAIL"
        x = "" if not new_xid else "  XID+%d" % new_xid
        print("%s %-26s target=%-6s exact=%-5s %-24s %5.1fs%s%s"
              % (flag, label, target_tokens, row["exact"], verdict, row["seconds"], x,
                 ("" if ok else "  " + row["err"][:90])), flush=True)
        return row

    def summary(self):
        total = len(self.rows)
        okn = sum(1 for r in self.rows if r["ok"])
        xid = xid_count()
        newx = (xid - self.xid0) if (xid is not None and self.xid0 is not None) else None
        print("\n=== SUMMARY ===")
        print("requests      : %d" % total)
        print("http 200      : %d / %d (%.1f %%)" % (okn, total, 100.0 * okn / total if total else 0))
        print("new Xid 31    : %s" % newx)
        print("total Xid now : %s (baseline %s)" % (xid, self.xid0))
        bad = [r for r in self.rows if not r["ok"]]
        if bad:
            print("failures      :")
            for r in bad[:20]:
                print("  %-26s target=%-6s %-24s %s"
                      % (r["label"], r["target"], r["verdict"], r["err"][:110]))
        for ln in xid_tail(4):
            print("  XID: " + ln[:150])
        return {"total": total, "ok": okn, "new_xid": newx, "failures": bad}

    def wait_ready(self, deadline_s=600):
        """llama-swap restarts the engine after a crash; wait for it to answer again."""
        t0 = time.time()
        while time.time() - t0 < deadline_s:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=30) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(5)
        return False


TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the workspace and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "absolute path"}},
            "required": ["path"],
        },
    },
}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen4-gsq-128k")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tools", action="store_true", help="attach a real tool spec")
    ap.add_argument("--stream", action="store_true", help="stream the response")
    ap.add_argument("--conc", type=int, default=1, help="concurrent requests at the boundaries")
    ap.add_argument("--only", default=None, help="comma list of boundaries to hit")
    ap.add_argument("--skip-multiturn", action="store_true")
    args = ap.parse_args()

    out_path = args.out or ("kv-boundaries-%s.jsonl"
                            % time.strftime("%Y%m%d-%H%M%S", time.gmtime()))
    targets = DANGEROUS
    if args.only:
        targets = [int(x) for x in args.only.split(",")]

    r = Runner(args.url, args.model, args.max_tokens, args.timeout, out_path,
               TOOLS if args.tools else None, args.stream)
    print("out=%s  model=%s  tools=%s stream=%s conc=%d  xid_baseline=%s"
          % (out_path, args.model, args.tools, args.stream, args.conc, r.xid0), flush=True)
    print("dangerous cells: %s  (2 MiB / 288 B = 7281.77, 4-cell pages of 1152 B)\n"
          % DANGEROUS, flush=True)

    # --- phase 1: each exact boundary, +/- 1 token, sequential -------------------
    for b in targets:
        for t in (b - 1, b, b + 1):
            row = r.probe("edge@%d" % b, t)
            if not row["ok"]:
                # the engine is down; wait for llama-swap to bring it back
                if not r.wait_ready():
                    print("!! engine did not come back; stopping", flush=True)
                    return 1

    # --- phase 2: concurrency right at the worst boundary ------------------------
    if args.conc > 1:
        print("\n-- concurrent c=%d at 21845 --" % args.conc, flush=True)
        threads = []
        for i in range(args.conc):
            t = threading.Thread(target=r.probe, args=("conc@21845#%d" % i, 21845))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(1800)
        r.wait_ready()

    # --- phase 3: multi-turn growth across every boundary ------------------------
    if not args.skip_multiturn:
        print("\n-- multi-turn growth 18K -> 21845 -> 25K -> 30K -> 36409 -> 40K --", flush=True)
        r.probe("growth@18000", 18000)
        r.probe("growth@21845", 21845)
        r.probe("growth@25000", 25000)
        r.probe("growth@30000", 30000)
        r.probe("growth@36409", 36409)
        r.probe("growth@40000", 40000)

    res = r.summary()
    return 0 if (res["total"] and res["ok"] == res["total"] and not res["new_xid"]) else 1


if __name__ == "__main__":
    sys.exit(main())
