"""Qwen4 HTTP serving checks against a running local server (`run.py serve -m QWEN4_MODEL`).

Stdlib client only; no model loading or process management. Checks:
  1. readiness (/health) and /v1/models;
  2. greedy chat with reasoning_effort "off": the answer, and no reasoning_content;
  3. the same question with reasoning_effort "low": reasoning_content split out, same answer;
  4. an effort the Qwen4 template rejects ("medium") returns 400;
  5. a sampled streaming request (temperature 0.7, top-k 20, top-p 0.95) completes;
  6. prefix reuse: two requests sharing a ~3k-token system prompt (past QSA's 2,048-token index
     budget, so the restored pooled-key plane is used); the second reports cached prefill
     tokens past the budget (needs --prefix-cache on).
Writes the responses and usage (timings, MTP draft counts) to --output.
"""
import argparse
import http.client
import json
import sys
import time
from pathlib import Path


def request(port, method, path, body = None, timeout = 600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout = timeout)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body = data, headers = {"Content-Type": "application/json"} if data else {})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    try:
        return resp.status, json.loads(raw)
    except ValueError:
        return resp.status, raw.decode(errors = "replace")


def stream(port, body, timeout = 600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout = timeout)
    conn.request("POST", "/v1/chat/completions", body = json.dumps(body).encode(),
                 headers = {"Content-Type": "application/json"})
    resp = conn.getresponse()
    text, finish, usage, events = [], None, None, 0
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        events += 1
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            if d.get("content"):
                text.append(d["content"])
            finish = ch.get("finish_reason") or finish
    conn.close()
    return resp.status, "".join(text), finish, usage, events


def main():
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--port", type = int, default = 8000)
    p.add_argument("--output", type = Path, required = True)
    p.add_argument("--startup-timeout", type = int, default = 600)
    p.add_argument("--no-prefix-cache", dest = "expect_prefix_cache", action = "store_false",
                   help = "server runs with --prefix-cache off: record the shared-prefix answers only")
    args = p.parse_args()
    results, ok = {}, True

    def check(name, passed, **detail):
        nonlocal ok
        ok &= bool(passed)
        results[name] = dict(passed = bool(passed), **detail)
        print(f"{name}: {'PASS' if passed else 'FAIL'}", flush = True)

    t0 = time.time()
    while True:
        try:
            st, health = request(args.port, "GET", "/health", timeout = 10)
            if st == 200 and isinstance(health, dict) and health.get("ready"):
                break
        except OSError:
            pass
        if time.time() - t0 > args.startup_timeout:
            print("server not ready")
            return 1
        time.sleep(5)
    st, models = request(args.port, "GET", "/v1/models")
    check("models", st == 200 and models.get("data"), models = models)

    q = [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}]
    st, off = request(args.port, "POST", "/v1/chat/completions",
                      {"messages": q, "max_tokens": 64, "temperature": 0, "reasoning_effort": "off"})
    msg = off.get("choices", [{}])[0].get("message", {}) if st == 200 else {}
    check("effort_off", st == 200 and "391" in (msg.get("content") or "") and not msg.get("reasoning_content"),
          message = msg, usage = off.get("usage") if st == 200 else off)

    st, low = request(args.port, "POST", "/v1/chat/completions",
                      {"messages": q, "max_tokens": 1024, "temperature": 0, "reasoning_effort": "low"})
    msg = low.get("choices", [{}])[0].get("message", {}) if st == 200 else {}
    check("effort_low", st == 200 and "391" in (msg.get("content") or "") and bool(msg.get("reasoning_content")),
          message = msg, usage = low.get("usage") if st == 200 else low)

    st, bad = request(args.port, "POST", "/v1/chat/completions",
                      {"messages": q, "max_tokens": 16, "reasoning_effort": "medium"})
    check("effort_rejected", st == 400, status = st, body = bad)

    st, text, finish, usage, events = stream(args.port, {
        "messages": [{"role": "user", "content": "Write two sentences about the ocean."}],
        "max_tokens": 160, "temperature": 0.7, "top_k": 20, "top_p": 0.95, "seed": 7,
        "reasoning_effort": "off", "stream": True, "stream_options": {"include_usage": True}})
    check("stream_sampled", st == 200 and len(text) > 20 and finish in ("stop", "length"),
          text = text, finish = finish, usage = usage, events = events)

    system = ("You are a careful assistant for a hardware store. " +
              "Store policy: answer briefly, cite the aisle number, and never invent prices. " * 180)
    usages = []
    for question in ("Where are the hammers?", "Where are the light bulbs?"):
        st, r = request(args.port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "max_tokens": 64, "temperature": 0, "reasoning_effort": "off"})
        usages.append(r.get("usage") if st == 200 else r)
        answers = results.setdefault("prefix_answers", [])
        answers.append(r["choices"][0]["message"].get("content") if st == 200 else None)
    u = usages[1] if isinstance(usages[1], dict) else {}
    cached = ((u.get("timings") or {}).get("prefill_cached_tokens") or u.get("prefill_cached_tokens")
              or (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    answers = results.pop("prefix_answers")
    if args.expect_prefix_cache:
        check("prefix_reuse", isinstance(cached, int) and cached > 2048, cached_tokens = cached, usages = usages,
              answers = answers)
    else:
        results["prefix_no_cache"] = dict(cached_tokens = cached, usages = usages, answers = answers)

    args.output.parent.mkdir(parents = True, exist_ok = True)
    args.output.write_text(json.dumps(results, indent = 2), encoding = "utf-8")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
