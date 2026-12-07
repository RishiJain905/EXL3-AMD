"""Qwen4 greedy decoding with MTP speculative drafts, against plain greedy decoding (Phase 5).

Plain: one target forward per token. Speculative, per round:
  1. the draft processes the tokens confirmed since its last round (each with the target's
     pre-mixer residual of the previous position, as in check_qwen4_mtp.py) and proposes d1;
     with --draft-len K > 1 it chains K - 1 more drafts on its own pre-mixer residual;
  2. the target verifies [t0, d1 .. dK] in one forward with per-token recurrent history and
     exports its pre-mixer residuals;
  3. the longest prefix of drafts equal to the target's greedy tokens is accepted, plus the
     target's next token; GDN and PLE states rewind by the rejected count (KV beyond the kept
     length is overwritten later; QSA re-pools a group when its last token is rewritten).
Both runs decode the same number of tokens from the same prompt, one after the other.
Reported: tok/s, tokens per round, draft acceptance, and where the two token streams first
differ (the verify forward is multi-row, so numerics differ from single-row decoding and a
near-tie can resolve differently), and both continuations scored under the target.

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--prompt", default = "coding")
    p.add_argument("--tokens", type = int, default = 128)
    p.add_argument("--draft-len", type = int, default = 1)
    p.add_argument("--chunk", type = int, default = 128)
    p.add_argument("--output-json", type = Path, default = None)
    p.add_argument("--temperature", type = float, default = 0.0, help = "0 = greedy; > 0 samples (exact "
                   "speculative sampling: quantlab.methods.exl3.spec_sampling)")
    p.add_argument("--top-k", type = int, default = 20)
    p.add_argument("--top-p", type = float, default = 0.95)
    p.add_argument("--seed", type = int, default = 0)
    args = p.parse_args()

    import qwen4_engine
    from exllamav3 import Model, Cache
    from quantlab.methods.exl3.compat import prepare_loaded_module
    from quantlab.methods.exl3.spec_sampling import FilterConfig, filtered_probs, speculative_verify, _race

    sampling = args.temperature > 0
    fcfg = FilterConfig(1.0 / args.temperature, None, args.top_k, args.top_p, 1.0 / args.temperature) \
        if sampling else None
    gen = torch.Generator(device = "cuda")

    def pick(logits):
        """Next token(s) from (rows, V) logits: argmax, or a sample of the filtered distribution."""
        if not sampling:
            return logits.argmax(-1), None
        probs = filtered_probs(logits, fcfg)
        return _race(probs, gen), probs

    ids = torch.load(args.ref / "prompts.pt", weights_only = False)["ids"][args.prompt]
    T = ids.shape[1]
    K = args.draft_len
    ct = (T + args.tokens + K + 8 + 255) // 256 * 256
    with qwen4_engine.gpu_lease("qwen4-spec-decode"):
        cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = ct, max_history = K)
        cache_spec = cache   # reused: the second prefill rewrites the KV, new recurrent states start clear
        draft = Model.from_config(cfg, component = "mtp")
        draft.attach_to(model)
        dcache = Cache(draft, max_num_tokens = ct, max_batch_size = 1)
        draft.load(device = "cuda:0")
        for m in draft.modules:
            prepare_loaded_module(m)
        mixer_key = next(iter(draft.draft_verifier_params["export_state_norm_keys"]))
        lm = model.modules[model.logit_layer_idx]
        V = cfg.vocab_size

        def tparams(c, past, rs, **extra):
            prm = {"attn_mode": "flash_attn", "cache": c, "batch_shape": (1, ct), "past_len": past}
            if rs is not None:
                prm["recurrent_states"] = rs
            prm.update(extra)
            return prm

        def prefill(c, export):
            rs, hid, logits = None, [], None
            for p0 in range(0, T, args.chunk):
                prm = tparams(c, p0, rs, **({"export_state_norm_keys": {mixer_key}} if export else {}))
                logits = model.forward(ids[:, p0:p0 + args.chunk], prm)
                rs = prm["recurrent_states"]
                if export:
                    hid.append(prm["export_states"][-1])
            return rs, logits[:, -1:, :V].argmax(-1).cpu(), (torch.cat(hid, dim = 1) if export else None)

        # ---- plain
        gen.manual_seed(args.seed)
        rs, nxt, _ = prefill(cache, False)
        plain = [int(nxt)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        past = T
        for _ in range(args.tokens - 1):
            nxt = pick(model.forward(nxt, tparams(cache, past, rs))[0, -1:, :V])[0].view(1, 1).cpu()
            plain.append(int(nxt))
            past += 1
        torch.cuda.synchronize()
        t_plain = time.perf_counter() - t0
        for r in rs:
            r.free()

        # ---- speculative
        gen.manual_seed(args.seed + 1)
        rs, t_first, R = prefill(cache_spec, True)
        shifted = torch.cat([torch.zeros_like(R[:, :1]), R[:, :-1]], dim = 1)
        for p0 in range(0, T, args.chunk):
            draft.forward(ids[:, p0:p0 + args.chunk],
                          {"attn_mode": "flash_attn", "cache": dcache, "batch_shape": (1, ct), "past_len": p0,
                           "target_hidden": shifted[:, p0:p0 + args.chunk].contiguous()})
        out = [int(t_first)]
        feed_tok = t_first.view(1, 1)                       # tokens the draft has not processed yet
        feed_hid = R[:, -1:]                                # their target residuals (previous positions)
        dpast, N = T, T
        rounds = accepted = drafted = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while len(out) < args.tokens:
            # 1. draft
            dprm = {"attn_mode": "flash_attn", "cache": dcache, "batch_shape": (1, ct), "past_len": dpast,
                    "target_hidden": feed_hid.contiguous(), "qwen4_keep_premixer": True}
            mixed = draft.forward(feed_tok, dprm)
            dpast += feed_tok.shape[1]
            tok_q = pick(lm.forward(mixed[:, -1:].half(), {})[0, :, :V])
            drafts, qs = [tok_q[0].view(1, 1)], [tok_q[1]]
            h = dprm["qwen4_premixer"][:, -1:].flatten(-2).half()
            for j in range(1, K):
                dprm = {"attn_mode": "flash_attn", "cache": dcache, "batch_shape": (1, ct), "past_len": dpast + j - 1,
                        "target_hidden": h, "qwen4_keep_premixer": True}
                mixed = draft.forward(drafts[-1].cpu(), dprm)
                tok_q = pick(lm.forward(mixed[:, -1:].half(), {})[0, :, :V])
                drafts.append(tok_q[0].view(1, 1))
                qs.append(tok_q[1])
                h = dprm["qwen4_premixer"][:, -1:].flatten(-2).half()
            d = torch.cat(drafts, dim = 1).cpu()                                     # (1, K)
            # 2. verify
            vin = torch.cat([feed_tok[:, -1:], d], dim = 1)                          # [t0, d1 .. dK]
            vprm = tparams(cache_spec, N, rs, recurrent_history = True, export_state_norm_keys = {mixer_key})
            vlog = model.forward(vin, vprm)[0, :, :V]                               # (K + 1, V)
            vh = vprm["export_states"][-1]                                          # (1, K + 1, 8192)
            # 3. accept: greedy prefix match, or the speculative-sampling rule
            if not sampling:
                g = vlog.argmax(-1).cpu()
                a = 0
                while a < K and int(d[0, a]) == int(g[a]):
                    a += 1
                new = d[0, :a].tolist() + [int(g[a])]
            else:
                acc, samples = speculative_verify(filtered_probs(vlog, fcfg), torch.cat(qs, dim = 0),
                                                  d[0].to(vlog.device), gen)
                acc, samples = acc.cpu().tolist(), samples.cpu().tolist()
                a = 0
                while a < K and acc[a]:
                    a += 1
                new = d[0, :a].tolist() + [samples[a]]
            out.extend(new)
            for r in rs:
                r.rewind(K - a)
            N += a + 1
            feed_tok = torch.tensor([new])
            feed_hid = vh[:, :a + 1]
            rounds += 1
            accepted += a
            drafted += K
        torch.cuda.synchronize()
        t_spec = time.perf_counter() - t0
        for r in rs:
            r.free()

        # ---- score both continuations under the target (teacher forced, 128-token chunks):
        # mean log-probability of the chosen tokens and how often each is the target's argmax
        def score(cont):
            seq = torch.cat([ids, torch.tensor([cont[:-1]])], dim = 1)
            rs_, lps, hits = None, [], []
            for p0 in range(0, seq.shape[1], args.chunk):
                prm = tparams(cache, p0, rs_)
                lg = model.forward(seq[:, p0:p0 + args.chunk], prm)[0, :, :V].float()
                rs_ = prm["recurrent_states"]
                lps.append(torch.log_softmax(lg, -1).cpu())
            for r in rs_:
                r.free()
            lp = torch.cat(lps)[T - 1:]                                   # rows predicting cont
            tgt = torch.tensor(cont)
            return (round(float(lp[torch.arange(len(cont)), tgt].mean()), 4),
                    round(float((lp.argmax(-1) == tgt).float().mean()), 4))
        out = out[:args.tokens]
        plain_score, spec_score = score(plain), score(out)
        from exllamav3 import Tokenizer
        tok = Tokenizer.from_config(cfg)
        plain_text, spec_text = tok.decode(torch.tensor(plain)), tok.decode(torch.tensor(out))

    out = out[:args.tokens]
    n_dec = args.tokens - 1
    first_diff = next((i for i, (x, y) in enumerate(zip(plain, out)) if x != y), None)
    report = dict(prompt = args.prompt, prompt_tokens = T, decoded = n_dec, draft_len = K,
                  temperature = args.temperature, top_k = args.top_k if sampling else None,
                  top_p = args.top_p if sampling else None,
                  plain_tok_s = round(n_dec / t_plain, 2), spec_tok_s = round((len(out) - 1) / t_spec, 2),
                  speedup = round((len(out) - 1) / t_spec / (n_dec / t_plain), 3),
                  rounds = rounds, tokens_per_round = round((len(out) - 1) / rounds, 3),
                  draft_acceptance = round(accepted / drafted, 4),
                  first_difference = first_diff,
                  identical_tokens = sum(x == y for x, y in zip(plain, out)),
                  plain_mean_logprob = plain_score[0], plain_argmax_rate = plain_score[1],
                  spec_mean_logprob = spec_score[0], spec_argmax_rate = spec_score[1])
    print(json.dumps(report))
    report.update(plain_text = plain_text, spec_text = spec_text)
    if args.output_json:
        args.output_json.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
