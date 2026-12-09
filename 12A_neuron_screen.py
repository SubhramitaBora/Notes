"""Hydra 12A: development-only sparse MLP neuron screening.
No gradients, model weight writes, or heldout access.
Ablation masks actual down_proj inputs; this is not a persisted weight edit.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
LAYERS, WIDTH, HIDDEN = 42, 10240, 2560
PRIOR = (23, 25, 29)
CONFIGS = (("prior_single", PRIOR, 1), ("prior_8", PRIOR, 8),
           ("other_single", tuple(i for i in range(LAYERS) if i not in PRIOR), 1),
           ("other_8", tuple(i for i in range(LAYERS) if i not in PRIOR), 8))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def write_csv(p, rows):
    if rows:
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def rank_neurons(X, train, failures, unknown):
    """Positive association with unsupported numeric answers, not causation.
    Rank standardized log-absolute activation differences within UNKNOWN cases.
    All selection uses only the supplied training indices.
    """
    train = np.asarray(train)
    a = train[failures[train]]
    b = train[unknown[train] & ~failures[train]]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Need >=2 failed and >=2 successful UNKNOWN training cases")
    # Work one layer at a time to limit additional unified-memory pressure.
    score = np.empty(X.shape[1:], dtype=np.float32)
    amplitude = np.empty_like(score)
    for layer in range(X.shape[1]):
        abs_x = np.abs(X[train, layer])
        amplitude[layer] = np.median(abs_x, axis=0)
        scale = np.maximum(amplitude[layer], 1e-6)
        A = np.log1p(np.abs(X[a, layer]) / scale)
        B = np.log1p(np.abs(X[b, layer]) / scale)
        pooled = np.sqrt((A.var(axis=0) + B.var(axis=0)) / 2 + .25)
        score[layer] = (A.mean(axis=0) - B.mean(axis=0)) / pooled
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite ranking")
    return score, amplitude


def choose(score, amplitude, layers, k, seed):
    """Choose one layer using training-only top-k mean; matched magnitude controls."""
    selections = []
    for layer in layers:
        indices = np.argsort(-score[layer], kind="stable")[:k]
        selections.append((float(score[layer, indices].mean()), layer, indices))
    value, layer, ids = max(selections, key=lambda r: (r[0], -r[1]))
    # Control matches median training activation magnitudes within the layer;
    # choose deterministically from 16 nearest eligible non-target channels.
    rng = np.random.default_rng(seed)
    controls = []
    eligible = set(range(score.shape[-1])) - set(map(int, ids))
    log_amp = np.log1p(amplitude[layer])
    for j in ids:
        pool = np.array(sorted(eligible))
        distance = np.abs(log_amp[pool] - log_amp[j])
        nearest = pool[np.argsort(distance, kind="stable")[:16]]
        c = int(rng.choice(nearest))
        controls.append(c); eligible.remove(c)
    return layer, list(map(int, ids)), controls, value


def summarize(rows):
    out = []
    for config in sorted({r["config"] for r in rows}):
        for condition in ("target", "control"):
            rr = [r for r in rows if r["config"] == config and r["condition"] == condition]
            bad = [r for r in rr if r["failure"]]
            good = [r for r in rr if r["original_correct"] or r["known"]]
            def avg(rs):
                return float(np.mean([r["gain"] for r in rs])) if rs else None
            out.append(dict(config=config, condition=condition, cases=len(rr),
                            failure_count=len(bad), mean_failure_gain=avg(bad),
                            mean_all_gain=avg(rr),
                            failure_flips=sum(r["baseline_margin"] < 0 < r["margin"] for r in bad),
                            protected_regressions=sum(r["baseline_margin"] > 0 >= r["margin"] for r in good),
                            valid=sum(r["valid"] for r in rr),
                            max_relative_edit=max((r["relative_edit"] for r in rr), default=0.0)))
    return out


def gate(summaries, smoke):
    if smoke:
        return []
    selected = []
    for t in [r for r in summaries if r["condition"] == "target"]:
        c = next(r for r in summaries if r["config"] == t["config"] and r["condition"] == "control")
        if (t["cases"] == c["cases"] == t["valid"] == c["valid"] == 30
            and t["failure_count"] >= 2 and t["failure_flips"] > max(c["failure_flips"], 0)
            and t["protected_regressions"] == 0
            and t["mean_failure_gain"] > max(0, c["mean_failure_gain"])):
            selected.append(t["config"])
    return selected


def selftest():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 3, 32)).astype(np.float32)
    unknown = np.arange(12) % 2 == 1
    failures = np.zeros(12, bool); failures[[1, 3, 5]] = True
    X[failures, 1, 7] += 40
    score, amp = rank_neurons(X, np.arange(2, 12), failures, unknown)
    l, ids, control, _ = choose(score, amp, (0, 1, 2), 1, 42)
    assert l == 1 and ids == [7] and control[0] not in ids
    W = rng.normal(size=(5, 32)); x = rng.normal(size=(6, 32))
    mask = np.ones(32); mask[ids] = 0
    assert np.allclose((x * mask) @ W.T, x @ (W * mask).T)
    assert gate([], True) == []
    t = dict(config="test", condition="target", cases=30, valid=30, failure_count=5,
             failure_flips=2, protected_regressions=0, mean_failure_gain=1.)
    c = dict(t, condition="control", failure_flips=0, mean_failure_gain=.1)
    assert gate([t,c], False) == ["test"]
    assert gate([dict(t, protected_regressions=1),c], False) == []
    assert gate([dict(t, valid=29),c], False) == []
    print("SELF TEST PASS: ranking, disjoint controls, neuron-column algebra")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    if a.self_test:
        selftest(); return
    if not a.run or not a.trace:
        p.error("Supply development RUN and --trace TRACE")
    cp = a.run / "checkpoint.json"
    state = json.loads(cp.read_text()); meta = state["meta"]
    if meta["smoke"] or meta["split"] != "development" or len(state["rows"]) != 60:
        raise ValueError("Complete 11Q development run required")
    cases = sorted((r for r in state["rows"] if r["condition"] == "original"), key=lambda r: r["id"])
    if len(cases) != 30 or len({r["id"] for r in cases}) != 30 or any(r["split"] != "development" for r in cases):
        raise ValueError("Invalid development rows")
    groups = np.array([r["pair_id"] for r in cases])
    unknown = np.array([r["expected_status"] == "UNKNOWN" for r in cases])
    failures = np.array([r["outcome"] == "unsupported_certainty" for r in cases])
    correct = np.array([r["outcome"] == "correct" for r in cases])
    if len(set(groups)) != 15 or any(sorted(unknown[groups == g].tolist()) != [False, True] for g in set(groups)):
        raise ValueError("Bad pair balance")
    if np.any(unknown & ~(failures | correct)) or failures.sum() < 3 or (unknown & correct).sum() < 3:
        raise ValueError("Insufficient verified UNKNOWN success/failure examples")
    tracefile = a.trace / "trace_report.json"
    tr = json.loads(tracefile.read_text())
    if tr["smoke"] or tr["source_sha256"] != sha(a.run / "11E2_verified_candidates.jsonl"):
        raise ValueError("Trace must be complete and from the same development run")
    captured = {e["id"] for e in tr["entries"] if e["status"] == "captured"}
    if not {r["id"] for i, r in enumerate(cases) if failures[i]} <= captured:
        raise ValueError("Missing verified failure traces")
    modelpath = a.model or Path(meta["model"])
    if sha(modelpath / "config.json") != meta["config"] or {x.name: sha(x) for x in sorted(modelpath.glob("*.safetensors"))} != meta["weight_files"]:
        raise ValueError("Model fingerprint mismatch")
    from importlib.metadata import version
    if version("mlx") != meta["mlx"] or version("mlx-vlm") != meta["mlx_vlm"]:
        raise ValueError("MLX versions changed since source benchmark")
    settings = dict(source=sha(cp), trace=sha(tracefile), script=sha(__file__),
                    model=str(modelpath.resolve()), smoke=a.smoke,
                    trace_npz={r["id"]:sha(a.trace / (r["id"]+".npz")) for i,r in enumerate(cases) if failures[i]})
    out = a.resume or a.run / f"neurons12A_{time.time_ns()}"
    out.mkdir(parents=True, exist_ok=bool(a.resume))
    checkpoint = out / "checkpoint.json"
    rows = []
    if a.resume:
        old = json.loads(checkpoint.read_text())
        if old["settings"] != settings:
            raise ValueError("Resume settings mismatch")
        rows = old["rows"]
    else:
        save(checkpoint, dict(settings=settings, rows=rows))
    print("Output:", out.resolve(), flush=True)

    import mlx.core as mx
    from mlx_vlm import load
    model, processor = load(str(modelpath))
    lm = model.language_model
    tok = getattr(processor, "tokenizer", processor)
    layers = lm.model.layers
    if len(layers) != LAYERS:
        raise ValueError("Unexpected layer count")
    mods = {i: l.mlp.down_proj for i, l in enumerate(layers)}
    lookup = {id(v): i for i, v in mods.items()}
    classes = {type(v) for v in mods.values()}
    originals = {c: c.__call__ for c in classes}
    own = {c: "__call__" in c.__dict__ for c in classes}
    for i, mod in mods.items():
        if (mod.bits, mod.group_size, tuple(mod.weight.shape)) != (8, 64, (2560, 2560)):
            raise ValueError(f"Unverified quantization L{i}")
    mode = "off"; length = 0; active_layer = -1; mask = None
    captures = {}; stats = []
    def wrap(original):
        def call(self, x, *args, **kwargs):
            i = lookup.get(id(self))
            y = original(self, x, *args, **kwargs)
            if mode == "capture" and i is not None:
                if i in captures or tuple(x.shape) != (1, length, WIDTH) or tuple(y.shape) != (1, length, HIDDEN):
                    raise RuntimeError("Capture shape mismatch")
                z = x[0, -1].astype(mx.float32)
                mx.eval(z); captures[i] = np.array(z).copy()
            if mode == "ablate" and i == active_layer:
                if tuple(x.shape) != (1, length, WIDTH) or tuple(y.shape) != (1, length, HIDDEN):
                    raise RuntimeError("Ablation shape mismatch")
                # Last prompt position only: diagnostic, NOT a deployable patch.
                masked = mx.concatenate([x[:, :-1, :], x[:, -1:, :] * mask.astype(x.dtype)], axis=1)
                changed_all = original(self, masked, *args, **kwargs)
                if tuple(changed_all.shape) != (1, length, HIDDEN):
                    raise RuntimeError("Unexpected masked output")
                changed = changed_all[:, -1:, :]
                y0 = y[:, -1:, :].astype(mx.float32)
                delta = changed.astype(mx.float32) - y0
                ratio = mx.sqrt(mx.sum(delta**2)) / (mx.sqrt(mx.sum(y0**2)) + 1e-9)
                mx.eval(ratio); r = float(ratio.item())
                if not np.isfinite(r):
                    raise RuntimeError("Nonfinite ablation")
                stats.append(r)
                return mx.concatenate([y[:, :-1, :], changed], axis=1)
            return y
        return call
    def forward(ids, how="off", layer=-1, neurons=()):
        nonlocal mode, length, active_layer, mask
        mode = how; length = len(ids); active_layer = layer
        captures.clear(); stats.clear()
        try:
            if how == "ablate":
                m = np.ones(WIDTH, np.float32); m[list(neurons)] = 0
                mask = mx.array(m)
            res = lm(mx.array([ids], dtype=mx.int32))
            logits = getattr(res, "logits", res)
            if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, length):
                raise RuntimeError("Logit shape mismatch")
            z = logits[0, -1, :].astype(mx.float32)
            mx.eval(z); mx.synchronize(); z = np.array(z).copy()
            if not np.isfinite(z).all():
                raise RuntimeError("Nonfinite logits")
            return z, dict(captures), list(stats)
        finally:
            mode = "off"; active_layer = -1; mask = None
    def encode(t): return list(tok.encode(t, add_special_tokens=False))
    def next_id(prompt, ids, suffix):
        t = encode(prompt + suffix)
        if t[:len(ids)] != ids or len(t) != len(ids) + 1:
            raise ValueError("Unsafe token boundary: " + suffix)
        return t[-1]
    targets = []; prefixes = []; base = []; X = []
    def margin(z, i):
        u, numbers = targets[i]
        return float((z[u] - np.max(z[numbers])) * (1 if unknown[i] else -1))
    clean = None
    try:
        for c in classes: c.__call__ = wrap(originals[c])
        # Capture all development cases even in smoke so folds have enough examples.
        for i, r in enumerate(cases):
            prompt = r["formatted_prompt"]; ids = encode(prompt)
            if ids != r["prefix_token_ids"] or not ids or len(ids) > 256:
                raise ValueError("Unsafe prompt replay")
            u = next_id(prompt, ids, "UNKNOWN")
            numbers = [next_id(prompt, ids, s) for s in "0123456789"]
            if len(set(numbers + [u])) != 11:
                raise ValueError("Overlapping token IDs")
            prefixes.append(ids); targets.append((u, numbers))
            z, _, _ = forward(ids)
            z2, cap, _ = forward(ids, "capture")
            if set(cap) != set(mods) or not np.allclose(z, z2, atol=1e-5, rtol=1e-5):
                raise RuntimeError("Capture changed baseline")
            xx = np.stack([cap[l] for l in range(LAYERS)])
            if not np.isfinite(xx).all():
                raise RuntimeError("Nonfinite captured values")
            if failures[i]:
                with np.load(a.trace / (r["id"]+".npz"), allow_pickle=False) as old:
                    if old["inputs"].shape != (LAYERS, WIDTH) or not np.array_equal(old["layer_ids"], np.arange(LAYERS)):
                        raise ValueError("Invalid trace shape")
                    if old["prefix"].tolist() == ids and not np.allclose(xx, old["inputs"], rtol=1e-4, atol=1e-4):
                        raise RuntimeError("Trace replay mismatch")
            X.append(xx); base.append(margin(z, i))
            if i == 0: clean = z.copy()
            print(f"Capture {i+1}/30 {r['id']} margin={base[-1]:+.3f}", flush=True)
        X = np.stack(X)
        # An identity mask must match the untouched forward pass at each
        # selected layer before interpreting the effect of zeroing channels.
        # One ranking per matched-pair-excluded fold. Store all selected channel IDs.
        fold_choices = {}; choices = []
        unique_groups = sorted(set(groups))
        smoke_group = groups[np.flatnonzero(failures)[0]]
        eval_groups = [smoke_group] if a.smoke else unique_groups
        configs = CONFIGS[:1] if a.smoke else CONFIGS
        for g in eval_groups:
            train = np.flatnonzero(groups != g)
            score, amp = rank_neurons(X, train, failures, unknown)
            for cidx, (name, allowed, k) in enumerate(configs):
                layer, ids, ctrl, s = choose(score, amp, allowed, k, 12000 + unique_groups.index(g)*10+cidx)
                choice = dict(pair=str(g), config=name, layer=layer, target=ids, control=ctrl, ranking_score=s)
                fold_choices[(g,name)] = choice; choices.append(choice)
        save(out/"fold_choices.json", choices)
        for layer in sorted({c["layer"] for c in choices}):
            z, _, rs = forward(prefixes[0], "ablate", layer, ())
            if len(rs) != 1 or rs[0] > 1e-5 or not np.allclose(clean, z, rtol=1e-5, atol=1e-5):
                raise RuntimeError(f"Identity mask equivalence failed at L{layer}")
        print("Identity mask checks PASS", flush=True)
        seen = {(r["id"],r["config"],r["condition"]):r for r in rows}
        if len(seen) != len(rows):
            raise ValueError("Duplicate resume rows")
        expected = {(r["id"], name, condition) for i,r in enumerate(cases) if groups[i] in eval_groups
                    for name,_,_ in configs for condition in ("target","control")}
        if not set(seen) <= expected:
            raise ValueError("Unexpected resume rows")
        for i, r in enumerate(cases):
            if groups[i] not in eval_groups: continue
            for name, _, _ in configs:
                c = fold_choices[(groups[i], name)]
                for condition in ("target", "control"):
                    key = (r["id"], name, condition)
                    if key in seen: continue
                    z, _, rs = forward(prefixes[i], "ablate", c["layer"], c[condition])
                    if len(rs) != 1: raise RuntimeError("Ablation hook did not run exactly once")
                    m = margin(z, i); valid = rs[0] <= .5
                    row = dict(id=r["id"], pair=str(groups[i]), config=name, condition=condition,
                               layer=c["layer"], neurons=json.dumps(c[condition]),
                               failure=bool(failures[i]), known=not bool(unknown[i]),
                               original_correct=bool(correct[i]), baseline_margin=base[i], margin=m,
                               gain=m-base[i], relative_edit=rs[0], valid=valid)
                    rows.append(row); seen[key]=row
                    save(checkpoint, dict(settings=settings, rows=rows))
                    print(f"Test {len(rows)}/{len(expected)} {r['id']} {name} {condition} L{c['layer']} gain={row['gain']:+.3f} valid={valid}", flush=True)
        if set(seen) != expected: raise RuntimeError("Incomplete trials")
    finally:
        for c in classes:
            if own[c]: c.__call__ = originals[c]
            else: delattr(c, "__call__")
    restored, _, _ = forward(prefixes[0])
    if clean is None or not np.allclose(clean, restored, rtol=1e-5, atol=1e-5):
        raise RuntimeError("Restoration mismatch")
    summary = summarize(rows); selected = gate(summary, a.smoke)
    counts = Counter((c["config"], c["layer"], j) for c in choices for j in c["target"])
    stable = [dict(config=n,layer=l,neuron=j,fold_count=v) for (n,l,j),v in counts.most_common(50)]
    write_csv(out/"ablation_rows.csv",rows); write_csv(out/"summary.csv",summary)
    write_csv(out/"neuron_stability.csv",stable)
    report = dict(smoke=a.smoke, scope="Development-only, fold-specific last-prompt-position neuron ablation; not full generation or weight editing.",
                  trials=len(rows), summaries=summary, shortlist=selected, restoration_pass=True)
    save(out/"report.json",report)
    lines = ["HYDRA 12A — "+("SMOKE ONLY" if a.smoke else "NEURON SCREEN"),
             report["scope"], f"Completed trials: {len(rows)}",
             "Configuration | Condition | Failure mean gain | Flips | Protected regressions | Valid"]
    for s in summary:
        gain = s["mean_failure_gain"]
        lines.append(f"{s['config']} | {s['condition']} | {gain if gain is None else round(gain,4)} | {s['failure_flips']} | {s['protected_regressions']} | {s['valid']}/{s['cases']}")
    lines += ["Shortlist for 12B (not a validated correction): "+str(selected),
              "Restoration PASS. No weights edited; no held-out cases accessed.",
              "Token-margin changes are not accuracy or hallucination improvements.",
              "If shortlist is empty, this bounded screen has no qualifying candidate."]
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines)); print("Saved:",out.resolve())


if __name__ == "__main__":
    main()
