#!/usr/bin/env python3
"""Hydra capacity finder.

  nodes   direct to each mini / cluster: max safe in-flight requests -> users
  system  through LiteLLM: simulated users with think time, whole mix
  report  rebuild summary.md from saved results

pip install aiohttp pyyaml
"""
import argparse, asyncio, csv, json, math, os, random, statistics, time, uuid
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import yaml

WORDS = ("service deploy pipeline cluster token request latency error config branch "
         "commit server module function return value image build test review ticket").split()


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)] if xs else None


def make_prompt(tokens, unique):
    # Fresh random text defeats prefix caching; seeded text allows it.
    rng = random.Random(uuid.uuid4().hex if unique else 7)
    head = uuid.uuid4().hex if unique else "shared"
    body = " ".join(rng.choice(WORDS) for _ in range(max(10, int(tokens * 0.9))))
    return (f"[{head}] Context:\n{body}\n\nWrite a long, detailed explanation of how to "
            "design a reliable CI/CD pipeline. Do not stop early.")


async def one_request(session, base, model, prof, headers, extra, timeout, unique):
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": prof["output_tokens"], "temperature": 0.7,
            "messages": [{"role": "user", "content": make_prompt(prof["prompt_tokens"], unique)}],
            **extra}
    r = {"ok": False, "ttft": None, "latency": None, "tps": None, "out": 0, "in": None,
         "error": None, "backend": None, "overhead_ms": None}
    t0 = time.perf_counter()
    first = last = None
    chunks, usage, done = 0, None, False
    try:
        async with session.post(base.rstrip("/") + "/chat/completions", json=body, headers=headers,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            r["backend"] = (resp.headers.get("x-litellm-model-api-base")
                            or resp.headers.get("x-litellm-model-id"))
            try:
                r["overhead_ms"] = float(resp.headers["x-litellm-overhead-duration-ms"])
            except (KeyError, ValueError):
                pass
            if resp.status != 200:
                r["error"] = f"HTTP {resp.status}"
                await resp.read()
                return r
            buf = b""
            async for data in resp.content.iter_any():
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        continue
                    ev = json.loads(payload)
                    if ev.get("error"):
                        r["error"] = "stream error"
                        return r
                    usage = ev.get("usage") or usage
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        if ch.get("finish_reason"):
                            done = True
                        if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                            last = time.perf_counter()
                            first = first or last
                            chunks += 1
        if first is None:
            r["error"] = "no tokens"
        elif not done:
            r["error"] = "stream cut"
        else:
            n = (usage or {}).get("completion_tokens") or chunks
            r.update(ok=True, ttft=first - t0, latency=time.perf_counter() - t0, out=n,
                     tps=(n - 1) / (last - first) if n > 1 and last > first else None)
            r["in"] = (usage or {}).get("prompt_tokens")
    except asyncio.TimeoutError:
        r["error"] = "timeout"
    except (aiohttp.ClientError, ValueError, OSError) as e:
        r["error"] = type(e).__name__
    return r


def is_good(r, slo):
    return r["ok"] and r["ttft"] <= slo["ttft_s"] and (r["tps"] is None or r["tps"] >= slo["min_tps"])


def slo_for(cfg, model, profile):
    s = {"ttft_s": cfg["profiles"][profile]["ttft_s"], "min_tps": cfg["slo"]["min_tps"]}
    s.update((cfg["slo"].get("per_model") or {}).get(model) or {})
    return s


def why_failed(rs, slo, cfg):
    errs = [r for r in rs if not r["ok"]]
    if len(errs) / len(rs) > cfg["slo"]["max_error_rate"]:
        return "errors: " + ", ".join(f"{k} x{v}" for k, v in Counter(r["error"] for r in errs).most_common(2))
    slow_first = sum(r["ok"] and r["ttft"] > slo["ttft_s"] for r in rs)
    slow_dec = sum(r["ok"] and r["tps"] is not None and r["tps"] < slo["min_tps"] for r in rs)
    return "slow first token" if slow_first >= slow_dec else "slow decode"


def stats(rs, elapsed):
    ok = [r for r in rs if r["ok"]]
    f = lambda k, p: (round(pct([r[k] for r in ok if r[k] is not None], p) or 0, 2) if ok else None)
    return {"requests": len(rs), "errors": len(rs) - len(ok),
            "ttft_p50": f("ttft", 50), "ttft_p95": f("ttft", 95), "tps_p50": f("tps", 50),
            "tps_p5": f("tps", 5),
            "latency_mean": round(statistics.mean(r["latency"] for r in ok), 2) if ok else None,
            "total_tps": round(sum(r["out"] for r in ok) / elapsed, 1),
            "prompt_tokens": f("in", 50)}


# ---------- nodes ----------
async def run_level(session, cfg, node, profile, c):
    prof, t = cfg["profiles"][profile], cfg["nodes_test"]
    rs, t0 = [], time.perf_counter()
    end = t0 + t["seconds_per_level"]

    async def worker(i):
        await asyncio.sleep(i * t["stagger_s"])
        n = 0
        while n < t["min_requests_per_worker"] or time.perf_counter() < end:
            rs.append(await one_request(session, node["url"], node["model_id"], prof,
                                        node_headers(node), {}, cfg["timeout_s"], cfg["unique_prompts"]))
            n += 1
            if len(rs) >= 5 and sum(not r["ok"] for r in rs) / len(rs) > cfg["abort_error_rate"]:
                return
    await asyncio.gather(*(worker(i) for i in range(c)))
    elapsed = time.perf_counter() - t0
    slo = slo_for(cfg, node["model"], profile)
    good = sum(is_good(r, slo) for r in rs) / len(rs)
    err = sum(not r["ok"] for r in rs) / len(rs)
    passed = good >= cfg["slo"]["good_fraction"] and err <= cfg["slo"]["max_error_rate"]
    row = {"node": node["name"], "model": node["model"], "minis": node.get("minis", 1),
           "profile": profile, "in_flight": c, "passed": passed, "good_pct": round(good * 100, 1),
           "reason": "" if passed else why_failed(rs, slo, cfg), **stats(rs, elapsed)}
    print(f"{node['name']:<16}{profile:<7}in-flight={c:<3}{'PASS' if passed else 'FAIL'}  "
          f"good={row['good_pct']}% ttft_p95={row['ttft_p95']}s tok/s/user={row['tps_p50']} "
          f"total={row['total_tps']} {row['reason']}", flush=True)
    return row


def node_headers(node):
    k = os.environ.get(node.get("api_key_env") or "", "")
    return {"Authorization": f"Bearer {k}"} if k else {}


async def find_limit(session, cfg, node, profile, rows):
    lo, hi = 0, None
    for c in cfg["nodes_test"]["levels"]:
        row = await run_level(session, cfg, node, profile, c)
        rows.append(row)
        await asyncio.sleep(cfg["cooldown_s"])
        if not row["passed"]:
            hi = c
            break
        lo = c
    while hi is not None and hi - lo > 1:      # exact limit between last pass and first fail
        mid = (lo + hi) // 2
        row = await run_level(session, cfg, node, profile, mid)
        rows.append(row)
        await asyncio.sleep(cfg["cooldown_s"])
        lo, hi = (mid, hi) if row["passed"] else (lo, mid)


async def cmd_nodes(cfg, only, out):
    nodes = [n for n in cfg["nodes"] if not only or n["name"] in only or n["model"] in only]
    if not nodes:
        raise SystemExit("No node matches --only")
    rows, locks = [], defaultdict(asyncio.Lock)   # two models on one host never run together
    sem = asyncio.Semaphore(cfg["nodes_test"]["parallel_nodes"])
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        async def do(node):
            async with locks[urlsplit(node["url"]).hostname if not node.get("host") else node["host"]], sem:
                for p in cfg["profiles"]:
                    w = await one_request(s, node["url"], node["model_id"], cfg["profiles"][p],
                                          node_headers(node), {}, cfg["timeout_s"], True)
                    if not w["ok"]:
                        print(f"{node['name']:<16}{p:<7}UNREACHABLE/FAILED warm-up: {w['error']}", flush=True)
                        rows.append({"node": node["name"], "model": node["model"], "minis": node.get("minis", 1),
                                     "profile": p, "in_flight": 1, "passed": False,
                                     "reason": f"warm-up failed: {w['error']}"})
                        continue
                    await find_limit(s, cfg, node, p, rows)
                    save(out / "nodes.json", rows)
        await asyncio.gather(*(do(n) for n in nodes))
    # keep earlier results for nodes not re-tested
    tested = {n["name"] for n in nodes}
    prev = load(out / "nodes_all.json") or []
    save(out / "nodes_all.json", [r for r in prev if r["node"] not in tested] + rows)


# ---------- system ----------
async def cmd_system(cfg, only, out):
    gw, t = cfg["gateway"], cfg["system_test"]
    mix = {m: w for m, w in gw["mix"].items() if not only or m in only}
    if not mix:
        raise SystemExit("No gateway model matches --only")
    key = os.environ.get(gw["api_key_env"], "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    label = "+".join(mix) if only else "full mix"
    rows, lo, hi = [], 0, None

    async def level(session, users):
        rs, t0 = [], time.perf_counter()
        end = t0 + t["seconds_per_level"]
        # Deterministic shares, so small levels still follow the mix.
        def assign(weights):
            tot, acc, res = sum(weights.values()), Counter(), []
            for i in range(users):
                k = max(weights, key=lambda k: weights[k] / tot * (i + 1) - acc[k])
                acc[k] += 1
                res.append(k)
            return res
        models = assign(mix)
        profs = assign({p: v["share"] for p, v in cfg["profiles"].items()})
        random.Random(1).shuffle(profs)

        async def user(m, p):
            prof = cfg["profiles"][p]
            await asyncio.sleep(random.uniform(0, min(prof["think_s"], t["seconds_per_level"] / 3)))
            while time.perf_counter() < end:
                r = await one_request(session, gw["url"], m, prof, headers, gw.get("extra_body") or {},
                                      cfg["timeout_s"], cfg["unique_prompts"])
                r.update(model=m, profile=p, good=is_good(r, slo_for(cfg, m, p)))
                rs.append(r)
                await asyncio.sleep(min(random.expovariate(1 / prof["think_s"]) if prof["think_s"] else 0,
                                        max(0, end - time.perf_counter())))
        await asyncio.gather(*(user(m, p) for m, p in zip(models, profs)))
        el = time.perf_counter() - t0
        need, per, bad = cfg["slo"]["good_fraction"], {}, []
        for m in mix:
            g = [r for r in rs if r["model"] == m]
            if not g:
                continue
            frac = sum(r["good"] for r in g) / len(g)
            per[m] = {"users": models.count(m), "good_pct": round(frac * 100, 1), **stats(g, el)}
            if frac < need and len(g) >= t["min_samples_per_model"]:
                bad.append(m)
        good = sum(r["good"] for r in rs) / len(rs)
        err = sum(not r["ok"] for r in rs) / len(rs)
        passed = good >= need and not bad and err <= cfg["slo"]["max_error_rate"]
        ov = [r["overhead_ms"] for r in rs if r["overhead_ms"] is not None]
        row = {"test": label, "users": users, "passed": passed, "good_pct": round(good * 100, 1),
               "bottleneck": ", ".join(bad), "error_kinds": dict(Counter(r["error"] for r in rs if r["error"])),
               "overhead_ms_p95": pct(ov, 95), "backends": dict(Counter(r["backend"] for r in rs if r["backend"])),
               **stats(rs, el), "per_model": per}
        print(f"{label}: users={users:<4}{'PASS' if passed else 'FAIL'} good={row['good_pct']}% "
              f"errors={row['errors']}/{row['requests']} ttft_p95={row['ttft_p95']}s "
              f"total={row['total_tps']} tok/s {'bottleneck=' + row['bottleneck'] if bad else ''}", flush=True)
        rows.append(row)
        save(out / "system.json", rows)
        await asyncio.sleep(cfg["cooldown_s"])
        return passed

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        for u in t["user_levels"]:
            if await level(s, u):
                lo = u
            else:
                hi = u
                break
        while hi is not None and hi - lo > max(1, round(0.1 * hi)):   # to within ~10%
            mid = (lo + hi) // 2
            if await level(s, mid):
                lo = mid
            else:
                hi = mid
    prev = load(out / "system_all.json") or []
    save(out / "system_all.json", [r for r in prev if r["test"] != label] + rows)


# ---------- report ----------
def save(p, d):
    p.write_text(json.dumps(d, indent=1))


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def est_users(row, cfg):
    """In-flight -> users: each user is in flight latency/(latency+think) of the time."""
    think = cfg["profiles"][row["profile"]]["think_s"]
    lat = row["latency_mean"]
    return row["in_flight"] * (lat + think) / lat * cfg["headroom"]


def table(head, body):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in body])


def report(cfg, out):
    rows, sysrows = load(out / "nodes_all.json") or [], load(out / "system_all.json") or []
    md = ["# Hydra capacity report", ""]
    profs, shares = list(cfg["profiles"]), {p: v["share"] for p, v in cfg["profiles"].items()}
    tot = sum(shares.values())
    cap = {}
    if rows:
        body = []
        by = defaultdict(list)
        for r in rows:
            by[r["node"], r["profile"]].append(r)
        lim = {}
        for (n, p), g in by.items():
            fails = [r for r in g if not r["passed"]]
            ffail = min(fails, key=lambda r: r["in_flight"]) if fails else None
            ps = [r for r in g if r["passed"] and (not ffail or r["in_flight"] < ffail["in_flight"])]
            lim[n, p] = (max(ps, key=lambda r: r["in_flight"]) if ps else None, ffail)
        names = list(dict.fromkeys(r["node"] for r in rows))
        meta = {r["node"]: r for r in rows}
        for n in sorted(names, key=lambda n: (meta[n]["model"], n)):
            minis, users = meta[n]["minis"], {}
            for p in profs:
                best, ffail = lim.get((n, p), (None, None))
                users[p] = est_users(best, cfg) if best else 0
            # one device shared by both kinds of user
            blended = 0 if any(users[p] == 0 for p in profs if shares[p]) else \
                1 / sum(shares[p] / tot / users[p] for p in profs if shares[p])
            cap[n] = (meta[n]["model"], blended, minis)
            for p in profs:
                best, ffail = lim.get((n, p), (None, None))
                body.append([n, meta[n]["model"], p, best["in_flight"] if best else 0,
                             best["ttft_p95"] if best else "-", best["tps_p50"] if best else "-",
                             best["total_tps"] if best else "-", int(users[p]),
                             ffail["reason"] if ffail else "limit not reached: raise levels"])
        md += ["## 1. Each mini / cluster", "",
               table(["Node", "Model", "Profile", "Max in-flight", "TTFT p95 s", "tok/s per request",
                      "tok/s total", "Est. users", "What broke next"], body), "",
               "## 2. Users per mini (blended profiles)", "",
               table(["Node", "Model", "Minis", "Est. users", "Est. users per mini"],
                     [[n, m, k, int(u), round(u / k, 1)] for n, (m, u, k) in cap.items()]), ""]
        model = defaultdict(lambda: [0, 0, 0])
        for m, u, k in cap.values():
            model[m][0] += 1; model[m][1] += k; model[m][2] += u
        md += ["## 3. Per model", "", table(["Model", "Nodes", "Minis", "Est. users"],
               [[m, a, b, int(u)] for m, (a, b, u) in model.items()]), ""]
        mix = cfg["gateway"]["mix"]; mt = sum(mix.values())
        if all(m in model for m in mix):
            lims = {m: model[m][2] / (w / mt) for m, w in mix.items() if w}
            weak = min(lims, key=lims.get)
            md += [f"**Estimated overall at your traffic mix: ~{int(lims[weak])} users, limited by {weak}.**",
                   "This is lower than the sum above whenever traffic doesn't match capacity.", ""]
        else:
            md += ["_Overall estimate skipped: some models in the mix have no node results yet._", ""]
        with open(out / "nodes.csv", "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    if sysrows:
        md += ["## 4. Measured through LiteLLM", ""]
        for t in dict.fromkeys(r["test"] for r in sysrows):
            g = sorted((r for r in sysrows if r["test"] == t), key=lambda r: r["users"])
            ff = min((r["users"] for r in g if not r["passed"]), default=math.inf)
            best = max((r["users"] for r in g if r["passed"] and r["users"] < ff), default=0)
            md += [f"**{t}: {best} concurrent users**" + ("" if ff < math.inf else " (limit not reached: raise user_levels)"), "",
                   table(["Users", "Result", "Good %", "Errors", "TTFT p95 s", "tok/s total",
                          "LiteLLM overhead p95 ms", "Bottleneck"],
                         [[r["users"], "PASS" if r["passed"] else "FAIL", r["good_pct"],
                           f"{r['errors']}/{r['requests']}", r["ttft_p95"], r["total_tps"],
                           r["overhead_ms_p95"] if r["overhead_ms_p95"] is not None else "-",
                           r["bottleneck"] or "-"] for r in g]), ""]
    md += ["## Assumptions", "",
           *[f"- {p}: ~{v['prompt_tokens']} tokens in, {v['output_tokens']} out, {v['think_s']} s think time, "
             f"first token within {v['ttft_s']} s, {round(100 * v['share'] / tot)}% of users" for p, v in cfg["profiles"].items()],
           f"- Pass: {cfg['slo']['good_fraction']:.0%} of requests meet the targets, errors at most {cfg['slo']['max_error_rate']:.0%}",
           f"- Estimated users = in-flight x (latency + think time) / latency x {cfg['headroom']} headroom", ""]
    (out / "summary.md").write_text("\n".join(md))
    print(f"\nReport: {out / 'summary.md'}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=["nodes", "system", "report"])
    a.add_argument("-c", "--config", default="hydra.yaml")
    a.add_argument("-o", "--out", default="results")
    a.add_argument("--only", nargs="+", help="node or model names")
    x = a.parse_args()
    cfg = yaml.safe_load(Path(x.config).read_text())
    out = Path(x.out); out.mkdir(parents=True, exist_ok=True)
    try:
        if x.command == "nodes":
            asyncio.run(cmd_nodes(cfg, x.only, out))
        elif x.command == "system":
            asyncio.run(cmd_system(cfg, x.only, out))
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Completed levels are in the results folder.")
    report(cfg, out)


if __name__ == "__main__":
    main()
