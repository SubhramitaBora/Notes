"""Adds a /capacity page to an existing Locust web UI.

  locust -f hydra_load.py,hydra_locust.py      then open http://<host>:8089/capacity

The same panel is also added to the bottom of the team's /hydra page.

Keep hydra_capacity.py and hydra.yaml in the same folder as this file.
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

import gevent
import yaml
from flask import jsonify, request
from locust import events

HERE = Path(__file__).resolve().parent
CONFIG = Path(os.environ.get("HYDRA_CONFIG", HERE / "hydra.yaml"))
OUT = Path(os.environ.get("HYDRA_RESULTS", HERE / "results"))
LOG = OUT / "live.log"
job = {"proc": None, "label": ""}


def running():
    return job["proc"] is not None and job["proc"].poll() is None


def targets():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    nodes = [n["name"] for n in cfg["nodes"]]
    models = list(dict.fromkeys([n["model"] for n in cfg["nodes"]] + list(cfg["gateway"]["mix"])))
    return nodes, models, list(cfg["gateway"]["mix"])


@events.init.add_listener
def add_page(environment, **_):
    ui = environment.web_ui
    if not ui:                      # worker or --headless
        return
    app, auth = ui.app, ui.auth_required_if_enabled

    @app.after_request
    def capacity_addon_embed(resp):
        # Adds the panel to the team's /hydra page without editing their file.
        if (request.method == "GET" and request.path.rstrip("/") == "/hydra"
                and resp.status_code == 200 and resp.mimetype == "text/html"):
            resp.direct_passthrough = False
            html = resp.get_data(as_text=True)
            i = html.lower().rfind("</body>")
            i = len(html) if i < 0 else i
            resp.set_data(html[:i] + EMBED + html[i:])
        return resp

    @app.route("/capacity")
    @auth
    def capacity_addon_page():
        return PAGE

    @app.route("/capacity/status")
    @auth
    def capacity_addon_status():
        try:
            nodes, models, mix = targets()
            err = ""
        except Exception as e:
            nodes, models, mix, err = [], [], [], f"hydra.yaml problem: {e}"
        p = job["proc"]
        state = "running" if running() else "idle" if p is None else \
            "finished" if p.returncode == 0 else "stopped or failed"
        summary = OUT / "summary.md"
        return jsonify(state=state, label=job["label"], nodes=nodes, models=models, mix=mix, error=err,
                       log=LOG.read_text(errors="replace")[-20000:] if LOG.exists() else "",
                       summary=summary.read_text() if summary.exists() else "")

    @app.route("/capacity/start", methods=["POST"])
    @auth
    def capacity_addon_start():
        body = request.get_json(silent=True) or {}     # JSON only: blocks cross-site form posts
        mode, only = body.get("mode"), body.get("only") or ""
        if running():
            return jsonify(error="A capacity test is already running."), 409
        if environment.runner and environment.runner.state in ("spawning", "running"):
            return jsonify(error="Stop the normal Locust test first, or the results will mix."), 409
        try:
            nodes, models, mix = targets()
        except Exception as e:
            return jsonify(error=f"hydra.yaml problem: {e}"), 400
        allowed = {"nodes": nodes + models, "system": mix}.get(mode)
        if allowed is None or (only and only not in allowed):
            return jsonify(error=f"'{only or mode}' can't be used for this test."), 400
        OUT.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", str(HERE / "hydra_capacity.py"), mode,
               "-c", str(CONFIG), "-o", str(OUT)] + (["--only", only] if only else [])
        with open(LOG, "w") as f:
            job["proc"] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
        job["label"] = f"{mode} {only}".strip()
        return jsonify(ok=True)

    @app.route("/capacity/stop", methods=["POST"])
    @auth
    def capacity_addon_stop():
        if request.get_json(silent=True) is None:
            return jsonify(error="JSON required"), 400
        stop_job()
        return jsonify(ok=True)


def stop_job():
    p = job["proc"]
    if not running():
        return
    p.send_signal(signal.SIGINT)
    for _ in range(50):
        if p.poll() is not None:
            return
        gevent.sleep(0.1)
    p.kill()


@events.quitting.add_listener
def on_quit(**_):
    stop_job()


@events.test_start.add_listener
def warn_overlap(**_):
    if running():
        print("WARNING: a Hydra capacity test is running; both results will be skewed.")


EMBED = """
<section id="capacity-addon" style="clear:both;margin:16px;border:1px solid #8885;border-radius:10px;overflow:hidden">
<iframe src="/capacity?embed=1" title="Hydra capacity" style="display:block;width:100%;height:600px;border:0;color-scheme:dark"></iframe>
</section>
<a href="#capacity-addon" style="position:fixed;right:18px;bottom:18px;z-index:9999;padding:9px 16px;border-radius:8px;background:#15803d;color:#fff;font:600 14px system-ui,sans-serif;text-decoration:none">Capacity results</a>
"""

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Hydra capacity</title><style>
:root{color-scheme:light dark;--b:#8885;--g:#15803d}
body{font:15px/1.5 system-ui,sans-serif;max-width:1150px;margin:auto;padding:20px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:14px 0}
button,select{font:inherit;padding:8px 14px;border:1px solid var(--b);border-radius:6px}
button.go{background:var(--g);color:#fff;border-color:var(--g)}button:disabled{opacity:.45}
pre{background:#111;color:#ddd;padding:12px;border-radius:6px;max-height:320px;overflow:auto;font-size:13px}
.wrap{overflow-x:auto}table{border-collapse:collapse;margin:10px 0}
td,th{border:1px solid var(--b);padding:5px 10px;text-align:left;white-space:nowrap}
.embed{color-scheme:dark}.embed body{max-width:none;background:#181b22;color:#e5e7eb}.embed .back{display:none}.embed #msg{color:#f87171}#msg{color:#dc2626}h1{margin-bottom:0}</style><script>if(new URLSearchParams(location.search).has("embed"))document.documentElement.classList.add("embed")</script></head><body>
<a class="back" href="/">&larr; Locust</a><h1>Hydra capacity</h1><div id="state" role="status"></div>
<div class="row"><label>Test <select id="mode"><option value="nodes">Minis directly</option>
<option value="system">Through LiteLLM</option></select></label>
<label>Target <select id="only"></select></label>
<button class="go" id="go">Start</button><button id="stop">Stop</button></div><div id="msg" role="alert"></div>
<h2>Live log</h2><pre id="log"></pre><div id="sum"></div>
<script>
const $=i=>document.getElementById(i);let last={},lastSum=null,key="";
const esc=s=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;");
const inl=s=>esc(s).replace(/\*\*(.+?)\*\*/g,"<b>$1</b>");
function md(t){let h="",tb=[];const cells=l=>l.slice(1,-1).split("|").map(c=>c.trim());
 const flush=()=>{if(!tb.length)return;h+="<div class=wrap><table><tr>"+cells(tb[0]).map(c=>`<th>${inl(c)}</th>`).join("")+"</tr>"+
 tb.slice(2).map(r=>"<tr>"+cells(r).map(c=>`<td>${inl(c)}</td>`).join("")+"</tr>").join("")+"</table></div>";tb=[]};
 for(const l of t.split("\n")){if(l.startsWith("|")){tb.push(l);continue}flush();
 if(l.startsWith("# "))continue;if(l.startsWith("## "))h+=`<h2>${inl(l.slice(3))}</h2>`;
 else if(l.startsWith("- "))h+=`<div>&bull; ${inl(l.slice(2))}</div>`;else if(l)h+=`<p>${inl(l)}</p>`}
 flush();return h}
function fill(){const m=$("mode").value,k=m+JSON.stringify([last.nodes,last.models,last.mix]);if(k===key)return;key=k;
 const o=$("only");o.replaceChildren(new Option(m==="nodes"?"All minis":"Full mix",""));
 (m==="nodes"?[...last.models||[],...last.nodes||[]]:last.mix||[]).forEach(x=>o.add(new Option(x,x)))}
async function tick(){try{const r=await fetch("/capacity/status");last=await r.json();
 $("state").textContent=last.state+(last.label?" \u2014 "+last.label:"");
 $("go").disabled=last.state==="running";$("stop").disabled=last.state!=="running";
 if(last.error)$("msg").textContent=last.error;
 const l=$("log"),end=l.scrollTop+l.clientHeight>=l.scrollHeight-20;
 if(l.textContent!==last.log){l.textContent=last.log;if(end)l.scrollTop=l.scrollHeight}
 if(last.summary!==lastSum){lastSum=last.summary;$("sum").innerHTML=md(last.summary)}fill()}
 catch(e){$("state").textContent="Can't reach Locust"}}
async function post(u,b){$("msg").textContent="";const r=await fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)});
 const j=await r.json();if(j.error)$("msg").textContent=j.error;tick()}
$("mode").onchange=fill;$("go").onclick=()=>post("/capacity/start",{mode:$("mode").value,only:$("only").value});
$("stop").onclick=()=>post("/capacity/stop",{});
function fit(){try{const f=window.frameElement;if(f)f.style.height=document.body.offsetHeight+"px"}catch(e){}}
(async function loop(){await tick();fit();setTimeout(loop,2000)})();
</script></body></html>"""
