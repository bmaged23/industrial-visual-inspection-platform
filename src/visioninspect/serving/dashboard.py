"""Lightweight operator dashboard (spec M7.1): live overlay upload, counts by severity,
event history with filters, FPS and latency from the API's Prometheus metrics.

  python -m visioninspect.serving.dashboard --api http://localhost:8000 --port 8501
"""

from __future__ import annotations

import argparse

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>VisionInspect</title>
<style>body{font:14px system-ui;margin:24px;background:#111;color:#eee}
table{border-collapse:collapse}td,th{border:1px solid #333;padding:4px 8px}
.k{display:inline-block;margin-right:24px}.k b{font-size:22px;display:block}
canvas{max-width:100%;border:1px solid #333}</style></head><body>
<h2>VisionInspect</h2>
<div id="kpi"></div>
<h3>Inspect a frame</h3><input type="file" id="f" accept="image/*"> <span id="r"></span>
<br><canvas id="c"></canvas>
<h3>Event history</h3>
<select id="sev"><option value="">all severities</option><option>low</option>
<option>medium</option><option>critical</option></select>
<table id="ev"><thead><tr><th>type</th><th>frame</th><th>severity</th><th>score</th>
<th>model</th></tr></thead><tbody></tbody></table>
<script>
async function kpi(){const m=await (await fetch('api/kpi')).json();
document.getElementById('kpi').innerHTML=Object.entries(m).map(([k,v])=>
`<span class="k">${k}<b>${v}</b></span>`).join('');}
async function events(){const s=document.getElementById('sev').value;
const e=await (await fetch('api/events?limit=50'+(s?'&severity='+s:''))).json();
document.querySelector('#ev tbody').innerHTML=e.map(x=>`<tr><td>${x.type}</td>
<td>${x.frame_id??x.frame??''}</td><td>${x.severity??''}</td>
<td>${(x.score??0).toFixed(3)}</td><td>${x.model_version??''}</td></tr>`).join('');}
document.getElementById('f').onchange=async ev=>{const file=ev.target.files[0];
const fd=new FormData();fd.append('file',file);
const p=await (await fetch('api/predict',{method:'POST',body:fd})).json();
document.getElementById('r').textContent=p.detail?p.detail:
`score ${p.image_score.toFixed(3)} label ${p.image_label} boxes ${p.boxes.length} `+
`${p.timing_ms.total.toFixed(1)} ms`;
const img=new Image();img.onload=()=>{const c=document.getElementById('c');
c.width=img.width;c.height=img.height;const g=c.getContext('2d');g.drawImage(img,0,0);
g.lineWidth=2;for(const b of (p.boxes||[])){g.strokeStyle={low:'#5c5',medium:'#fc0',
critical:'#f33'}[b.severity]||'#ccc';g.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);}};
img.src=URL.createObjectURL(file);events();};
document.getElementById('sev').onchange=events;
setInterval(kpi,2000);setInterval(events,5000);kpi();events();
</script></body></html>"""


def parse_metrics(text: str) -> dict:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, value = line.rpartition(" ")
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def create_dashboard(api: str) -> FastAPI:
    app = FastAPI(title="VisionInspect dashboard")
    client = httpx.AsyncClient(base_url=api, timeout=10)
    prev = {"t": None, "n": 0.0}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/kpi")
    async def kpi():
        import time

        try:
            m = parse_metrics((await client.get("/metrics")).text)
            v = (await client.get("/version")).json()
        except httpx.HTTPError as e:
            return {"api": f"unreachable ({type(e).__name__})"}
        ok = sum(
            val
            for k, val in m.items()
            if k.startswith("vi_requests_total{") and 'status="200"' in k
        )
        now = time.time()
        fps = (ok - prev["n"]) / (now - prev["t"]) if prev["t"] else 0.0
        prev.update(t=now, n=ok)
        cnt = m.get("vi_predict_latency_seconds_count", 0)
        mean_ms = 1e3 * m.get("vi_predict_latency_seconds_sum", 0) / cnt if cnt else 0
        return {
            "model": v.get("model_version"),
            "ready": bool(m.get("vi_ready", 0)),
            "fps": round(fps, 1),
            "mean latency ms": round(mean_ms, 1),
            "defect frames": int(m.get("vi_defect_frames_total", 0)),
        }

    @app.get("/api/events")
    async def events(request: Request):
        r = await client.get("/events", params=dict(request.query_params))
        return JSONResponse(r.json(), status_code=r.status_code)

    @app.post("/api/predict")
    async def predict(request: Request):
        r = await client.post(
            "/predict",
            content=await request.body(),
            headers={"content-type": request.headers["content-type"]},
        )
        return Response(r.content, r.status_code, media_type="application/json")

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--port", type=int, default=8501)
    a = ap.parse_args()
    uvicorn.run(create_dashboard(a.api), host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
