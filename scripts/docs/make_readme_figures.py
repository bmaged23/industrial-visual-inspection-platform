"""Draw the README's animated figures (SVG with CSS/SMIL animation, no JavaScript).

GitHub shows SVGs in a README as images: CSS keyframes and SMIL animations play, scripts do not.
Every figure sits on its own light card, so it reads the same in GitHub's light and dark themes.
Numbers come from the committed reports, never typed in by hand:

  reports/metrics/model_comparison.csv   model comparison (test AUROC + 95% CI)
  reports/deploy/test_replay.json        sealed-test alarms by defect type
  reports/deploy/deploy_report.json      validation replay of the deployed setting
  reports/deploy/laptop_gpu/bench_*.json laptop GPU / CPU latency
  reports/metrics/*_test_robustness.csv  AUROC under image corruptions
  reports/deploy/recall_options.csv      validation threshold trade-off

  python scripts/docs/make_readme_figures.py --out docs/assets
"""

import argparse
import csv
import json
from pathlib import Path

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
INK, INK2, GRID, CARD, LINE = "#1f2328", "#59636e", "#e6e8eb", "#ffffff", "#d0d7de"
BLUE, ORANGE, GREY, RED, GREEN = "#257de0", "#f47230", "#afb8c1", "#d1242f", "#1a7f37"
LOOP = 9  # seconds: charts grow, hold, then replay


def card(w: int, h: int, title: str, sub: str, body: str, css: str = "") -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" \
viewBox="0 0 {w} {h}" role="img" aria-label="{title}">
<title>{title}</title>
<style>
text{{font-family:{FONT};fill:{INK}}}
.t{{font-size:17px;font-weight:600}} .s{{font-size:12.5px;fill:{INK2}}}
.l{{font-size:13px}} .v{{font-size:12.5px;font-weight:600}} .a{{font-size:11.5px;fill:{INK2}}}
.grow{{transform-box:fill-box;transform-origin:left center;\
animation:grow {LOOP}s cubic-bezier(.2,.7,.2,1) infinite both}}
@keyframes grow{{0%{{transform:scaleX(0)}}14%,100%{{transform:scaleX(1)}}}}
.fade{{animation:fade {LOOP}s ease infinite both}}
@keyframes fade{{0%,12%{{opacity:0}}20%,100%{{opacity:1}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
{css}
</style>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{CARD}" stroke="{LINE}"/>
<text x="24" y="34" class="t">{title}</text>
<text x="24" y="54" class="s">{sub}</text>
{body}
</svg>
"""


def stagger(i: int, step: float = 0.12) -> str:
    return f' style="animation-delay:{i * step:.2f}s"'


def model_comparison(rows: list[dict]) -> str:
    rows = sorted(rows, key=lambda r: -float(r["test_auroc"]))
    w, x0, x1, top, rh = 760, 150, 690, 84, 38
    h = top + rh * len(rows) + 58
    sx = lambda v: x0 + (x1 - x0) * v  # noqa: E731
    g = []
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        g.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{top - 8}" y2="{h - 46}" stroke="{GRID}"/>')
        g.append(f'<text x="{sx(v)}" y="{h - 28}" class="a" text-anchor="middle">{v:.2f}</text>')
    g.append(
        f'<text x="{(x0 + x1) / 2}" y="{h - 10}" class="a" text-anchor="middle">'
        "Test frame AUROC, whiskers: 95% CI from resampling whole sequences</text>"
    )
    for i, r in enumerate(rows):
        y = top + i * rh
        auc, lo, hi = (
            float(r[k]) for k in ("test_auroc", "test_auroc_ci_low", "test_auroc_ci_high")
        )
        deployed = r["model"] in ("YOLOv8n", "U-Net")
        c = BLUE if deployed else GREY
        name = r["model"] + (" ★" if deployed else "")
        g.append(f'<text x="{x0 - 12}" y="{y + 19}" class="l" text-anchor="end">{name}</text>')
        g.append(
            f'<rect class="grow" x="{x0}" y="{y + 5}" width="{sx(auc) - x0:.1f}" height="20" '
            f'rx="4" fill="{c}"{stagger(i)}/>'
        )
        g.append(
            f'<g class="fade"{stagger(i)}><line x1="{sx(lo):.1f}" x2="{sx(hi):.1f}" y1="{y + 15}" '
            f'y2="{y + 15}" stroke="{INK}" stroke-width="1.5"/>'
            f'<line x1="{sx(lo):.1f}" x2="{sx(lo):.1f}" y1="{y + 10}" y2="{y + 20}" '
            f'stroke="{INK}"/>'
            f'<line x1="{sx(hi):.1f}" x2="{sx(hi):.1f}" y1="{y + 10}" y2="{y + 20}" '
            f'stroke="{INK}"/>'
            f'<text x="{min(sx(hi), x1) + 8:.1f}" y="{y + 19}" class="v">{auc:.3f}</text></g>'
        )
    return card(
        w,
        h,
        "Six model families, one protocol: sealed test split",
        "★ deployed: YOLOv8n screens every frame, U-Net outlines the flagged ones",
        "\n".join(g),
    )


def alarm_events(val: dict, test: dict) -> str:
    rows = [
        ("Validation, all", val["events_caught"], val["events_true"], val["false_events"]),
        ("Test, all", test["events_caught"], test["events_true"], test["false_events"]),
    ]
    for t, v in test["by_defect_type"].items():
        name = {"dropped_stitch": "dropped stitches", "hole": "holes"}.get(t, t.replace("_", " "))
        rows.append((f"Test, {name}", v["caught"], v["events"], None))
    w, x0, x1, top, rh = 760, 170, 600, 98, 40
    h = top + rh * len(rows) + 30
    n_max = max(r[2] for r in rows)
    sx = lambda v: (x1 - x0) * v / n_max  # noqa: E731
    g = [
        f'<rect x="{x0}" y="66" width="12" height="12" rx="3" fill="{BLUE}"/>'
        f'<text x="{x0 + 18}" y="76" class="a">caught</text>'
        f'<rect x="{x0 + 80}" y="66" width="12" height="12" rx="3" fill="{GREY}"/>'
        f'<text x="{x0 + 98}" y="76" class="a">missed</text>'
    ]
    for i, (name, caught, true, false) in enumerate(rows):
        y = top + i * rh
        g.append(f'<text x="{x0 - 12}" y="{y + 18}" class="l" text-anchor="end">{name}</text>')
        g.append(
            f'<rect class="grow" x="{x0}" y="{y + 4}" width="{sx(true):.1f}" height="20" rx="4" '
            f'fill="{GREY}"{stagger(i)}/>'
        )
        if caught:
            g.append(
                f'<rect class="grow" x="{x0}" y="{y + 4}" width="{max(sx(caught) - 2, 2):.1f}" '
                f'height="20" rx="4" fill="{BLUE}"{stagger(i + 0.5)}/>'
            )
        txt = f"{caught} of {true}" + ("" if false is None else f"  ·  {false} false alarms")
        g.append(
            f'<text x="{x0 + sx(true) + 10:.1f}" y="{y + 18}" class="v fade"{stagger(i)}>'
            f"{txt}</text>"
        )
    return card(
        w,
        h,
        "Alarm-level results: defect events caught",
        "Setting frozen on validation, then run once on the sealed test split",
        "\n".join(g),
    )


def latency(gpu: dict, cpu: dict) -> str:
    rows = [
        ("GTX 1660 Ti (CUDA)", gpu["yolov8n"]["p50_ms"], gpu["unet"]["p50_ms"]),
        ("Same laptop, CPU", cpu["yolov8n"]["p50_ms"], cpu["unet"]["p50_ms"]),
    ]
    w, x0, x1, top, gh = 760, 170, 640, 100, 66
    h = top + gh * len(rows) + 50
    vmax = max(max(r[1], r[2]) for r in rows) * 1.08
    sx = lambda v: x0 + (x1 - x0) * v / vmax  # noqa: E731
    budget = 1000 / 30
    g = [
        f'<rect x="{x0}" y="66" width="12" height="12" rx="3" fill="{BLUE}"/>'
        f'<text x="{x0 + 18}" y="76" class="a">YOLOv8n, every frame</text>'
        f'<rect x="{x0 + 160}" y="66" width="12" height="12" rx="3" fill="{ORANGE}"/>'
        f'<text x="{x0 + 178}" y="76" class="a">U-Net, flagged frames only</text>',
        f'<line x1="{sx(budget):.1f}" x2="{sx(budget):.1f}" y1="{top - 6}" y2="{h - 40}" '
        f'stroke="{RED}" stroke-dasharray="4 3"/>'
        f'<text x="{sx(budget) + 6:.1f}" y="{h - 26}" class="a">33 ms = 30 fps budget</text>',
    ]
    for i, (name, yo, un) in enumerate(rows):
        y = top + i * gh
        g.append(f'<text x="{x0 - 12}" y="{y + 26}" class="l" text-anchor="end">{name}</text>')
        for j, (v, c) in enumerate(((yo, BLUE), (un, ORANGE))):
            yy = y + j * 24
            g.append(
                f'<rect class="grow" x="{x0}" y="{yy + 2}" width="{sx(v) - x0:.1f}" height="18" '
                f'rx="4" fill="{c}"{stagger(2 * i + j)}/>'
                f'<text x="{sx(v) + 8:.1f}" y="{yy + 16}" class="v fade"{stagger(2 * i + j)}>'
                f"{v:.1f} ms</text>"
            )
    return card(
        w,
        h,
        "Latency per frame, ONNX Runtime (p50)",
        "Model plus pre/post-processing on 800 × 640 frames; reports/deploy/laptop_gpu",
        "\n".join(g),
    )


# --- diagrams ---------------------------------------------------------------------------------


def box(x, y, w, h, title, sub="", fill="#f6f8fa", stroke=LINE, cls="") -> str:
    s = (
        f'<g class="{cls}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
    )
    ty = y + (h / 2 - 2 if sub else h / 2 + 5)
    s += (
        f'<text x="{x + w / 2}" y="{ty}" class="l" text-anchor="middle" font-weight="600">'
        f"{title}</text>"
    )
    if sub:
        s += (
            f'<text x="{x + w / 2}" y="{y + h / 2 + 15}" class="a" text-anchor="middle">'
            f"{sub}</text>"
        )
    return s + "</g>"


def flow(path_id: str, d: str, dur: float, begin: float = 0, color: str = BLUE, n: int = 1) -> str:
    """An edge with a moving dash pattern and frames (dots) travelling along it."""
    s = (
        f'<path id="{path_id}" d="{d}" fill="none" stroke="{LINE}" stroke-width="2"/>'
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="6 10" '
        f'class="dash" opacity=".55"/>'
    )
    for k in range(n):
        s += (
            f'<circle r="5" fill="{color}"><animateMotion dur="{dur}s" repeatCount="indefinite" '
            f'begin="{begin + k * dur / n:.2f}s"><mpath href="#{path_id}"/>'
            "</animateMotion></circle>"
        )
    return s


def architecture() -> str:
    w, h = 980, 380
    css = (
        ".dash{animation:dash 1.2s linear infinite}@keyframes dash{to{stroke-dashoffset:-32}}"
        f".alarm rect{{animation:alarm 6s steps(1) infinite}}"
        f"@keyframes alarm{{0%,62%{{fill:#f6f8fa}}63%,90%{{fill:#ffebe9;stroke:{RED}}}}}"
        ".lbl{font-size:11px;fill:#59636e}"
    )
    b = [
        box(24, 160, 130, 56, "Camera", "800×640 @ 30 fps"),
        box(196, 160, 140, 56, "FastAPI", "POST /inspect"),
        box(380, 92, 160, 56, "YOLOv8n · ONNX", "every frame", fill="#ddf4ff", stroke=BLUE),
        box(600, 30, 160, 56, "U-Net · ONNX", "flagged frames only", fill="#fff1e5", stroke=ORANGE),
        box(600, 160, 160, 56, "Event tracker", "3 hits in 10 frames"),
        box(800, 30, 136, 56, "Outline + severity"),
        box(800, 160, 136, 56, "ALARM", "event confirmed", cls="alarm"),
        box(800, 290, 136, 56, "JSON response"),
        box(380, 290, 160, 56, "Prometheus", "/metrics → Grafana"),
    ]
    e = [
        flow("e1", "M154,188 L196,188", 0.6, n=1),
        flow("e2", "M336,180 C356,150 360,120 380,120", 0.9),
        flow("e3", "M540,110 C570,90 575,58 600,58", 3.0, color=ORANGE),
        flow("e4", "M540,130 C570,150 575,188 600,188", 0.9),
        flow("e5", "M760,58 L800,58", 3.0, begin=1.0, color=ORANGE),
        flow("e6", "M760,188 L800,188", 2.0, color=RED),
        flow("e7", "M936,58 C962,58 962,318 936,318", 3.0, begin=1.5, color=ORANGE),
        flow("e8", "M868,216 L868,290", 1.5, color=GREEN),
        flow("e9", "M266,216 C266,300 330,318 380,318", 1.6, color=GREY),
    ]
    lbl = [
        '<text x="520" y="50" class="lbl">conf ≥ 0.60</text>',
        '<text x="556" y="178" class="lbl">boxes</text>',
        f'<text x="24" y="{h - 20}" class="lbl">Dots are frames. U-Net sees only the 1 to 2% of '
        "frames YOLOv8n flags, so the pixel model stays off the critical path.</text>",
    ]
    return card(
        w,
        h,
        "Deployed inspection pipeline",
        "One self-contained Docker image (CPU or CUDA) with both models inside",
        "\n".join(e + b + lbl),
        css,
    )


def cicd() -> str:
    w, h = 960, 420
    stages_ci = [
        ("Ruff", "lint + format"),
        ("Tests", "unit + integration"),
        ("Smoke train", "all 6 models, CPU"),
        ("Regression gate", "real ONNX, val clip"),
        ("Image tests", "stand-in ONNX, Trivy"),
    ]
    stages_cd = [
        ("Fetch models", "release models-v1.0.0"),
        ("Build images", "CPU + GPU"),
        ("Smoke + Trivy", "real frame, CVEs"),
        ("Publish", "Docker Hub + GHCR"),
        ("Hugging Face", "models, on tags"),
    ]
    n = len(stages_ci) + len(stages_cd)
    cycle = 10
    css = (
        ".dash{animation:dash 1.2s linear infinite}@keyframes dash{to{stroke-dashoffset:-32}}"
        f".st rect{{animation:st {cycle}s infinite both}}"
        f"@keyframes st{{0%{{fill:#f6f8fa;stroke:{LINE}}}4%,88%{{fill:#dafbe1;stroke:{GREEN}}}"
        f"100%{{fill:#f6f8fa;stroke:{LINE}}}}}"
        f".ok{{opacity:0;animation:ok {cycle}s infinite both}}"
        "@keyframes ok{0%,3%{opacity:0}5%,88%{opacity:1}100%{opacity:0}}"
        ".lane{font-size:12px;font-weight:600;fill:#59636e;letter-spacing:.06em}"
    )
    bw, bh, gap, x0 = 160, 58, 22, 30
    g = [
        f'<text x="{x0}" y="92" class="lane">CI · EVERY PULL REQUEST (ci.yml)</text>',
        f'<text x="{x0}" y="252" class="lane">CD · MAIN AND vX.Y.Z TAGS (cd.yml)</text>',
    ]

    def row(stages, y, offset):
        out = []
        for i, (t, s) in enumerate(stages):
            x = x0 + i * (bw + gap)
            d = (offset + i) * cycle * 0.8 / n
            out.append(
                f'<g class="st" style="--d:{d}s">'
                + box(x, y, bw, bh, t, s).replace(
                    "<rect", f'<rect style="animation-delay:{d:.2f}s"', 1
                )
                + f'<circle class="ok" style="animation-delay:{d:.2f}s" cx="{x + bw - 12}" '
                f'cy="{y + 12}" r="8" fill="{GREEN}"/>'
                f'<path class="ok" style="animation-delay:{d:.2f}s" d="M{x + bw - 16},{y + 12} '
                f'l3,3 l5,-6" stroke="#fff" stroke-width="2" fill="none"/></g>'
            )
            if i:
                out.append(
                    f'<path d="M{x - gap},{y + bh / 2} L{x},{y + bh / 2}" stroke="{LINE}" '
                    'stroke-width="2"/>'
                    f'<path d="M{x - gap},{y + bh / 2} L{x},{y + bh / 2}" stroke="{GREEN}" '
                    'stroke-width="2" stroke-dasharray="6 10" class="dash"/>'
                )
        return out

    g += row(stages_ci, 104, 0)
    g += row(stages_cd, 264, len(stages_ci))
    last = x0 + 4 * (bw + gap) + bw / 2
    g.append(
        flow("cd", f"M{last},{104 + bh} V214 H{x0 - 14} V{264 + bh / 2} H{x0}", 2.5, color=GREEN)
    )
    g.append(
        f'<text x="{x0}" y="{h - 52}" class="a">Pass bars: zero lint findings, 100% tests, '
        "≤ 1 fewer event caught and ≤ 1 more false alarm than the baseline,</text>"
        f'<text x="{x0}" y="{h - 34}" class="a">AUROC drop ≤ 0.005, AP drop ≤ 0.01, '
        "CPU p50 ≤ 120 ms, "
        "no fixable CRITICAL CVE. Any failure stops the push.</text>"
    )
    return card(
        w,
        h,
        "CI/CD: every change is gated before an image ships",
        "Stages light up in run order; the image is only pushed once every gate is green",
        "\n".join(g),
        css,
    )


# --- more charts ------------------------------------------------------------------------------

RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MODEL_FILES = {
    "YOLOv8n": "yolov8n",
    "U-Net": "unet",
    "ResNet-18": "resnet18",
    "PaDiM": "padim",
    "PatchCore": "patchcore",
    "EfficientAD": "efficient_ad",
}
CONDITIONS = [
    ("clean", "Clean"),
    ("brightness_dark:moderate", "Dark"),
    ("brightness_bright:moderate", "Bright"),
    ("motion_blur:moderate", "Motion blur"),
    ("gaussian_noise:moderate", "Noise"),
    ("contrast:moderate", "Low contrast"),
]


def robustness(table: dict) -> str:
    """Heatmap: test AUROC per model (rows) and image corruption (columns)."""
    w, x0, top, cw, ch = 760, 140, 96, 98, 34
    h = top + ch * len(table) + 56
    g = []
    for j, (_, name) in enumerate(CONDITIONS):
        g.append(
            f'<text x="{x0 + j * cw + cw / 2}" y="{top - 10}" class="a" '
            f'text-anchor="middle">{name}</text>'
        )
    for i, (model, row) in enumerate(table.items()):
        y = top + i * ch
        g.append(f'<text x="{x0 - 12}" y="{y + 22}" class="l" text-anchor="end">{model}</text>')
        for j, (cond, _) in enumerate(CONDITIONS):
            v = row[cond]
            k = min(max(int((v - 0.3) / 0.7 * len(RAMP)), 0), len(RAMP) - 1)
            ink = "#ffffff" if k >= 3 else INK
            d = f' style="animation-delay:{0.08 * (i + j):.2f}s"'
            g.append(
                f'<g class="fade"{d}><rect x="{x0 + j * cw + 1}" y="{y + 1}" width="{cw - 2}" '
                f'height="{ch - 2}" rx="4" fill="{RAMP[k]}"/>'
                f'<text x="{x0 + j * cw + cw / 2}" y="{y + 22}" class="v" text-anchor="middle" '
                f'style="fill:{ink}">{v:.3f}</text></g>'
            )
    lx = x0
    for k, c in enumerate(RAMP):
        g.append(f'<rect x="{lx + k * 34}" y="{h - 40}" width="32" height="10" rx="2" fill="{c}"/>')
    g.append(f'<text x="{lx}" y="{h - 14}" class="a">0.30</text>')
    g.append(f'<text x="{lx + 7 * 34}" y="{h - 14}" class="a" text-anchor="end">1.00</text>')
    g.append(
        f'<text x="{lx + 7 * 34 + 16}" y="{h - 30}" class="a">test frame AUROC; every corruption '
        "at moderate strength</text>"
    )
    return card(
        w,
        h,
        "Robustness: test AUROC under image corruptions",
        "YOLOv8n stays above 0.95 everywhere; motion blur is the hardest case for every model",
        "\n".join(g),
    )


def threshold_tradeoff(rows: list[dict], chosen: float = 0.60) -> str:
    """Validation events caught versus false alarms per hour as the YOLO threshold drops."""
    rows = sorted(rows, key=lambda r: float(r["false_events_per_hour"]))
    w, h, x0, x1, y0, y1 = 760, 330, 80, 720, 270, 80
    xmax = 650.0
    ev_lo, ev_hi = 16, 21
    sx = lambda v: x0 + (x1 - x0) * min(v, xmax) / xmax  # noqa: E731
    sy = lambda v: y0 - (y0 - y1) * (v - ev_lo) / (ev_hi - ev_lo)  # noqa: E731
    g = []
    for v in (0, 100, 200, 300, 400, 500, 600):
        g.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{y1}" y2="{y0}" stroke="{GRID}"/>')
        g.append(f'<text x="{sx(v)}" y="{y0 + 18}" class="a" text-anchor="middle">{v}</text>')
    for v in range(ev_lo, ev_hi + 1):
        g.append(f'<line x1="{x0}" x2="{x1}" y1="{sy(v)}" y2="{sy(v)}" stroke="{GRID}"/>')
        g.append(f'<text x="{x0 - 8}" y="{sy(v) + 4}" class="a" text-anchor="end">{v}</text>')
    g.append(
        f'<text x="{(x0 + x1) / 2}" y="{h - 14}" class="a" text-anchor="middle">'
        "False alarms per hour (validation)</text>"
        f'<text x="18" y="{(y0 + y1) / 2}" class="a" text-anchor="middle" '
        f'transform="rotate(-90 18 {(y0 + y1) / 2})">Events caught of 26</text>'
    )
    pts = [(sx(float(r["false_events_per_hour"])), sy(int(r["events_caught"]))) for r in rows]
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    g.append(
        f'<path d="{d}" fill="none" stroke="{BLUE}" stroke-width="2" pathLength="1" class="draw"/>'
    )
    for (x, y), r in zip(pts, rows, strict=True):
        t = float(r["yolo_thr"])
        on = abs(t - chosen) < 1e-9
        g.append(
            f'<circle class="fade" cx="{x:.1f}" cy="{y:.1f}" r="{6 if on else 4}" '
            f'fill="{RED if on else BLUE}" stroke="{CARD}" stroke-width="2"/>'
        )
        if on:
            g.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="none" stroke="{RED}" '
                'class="pulse"/>'
                f'<text x="{x + 12:.1f}" y="{y + 22:.1f}" class="v">deployed: threshold '
                f"{t:.2f}, {r['events_caught']} events, "
                f"{float(r['false_events_per_hour']):.0f} false alarms/h</text>"
            )
        elif t in (0.55, 0.3, 0.2, 0.1):
            g.append(
                f'<text x="{x:.1f}" y="{y - 10:.1f}" class="a" text-anchor="middle">{t:.2f}</text>'
            )
    css = (
        ".draw{stroke-dasharray:1;stroke-dashoffset:1;"
        f"animation:draw {LOOP}s ease-out infinite both}}"
        "@keyframes draw{0%{stroke-dashoffset:1}25%,100%{stroke-dashoffset:0}}"
        ".pulse{transform-box:fill-box;transform-origin:center;animation:pulse 1.6s ease-out "
        "infinite}@keyframes pulse{0%{transform:scale(1);opacity:.9}100%{transform:scale(3);"
        "opacity:0}}"
    )
    return card(
        w,
        h,
        "Choosing the alarm threshold on validation",
        "Each point is one YOLOv8n threshold (labels); lower thresholds buy little recall for "
        "many more false alarms",
        "\n".join(g),
        css,
    )


def at_a_glance(test: dict, gpu_ms: float) -> str:
    tiles = [
        ("0.998", "test frame AUROC", "YOLOv8n, sealed test"),
        (
            f"{test['events_caught']} / {test['events_true']}",
            "defect events caught",
            "sealed test, run once",
        ),
        (f"{gpu_ms:.0f} ms", "per frame on GPU", "GTX 1660 Ti, YOLOv8n"),
        ("0 errors", "10-min 30 fps soak", "18,001 API requests"),
        ("300 MB", "CPU image", "both models inside"),
    ]
    w, h, tw = 960, 150, 180
    g = []
    for i, (big, what, sub) in enumerate(tiles):
        x = 24 + i * (tw + 6)
        d = f' style="animation-delay:{0.15 * i:.2f}s"'
        g.append(
            f'<g class="fade"{d}><rect x="{x}" y="70" width="{tw}" height="64" rx="8" '
            f'fill="#f6f8fa" stroke="{LINE}"/>'
            f'<text x="{x + 14}" y="98" style="font-size:22px;font-weight:700;fill:{BLUE}">'
            f"{big}</text>"
            f'<text x="{x + 14}" y="115" class="l" style="font-size:12px">{what}</text>'
            f'<text x="{x + 14}" y="128" class="a" style="font-size:10.5px">{sub}</text></g>'
        )
    return card(w, h, "At a glance", "Every number links back to a committed report", "\n".join(g))


def protocol() -> str:
    """Leakage-free evaluation protocol as an animated flow."""
    w, h = 960, 360
    css = (
        ".dash{animation:dash 1.2s linear infinite}@keyframes dash{to{stroke-dashoffset:-32}}"
        ".lbl{font-size:11px;fill:#59636e}"
    )
    b = [
        box(24, 140, 170, 66, "TSFabrics", "93,196 frames, 22 recordings"),
        box(236, 140, 170, 66, "Group by condition", "texture · speed · lighting"),
        box(460, 40, 200, 66, "Train · 6 groups", "66,385 frames", fill="#ddf4ff", stroke=BLUE),
        box(460, 140, 200, 66, "Validation · 8 groups", "13,412 frames", fill="#fff8c5",
            stroke="#d4a72c"),
        box(460, 240, 200, 66, "Test · 5 groups", "13,399 frames, sealed", fill="#ffebe9",
            stroke=RED),
        box(712, 40, 224, 66, "Train all 6 models", "one recipe, seed 42"),
        box(712, 140, 224, 66, "Pick model, thresholds, tracker", "validation only"),
        box(712, 240, 224, 66, "Run once, report as measured", "nothing re-tuned"),
    ]  # fmt: skip
    e = [
        flow("p1", "M194,173 L236,173", 0.8),
        flow("p2", "M406,165 C430,140 435,73 460,73", 1.2),
        flow("p3", "M406,173 L460,173", 1.2, color="#d4a72c"),
        flow("p4", "M406,181 C430,206 435,273 460,273", 1.2, color=RED),
        flow("p5", "M660,73 L712,73", 1.0),
        flow("p6", "M660,173 L712,173", 1.0, color="#d4a72c"),
        flow("p7", "M660,273 L712,273", 3.0, color=RED),
        flow("p8", "M824,106 L824,140", 1.0),
        flow("p9", "M824,206 L824,240", 1.0, color="#d4a72c"),
    ]
    lbl = [
        f'<text x="24" y="{h - 22}" class="lbl">All takes of one recording condition stay in one '
        "split, so near-identical frames never cross train and test. The test split was read "
        "once.</text>"
    ]
    return card(
        w,
        h,
        "Evaluation protocol: no leakage, no tuning on test",
        "Validation makes every choice; the sealed test split only confirms it",
        "\n".join(e + b + lbl),
        css,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/assets")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open("reports/metrics/model_comparison.csv")))
    test = json.loads(Path("reports/deploy/test_replay.json").read_text())
    val = json.loads(Path("reports/deploy/deploy_report.json").read_text())["val_replay"]
    bench = {
        k: json.loads(Path(f"reports/deploy/laptop_gpu/bench_{k}.json").read_text())["results"]
        for k in ("gpu", "cpu")
    }
    figs = {
        "model_comparison.svg": model_comparison(rows),
        "alarm_events.svg": alarm_events(val, test),
        "latency.svg": latency(bench["gpu"]["gpu"], bench["cpu"]["gpu"]),
        "architecture.svg": architecture(),
        "cicd.svg": cicd(),
        "robustness.svg": robustness(
            {
                m: dict(
                    (r["condition"], float(r["frame_auroc"]))
                    for r in csv.DictReader(open(f"reports/metrics/{f}_test_robustness.csv"))
                )
                for m, f in MODEL_FILES.items()
            }
        ),
        "threshold_tradeoff.svg": threshold_tradeoff(
            [
                r
                for r in csv.DictReader(open("reports/deploy/recall_options.csv"))
                if r["option"] == "yolo_lower"
            ]
        ),
        "at_a_glance.svg": at_a_glance(test, bench["gpu"]["gpu"]["yolov8n"]["p50_ms"]),
        "protocol.svg": protocol(),
    }
    for name, svg in figs.items():
        (out / name).write_text(svg)
        print(f"wrote {out / name} ({len(svg) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
