"""Self-contained HTML report: frosted-glass panels, pill nav, every chart as inline SVG.

No external scripts, stylesheets or fonts. One small inline script switches views and shows tooltips.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from .pipeline import Analysis
from .rfm import SEGMENT_NAMES, SEGMENT_RULES

SERIES = ["var(--me)", "var(--good)", "var(--blue)", "var(--warn)", "var(--ink-2)"]


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def fnum(v, d: int = 0) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:,.{d}f}"


def pct(v, d: int = 0) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v * 100:.{d}f}%"


def _tip(text: str) -> str:
    return f' data-t="{esc(text)}" tabindex="0"'


# ---------- charts ----------


def svg_heatmap(mat: np.ndarray, sizes: np.ndarray, labels: list, kind: str, period: str, cap: float = 1.0) -> str:
    """Rows = cohorts, columns = age 1..K. Cohort size shown in its own column."""
    max_rows, max_cols = 30, 24
    rows = list(range(len(labels)))[-max_rows:]
    later = mat[:, 1:][np.isfinite(mat[:, 1:])]
    if later.size:
        cap = min(cap, max(float(np.quantile(later, 0.95)), 1e-9))
    k_max = min(mat.shape[1] - 1, max_cols)
    cw, ch, lw, nw, top = 30, 20, 70, 44, 26
    w = lw + nw + k_max * cw + 4
    h = top + len(rows) * ch + 4
    unit = "month" if period == "month" else "week"
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(kind)} retention heatmap">']
    out.append(f'<text x="{lw + 2}" y="16" class="ax">n</text>')
    for k in range(1, k_max + 1):
        out.append(f'<text x="{lw + nw + (k - 0.5) * cw}" y="16" class="ax" text-anchor="middle">{k}</text>')
    for j, i in enumerate(rows):
        y = top + j * ch
        out.append(f'<text x="{lw - 6}" y="{y + 14}" class="ax" text-anchor="end">{esc(labels[i])}</text>')
        out.append(f'<text x="{lw + 2}" y="{y + 14}" class="ax num">{int(sizes[i])}</text>')
        for k in range(1, k_max + 1):
            v = mat[i, k]
            if np.isnan(v):
                continue
            x = lw + nw + (k - 1) * cw
            op = 0.06 + 0.88 * min(max(v / cap, 0.0), 1.0)
            tip = f"{labels[i]} cohort, {unit} {k}: {v * 100:.1f}% {kind}"
            out.append(
                f'<g{_tip(tip)}><rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="4" '
                f'fill="var(--me)" fill-opacity="{op:.3f}"/>'
                f'<text x="{x + cw / 2}" y="{y + 14}" text-anchor="middle" class="cell{" hi" if op > 0.55 else ""}">'
                f"{v * 100:.0f}</text></g>"
            )
    out.append("</svg>")
    return "".join(out)


def _axes(x0, y0, x1, y1, xticks, yticks, xfmt, yfmt, xlabel="", ylabel="") -> list:
    out = []
    for t, sy in yticks:
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{sy:.1f}" y2="{sy:.1f}" class="grid"/>')
        out.append(f'<text x="{x0 - 6}" y="{sy + 4:.1f}" class="ax" text-anchor="end">{yfmt(t)}</text>')
    for t, sx in xticks:
        out.append(f'<text x="{sx:.1f}" y="{y1 + 16}" class="ax" text-anchor="middle">{xfmt(t)}</text>')
    out.append(f'<line x1="{x0}" x2="{x1}" y1="{y1}" y2="{y1}" class="base"/>')
    if xlabel:
        out.append(f'<text x="{(x0 + x1) / 2}" y="{y1 + 34}" class="ax" text-anchor="middle">{esc(xlabel)}</text>')
    if ylabel:
        out.append(f'<text x="14" y="{(y0 + y1) / 2}" class="ax" text-anchor="middle" transform="rotate(-90 14 {(y0 + y1) / 2})">{esc(ylabel)}</text>')
    return out


def _nice_step(span: float, n: int = 5) -> float:
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def svg_survival(curves: dict) -> tuple[str, str]:
    w, h, x0, y0, x1, y1 = 1000, 400, 56, 12, 984, 350
    tmax = max(float(km.time.max()) for km in curves.values()) or 1.0
    sx = lambda t: x0 + (x1 - x0) * t / tmax
    sy = lambda s: y1 - (y1 - y0) * s
    step = _nice_step(tmax)
    xt = [(t, sx(t)) for t in np.arange(0, tmax + 1e-9, step)]
    yt = [(t, sy(t)) for t in (0, 0.25, 0.5, 0.75, 1.0)]
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Kaplan-Meier survival curves">']
    out += _axes(x0, y0, x1, y1, xt, yt, lambda t: f"{t:.0f}", lambda t: f"{t * 100:.0f}%", "days from first purchase")
    legend = []
    # groups first, the overall curve last so it sits on top in the ink colour
    groups = [(k, v) for k, v in curves.items() if k != "all"]
    colours = dict(zip([k for k, _ in groups], SERIES, strict=False))
    colours["all"] = "var(--ink)"
    ordered = groups + [(k, v) for k, v in curves.items() if k == "all"]
    for name, km in ordered:
        col = colours[name]
        t = np.append(km.time, tmax)
        s, lo, hi = km.survival, km.lower, km.upper

        def steps(vals, tt=t):
            pts = []
            for i, v in enumerate(vals):
                pts.append((sx(tt[i]), sy(v)))
                pts.append((sx(tt[i + 1]), sy(v)))
            return pts

        up, dn = steps(hi), steps(lo)
        band = " ".join(f"{a:.1f},{b:.1f}" for a, b in up + dn[::-1])
        line = " ".join(f"{a:.1f},{b:.1f}" for a, b in steps(s))
        med = km.median()
        tip = f"{name}: n={km.n}, S(90d)={km.at(90):.1%}, S(365d)={km.at(365):.1%}, median {'not reached' if med is None else f'{med:.0f} days'}"
        out.append(f'<g{_tip(tip)}><polygon points="{band}" fill="{col}" fill-opacity="0.14"/>')
        out.append(f'<polyline points="{line}" fill="none" stroke="{col}" stroke-width="2.2"/></g>')
        legend.insert(0 if name == "all" else len(legend), f'<span><i class="sw" style="--c:{col}"></i>{esc(name)} (n={km.n})</span>')
    out.append("</svg>")
    return "".join(out), "".join(legend)


def svg_calibration(rows: list) -> str:
    w, h, x0, y0, x1, y1 = 640, 300, 48, 12, 624, 250
    n = len(rows)
    ymax = max(max(r["actual"], r["model"], r["naive"]) for r in rows) * 1.1 or 1.0
    step = _nice_step(ymax, 4)
    bx = lambda i: x0 + (x1 - x0) * (i + 0.5) / n
    sy = lambda v: y1 - (y1 - y0) * v / ymax
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Predicted versus actual holdout purchases">']
    yt = [(t, sy(t)) for t in np.arange(0, ymax + 1e-9, step)]
    out += _axes(x0, y0, x1, y1, [(r["bucket"], bx(i)) for i, r in enumerate(rows)], yt, str, lambda t: f"{t:.1f}",
                 "repeat purchases in calibration period")
    series = [("actual", "var(--ink)", ""), ("model", "var(--me)", ""), ("naive", "var(--warn)", ' stroke-dasharray="5 4"')]
    for key, col, dash in series:
        pts = " ".join(f"{bx(i):.1f},{sy(r[key]):.1f}" for i, r in enumerate(rows))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{dash}/>')
    for i, r in enumerate(rows):
        tip = f"{r['bucket']} repeat purchases (n={r['customers']}): actual {r['actual']:.2f}, model {r['model']:.2f}, naive {r['naive']:.2f}"
        out.append(f'<g{_tip(tip)}><rect x="{bx(i) - 22}" y="{y0}" width="44" height="{y1 - y0}" fill="transparent"/>')
        for key, col, _ in series:
            out.append(f'<circle cx="{bx(i):.1f}" cy="{sy(r[key]):.1f}" r="4" fill="{col}"/>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def svg_histogram(values: np.ndarray, bins: int = 30) -> str:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    hi = float(np.quantile(v, 0.99)) or 1.0
    counts, edges = np.histogram(np.clip(v, 0, hi), bins=bins, range=(0, hi))
    w, h, x0, y0, x1, y1 = 1000, 340, 56, 16, 984, 290
    sx = lambda t: x0 + (x1 - x0) * t / hi
    cmax = counts.max() * 1.1
    sy = lambda c: y1 - (y1 - y0) * c / cmax
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="CLV distribution">']
    step = _nice_step(hi)
    out += _axes(x0, y0, x1, y1, [(t, sx(t)) for t in np.arange(0, hi + 1e-9, step)],
                 [(t, sy(t)) for t in np.arange(0, cmax, _nice_step(cmax, 4))], lambda t: f"{t:,.0f}", lambda t: f"{t:,.0f}",
                 "12-month CLV per customer (top 1% folded into the last bar)")
    for i, c in enumerate(counts):
        a, b = sx(edges[i]), sx(edges[i + 1])
        tip = f"CLV {edges[i]:,.0f} to {edges[i + 1]:,.0f}{' and above' if i == bins - 1 else ''}: {c} customers"
        out.append(f'<rect{_tip(tip)} x="{a + 1:.1f}" y="{sy(c):.1f}" width="{max(b - a - 2, 1):.1f}" height="{y1 - sy(c):.1f}" rx="3" fill="var(--me)" fill-opacity="0.75"/>')
    for val, lab, col in ((float(np.median(v)), "median", "var(--ink)"), (float(np.mean(v)), "mean", "var(--good)")):
        x = sx(min(val, hi))
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y1}" stroke="{col}" stroke-width="2" stroke-dasharray="4 3"/>')
        right = lab == "mean"
        out.append(f'<text x="{x + (6 if right else -6):.1f}" y="{y0 + 10}" class="ax" text-anchor="{"start" if right else "end"}">{lab} {val:,.0f}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_rfm_grid(r: np.ndarray, f: np.ndarray, monetary: np.ndarray, segment: np.ndarray) -> str:
    cw, ch, lw, top = 104, 58, 40, 20
    w, h = lw + 5 * cw + 4, top + 5 * ch + 30
    counts = np.zeros((6, 6), int)
    np.add.at(counts, (r, f), 1)
    cmax = counts.max() or 1
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="RFM grid of recency by frequency scores">']
    for fs in range(1, 6):
        out.append(f'<text x="{lw + (fs - 0.5) * cw}" y="14" class="ax" text-anchor="middle">F {fs}</text>')
    for j, rs in enumerate(range(5, 0, -1)):
        y = top + j * ch
        out.append(f'<text x="{lw - 8}" y="{y + ch / 2 + 4}" class="ax" text-anchor="end">R {rs}</text>')
        for fs in range(1, 6):
            x = lw + (fs - 1) * cw
            mask = (r == rs) & (f == fs)
            n = int(mask.sum())
            op = 0.05 + 0.85 * n / cmax
            if n:
                segs, cnt = np.unique(segment[mask], return_counts=True)
                dom = str(segs[np.argmax(cnt)])
                avg = float(monetary[mask].mean())
                tip = f"R {rs}, F {fs}: {n} customers, mean revenue {avg:,.0f}, mostly {dom}"
            else:
                dom, avg, tip = "", 0.0, f"R {rs}, F {fs}: no customers"
            hi = " hi" if op > 0.55 else ""
            out.append(
                f'<g{_tip(tip)}><rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{ch - 4}" rx="8" fill="var(--me)" fill-opacity="{op:.3f}"/>'
                f'<text x="{x + 10}" y="{y + 22}" class="cell big{hi}">{n}</text>'
                f'<text x="{x + 10}" y="{y + 40}" class="cell sm{hi}">{esc(dom)}</text></g>'
            )
    out.append(f'<text x="{lw}" y="{h - 6}" class="ax">Frequency score (1 = fewest purchases) across, recency score (5 = most recent) down</text>')
    out.append("</svg>")
    return "".join(out)


# ---------- page ----------

CSS = """
:root{--wall:#cdb9a3;--wall-2:#e9ddcf;--wood:#6b4a33;--wood-2:#8a6447;--floor:#b89a80;--glow:#fff6e6;--leaf:#6f7f52;--sofa-1:#4a3a30;--sofa-2:#2c221c;
--ink:#2a2019;--ink-2:rgba(42,32,25,.62);--ink-3:rgba(42,32,25,.38);--glass:rgba(255,250,244,.20);--glass-edge:rgba(255,255,255,.55);--card:rgba(255,252,248,.52);
--card-hi:rgba(255,255,255,.78);--solidcard:rgba(255,252,248,.86);--shadow:rgba(70,40,20,.22);--me:#e2583a;--good:#1f9a72;--good-bg:rgba(31,154,114,.14);
--bad:#c8452c;--bad-bg:rgba(226,88,58,.14);--warn:#a8670f;--warn-bg:rgba(200,130,20,.15);--blue:#3b6ea8;--solid:#2a2019;--solid-fg:#fbf5ee;--orb-hi:#fff;--orb-lo:#3f6532;
--f-ui:"Onest","Segoe UI",system-ui,-apple-system,sans-serif;--f-num:"Geist Mono",ui-monospace,"Cascadia Mono",Consolas,monospace;--r-lg:28px;--r-md:18px;--r-pill:999px}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--wall:#2a1f19;--wall-2:#3b2c22;--wood:#1d140e;--wood-2:#33241a;--floor:#241a14;--glow:#ffb867;--leaf:#2f3a24;
--ink:#f6ece2;--ink-2:rgba(246,236,226,.66);--ink-3:rgba(246,236,226,.38);--glass:rgba(34,24,18,.32);--glass-edge:rgba(255,255,255,.14);--card:rgba(48,36,28,.55);
--card-hi:rgba(70,54,42,.75);--solidcard:rgba(40,30,23,.9);--shadow:rgba(0,0,0,.45);--me:#ff7a55;--good:#4fd1a1;--good-bg:rgba(79,209,161,.14);--bad:#ff8a6a;
--bad-bg:rgba(255,122,85,.16);--warn:#f0b45a;--warn-bg:rgba(240,180,90,.15);--blue:#7fb0e8;--solid:#f6ece2;--solid-fg:#2a2019;color-scheme:dark}}
:root[data-theme="dark"]{--wall:#2a1f19;--wall-2:#3b2c22;--wood:#1d140e;--wood-2:#33241a;--floor:#241a14;--glow:#ffb867;--leaf:#2f3a24;
--ink:#f6ece2;--ink-2:rgba(246,236,226,.66);--ink-3:rgba(246,236,226,.38);--glass:rgba(34,24,18,.32);--glass-edge:rgba(255,255,255,.14);--card:rgba(48,36,28,.55);
--card-hi:rgba(70,54,42,.75);--solidcard:rgba(40,30,23,.9);--shadow:rgba(0,0,0,.45);--me:#ff7a55;--good:#4fd1a1;--good-bg:rgba(79,209,161,.14);--bad:#ff8a6a;
--bad-bg:rgba(255,122,85,.16);--warn:#f0b45a;--warn-bg:rgba(240,180,90,.15);--blue:#7fb0e8;--solid:#f6ece2;--solid-fg:#2a2019;color-scheme:dark}
*{box-sizing:border-box}html,body{min-height:100%;margin:0}
body{background:var(--wall);color:var(--ink);font-family:var(--f-ui);font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
.num{font-family:var(--f-num);font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.room{position:fixed;inset:0;z-index:0;overflow:hidden;background:radial-gradient(60% 50% at 78% 18%,var(--glow),transparent 70%),linear-gradient(180deg,var(--wall-2) 0%,var(--wall) 62%,var(--floor) 62.2%,var(--floor) 100%)}
.room i{position:absolute;display:block}
.room .panel{left:0;top:0;width:13%;height:70%;background:repeating-linear-gradient(90deg,var(--wood) 0 18px,var(--wood-2) 18px 22px)}
.room .shelf{right:6%;top:8%;width:30%;height:46%;border-radius:6px;background:linear-gradient(180deg,var(--wood-2),var(--wood));box-shadow:inset 0 -14px 0 rgba(0,0,0,.18)}
.room .window{right:9%;top:11%;width:24%;height:34%;border-radius:4px;background:linear-gradient(160deg,var(--glow),var(--wall-2));opacity:.9}
.room .ledger{left:17%;top:9%;width:17%;height:30%;border-radius:6px;background:
 repeating-linear-gradient(90deg,transparent 0 13%,rgba(42,32,25,.18) 13% 14%),repeating-linear-gradient(180deg,transparent 0 11%,rgba(42,32,25,.18) 11% 12.5%),
 linear-gradient(135deg,rgba(226,88,58,.55),rgba(226,88,58,.08) 70%),var(--wall-2);box-shadow:0 10px 24px -12px var(--shadow)}
.room .sofa{left:-4%;bottom:8%;width:34%;height:22%;border-radius:40px 40px 12px 12px;background:linear-gradient(180deg,var(--sofa-1),var(--sofa-2))}
.room .lamp{left:26%;top:18%;width:160px;height:160px;border-radius:50%;background:radial-gradient(circle,var(--glow) 0%,transparent 65%)}
.room .plant{right:2%;bottom:14%;width:120px;height:240px;border-radius:60px 60px 20px 20px;background:radial-gradient(ellipse at 50% 30%,var(--leaf),transparent 70%)}
.room .table{left:40%;bottom:4%;width:26%;height:9%;border-radius:50%;background:radial-gradient(ellipse,var(--wood-2),var(--wood) 70%,transparent 72%)}
.glass{background:var(--glass);-webkit-backdrop-filter:blur(26px) saturate(150%);backdrop-filter:blur(26px) saturate(150%);border:1px solid var(--glass-edge);box-shadow:inset 0 1px 0 var(--glass-edge),0 24px 60px -20px var(--shadow)}
.card{background:var(--card);border:1px solid var(--glass-edge);border-radius:var(--r-md);box-shadow:inset 0 1px 0 var(--glass-edge);transition:transform .25s cubic-bezier(.2,.8,.2,1),background .25s}
.card.lift:hover{transform:translateY(-4px);background:var(--card-hi)}.card.solid-read{background:var(--solidcard)}
.app{position:relative;z-index:1;max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:14px;padding:18px max(16px,env(safe-area-inset-right,0px)) 110px max(16px,env(safe-area-inset-left,0px))}
.bar{display:flex;align-items:center;gap:12px;padding:7px 8px;border-radius:var(--r-pill)}
.who{display:flex;align-items:center;gap:10px;font-weight:600;font-size:13px;white-space:nowrap}
.who b{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;background:var(--solid);color:var(--solid-fg);font-size:11px;letter-spacing:.04em}
.mid{flex:1;min-width:0;display:flex;align-items:center;gap:8px;max-width:460px;margin:0 auto;padding:7px 14px;border-radius:var(--r-pill);background:var(--card);font-size:13px;color:var(--ink-2);overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.mid .orb{flex:none;width:14px;height:14px;border-radius:50%;background:radial-gradient(circle at 35% 35%,var(--orb-hi),var(--me) 55%,var(--orb-lo))}
.chip{font-size:12px;padding:6px 12px;border-radius:var(--r-pill);background:var(--card);white-space:nowrap;color:var(--ink-2)}
.stage{border-radius:var(--r-lg);padding:clamp(18px,3vw,30px);min-height:60vh}
.head{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px;margin-bottom:20px}
h1{margin:0;font-size:clamp(24px,3.4vw,32px);font-weight:600;letter-spacing:-.025em}
.sub{margin:4px 0 0;color:var(--ink-2);max-width:70ch}
.tag{font-family:var(--f-num);font-size:11px;padding:7px 12px;border-radius:var(--r-pill);background:var(--solid);color:var(--solid-fg);white-space:nowrap}
.view{display:flex;flex-direction:column;gap:14px;animation:unfrost .45s cubic-bezier(.2,.8,.2,1) both}.view[hidden]{display:none}
@keyframes unfrost{from{filter:blur(14px);opacity:.25;transform:scale(.985)}to{filter:none;opacity:1;transform:none}}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.tile{padding:16px 18px;display:flex;flex-direction:column;gap:6px;min-width:0}
.tile .lbl{font-size:12px;color:var(--ink-2);display:flex;align-items:center;gap:6px}
.tile .big{font-size:28px;font-weight:500}.tile .big small{font-size:15px;opacity:.55}
.tile.solid{background:var(--solid);color:var(--solid-fg);border-color:transparent}.tile.solid .lbl,.tile.solid .note{color:inherit;opacity:.75}
.note{font-size:12px;color:var(--ink-2)}
.pill{display:inline-flex;align-items:center;gap:4px;font-size:11px;font-weight:600;padding:2px 8px;border-radius:var(--r-pill);width:fit-content;white-space:nowrap}
.pill.good{background:var(--good-bg);color:var(--good)}.pill.bad{background:var(--bad-bg);color:var(--bad)}.pill.warn{background:var(--warn-bg);color:var(--warn)}.pill.flat{background:var(--card);color:var(--ink-2)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}
.panel-card{padding:18px 20px;min-width:0}.panel-card h2{margin:0 0 8px;font-size:15px;font-weight:600;display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.panel-card p{margin:0 0 10px;max-width:74ch}.panel-card p:last-child{margin-bottom:0}
.row-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:10px}.row-head h2{margin:0}
.legend{display:flex;gap:14px;font-size:12px;color:var(--ink-2);flex-wrap:wrap}.legend span{display:inline-flex;align-items:center;gap:6px}
.legend .sw{width:14px;height:8px;border-radius:3px;background:var(--c)}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
svg .ax{font:11px var(--f-ui);fill:var(--ink-2)}svg .num{font-family:var(--f-num)}
svg .grid{stroke:var(--ink-3);stroke-opacity:.35;stroke-width:1}svg .base{stroke:var(--ink-2);stroke-width:1.2}
svg .cell{font:10px var(--f-num);fill:var(--ink)}svg .cell.hi{fill:#fff}svg .cell.big{font-size:15px;font-weight:600}svg .cell.sm{font:10.5px var(--f-ui)}
svg [data-t]{cursor:help}svg g[data-t]:hover rect,svg rect[data-t]:hover{stroke:var(--ink);stroke-width:1.2}
.seg{display:inline-flex;gap:6px;padding:4px;border-radius:var(--r-pill);background:var(--card)}
.seg button{font:inherit;font-size:12px;border:0;background:transparent;color:var(--ink-2);padding:5px 12px;border-radius:var(--r-pill);cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--card-hi);color:var(--ink);box-shadow:0 3px 10px -5px var(--shadow)}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:500;color:var(--ink-2);font-size:12px;padding:0 10px 10px;white-space:nowrap}
td{padding:9px 10px;border-top:1px solid var(--glass-edge);vertical-align:top}tbody tr:hover td{background:var(--card)}
td.n,th.n{text-align:right;white-space:nowrap}.scroll{overflow-x:auto}.scroll table.wide{min-width:860px}
code{white-space:nowrap;font-family:var(--f-num);font-size:12px;background:var(--card);padding:1px 6px;border-radius:6px}
.formula{font-family:var(--f-num);font-size:12px;background:var(--card);padding:10px 12px;border-radius:12px;overflow-x:auto;white-space:pre;margin:6px 0 10px}
.hint{font-size:11.5px;color:var(--ink-3);margin-top:10px}
.i{flex:none;display:inline-grid;place-items:center;width:15px;height:15px;border-radius:50%;font-size:10px;font-weight:700;line-height:1;border:1px solid currentColor;opacity:.7;cursor:help}
.tip{position:fixed;z-index:30;left:0;top:0;max-width:min(320px,calc(100vw - 24px));padding:10px 13px;border-radius:14px;background:var(--solid);color:var(--solid-fg);font-size:12.5px;line-height:1.5;box-shadow:0 14px 34px -10px var(--shadow);pointer-events:none;opacity:0;transform:translateY(4px);transition:opacity .15s,transform .15s}
.tip.on{opacity:1;transform:none}
.dock{position:fixed;z-index:5;left:50%;transform:translateX(-50%);bottom:calc(16px + env(safe-area-inset-bottom,0px));display:flex;gap:4px;padding:6px;border-radius:var(--r-pill);max-width:calc(100vw - 24px);overflow-x:auto}
.dock button{font:inherit;font-size:13px;font-weight:500;color:var(--ink-2);background:transparent;border:0;padding:9px 15px;border-radius:var(--r-pill);cursor:pointer;white-space:nowrap}
.dock button:hover{color:var(--ink)}.dock button[aria-current="page"]{background:var(--card-hi);color:var(--ink);box-shadow:0 4px 14px -6px var(--shadow)}
button:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--me);outline-offset:2px}
@media (prefers-reduced-motion:reduce){.view{animation:none}.card,.tip{transition:none}}
@media (max-width:860px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}.bar .chip{display:none}}
@media (max-width:520px){.who span{display:none}.tile .big{font-size:22px}.dock button{padding:9px 10px;font-size:12.5px}}
"""

JS = """
const tip=document.getElementById('tip');
function showTip(el){const t=el.getAttribute('data-t');if(!t)return hideTip();tip.textContent=t;tip.classList.add('on');
const r=el.getBoundingClientRect(),b=tip.getBoundingClientRect(),pad=12;
let left=Math.max(pad,Math.min(r.left+r.width/2-b.width/2,innerWidth-b.width-pad));let top=r.top-b.height-10;
if(top<pad)top=Math.min(r.bottom+10,innerHeight-b.height-pad);tip.style.left=left+'px';tip.style.top=Math.max(pad,top)+'px'}
function hideTip(){tip.classList.remove('on')}
document.addEventListener('pointerover',e=>{const el=e.target.closest('[data-t]');el?showTip(el):hideTip()});
document.addEventListener('focusin',e=>{const el=e.target.closest('[data-t]');if(el)showTip(el)});
document.addEventListener('focusout',hideTip);document.addEventListener('keydown',e=>{if(e.key==='Escape')hideTip()});
addEventListener('scroll',hideTip,{passive:true});
document.querySelectorAll('.seg').forEach(seg=>seg.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
seg.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b?'true':'false'));
document.querySelectorAll('[data-pane="'+seg.dataset.group+'"]').forEach(p=>p.hidden=p.dataset.key!==b.dataset.key)}));
const views=[...document.querySelectorAll('.view')].map(v=>v.id.slice(2));
function show(name,keep){if(!views.includes(name))name=views[0];hideTip();
document.querySelectorAll('.view').forEach(v=>v.hidden=v.id!=='v-'+name);
document.querySelectorAll('.dock button').forEach(b=>b.dataset.view===name?b.setAttribute('aria-current','page'):b.removeAttribute('aria-current'));
if(!keep){try{history.replaceState(null,'','#'+name)}catch(_){}scrollTo({top:0})}}
document.querySelectorAll('.dock button').forEach(b=>b.addEventListener('click',()=>show(b.dataset.view)));
addEventListener('hashchange',()=>show(location.hash.slice(1),true));show(location.hash.slice(1),true);
"""


def _tile(label: str, big: str, note: str = "", pill: str = "", solid: bool = False, tip: str = "") -> str:
    info = f' <span class="i"{_tip(tip)}>?</span>' if tip else ""
    cls = "card lift tile solid" if solid else "card lift tile"
    return f'<div class="{cls}"><span class="lbl">{esc(label)}{info}</span><span class="big num">{big}</span>{pill}{f"<span class=note>{esc(note)}</span>" if note else ""}</div>'


def _pill(text: str, kind: str) -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'


def _table(headers: list, rows: list, num_cols: set, wide: bool = False) -> str:
    th = "".join(f'<th class="{"n" if i in num_cols else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"n num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    return f'<div class="scroll"><table{" class=wide" if wide else ""}><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def build_report(a: Analysis, title: str = "Customer retention report", source: str = "orders.csv", truth: dict | None = None) -> str:
    s, rep = a.summary, a.tx.report
    st = a.settings
    n = len(s.ids)
    total_rev = float(s.revenue.sum())
    repeat_share = float((s.x > 0).mean())
    period_word = "month" if st.period == "month" else "week"
    start_iso = str(np.datetime64(int(s.first_day.min()), "D"))
    end_iso = str(np.datetime64(int(s.end_day - 1), "D"))
    val = a.validation
    pm, pn = val["purchases"]["model"], val["purchases"]["naive"]
    clv = a.predictions.get("clv")
    palive = a.predictions["p_alive"]
    nrr = a.nrr.get("nrr")

    # ----- overview
    tiles = "".join(
        [
            _tile("Customers", fnum(n), f"{start_iso} to {end_iso}", solid=True),
            _tile("Came back at least once", pct(repeat_share), f"{fnum((s.x > 0).sum())} repeat customers",
                  tip="Share of customers with two or more purchase days."),
            _tile("Net revenue retention", pct(nrr), f"{a.nrr.get('window_days')}-day windows",
                  _pill(f"GRR {pct(a.nrr.get('grr'))}", "flat"),
                  tip="Revenue this window from customers who bought in the previous window, divided by what they spent then. GRR caps each customer at last window, so it ignores growth."),
            _tile("Expected revenue, next 12 months", fnum(float(clv.sum())) if clv is not None else "n/a", "discounted, existing customers only",
                  tip="Sum of every customer's 12-month CLV from BG/NBD purchases times Gamma-Gamma spend, discounted at the annual rate in the settings."),
        ]
    )
    err_pill = _pill(f"naive {pn['aggregate_pct_error']:+.1f}%", "bad" if abs(pn["aggregate_pct_error"]) > abs(pm["aggregate_pct_error"]) else "good")
    tiles2 = "".join(
        [
            _tile("Holdout error, total purchases", f"{pm['aggregate_pct_error']:+.1f}%", f"{val['holdout'][0]} to {val['holdout'][1]}", err_pill,
                  tip="Model fit on data before the holdout, then asked how many purchases those customers would make in it. Naive baseline: each customer repeats at their past rate."),
            _tile("Customers probably still active", pct(float((palive >= 0.5).mean())), "P(alive) at least 50%",
                  tip="BG/NBD probability that the customer has not quietly left. One-time buyers always get 1, a known quirk of the model."),
            _tile("Churn-risk worklist", fnum(len(a.churn)), "valuable and probably gone", tip="Top 20% by historical revenue with P(alive) under the threshold."),
            _tile("Refunds netted", fnum(rep.refund_rows), f"{fnum(rep.duplicates_dropped)} duplicate rows dropped",
                  tip="Refunds are netted against the customer's latest purchase on or before the refund date."),
        ]
    )
    coh = a.cohorts
    heat_logo = svg_heatmap(coh.logo_retention, coh.sizes, coh.labels, "active", st.period)
    heat_rev = svg_heatmap(coh.revenue_retention, coh.sizes, coh.labels, "of first-period revenue", st.period, cap=1.0)
    calib = svg_calibration(val["by_frequency"])
    calib_legend = ('<div class="legend"><span><i class="sw" style="--c:var(--ink)"></i>Actual</span>'
                    '<span><i class="sw" style="--c:var(--me)"></i>BG/NBD</span><span><i class="sw" style="--c:var(--warn)"></i>Naive</span></div>')
    clv_hist = svg_histogram(clv) if clv is not None else "<p>Spend model not fitted.</p>"
    overview = f"""
<div class="head"><div><h1>{esc(title)}</h1><p class="sub">Who comes back, what customers are worth and who is slipping away.
{fnum(n)} customers, {fnum(len(a.tx.day))} purchase days, net revenue {fnum(total_rev, 2)}.</p></div><span class="tag">{esc(source)}</span></div>
<div class="tiles">{tiles}</div><div class="tiles">{tiles2}</div>
<section class="card panel-card"><div class="row-head"><h2>Logo retention by {period_word} cohort</h2></div>{heat_logo}
<p class="hint">Each row is a {period_word} of first purchases; n is its size. Cells: percent of that cohort buying again 1, 2, 3 {period_word}s later. Darker = higher.</p></section>
<div class="grid2">
<section class="card panel-card"><div class="row-head"><h2>Holdout check</h2>{calib_legend}</div>{calib}
<p class="hint">Mean purchases in the holdout, grouped by repeat purchases before it.</p></section>
<section class="card panel-card"><h2>12-month CLV distribution</h2>{clv_hist}</section>
</div>"""

    # ----- cohorts
    nrr_rows = [
        ["Window", f"{a.nrr.get('window_days')} days"],
        ["Base customers (bought in prior window)", fnum(a.nrr.get("base_customers"))],
        ["Their prior-window revenue", fnum(a.nrr.get("base_revenue"), 2)],
        ["Their current-window revenue", fnum(a.nrr.get("base_revenue_now"), 2)],
        ["NRR", pct(a.nrr.get("nrr"), 1)],
        ["GRR", pct(a.nrr.get("grr"), 1)],
    ]
    cohorts_view = f"""
<div class="head"><div><h1>Cohorts</h1><p class="sub">Customers grouped by the {period_word} of their first purchase, followed forward.
Logo retention counts people; revenue retention compares spend with the cohort's first {period_word}.</p></div>
{"<span class=tag>last " + period_word + " is partial</span>" if coh.last_period_partial else ""}</div>
<section class="card panel-card"><div class="row-head"><h2>Retention matrix</h2>
<div class="seg" data-group="heat"><button type="button" data-key="logo" aria-pressed="true">Logo retention</button><button type="button" data-key="rev" aria-pressed="false">Revenue retention</button></div></div>
<div data-pane="heat" data-key="logo">{heat_logo}</div><div data-pane="heat" data-key="rev" hidden>{heat_rev}</div>
<p class="hint">Column n is cohort size. Columns 1, 2, 3 are {period_word}s since acquisition. Revenue retention above 100% means the cohort spent more than in its first {period_word}. The newest cohorts have the fewest observed {period_word}s.</p></section>
<div class="grid2"><section class="card panel-card solid-read"><h2>Net revenue retention</h2>{_table(["Measure", "Value"], [[esc(k), v] for k, v in nrr_rows], {1})}
{f'<p class="hint">{esc(a.nrr["note"])}</p>' if a.nrr.get("note") else ""}</section>
<section class="card panel-card"><h2>How to read it</h2><p>NRR above 100% means returning customers spent more this window than last, enough to cover the ones who left. GRR can never exceed 100%; the gap between the two is growth from customers who stayed.</p>
<p>In a shop without subscriptions there is no cancel date, so both windows use purchase dates only.</p></section></div>"""

    # ----- survival
    surv_svg, surv_leg = svg_survival(a.survival)
    srows = []
    for g, km in a.survival.items():
        med = km.median()
        srows.append([esc(g), fnum(km.n), pct(km.at(90), 1), pct(km.at(180), 1), pct(km.at(365), 1), "not reached" if med is None else f"{med:.0f} days"])
    survival_view = f"""
<div class="head"><div><h1>Survival</h1><p class="sub">Kaplan-Meier curves of active customer life, with 95% Greenwood bands (log-log).
A customer counts as lapsed after {st.inactivity_days} days without a purchase; anyone more recent is censored.</p></div></div>
<section class="card panel-card"><div class="row-head"><h2>Share of customers still active, by days since first purchase</h2><div class="legend">{surv_leg}</div></div>{surv_svg}
<p class="hint">The early drop is one-time buyers: their active life ends on day 0. Shaded bands are 95% confidence intervals.</p></section>
<section class="card panel-card solid-read"><h2>Survival at fixed points</h2>{_table(["Group", "Customers", "90 days", "180 days", "365 days", "Median"], srows, {1, 2, 3, 4, 5})}</section>
<section class="card panel-card"><h2>Method</h2><div class="formula">S(t) = product over event times t_i &lt;= t of (1 - d_i / n_i)
Var[S(t)] = S(t)^2 * sum over t_i &lt;= t of d_i / (n_i (n_i - d_i))      (Greenwood)</div>
<p>d_i is the number lapsing at time t_i and n_i the number still at risk just before it. The band uses the log(-log S) transform so it stays between 0 and 1.</p></section>"""

    # ----- RFM
    r = a.rfm
    seg_rows = []
    for row in r.segment_summary():
        seg_rows.append([esc(row["segment"]), f"<code>{esc(row['rule'])}</code>", fnum(row["customers"]), pct(row["share"], 1), fnum(row["revenue"], 0),
                         fnum(row["mean_recency_days"]), fnum(row["mean_frequency"], 1)])
    rfm_view = f"""
<div class="head"><div><h1>RFM segments</h1><p class="sub">Recency, frequency and monetary value scored 1 to 5 by quintile. Tied values always share a score.
Segments come from the first matching rule below, where FM is the mean of the F and M scores.</p></div></div>
<div class="grid2"><section class="card panel-card"><h2>Customers by recency and frequency score</h2>{svg_rfm_grid(r.R, r.F, r.monetary, r.segment)}</section>
<section class="card panel-card solid-read"><h2>Segment rules, in order</h2>{_table(["Segment", "Rule", "Customers", "Share", "Revenue", "Mean days since", "Mean purchases"], seg_rows, {2, 3, 4, 5, 6})}
<p class="hint">Frequency is the number of purchase days, so many one-time buyers tie at F = 1. The rule list is exhaustive: every R, F, M combination gets exactly one segment.</p></section></div>"""

    # ----- models
    bgp, bgse = a.bg.params.as_dict(), a.bg.se
    truth_p = (truth or {}).get("params", {})

    def prow(name, val_, se_, tkey=None):
        cells = [f"<code>{name}</code>", fnum(val_, 4), fnum(se_, 4) if se_ is not None else "n/a"]
        if truth_p:
            cells.append(fnum(truth_p.get(tkey or name), 4))
        return cells

    hdr = ["Parameter", "Estimate", "Std. error"] + (["True value"] if truth_p else [])
    bg_rows = [prow(k, bgp[k], bgse.get(k)) for k in ("r", "alpha", "a", "b")]
    gg_html = "<p>Gamma-Gamma was not fitted (too few repeat customers).</p>"
    indep_html = ""
    if a.gg is not None:
        ggp, ggse = a.gg.params.as_dict(), a.gg.se
        gg_rows = [prow(k, ggp[k], ggse.get(k)) for k in ("p", "q", "gamma")]
        gg_html = _table(hdr, gg_rows, {1, 2, 3}) + f'<p class="hint">Implied mean spend per purchase: {fnum(a.gg.params.population_mean_spend, 2)}.</p>'
        ind = a.gg.independence
        kind = "good" if ind["verdict"].startswith("ok") else ("warn" if ind["verdict"].startswith("caution") else "bad")
        indep_html = (f'<p>{_pill(ind["verdict"], kind)}</p><p>Among {fnum(ind["n"])} repeat customers, the correlation between number of purchases and mean spend is '
                      f'<b class="num">{ind["pearson"]:+.3f}</b> (Pearson) and <b class="num">{ind["spearman"]:+.3f}</b> (Spearman). '
                      "Gamma-Gamma assumes zero. A clear correlation means frequent buyers spend differently, and the CLV numbers inherit that bias.</p>")
    xc = a.crosscheck or {}
    xc_rows = [[esc(lib), esc(v.get("status", ""))] for lib, v in xc.items()]
    rv = val.get("revenue", {})
    vrows = [
        ["Purchases: total predicted vs actual", f"{fnum(pm['total_predicted'], 0)} / {fnum(pm['total_actual'], 0)}", f"{fnum(pn['total_predicted'], 0)} / {fnum(pn['total_actual'], 0)}"],
        ["Purchases: aggregate error", f"{pm['aggregate_pct_error']:+.1f}%", f"{pn['aggregate_pct_error']:+.1f}%"],
        ["Purchases: MAE per customer", fnum(pm["mae_per_customer"], 3), fnum(pn["mae_per_customer"], 3)],
        ["Purchases: mean error across frequency buckets", fnum(val["bucket_mae"]["model"], 3), fnum(val["bucket_mae"]["naive"], 3)],
    ]
    if "model" in rv:
        vrows.append(["Revenue: aggregate error", f"{rv['model']['aggregate_pct_error']:+.1f}%", f"{rv['naive']['aggregate_pct_error']:+.1f}%"])
    models_view = f"""
<div class="head"><div><h1>Models</h1><p class="sub">BG/NBD for how often customers buy and whether they are still around; Gamma-Gamma for how much they spend.
Fitted by maximum likelihood with a hand-written Nelder-Mead search. Time unit: {st.unit_days:g} days.</p></div><span class="tag">fit on data to {end_iso}</span></div>
<div class="grid2">
<section class="card panel-card solid-read"><h2>BG/NBD (Fader, Hardie and Lee 2005)</h2>{_table(hdr, bg_rows, {1, 2, 3})}
<p class="hint">Mean purchase rate while active: {a.bg.params.mean_rate:.3f} per {st.unit_days:g} days. Mean chance of leaving after a purchase: {a.bg.params.mean_dropout:.1%}.</p></section>
<section class="card panel-card solid-read"><h2>Gamma-Gamma spend</h2>{gg_html}</section>
</div>
<div class="grid2">
<section class="card panel-card"><div class="row-head"><h2>Calibration vs holdout</h2>{calib_legend}</div>{calib}
<p class="hint">Fit on data before {esc(val['holdout'][0])}, then predicted the next {val['holdout_days']} days for the {fnum(val['n_customers'])} customers known by then.</p></section>
<section class="card panel-card solid-read"><h2>Holdout scorecard</h2>{_table(["Measure", "BG/NBD", "Naive"], vrows, {1, 2})}
<p class="hint">Naive baseline: each customer keeps repeating at their past rate (repeat purchases / weeks since first purchase) and spends their past average.</p></section>
</div>
<div class="grid2">
<section class="card panel-card"><h2>Spend independence check</h2>{indep_html}</section>
<section class="card panel-card solid-read"><h2>Cross-check against other libraries</h2>{_table(["Library", "Status"], xc_rows, set())}</section>
</div>"""

    # ----- CLV
    if clv is not None:
        q = np.quantile(clv, [0.5, 0.9, 0.99])
        top10 = float(np.sort(clv)[::-1][: max(1, n // 10)].sum() / clv.sum()) if clv.sum() > 0 else float("nan")
        clv_tiles = "".join([
            _tile("Median 12-month CLV", fnum(q[0], 0), solid=True),
            _tile("90th percentile", fnum(q[1], 0)),
            _tile("99th percentile", fnum(q[2], 0)),
            _tile("Share held by top 10%", pct(top10), tip="Share of total expected 12-month value that comes from the top tenth of customers."),
        ])
        clv_view = f"""
<div class="head"><div><h1>Customer lifetime value</h1><p class="sub">Expected purchases over the next {st.horizon_months} months times expected spend per purchase,
discounted at {st.annual_discount:.0%} a year{f", margin {st.margin:.0%}" if st.margin != 1 else ""}.</p></div></div>
<div class="tiles">{clv_tiles}</div>
<section class="card panel-card"><h2>Distribution</h2>{svg_histogram(clv)}</section>
<section class="card panel-card"><h2>Formula</h2><div class="formula">CLV = margin * E[spend | x, m] * sum over k = 1..{st.horizon_months} of (E[Y(k months)] - E[Y(k-1 months)]) / (1 + d)^k
E[spend | x, m] = (gamma + m x) p / (p x + q - 1)        d = (1 + annual rate)^(1/12) - 1</div>
<p>The spend term is a weighted blend of the customer's own average and the population average; more purchases put more weight on their own.</p></section>"""
    else:
        clv_view = '<div class="head"><div><h1>Customer lifetime value</h1><p class="sub">Not available: the spend model could not be fitted.</p></div></div>'

    # ----- churn
    crows = [[esc(c["customer_id"]), fnum(c["purchases"]), fnum(c["revenue"], 2), esc(c["last_purchase"]), pct(c["p_alive"]), fnum(c["value_at_risk"], 2), esc(c["why"])]
             for c in a.churn]
    churn_view = f"""
<div class="head"><div><h1>Churn-risk worklist</h1><p class="sub">Customers in the top 20% by historical revenue whose chance of still being active is under {st.max_p_alive:.0%}.
Sorted by value at risk (revenue times the chance they are gone). One-time buyers never appear: the model assumes nobody leaves before a second purchase.</p></div><span class="tag">{len(a.churn)} customers</span></div>
<section class="card panel-card solid-read">{_table(["Customer", "Purchases", "Revenue", "Last purchase", "P(alive)", "Value at risk", "Why"], crows, {1, 2, 4, 5}, wide=True) if crows else "<p>No customers meet the rule.</p>"}</section>"""

    views = [("overview", "Overview", overview), ("cohorts", "Cohorts", cohorts_view), ("survival", "Survival", survival_view),
             ("rfm", "RFM", rfm_view), ("models", "Models", models_view), ("clv", "CLV", clv_view), ("churn", "Churn risk", churn_view)]
    body_views = "".join(f'<div class="view" id="v-{k}"{"" if i == 0 else " hidden"}>{v}</div>' for i, (k, _, v) in enumerate(views))
    dock = "".join(f'<button type="button" data-view="{k}"{" aria-current=page" if i == 0 else ""}>{lab}</button>' for i, (k, lab, _) in enumerate(views))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cohort Lab Report</title><style>{CSS}</style></head>
<body>
<div class="room" aria-hidden="true"><i class="panel"></i><i class="shelf"></i><i class="window"></i><i class="ledger"></i><i class="lamp"></i><i class="sofa"></i><i class="plant"></i><i class="table"></i></div>
<div class="app">
<header class="bar glass"><div class="who"><b>CL</b><span>cohort-lab</span></div>
<div class="mid"><span class="orb" aria-hidden="true"></span>Retention, survival, RFM and CLV from one orders file</div>
<span class="chip">{esc(start_iso)} to {esc(end_iso)}</span></header>
<main class="stage glass">{body_views}</main>
</div>
<nav class="dock glass" aria-label="Views">{dock}</nav>
<div class="tip" id="tip" role="tooltip"></div>
<script>{JS}</script>
</body></html>
"""


def write_report(a: Analysis, path: str | Path, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(a, **kw), encoding="utf-8")
    return path


__all__ = ["SEGMENT_NAMES", "SEGMENT_RULES", "build_report", "write_report"]
