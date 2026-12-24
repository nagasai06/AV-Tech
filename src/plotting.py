"""
Zero-dependency publication-grade SVG chart generator for V2X/SPaT spoofing
resilience benchmarks. Produces crisp vector graphics that render natively
inside GitHub README.md and academic reports.
"""
from typing import Dict, List, Tuple
from xml.sax.saxutils import escape

NAVY = "#18344B"
RED = "#C5221F"
GREEN = "#137333"
AMBER = "#D97706"
BLUE = "#1D4ED8"
SLATE = "#475569"
GRID = "#E2E8F0"
OCC_SHADE = "#FEF3C7"


def _svg_wrap(width: int, height: int, inner: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#FFFFFF;font-family:Calibri,Arial,sans-serif;">\n'
        f'{inner}\n</svg>\n'
    )


def plot_attack_trajectory(
    trace: Dict[str, List[float]],
    occ_start: float,
    occ_end: float,
    cusum_thresh: float,
    out_path: str,
) -> None:
    """
    2-panel figure showing:
      Top: True vs. Spoofed SPaT vs. Resilient Kalman Estimate (Remaining Time)
      Bottom: CUSUM Anomaly Statistic + Alarm Trigger during Visual Occlusion
    """
    w, h = 860, 500
    ml, mr = 72, 28
    pw = w - ml - mr
    t_vals = trace["t"]
    t_max = max(t_vals) if t_vals else 30.0

    def tx(t):
        return ml + (t / t_max) * pw

    parts = [
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="{NAVY}">'
        'False-Green V2X SPaT Spoofing Under Visual Occlusion: Physics-Informed Detection Trace</text>'
    ]

    # --- Panel 1 (Top): Remaining Time & Phase Estimate ---
    p1_top, p1_h = 48, 185
    y1_max = 30.0

    def ty1(v):
        return p1_top + p1_h - (max(0.0, min(y1_max, v)) / y1_max) * p1_h

    # Occlusion shading
    ox1, ox2 = tx(occ_start), tx(occ_end)
    parts.append(f'<rect x="{ox1:.1f}" y="{p1_top}" width="{ox2-ox1:.1f}" height="{p1_h}" fill="{OCC_SHADE}" opacity="0.85"/>')
    parts.append(f'<text x="{(ox1+ox2)/2:.1f}" y="{p1_top+16}" text-anchor="middle" font-size="11" font-weight="bold" fill="#92400E">Visual Occlusion Window</text>')

    # Gridlines
    for yv in (0, 10, 20, 30):
        yy = ty1(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{SLATE}">{yv}s</text>')

    parts.append(f'<rect x="{ml}" y="{p1_top}" width="{pw}" height="{p1_h}" fill="none" stroke="{SLATE}" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{p1_top+p1_h/2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="{NAVY}" transform="rotate(-90 18 {p1_top+p1_h/2:.1f})">Remaining Phase Time (s)</text>')

    def polyline(xs, ys, color, width=2.2, dash=None):
        pts = " ".join(f"{tx(x):.1f},{ty1(y):.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{da} points="{pts}"/>'

    parts.append(polyline(t_vals, trace["true_rem"], NAVY, width=2.4))
    parts.append(polyline(t_vals, trace["spat_rem"], RED, width=1.8, dash="5,4"))
    parts.append(polyline(t_vals, trace["est_rem"], GREEN, width=2.3))

    # Legend Panel 1
    lx, ly = ml + 12, p1_top + 14
    legend_items = [
        (NAVY, "True Signal Remaining Time", None),
        (RED, "Received V2X SPaT (Spoofed during Occlusion)", "5,4"),
        (GREEN, "Proposed Resilient Bayesian-Kalman Estimate", None),
    ]
    for i, (col, lbl, dash) in enumerate(legend_items):
        yy = ly + i * 17
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{yy}" x2="{lx+22}" y2="{yy}" stroke="{col}" stroke-width="2.4"{da}/>')
        parts.append(f'<text x="{lx+28}" y="{yy+4}" font-size="11" fill="{NAVY}">{escape(lbl)}</text>')

    # --- Panel 2 (Bottom): CUSUM Statistic & Alarm ---
    p2_top, p2_h = 278, 175
    c_max = max(max(trace["cusum"]), cusum_thresh * 2.2, 12.0)

    def ty2(v):
        return p2_top + p2_h - (max(0.0, min(c_max, v)) / c_max) * p2_h

    parts.append(f'<rect x="{ox1:.1f}" y="{p2_top}" width="{ox2-ox1:.1f}" height="{p2_h}" fill="{OCC_SHADE}" opacity="0.85"/>')
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = c_max * frac
        yy = ty2(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{SLATE}">{yv:.0f}</text>')

    parts.append(f'<rect x="{ml}" y="{p2_top}" width="{pw}" height="{p2_h}" fill="none" stroke="{SLATE}" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{p2_top+p2_h/2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="{NAVY}" transform="rotate(-90 18 {p2_top+p2_h/2:.1f})">CUSUM Statistic</text>')

    # Alarm threshold line
    ty_th = ty2(cusum_thresh)
    parts.append(f'<line x1="{ml}" y1="{ty_th:.1f}" x2="{ml+pw}" y2="{ty_th:.1f}" stroke="{RED}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{ml+pw-6}" y="{ty_th-5:.1f}" text-anchor="end" font-size="11" font-weight="bold" fill="{RED}">Alarm Threshold h = {cusum_thresh:.1f}</text>')

    # CUSUM curve
    pts2 = " ".join(f"{tx(x):.1f},{ty2(y):.1f}" for x, y in zip(t_vals, trace["cusum"]))
    parts.append(f'<polyline fill="none" stroke="{BLUE}" stroke-width="2.4" points="{pts2}"/>')

    # Mark detection point
    det_idx = next((i for i, a in enumerate(trace["alarm"]) if a), None)
    if det_idx is not None:
        dx, dy = tx(t_vals[det_idx]), ty2(trace["cusum"][det_idx])
        parts.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="5.5" fill="{RED}" stroke="#FFFFFF" stroke-width="1.5"/>')
        parts.append(f'<text x="{dx+10:.1f}" y="{max(p2_top+18, dy-6):.1f}" font-size="11" font-weight="bold" fill="{RED}">Spoofing Detected (t = {t_vals[det_idx]:.1f}s)</text>')

    # X axis labels
    for xv in range(0, int(t_max) + 1, 4):
        xx = tx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{p2_top+p2_h}" x2="{xx:.1f}" y2="{p2_top+p2_h+5}" stroke="{SLATE}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{p2_top+p2_h+19}" text-anchor="middle" font-size="11" fill="{SLATE}">{xv}s</text>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-8}" text-anchor="middle" font-size="12" font-weight="bold" fill="{NAVY}">Simulation Time (seconds)</text>')

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_svg_wrap(w, h, "\n".join(parts)))


def plot_benchmark_bars(summary_rows: List[Dict], out_path: str) -> None:
    """
    Grouped bar chart comparing Unprotected V2X Red-Light Violation Rate vs.
    Proposed Resilient Detector Red-Light Violation Rate & Detection Rate.
    """
    attacks = [r for r in summary_rows if r["attack"] != "benign"]
    labels_map = {
        "false_green_occlusion": "False-Green\n(Occlusion)",
        "countdown_drift": "Countdown\nDrift",
        "replay_attack": "SPaT Replay\nAttack",
        "intermittent_stealthy": "Intermittent\nStealthy",
    }

    w, h = 860, 400
    ml, mr, mt, mb = 72, 28, 66, 68
    pw, ph = w - ml - mr, h - mt - mb

    parts = [
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="{NAVY}">'
        'Safety &amp; Detection Performance Across Adversarial V2X/SPaT Attack Scenarios (200 Trials Each)</text>'
    ]

    # Legend
    legend = [
        (RED, "Unprotected V2X Red-Light Violation (%)"),
        (GREEN, "Proposed Resilient Red-Light Violation (%)"),
        (BLUE, "Proposed Spoofing Detection Rate (%)"),
    ]
    lx = ml
    for col, lbl in legend:
        parts.append(f'<rect x="{lx}" y="40" width="13" height="13" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{lx+18}" y="51" font-size="11.5" fill="{NAVY}">{escape(lbl)}</text>')
        lx += 265

    def ty(pct):
        return mt + ph - (pct / 100.0) * ph

    for yv in (0, 25, 50, 75, 100):
        yy = ty(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{SLATE}">{yv}%</text>')

    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="{SLATE}" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="{NAVY}" transform="rotate(-90 18 {mt+ph/2:.1f})">Percentage (%)</text>')

    group_w = pw / len(attacks)
    bar_w = min(44.0, (group_w - 40.0) / 3.0)

    for idx, row in enumerate(attacks):
        cx = ml + (idx + 0.5) * group_w
        vals = [
            (row["base_rlv_pct"], RED),
            (row["res_rlv_pct"], GREEN),
            (row["tpr_pct"], BLUE),
        ]
        start_x = cx - 1.5 * bar_w - 4
        for j, (v, col) in enumerate(vals):
            bx = start_x + j * (bar_w + 4)
            by = ty(v)
            bh = (mt + ph) - by
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 1.5):.1f}" fill="{col}" rx="2"/>')
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="{col}">{v:.1f}%</text>')

        lbl_lines = labels_map.get(row["attack"], row["attack"]).split("\n")
        for li, line in enumerate(lbl_lines):
            parts.append(f'<text x="{cx:.1f}" y="{mt+ph+19+li*15}" text-anchor="middle" font-size="11.5" font-weight="bold" fill="{NAVY}">{escape(line)}</text>')

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_svg_wrap(w, h, "\n".join(parts)))


def plot_occlusion_sensitivity(sweep_rows: List[Tuple[float, float, float, float]], out_path: str) -> None:
    """
    Line plot showing how occlusion duration (4s to 14s) impacts Unprotected vs.
    Proposed Red-Light Violation Rate and Detection Rate under False-Green spoofing.
    """
    w, h = 820, 360
    ml, mr, mt, mb = 72, 28, 58, 54
    pw, ph = w - ml - mr, h - mt - mb

    durs = [r[0] for r in sweep_rows]
    d_min, d_max = min(durs), max(durs)

    def tx(d):
        return ml + ((d - d_min) / max(d_max - d_min, 1.0)) * pw

    def ty(pct):
        return mt + ph - (pct / 100.0) * ph

    parts = [
        f'<text x="{w/2}" y="26" text-anchor="middle" font-size="15.5" font-weight="bold" fill="{NAVY}">'
        'Sensitivity to Visual Occlusion Duration (False-Green SPaT Spoofing, 150 Trials/Point)</text>'
    ]

    for yv in (0, 25, 50, 75, 100):
        yy = ty(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{SLATE}">{yv}%</text>')

    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="{SLATE}" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="{NAVY}" transform="rotate(-90 18 {mt+ph/2:.1f})">Percentage (%)</text>')

    series = [
        ([r[1] for r in sweep_rows], RED, "Unprotected Red-Light Violation (%)"),
        ([r[2] for r in sweep_rows], GREEN, "Proposed Resilient Red-Light Violation (%)"),
        ([r[3] for r in sweep_rows], BLUE, "Proposed Spoofing Detection Rate (%)"),
    ]
    lx = ml + 12
    for ys, col, lbl in series:
        pts = " ".join(f"{tx(d):.1f},{ty(y):.1f}" for d, y in zip(durs, ys))
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{pts}"/>')
        for d, y in zip(durs, ys):
            parts.append(f'<circle cx="{tx(d):.1f}" cy="{ty(y):.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<line x1="{lx}" y1="42" x2="{lx+20}" y2="42" stroke="{col}" stroke-width="2.8"/>')
        parts.append(f'<text x="{lx+26}" y="46" font-size="11" fill="{NAVY}">{escape(lbl)}</text>')
        lx += 245

    for d in durs:
        xx = tx(d)
        parts.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="11" fill="{SLATE}">{d:.0f}s</text>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-12}" text-anchor="middle" font-size="12" font-weight="bold" fill="{NAVY}">Visual Occlusion Duration (seconds)</text>')

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_svg_wrap(w, h, "\n".join(parts)))
