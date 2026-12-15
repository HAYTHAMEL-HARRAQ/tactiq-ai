"""Pitch figures for the PDF (matplotlib, PNG). The dashboard draws the same data in the browser.

Pitch coordinates are metres, x along the length (team 0 attacks right), y from the far
touchline down; the figures put y = 0 at the top, as the camera sees it.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

L, W = 105.0, 68.0
GRASS = "#f4f6f3"
LINE = "#9aa39a"
INK = "#1f2933"
TEAM = ("#2563eb", "#dc2626")  # used when kit colours are missing or too pale to read


def team_colours(m: dict) -> tuple[str, str]:
    """Kit colours when they read on white, otherwise the defaults."""
    out = []
    for t in ("0", "1"):
        kit = (m.get("teams", {}).get(t) or {}).get("kit")
        if kit and _readable(kit):
            out.append(kit)
        else:
            out.append(TEAM[int(t)])
    if out[0] == out[1]:
        return TEAM
    return tuple(out)


def _readable(hex_: str) -> bool:
    try:
        r, g, b = (int(hex_[i : i + 2], 16) / 255 for i in (1, 3, 5))
    except ValueError:
        return False
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return lum < 0.6


def pitch(ax, title: str | None = None):
    ax.add_patch(Rectangle((0, 0), L, W, facecolor=GRASS, edgecolor=LINE, lw=1, zorder=0))
    kw = {"fill": False, "edgecolor": LINE, "lw": 1, "zorder": 1.6}
    ax.plot([L / 2, L / 2], [0, W], color=LINE, lw=1, zorder=1.6)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, **kw))
    for x0, sign in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((x0 if sign > 0 else L - 16.5, W / 2 - 20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((x0 if sign > 0 else L - 5.5, W / 2 - 9.16), 5.5, 18.32, **kw))
        ax.add_patch(
            Arc((x0 + sign * 11, W / 2), 18.3, 18.3, theta1=-53 if sign > 0 else 127, theta2=53 if sign > 0 else 233, **kw)
        )
    ax.set_xlim(-2, L + 2)
    ax.set_ylim(W + 2, -2)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    return ax


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def heatmaps(m: dict) -> bytes:
    cols = team_colours(m)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, t in enumerate(("0", "1")):
        ax = pitch(axes[i], f"{m['teams'][t]['name']}: where the players were")
        h = np.asarray(m["heatmaps"][t], float)
        if h.size:
            from matplotlib.colors import LinearSegmentedColormap

            cmap = LinearSegmentedColormap.from_list("t", ["#ffffff00", cols[i]])
            vmax = float(np.percentile(h[h > 0], 90)) if (h > 0).any() else 1.0  # the keeper's box would swamp the rest
            ax.imshow(h, extent=(0, L, W, 0), cmap=cmap, vmin=0, vmax=vmax, alpha=0.85, interpolation="bilinear", zorder=1)
    return _png(fig)


def networks(m: dict) -> bytes:
    cols = team_colours(m)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, t in enumerate(("0", "1")):
        net = m["match"].get("networks", {}).get(t, {})
        ax = pitch(axes[i], f"{m['teams'][t]['name']}: passing network ({net.get('passes', 0)} passes)")
        nodes = {n["id"]: n for n in net.get("nodes", [])}
        top = max([e["passes"] for e in net.get("edges", [])] or [1])
        for e in net.get("edges", []):
            a, b = nodes.get(e["a"]), nodes.get(e["b"])
            if a and b:
                ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color=cols[i], lw=0.6 + 4 * e["passes"] / top,
                        alpha=0.35 + 0.5 * e["passes"] / top, zorder=2)
        for n in nodes.values():
            s = 40 + 25 * n["touches"]
            ax.scatter(n["x"], n["y"], s=s, color=cols[i], edgecolor="white", lw=1, zorder=3)
            ax.text(n["x"], n["y"], str(n["id"]), ha="center", va="center", fontsize=6, color="white", zorder=4)
    return _png(fig)


def average_positions(m: dict) -> bytes:
    cols = team_colours(m)
    fig, ax = plt.subplots(figsize=(6, 3.9))
    pitch(ax, "Average positions (team 0 attacks right)")
    for i, t in enumerate(("0", "1")):
        for p in m.get("average_positions", {}).get(t, []):
            ax.scatter(p["x"], p["y"], s=110, color=cols[i], edgecolor="white", lw=1, zorder=3)
            ax.text(p["x"], p["y"], str(p["id"]), ha="center", va="center", fontsize=6, color="white", zorder=4)
    return _png(fig)


def possession_bar(m: dict) -> bytes:
    cols = team_colours(m)
    t0 = m["match"]["teams"]["0"].get("possession_pct") or 0
    t1 = m["match"]["teams"]["1"].get("possession_pct") or 0
    fig, ax = plt.subplots(figsize=(6, 0.55))
    ax.barh([0], [t0], color=cols[0])
    ax.barh([0], [t1], left=[t0], color=cols[1])
    ax.text(1, 0, f"{m['teams']['0']['name']} {t0:.0f}%", va="center", color="white", fontsize=8)
    ax.text(99, 0, f"{t1:.0f}% {m['teams']['1']['name']}", va="center", ha="right", color="white", fontsize=8)
    ax.set_xlim(0, 100)
    ax.axis("off")
    return _png(fig)


def actions_map(m: dict) -> bytes:
    """Per team: drives past the line (arrows), shots by outcome, and ball recoveries
    (filled when won in an advantageous position)."""
    cols = team_colours(m)
    acts = m["match"].get("actions") or {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, t in enumerate(("0", "1")):
        tm = int(t)
        ax = pitch(axes[i], f"{m['teams'][t]['name']}: drives, shots and recoveries")
        for d in acts.get("drives", []):
            if d["team"] == tm:
                ax.annotate("", xy=(d["x1"], d["y1"]), xytext=(d["x0"], d["y0"]), zorder=3,
                            arrowprops={"arrowstyle": "-|>", "color": cols[i], "lw": 1.6})
        for r in acts.get("recoveries", []):
            if r["team"] == tm:
                ax.scatter(r["x"], r["y"], s=22, zorder=3, lw=1, edgecolor=cols[i],
                           color=cols[i] if r["advantageous"] else "white")
        for s in acts.get("shots", []):
            if s["team"] == tm:
                face = {"goal": "#111827", "saved": cols[i]}.get(s["outcome"], "white")
                ax.scatter(s["x"], s["y"], s=70, marker="*", zorder=4, color=face, edgecolor=INK, lw=0.7)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=INK, lw=1.6, marker=">", markevery=[1], label="drive past the line"),
        Line2D([], [], ls="", marker="o", color=INK, label="recovery, advantageous"),
        Line2D([], [], ls="", marker="o", markerfacecolor="white", color=INK, label="recovery, not"),
        Line2D([], [], ls="", marker="*", markersize=10, color="#111827", label="shot: goal"),
        Line2D([], [], ls="", marker="*", markersize=10, markerfacecolor="#9ca3af", color=INK, label="saved"),
        Line2D([], [], ls="", marker="*", markersize=10, markerfacecolor="white", color=INK, label="blocked or wide"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
    return _png(fig)
