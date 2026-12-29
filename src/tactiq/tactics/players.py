"""Performance per player (per track): running, on the ball and off it, in one row each.

Players are tracker ids, not shirt numbers: a player who leaves the picture and comes back can
be two tracks. Short tracks (under 20 s on the pitch) are left out, as their rates are noise.

Speeds come from positions in metres, so they are estimates that depend on the pitch mapping;
a top speed is only called reliable when the track was followed for 60 s or more.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

MIN_SECONDS = 20.0
RELIABLE_SPEED_S = 60.0


def table(phys: pd.DataFrame, spells: list, passes: list, act: dict | None, keepers=()) -> list[dict]:
    """One row per track. `phys` from `metrics.physical`, `passes` the PassEvent list, `act` the
    public action lists (`actions.analyse`, without the private keys)."""
    if phys is None or phys.empty:
        return []
    act = act or {}
    touches = Counter(int(s.track_id) for s in spells)
    att, done, prog, lost, recv, inter, duel_won, duel_lost = (Counter() for _ in range(8))
    length: dict[int, list[float]] = {}
    for p in passes:
        a, b = int(p.from_id), int(p.to_id)
        if p.kind == "pass":
            att[a] += 1
            if p.complete:
                done[a] += 1
                recv[b] += 1
                prog[a] += int(bool(p.progressive))
                length.setdefault(a, []).append(float(p.length_m))
        elif p.kind == "interception":
            att[a] += 1
            lost[a] += 1
            inter[b] += 1
        elif p.kind == "duel":
            duel_lost[a] += 1
            duel_won[b] += 1
    rec = Counter(int(r["track_id"]) for r in act.get("recoveries", []))
    adv = Counter(int(r["track_id"]) for r in act.get("recoveries", []) if r.get("advantageous"))
    hia = Counter(int(r["track_id"]) for r in act.get("high_intensity_runs", []))
    drives = Counter(int(d["track_id"]) for d in act.get("drives", []))
    shots = Counter(int(s["track_id"]) for s in act.get("shots", []) if s.get("track_id") is not None)
    gk = {int(k) for k in keepers}
    rows = []
    for r in phys.itertuples(index=False):
        tid = int(r.track_id)
        if int(r.team) not in (0, 1) or float(r.seconds) < MIN_SECONDS:
            continue
        mins = float(r.seconds) / 60
        a = att[tid]
        rows.append(
            {
                "track_id": tid,
                "team": int(r.team),
                "keeper": tid in gk,
                "minutes": round(mins, 1),
                "distance_m": r.distance_m,
                "m_per_min": r.m_per_min,
                "hsr_m": r.hsr_m,
                "sprint_m": r.sprint_m,
                "sprints": int(r.sprints),
                "top_speed_kmh": r.top_speed_kmh,
                "top_speed_reliable": float(r.seconds) >= RELIABLE_SPEED_S,
                "touches": touches[tid],
                "passes": a,
                "passes_completed": done[tid],
                "pass_pct": round(100 * done[tid] / a, 1) if a else None,
                "progressive_passes": prog[tid],
                "avg_pass_m": round(sum(length[tid]) / len(length[tid]), 1) if length.get(tid) else None,
                "received": recv[tid],
                "ball_losses": lost[tid] + duel_lost[tid],
                "interceptions": inter[tid],
                "duels_won": duel_won[tid],
                "recoveries": rec[tid],
                "recoveries_advantageous": adv[tid],
                "high_intensity_runs": hia[tid],
                "drives": drives[tid],
                "shots": shots[tid],
            }
        )
    return sorted(rows, key=lambda x: (x["team"], -x["minutes"]))
