"""Player and team season stats for search and profiles, from the FBref collector's files.

You collect a league on your own computer with ``python -m tactiq.data_collection``; it writes CSV
tables under ``data/fbref/processed``. This module reads them from two places:

- that folder itself, when the app runs on the same computer (``tactiq serve``), or the folder in
  ``$TACTIQ_FBREF_DIR``;
- the server's import folder (``$TACTIQ_DATA/imports/fbref``), filled by the Import button on the
  Players page or by ``python -m tactiq.stats.upload``.

The server never contacts FBref. Every row has the same shape: who, where and when, then ``stats``
with shared names (``minutes``, ``goals``, ``xg``...) and every column of every table under ``extra``.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import threading
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from . import footballdata

FBREF = {
    "source": "fbref",
    "name": "FBref",
    "url": "https://fbref.com",
    "terms": "Collected by you with the FBref collector and read here as files.",
}


def local_folders() -> list[Path]:
    """Collector output folders on this computer that the app reads directly."""
    import os

    from ..data_collection.config import PROCESSED_DIR

    out = [Path(p) for p in os.environ.get("TACTIQ_FBREF_DIR", "").split(os.pathsep) if p]
    return out + [PROCESSED_DIR]

# FBref column (after the collector's cleaning) -> shared stat name, per table.
FBREF_PLAYER = {
    "playing_time_mp": "matches", "playing_time_starts": "starts", "playing_time_min": "minutes",
    "performance_gls": "goals", "performance_ast": "assists", "performance_pk": "penalty_goals",
    "performance_crdy": "yellow_cards", "performance_crdr": "red_cards",
    "expected_xg": "xg", "expected_xag": "xa",
    "standard_sh": "shots", "standard_sot": "shots_on_target",
    "total_att": "passes", "total_cmp": "passes_completed", "kp": "key_passes", "ppa": "passes_into_box",
    "crspa": "crosses",
    "tackles_tkl": "tackles", "tackles_tklw": "tackles_won", "int": "interceptions",
    "blocks_blocks": "blocks", "clr": "clearances",
    "performance_fls": "fouls", "performance_fld": "fouled", "performance_recov": "recoveries",
    "performance_int": "interceptions", "performance_tklw": "tackles_won",
    "take_ons_att": "dribbles", "take_ons_succ": "dribbles_completed",
    "performance_saves": "saves",
}
FBREF_TEAM = {
    "playing_time_mp": "matches", "performance_gls": "goals_for", "expected_xg": "xg_for",
    "poss": "possession", "performance_ga": "goals_against", "performance_w": "wins",
    "performance_d": "draws", "performance_l": "losses", "standard_sh": "shots",
    "standard_sot": "shots_on_target", "performance_crdy": "yellow_cards", "performance_crdr": "red_cards",
    "tackles_tkl": "tackles", "int": "interceptions",
}
# Tables whose columns win when two tables name the same stat (standard over the rest).
PRIORITY = {"standard": 0, "keeper": 1, "shooting": 2, "passing": 3}
ID_COLS = {"league", "season", "team", "player", "nation", "pos", "age", "born", "source", "squad"}


def norm(name: str) -> str:
    """Lower-case, accent-free form used to match the same name across sources."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def slug(name: str) -> str:
    return norm(name).replace(" ", "-") or "unknown"


def season_label(s: Any) -> str:
    """'2526' or '2025-2026' -> '2025/26'; anything else unchanged."""
    s = str(s).strip()
    if re.fullmatch(r"\d{4}", s) and not s.startswith(("19", "20")):
        return f"20{s[:2]}/{s[2:]}"
    m = re.fullmatch(r"(\d{4})[-/](\d{2,4})", s)
    if m:
        return f"{m.group(1)}/{m.group(2)[-2:]}"
    return s


def _num(v: Any) -> Any:
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, str):
        t = v.replace(",", "").strip()
        try:
            f = float(t)
        except ValueError:
            return None
        return int(f) if f.is_integer() else f
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v if isinstance(v, (int, float)) else None


def _clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    from ..data_collection.cleaning import normalize_columns

    return normalize_columns(df)


def parse_fbref_csv(text: str, stat_type: str) -> tuple[str, list[dict]]:
    """Read one collector CSV. Returns ``(entity, rows)``; entity is 'players' or 'teams'."""
    df = _clean_headers(pd.read_csv(io.StringIO(text)))
    if "squad" in df.columns and "team" not in df.columns:
        df = df.rename(columns={"squad": "team"})
    if "player" not in df.columns and ("home" in df.columns or "home_team" in df.columns):
        return "matches", []  # the fixture list: not used for player or team profiles
    entity = "players" if "player" in df.columns else "teams" if "team" in df.columns else ""
    if not entity:
        raise ValueError(f"{stat_type}: no player or team column")
    mapping = FBREF_PLAYER if entity == "players" else FBREF_TEAM
    rows = []
    for rec in df.to_dict("records"):
        name = rec.get("player") if entity == "players" else rec.get("team")
        if not isinstance(name, str) or not name.strip():
            continue
        stats, extra = {}, {}
        for col, v in rec.items():
            if col in ID_COLS:
                continue
            n = _num(v)
            if n is None:
                continue
            if col in mapping:
                stats[mapping[col]] = n
            extra[col] = n
        nation = str(rec.get("nation") or "")
        rows.append({
            "source": "fbref",
            "competition": str(rec.get("league") or ""),
            "season": season_label(rec.get("season") or ""),
            "team": str(rec.get("team") or "") if entity == "players" else name.strip(),
            "name": name.strip(),
            "position": str(rec.get("pos") or "") if entity == "players" else "",
            "country": nation.split()[-1] if nation and nation != "nan" else "",
            "born": _num(rec.get("born")),
            "stat_type": stat_type,
            "stats": stats,
            "extra": {stat_type: extra},
        })
    return entity, rows


def _merge_tables(rows: Iterable[dict]) -> list[dict]:
    """One row per player or team season, combining the collector's separate tables."""
    out: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: PRIORITY.get(r["stat_type"], 9)):
        k = (r["source"], r["competition"], r["season"], norm(r["team"]), norm(r["name"]))
        if k not in out:
            out[k] = {key: v for key, v in r.items() if key not in ("stat_type", "stats", "extra")}
            out[k]["stats"], out[k]["extra"] = {}, {}
        cur = out[k]
        for key, v in r["stats"].items():
            cur["stats"].setdefault(key, v)
        cur["extra"].update(r["extra"])
        for key in ("position", "country", "born"):
            if not cur.get(key) and r.get(key):
                cur[key] = r[key]
    return list(out.values())


class StatsStore:
    """Holds every season row in memory and answers search and profile questions."""

    def __init__(self, imports_dir: Path, folders: list[Path] | None = None, data_dir: Path | None = None) -> None:
        self.imports_dir = imports_dir
        self.data_dir = data_dir or imports_dir.parent
        self.folders = local_folders() if folders is None else folders
        self._lock = threading.Lock()
        self.players: list[dict] = []
        self.teams: list[dict] = []
        self.competitions: list[dict] = []
        self.imports: list[dict] = []
        self.reload()

    # loading -----------------------------------------------------------------------------
    def _load_files(self) -> tuple[list[dict], list[dict], list[dict]]:
        players, teams, files = [], [], []
        roots = [self.imports_dir / "fbref", *self.folders]
        for root in dict.fromkeys(r.resolve() for r in roots):
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*.csv")):
                try:
                    entity, rows = parse_fbref_csv(path.read_text(encoding="utf-8"), path.stem)
                except Exception as exc:  # a bad file must not take the page down
                    files.append({"file": str(path.relative_to(root)), "error": str(exc)})
                    continue
                if entity == "matches":
                    continue
                (players if entity == "players" else teams).extend(rows)
                files.append({"file": str(path.relative_to(root)), "entity": entity, "rows": len(rows)})
        return _merge_tables(players), _merge_tables(teams), files

    def reload(self) -> None:
        players, teams, files = self._load_files()
        fd_players, fd_teams = footballdata.rows(footballdata.load(self.data_dir))
        players, teams = players + fd_players, teams + fd_teams
        comps: dict[tuple, dict] = {}
        for kind, rows in (("players", players), ("teams", teams)):
            for r in rows:
                c = comps.setdefault((r["competition"], r["season"]), {
                    "competition": r["competition"], "season": r["season"], "source": r["source"], "players": 0, "teams": 0})
                c[kind] += 1
        with self._lock:
            self.players, self.teams, self.competitions, self.imports = players, teams, list(comps.values()), files

    # importing ---------------------------------------------------------------------------
    def import_files(self, files: list[tuple[str, bytes]]) -> dict:
        """Save collector CSVs (or zips of them) under the imports folder and reload."""
        saved, errors = [], []
        for fname, data in files:
            if fname.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        members = [(m, z.read(m)) for m in z.namelist() if m.lower().endswith(".csv") and not m.endswith("/")]
                except zipfile.BadZipFile:
                    errors.append(f"{fname}: not a zip file")
                    continue
                inner = [(m, b) for m, b in members]
            elif fname.lower().endswith(".csv"):
                inner = [(fname, data)]
            else:
                errors.append(f"{fname}: only .csv and .zip files are taken")
                continue
            for member, raw in inner:
                stat = slug(Path(member).stem)
                try:
                    text = raw.decode("utf-8-sig")
                    entity, rows = parse_fbref_csv(text, stat)
                except Exception as exc:
                    errors.append(f"{Path(member).name}: {exc}")
                    continue
                if entity == "matches":
                    errors.append(f"{Path(member).name}: the fixture list is not used here")
                    continue
                if not rows:
                    errors.append(f"{Path(member).name}: no rows")
                    continue
                league = slug(rows[0]["competition"] or "league")
                season = slug(rows[0]["season"] or "season")
                dest = self.imports_dir / "fbref" / entity / league / season / f"{stat}.csv"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
                saved.append({"file": str(dest.relative_to(self.imports_dir / "fbref")), "entity": entity, "rows": len(rows)})
        self.reload()
        return {"saved": saved, "errors": errors}

    # questions ---------------------------------------------------------------------------
    def sources(self) -> dict:
        return {
            "sources": self._credits(self.players + self.teams),
            "football_data": footballdata.status(self.data_dir),
            "competitions": sorted(self.competitions, key=lambda c: (c["source"], c["competition"], str(c["season"]))),
            "imports": self.imports,
            "players": len({norm(r["name"]) for r in self.players}),
            "teams": len({norm(r["name"]) for r in self.teams}),
        }

    def search(self, q: str, kind: str = "players", limit: int = 20) -> list[dict]:
        rows = self.players if kind == "players" else self.teams
        terms = norm(q).split()
        groups: dict[str, list[dict]] = {}
        for r in rows:
            key = norm(r["name"])
            hay = f"{key} {norm(r.get('full_name', ''))}" + (f" {norm(r['team'])}" if kind == "players" else "")
            if all(t in hay for t in terms):
                groups.setdefault(key, []).append(r)

        def score(key: str, rs: list[dict]) -> tuple:
            exact = key == " ".join(terms)
            starts = key.startswith(" ".join(terms))
            minutes = sum(r["stats"].get("minutes") or r["stats"].get("matches") or 0 for r in rs)
            return (not exact, not starts, -minutes)

        ranked = sorted(groups.items(), key=lambda kv: score(*kv))[:limit]
        return [self._summary(rs, kind) for _, rs in ranked]

    def _summary(self, rs: list[dict], kind: str) -> dict:
        rs = sorted(rs, key=lambda r: str(r["season"]), reverse=True)
        tot = lambda k: sum((r["stats"].get(k) or 0) for r in rs)  # noqa: E731
        out = {
            "id": slug(rs[0]["name"]),
            "name": rs[0]["name"],
            "seasons": len(rs),
            "sources": sorted({r["source"] for r in rs}),
            "competitions": sorted({f"{r['competition']} {r['season']}" for r in rs}),
        }
        if kind == "players":
            out.update(teams=list(dict.fromkeys(r["team"] for r in rs)), position=rs[0].get("position", ""),
                       country=next((r["country"] for r in rs if r.get("country")), ""),
                       matches=tot("matches"), minutes=tot("minutes"), goals=tot("goals"), assists=tot("assists"))
        else:
            out.update(matches=tot("matches"), wins=tot("wins"), draws=tot("draws"), losses=tot("losses"),
                       goals_for=tot("goals_for"), goals_against=tot("goals_against"))
        return out

    def player(self, pid: str) -> dict | None:
        rs = [r for r in self.players if slug(r["name"]) == pid]
        if not rs:
            return None
        rs.sort(key=lambda r: (str(r["season"]), r["competition"]), reverse=True)
        return {**self._summary(rs, "players"), "rows": rs, "credits": self._credits(rs)}

    def team(self, tid: str) -> dict | None:
        rs = [r for r in self.teams if slug(r["name"]) == tid]
        if not rs:
            return None
        rs.sort(key=lambda r: (str(r["season"]), r["competition"]), reverse=True)
        comps = {(r["source"], r["competition"], r["season"]) for r in rs}
        squad = [
            {"id": slug(p["name"]), "name": p["name"], "position": p.get("position", ""), "source": p["source"],
             "competition": p["competition"], "season": p["season"],
             **{k: p["stats"].get(k) for k in ("matches", "minutes", "goals", "assists", "xg")}}
            for p in self.players
            if norm(p["team"]) == norm(rs[0]["name"]) and (p["source"], p["competition"], p["season"]) in comps
        ]
        squad.sort(key=lambda p: (str(p["season"]), p["minutes"] or 0), reverse=True)
        info: dict = {}
        for r in rs:
            for k, v in (r.get("info") or {}).items():
                info.setdefault(k, v)
        return {**self._summary(rs, "teams"), "info": info, "rows": rs, "squad": squad, "credits": self._credits(rs)}

    @staticmethod
    def _credits(rs: list[dict]) -> list[dict]:
        src = {r["source"] for r in rs}
        return [c for c in (FBREF, footballdata.CREDIT) if c["source"] in src]


_store: StatsStore | None = None


def get_store(imports_dir: Path) -> StatsStore:
    global _store
    if _store is None or _store.imports_dir != imports_dir:
        _store = StatsStore(imports_dir)
    return _store
