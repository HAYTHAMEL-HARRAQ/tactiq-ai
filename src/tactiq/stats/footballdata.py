"""Teams, league tables, fixtures and results from the football-data.org API (v4).

The token is read from the ``FOOTBALL_DATA_TOKEN`` environment variable only, and is never
written to a file or a log. The free tier allows about 10 requests a minute, so a sync makes one
request every 6.5 seconds (three per competition) and keeps the result in
``$TACTIQ_DATA/footballdata/cache.json``; the pages read that file, never the API. A background
thread refreshes it every 12 hours while the server runs.

What the free plan covers: 12 competitions with their teams, league tables and fixtures and results
(scores are delayed). Squads and top scorers belong to the paid Deep Data plan: a sync still asks
for them, and when the API refuses with 403 the cache records that the plan doesn't include them,
so the pages say so instead of failing. No plan has per-player advanced stats such as minutes, xG,
passes or tackles; those come from FBref files.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

API = "https://api.football-data.org/v4"
TOKEN_ENV = "FOOTBALL_DATA_TOKEN"
# The free tier's competitions.
FREE = ["PL", "PD", "BL1", "SA", "FL1", "DED", "PPL", "ELC", "BSA", "CL", "EC", "WC"]
REFRESH_S = 12 * 3600
CREDIT = {
    "source": "football-data",
    "name": "football-data.org",
    "url": "https://www.football-data.org",
    "terms": "Football data provided by the Football-Data.org API.",
}
FREE_COVERAGE = (
    "football-data.org's free plan covers 12 competitions: teams, league tables, and fixtures and results "
    "(scores are delayed). It has no per-player stats such as minutes, xG, passes or tackles; those come "
    "from FBref files you import."
)

_status: dict[str, Any] = {"syncing": False, "error": None}


def token() -> str:
    return os.environ.get(TOKEN_ENV, "").strip()


def cache_path(data_dir: Path) -> Path:
    return data_dir / "footballdata" / "cache.json"


class NotInPlan(RuntimeError):
    """The API answered 403: this endpoint or competition is not in the account's plan."""


class Client:
    """A polite client: at most one request every ``gap`` seconds, waits out a 429."""

    def __init__(self, tok: str, gap: float = 6.5, opener: Callable[..., Any] = urllib.request.urlopen,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._token = tok
        self.gap = gap
        self._open = opener
        self._sleep = sleep
        self._last = 0.0

    def get(self, path: str, **params: Any) -> dict:
        url = API + path + (f"?{urllib.parse.urlencode(params)}" if params else "")
        for _ in range(3):
            wait = self.gap - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(url, headers={"X-Auth-Token": self._token, "Accept": "application/json"})
            try:
                with self._open(req, timeout=30) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    reset = e.headers.get("X-RequestCounter-Reset") if e.headers else None
                    self._sleep(float(reset) + 1 if reset and reset.isdigit() else 60)
                    continue
                if e.code == 403:
                    raise NotInPlan(f"{path}: not in your football-data.org plan") from None
                raise RuntimeError(f"{path}: HTTP {e.code}") from None
        raise RuntimeError(f"{path}: still rate limited")


def sync(data_dir: Path, tok: str | None = None, competitions: list[str] = FREE, client: Client | None = None) -> dict:
    """Fetch every competition's teams, standings and scorers and write the cache file."""
    tok = tok if tok is not None else token()
    if not tok and client is None:
        raise RuntimeError(f"{TOKEN_ENV} is not set")
    c = client or Client(tok)
    out: dict[str, Any] = {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "competitions": [], "errors": []}
    refused = 0
    for code in competitions:
        comp: dict[str, Any] = {"code": code, "not_in_plan": []}
        for key, path, params in (
            ("standings", f"/competitions/{code}/standings", {}),
            ("teams", f"/competitions/{code}/teams", {}),
            ("matches", f"/competitions/{code}/matches", {}),
            ("scorers", f"/competitions/{code}/scorers", {"limit": 100}),
        ):
            try:
                d = c.get(path, **params)
            except NotInPlan:
                comp["not_in_plan"].append(key)
                continue
            except Exception as exc:
                out["errors"].append(str(exc))
                continue
            comp.setdefault("competition", d.get("competition"))
            comp.setdefault("season", d.get("season"))
            if d.get("area"):
                comp.setdefault("area", d.get("area"))
            comp[key] = d.get(key)
        if comp.get("competition"):
            out["competitions"].append(comp)
        elif len(comp["not_in_plan"]) == 4:
            refused += 1
    if refused == len(competitions) and competitions:
        out["errors"].insert(0, f"football-data.org refused every request: check that {TOKEN_ENV} holds the right token")
    path = cache_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(path)
    return out


_memo: dict[Path, tuple[float, dict]] = {}


def load(data_dir: Path) -> dict | None:
    """The cached answers, parsed once per change of the file."""
    p = cache_path(data_dir)
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return None
    hit = _memo.get(p)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    _memo[p] = (mtime, data)
    return data


def season_label(season: dict | None) -> str:
    if not season:
        return ""
    a, b = str(season.get("startDate", ""))[:4], str(season.get("endDate", ""))[:4]
    return f"{a}/{b[-2:]}" if a and b and a != b else a


def rows(cache: dict | None) -> tuple[list[dict], list[dict]]:
    """Player and team season rows in the store's shape."""
    players, teams = [], []
    for comp in (cache or {}).get("competitions", []):
        cname = (comp.get("competition") or {}).get("name", comp.get("code", ""))
        season = season_label(comp.get("season"))
        table = {}
        for group in comp.get("standings") or []:
            if group.get("type") == "TOTAL":
                for r in group.get("table", []):
                    table[(r.get("team") or {}).get("id")] = r
        scorers = {((s.get("player") or {}).get("id")): s for s in comp.get("scorers") or []}
        games: dict[Any, list[dict]] = {}
        for m in comp.get("matches") or []:
            home, away = m.get("homeTeam") or {}, m.get("awayTeam") or {}
            ft = (m.get("score") or {}).get("fullTime") or {}
            g = {"date": m.get("utcDate"), "status": m.get("status"), "matchday": m.get("matchday"),
                 "stage": m.get("stage"), "home": home.get("name"), "away": away.get("name"),
                 "home_goals": ft.get("home"), "away_goals": ft.get("away")}
            for tid in (home.get("id"), away.get("id")):
                games.setdefault(tid, []).append(g)
        seen = set()
        for t in comp.get("teams") or []:
            st = table.get(t.get("id"), {})
            teams.append({
                "source": "football-data", "competition": cname, "season": season, "team": t["name"], "name": t["name"],
                "stats": {k: v for k, v in {
                    "position": st.get("position"), "matches": st.get("playedGames"), "wins": st.get("won"),
                    "draws": st.get("draw"), "losses": st.get("lost"), "points": st.get("points"),
                    "goals_for": st.get("goalsFor"), "goals_against": st.get("goalsAgainst"),
                    "goal_difference": st.get("goalDifference"),
                }.items() if v is not None},
                "info": {k: v for k, v in {
                    "short_name": t.get("shortName"), "crest": t.get("crest"), "venue": t.get("venue"),
                    "founded": t.get("founded"), "colours": t.get("clubColors"), "country": (t.get("area") or {}).get("name"),
                    "coach": (t.get("coach") or {}).get("name"), "form": st.get("form"),
                }.items() if v},
                "matches": sorted(games.get(t.get("id"), []), key=lambda g: g["date"] or ""),
            })
            for p in t.get("squad") or []:
                seen.add(p.get("id"))
                players.append(_player(p, t["name"], cname, season, scorers.get(p.get("id"))))
        for pid, s in scorers.items():
            if pid not in seen and s.get("player"):
                players.append(_player(s["player"], (s.get("team") or {}).get("name", ""), cname, season, s))
    return players, teams


def _player(p: dict, team: str, comp: str, season: str, scorer: dict | None) -> dict:
    s = scorer or {}
    stats = {k: v for k, v in {
        "matches": s.get("playedMatches"), "goals": s.get("goals"), "assists": s.get("assists"),
        "penalty_goals": s.get("penalties"),
    }.items() if v is not None}
    born = str(p.get("dateOfBirth") or "")[:4]
    return {
        "source": "football-data", "competition": comp, "season": season, "team": team, "name": p.get("name", ""),
        "position": p.get("position") or p.get("section") or "", "country": p.get("nationality") or "",
        "born": int(born) if born.isdigit() else None, "stats": stats,
        "info": {k: v for k, v in {"date_of_birth": str(p.get("dateOfBirth") or "")[:10], "shirt": p.get("shirtNumber")}.items() if v},
    }


def coverage(cache: dict | None) -> str:
    """What the account's data holds, from what the last sync actually got."""
    comps = (cache or {}).get("competitions", [])
    squads = any(any(t.get("squad") for t in c.get("teams") or []) for c in comps)
    scorers = any(c.get("scorers") for c in comps)
    text = FREE_COVERAGE
    if comps and not (squads or scorers):
        text += " Squads and top scorers are in football-data.org's paid Deep Data plan, so player search uses FBref files only."
    elif squads or scorers:
        got = " and ".join(x for x, ok in (("squads", squads), ("top scorers", scorers)) if ok)
        text += f" Your plan also returns {got}."
    return text


def status(data_dir: Path) -> dict:
    cache = load(data_dir)
    return {
        "configured": bool(token()),
        "token_env": TOKEN_ENV,
        "syncing": _status["syncing"],
        "error": _status["error"],
        "fetched_at": (cache or {}).get("fetched_at"),
        "competitions": [
            {"code": c.get("code"), "name": (c.get("competition") or {}).get("name"), "season": season_label(c.get("season")),
             "teams": len(c.get("teams") or []), "matches": len(c.get("matches") or []),
             "not_in_plan": c.get("not_in_plan", [])}
            for c in (cache or {}).get("competitions", [])
        ],
        "coverage": coverage(cache),
        "credit": CREDIT,
    }


def start_background(data_dir: Path, on_done: Callable[[], None]) -> threading.Event | None:
    """Keep the cache fresh while the server runs; does nothing without a token."""
    if not token():
        return None
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            cache = load(data_dir)
            age = REFRESH_S
            if cache and cache.get("fetched_at"):
                try:
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(cache["fetched_at"])).total_seconds()
                except ValueError:
                    pass
            if cache is None or age >= REFRESH_S:
                _status.update(syncing=True, error=None)
                try:
                    res = sync(data_dir)
                    if res["errors"] and not res["competitions"]:
                        _status["error"] = res["errors"][0]
                except Exception as exc:
                    _status["error"] = str(exc)
                    log.warning("football-data.org sync failed: %s", exc)
                finally:
                    _status["syncing"] = False
                on_done()
                age = 0
            stop.wait(max(60.0, REFRESH_S - age))

    threading.Thread(target=loop, name="football-data", daemon=True).start()
    return stop
