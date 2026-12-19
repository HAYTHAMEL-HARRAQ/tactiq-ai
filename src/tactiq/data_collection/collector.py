"""FBref season and schedule collector backed by SoccerData."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cleaning import clean_dataframe, flatten_index
from .config import CACHE_DIR, PLAYER_STAT_TYPES, PROCESSED_DIR, RAW_DIR, TEAM_STAT_TYPES
from .storage import save_dataset

logger = logging.getLogger(__name__)


class FBrefCollector:
    """Collect FBref tables for one competition and season.

    SoccerData is imported lazily so the rest of TACTIQ AI does not need the
    optional FBref dependencies installed.
    """

    def __init__(
        self,
        league: str,
        season: str,
        *,
        cache_dir: Path = CACHE_DIR,
        raw_dir: Path = RAW_DIR,
        processed_dir: Path = PROCESSED_DIR,
        client: Any | None = None,
    ) -> None:
        if not league.strip():
            raise ValueError("league must not be empty")
        if not season.strip():
            raise ValueError("season must not be empty")

        self.league = league
        self.season = season
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

        if client is None:
            try:
                import soccerdata as sd
            except ImportError as exc:
                raise RuntimeError(
                    'FBref dependencies are missing. Install them with: pip install -e ".[fbref]"'
                ) from exc

            client = sd.FBref(
                leagues=[league],
                seasons=[season],
                data_dir=cache_dir,
            )

        self.client = client

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = flatten_index(frame)
        if "league" not in result.columns:
            result["league"] = self.league
        if "season" not in result.columns:
            result["season"] = self.season
        if "source" not in result.columns:
            result["source"] = "fbref"
        return result

    def _save(self, frame: pd.DataFrame, entity: str, stat_type: str) -> dict[str, Any]:
        raw = self._prepare(frame)
        cleaned = clean_dataframe(raw)

        raw_paths = save_dataset(
            raw,
            root=self.raw_dir,
            entity=entity,
            league=self.league,
            season=self.season,
            stat_type=stat_type,
        )
        processed_paths = save_dataset(
            cleaned,
            root=self.processed_dir,
            entity=entity,
            league=self.league,
            season=self.season,
            stat_type=stat_type,
        )

        logger.info(
            "Saved %s %s rows for %s / %s (%s)",
            len(cleaned),
            entity,
            self.league,
            self.season,
            stat_type,
        )
        return {
            "entity": entity,
            "stat_type": stat_type,
            "league": self.league,
            "season": self.season,
            "rows": len(cleaned),
            "raw_csv": str(raw_paths[0]),
            "raw_parquet": str(raw_paths[1]),
            "processed_csv": str(processed_paths[0]),
            "processed_parquet": str(processed_paths[1]),
        }

    def _collect_table(
        self,
        *,
        entity: str,
        stat_type: str,
        reader_name: str,
    ) -> dict[str, Any] | None:
        reader = getattr(self.client, reader_name)
        try:
            frame = reader(stat_type=stat_type)
            if frame is None or frame.empty:
                logger.warning("FBref returned no %s data for %s", entity, stat_type)
                return None
            return self._save(frame, entity, stat_type)
        except Exception:
            logger.exception(
                "Failed to collect %s/%s for %s (%s)",
                entity,
                stat_type,
                self.league,
                self.season,
            )
            return None

    def collect_players(self) -> list[dict[str, Any]]:
        """Collect all supported player season-stat tables."""
        results = []
        for stat_type in PLAYER_STAT_TYPES:
            result = self._collect_table(
                entity="players",
                stat_type=stat_type,
                reader_name="read_player_season_stats",
            )
            if result is not None:
                results.append(result)
        return results

    def collect_teams(self) -> list[dict[str, Any]]:
        """Collect all supported team season-stat tables."""
        results = []
        for stat_type in TEAM_STAT_TYPES:
            result = self._collect_table(
                entity="teams",
                stat_type=stat_type,
                reader_name="read_team_season_stats",
            )
            if result is not None:
                results.append(result)
        return results

    def collect_schedule(self) -> dict[str, Any] | None:
        """Collect the competition fixture list as a match-level reference table."""
        try:
            frame = self.client.read_schedule()
            if frame is None or frame.empty:
                logger.warning("FBref returned an empty schedule")
                return None
            return self._save(frame, "matches", "schedule")
        except Exception:
            logger.exception(
                "Failed to collect schedule for %s (%s)",
                self.league,
                self.season,
            )
            return None

    def run(
        self,
        *,
        entities: tuple[str, ...] = ("players", "teams"),
        include_schedule: bool = False,
    ) -> list[dict[str, Any]]:
        """Run selected collection jobs and return a summary of saved tables."""
        results: list[dict[str, Any]] = []

        if "players" in entities:
            results.extend(self.collect_players())
        if "teams" in entities:
            results.extend(self.collect_teams())
        if include_schedule:
            schedule = self.collect_schedule()
            if schedule is not None:
                results.append(schedule)

        return results
