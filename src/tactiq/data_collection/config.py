"""Configuration for FBref data collection."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DIR = DATA_ROOT / "fbref" / "raw"
PROCESSED_DIR = DATA_ROOT / "fbref" / "processed"
CACHE_DIR = DATA_ROOT / "cache" / "fbref"

DEFAULT_LEAGUES = {
    "premier_league": "ENG-Premier League",
    "la_liga": "ESP-La Liga",
    "bundesliga": "GER-Bundesliga",
    "serie_a": "ITA-Serie A",
    "ligue_1": "FRA-Ligue 1",
}

PLAYER_STAT_TYPES = ("standard", "shooting", "keeper", "playing_time", "misc")
TEAM_STAT_TYPES = ("standard", "shooting", "keeper", "playing_time", "misc")
