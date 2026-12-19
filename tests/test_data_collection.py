"""Offline tests for FBref data normalization and collection orchestration."""

from pathlib import Path

import pandas as pd

from tactiq.data_collection.cleaning import clean_dataframe, flatten_columns, normalize_columns
from tactiq.data_collection.collector import FBrefCollector


def test_flatten_and_normalize_multiindex_columns():
    frame = pd.DataFrame(
        [[1, 2]],
        columns=pd.MultiIndex.from_tuples(
            [("Playing Time", "MP"), ("Playing Time", "Min")]
        ),
    )

    result = normalize_columns(flatten_columns(frame))

    assert list(result.columns) == ["playing_time_mp", "playing_time_min"]


def test_duplicate_column_names_are_made_unique():
    frame = pd.DataFrame([[1, 2]], columns=["Player Name", "Player Name"])

    result = normalize_columns(frame)

    assert list(result.columns) == ["player_name", "player_name_2"]


def test_clean_dataframe_flattens_index_strips_strings_and_deduplicates():
    index = pd.MultiIndex.from_tuples(
        [
            ("ENG-Premier League", "2025-26", "Arsenal"),
            ("ENG-Premier League", "2025-26", "Arsenal"),
        ],
        names=["league", "season", "team"],
    )
    frame = pd.DataFrame(
        {" Player ": [" Bukayo Saka ", " Bukayo Saka "], "Gls": [10, 10]},
        index=index,
    )

    result = clean_dataframe(frame)

    assert len(result) == 1
    assert result.loc[0, "player"] == "Bukayo Saka"
    assert result.loc[0, "gls"] == 10
    assert result.loc[0, "league"] == "ENG-Premier League"


def test_collector_runs_player_team_and_schedule_jobs(tmp_path: Path, monkeypatch):
    class FakeFBref:
        def read_player_season_stats(self, stat_type="standard"):
            return pd.DataFrame({"Player": ["Player A"], "Gls": [3]})

        def read_team_season_stats(self, stat_type="standard"):
            return pd.DataFrame({"Squad": ["Team A"], "Pts": [30]})

        def read_schedule(self):
            return pd.DataFrame({"Date": ["2025-08-01"], "Home": ["Team A"]})

    def fake_save_dataset(df, *, root, entity, league, season, stat_type):
        folder = root / entity / league / season
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / f"{stat_type}.csv"
        parquet_path = folder / f"{stat_type}.parquet"
        df.to_csv(csv_path, index=False)
        parquet_path.write_bytes(b"test")
        return csv_path, parquet_path

    monkeypatch.setattr("tactiq.data_collection.collector.save_dataset", fake_save_dataset)
    collector = FBrefCollector(
        "ENG-Premier League",
        "2025-26",
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        client=FakeFBref(),
    )

    results = collector.run(entities=("players", "teams"), include_schedule=True)

    assert len(results) == 11
    assert {item["entity"] for item in results} == {"players", "teams", "matches"}
    assert all(Path(item["processed_csv"]).exists() for item in results)
