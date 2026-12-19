"""Database: PostgreSQL in Docker, SQLite on a laptop. Set DATABASE_URL to choose.

The match table doubles as the job queue: an upload is `uploaded`, asking for processing makes
it `queued`, a worker claims it (`processing`) and leaves it `done` or `failed`. On PostgreSQL
the claim uses SELECT ... FOR UPDATE SKIP LOCKED, so several workers can share the queue.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

STATUSES = ("uploaded", "queued", "processing", "done", "failed")


def data_dir() -> Path:
    d = Path(os.environ.get("TACTIQ_DATA", "data")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def database_url() -> str:
    return os.environ.get("DATABASE_URL") or f"sqlite:///{data_dir() / 'tactiq.db'}"


class Base(DeclarativeBase):
    pass


def now():
    return datetime.now(timezone.utc)


class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    team0: Mapped[str] = mapped_column(String(80), default="Light shirts")
    team1: Mapped[str] = mapped_column(String(80), default="Dark shirts")
    status: Mapped[str] = mapped_column(String(20), default="uploaded", index=True)
    stage: Mapped[str | None] = mapped_column(String(40), nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    video: Mapped[str | None] = mapped_column(String(300), nullable=True)  # file name inside the match folder
    kind: Mapped[str] = mapped_column(String(20), default="video")  # "video" ("demo" rows from older versions are removed on start)
    half_time_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    calibration: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # the real score, when known: {"start": [0, 0], "goals": [[754.0, 0], ...]} (seconds into the video, team)
    score: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # headline numbers for the list
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)

    def folder(self) -> Path:
        d = data_dir() / "matches" / str(self.id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def public(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "teams": [self.team0, self.team1],
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress or 0.0, 3),
            "error": self.error,
            "kind": self.kind,
            "has_video": bool(self.video),
            "calibrated": bool(self.calibration),
            "half_time_s": self.half_time_s,
            "score": self.score,
            "summary": self.summary,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


_engine = None
_Session = None


def engine():
    global _engine, _Session
    if _engine is None:
        url = database_url()
        kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
        _engine = create_engine(url, **kw)
        Base.metadata.create_all(_engine)
        _add_missing_columns(_engine)
        _Session = sessionmaker(_engine, expire_on_commit=False)
    return _engine


def _add_missing_columns(eng) -> None:
    """A database made by an older version gets the columns added since (all nullable)."""
    from sqlalchemy import inspect, text

    have = {c["name"] for c in inspect(eng).get_columns("matches")}
    with eng.begin() as c:
        for col in Match.__table__.columns:
            if col.name not in have and col.nullable:
                c.execute(text(f"ALTER TABLE matches ADD COLUMN {col.name} {col.type.compile(eng.dialect)}"))


def reset():
    """Forget the engine (tests switch DATABASE_URL between runs)."""
    global _engine, _Session
    if _engine is not None:
        _engine.dispose()
    _engine = _Session = None


def session() -> Session:
    engine()
    return _Session()


def claim_next() -> int | None:
    """Take the oldest queued match and mark it processing. Returns its id, or None."""
    with session() as s, s.begin():
        q = select(Match).where(Match.status == "queued").order_by(Match.id).limit(1)
        if s.bind.dialect.name == "postgresql":
            q = q.with_for_update(skip_locked=True)
        m = s.scalars(q).first()
        if m is None:
            return None
        m.status, m.stage, m.progress, m.error = "processing", "starting", 0.0, None
        return m.id


def status_of(match_id: int) -> str | None:
    with session() as s:
        m = s.get(Match, match_id)
        return m.status if m is not None else None


def fail_interrupted(reason: str) -> int:
    """Mark matches left `processing` by a worker that died (a restart) as failed. Run once
    when the only worker starts."""
    with session() as s, s.begin():
        rows = s.scalars(select(Match).where(Match.status == "processing")).all()
        for m in rows:
            m.status, m.stage, m.error = "failed", "stopped", reason
        return len(rows)


def update(match_id: int, **fields) -> None:
    with session() as s, s.begin():
        m = s.get(Match, match_id)
        if m is not None:
            for k, v in fields.items():
                setattr(m, k, v)
