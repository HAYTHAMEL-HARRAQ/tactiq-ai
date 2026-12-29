"""Database: PostgreSQL in Docker, SQLite on a laptop. Set DATABASE_URL to choose.

The match table doubles as the job queue: an upload is `uploaded`, asking for processing makes
it `queued`, a worker claims it (`processing`) and leaves it `done` or `failed`. On PostgreSQL
the claim uses SELECT ... FOR UPDATE SKIP LOCKED, so several workers can share the queue.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint, create_engine, select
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
    # what the worker should do with a queued match: None = the whole chain from the video,
    # "analysis" = only the analysis and the PDF again, from the tracking it already has
    job: Mapped[str | None] = mapped_column(String(20), nullable=True)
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
            "job": self.job,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ClipNote(Base):
    """Your tags and comment on one clip, or a clip you marked yourself (custom=True)."""

    __tablename__ = "clip_notes"
    __table_args__ = (UniqueConstraint("match_id", "clip_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(Integer, index=True)
    clip_id: Mapped[str] = mapped_column(String(80))
    tags: Mapped[list | None] = mapped_column(JSON, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    custom: Mapped[bool] = mapped_column(Boolean, default=False)
    start: Mapped[float | None] = mapped_column(Float, nullable=True)
    end: Mapped[float | None] = mapped_column(Float, nullable=True)
    label: Mapped[str | None] = mapped_column(String(200), nullable=True)
    team: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # an event coded live from the code window: the button's name, and the player (track id)
    code: Mapped[str | None] = mapped_column(String(80), nullable=True)
    player: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class Setting(Base):
    """Small shared settings, such as the code window's buttons."""

    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[dict | list | None] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class Playlist(Base):
    """An ordered list of clips, from any matches, for a team meeting."""

    __tablename__ = "playlists"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    # [{"match_id", "clip_id", "start", "end", "label", "note"}]
    items: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)

    def public(self) -> dict:
        items = self.items or []
        return {
            "id": self.id,
            "name": self.name,
            "items": items,
            "seconds": round(sum(max(0.0, float(i.get("end", 0)) - float(i.get("start", 0))) for i in items), 1),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Drawing(Base):
    """Arrows, zones, highlights and text drawn on a paused frame of a match video."""

    __tablename__ = "drawings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(Integer, index=True)
    t: Mapped[float] = mapped_column(Float)  # seconds into annotated.mp4
    title: Mapped[str] = mapped_column(String(200), default="")
    # [{"kind": "arrow"|"line"|"rect"|"ellipse"|"highlight"|"text"|"pen", "points": [[x, y], ...],
    #   "color": "#rrggbb", "text": "..."}], x and y from 0 to 1 across the video frame
    shapes: Mapped[list | None] = mapped_column(JSON, nullable=True)
    clip_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    # None: the video stops at the drawing; a number: shown for that many seconds while it plays,
    # with rings and labels tied to a player following them
    hold_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)

    def public(self) -> dict:
        return {
            "id": self.id,
            "match_id": self.match_id,
            "t": self.t,
            "title": self.title,
            "shapes": self.shapes or [],
            "clip_id": self.clip_id,
            "hold_s": self.hold_s,
            "created_at": self.created_at.isoformat() if self.created_at else None,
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

    insp = inspect(eng)
    with eng.begin() as c:
        for table in Base.metadata.sorted_tables:
            have = {col["name"] for col in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name not in have and col.nullable:
                    q = eng.dialect.identifier_preparer.quote
                    c.execute(text(f"ALTER TABLE {q(table.name)} ADD COLUMN {q(col.name)} {col.type.compile(eng.dialect)}"))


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
