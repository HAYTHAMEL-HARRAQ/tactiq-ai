"""Command line: `tactiq --help`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path


def _names(s: str | None):
    if not s:
        return None
    a = [x.strip() for x in s.split(",")]
    if len(a) != 2:
        raise SystemExit("--teams takes two names: 'Home,Away'")
    return tuple(a)


def _goals(s: str | None):
    """'754:0,3120:1' -> [(754.0, 0), (3120.0, 1)]: seconds into the video, scoring team."""
    if not s:
        return None
    out = []
    for part in s.split(","):
        try:
            sec, team = part.split(":")
            out.append((float(sec), int(team)))
        except ValueError:
            raise SystemExit("--goals takes 'seconds:team,...', e.g. '754:0,3120:1' (team 0 = light shirts)") from None
        if out[-1][1] not in (0, 1):
            raise SystemExit("--goals: the team is 0 (light shirts) or 1")
    return out


def _score(s: str | None):
    if not s:
        return (0, 0)
    try:
        a, b = (int(x) for x in s.split("-"))
    except ValueError:
        raise SystemExit("--score takes the score when the clip starts, e.g. '1-0'") from None
    return (a, b)


def cmd_analyse(a):
    from . import pipeline
    from .vision.tracking import VisionConfig

    cfg = VisionConfig(detector=a.detector, device=a.device)
    if a.weights:
        cfg.weights = a.weights
    if a.imgsz:
        cfg.imgsz = a.imgsz

    def progress(stage, f):
        print(f"\r{stage:<16} {f * 100:5.1f}%", end="", file=sys.stderr, flush=True)

    r = pipeline.run(
        a.video, a.out, a.calibration, cfg, names=_names(a.teams), half_time_s=a.half_time,
        writer=a.writer, max_frames=a.max_frames, progress=progress, pdf=not a.no_pdf,
        goals=_goals(a.goals), score_start=_score(a.score),
    )
    print(file=sys.stderr)
    _print_report(r, a.out)


def cmd_report(a):
    from .analysis import match
    from .report import pdf

    r = match.analyse(
        a.folder, names=_names(a.teams), half_time_s=a.half_time, writer=a.writer,
        goals=_goals(a.goals), score_start=_score(a.score),
    )
    if not a.no_pdf:
        pdf.build(r, Path(a.folder) / "report.pdf")
    _print_report(r, a.folder)


def cmd_demo(a):
    from . import synthetic
    from .analysis import match
    from .report import pdf

    sim = synthetic.simulate(seconds=a.seconds, seed=a.seed)
    folder = synthetic.as_tracking_folder(sim, a.out)
    r = match.analyse(folder, names=_names(a.teams), writer=a.writer)
    pdf.build(r, Path(folder) / "report.pdf")
    _print_report(r, folder)


def cmd_synth_video(a):
    from . import synthetic

    sim = synthetic.simulate(seconds=a.seconds, seed=a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    synthetic.render(sim, out)
    cal = out.with_suffix(".calibration.json")
    synthetic.calibration_json(cal)
    truth = out.with_suffix(".truth")
    synthetic.as_tracking_folder(sim, truth)
    print(f"video {out}\ncalibration {cal}\nground truth {truth}/")


def cmd_make_dataset(a):
    from . import synthetic

    sim = synthetic.simulate(seconds=a.seconds, seed=a.seed)
    print(synthetic.yolo_dataset(sim, a.out, every=a.every))


def cmd_serve(a):
    import uvicorn

    if a.data:
        os.environ["TACTIQ_DATA"] = a.data
    uvicorn.run("tactiq.api.app:app", host=a.host, port=a.port, reload=False)


def cmd_worker(a):
    from .api import worker

    worker.run_forever(poll=a.poll)


def _print_report(r: dict, folder) -> None:
    rep = r["report"]
    print(rep.get("headline", ""))
    print()
    print(rep.get("summary", ""))
    print()
    for i in r.get("insights", [])[:6]:
        print(f"- [{i['team_name'] if 'team_name' in i else r['teams'][str(i['team'])]['name']}] {i['title']}")
    print(f"\nwritten to {folder}/ (match.json, report.pdf)  writer: {rep.get('writer')}")


def main(argv=None):
    logging.basicConfig(level=os.environ.get("TACTIQ_LOG", "WARNING"))
    p = argparse.ArgumentParser(prog="tactiq", description="TACTIQ AI: tactical analysis of football video")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--teams", help="team names, light shirts first: 'Home,Away'")
        sp.add_argument("--writer", default="auto", choices=["auto", "rules", "llm"],
                        help="who writes the report: rules, an LLM (needs ANTHROPIC_API_KEY) or auto")

    def score(sp):
        sp.add_argument("--goals", help="the real goals, 'seconds:team,...' (team 0 = light shirts); "
                        "replaces goal detection, so the game state is right")
        sp.add_argument("--score", help="score when the clip starts, light shirts first, e.g. '1-0'")

    s = sub.add_parser("analyse", help="video -> tracking, analysis, PDF")
    s.add_argument("video")
    s.add_argument("--calibration", required=True, help="JSON of clicked pitch landmarks (see README)")
    s.add_argument("--out", default="runs/match")
    s.add_argument("--detector", default="yolo", choices=["yolo", "roboflow", "blobs"])
    s.add_argument("--weights", help="YOLO weights, e.g. models/best.pt (default: $TACTIQ_WEIGHTS, models/best.pt, yolo11n.pt)")
    s.add_argument("--device", default="cpu")
    s.add_argument("--imgsz", type=int)
    s.add_argument("--half-time", type=float, help="seconds into the video where the second half starts")
    s.add_argument("--max-frames", type=int)
    s.add_argument("--no-pdf", action="store_true")
    common(s)
    score(s)
    s.set_defaults(fn=cmd_analyse)

    s = sub.add_parser("report", help="analyse a tracking folder again (no video needed)")
    s.add_argument("folder")
    s.add_argument("--half-time", type=float)
    s.add_argument("--no-pdf", action="store_true")
    common(s)
    score(s)
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("demo", help="simulate a match and analyse it, no video or GPU needed")
    s.add_argument("--out", default="runs/demo")
    s.add_argument("--seconds", type=float, default=180)
    s.add_argument("--seed", type=int, default=7)
    common(s)
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("synth-video", help="render a simulated match to mp4, with its calibration and ground truth")
    s.add_argument("--out", default="runs/synthetic.mp4")
    s.add_argument("--seconds", type=float, default=60)
    s.add_argument("--seed", type=int, default=3)
    s.set_defaults(fn=cmd_synth_video)

    s = sub.add_parser("make-dataset", help="YOLO dataset from simulated frames (for smoke-testing training)")
    s.add_argument("--out", default="runs/dataset")
    s.add_argument("--seconds", type=float, default=60)
    s.add_argument("--seed", type=int, default=3)
    s.add_argument("--every", type=int, default=10)
    s.set_defaults(fn=cmd_make_dataset)

    s = sub.add_parser("serve", help="the web dashboard and API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--data", help="where uploads and results go (default ./data or $TACTIQ_DATA)")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("worker", help="process queued matches (for a separate worker container)")
    s.add_argument("--poll", type=float, default=2.0)
    s.set_defaults(fn=cmd_worker)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
