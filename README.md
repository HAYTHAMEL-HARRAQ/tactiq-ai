# TACTIQ AI

Football video in, tactical analysis out. TACTIQ AI finds the players, goalkeepers, referees
and ball in a match video, tracks them, splits the two teams by shirt colour and puts everyone
on a 2D pitch. Then it measures what the teams did: possession, passing networks, shape and
line heights, formations, transitions, first half against second half. A report writer turns
the numbers into plain findings, each tied to the measurement behind it, and the dashboard
exports everything as a PDF.

![Passing networks from the demo match](docs/networks.png)

## Quickstart

No video or GPU needed. This simulates a three-minute match and analyses it:

```bash
pip install -e . && tactiq demo
```

It writes `runs/demo/match.json` and `runs/demo/report.pdf` ([sample report](docs/sample-report.pdf)).

The dashboard, with real video support:

```bash
make install serve        # http://127.0.0.1:8000, SQLite and uploads in ./data
```

Or with PostgreSQL and a separate worker:

```bash
docker compose up --build # http://localhost:8000
```

## How it works

```
video ─► detect (YOLO) ─► track (ByteTrack) ─► teams (k-means on shirt colour)
      ─► homography to a 105 x 68 m pitch ─► tracking tables
      ─► tactical engine ─► key events + insights ─► report writer ─► dashboard / PDF
```

| Engine | What it does | Code |
|---|---|---|
| Computer vision | YOLO detection with classes mapped by name; ByteTrack; team split by k-means on torso colour in Lab space; goalkeepers given to the team defending their end; camera calibration from clicked pitch landmarks, interpolated between keyframes for a panning camera | `src/tactiq/vision/` |
| Tactical | Speed, distance, high-speed running and sprints; possession from ball control; passes, interceptions and duels; passing networks; team length, width, defensive line height and the gaps between lines, with and without the ball; formations; transitions; pitch control | `src/tactiq/tactics/` |
| AI analysis | Key events (regains, high regains, counters, long and progressive passes, long spells on the ball); strengths, weaknesses and half-time changes, each with its evidence; a written report | `src/tactiq/analysis/` |
| Web platform | FastAPI, background processing, PostgreSQL or SQLite, React + TypeScript dashboard, PDF export | `src/tactiq/api/`, `web/`, `src/tactiq/report/` |

Each half is mirrored so the first team always attacks left to right. Teams switch ends at half
time, and without this the numbers would mix both directions.

### The report writer

Two writers fill the same structure: headline, summary, the two halves, each team's strengths,
weaknesses and advice, and the key moments.

- **Rules** (the default): fixed thresholds over the measurements. Always available, always the same.
- **LLM**: Claude, given only the measured facts and asked for a JSON report. It runs when
  `ANTHROPIC_API_KEY` is set, or with `--writer llm` after `ant auth login`. If the call fails
  for any reason, the rule-based report is used and `match.json` says why.

Every insight shown in the dashboard and the PDF carries the measurement and threshold it rests
on, so a finding can always be checked against the data.

![Heatmaps from the demo match](docs/heatmaps.png)

## Using a real video

1. Upload the video in the dashboard. The lighter kit becomes the first team; you can rename both.
2. Click at least four pitch markings on the first frame: corners, penalty box corners, the
   centre circle and so on. Six or more, spread across the picture, work better. The page shows
   how far off the fit is in metres and flags a point that looks mislabelled.
3. Start the analysis. Progress shows in the match list, and the result opens in eight tabs:
   overview, positions (heatmaps, average positions, shape), passing networks, halves, key
   events, a 2D replay, the annotated video and the report.

From the command line:

```bash
tactiq analyse match.mp4 --calibration cal.json --weights models/best.pt --teams "Home,Away" --half-time 2700
tactiq report runs/match            # re-run the analysis on saved tracking, no video needed
```

`cal.json` looks like this, with landmark names from `GET /api/landmarks`
(for example `corner_top_left`, `halfway_top`, `left_box_top_front`, `centre_spot`).
Several keyframes follow a moving camera.

```json
{"image_size": [1920, 1080],
 "keyframes": [{"frame": 1, "points": {"corner_top_left": [212, 318], "halfway_top": [960, 290]}}]}
```

### Detection weights

Put your weights at `models/best.pt`, or set `TACTIQ_WEIGHTS`. Class names are read from the
weights and mapped by name, so a model trained on mixed datasets works as it is. A model with
the classes `Arbitre, Ballon, Football, Gardien, Joueur, Player, ball, big, person, player,
refere, score` maps onto player, goalkeeper, referee and ball; `big` and `score` are dropped,
and non-maximum suppression runs across classes so one player keeps one box. Without your
weights, Ultralytics' COCO `yolo11n.pt` is used, which sees people and the ball only, so
referees count as players. `--detector roboflow` uses a hosted Roboflow model instead and
needs `ROBOFLOW_API_KEY`.

Keys are read from the environment only. For Docker, copy `.env.example` to `.env`, which is
git-ignored.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | status |
| GET, POST | `/api/matches` | list matches, upload a video |
| POST | `/api/demo` | queue a simulated match |
| GET, PATCH, DELETE | `/api/matches/{id}` | one match, rename teams, delete |
| GET | `/api/landmarks` | pitch landmark names and positions |
| GET | `/api/matches/{id}/frame.jpg` | first frame, for calibration |
| PUT | `/api/matches/{id}/calibration` | save clicked landmarks, returns the fit error |
| POST | `/api/matches/{id}/process` | start the analysis |
| GET | `/api/matches/{id}/analysis` | the full `match.json` |
| GET | `/api/matches/{id}/files/{name}` | `annotated.mp4`, `report.pdf`, `pitch.csv` and the other outputs |

The match table is also the job queue (`SKIP LOCKED` on PostgreSQL). `tactiq serve` runs a
worker thread inside the server; with `TACTIQ_WORKER=external`, `tactiq worker` runs in its own
process, as in `docker-compose.yml`.

## What has been tested, and what has not

Everything so far ran on synthetic data with known ground truth. `pytest` runs 21 tests:

- **Passing:** on a simulated two-minute match, the completed passes found from player and ball
  positions match the true ones with at least 90% recall and 90% precision.
- **Possession:** within 5 points of the truth.
- **Halves:** the simulation moves one team's block higher after the break. The analysis
  measures that change and reports it as an insight with its numbers.
- **Video path:** a simulated match is drawn as a 70-second video from a fixed camera and goes
  through detection, ByteTrack, team split, calibration, analysis and the PDF. Positions land
  0.49 m from the truth (median; 0.87 m at the 90th percentile), 94% of player detections get
  the right team, the ball is found in 90% of frames, and possession comes out at 77.4% against
  a true 74.2%.
- **API:** upload, calibration checks, background processing, the analysis, the PDF and deletion.

Not tested yet:

- **Real match video.** The synthetic video uses a simple colour-blob detector in place of YOLO.
  On real footage the same pipeline runs with YOLO, and detection quality will decide how good
  everything after it is. Occlusions, camera cuts, replays and close-ups are not in the test.
- **Your own YOLO weights and the stock YOLO model** have not been run in this repo yet.
- **The Docker images** have not been built yet; `docker-compose.yml` passes `docker compose config`.
- **PostgreSQL**: the tests use SQLite.
- **The LLM writer** was tested with a stand-in client, not a live API call.

## Known limits

- **Formations** are the weakest measure. From depth alone, 4-3-3 and 4-3-1-2 (or 4-4-2 and
  4-4-1-1) can look alike. On the synthetic video both teams came out as 4-3-1-2 against a true
  4-4-2 and 4-3-3. When tracks are too broken to average per player, an identity-free method
  based on depth order is used instead. Treat the formation as a hint.
- **Track fragmentation:** in the 70-second synthetic video, 23 people produced 158 tracks.
  Team-level numbers hold up; per-player numbers over a long match need re-identification.
- **Calibration** is manual. A broadcast camera that pans needs a keyframe every time the view
  changes a lot; automatic pitch-line detection would remove that step.

## Project layout

```
src/tactiq/
  vision/      detectors, tracking, teams, calibration, overlays
  tactics/     metrics, passing, shape
  analysis/    match (orchestration), events, insights, writer
  report/      figures and PDF
  api/         FastAPI app, database and job queue, worker
  synthetic.py simulated matches, rendered video, YOLO datasets
  pipeline.py  video -> tracking -> analysis -> PDF
  cli.py       the `tactiq` command
web/           React + TypeScript dashboard (Vite)
tests/
```

## Later

For one match at a time, the database queue is enough. For live feeds or many matches at once,
Kafka (frames or detections as a stream) and Spark (season-level numbers across many matches)
are the natural next steps. Neither is needed to analyse a match.

## Credits

The tracking and tactical metrics grew out of my earlier project, BALDCRO, and were extended
here with kit colours, goalkeeper assignment, passing, shape, events, insights, the report and
the web platform. Built with Ultralytics YOLO, ByteTrack (Roboflow `trackers`), Supervision,
OpenCV, scikit-learn, FastAPI, SQLAlchemy, React and ReportLab.

MIT licence.
