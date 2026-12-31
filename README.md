<img src="docs/animation.svg" width="100%" alt="Players and ball boxed in a camera view of a football pitch, with the same players moving in sync on a flat 2D pitch.">

# TACTIQ AI

Football video in, tactical analysis out. TACTIQ AI finds the players, goalkeepers, referees
and ball in a match video, tracks them, splits the two teams by shirt colour and puts everyone
on a 2D pitch. Then it measures what the teams did: possession, passing networks, shape and
line heights, formations, transitions, first half against second half, and nine possession and
action measures (dangerous possessions, high intensity actions, drives past the defensive line,
recoveries in advantageous positions and more). For coaches it adds a clip library with tags,
comments and playlists you can export as one video, pressing and defensive block analysis,
build-up patterns, drawing on the paused video, and an opponent scouting report across several
matches. A report writer turns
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
docker compose up --build # http://localhost:8100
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
| Possession and actions | Ball in play, shots and goals from the ball's path; possessions; the nine measures in [Possession and action measures](#possession-and-action-measures) | `src/tactiq/tactics/actions.py` |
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
2. Map the pitch. With the pitch model installed (`models/pitch.pt`, see
   [Pitch model](#pitch-model)), this is automatic: the page shows the pitch it finds on any
   second of the clip, and *Analyse with automatic mapping* starts the run. Without it, or if
   you prefer, click at least four pitch markings on the first frame: corners, penalty box
   corners, the centre circle and so on. Six or more, spread across the picture, work better.
   The page shows how far off the fit is in metres and flags a point that looks mislabelled.
   Clicked markings are used in place of the model when both exist.
3. Start the analysis. Progress shows in the match list, and the result opens on the
   **match view**: the video on top and the same moment on a 2D pitch underneath, in sync, with
   a dot per player in team colours and its track number, the ball and its path, a timeline
   with every event, a running event log (passes with who to whom and how far, interceptions,
   regains, counters, box entries) and, for a player you click, the distance run so far and
   the current speed. Nine more tabs follow: overview, positions (heatmaps, average positions,
   shape), passing networks, actions, halves, key events, a 2D replay, the video and the
   report. The exported `match-view.mp4` has the same 2D pitch stacked under the broadcast.

From the command line:

```bash
tactiq analyse match.mp4 --calibration cal.json --weights models/bestfootball.pt --teams "Home,Away" --half-time 2700
tactiq report runs/match            # re-run the analysis on saved tracking, no video needed
tactiq report runs/match --goals "754:0,3120:1" --score 0-0   # with the real goals: seconds into the video, team
```

Goals are detected from the ball, but a camera can miss one. Giving the real goals (team 0 is
the lighter kit) makes the game state behind "convex hull when winning, drawing or losing"
exact. In the web app the same goes in `PATCH /api/matches/{id}` as
`{"score": {"start": [0, 0], "goals": [[754, 0], [3120, 1]]}}`, before the analysis runs.

`cal.json` looks like this, with landmark names from `GET /api/landmarks`
(for example `corner_top_left`, `halfway_top`, `left_box_top_front`, `centre_spot`).
Several keyframes follow a moving camera.

```json
{"image_size": [1920, 1080],
 "keyframes": [{"frame": 1, "points": {"corner_top_left": [212, 318], "halfway_top": [960, 290]}}]}
```

### Detection weights

The repo ships the project's own YOLO11n detector, `models/bestfootball.pt` (12 classes, trained at 1280 px; validation mAP50 0.453, mAP50-95 0.302). It is picked up without `--weights`; other weights can go at `models/best.pt` or be named in `TACTIQ_WEIGHTS`. On a CPU it takes about 0.1 s a frame. Class names are read from the
weights and mapped by name, so a model trained on mixed datasets works as it is. A model with
the classes `Arbitre, Ballon, Football, Gardien, Joueur, Player, ball, big, person, player,
refere, score` maps onto player, goalkeeper, referee and ball; `big` and `score` are dropped,
and non-maximum suppression runs across classes so one player keeps one box. Without your
weights, Ultralytics' COCO `yolo11n.pt` is used, which sees people and the ball only, so
referees count as players. `--detector roboflow` uses a hosted Roboflow model instead and
needs `ROBOFLOW_API_KEY`.

With a model that labels referees and goalkeepers itself (yours does), referees never join a
team, goalkeepers are tracked apart and given the team whose goal they guard, and the shirt
colours of the remaining players are split into exactly two teams. Each tracked player keeps
the team most of its frames voted for.

### Pitch model

The pitch is found automatically by the ready-made keypoint and line models of
[No Bells, Just Whistles](https://github.com/mguti97/No-Bells-Just-Whistles), trained on
SoccerNet-Calibration. No training is needed: the Docker build downloads the two weight files
(2 x 265 MB, checked by sha256) into `models/nbjw/`, or run `python scripts/fetch_nbjw.py`. Each
frame read gives a full camera, and the pitch plane gives the homography. On a 4-core CPU it
takes about 6 s a frame, so it reads one frame every 2 s by default (`TACTIQ_PITCH_EVERY_S`).
Its code is in `src/tactiq/vision/nbjw/` under GPL-2.0, as its `NOTICE.md` explains.

Alternatively, `models/pitch.pt` is a YOLO11 pose model with 32 pitch keypoints (corners, box corners,
penalty spots, the halfway line, the centre circle). Train it on a free Kaggle GPU with
[`notebooks/train_pitch_keypoints.ipynb`](notebooks/train_pitch_keypoints.ipynb), on
[football-field-detection](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)
(Roboflow Universe, CC BY 4.0). The notebook first checks that the dataset's keypoint order
matches `src/tactiq/vision/pitch_model.py`. Put the downloaded `pitch.pt` in `models/`, or name
it in `TACTIQ_PITCH_WEIGHTS`.

During a run the model reads one frame a second (`TACTIQ_PITCH_EVERY_S`). Each frame with four
or more keypoints that fit a camera within 1.5 m becomes a keyframe, and the frames between are
interpolated, so a panning camera is followed. `GET /api/matches/{id}/pitch.jpg?t=` draws the
found keypoints and the whole pitch back onto a frame, to check the mapping.

Keys are read from the environment only. For Docker, copy `.env.example` to `.env`, which is
git-ignored.

## Possession and action measures

Nine measures, with the definitions and thresholds as given. All of them are in `match.json`
under `match.actions` (and per half), on the dashboard's Actions tab and on their own page of
the PDF. Positions are mirrored per half so each team always attacks the same way.

| Measure | Definition used |
|---|---|
| Players per possession | Distinct players who touch the ball in one possession, counting the player who wins it and the one who loses it. A possession ends when the other team touches the ball or the ball goes dead. |
| Dangerous possessions | Possessions that end with an unblocked shot on goal, scored or not, or that lead to an own goal. |
| Convex hull area | Area of the outfield players' convex hull, goalkeeper left out. Median of two samples a second, ball in play, with and without the ball and by game state (winning, drawing, losing). |
| High intensity actions | Runs above 28 km/h covering at least 10 m, ball in play, with or without the ball. Count, total distance and average distance per action. |
| Rivals overtaken by pass | Opponents ahead of the ball when a completed forward pass is played and behind it when it is received. Also the distance from the receiver to the nearest opponent at that moment. |
| Drives past the defensive line | Carries that move past at least two opponents, at least one a defender; in the defensive third one opponent is enough if it is a defender. The carrier averages over 15 km/h or peaks over 21 km/h. |
| High-impact actions | Carries of at least 10 m and 3 s that end in the opponent's half and are followed by a shot on goal (or the post) within 10 s. |
| Distance after losing possession | Distance each player covers in the 5 s after the team loses the ball; the team figure is the total for all players. |
| Recoveries in advantageous positions | Recoveries where the opponents between the ball and the goal being attacked are no more than the recovering team's players there. |

Choices the definitions leave open, made here:

- **Defender:** one of the opponent's back line, taken as its deepest outfield players. How many
  comes from the detected formation's first number (4 when there is none).
- **Recoveries:** goalkeepers are left out on both sides. A recovering player counts as "there"
  if level with the ball or ahead of it (1 m of slack).
- **Shots** are found from the ball: at least 17 m/s, heading for goal from within 35 m, on a
  line that crosses the goal line within 9 m of the centre, and not next touched by a team-mate.
  The outcome is a goal (the ball crosses between the posts), saved (the opposition keeper
  touches it next), blocked (an outfield opponent touches it next) or wide (the ball goes out).
- **Ball in play** is broken only by the ball leaving the pitch, from the moment it is 0.5 m
  past a line until the next touch. A whistle for a foul or offside is not seen, so the ball
  counts as in play during those stoppages.
- **Game state** comes from detected goals unless you give the real ones (`--goals`, or
  `score` in the API). Before a clip that starts mid-match, give the score too (`--score`).

### How far each one can be trusted from video

Tested on simulated matches, where the truth is known, in two ways: the measures computed from
the inferred events against the same measures computed from the simulator's own events (who had
the ball, when it was dead, every shot), and the whole video path on a 70-second rendered clip.

| Measure | From video | Why |
|---|---|---|
| Convex hull area | Good with a wide camera | Plain geometry, within 5% of the truth in simulation. It needs at least 8 outfielders in view, so a broadcast camera that follows the ball gives fewer samples and smaller areas. By game state is only as good as the score. |
| High intensity actions | Good with a wide camera | Within one or two runs of the truth in simulation. On the rendered video one team came out at 19 runs against a true 18, the other at 5 against 10: when a track breaks mid-sprint, both halves can fall under 10 m. Speed also depends on the calibration. |
| Distance after losing possession | Fair | Players off camera add nothing, so the team total runs low (175 m against 207 m on the rendered video). The per-player average holds up better. |
| Rivals overtaken by pass | Fair | Rests on pass detection (about 90% recall and precision in simulation) and on seeing the opponents at both ends of the pass. |
| Players per possession | Fair | Close to the truth in simulation (within 0.3 players). A player whose track breaks counts twice, and quick one-touch exchanges can be missed. |
| Recoveries in advantageous positions | Fair | Needs every outfield player ahead of the ball. An opponent off camera near their goal makes a recovery look more advantageous than it was. |
| Drives past the defensive line | Weak | Needs the whole back line in view and a clean carry by one track. Rare events, so a single miss moves the count. |
| Dangerous possessions | Weak | Rests on shot detection. In simulation 8 of 9 shots were found with the right outcome (the miss was a blocked shot). On the rendered video the one shot was missed: the ball was lost at shot speed. |
| High-impact actions | Weak | Needs both a clean carry and a detected shot. |

What video alone cannot give:

- **Ball height.** The pitch is flat, so a lob, a header and a shot over the bar look the same as
  one along the ground. "On target" assumes the ball would pass under the bar.
- **The score.** Goals are detected only when the camera shows the ball crossing the line; give
  the real goals for an exact game state.
- **Stoppages for fouls and offside,** as above.
- **Who is the goalkeeper,** when the detector has no goalkeeper class. Then the deepest player
  well behind the rest, near their own goal, is taken as the keeper.

## Coach tools

Five tools built on top of the analysis, for team analysis and the team meeting.

| Tool | Where | What it does |
|---|---|---|
| Live event coding | Match page, **Tagging** tab | A code window of buttons, each with a keyboard key, its own lead and lag (seconds kept before and after) and a colour. Press one while the video plays and the event is saved for the team picked with 1 or 2; "start / stop" buttons record a stretch, such as a possession. Edit any coded event (name, team, player, start and end, tags, comment), see them on a timeline under the video, and export every event of the match as CSV. The buttons are shared by every match; edit them in the tab. Coded events appear in the Clips tab under "Coded" and go into playlists like any clip. Keys: space plays or pauses, the arrows move 2 s, comma and full stop step one frame. |
| Player and speed labels | **Labels** and **Speed ≈** on the match video, the code window | Each tracked player's number over their head, moving with them, and a speed estimate where the pitch mapping supports one (see below). |
| Per-player performance | Match page, **Players** tab | One row per tracked player: minutes, distance, metres per minute, high-speed running, sprints, top speed (estimate), touches, passes and completion, progressive passes, passes received, balls lost, interceptions, recoveries, high-intensity runs, drives, shots. Sortable, with the leaders on top. |
| Clip library | Match page, **Clips** tab | Every moment of a type, back to back: balls lost (filter by own half or the opponent's), won back within 5 s, beat the press, build-ups from the back, final-third and box entries, shots, goals, recoveries, interceptions, drives, progressive passes and carries, counter-attacks, high-intensity runs. Tag clips, add comments, mark your own clip at any moment, add clips to playlists. |
| Playlists | **Clips & playlists** page | Clips from any matches in your order, with a note on each. Play them in the browser, download the list as CSV, or **make one video**: an MP4 with a title card before each clip and a 4-second still on every drawing made inside a clip (1280x720, no sound; 20 minutes at most). |
| Pressing and defensive block | Match page, **Pressing** tab, and the PDF | Block height (back, midfield and front lines from the team's own goal, high/mid/low share), length, width and the gaps between lines, by where the ball is; opponent touches under pressure; PPDA; balls lost and how fast they were won back; pressed possessions and where the press was broken (pass or carry, which lane), drawn on the pitch. |
| Build-up patterns | Match page, **Build-up** tab, and the PDF | Passing networks by phase (own third, middle third, final third); forward metres by passing against carrying; progressive passes and carries; build-ups from the own third and how far they got; final-third and box entries by lane and by pass or carry, drawn on the pitch. |
| Drawing on the video | **Draw** on the match video and in the clip player | Pause, then draw arrows, dashed runs, lines, zones, areas, player rings, spotlights, player labels, free pen and text in five colours. Click a player with Player, Spotlight or Label and the shape is tied to them: when the drawing is set to show for 3, 5 or 8 s while playing, rings, spotlights and labels follow the player as the video moves, and a label shows their live speed estimate. Otherwise the video stops at the drawing. The server renders each drawing as a picture, and the playlist video shows them. |
| Opponent scouting | **Scouting** page | Pick a team and the analysed matches it played (teams are matched by the names you give them on each match). One report: habits with the numbers behind each, how to play against them, numbers by match with the median, where they lose the ball, where their press is beaten and how they attack, all turned so they attack left to right. PDF download. |

How the measures are defined:

- **Block:** sampled 5 times a second while the opponent has the ball. Back line = mean depth of
  the 4 deepest outfielders, front line = the 2 most advanced. High block when the back line is
  40 m or more from the team's own goal, low under 25 m.
- **Under pressure:** an opponent is on the ball and the nearest defender is within 5 m of it.
- **PPDA:** opponent passes in their own 60% of the pitch, divided by the team's interceptions
  and duels won there. Lower means more pressing.
- **Won back:** time from losing the ball in play to having it again, if that happens before
  the ball goes dead. Losses in the last 10 s of a clip are left out of the percentages.
- **Pressed possession / press broken:** an opponent possession that starts in its own half with
  the ball under pressure in its first 4 s. It is broken when the ball then gets 20 m further
  and into the pressing team's half; the pass or carry that took it there is where.
- **Thirds and lanes:** thirds are 35 m bands from the team's own goal line; lanes are thirds of
  the width, left and right as the attacking team sees them.
- **Build-up:** a possession that starts in the team's own third. It "starts long" when its first
  pass travels 30 m or more.
- **Scouting habits** are plain rules over the median of the matches (for example "Defends in a
  high block" when the median back line is 40 m or more), each shown with its evidence. One
  match is a sample, and the report says so.

- **Speed labels:** from the pitch-mapped positions, smoothed over about half a second. A label
  shows a speed only in wide camera shots, after 1.5 s of unbroken mapping (and not in the 0.4 s
  at either end of it), under the 12 m/s glitch cap, and only when the calibration's mean
  reprojection error is 1.5 m or less; otherwise the label shows the player alone and the page
  says why. On a simulated match with perfect tracking the label was within 0.4 km/h of the true
  speed (median; 1.3 km/h at the 90th percentile); real footage adds detection and mapping error
  that has not been measured. Speeds are shown with "≈" as estimates.
- **Per-player table:** players are tracker ids, not shirt numbers, and tracks under 20 s are left
  out. A top speed measured over less than a minute is shown in grey.

Limits: the ball has no height, so a ball over the press and a pass along the ground look alike;
pressure is distance only, not body shape or speed of approach; build-up and pressing rest on
passes inferred from who is nearest the ball, so they share the trust ratings above.

Tags, comments, your own clips, playlists and drawings live in the database, keyed by match and
clip id, so they survive running the analysis again. **Matches analysed before the coach tools**
show an "Update the analysis" button: it reruns only the analysis and the PDF from the tracking
already saved (`POST /api/matches/{id}/reanalyse`), a minute or two instead of a full run.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | status |
| GET, POST | `/api/matches` | list matches, upload a video |
| GET, PATCH, DELETE | `/api/matches/{id}` | one match; rename teams, set the half-time split or the real score; delete |
| GET | `/api/landmarks` | pitch landmark names and positions |
| GET | `/api/matches/{id}/pitch.jpg?t=` | a frame with the pitch keypoints the model finds and the pitch drawn back on |
| GET | `/api/matches/{id}/frame.jpg` | first frame, for calibration |
| PUT | `/api/matches/{id}/calibration` | save clicked landmarks, returns the fit error |
| POST | `/api/matches/{id}/process` | start the analysis |
| GET | `/api/matches/{id}/analysis` | the full `match.json` |
| GET | `/api/matches/{id}/files/{name}` | `annotated.mp4`, `report.pdf`, `pitch.csv` and the other outputs |
| POST | `/api/matches/{id}/reanalyse` | rerun only the analysis and the PDF from the saved tracking |
| GET, POST | `/api/matches/{id}/clips` | the clip library (clips, types, your tags); mark your own clip |
| PUT, DELETE | `/api/matches/{id}/clips/{clip_id}` | save tags and a comment; delete your clip or clear the note |
| GET, POST | `/api/playlists` | list, create |
| GET, PATCH, DELETE | `/api/playlists/{id}` | one playlist: rename, reorder, notes, delete |
| POST, GET | `/api/playlists/{id}/export`, `/export.mp4`, `/export.csv` | make the playlist video, download it, the clip list |
| GET, POST | `/api/matches/{id}/drawings` | drawings on the match video |
| PATCH, DELETE | `/api/matches/{id}/drawings/{did}` | edit or delete one; `.png` renders it on its frame |
| PATCH | `/api/matches/{id}/clips/{clip_id}` | edit a coded event or your own clip (times, name, team, player, tags, comment) |
| GET | `/api/matches/{id}/events.csv` | every event of the match, coded and found, as CSV |
| GET, PUT | `/api/code-window` | the code window's buttons |
| GET | `/api/matches/{id}/video-tracks` | players in the picture with speed estimates, for labels and moving drawings |
| GET | `/api/scouting/teams` | team names across analysed matches, with their matches |
| GET | `/api/scouting/report?matches=3:0,5:1` | scouting report (match id : side); `report.pdf` for the PDF |

The match table is also the job queue (`SKIP LOCKED` on PostgreSQL). `tactiq serve` runs a
worker thread inside the server; with `TACTIQ_WORKER=external`, `tactiq worker` runs in its own
process, as in `docker-compose.yml`.

## Hosting on your own server

`.github/workflows/deploy-vps.yml` copies the repo to the Contabo VPS over SSH and starts
`docker-compose.yml` there, on every push to main or by hand from the Actions tab. It needs the
repository secret `VPS_PASSWORD`. The site is then at `http://144.91.92.37:8100`; set the repository
variable `TACTIQ_PORT` to publish on another port.

## Hosting: API on Render's free plan, website on Vercel

The analysis takes minutes of CPU time, more than Vercel's functions allow, so the work is split:

- **API and model on Render** (free web service: 512 MB of memory, 0.1 CPU, no card needed).
  `render.yaml` is a Blueprint that builds `deploy/Dockerfile`, which serves the API and the
  dashboard on one address, `https://tactiq-ai.onrender.com` or whatever name Render gives it.
- **Website on Vercel**: import this repo, set the root directory to `web`, and set
  `VITE_API_URL` to the Render address. `web/vercel.json` holds the build settings. The API
  allows calls from `*.vercel.app` and localhost; add a custom domain with `TACTIQ_CORS_ORIGINS`.

To fit in 512 MB the server leaves PyTorch and scikit-learn out:

- the detector is `models/bestfootball-960.onnx`, your `bestfootball.pt` exported for ONNX Runtime
  with a 544 x 960 input (`python scripts/export_onnx.py models/bestfootball.pt 960`). At 1280 the ONNX
  export gave the same boxes as PyTorch; the smaller input may miss the smallest, farthest players. Pass a `.onnx` file in `TACTIQ_WEIGHTS`, or `TACTIQ_DETECTOR=onnx`, to use it anywhere;
- `pip install ".[onnx,llm]"` installs the API without PyTorch or Ultralytics;
- team colours use a small built-in k-means in place of scikit-learn's.

Measured peak with these settings: about 400 MB for an upload, an analysis and a detection preview.

A 0.1 CPU is slow (about a second a frame), so the server runs in light mode: it analyses the first
`TACTIQ_MAX_SECONDS` (15) of a clip at `TACTIQ_TARGET_FPS` (5) frames a second, scaled down to
`TACTIQ_MAX_WIDTH` (960) pixels wide, and takes uploads up to `TACTIQ_MAX_UPLOAD_MB` (100). The
clicked landmarks are scaled with the video, so calibrate on the full-size frame as usual.
Render's free service sleeps after 15 minutes without visits and takes about a minute to wake; the
website shows a notice while it wakes. Its disk is wiped on every restart, sleep or deploy, so
uploaded matches do not last. For a quick look at the model, the calibration page has
**Check what the model sees**: one frame with the detector's boxes, class names and confidences,
with no calibration needed (`GET /api/matches/{id}/detect.jpg?t=`).

`space/` and `scripts/make_space.sh` build the same app as a Hugging Face Docker Space instead;
Hugging Face now asks for a PRO plan to run a Docker Space on its free CPU.

## What has been tested, and what has not

Everything so far ran on synthetic data with known ground truth. `pytest` runs 41 tests:

- **Passing:** on a simulated two-minute match, the completed passes found from player and ball
  positions match the true ones with at least 90% recall and 90% precision.
- **Possession:** within 5 points of the truth.
- **Halves:** the simulation moves one team's block higher after the break. The analysis
  measures that change and reports it as an insight with its numbers.
- **Possession and actions:** on a simulated five-minute match with shots, goals, sprints and
  dribbles, ball in play agrees with the truth in over 97% of frames, both goals' times and
  teams are found, and shots are found with their outcome at 75% recall and 90% precision or
  better. Each measure computed from the inferred events stays close to the same measure
  computed from the simulator's own events. Small hand-built cases pin each definition: 10.4 m at
  28.8 km/h counts and 8.8 m does not, a run during a dead ball does not count, an own goal makes
  a possession dangerous, the defensive-third rule for drives, the speed rule, the hull without
  the keeper.
- **Video path:** a simulated match is drawn as a 70-second video from a fixed camera and goes
  through detection, ByteTrack, team split, calibration, analysis and the PDF. Positions land
  0.50 m from the truth (median; 0.86 m at the 90th percentile), 93% of player detections get
  the right team, the ball is found in 92% of frames, and possession comes out at 42.6% against
  a true 36.0%.
- **API:** upload, calibration checks, background processing, the analysis, the PDF and deletion.
- **Coach tools** (`tests/test_coach.py`, 18 tests): the simulation's designed change (one team
  defends 8 m higher after the break) shows in the pressing block height; pressing, PPDA,
  regains and press-broken counts agree with each other; build-up entries are found on a hand-made
  ball path (final third, then box, by a carry, centre lane); clips have unique ids and windows
  inside the video; scouting medians, turned positions and the PDF; drawings are cleaned and
  drawn; the playlist video comes out at the right length with title cards and a drawing still;
  clip notes, own clips, playlists, drawings, scouting and the analysis update through the API.
  `tests/test_tagging.py` (9 tests): player positions in the picture and speed labels against
  the simulation's truth, no speeds with a loose mapping or outside wide shots, the per-player
  table, the code window, coded events, editing and the events CSV, drawings tied to a player,
  and upgrading an older database.
  Not tested: how well pressing, build-up and speed labels match a human analyst or GPS on real
  footage, and the dashboard pages in a browser.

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
- **Track fragmentation:** in the 70-second synthetic video, 23 people produced 174 tracks.
  Team-level numbers hold up; per-player numbers over a long match need re-identification.
- **Pitch mapping** from the keypoint model has not been measured on real matches yet, and its
  training set is small (317 images). Close-ups with few markings in view give no keyframe and
  are bridged from the frames around them. Clicking the markings remains as a fallback.
- **Shots, goals and the measures built on them** (dangerous possessions, high-impact actions)
  come from a flat ball path; see [How far each one can be trusted from video](#how-far-each-one-can-be-trusted-from-video).
  Give the real goals when you have them.

## Project layout

```
src/tactiq/
  vision/      detectors, tracking, teams, calibration, overlays
  tactics/     metrics, passing, shape, actions (possessions, shots and the nine measures),
               pressing (block, pressure, PPDA, regains, press broken), buildup (phases, entries), players
  analysis/    match (orchestration), events, insights, writer, clips, scouting, video_tracks (labels)
  report/      figures and PDF, drawing (telestration pictures), playlist_video (MP4 export)
  api/         FastAPI app, database and job queue, worker, coach (clips, coding, playlists, drawings, scouting)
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
OpenCV, ONNX Runtime, FastAPI, SQLAlchemy, React and ReportLab.

Ball actions and the accuracy check use **SoccerTrack v2** (Scott, Uchida, Kuroda, Kim and Fujii,
2025, [arXiv:2508.01802](https://arxiv.org/abs/2508.01802); data CC BY 4.0, code MIT). The pitch
keypoint fallback is "No Bells, Just Whistles" (GPL-2.0), trained on SoccerNet-Calibration.

MIT licence.

## Training notebooks (Kaggle, free T4)

| Notebook | What it makes |
| --- | --- |
| `notebooks/train_detector_4class.ipynb` | `bestfootball.pt`: one clean player / goalkeeper / referee / ball model at 1280 px, with ball tiles; optional SoccerTrack v2 tiles |
| `notebooks/retrain_pitch_pseudolabels.ipynb` | `pitch.pt`: the YOLO11n-pose pitch model retrained on your clips, labelled by the SoccerNet model |
| `notebooks/soccertrack_ball_actions.ipynb` | `ball_actions.pt`: 12 ball actions spotted from tracking data; turns on Ball actions and adds its shots |
| `notebooks/soccertrack_eval.ipynb` | how far off our tracking, IDs, pitch positions and teams are, with `scripts/eval_soccertrack.py` |

Keys go in Kaggle Secrets only (`ROBOFLOW_API_KEY`, `HF_TOKEN`, `GH_TOKEN`).


## FBref data collection

TACTIQ AI includes an optional FBref season-data collector for authorized use.
It retrieves player and team season tables and can also save the competition
schedule. The collector keeps raw exports separate from normalized exports.

Install the optional dependencies:

    pip install -e ".[fbref]"

Collect Premier League player and team season statistics for 2025/26:

    python -m tactiq.data_collection --league "ENG-Premier League" --season "2025-26"

Collect several supported competitions and include the match schedule:

    python -m tactiq.data_collection --league "ENG-Premier League" --league "ESP-La Liga" --season "2025-26" --include-schedule

Supported competition identifiers are available from SoccerData's FBref
adapter. The initial defaults are the Premier League, La Liga, Bundesliga,
Serie A and Ligue 1. Supported season-stat categories are standard, shooting,
keeper, playing_time and misc.

Exports are written under data/fbref/raw/ and data/fbref/processed/;
SoccerData's request cache is stored under data/cache/fbref/. The repository
ignores data/, so collected data and cache files are not committed.

### Searching players and teams

The Players and Teams pages read two sources.

**football-data.org.** Add your API token as the repository secret `FOOTBALL_DATA_TOKEN`
(Settings > Secrets and variables > Actions); the deploy passes it to the server in a
root-only file, never in the code or the logs. The server then fetches, for the free plan's
12 competitions, the teams, league tables and fixtures and results (scores are delayed on the
free plan), one request every 6.5 seconds to stay inside the limit of 10 a minute. It keeps
them in `$TACTIQ_DATA/footballdata/cache.json` and refreshes them every 12 hours. Squads and
top scorers are in football-data.org's paid Deep Data plan: they are asked for, and when the
API refuses, the Players page says so instead of failing. Per-player stats (minutes, xG,
passes, tackles) come from FBref files. Locally: `FOOTBALL_DATA_TOKEN=... tactiq serve`.

**FBref files.**

The Players and Teams pages search the collector's files and show a profile for each
player or team: matches, minutes, goals, assists, expected goals, shots, cards and every
other column of every table, season by season, plus a team's squad. The server never
contacts FBref; it only reads files:

- on your own computer, `tactiq serve` reads `data/fbref/processed/` directly (or the
  folders in `$TACTIQ_FBREF_DIR`), so a league shows up as soon as you have collected it;
- on the server, send the files after collecting them:

      python -m tactiq.stats.upload data/fbref/processed --url http://144.91.92.37:8100

  or use Import on the Players page with the CSV files (or a zip of the processed folder).
  Imported files are kept in the server's data volume under `imports/fbref/`.

**Access and usage:** run this collector only where your written authorization
and the applicable FBref/Sports Reference terms permit automated collection
and the intended downstream use. Respect any rate limits and access conditions
in your authorization. Do not commit credentials, session cookies or private
access tokens.
