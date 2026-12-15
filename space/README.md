---
title: TACTIQ AI
emoji: ⚽
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Football match video in, tactical analysis and report out
---

# TACTIQ AI

Upload a football clip, click four or more pitch landmarks on its first frame, and TACTIQ AI
detects and tracks the players and the ball with its own YOLO11n model (`models/bestfootball.pt`),
splits the two teams, maps everyone onto the pitch and writes the analysis: possession, passing
networks, shape, formations, the nine possession and action measures, and a PDF report.
"Try the demo" runs the same analysis on a simulated match without any video.

This Space runs on a free CPU, so it works in light mode:

- only the first 60 seconds of an upload are analysed (`TACTIQ_MAX_SECONDS`);
- frames are thinned to about 12.5 a second (`TACTIQ_TARGET_FPS`);
- uploads are capped at 200 MB (`TACTIQ_MAX_UPLOAD_MB`).

A one-minute clip takes a few minutes. Matches are stored on the Space's own disk, which is
wiped when the Space restarts or goes to sleep, so download the PDF you want to keep.

Reports are written by rules. For reports written by Claude, add `ANTHROPIC_API_KEY` as a
secret in the Space settings; it is read from the environment only.

Source and full documentation: the tactiq-ai repository.
