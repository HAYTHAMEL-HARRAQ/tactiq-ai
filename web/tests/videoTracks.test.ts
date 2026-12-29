// npm test (node --experimental-strip-types --test tests/*.test.ts)
import assert from "node:assert/strict";
import { test } from "node:test";
import { playersAt } from "../src/videoTracks.ts";

const vt = (frames: (number | null)[][]) => ({
  video_fps: 25, fps: 10, width: 1280, height: 720,
  tracks: [{ id: 7, team: 0, role: "player" }, { id: 8, team: 1, role: "player" }],
  frames,
  speed: { shown: true, why: null, calibration_error_m: 0.3, rule: "" },
});
const row = (t: number, x = 0.5) => [t, 0, x, 0.6, 0.05, 20, 1, 0.3, 0.6, 0.05, null];

test("players glide between consecutive moments", () => {
  const seen = playersAt(vt([row(1.0, 0.5), row(1.1, 0.6)]), 1.05);
  assert.equal(seen.length, 2);
  assert.ok(Math.abs(seen[0]!.x - 0.55) < 1e-9);
});

test("an empty moment (close-up, replay) shows no one", () => {
  const data = vt([row(1.0), [1.1], [1.2], [1.3], row(1.4)]);
  assert.equal(playersAt(data, 1.15).length, 0);
  assert.equal(playersAt(data, 1.25).length, 0);
  assert.equal(playersAt(data, 1.4).length, 2); // back at the next wide shot
});

test("older saved files: a gap in the moments shows no one", () => {
  const data = vt([row(1.0), row(1.1), row(9.0)]);
  assert.equal(playersAt(data, 1.12).length, 2); // just after the last moment
  assert.equal(playersAt(data, 3.0).length, 0); // in the gap: the labels from 1.1 s don't stay
  assert.equal(playersAt(data, 8.9).length, 0);
  assert.equal(playersAt(data, 9.0).length, 2);
});

test("no glide across a gap", () => {
  const seen = playersAt(vt([row(1.0, 0.2), row(5.0, 0.9)]), 1.05);
  assert.ok(Math.abs(seen[0]!.x - 0.2) < 1e-9);
});
