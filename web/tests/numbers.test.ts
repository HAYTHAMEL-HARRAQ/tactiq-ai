// npm test (node --experimental-strip-types --test tests/*.test.ts)
import assert from "node:assert/strict";
import { test } from "node:test";
import { num, setNumbering, spanOf } from "../src/numbers.ts";

test("tracker ids show as their number from 1 to 99", () => {
  setNumbering({ numbers: { "100012": 9, "200003": 9, "7": 4 }, spans: { "100012": [12, 220.5], "200003": [400, 405] }, reused: [9] });
  assert.equal(num(100012), 9);
  assert.equal(num(7), 4);
  assert.equal(num(null), "");
  assert.equal(spanOf(100012), "0:12 to 3:40");
  assert.equal(spanOf(7), null); // a number used once needs no time
});

test("without a numbering the id still stays under 100", () => {
  setNumbering(null);
  assert.equal(num(100012), 12);
  assert.equal(spanOf(100012), null);
});
