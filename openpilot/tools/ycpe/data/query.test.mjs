// node --test data/query.test.mjs: backends in order, fallback, hedging, and what health and the log keep of it
import assert from "node:assert/strict";
import {beforeEach, test} from "node:test";
import {health} from "./health.js";
import {notHere, queries, query} from "./query.js";

const after = (ms, value) => new Promise((r) => setTimeout(() => r(value), ms));
const fails = (ms, message) => new Promise((_, reject) => setTimeout(() => reject(new Error(message)), ms));
const outcomes = (tried) => tried.map((t) => `${t.backend}:${t.outcome}`);

beforeEach(() => {
  health.clear();
  queries.clear();
});

test("the first backend's answer, the rest not asked", async () => {
  let asked = false;
  const r = await query("x", [{backend: "p2p", run: () => "dev"}, {backend: "api", run: () => { asked = true; return "cloud"; }}], {key: "d"});
  assert.equal(r.value, "dev");
  assert.equal(r.from, "p2p");
  assert.equal(asked, false);
  assert.deepEqual(outcomes(r.tried), ["p2p:ok", "api:waiting"]);
  assert.equal(health.get("p2p", "d").state, "up");
});

test("falls back past a failure and a miss, and holds the failed one down", async () => {
  const r = await query("x", [
    {backend: "p2p", run: () => fails(1, "offline")},
    {backend: "daemon", run: () => null},
    {backend: "api", run: () => "cloud"},
  ], {key: "d"});
  assert.equal(r.from, "api");
  assert.deepEqual(outcomes(r.tried), ["p2p:failed", "daemon:missing", "api:ok"]);
  assert.equal(r.tried[0].reason, "offline");
  assert.equal(health.get("p2p", "d").state, "down");
  assert.equal(health.get("daemon", "d").state, "up");  // reachable, just without it

  // the next query skips the device at once, saying why
  let asked = false;
  const again = await query("x", [{backend: "p2p", run: () => { asked = true; }}, {backend: "api", run: () => "cloud"}], {key: "d"});
  assert.equal(asked, false);
  assert.deepEqual(outcomes(again.tried), ["p2p:skipped", "api:ok"]);
  assert.equal(again.tried[0].reason, "offline");
  // another device isn't held
  assert.equal(health.skip("p2p", "other"), null);
});

test("a gate skips a backend that can't serve this device", async () => {
  const r = await query("x", [{backend: "p2p", gate: () => "needs openpilot 0.11.4", run: () => "dev"}, {backend: "api", run: () => "cloud"}], {key: "d"});
  assert.equal(r.from, "api");
  assert.deepEqual(r.tried[0], {backend: "p2p", outcome: "skipped", reason: "needs openpilot 0.11.4"});
  assert.equal(health.get("p2p", "d").reason, "needs openpilot 0.11.4");
  assert.equal(health.skip("p2p", "d"), null);  // asked again: the gate decides each time
});

test("a timeout is a failure", async () => {
  const r = await query("x", [{backend: "p2p", timeout: 10, run: () => after(1000, "late")}, {backend: "api", run: () => "cloud"}], {key: "d"});
  assert.equal(r.from, "api");
  assert.equal(r.tried[0].outcome, "timeout");
});

test("hedged: a slow first backend has the next one started alongside, and the first answer wins", async () => {
  let aborted = false;
  const r = await query("x", [
    {backend: "p2p", run: (signal) => { signal.addEventListener("abort", () => { aborted = true; }); return after(200, "dev"); }},
    {backend: "api", run: () => after(5, "cloud")},
  ], {key: "d", hedge: 20});
  assert.equal(r.from, "api");
  assert.deepEqual(outcomes(r.tried), ["p2p:cancelled", "api:ok"]);
  assert.ok(aborted);
  assert.notEqual(health.get("p2p", "d").state, "down");  // losing a race isn't failing
});

test("hedged: a first backend that answers within the hedge never starts the next", async () => {
  let asked = false;
  const r = await query("x", [{backend: "p2p", run: () => after(5, "dev")}, {backend: "api", run: () => { asked = true; return "cloud"; }}], {key: "d", hedge: 100});
  assert.equal(r.from, "p2p");
  assert.equal(asked, false);
});

test("hedged: the earlier backend still wins when it answers before the later one", async () => {
  const r = await query("x", [{backend: "p2p", run: () => after(40, "dev")}, {backend: "api", run: () => after(200, "cloud")}], {key: "d", hedge: 10});
  assert.equal(r.from, "p2p");
  assert.deepEqual(outcomes(r.tried), ["p2p:ok", "api:cancelled"]);
});

test("nothing answered: the first failure is thrown, with what was tried", async () => {
  const err = await query("x", [{backend: "p2p", run: () => fails(1, "offline")}, {backend: "api", run: () => fails(1, "HTTP 500")}], {key: "d"}).catch((e) => e);
  assert.equal(err.message, "offline");
  assert.deepEqual(outcomes(err.tried), ["p2p:failed", "api:failed"]);
});

test("nothing has it: a null answer, not an error", async () => {
  const r = await query("x", [{backend: "p2p", run: () => { throw notHere("not on the device"); }}, {backend: "api", run: () => null}], {key: "d"});
  assert.equal(r.value, null);
  assert.equal(r.from, null);
});

test("all: every backend at once, those that answered", async () => {
  const r = await query("x", [
    {backend: "api", run: () => after(5, [1])},
    {backend: "p2p", run: () => fails(1, "offline")},
    {backend: "daemon", gate: () => "no daemon", run: () => [3]},
  ], {key: "d", combine: "all"});
  assert.deepEqual(r.value, {api: [1]});
  assert.deepEqual(r.from, ["api"]);
  assert.deepEqual(outcomes(r.tried), ["api:ok", "p2p:failed", "daemon:skipped"]);
});

test("the log keeps each query", async () => {
  await query("route", [{backend: "api", run: () => 1}], {key: "d", what: "route a"});
  const [entry] = queries.recent();
  assert.equal(entry.op, "route");
  assert.equal(entry.what, "route a");
  assert.equal(entry.from, "api");
});
