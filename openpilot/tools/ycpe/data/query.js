// data from several backends in an order, falling back down it, and where every answer came from. A query is an op
// ("route", "drives", "state", "clip", …) run as steps, one per backend in the order to try them:
//
//   {backend, run(signal) → value, gate?() → reason | null, timeout?, key?, soft?}
//
// (soft: its failures don't mark the backend down: a slow answer to something heavy says little about the rest)
// run's null (or a notHere error) is "reachable, but it doesn't have this": the next step is asked and the backend
// stays up. Any other error marks the backend down in health.js for its hold, so later queries skip it at once, as
// does a gate's reason (an openpilot too old to serve it). The answer says who gave it and what each step did:
//
//   {value, from, tried: [{backend, outcome: ok|missing|skipped|failed|timeout|cancelled, reason?, ms?}]}
//
// and the last few go to `queries` for the status panel's Sources.
import {listeners} from "../dom.js";
import {HOLD_MS, health} from "./health.js";

// every backend, in no particular order: what the UI calls it, and how long a failure keeps it skipped
export const BACKENDS = {
  cache: {label: "this browser", about: "cached on this machine"},
  p2p: {label: "device", about: "straight from the device, peer to peer"},
  athena: {label: "device via athena", about: "the device, relayed through comma's servers"},
  api: {label: "comma API", about: "what the device uploaded to comma's servers", hold: 5000},
  daemon: {label: "local daemon", about: "sources this machine's ycpe daemon reaches"},
  local: {label: "local disk"},
  internal: {label: "internal"},
  openpilotci: {label: "openpilotci"},
  carSegments: {label: "commaCarSegments"},
};
export const label = (backend) => BACKENDS[backend]?.label ?? backend;

// reachable, but it doesn't have this: the next step is asked
export const notHere = (message) => Object.assign(new Error(message), {notHere: true});

const LOG = 50;
const log = [];
const subs = listeners();

export const queries = {
  // newest last: {op, key, what, from, tried, at}
  recent: () => log.slice(),
  on: subs.on,
  // a query's answer, or a fallback made outside one (the service worker's reads, which answer the browser, not a
  // caller)
  note(entry) {
    log.push({...entry, at: Date.now()});
    if (log.length > LOG) log.shift();
    subs.emit(log.at(-1));
  },
  clear() {
    log.length = 0;
    subs.emit(null);
  },
};

// whether a query had to go past a backend it would rather have used
export const fellBack = (tried) => tried.some((t) => t.outcome !== "ok" && t.outcome !== "cancelled" && t.outcome !== "waiting")
  && tried.some((t) => t.outcome === "ok");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function skipReason(step, key) {
  const k = step.key ?? key, held = health.skip(step.backend, k);
  if (held) return held;
  const reason = step.gate ? await step.gate() : null;
  // why it can't be used is shown, but asked again next time: the gate is the one to cache
  if (reason) health.down(step.backend, k, reason, 0);
  return reason;
}

function timed(promise, ms, signal) {
  if (!ms) return promise;
  return Promise.race([promise, new Promise((_, reject) => {
    const t = setTimeout(() => reject(Object.assign(new Error(`no answer in ${(ms / 1000).toFixed(1)} s`), {timeout: true})), ms);
    signal.addEventListener("abort", () => clearTimeout(t), {once: true});
    promise.finally?.(() => clearTimeout(t)).catch(() => {});
  })]);
}

// one step, timed, its outcome written to row and to health
async function attempt(step, key, signal, row) {
  const k = step.key ?? key, t0 = performance.now(), ms = () => Math.round(performance.now() - t0);
  health.probing(step.backend, k);
  row.outcome = "running";
  try {
    const value = await timed(Promise.resolve().then(() => step.run(signal)), step.timeout, signal);
    if (signal.aborted) return void (row.outcome = "cancelled");
    health.up(step.backend, k, ms());
    Object.assign(row, {outcome: value == null ? "missing" : "ok", ms: ms()});
    return value;
  } catch (e) {
    if (signal.aborted) return void (row.outcome = "cancelled");
    if (e.notHere) {
      health.up(step.backend, k, ms());
      return void Object.assign(row, {outcome: "missing", reason: e.message, ms: ms()});
    }
    if (!step.soft) health.down(step.backend, k, e.message, BACKENDS[step.backend]?.hold ?? HOLD_MS);
    Object.assign(row, {outcome: e.timeout ? "timeout" : "failed", reason: e.message, ms: ms(), error: e});
    return null;
  }
}

// the first value in order. hedge (ms): a step still running past it has the next one started alongside, and
// whichever answers first wins; null runs them strictly one after the other
async function first(steps, key, hedge, tried) {
  const running = new Map();  // step index → its AbortController
  const settled = [];
  let next = 0, woke = Promise.withResolvers();
  const launch = async () => {
    while (next < steps.length) {
      const i = next++, reason = await skipReason(steps[i], key);
      if (reason) {
        Object.assign(tried[i], {outcome: "skipped", reason});
        continue;
      }
      const ctl = new AbortController();
      running.set(i, ctl);
      attempt(steps[i], key, ctl.signal, tried[i]).then((value) => {
        running.delete(i);
        settled.push({i, value});
        woke.resolve();
      });
      return;
    }
  };
  await launch();
  while (running.size) {
    const hedging = hedge != null && next < steps.length;
    if (await Promise.race([woke.promise, ...(hedging ? [sleep(hedge).then(() => "hedge")] : [])]) === "hedge") {
      await launch();
      continue;
    }
    woke = Promise.withResolvers();
    const won = settled.splice(0).find((s) => s.value != null);
    if (won) {
      for (const [i, ctl] of running) {
        tried[i].outcome = "cancelled";
        ctl.abort(new Error("another backend answered first"));
      }
      return won;
    }
    if (!running.size) await launch();
  }
  return null;
}

// every step that isn't skipped, at once, each within its timeout: {backend: value} of those that answered
async function all(steps, key, tried) {
  const values = {}, ctl = new AbortController();
  await Promise.all(steps.map(async (step, i) => {
    const reason = await skipReason(step, key);
    if (reason) return void Object.assign(tried[i], {outcome: "skipped", reason});
    const value = await attempt(step, key, ctl.signal, tried[i]);
    if (value != null) values[step.backend] = value;
  }));
  return values;
}

// op: what's asked for, by name; what: a few words on which one ("route abc|2026-…"), for the log. combine "first"
// answers the first value in order, "all" {backend: value} of every step that answered.
// Throws, with .tried, when no step answered and one failed: the first such step's error
export async function query(op, steps, {key = "", hedge = null, combine = "first", what = null} = {}) {
  const tried = steps.map((s) => ({backend: s.backend, outcome: "waiting"}));
  let value = null, from = null;
  if (combine === "all") {
    value = await all(steps, key, tried);
    from = Object.keys(value);
  } else {
    const won = await first(steps, key, hedge, tried);
    if (won) {
      value = won.value;
      from = steps[won.i].backend;
    }
  }
  const clean = tried.map(({error, ...t}) => t);
  queries.note({op, key, what, from, tried: clean});
  const answered = combine === "all" ? from.length : from;
  if (!answered) {
    const failed = tried.find((t) => t.error);
    if (failed) throw Object.assign(failed.error, {tried: clean});
  }
  return {value, from, tried: clean};
}

// one line for people: "device skipped (offline) → comma API 180 ms"
export function describeTried(tried) {
  return tried.filter((t) => t.outcome !== "waiting").map((t) => {
    const what = {ok: t.ms != null ? `${t.ms} ms` : "", missing: "doesn't have it", skipped: "skipped", failed: "failed", timeout: "timed out",
      cancelled: "not needed", running: "still asking"}[t.outcome] ?? t.outcome;
    return `${label(t.backend)} ${what}${t.reason && t.outcome !== "missing" ? ` (${t.reason})` : ""}`.trim();
  }).join(" → ");
}
