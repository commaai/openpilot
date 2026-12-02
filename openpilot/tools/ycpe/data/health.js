// how each backend is doing, per device: what the last query that used it found. A backend that's down is skipped,
// with its reason, until its hold runs out, so a device that doesn't answer is asked again only now and then; the
// status panel's Sources and the pages' badges show the same states.
//
//   unknown   not used yet         up     answered (ms: how long it took)
//   probing   a first ask is out   down   didn't answer or can't (reason), skipped until `until`
// key: a dongle id, or "" for a backend that's the same for every device (the API)
import {listeners} from "../dom.js";

export const HOLD_MS = 30000;  // how long a backend that failed is skipped

const entries = new Map();  // "<backend>/<key>" → {backend, key, state, reason, ms, at, until}
const subs = listeners();
const id = (backend, key) => `${backend}/${key}`;

function set(backend, key, fields) {
  const was = entries.get(id(backend, key)), next = {backend, key, state: "unknown", reason: null, ms: null, until: 0, ...was, ...fields, at: Date.now()};
  entries.set(id(backend, key), next);
  if (was?.state !== next.state || was?.reason !== next.reason) subs.emit(next);
}

export const health = {
  get: (backend, key = "") => entries.get(id(backend, key)) ?? {backend, key, state: "unknown", reason: null, ms: null, until: 0},
  probing(backend, key = "") {
    if (health.get(backend, key).state === "unknown") set(backend, key, {state: "probing"});
  },
  up: (backend, key = "", ms = null) => set(backend, key, {state: "up", reason: null, ms, until: 0}),
  // hold: 0 records why without skipping it (a backend that can't serve this device at all, say, which is checked
  // each time anyway)
  down: (backend, key = "", reason = "didn't answer", hold = HOLD_MS) => set(backend, key, {state: "down", reason, until: Date.now() + hold}),
  // why the backend is skipped for now, or null to try it
  skip(backend, key = "") {
    const e = entries.get(id(backend, key));
    return e?.state === "down" && e.until > Date.now() ? e.reason : null;
  },
  all: () => [...entries.values()],
  on: subs.on,
  // what one account could reach isn't the next one's
  clear() {
    entries.clear();
    subs.emit(null);
  },
};
