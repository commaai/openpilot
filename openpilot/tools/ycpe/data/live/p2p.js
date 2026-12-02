// a device's routes peer to peer while it's online, over the "files" channel (openpilot's system/webrtc/device/files.py):
// the routes it has, its segments' files (the "p2p" source in data/sources.js), and what comma's servers derive from each
// qlog (sprite.jpg, events.json, coords.json: data/summary.js), derived here. URLs under /p2p/ are served by /p2p-sw.js,
// which asks this page for the bytes, so workers, <img>s and players fetch, resume and cache them like any download. The
// connection is the device's shared one (peer.js), let go a while after the last read.
import {api, auth, versionAtLeast} from "../../api.js";
import {health} from "../health.js";
import {queries} from "../query.js";
import {API_KIND, KINDS} from "../sources.js";
import {peer} from "./peer.js";

// the first openpilot whose webrtcd serves its files and logged services (README.md's protocol); older ones are
// left to the API and athena
export const P2P_VERSION = "0.11.4";
const IDLE_MS = 30000, LISTED_MS = 30000, KEPT_MS = 10 * 60e3, ONLINE_S = 120, SEGMENT_MS = 60000, STATE_MS = 5000;
const STATE = ["peripheralState"];  // what the pages show of the device's state as it is (its car's battery)
const PAGE = crypto.randomUUID().slice(0, 8);  // URLs name the page that can read them
const devices = new Map();  // dongle → {reads, idle}: this page's use of a device's connection
const json = (value) => new TextEncoder().encode(JSON.stringify(value));
// what the servers derive from a segment's qlog, by its file name
const DERIVED = {"sprite.jpg": (s) => s.sprite, "events.json": (s) => json(s.events), "coords.json": (s) => json(s.coords)};

// the device's connection, with its files channel and its STATE services, kept while it's used
async function connection(dongle) {
  if (!devices.has(dongle)) devices.set(dongle, {reads: 0, idle: 0});
  const user = devices.get(dongle);
  clearTimeout(user.idle);
  return peer(dongle).use(user, {files: true, services: STATE});
}
const files = (dongle) => connection(dongle).then((conn) => conn.filesChannel());

function idle(dongle) {
  const user = devices.get(dongle);
  if (!user || user.reads) return;
  clearTimeout(user.idle);
  user.idle = setTimeout(() => {
    devices.delete(dongle);
    peer(dongle).release(user);
  }, IDLE_MS);
}

// why the device can't serve peer to peer right now, or null when it can: one this account can't see, one that hasn't
// reached athena lately (by a device record at most LISTED_MS old), an openpilot older than P2P_VERSION, or one that
// didn't answer a read lately (health.js holds it down). The API's version is the one the device last uploaded with,
// so one it says is too old is asked what it runs now (athena's getVersion): an update shows at once
const seen = new Map();  // dongle → {at, reason: Promise}
export function gate(dongle) {
  const held = health.skip("p2p", dongle);
  if (held) return Promise.resolve(held);
  if (!(performance.now() - seen.get(dongle)?.at < LISTED_MS)) {
    api.device.forget(dongle);
    const reason = api.device(dongle).then(async (d) => {
      if (!(Date.now() / 1000 - d.last_athena_ping < ONLINE_S)) return "the device is offline";
      if (versionAtLeast(d, P2P_VERSION)) return null;
      let running = null;
      try {
        running = (await api.athena(dongle, "getVersion"))?.version;
      } catch (e) {
        // the device is reached through athena, so one that can't be asked can't connect either
        return `athena didn't answer (${e.message})`;
      }
      if (running && versionAtLeast({openpilot_version: running}, P2P_VERSION)) return null;
      const has = running || d.openpilot_version;
      return `needs openpilot ${P2P_VERSION} or newer${has ? ` (it has ${has})` : ""}`;
    }, () => "this account can't see the device");
    seen.set(dongle, {at: performance.now(), reason});
  }
  return seen.get(dongle).reason.then((reason) => {
    if (reason) health.down("p2p", dongle, reason, 0);
    return reason;
  });
}

// whether the device is on a metered connection (cellular), as athena says, asked again after LISTED_MS: its big
// files then come from the API where it has them, and from the device only for what it doesn't
const meteredAt = new Map();  // dongle → {at, metered: Promise}
export function metered(dongle) {
  if (!(performance.now() - meteredAt.get(dongle)?.at < LISTED_MS)) {
    meteredAt.set(dongle, {at: performance.now(), metered: api.athena(dongle, "getNetworkMetered").then(Boolean, () => false)});
  }
  return meteredAt.get(dongle).metered;
}

// the device's routes, newest first: [{name, segments: [{n, t, files: {name: size}}]}]. Asked again after LISTED_MS (a
// failure too, so a device that can't answer isn't asked at every turn), and kept for the session (KEPT_MS) for
// routeSegments, so a revisit whose files are cached connects to nothing
const listed = new Map();  // dongle → {at, routes: Promise}
const kept = new Map();  // dongle → {list, until}, as sessionStorage keeps it
export function listing(dongle) {
  if (!(performance.now() - listed.get(dongle)?.at < LISTED_MS)) {
    const routes = files(dongle).then((ch) => ch.list()).then((list) => {
      kept.set(dongle, {list, until: Date.now() + KEPT_MS});
      sessionStorage.setItem(`ycpe_p2p_${dongle}`, JSON.stringify(kept.get(dongle)));
      return list;
    }).finally(() => idle(dongle));
    routes.catch(() => {});
    listed.set(dongle, {at: performance.now(), routes});
  }
  return listed.get(dongle).routes;
}

// a route's segments as its device lists them, from this session's last listing while it's kept: a device gets no older
// routes, so one that isn't in it isn't on the device. fresh: a route that isn't is asked for again (a new one)
async function routeSegments({dongle, logId}, fresh = false) {
  if (!kept.has(dongle)) kept.set(dongle, JSON.parse(sessionStorage.getItem(`ycpe_p2p_${dongle}`) || "null"));
  const k = kept.get(dongle);
  const list = k?.until > Date.now() && !(fresh && !k.list.some((r) => r.name === logId)) ? k.list : await listing(dongle);
  return list.find((r) => r.name === logId)?.segments || [];
}

// the service worker that serves this page's URLs, and this page's answers to it
let registered = null;
const serviceWorker = () => registered ||= (async () => {
  const sw = navigator.serviceWorker;
  if (!sw) throw new Error("peer-to-peer files need service workers");
  sw.addEventListener("message", read);
  sw.startMessages();
  await sw.register("/p2p-sw.js");
  if (!sw.controller) {
    // a new worker takes the page as it activates; one already active is asked to (a hard reload passes it by)
    const claimed = new Promise((resolve) => sw.addEventListener("controllerchange", resolve, {once: true}));
    (await sw.ready).active.postMessage("claim");
    await claimed;
  }
})().catch((e) => {
  registered = null;
  throw e;
});

// streams one file (or a range) to the service worker's port: {size}, {chunk}s, then {done} or {error}. A derived file
// comes whole, from the segment's summary. One the device can't serve comes from comma's servers where they have it,
// which "ycpe:p2p-cloud" on window says (detail: the URL's path)
async function read({data, ports: [port]}) {
  const ask = data?.p2p;
  if (!ask || ask.page !== PAGE || !port) return;
  const ctl = new AbortController(), [seg, name] = ask.path.split("/");
  port.onmessage = (e) => e.data.cancel && ctl.abort(new Error("cancelled"));
  let sized = false;
  const size = (n) => {
    sized = true;
    port.postMessage({size: n});
  };
  const chunk = (bytes) => {
    const buf = bytes.slice().buffer;
    port.postMessage({chunk: buf}, [buf]);
  };
  let user;
  const derived = DERIVED[name] && seg !== "clips";
  let gated = null;
  try {
    if (derived) {
      const bytes = DERIVED[name](await summary(ask.dongle, seg));
      if (!bytes) throw Object.assign(new Error(`no ${name} for ${seg}`), {device: true});
      size(bytes.length);
      chunk(bytes);
    } else {
      if ((gated = await gate(ask.dongle))) throw new Error(gated);
      const ch = await files(ask.dongle);
      user = devices.get(ask.dongle);
      user.reads++;
      await ch.read(ask.path, {offset: ask.offset, length: ask.length, signal: ctl.signal, onSize: size, onChunk: chunk});
      health.up("p2p", ask.dongle);
    }
    port.postMessage({done: true});
  } catch (e) {
    if (ctl.signal.aborted) return;
    // the device's own errors (no such file) leave it up; one it didn't answer holds it down, so the next reads go
    // to the API at once
    if (!e.device && !gated && !derived) health.down("p2p", ask.dongle, e.message);
    // a read that has started can't switch: the device's copy of the segment being written isn't the uploaded one
    const fallback = !sized && await cloud(ask, size, chunk, ctl.signal).catch(() => false);
    port.postMessage(fallback ? {done: true} : {error: e.message, status: e.device ? 404 : 503});
    queries.note({op: "file", key: ask.dongle, what: ask.path, from: fallback ? "api" : null,
      tried: [{backend: "p2p", outcome: gated ? "skipped" : e.device ? "missing" : "failed", reason: e.message}, ...(sized ? [] : [{backend: "api", outcome: fallback ? "ok" : "missing"}])]});
    if (fallback) dispatchEvent(new CustomEvent("ycpe:p2p-cloud", {detail: `/p2p/${PAGE}/${ask.dongle}/${ask.path}`}));
  } finally {
    if (user) user.reads--;
    idle(ask.dongle);
  }
}

// a read from comma's servers instead: the API's copy of the file, or the servers' own derived one. False when they
// have none
async function cloud({dongle, path, offset, length}, size, chunk, signal) {
  const [seg, name] = path.split("/"), [, logId, n] = seg.match(/^(.+)--(\d+)$/) ?? [], route = `${dongle}|${logId}`;
  if (!logId) return false;
  const kind = Object.keys(KINDS).find((k) => KINDS[k].includes(name)), record = DERIVED[name] && await api.route(route);
  const url = record ? record.url && `${record.url}/${n}/${name}`
    : (await api.routeFiles(route))[API_KIND[kind]]?.find((u) => new URL(u).pathname.endsWith(`/${n}/${name}`));
  if (!url) return false;
  const range = offset || length != null ? `bytes=${offset}-${length != null ? offset + length - 1 : ""}` : null;
  const resp = await fetch(url, {headers: range ? {range} : {}, signal});
  if (!resp.ok || range && resp.status !== 206) return false;
  size(range ? +resp.headers.get("content-range").split("/")[1] : +resp.headers.get("content-length"));
  for (let r, reader = resp.body.getReader(); !(r = await reader.read()).done;) chunk(r.value);
  return true;
}

const url = (dongle, logId, n, file) => `/p2p/${PAGE}/${dongle}/${logId}--${n}/${file}`;

// the next message of one of the STATE services (peripheralState, say) as the device sends it, decoded
export async function latest(dongle, service) {
  const reason = await gate(dongle);
  if (reason) throw new Error(reason);
  try {
    const conn = await connection(dongle);
    return await new Promise((resolve, reject) => {
      const off = conn.on("cereal", (bytes) => work({op: "event", buf: bytes.slice().buffer}, "event").then((event) => {
        if (!event?.[service]) return;
        off();
        resolve(event[service]);
      }, () => {}));
      setTimeout(() => {
        off();
        reject(new Error(`no ${service} from the device`));
      }, STATE_MS);
    });
  } finally {
    idle(dongle);
  }
}

// a clip the device cut (athenad's createClip), to fetch from it while it's online; null while it's offline
export async function clipUrl(dongle, filename) {
  if (await gate(dongle)) return null;
  await serviceWorker();
  return `/p2p/${PAGE}/${dongle}/clips/${encodeURIComponent(filename)}`;
}

// SOURCES.p2p.find: for each segment, the first of names (a kind's file names) the device has; nothing while it's offline
export async function find(sr, segs, names) {
  if (await gate(sr.dongle)) return new Map();
  const [segments] = await Promise.all([routeSegments(sr), serviceWorker()]), found = new Map();
  for (const n of segs) {
    const seg = segments.find((s) => s.n === n), file = seg && names.find((f) => seg.files[f] != null);
    if (file) found.set(n, {url: url(sr.dongle, sr.logId, n, file), file, size: seg.files[file]});
  }
  return found;
}

// what one account could read isn't the next one's
auth.on(() => {
  for (const cache of [seen, meteredAt, listed, kept, summaries]) cache.clear();
});

// ---- segments summed up from their qlogs, in a log worker of their own ----

let worker = null;
const calls = new Map();
function work(msg, answer) {
  if (!worker) {
    worker = new Worker(new URL("../worker.js", import.meta.url), {type: "module"});
    worker.onmessage = ({data}) => {
      const call = calls.get(data.id);
      calls.delete(data.id);
      data.error ? call.reject(new Error(data.error)) : call.resolve(data[call.answer]);
    };
  }
  const id = crypto.randomUUID();
  return new Promise((resolve, reject) => {
    calls.set(id, {resolve, reject, answer});
    worker.postMessage({id, ...msg}, msg.buf ? [msg.buf] : []);
  });
}

// "<log id>--<n>"'s summary (data/summary.js), from the qlog the device has; kept for the page
const summaries = new Map();
export function summary(dongle, seg) {
  const key = `${dongle}/${seg}`;
  if (!summaries.has(key)) {
    summaries.set(key, (async () => {
      const [, logId, n] = seg.match(/^(.+)--(\d+)$/);
      const files = (await routeSegments({dongle, logId})).find((s) => s.n === +n)?.files, file = files && KINDS.qlog.find((f) => files[f] != null);
      if (!file) throw Object.assign(new Error(`${seg} has no qlog on the device`), {device: true});
      await serviceWorker();
      return work({op: "summary", key: `logs/${dongle}/${logId}/${n}/${file}`, url: url(dongle, logId, n, file)}, "summary");
    })());
    summaries.get(key).catch(() => summaries.delete(key));
  }
  return summaries.get(key);
}

// ---- route records ----

// the record with the segments its device has while it's online (route.p2p: {base, segs}): their derived files come
// from it (api.segmentAsset), and its last segments too, where the API's record has fewer. A record as it was otherwise
export async function onDevice(record) {
  const [dongle, logId] = record.fullname.split("|");
  if (await gate(dongle)) return record;
  const [segments] = await Promise.all([routeSegments({dongle, logId}), serviceWorker()]);
  if (!segments.length) return record;
  const last = segments.at(-1).n, more = Math.max(0, last - (record.maxqlog ?? -1));
  return {...record, p2p: {base: `/p2p/${PAGE}/${dongle}/`, segs: new Set(segments.map((s) => s.n))},
    maxqlog: Math.max(record.maxqlog ?? -1, last), end_time_utc_millis: record.end_time_utc_millis + more * SEGMENT_MS};
}

// an API-shaped record of a route only its device has, from its first and last segments' summaries, with miles: the
// distance once every segment's summary is in; null when the device doesn't have the route
export async function deviceRoute(sr) {
  if (await gate(sr.dongle)) return null;
  const segments = await routeSegments(sr, true);
  if (!segments.length) return null;
  const sum = (s) => summary(sr.dongle, `${sr.logId}--${s.n}`).catch(() => null);
  const [first, last] = await Promise.all([sum(segments[0]), sum(segments.at(-1))]), init = first?.init ?? {};
  // the wall clock at route time 0, else when the first segment's files were written
  const start = first?.start ?? last?.start ?? (segments[0].t - 60 * (segments[0].n + 1)) * 1000;
  const a = first?.coords[0] ?? last?.coords[0], b = last?.coords.at(-1) ?? first?.coords.at(-1);
  return onDevice({
    fullname: sr.route, dongle_id: sr.dongle, maxqlog: segments.at(-1).n,
    start_time_utc_millis: start, end_time_utc_millis: start + (last?.end ?? (segments.at(-1).n + 1) * 60) * 1000,
    start_lat: a?.lat, start_lng: a?.lng, end_lat: b?.lat, end_lng: b?.lng,
    miles: Promise.all(segments.map(sum)).then((sums) => sums.reduce((d, s) => d + (s?.miles ?? 0), 0)),
    version: init.version, git_branch: init.gitBranch, git_remote: init.gitRemote, git_commit: init.gitCommit,
    platform: first?.platform, device_only: true,
  });
}

// the device's routes the API doesn't have whose files were written in [t0, t1) (unix ms), as records, newest first.
// names: the routes the API has
export async function deviceOnly(dongle, names, t0 = -Infinity, t1 = Infinity) {
  const list = await listing(dongle);
  const fresh = list.filter((r) => !names.has(`${dongle}|${r.name}`) && r.segments[0].t * 1000 >= t0 && r.segments[0].t * 1000 < t1);
  const records = await Promise.all(fresh.map((r) => deviceRoute({route: `${dongle}|${r.name}`, dongle, logId: r.name}).catch(() => null)));
  return records.filter(Boolean).sort((a, b) => b.start_time_utc_millis - a.start_time_utc_millis);
}
