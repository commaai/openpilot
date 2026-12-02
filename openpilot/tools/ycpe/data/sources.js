// where a route's files come from: the sources, order and selector syntax of the Python tools
// (tools/lib/logreader.py, file_sources.py, route.py), plus local files. A source finds, for some segments of one
// file kind, {url, file, size?}; file is the name the OPFS cache keys on, the same whichever source served it.
import {api, auth} from "../api.js";
import {HOLD_MS, health} from "./health.js";
import {BACKENDS, notHere, queries, query} from "./query.js";

const setting = (key) => globalThis.localStorage?.getItem(key);

export const KINDS = {
  qlog: ["qlog.zst", "qlog.bz2"], rlog: ["rlog.zst", "rlog.bz2"], qcamera: ["qcamera.ts"],
  fcamera: ["fcamera.hevc"], ecamera: ["ecamera.hevc"], dcamera: ["dcamera.hevc"],
};
export const API_KIND = {qlog: "qlogs", rlog: "logs", qcamera: "qcameras", fcamera: "cameras", ecamera: "ecameras", dcamera: "dcameras"};
// the cameras by kind, in the camera pane's order: our name, status.js's lane, webrtcd's name (a live stream's) and
// connect's (user mode's Files menu and clips)
export const CAMERA_NAMES = {
  qcamera: {name: "qcamera", lane: "qcam"},
  fcamera: {name: "road", lane: "fcam", live: "road", connect: "Road"},
  ecamera: {name: "wide", lane: "ecam", live: "wideRoad", connect: "Wide road"},
  dcamera: {name: "driver", lane: "dcam", live: "driver", connect: "Driver"},
};
// a file's kind by its name; uncompressed logs come only from this machine (dropped or picked)
export const KIND_OF = {...Object.fromEntries(Object.entries(KINDS).flatMap(([k, files]) => files.map((f) => [f, k]))), rlog: "rlog", qlog: "qlog"};

// ---- names: route.py's RE, SegmentRange and logreader.parse_indirect ----

const DONGLE = "[a-f0-9]{16}";
const LOG_ID = "[0-9]{4}-[0-9]{2}-[0-9]{2}--[0-9]{2}-[0-9]{2}-[0-9]{2}|[a-f0-9]{8}--[a-z0-9]{10}";
const ROUTE = `(${DONGLE})[|_/](${LOG_ID})`;
const SLICE = /^(-?[0-9]+)?:?(-?[0-9]+)?:?(-?[0-9]+)?$/;
const RANGE = new RegExp(`^${ROUTE}(?:(?:--|/)((?:-?[0-9]+)?:?(?:-?[0-9]+)?:?(?:-?[0-9]+)?))?(?:/([qra]))?$`);

// useradmin and connect URLs (with or without https://) to a route or segment range. Connect's start and end seconds
// pick a time in the whole route, not segments: they stay, as "<dongle>/<log id>/<start>/<end>" (see routeFromPath)
export function parseIndirect(text) {
  if (!/(useradmin|connect)\.comma\.ai/.test(text)) return text;
  let url;
  try { url = new URL(/^[a-z]+:\/\//i.test(text) ? text : `https://${text}`); } catch { return text; }
  if (url.hostname === "useradmin.comma.ai") return url.searchParams.get("onebox") || text;
  return url.pathname.split("/").filter(Boolean).join("/");
}

// "<dongle>|<log id>[--|/<slice>][/q|r|a]" → {route, dongle, logId, slice, selector}, or null
export function parseRange(text) {
  const m = parseIndirect(text.trim()).replace(/^([^/]+\/[^/]+)\/\d+\/\d+$/, "$1").match(RANGE);
  return m && {route: `${m[1]}|${m[2]}`, dongle: m[1], logId: m[2], slice: m[3] || "", selector: m[4] || null};
}

// the segment numbers a slice names, as Python slices list(range(n)); maxSeg is needed only for open or negative ends
export function segIdxs({slice}, maxSeg) {
  const m = slice.match(SLICE);
  if (!m) throw new Error(`invalid slice: ${slice}`);
  const [start, end, step] = m.slice(1).map((s) => s === undefined ? null : +s);
  const need = () => {
    if (maxSeg == null) throw new Error("the segment count is unknown: give an explicit range, like /0:10");
    return maxSeg + 1;
  };
  if (start !== null && end === null && !slice.includes(":")) return [start < 0 ? start + need() : start];
  const n = end === null || end < 0 || start < 0 ? need() : end + 1;
  return pySlice(n, start, end, step ?? 1);
}

function pySlice(n, start, stop, step) {
  if (!step) throw new Error("slice step cannot be zero");
  const norm = (i, lo, hi) => Math.min(Math.max(i < 0 ? i + n : i, lo), hi);
  const out = [];
  if (step > 0) {
    for (let i = start === null ? 0 : norm(start, 0, n), e = stop === null ? n : norm(stop, 0, n); i < e; i += step) out.push(i);
  } else {
    for (let i = start === null ? n - 1 : norm(start, -1, n - 1), e = stop === null ? -1 : norm(stop, -1, n - 1); i > e; i += step) out.push(i);
  }
  return out;
}

// ---- the local daemon (serve.py): sources a browser can't reach, resolved and served from localhost ----

// /daemon.js is there only when the daemon serves the page
const local = await import("/daemon.js").then((m) => m.daemon, () => null);

export const daemon = {
  // the sources it resolves, or null without it
  sources: () => local?.present ? local.caps.sources : null,
  // {segments: {n: {kind: {url, file, size, source, cached}}}, missing, errors: {source: message}}; the page's sign-in
  // stands in for the daemon's own. sizes: HEAD the API's files too (other sources always know theirs).
  resolve: (sr, segs, kinds, sources, sizes = false) => local.json("/local/sources/resolve", {method: "POST",
    headers: auth.token() ? {Authorization: `JWT ${auth.token()}`} : {}, body: {route: sr.route, segs, kinds, sources, sizes}}),
};

// a source only the daemon reaches (no CORS, or not this machine's network); with it, resolveFiles asks it instead
const daemonOnly = () => Promise.reject(new Error("needs the local daemon"));

// ---- the sources ----

// commaCarSegments (comma_car_segments.py): a route's directory listing in one request, then one LFS batch call for
// the download URLs of the files asked for. Both answer CORS for any origin (raw/ only for some).
const CCS = "https://huggingface.co/datasets/commaai/commaCarSegments";

// "<n>/<file>" → {size, lfs: {oid, size} | undefined}; empty when the route isn't in the dataset
const ccsTrees = new Map();
function ccsTree(sr) {
  if (!ccsTrees.has(sr.route)) ccsTrees.set(sr.route, listCcs(sr));  // a failure is kept too: asking again won't change it
  return ccsTrees.get(sr.route);
}
async function listCcs(sr) {
  const api = CCS.replace("huggingface.co/", "huggingface.co/api/"), dir = `segments/${sr.dongle}/${sr.logId}`;
  const get = (url, opts) => fetch(url, opts).then((r) => {
    if (!r.ok) throw new Error(`huggingface.co ${r.status}`);
    return r.json();
  }, () => {
    throw new Error("huggingface.co isn't reachable");
  });
  // whether the route is there at all (an empty answer, where the tree would 404 into the console)
  if (!(await get(`${api}/paths-info/main`, {method: "POST", body: new URLSearchParams({paths: dir})})).length) return new Map();
  const tree = await get(`${api}/tree/main/${dir}?recursive=true`);
  return new Map(tree.filter((e) => e.type === "file").map((e) => [e.path.split("/").slice(-2).join("/"), e]));
}

async function lfsUrls(objects) {
  const r = await fetch(`${CCS}.git/info/lfs/objects/batch`, {
    method: "POST",
    headers: {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"},
    body: JSON.stringify({operation: "download", transfers: ["basic"], hash_algo: "sha256", objects}),
  });
  if (!r.ok) throw new Error(`LFS batch ${r.status}`);
  return new Map((await r.json()).objects.filter((o) => !o.error).map((o) => [o.oid, o.actions.download.href]));
}

export const SOURCES = {
  local: {label: "local disk", daemon: true, find: daemonOnly},
  internal: {label: "internal", daemon: true, find: daemonOnly},
  api: {
    label: "comma API",
    async find(sr, segs, kind) {
      const files = await api.routeFiles(sr.route);
      const bySeg = new Map((files[API_KIND[kind]] || []).map((url) => {
        const p = new URL(url).pathname.split("/");
        return [+p.at(-2), {url, file: p.at(-1), size: null}];
      }));
      return new Map(segs.filter((s) => bySeg.has(s)).map((s) => [s, bySeg.get(s)]));
    },
  },
  // the device itself while it's online: its files over WebRTC (data/live/p2p.js), uploaded or not
  p2p: {
    label: "device (peer to peer)",
    // why the device can't serve now (offline, too old an openpilot), or null
    gate: async (sr) => (await import("./live/p2p.js")).gate(sr.dongle),
    find: async (sr, segs, kind) => (await import("./live/p2p.js")).find(sr, segs, KINDS[kind]),
  },
  openpilotci: {label: "openpilotci", daemon: true, find: daemonOnly},
  carSegments: {
    label: "commaCarSegments",
    async find(sr, segs, kind) {
      const tree = await ccsTree(sr);
      const found = new Map();
      for (const n of segs) {
        const file = KINDS[kind].find((f) => tree.has(`${n}/${f}`));
        if (!file) continue;
        const {size, lfs} = tree.get(`${n}/${file}`);
        // a file not in LFS yet is served raw
        found.set(n, {url: lfs ? null : `${CCS}/raw/main/segments/${sr.dongle}/${sr.logId}/${n}/${file}`, file, size: lfs?.size ?? size, lfs});
      }
      const pointers = [...found.values()].filter((f) => f.lfs);
      const hrefs = pointers.length ? await lfsUrls(pointers.map(({lfs}) => ({oid: lfs.oid, size: lfs.size}))) : new Map();
      for (const [n, {lfs, ...f}] of found) {
        if (lfs && !hrefs.has(lfs.oid)) found.delete(n);
        else found.set(n, lfs ? {...f, url: hrefs.get(lfs.oid)} : f);
      }
      return found;
    },
  },
};

// the device first while it's online: what it still has comes straight from it, uploaded or not
export const AUTO = ["p2p", "internal", "api", "openpilotci", "carSegments"];

// the source a route's files come from: "auto" (AUTO's order) or one SOURCES name, kept per route
export const routeSource = {
  get: (route) => SOURCES[setting(`ycpe_source:${route}`)] ? setting(`ycpe_source:${route}`) : "auto",
  set: (route, name) => name === "auto" ? localStorage.removeItem(`ycpe_source:${route}`) : localStorage.setItem(`ycpe_source:${route}`, name),
  list: (name) => name === "auto" ? "auto" : [name],
};

// commaCarSegments' logs are filtered copies under the full log's name; a name of their own keeps the two apart in
// the OPFS cache, which keys on it
const cacheName = (f) => f.source === "carSegments" && !f.file.startsWith("ccs-") ? {...f, file: `ccs-${f.file}`} : f;

// the camera files too big to want over a metered connection when the API has them
const BIG = new Set(["fcamera", "ecamera", "dcamera"]);

// file_sources' walk: for each kind, each source in turn on the segments still without it. Partial results are kept,
// not raised. "auto" is the device's files, then the daemon's order, or without it AUTO's sources a browser reaches;
// a device on a metered connection gives its big files last, filling in what the others don't have. A source that's
// down (health.js) or can't serve this route (its gate) is skipped, saying why.
// → {found: Map "<n>/<kind>" → {url, file, size, source}, errors: {source: message}, tried: query.js's rows, with
// found: how many files each gave}
export async function resolveFiles(sr, segs, kinds, sources = "auto", {sizes = false} = {}) {
  const found = new Map(), errors = {}, served = daemon.sources(), order = sources === "auto" ? AUTO : sources;
  const rows = new Map();  // source → its row of tried
  const row = (name) => rows.get(name) ?? rows.set(name, {backend: name, outcome: "missing", found: 0}).get(name);
  const keyOf = (name) => name === "p2p" ? sr.dongle : "";
  const need = (kind) => segs.filter((n) => !found.has(`${n}/${kind}`));
  async function ask(name, kind) {
    const r = row(name), key = keyOf(name), reason = health.skip(name, key) ?? await SOURCES[name].gate?.(sr);
    if (reason) {
      if (r.outcome === "missing") Object.assign(r, {outcome: "skipped", reason});
      return;
    }
    const t0 = performance.now();
    try {
      const got = await SOURCES[name].find(sr, need(kind), kind);
      for (const [n, f] of got) found.set(`${n}/${kind}`, cacheName({...f, source: name}));
      r.ms = Math.round(performance.now() - t0);
      health.up(name, key, r.ms);
      if (got.size) Object.assign(r, {outcome: "ok", found: r.found + got.size, reason: undefined});
    } catch (e) {
      errors[name] = e.message;
      health.down(name, key, e.message, BACKENDS[name]?.hold ?? HOLD_MS);
      if (r.outcome !== "ok") Object.assign(r, {outcome: "failed", reason: e.message});
    }
  }
  const walk = (names, only = kinds) => Promise.all(only.map(async (kind) => {
    for (const name of names) {
      if (!need(kind).length) break;
      await ask(name, kind);
    }
  }));
  const p2p = order.includes("p2p") ? await import("./live/p2p.js") : null;
  const last = sources === "auto" && p2p && kinds.some((k) => BIG.has(k)) && !await p2p.gate(sr.dongle) && await p2p.metered(sr.dongle)
    ? kinds.filter((k) => BIG.has(k)) : [];
  if (order[0] === "p2p") await walk(["p2p"], kinds.filter((k) => !last.includes(k)));
  const rest = order.filter((name) => name !== "p2p"), missing = segs.filter((n) => kinds.some((kind) => need(kind).includes(n)));
  const theirs = !served ? [] : sources === "auto" ? "auto" : rest.filter((name) => served.includes(name));
  if (theirs.length && missing.length) {
    const r = row("daemon"), t0 = performance.now();
    try {
      const got = await daemon.resolve(sr, missing, kinds, theirs, sizes);
      for (const [n, byKind] of Object.entries(got.segments)) {
        for (const [kind, f] of Object.entries(byKind)) {
          if (found.has(`${n}/${kind}`)) continue;
          found.set(`${n}/${kind}`, f);
          r.found++;
        }
      }
      Object.assign(errors, got.errors);
      Object.assign(r, {outcome: r.found ? "ok" : "missing", ms: Math.round(performance.now() - t0)},
        Object.keys(got.errors).length ? {reason: Object.entries(got.errors).map(([k, m]) => `${k}: ${m}`).join("; ")} : {});
      health.up("daemon", "", r.ms);
    } catch (e) {
      errors.daemon = e.message;
      Object.assign(r, {outcome: "failed", reason: e.message});
      health.down("daemon", "", e.message);
    }
  }
  await walk(rest.filter((name) => !served?.includes(name) && !SOURCES[name].daemon));
  if (last.length) {
    await walk(["p2p"], last);
    row("p2p").note = "asked after the API: the device is on a metered connection";
  }
  const tried = [...rows.values()];
  queries.note({op: "files", key: sr.dongle, what: `${kinds.join(", ")} of ${sr.route}`, from: [...new Set([...found.values()].map((f) => f.source))], tried});
  return {found, errors, tried};
}

// logreader.auto_source: rlogs (qlogs for /q) for every segment; /a, the default here, falls back to qlogs for what no
// source has as an rlog. → {logs: Map n → {url, file, size, source, kind}, missing: [n], errors}
export async function resolveLogs(sr, segs, {sources = "auto", mode = sr.selector || "a"} = {}) {
  const logs = new Map(), errors = {};
  let need = segs;
  for (const kind of mode === "q" ? ["qlog"] : mode === "r" ? ["rlog"] : ["rlog", "qlog"]) {
    if (!need.length) break;
    const r = await resolveFiles(sr, need, [kind], sources);
    Object.assign(errors, r.errors);
    for (const n of need) if (r.found.has(`${n}/${kind}`)) logs.set(n, {...r.found.get(`${n}/${kind}`), kind});
    need = need.filter((n) => !logs.has(n));
  }
  return {logs, missing: need, errors};
}

// the record a workspace opens a route with: the API's, or when the API doesn't have the route or won't show it, one
// built from what the other sources have (this machine's disk through the daemon, else commaCarSegments), so those
// open without signing in
// With a range ("<route>/2:5/q"), the record is of those segments played back to back: range is "2:5/q",
// segment_numbers the segments in timeline order (slot k plays segment_numbers[k]), and the start and end times span
// just them.
// The record says where it came from, as record.provenance: {from, tried, overlay}: the backend that gave it, what was
// asked on the way (query.js's rows), and "p2p" when the device's segments were laid over the API's record.
export async function routeRecord(name) {
  const sr = parseRange(name), p2p = await import("./live/p2p.js");
  let refused = null;  // the API's answer when it doesn't have the route or won't show it, which is the error to show
  const r = await query("route", [
    {backend: "api", run: () => api.route(sr.route).catch((e) => {
      if (![401, 403, 404].includes(e.status)) throw e;
      refused = e;
      throw notHere(e.message);
    })},
    // a route only its device has (not uploaded yet), or any route while the API can't be reached
    {backend: "p2p", gate: () => p2p.gate(sr.dongle), run: () => p2p.deviceRoute(sr)},
    // else the other sources: this machine's disk through the daemon, else commaCarSegments
    {backend: daemon.sources() ? "daemon" : "carSegments", run: async () => {
      const files = await elsewhere(sr);
      return files.size ? looseRoute(sr.route, files).route : null;
    }},
  ], {key: sr.dongle, what: `route ${sr.route}`}).catch((e) => {
    throw refused ?? e;
  });
  if (!r.value) throw refused ?? new Error("No source has this route");
  // the API's record with what the device has of it while it's online: its last segments, its derived files
  let record = r.from === "api" ? await p2p.onDevice(r.value).catch(() => r.value) : r.value;
  record = {...record, provenance: {from: r.from, tried: r.tried, overlay: r.from === "api" && record.p2p ? "p2p" : null}};
  if (!sr.slice && !sr.selector) return record;
  const have = new Set(record.segment_numbers ?? segIdxs({slice: ":"}, record.maxqlog));
  const want = segIdxs(sr, record.maxqlog), segs = want.filter((n) => have.has(n));
  if (!segs.length) {
    if (!have.size) throw new Error(`no segments in ${sr.slice}`);
    const lo = Math.min(...have), hi = Math.max(...have);
    throw new Error(`segments ${sr.slice} ${want.every((n) => n > hi) ? "are past the end" : "aren't in the route"}: this route has segments ${lo}-${hi}`);
  }
  const t0 = record.start_time_utc_millis + segs[0] * 60000;
  return {...record, range: [sr.slice, sr.selector].filter(Boolean).join("/"), segment_numbers: segs,
    start_time_utc_millis: t0, end_time_utc_millis: t0 + segs.length * 60000};
}

// the route a record opens, with its range: what a path or the workspace names it by
export const routeKey = (route) => route.range ? `${route.fullname}/${route.range}` : route.fullname;

// "/<dongle>/<log id>[/<slice>][/<q|r|a>][/<view>]" path parts → {name: "<dongle>|<log id>[/<slice>][/<selector>]",
// view}, or null when they don't name a route. Connect's "/<dongle>/<log id>/<start>/<end>" (seconds) is the whole
// route, with t and range: [start, end]
export function routeFromPath(parts) {
  const [dongle, log, ...rest] = parts;
  if (/^\d+$/.test(rest[0]) && /^\d+$/.test(rest[1])) {
    const [start, end] = rest.splice(0, 2).map(Number);
    return parseRange(`${dongle}|${log}`) && {name: `${dongle}|${log}`, view: rest[0], t: start, range: [start, end]};
  }
  const range = [];
  if (/^-?\d*(?::-?\d*){0,2}$/.test(rest[0] ?? "") && rest[0]) range.push(rest.shift());
  if (/^[qra]$/.test(rest[0] ?? "")) range.push(rest.shift());
  const name = [`${dongle}|${log}`, ...range].join("/");
  return parseRange(name) && {name, view: rest[0]};
}

// a range's files in timeline slots, each with its real segment number; all of them as they are without one
const slotted = (route, urls) => route.range ? route.segment_numbers.map((n) => urls[n] && {...urls[n], seg: n}) : urls;

// every file of a route outside the API: what the daemon has on this machine's disk (with no segments named, it lists
// only those), else commaCarSegments'. "<n>/<kind>" → {url, file, size, source}
async function elsewhere(sr) {
  const served = daemon.sources();
  if (served) {
    const r = await daemon.resolve(sr, undefined, Object.keys(KINDS), served.filter((s) => s !== "api"));
    const files = new Map(Object.entries(r.segments).flatMap(([n, byKind]) => Object.entries(byKind).map(([kind, f]) => [`${n}/${kind}`, f])));
    if (files.size) return files;
  }
  const segs = [...new Set([...(await ccsTree(sr)).keys()].map((k) => +k.split("/")[0]))];
  return (await resolveFiles(sr, segs, Object.keys(KINDS), ["carSegments"])).found;
}

// the segments a record has: those of its range, else every one up to its last
const recordSegs = (route, sr) => route.range ? route.segment_numbers : segIdxs(sr, route.maxqlog);

// what the store loads for a route (a name, optionally with a range and selector) given its record (or the promise
// of it), from the route's chosen source: urls[n] = {url, file, source, kind}. Fails only when no source has any of it.
export async function routeLogs(name, record) {
  const route = await record, sr = parseRange(name);
  if (route.loose) return slotted(route, looseLogs(route.files, sr?.selector));
  const segs = recordSegs(route, sr);
  const source = routeSource.get(sr.route), {logs, errors} = await resolveLogs(sr, segs, {sources: routeSource.list(source)});
  if (!logs.size && Object.keys(errors).length) throw new Error(Object.entries(errors).map(([s, m]) => `${SOURCES[s]?.label ?? s}: ${m}`).join("; "));
  if (!logs.size) throw new Error(source === "auto" ? "No source has this route's logs" : `${SOURCES[source].label} doesn't have this route's logs`);
  const urls = [];
  for (const [n, f] of logs) urls[n] = f;
  return slotted(route, urls);
}

// a record's files of some kinds, "<n>/<kind>" → {url, file, size, source}: the ones a loose route came with, else
// from the route's chosen source
async function recordFiles(route, kinds) {
  if (route.loose) return route.files;
  const sr = parseRange(route.fullname);
  return (await resolveFiles(sr, recordSegs(route, sr), kinds, routeSource.list(routeSource.get(sr.route)))).found;
}

// a camera's file for each segment (camera: qcamera, fcamera, ecamera or dcamera): urls[n] = {url, file, size, source}
export async function routeCameraFiles(route, camera) {
  const urls = [];
  for (const [key, f] of await recordFiles(route, [camera])) if (key.endsWith(`/${camera}`)) urls[parseInt(key)] = f;
  return slotted(route, urls);
}

// the cameras with a file for any of the route's segments
export async function routeCameras(route) {
  const cameras = ["qcamera", "fcamera", "ecamera", "dcamera"];
  const kinds = [...(await recordFiles(route, cameras)).keys()].map((key) => key.split("/")[1]);
  return new Set(kinds.filter((kind) => cameras.includes(kind)));
}

// ---- routes outside the API: local files and direct URLs ----

const slug = (s) => s.toLowerCase().replace(/[^a-z0-9-]+/g, "-");

// an API-shaped route record for files found outside the API, so a workspace can open them. files: Map "<n>/<kind>"
// → {url, file, size, source}; the record carries them (route.files) and the store gets each segment's log.
function looseRoute(name, files) {
  const ns = [...new Set([...files.keys()].map((k) => +k.split("/")[0]))].sort((a, b) => a - b);
  const t0 = Date.parse(name.split("|")[1].replace(/^(\d{4}-\d\d-\d\d)--(\d\d)-(\d\d)-(\d\d)$/, "$1T$2:$3:$4")) || 0;  // timestamp log ids only
  return {
    route: {fullname: name, dongle_id: name.split("|")[0], maxqlog: ns.at(-1), segment_numbers: ns, files, loose: true,
      start_time_utc_millis: t0, end_time_utc_millis: t0 + 60000 * (ns.at(-1) + 1)},
    urls: looseLogs(files),
  };
}

// a loose record's times come from its segment count; once the store has the logs' wall clock (clocks, else
// initData) the start moves to the true one and "ycpe:route-start" fires on window. → unsubscribe
export function watchRouteStart(route, store) {
  if (!route.loose) return () => {};
  const check = () => {
    for (const path of ["/clocks/wallTimeNanos", "/initData/wallTimeNanos"]) {
      const chunk = store.series(path)?.chunks.find((c) => c.tt.length);
      const ms = chunk && Number(chunk.v[0]) / 1e6 - chunk.tt[0] * 1000;  // wall time at slot 0
      if (!(ms > Date.UTC(2016, 0))) continue;  // a clock that wasn't set yet
      route.end_time_utc_millis += ms - route.start_time_utc_millis;
      route.start_time_utc_millis = ms;
      off();
      dispatchEvent(new CustomEvent("ycpe:route-start", {detail: route}));
      return;
    }
  };
  const off = store.on("segment", check);
  return off;
}

// each segment's rlog, or its qlog when that's all there is (/r and /q take only that kind)
function looseLogs(files, selector) {
  const urls = [];
  for (const [key, f] of files) {
    const [n, kind] = key.split("/");
    if (kind !== "rlog" && kind !== "qlog" || selector === "r" && kind !== "rlog" || selector === "q" && kind !== "qlog") continue;
    if (kind === "rlog" || urls[+n]?.kind !== "rlog") urls[+n] = {...f, kind};
  }
  return urls;
}

// where a file belongs, from its path or URL: "<route>--<seg>--<file>" (explorer), "<dongle>/<log id>/<seg>/<file>",
// "<route>--<seg>/<file>" or "<log id>--<seg>/<file>" (a device's realdata); a lone file is segment 0 of lone's route
const PLACE = new RegExp(`(?:(${DONGLE})[|_/])?(${LOG_ID})(?:--|/)([0-9]+)(?:--|/)([^/]+)$`);
function place(path, lone) {
  const m = path.match(PLACE), file = m ? m[4] : path.split("/").at(-1);
  if (!KIND_OF[file]) return null;
  return {file, kind: KIND_OF[file], n: m ? +m[3] : 0, route: m?.[1] ? `${m[1]}|${m[2]}` : m ? `local|${slug(m[2])}` : lone};
}

// dropped or picked files (a folder of segments, or single logs) as a route; files of other routes than the one
// with the most are left out. null when none of them is a log or camera file. The route replaces the last one, whose
// blob URLs go.
// Lone files of one drop are one route, named apart from the last drop's.
let localUrls = [], drops = 0;
export function localRoute(files) {
  const byRoute = new Map(), lone = `local|drop-${++drops}`;
  for (const f of files) {
    const p = place(f.relativePath || f.webkitRelativePath || f.name, lone);
    if (!p) continue;
    if (!byRoute.has(p.route)) byRoute.set(p.route, new Map());
    byRoute.get(p.route).set(`${p.n}/${p.kind}`, {file: p.file, size: f.size, source: "local", blob: f});
  }
  const [name, found] = [...byRoute].sort((a, b) => b[1].size - a[1].size)[0] || [];
  if (!name) return null;
  for (const url of localUrls) URL.revokeObjectURL(url);
  localUrls = [];
  for (const [key, {blob, ...f}] of found) {
    const url = URL.createObjectURL(blob);
    localUrls.push(url);
    found.set(key, {...f, url});
  }
  return looseRoute(name, found);
}

// a direct link to one log or camera file, as a one-segment route
export function urlRoute(url) {
  const path = URL.canParse(url) ? new URL(url).pathname : "";
  const lone = `local|${slug(url.split("?")[0])}`;  // the cache keys on it
  let p;
  try {
    p = place(decodeURIComponent(path), lone);
  } catch {
    p = place(path, lone);  // a malformed %-escape: the path as it is
  }
  return p && looseRoute(p.route, new Map([[`${p.n}/${p.kind}`, {url, file: p.file, size: null, source: "url"}]]));
}

// every file under a drop, folders included. The entries are taken before the first await, while the drop's
// dataTransfer is still readable.
export async function droppedFiles(dataTransfer) {
  const entries = [...dataTransfer.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...dataTransfer.files];
  const out = [];
  const walk = async (entry, dir) => {
    if (entry.isFile) {
      const f = await new Promise((resolve, reject) => entry.file(resolve, reject));
      f.relativePath = dir + f.name;
      out.push(f);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (let batch; (batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject))).length;) {
        for (const e of batch) await walk(e, `${dir}${entry.name}/`);
      }
    }
  };
  for (const entry of entries) await walk(entry, "");
  return out;
}

// what one account could reach isn't the next one's
auth.on(() => {
  health.clear();
  queries.clear();
});
