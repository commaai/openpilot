// the device page: header with location map, then tabs for its drives, uploads, users, logs and settings. In user mode
// it's connect's dashboard: the map, the device's name and buttons, its totals and the drives as cards
import {SEGMENT, api, auth, engagedFraction, memo, segmentAt, utcTimes, versionAtLeast} from "../api.js";
import {h, fmt, isMetric} from "../dom.js";
import {icon} from "../icons.js";
import {go, isOnline, link, onlineMark} from "../app.js";
import {deviceRecord, deviceLeft, onDeviceChange} from "../devices.js";
import {perf} from "../perf.js";
import {reverseLookup} from "../geocode.js";
import {deviceMap} from "../panes/map.js";
import {strip, warm} from "../panes/strip.js";
import {deviceName} from "./home.js";
import {usersSection} from "./users.js";
import {logsSection} from "./logs.js";
import {deviceUploads} from "./files.js";
import {settingsSection} from "./settings.js";
import {cnModal, cnTip, modeIcon} from "./cnui.js";
import {userMode} from "./connect/mode.js";
import {cnIcon, drawPinCar} from "./connect/icons.js";
import {routePath} from "./omnibox.js";
import {label, query} from "../data/query.js";
import {p2pChip} from "../provenance.js";

const DAY = 86400000, HOUR = 3600000, LIMIT = 50;
const READY_MS = 600;  // the longest a device page waits for its map, stats and drives before it's shown
const NARROW = "(max-width: 760px)";  // a phone's device page: pages.css's phone breakpoint
const DEVICE_MS = 5000;  // the longest a page of drives waits on the device's own list
const BATTERY_HEDGE_MS = 2500;  // the device's own answer for the car's battery, before athena is asked too

// the first page ends at the next hour boundary so prefetch and page share a cache key
const firstPageEnd = () => Math.ceil(Date.now() / HOUR) * HOUR;

// about how many drives the page opens with in view, under the map and the device's head, a card's or a row's height
// each: those are filled before it's shown
const firstScreen = (user) => Math.ceil((innerHeight - 200) / (user ? 160 : 60));

// on a pointer over the device's link (or over the switch to the other mode: user false): the page's data, and once the
// pointer stays a moment, its first drives' strips and places (not those of every device a sweep down the list passes)
let pointed = null;
export function prefetchDevice(dongleId, user = userMode()) {
  const routes = api.routes(dongleId, user ? firstPageEnd() - 365 * DAY : undefined, firstPageEnd(), LIMIT);
  routes.catch(() => {});
  api.deviceLocation(dongleId).catch(() => {});
  api.deviceStats(dongleId).catch(() => {});
  pointed = dongleId;
  setTimeout(() => pointed === dongleId && routes.then((list) => {
    for (const r of list.slice(0, firstScreen(user))) {
      warm(r, duration(r) / 1000);
      reverseLookup(r.start_lng, r.start_lat);
      reverseLookup(r.end_lng, r.end_lat);
    }
  }, () => {}), 100);
}

const duration = (r) => r.end_time_utc_millis - r.start_time_utc_millis;

// a drive's strip (panes/strip.js) and places, filled in when its row nears the viewport. One observer for every
// strip, so filling one never reads layout. The sprites and events come from a host that serves six at a time, so the
// rows further down wait for the first screen's (up to OPENING_MS) rather than share it
const OPENING_MS = 2000;
const fillers = new WeakMap();
const queue = [];
let draining = null, opening = Promise.resolve();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// root: the list's own scroller, if it has one (the margin reaches past the viewport's edges only)
export const nearObserver = (root = null) => new IntersectionObserver((entries, observer) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    observer.unobserve(e.target);
    queue.push(fillers.get(e.target));
  }
  // strips until 2 ms of the frame's budget are left, so a fast scroll through hundreds of drives stays smooth
  opening.then(() => draining ??= perf.tick(() => {
    while (queue.length) {
      queue.shift()();
      if (perf.left() <= 2) break;
    }
    if (!queue.length) { draining(); draining = null; }
  }, "drives"));
}, {root, rootMargin: "400px"});
const nearby = nearObserver();

// onPlaces(from, to) puts the places in, onSpans(spans) whatever the row shows of the spans. A drive in the first
// screen fills at once, holding what it loaded until `hold`: the rest of the screen's thumbnails and places are in too,
// so they come in together (not the spans, whose events on a long drive take much longer). Its strip's loaded says
// when it has those, shown when they're in the row. observer: the list's (nearObserver), if it scrolls itself
export function driveStrip(r, onSpans, onPlaces, hold, observer = nearby) {
  const s = strip(r, duration(r) / 1000);
  const fill = () => {
    const places = Promise.all([reverseLookup(r.start_lng, r.start_lat), reverseLookup(r.end_lng, r.end_lat)]);
    const loaded = Promise.all([s.decoded(), places]);
    s.fill(hold).then(onSpans, () => {});
    const shown = Promise.all([places, hold && loaded.then(() => hold)]).then(([[from, to]]) => onPlaces(from, to)).catch(() => {});
    return {loaded, shown};
  };
  if (hold) return Object.assign(s.el, fill());
  fillers.set(s.el, fill);
  observer.observe(s.el);
  return s.el;
}

// as connect writes them, in English whatever the locale: "Sunday, Oct 18" (on a phone "Sun, Oct 18"), "10:00"
const CN_DAY = Object.fromEntries(["long", "short"].flatMap((weekday) => [[weekday, new Intl.DateTimeFormat("en-US", {weekday, month: "short", day: "numeric"})],
  [`${weekday}-year`, new Intl.DateTimeFormat("en-US", {weekday, month: "short", day: "numeric", year: "numeric"})]]));
const cnDay = (weekday, t) => CN_DAY[new Date(t).getFullYear() === new Date().getFullYear() ? weekday : `${weekday}-year`].format(t);
const CN_TIME = new Intl.DateTimeFormat("en-US", {hour: "2-digit", minute: "2-digit", hourCycle: "h23"});
const cnTime = (t) => CN_TIME.format(t);
const cnDuration = (ms) => { const hr = Math.floor(ms / HOUR) % 24, min = Math.floor(ms / 60000) % 60; return `${hr > 0 ? `${hr} hr ` : ""}${min} min`; };
const cnDistance = (mi) => { const [v, unit] = fmt.distanceIn(mi); return `${+v.toFixed(1)} ${unit}`; };
const lines = (cls, first, second) => h("div", {class: cls}, h("p", {class: "cn-b"}, first), h("p", {}, second));

// the drive view's modules and hls.js, as a pointer comes over a drive: the first one opened waits on nothing cold
function prefetchDrive() {
  import("../panes/connect.js").catch(() => {});
  import("../panes/camera.js").then((m) => m.prefetch(), () => {});
}

// connect's DriveListItem: when, how long and how far, from and to, an arrow (wider than a phone), and the drive's strip
// along the bottom. A first screen's card says when its strip's loaded and shown (driveStrip)
function driveCard(r, hold) {
  const path = `/connect/${r.fullname.replace("|", "/")}`;
  const from = lines("cn-c-from", "", ""), to = lines("cn-c-to", "", "");
  const day = h("p", {class: "cn-b"}, h("span", {class: "cn-wide"}, cnDay("long", r.start_time_utc_millis)),
    h("span", {class: "cn-narrow"}, cnDay("short", r.start_time_utc_millis)));
  const s = driveStrip(r, () => {}, (a, b) => { cnPlace(from, a); cnPlace(to, b); }, hold);
  return Object.assign(h("a", {class: "cn-drive", href: path, onclick: link(path), onpointerenter: prefetchDrive},
    h("div", {class: "cn-drive-head"},
      h("div", {class: "cn-drive-grid"},
        h("div", {class: "cn-c-date"}, day, h("p", {}, `${cnTime(r.start_time_utc_millis)} to ${cnTime(r.end_time_utc_millis)}`, onDeviceBadge(r))),
        lines("cn-c-dur", cnDuration(duration(r)), distance(r, cnDistance)),
        from, to,
        h("div", {class: "cn-c-arrow"}, cnIcon("arrow", 32, "100%")))),
    s), {loaded: s.loaded, shown: s.shown});
}
// a drive only its device has: it isn't uploaded, and opens from the device itself while that's online
const onDeviceBadge = (r) => r.device_only && h("span", {class: "src-badge", title: "Not uploaded yet: read straight from the device, peer to peer"}, "on device");

// a drive's distance; a drive only its device has (data/live/p2p.js) says it once its segments are summed up
function distance(r, format) {
  const el = h("span", {}, r.miles ? "" : format(r.distance ?? 0));
  r.miles?.then((miles) => { el.textContent = format(miles); }, () => {});
  return el;
}

function cnPlace(el, loc) {
  if (!loc) return;
  el.firstChild.textContent = loc.place || "";
  el.lastChild.textContent = loc.details || "";
}

// a preserved drive outlives the device's retention; either mode's route menu preserves one. What was changed there
// holds over the cached lists' records: route name → preserved. A [data-preserve] element is its route's tag
const changed = new Map();
export const isPreserved = (r) => changed.get(r.fullname) ?? !!r.is_preserved;
export const markPreserved = (el, on) => el.replaceChildren(on ? h("span", {class: "tag"}, "preserved") : "");

// whether the drive is preserved as the device's preserved list says, which connect asks rather than trust the record
const listed = memo((name) => api.preservedRoutes(name.split("|")[0]).then((list) => Array.isArray(list) && list.some((r) => r.fullname === name)));
export const preservedNow = async (name) => changed.get(name) ?? listed(name);

// only its owner can, and only so many (useradmin's 403); route is the drive's record, which says so from then on
export async function setPreserved(route, on) {
  const name = route.fullname;
  if (!(await api.setRoutePreserved(name, on))?.success) throw new Error("unable to update");
  route.is_preserved = on;
  api.route.forget(name);  // the drive view asks again
  changed.set(name, on);
  for (const el of document.querySelectorAll(`[data-preserve="${name}"]`)) markPreserved(el, on);
}

// a date input's value for a time
export const isoDay = (t) => { const d = new Date(t); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };

// connect's DriveList, user mode's: its totals and Filter over the cards, the drives of the last year unless filtered
// (connect's filter: days within the last year), newest first, LIMIT at a time: each page is the drives that started
// before the last one's oldest, and the next loads as the end of the list scrolls near. Then connect's word on what's
// left. Developer mode's are driveList's
function drivesSection(device) {
  const dongleId = device.dongle_id;
  const body = h("div", {class: "cn-drives"});
  const foot = h("div", {class: "cn-more"});
  const status = h("p"), where = h("p", {class: "cn-where"});
  const filter = h("button", {class: "cn-filter", onclick: () => timeSelect(range, (r) => restart(r))}, icon("filter", 20), h("span", {}, "Filter"));
  let range = defaultRange(), end = range[1], gen = 0, done = false, loading = false;
  const seen = new Set();
  const near = new IntersectionObserver(([e]) => { if (e.isIntersecting && !loading && !done) loadMore(); }, {rootMargin: "800px 0px"});
  near.observe(foot);

  function restart(r) {
    range = r;
    end = range[1];
    done = false;
    body.replaceChildren();
    seen.clear();
    loadMore(++gen);
  }

  async function loadMore(g = gen) {
    loading = true;
    if (!body.children.length) status.textContent = "Loading...";
    let page;
    try {
      page = await drivesPage(device, range[0], end, seen);
    } catch (err) {
      if (g !== gen) return;
      status.textContent = `Couldn't load drives: ${err.message}`;
      loading = foot.hidden = false;
      return;
    }
    if (g !== gen) return;
    const {routes} = page;
    where.textContent = page.note;
    const fresh = routes.filter((r) => !seen.has(r.fullname));
    // the drives in the first screen come in together, once they're all loaded (or after OPENING_MS)
    const first = firstScreen(true), loaded = [], shown = [];
    let release;
    const hold = body.children.length < first && new Promise((r) => release = r);
    for (const r of fresh) {
      seen.add(r.fullname);
      const now = body.children.length < first && hold;
      body.append(driveCard(r, now));
      if (now) {
        loaded.push(body.lastChild.loaded);
        shown.push(body.lastChild.shown);
      }
    }
    if (hold) opening = Promise.race([Promise.allSettled(loaded), sleep(OPENING_MS)]).then(release);
    done = !page.more || !fresh.length;
    if (fresh.length) end = Math.min(...fresh.map((r) => r.start_time_utc_millis));
    loading = false;
    foot.hidden = false;
    // observed afresh, it says whether the end is still near
    near.unobserve(foot);
    near.observe(foot);
    // connect says there are no more past five drives, once there aren't
    const n = body.children.length;
    status.textContent = !n ? "No routes found in selected time range." : !done ? "Loading..." : n > 5 ? "There are no more routes found in selected time range." : "";
    status.parentElement.className = !n ? "cn-empty" : "cn-end";
    // ready once the first screen's thumbnails and places are in
    return Promise.all(shown);
  }
  const ready = loadMore();
  return Object.assign(h("div", {class: "cn-drivelist"},
    h("div", {class: "cn-drivelist-head"}, device.shared ? h("div") : cnStats(dongleId), filter),
    where, body, foot, h("div", {class: "cn-empty"}, status)), {ready});
}

// a page of drives from [t0, t1), newest first, through query.js: the API's, with what the device has of each laid
// over and those only it has (not uploaded yet) among them while it's online (data/live/p2p.js) within DEVICE_MS; the
// device's alone when the API can't be reached. seen: the names already listed.
// → {routes, more (whether an older page may follow), note: where they came from, when that's worth saying}
async function drivesPage(device, t0, t1, seen) {
  const dongleId = device.dongle_id, p2p = () => import("../data/live/p2p.js");
  const gate = async () => (await p2p()).gate(dongleId);
  const r = await query("drives", [
    {backend: "api", run: () => api.routes(dongleId, t0, t1, LIMIT)},
    {backend: "p2p", gate, run: async () => (await p2p()).deviceOnly(dongleId, new Set(seen.keys?.() ?? seen), t0, t1)},
  ], {key: dongleId, what: `drives of ${fmt.deviceName(device)}`});
  const page = r.value ?? [];
  for (const route of page) api.route.prime(route, route.fullname);
  if (r.from === "p2p") {
    const asked = r.tried.find((t) => t.backend === "api");
    return {routes: page, more: false, note: `From the device, peer to peer: ${label("api")} ${asked.outcome === "timeout" ? "timed out" : "didn't answer"}${asked.reason ? ` (${asked.reason})` : ""}`};
  }
  const routes = await overlay(dongleId, page, gate, page.length < LIMIT ? t0 : Math.min(...page.map((x) => x.start_time_utc_millis)), t1, seen);
  return {routes, more: page.length >= LIMIT, note: ""};
}

// the API's page as its device has it: those it has marked so their thumbnails and spans come from it, and those only
// it has among them. The API's alone when the device can't serve or doesn't answer within DEVICE_MS
async function overlay(dongleId, routes, gate, t0, t1, seen) {
  if (await gate()) return routes;
  const p2p = await import("../data/live/p2p.js"), names = new Set([...(seen.keys?.() ?? seen), ...routes.map((r) => r.fullname)]);
  // soft: a device slow to sum up its drives isn't one that's down
  const r = await query("drives", [{backend: "p2p", timeout: DEVICE_MS, soft: true, run: () => Promise.all([Promise.all(routes.map((x) => p2p.onDevice(x))), p2p.deviceOnly(dongleId, names, t0, t1)])
    .then(([have, only]) => [...have, ...only].sort((a, b) => b.start_time_utc_millis - a.start_time_utc_millis))}],
  {key: dongleId, what: "what the device has of the API's drives"}).catch(() => null);
  for (const route of r?.value ?? []) if (route.device_only) api.route.prime(route, route.fullname);
  return r?.value ?? routes;
}

// developer mode's drives: newest first, LIMIT at a time (the next as the end of the list nears), under a filter of their
// days or only the preserved ones and the view: a dense row each (list) or a card each, its strip on top (grid).
// Options, for the navigator's: compact (a narrow list, no view to pick), browse (false: a device that isn't the
// account's, whose drives can't be listed: only the ones shown), onOpen(name) (a drive's row opens it), observer (the
// list's scroller's nearObserver)
const VIEW_KEY = "ycpe_drive_view";
const savedView = () => { try { return localStorage.getItem(VIEW_KEY) === "grid" ? "grid" : "list"; } catch { return "list"; } };
const WHEN = new Intl.DateTimeFormat(undefined, {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false});
export function driveList(device, {compact = false, browse = true, onOpen = null, observer} = {}) {
  const dongleId = device.dongle_id;
  const rows = h("div", {class: `drive-rows${compact ? " compact" : savedView() === "grid" ? " grid" : ""}`});
  const view = !compact && viewPicker(savedView(), (v) => {
    rows.classList.toggle("grid", v === "grid");
    try { localStorage.setItem(VIEW_KEY, v); } catch {}
  });
  const note = h("p", {class: "muted small drive-note"});
  const more = h("button", {class: "drive-more", hidden: true, onclick: () => load()}, "older drives…");
  const which = driveFilter(() => restart());
  const near = new IntersectionObserver(([e]) => { if (e.isIntersecting && !more.hidden && !loading) load(); }, {rootMargin: "400px 0px"});
  near.observe(more);
  const seen = new Map();  // route name → its row
  const firstEnd = () => which.until() ?? firstPageEnd();
  let end = firstEnd(), gen = 0, loading = null, current = null, q = "";
  // the first page shares prefetchDevice's cache key
  const page = () => which.preserved()
    ? api.preservedRoutes(dongleId).then((routes) => ({routes: routes.map((r) => utcTimes({...r, is_preserved: true})), more: false, note: ""}))
    : drivesPage(device, which.since(), end, seen);
  // a drive's row, in its place by when it started (newest first)
  function add(r) {
    if (seen.has(r.fullname)) return seen.get(r.fullname);
    const row = driveRow(r, {onOpen, observer, thumb: !compact});
    seen.set(r.fullname, row);
    const after = [...rows.children].find((el) => el.start < row.start);
    rows.insertBefore(row, after ?? null);
    row.hidden = !matches(row);
    return row;
  }
  async function load() {
    if (!browse) return;
    const g = gen;
    more.disabled = true;
    note.textContent = seen.size ? "" : "Loading…";
    loading = page().then(({routes, more: older, note: from}) => {
      if (g !== gen) return;
      for (const r of routes) add(r);
      if (routes.length) end = Math.min(...routes.map((r) => r.start_time_utc_millis));
      more.hidden = which.preserved() || !older;
      note.textContent = seen.size ? from : which.preserved() ? "No preserved drives." : "No drives in this range.";
    }, (e) => { if (g === gen) note.textContent = `Couldn't load drives: ${e.message}`; });
    await loading;
    loading = null;
    more.disabled = false;
    mark();
    // observed afresh, it says whether the end is still near
    near.unobserve(more);
    near.observe(more);
  }
  function restart() {
    gen++;
    seen.clear();
    rows.replaceChildren();
    more.hidden = true;
    end = firstEnd();
    load();
  }
  function mark() {
    for (const row of seen.values()) row.classList.toggle("on", row.dataset.route === current);
  }
  const matches = (row) => !q || row.dataset.text.includes(q);
  const ready = load();
  if (!browse) note.textContent = "Not one of this account's devices: only the drive that's open.";
  return Object.assign(h("div", {class: "drive-list"}, h("div", {class: "drive-bar"}, browse && which.el, view?.el), rows, note, more), {
    ready,
    // the open drive (a route record, or null) marked, joining the list if it isn't in it yet
    show(route) {
      current = route?.fullname ?? null;
      if (route?.start_time_utc_millis) add(route);
      mark();
      if (current) seen.get(current)?.scrollIntoView({block: "nearest"});
    },
    // the rows whose text has q
    filter(text) {
      q = text.trim().toLowerCase();
      for (const row of seen.values()) row.hidden = !matches(row);
    },
  });
}

// the drive list's view, list or grid: onChange(view) as it's picked
function viewPicker(value, onChange) {
  const pick = (v) => { for (const b of buttons) b.setAttribute("aria-pressed", b.dataset.view === v); };
  const buttons = [["list", "List", "viewList"], ["grid", "Grid", "viewGrid"]].map(([v, label, glyph]) =>
    h("button", {class: "icon-btn", "data-view": v, title: label, "aria-label": label, onclick: () => { pick(v); onChange(v); }}, icon(glyph, 16)));
  pick(value);
  return {el: h("div", {class: "drive-view", role: "group", "aria-label": "View"}, h("span", {}, "view"), buttons)};
}

// a drive's thumbnail, the grid's: its first frame, and under a pointer the frame at that point of the drive, the
// strip's mark and the time there showing where. A segment's sprite is its frames side by side, each 128×96 with a black
// band under its 128×80 picture (sized 120% tall so the band falls outside, as the strip's); most have one frame, so
// how many is read off the image
const framesIn = memo((url) => new Promise((resolve) => {
  const img = new Image();
  img.onload = () => resolve(Math.max(1, Math.round(img.naturalWidth / (img.naturalHeight * 128 / 96))));
  img.onerror = () => resolve(1);
  img.src = url;
}));
function scrubThumb(r, strip) {
  const length = duration(r) / 1000, slots = Math.max(1, Math.ceil(length / SEGMENT));
  const time = h("span", {class: "drive-thumb-time", hidden: true});
  const mark = h("span", {class: "drive-mark", hidden: true});
  const img = h("i");
  const el = h("div", {class: "drive-thumb"}, img, time);
  strip.append(mark);
  let want = null;
  const frame = async (t) => {
    const slot = Math.max(0, Math.min(slots - 1, Math.floor(t / SEGMENT)));
    const url = api.segmentAsset(r, segmentAt(r, slot), "sprite.jpg");
    if (!url) return;
    want = t;
    const n = await framesIn(url);
    if (want !== t) return;  // the pointer moved on while the sprite loaded
    const i = Math.max(0, Math.min(n - 1, Math.floor((t - slot * SEGMENT) / (SEGMENT / n))));
    img.style.backgroundImage = `url(${url})`;
    img.style.backgroundSize = `${n * 100}% 120%`;
    img.style.backgroundPositionX = n > 1 ? `${(100 * i / (n - 1)).toFixed(3)}%` : "0";
  };
  // the first frame once the card's in the grid (none while it's a list's row)
  new IntersectionObserver(([e], o) => { if (e.isIntersecting) { o.disconnect(); if (want === null) frame(0); } }, {rootMargin: "400px"}).observe(el);
  el.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;  // a finger scrolls the page; a tap opens the drive
    const box = el.getBoundingClientRect(), at = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
    frame(at * length);
    time.textContent = `${fmt.clock(at * length)} / ${fmt.clock(length)}`;
    mark.style.left = `${(100 * at).toFixed(2)}%`;
    time.hidden = mark.hidden = false;
  });
  el.addEventListener("pointerleave", () => {
    frame(0);
    time.hidden = mark.hidden = true;
  });
  return el;
}

// a drive: when, how long, how far and how much engaged, from where to where, its strip (filled as it nears the view),
// on which openpilot (and whether it's preserved); its tooltip has the rest. The grid shows it as a card, its thumbnail
// (scrubThumb; thumb false: a list that's never a grid) on top. onOpen(name), observer: driveList's
function driveRow(r, {onOpen, observer, thumb}) {
  const name = r.fullname, start = r.start_time_utc_millis, path = routePath(name);
  const engaged = h("span"), places = h("span", {class: "drive-places"}), tag = h("span", {"data-preserve": name});
  markPreserved(tag, isPreserved(r));
  const s = driveStrip(r, (spans) => { engaged.textContent = ` · ${Math.round(100 * engagedFraction(spans, duration(r)))}%`; }, (from, to) => {
    if (!from && !to) return;
    places.textContent = `${placeName(from)} → ${placeName(to)}`;
    row.dataset.text += ` ${places.textContent.toLowerCase()}`;
  }, false, observer);
  const about = [name, r.platform, r.git_remote && `${r.git_remote} ${r.git_branch || ""}`, r.maxqlog != null && `${r.maxqlog + 1} segments`];
  const row = h("a", {class: "drive-row", href: path, onclick: link(path, onOpen && (() => onOpen(name))), onpointerenter: prefetchDrive,
    title: about.filter(Boolean).join("\n"), "data-route": name, "data-text": `${WHEN.format(start)} ${name} ${r.platform || ""} ${r.version || ""}`.toLowerCase()},
    h("span", {class: "drive-when"}, WHEN.format(start)),
    h("span", {class: "drive-nums"}, `${fmt.minutes(duration(r))} · `, distance(r, fmt.distance), engaged),
    places, h("span", {class: "drive-version"}, tag, onDeviceBadge(r), r.version), thumb && scrubThumb(r, s), s);
  return Object.assign(row, {start});
}
const placeName = (loc) => loc?.place || loc?.details || "?";

// the drive list's filter: the days from and to, or only the preserved drives. onChange() as it changes
function driveFilter(onChange) {
  const today = isoDay(Date.now());
  const from = h("input", {type: "date", class: "field", max: today, "aria-label": "From", onchange: () => { to.min = from.value; changed(); }});
  const to = h("input", {type: "date", class: "field", max: today, "aria-label": "To", onchange: () => changed()});
  const preserved = h("input", {type: "checkbox", onchange: () => changed()});
  const clear = h("button", {class: "icon-btn", title: "All drives", "aria-label": "Show all drives", hidden: true, onclick: () => {
    from.value = to.value = to.min = "";
    preserved.checked = false;
    changed();
  }}, icon("close", 12));
  const el = h("div", {class: "drive-filter", role: "group", "aria-label": "Filter"}, icon("filter", 14), h("label", {}, "from", from), h("label", {}, "to", to),
    h("label", {}, preserved, "preserved"), clear);
  function changed() {
    clear.hidden = !from.value && !to.value && !preserved.checked;
    onChange();
  }
  const day = (input, last) => input.value ? new Date(`${input.value}T${last ? "23:59:59.999" : "00:00"}`).getTime() : undefined;
  return {el, since: () => day(from), until: () => day(to, true), preserved: () => preserved.checked};
}

// connect's: from the start of the hour after this one, back a year
const defaultRange = () => [firstPageEnd() - 365 * DAY, firstPageEnd()];

// connect's TimeSelect: a start and an end day within the last year, kept on Save
async function timeSelect(range, onSave) {
  const [t0, t1] = range || defaultRange();
  const today = isoDay(Date.now()), yearAgo = isoDay(Date.now() - 365 * DAY);
  const start = h("input", {type: "date", min: yearAgo, max: today, value: isoDay(t0), onchange: () => {
    if (!start.value) return;
    end.min = start.value;
    if (end.value < start.value) end.value = start.value;
  }});
  const end = h("input", {type: "date", min: isoDay(t0), max: today, value: isoDay(t1), onchange: () => {
    if (end.value && end.value < start.value) end.value = start.value;
  }});
  const field = (label, input) => h("label", {class: "cn-ts-field"}, h("span", {}, label), input);
  const {el, paper} = cnModal("Filter drives", "cn-ts");
  paper.append(
    h("div", {class: "cn-ts-fields"}, field("Start date:", start), field("End date:", end)),
    h("hr"),
    h("div", {class: "cn-ts-buttons"},
      h("button", {class: "cnui-btn grey", onclick: () => el.close()}, "Cancel"),
      h("button", {class: "cnui-btn light", onclick: () => {
        el.close();
        onSave([new Date(`${start.value}T00:00`).getTime(), new Date(`${end.value}T23:59:59.999`).getTime()]);
      }}, "Save")));
}

// connect's totals: distance, drives and hours, the numbers bold
function cnStats(dongleId) {
  const el = h("div", {class: "cn-stats"});
  const stat = (n, unit) => h("div", {}, h("p", {class: "cn-b"}, n), h("p", {}, unit));
  el.ready = api.deviceStats(dongleId).then(({all}) => {
    el.replaceChildren(stat(Math.round(fmt.distanceIn(all.distance)[0]), isMetric() ? "kilometers" : "miles"),
      stat(all.routes, "drives"), stat(Math.round(all.minutes / 60), "hours"));
  }).catch(() => {});
  return el;
}

// the device's totals, on its page and over its drives in the navigator
export function stats(dongleId) {
  const el = h("span", {class: "stats muted"});
  const stat = (n, unit) => h("span", {}, `${n} ${unit}`);
  el.ready = api.deviceStats(dongleId).then(({all, week}) => {
    const [dist, unit] = fmt.distanceIn(all.distance), [weekDist] = fmt.distanceIn(week.distance);
    el.replaceChildren(stat(all.routes, "drives"), " · ", stat(Math.round(dist), unit), " · ", stat(Math.round(all.minutes / 60), "h"),
      h("span", {class: "stats-week"}, ` — this week ${week.routes} drives · ${Math.round(weekDist)} ${unit}`));
  }).catch(() => {});
  return el;
}

// the car battery's volts from an online device: its peripheralState (in millivolts) straight from it, peer to peer,
// else as connect asks athena for it; 0 when neither answers
const volts = (dongleId) => query("state", [
  {backend: "p2p", gate: async () => (await import("../data/live/p2p.js")).gate(dongleId),
    run: async () => (await import("../data/live/p2p.js")).latest(dongleId, "peripheralState")},
  {backend: "athena", run: () => api.athena(dongleId, "getMessage", {service: "peripheralState", timeout: 5000}).then((r) => r?.peripheralState)},
// a new connection takes a few seconds: athena is asked too once the device has had BATTERY_HEDGE_MS
], {key: dongleId, hedge: BATTERY_HEDGE_MS, what: "car battery"}).then((r) => r.value?.voltage / 1000 || 0, () => 0);

// the car's battery, as connect shows it for an online device; red under 11 V
function battery(device) {
  const el = h("span", {class: "battery", title: "Car battery", hidden: true});
  if (!isOnline(device)) return el;
  volts(device.dongle_id).then((v) => {
    el.replaceChildren(icon("battery", 14), v ? `${v.toFixed(1)} V` : "N/A");
    el.className = `battery ${!v ? "" : v < 11 ? "low" : "ok"}`;
    el.hidden = false;
  });
  return el;
}

// devices older than 0.11.2 can't stream, so connect has them take a still from each camera instead. User mode's is
// connect's pill
function snapshotButton(device, panel, user = false) {
  if (versionAtLeast(device, "0.11.2")) return null;
  const online = isOnline(device);
  const label = online ? "Take snapshot" : "Device offline";
  const glyph = () => modeIcon("camera", 16, "camera", 24);
  const b = h("button", {class: user ? "cn-pill" : "icon-btn", title: user ? null : label, "aria-label": label,
    disabled: !online, onclick: async () => {
    b.disabled = true;
    b.replaceChildren(h("span", {class: "spinner"}));
    try {
      let r = await api.athena(device.dongle_id, "takeSnapshot");
      if (!r?.jpegBack && !r?.jpegFront) r = await api.athena(device.dongle_id, "takeSnapshot");  // the cameras may be starting
      if (!r?.jpegBack && !r?.jpegFront) throw new Error("unable to fetch snapshot");
      panel.replaceChildren(snapshot(r.jpegBack, false), snapshot(r.jpegFront, true));
    } catch (err) {
      panel.replaceChildren(h("p", {class: "small error"}, err.message.includes("Device not registered") ? "device offline" : err.message));
    }
    panel.append(h("button", {class: "icon-btn", title: "Close", "aria-label": "Close the snapshot", onclick: () => { panel.hidden = true; }}, icon("close", 16)));
    panel.hidden = false;
    b.disabled = false;
    b.replaceChildren(glyph());
  }}, glyph());
  return user ? cnTip(b, "Take snapshot", "pill") : b;
}

// connect's DeviceInfo: the name (after commacare's badge), then clips, the livestream (a snapshot before 0.11.2) and
// the car's battery, or "device offline" with when it was last seen
function deviceInfo(device, snapshots) {
  const online = isOnline(device), live = `/${device.dongle_id}/live`;
  const buttons = h("div", {class: "cn-info-btns"},
    versionAtLeast(device, "0.11.2") ? cnTip(h("button", {class: "cn-pill", disabled: !online, "aria-label": "Livestream", onclick: link(live)}, cnIcon("livestream")), "Livestream", "pill")
      : snapshotButton(device, snapshots, true),
    cnBattery(device), p2pChip(device));
  // connect's scissors on the clips track's button, a pill as the others
  import("../panes/clips.js").then(({deviceClips}) => {
    const b = deviceClips(device);
    b.classList.replace("icon-btn", "cn-pill");
    cnTip(b, b.title, "pill");
    b.removeAttribute("title");
    b.replaceChildren(cnIcon("cut"));
    buttons.prepend(b);
  });
  const name = fmt.deviceName(device);
  return h("div", {class: "cn-info"}, h("div", {class: "cn-info-row"},
    h("div", {class: "cn-info-name"},
      device.commacare && h("img", {src: new URL("../icons/commacare.webp", import.meta.url), alt: "commacare", width: 22}),
      h("h2", {}, name.length > 16 ? `${name.slice(0, 16)}...` : name)),
    buttons));
}

const PING = new Intl.DateTimeFormat("en-US", {month: "short", day: "numeric", year: "numeric"});
const PING_TIME = new Intl.DateTimeFormat("en-US", {hour: "numeric", minute: "2-digit"});
function cnBattery(device) {
  if (!isOnline(device)) {
    const t = device.last_athena_ping * 1000;
    return cnTip(h("div", {class: "cn-battery off"}, h("p", {}, "device offline")),
      t ? `Last ping on ${PING.format(t)} at ${PING_TIME.format(t)}` : "no ping received from device", "pill");
  }
  const text = h("p", {class: "cn-volts"}, "N/A"), el = h("div", {class: "cn-battery"}, cnIcon("carBattery", 20), text);
  volts(device.dongle_id).then((v) => {
    if (!v) return;
    text.textContent = `${v.toFixed(1)}\u00a0V`;
    el.classList.add(v < 11 ? "low" : "ok");
  });
  return el;
}

const snapshot = (jpeg, interior) => jpeg ? h("img", {src: `data:image/jpeg;base64,${jpeg}`, alt: interior ? "Interior camera" : "Road camera"})
  : h("div", {class: "snapshot-missing"}, h("b", {}, interior ? "Interior snapshot not available" : "Snapshot not available"),
    interior && h("p", {}, "Enable “Record and Upload Driver Camera” on your device for interior camera snapshots"));

// the device's tabs: its drives (user mode's as connect's cards, all connect's dashboard shows), uploads, users, boot
// and crash logs and settings. The device page shows them under its head; the device pane
// (panes/device.js) beside a route. onSelect(key) is told of each tab shown; a key that names none is the first
export const DEVICE_TABS = {drives: "Drives", uploads: "Uploads", users: "Users", logs: "Logs", settings: "Settings"};

export function deviceTabs(device, onSelect = () => {}, extra = {}) {
  const dongleId = device.dongle_id, user = userMode();
  // the account lost the device (unpaired, or access removed)
  const forget = () => deviceLeft(dongleId);
  const base = {
    drives: () => user ? drivesSection(device) : driveList(device),
    uploads: () => deviceUploads(device),
    users: () => usersSection(device, forget),
    logs: () => h("div", {}, logsSection(dongleId, "boot"), logsSection(dongleId, "crash")),
    settings: () => settingsSection(device, () => go("/")),
  };
  // the page's own tabs ({key: [label, build]}) go after the drives
  const labels = {...DEVICE_TABS, ...Object.fromEntries(Object.entries(extra).map(([k, [label]]) => [k, label]))};
  const [drives, ...rest] = Object.entries(base);
  const sections = Object.fromEntries([drives, ...Object.entries(extra).map(([k, [, build]]) => [k, build]), ...rest]);
  const built = {};
  const id = `device-tabpanel-${++tabsMade}`;
  const body = h("div", {class: "tab-body", role: "tabpanel", id});
  const bar = h("nav", {class: "page-tabs", role: "tablist"});
  const first = Object.keys(sections)[0];
  const select = (key) => {
    if (!sections[key]) key = first;
    built[key] ||= sections[key]();
    body.replaceChildren(built[key]);
    built[key].resume?.();
    for (const b of bar.children) {
      b.classList.toggle("on", b.dataset.tab === key);
      b.setAttribute("aria-selected", b.dataset.tab === key);
    }
    body.setAttribute("aria-labelledby", `${id}-${key}`);
    // a phone's strip scrolls: bring the tab into it, once the page is shown (user mode has no tabs: the gear opens settings)
    const reveal = () => bar.querySelector(".on").scrollIntoView({inline: "nearest", block: "nearest"});
    if (bar.isConnected) reveal(); else if (!user) perf.invalidate({name: "device-tabs", render: reveal});
    onSelect(key);
  };
  bar.append(...Object.keys(sections).map((key) => h("button", {class: "tab", role: "tab", id: `${id}-${key}`,
    "aria-controls": id, "data-tab": key, onclick: () => select(key)}, labels[key])));
  return {bar, body, select, first};
}
let tabsMade = 0;

// going back to a device page (from a drive, say) shows it as it was: the open tab, the scroll (user mode: the drives). Any
// other way there builds it afresh, and a kept page is dropped a few minutes after it was built, or on signing in or out.
// Pages leave on a navigation, which says where they were scrolled.
const KEEP = 5 * 60e3;
const kept = new Map();  // dongle id → {el, tab, select, scroll, until, dispose}
let traverse = false;  // the navigation under way goes back or forward through history
// a page dropped, or replaced by one built afresh, lets go of its map
const drop = (id) => { kept.get(id)?.dispose(); kept.delete(id); };
auth.on(() => { for (const id of kept.keys()) drop(id); });
// a device that changed (renamed, gone) is built afresh next time, its kept page dropped then (it may still be shown)
onDeviceChange((id) => { if (kept.has(id)) kept.get(id).until = 0; });
globalThis.navigation?.addEventListener("navigate", (e) => {
  traverse = e.navigationType === "traverse";
  for (const k of kept.values()) if (k.el.isConnected) k.scroll = k.el.parentElement.scrollTop;
});

function restore(k) {
  const was = k.tab;
  k.select(new URLSearchParams(location.search).get("tab"));
  const scroll = k.tab === was ? k.scroll : 0;
  // before the first frame that shows it
  perf.invalidate({name: "device-scroll", render: () => { if (k.el.isConnected) k.el.parentElement.scrollTop = scroll; }});
  return k.el;
}

// shown once its map, stats and first drives are in (or after READY_MS), so the page it replaces stays until then
// rather than flashing an empty one
export async function devicePage(dongleId) {
  for (const [id, k] of kept) if (k.until < Date.now()) drop(id);
  const back = traverse;
  traverse = false;  // a render without a navigation (a retry, the device list changing) builds afresh
  if (back && kept.get(dongleId)?.user === userMode()) return restore(kept.get(dongleId));
  const device = await deviceRecord(dongleId);
  const user = userMode();
  const keep = {tab: null, scroll: 0};
  const online = isOnline(device), map = deviceMap(device, api.deviceLocation(dongleId).catch(() => null), user ? {connect: true, drawPin: drawPinCar} : undefined);
  const snapshots = h("div", {class: "snapshot", hidden: true});
  // on a phone the map is a tab of its own (after the drives) rather than beside the device's details, which it crowded
  const narrow = matchMedia(NARROW), head = h("div", {class: "device-head"}), mapTab = h("div", {class: "device-map-tab"});
  // the open tab rides in the URL's ?tab=
  const {bar, body, select, first} = deviceTabs(device, (key) => {
    if (key === "map" && !narrow.matches) return select(first);  // a wide screen has it beside the details
    if (!user) (key === "map" ? mapTab : head).append(map);
    keep.tab = key;
    const url = new URL(location.href);
    if (key === first) url.searchParams.delete("tab"); else url.searchParams.set("tab", key);
    history.replaceState(history.state, "", url);
  }, user ? {} : {map: ["Map", () => mapTab]});

  if (user) {
    select(new URLSearchParams(location.search).get("tab"));
    return keepPage(dongleId, keep, select, map, h("div", {class: "cn-dash"}, map, deviceInfo(device, snapshots), snapshots, body));
  }
  const actions = h("span", {class: "device-actions"}, battery(device), snapshotButton(device, snapshots), p2pChip(device));
  // what can be done with it, between what it is and its tabs: stream it live, cut clips (once it says it can)
  const live = `/${dongleId}/live`;
  const buttons = h("div", {class: "device-buttons"},
    h("a", {class: `button small${online ? "" : " disabled"}`, href: live, onclick: online ? link(live) : (e) => e.preventDefault(),
      "aria-disabled": String(!online), title: online ? "Stream its cameras and messages" : "Device offline"}, icon("play", 14), "Live"));
  import("../panes/clips.js").then(({deviceClips}) => {  // loaded after the page
    const b = deviceClips(device);
    b.classList.replace("icon-btn", "button");
    b.classList.add("small");
    b.removeAttribute("title");
    b.append("Clips");
    buttons.append(b);
  });
  head.append(
    h("div", {class: "device-info"},
      h("h2", {}, onlineMark(device), deviceName(device)),
      actions,
      h("div", {class: "kv"},
        h("span", {class: "mono"}, dongleId),
        device.device_type && h("span", {}, fmt.deviceType(device.device_type)),
        device.openpilot_version && h("span", {}, `openpilot ${device.openpilot_version}`),
        onlineMark(device, "seen")),
      stats(dongleId),
      buttons),
    map);
  select(new URLSearchParams(location.search).get("tab"));
  // widened past a phone's with the map's tab open: back to the drives, the map beside the details
  const widened = () => { if (!narrow.matches && keep.tab === "map") select(first); };
  narrow.addEventListener("change", widened);
  const el = h("div", {class: "page device-page"}, head, snapshots, bar, body);
  return keepPage(dongleId, keep, select, map, el, () => narrow.removeEventListener("change", widened));
}

async function keepPage(dongleId, keep, select, map, el, dispose = () => {}) {
  drop(dongleId);
  kept.set(dongleId, Object.assign(keep, {el, select, user: userMode(), until: Date.now() + KEEP, dispose: () => { dispose(); map.dispose(); }}));
  const ready = [map.ready, el.querySelector(".stats, .cn-stats")?.ready, el.querySelector(".tab-body")?.firstChild?.ready];
  await Promise.race([Promise.allSettled(ready), sleep(READY_MS)]);
  await new Promise(requestAnimationFrame);  // in the frame after the one its drives were built in, not sharing it
  return el;
}
