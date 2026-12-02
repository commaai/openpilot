// comma API client: a JWT in localStorage (or the local daemon's), plain fetch. The token is read lazily so workers can import this.
import {daemon} from "./daemon.js";
import {listeners} from "./dom.js";

const TOKEN_KEY = "comma_jwt";
const setting = (key) => globalThis.localStorage?.getItem(key);
const API = "https://api.commadotai.com";
// athena and billing answer CORS for *.comma.ai and localhost:3000
const ATHENA = "https://athena.comma.ai";
const BILLING = "https://billing.comma.ai";
export const USERADMIN = "https://useradmin.comma.ai/";
const billing = (method, endpoint, opts) => request(method, endpoint, {...opts, host: BILLING});

// each provider's authorize page, the API's redirect for it, and what it's asked for
const OAUTH = {
  google: {url: "https://accounts.google.com/o/oauth2/auth", redirect: "g", params: {type: "web_server",
    client_id: "45471411055-ornt4svd2miog6dnopve7qtmh5mnu6id.apps.googleusercontent.com", response_type: "code",
    scope: "https://www.googleapis.com/auth/userinfo.email", prompt: "select_account"}},
  github: {url: "https://github.com/login/oauth/authorize", redirect: "h", params: {client_id: "28c4ecb54bb7272cb5a4", scope: "read:user"}},
  apple: {url: "https://appleid.apple.com/auth/authorize", redirect: "a",
    params: {client_id: "ai.comma.login", response_type: "code", response_mode: "form_post", scope: "name email"}},
};

// sign-in state: the token, the signed-in user (v1/me, cached), and subscribers to changes
const authSubs = listeners();
let user = null;
let refused = null;  // a token the API turned down (expired, revoked): not sent again until signing in

// fn(reason): reason is "expired" when the API refused the token, rather than the user signing in or out
function authChanged(reason) {
  user = null;
  for (const cache of apiCaches) cache.clear();  // what one account could read isn't the next one's
  for (const k of Object.keys(sessionStorage)) if (k.startsWith("ycpe_")) sessionStorage.removeItem(k);
  authSubs.emit(reason);
}

export const auth = {
  token() {
    const token = setting(TOKEN_KEY) || daemon.jwt();
    return token !== refused ? token : null;
  },
  isAuthenticated: () => !!auth.token(),
  viaDaemon: () => !setting(TOKEN_KEY) && auth.isAuthenticated(),  // ~/.comma/auth.json through serve.py
  user: () => (user ??= auth.isAuthenticated() ? get("v1/me/").catch(() => null) : Promise.resolve(null)),
  on: authSubs.on,
  setToken(token, viaDaemon = false) {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else {
      localStorage.removeItem(TOKEN_KEY);
      daemon.useJwt(viaDaemon);
    }
    refused = null;
    authChanged();
  },
  signOut: () => auth.setToken(null),
  useDaemon: () => auth.setToken(null, true),
  // the API answered 401 to this token; the daemon's stays on for the next page load, in case it's renewed
  expired(token) {
    if (token !== auth.token()) return;  // already handled
    refused = token;
    if (setting(TOKEN_KEY) === token) localStorage.removeItem(TOKEN_KEY);
    authChanged("expired");
  },

  // the provider sends the code to the API, which redirects it back to <host>/auth/?code=..&provider=..
  loginUrl(provider) {
    const {url, redirect, params} = OAUTH[provider];
    return `${url}?` + new URLSearchParams({redirect_uri: `https://api.comma.ai/v2/auth/${redirect}/redirect/`, state: `service,${location.host}`, ...params});
  },

  // a fresh 90-day token for the code; exchangeCode also signs in with it
  async newToken(code, provider) {
    const resp = await fetch(`${API}/v2/auth/`, {
      method: "POST",
      headers: {"Content-Type": "application/x-www-form-urlencoded"},
      body: new URLSearchParams({code, provider}),
    });
    if (!resp.ok) throw new ApiError(resp.status, await resp.text());
    const {access_token} = await resp.json();
    if (!access_token) throw new Error("no token in the sign-in response");
    return access_token;
  },
  exchangeCode: async (code, provider) => auth.setToken(await auth.newToken(code, provider)),

  // a pasted developer JWT is kept only if the API accepts it
  async useToken(token) {
    const resp = await fetch(`${API}/v1/me/`, {headers: {Authorization: `JWT ${token}`}});
    if (!resp.ok) throw new ApiError(resp.status, resp.status === 401 ? "that token isn't valid" : await resp.text());
    auth.setToken(token);
  },
};

// a JWT's claims, without checking it (the API does that), or null if it isn't one
export function jwtClaims(token) {
  try {
    return JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
  } catch {
    return null;
  }
}

class ApiError extends Error {
  constructor(status, body) {
    super(`API ${status}: ${body}`);
    this.status = status;
  }
}

async function request(method, endpoint, {params, body, host = API, headers = {}} = {}) {
  const url = new URL(endpoint, host + "/");
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== undefined && v !== null) url.searchParams.set(k, v);
  }
  const token = auth.token();
  if (token) headers["Authorization"] = "JWT " + token;
  if (body) headers["Content-Type"] = "application/json";
  const resp = await fetch(url, {method, headers, body: body ? JSON.stringify(body) : undefined});
  if (resp.status === 401 && token) auth.expired(token);
  if (!resp.ok) throw new ApiError(resp.status, await resp.text());
  return resp.json();
}
const get = (endpoint, params) => request("GET", endpoint, {params});

// a read kept in sessionStorage until expires(value) (ms), so a reload doesn't wait ~1 s on the API again
async function sessionCached(key, load, expires) {
  const hit = JSON.parse(sessionStorage.getItem(key) || "null");
  if (hit && hit.until > Date.now()) return hit.value;
  const value = await load();
  sessionStorage.setItem(key, JSON.stringify({value, until: expires(value)}));
  return value;
}

// signed URLs carry their expiry (se=); a file list is good until the first one lapses, less a margin
function signedUntil(files) {
  let until = Date.now() + 10 * 60e3;
  for (const urls of Object.values(files)) for (const u of urls || []) {
    const se = Date.parse(new URL(u).searchParams.get("se") || "");
    if (se) until = Math.min(until, se - 5 * 60e3);
  }
  return until;
}

// reads are cached for the session (or ttl ms) so revisits never wait on the network; failures are not kept
const apiCaches = new Set();
export function memo(fn, key = (...args) => JSON.stringify(args), ttl = Infinity) {
  const cache = new Map(), at = new Map();
  apiCaches.add(cache);
  const wrapped = (...args) => {
    const k = key(...args);
    if (!cache.has(k) || performance.now() - at.get(k) > ttl) {
      at.set(k, performance.now());
      cache.set(k, fn(...args).catch((e) => { cache.delete(k); throw e; }));
    }
    return cache.get(k);
  };
  wrapped.prime = (value, ...args) => { at.set(key(...args), performance.now()); cache.set(key(...args), Promise.resolve(value)); };
  wrapped.forget = (...args) => cache.delete(key(...args));
  return wrapped;
}

// a route record with the device listing's utc times, for those that only come with time strings (v1/route, the
// preserved list)
export function utcTimes(r) {
  r.start_time_utc_millis ??= Date.parse(r.start_time + "Z");
  r.end_time_utc_millis ??= Date.parse(r.end_time + "Z");
  return r;
}

// a device record with when it was fetched (s): it says whether the device was online then (app.js isOnline)
const fetched = (device) => ({...device, fetched_at: Date.now() / 1000});

// a route's signed file URLs, kept for the tab until the first lapses (re-read each minute); forget() drops both copies
const routeFiles = memo((routeName) => sessionCached(`ycpe_files_${routeName}`, () => get(`v1/route/${routeName}/files`), signedUntil), undefined, 60e3);
const forgetFiles = routeFiles.forget;
routeFiles.forget = (routeName) => { sessionStorage.removeItem(`ycpe_files_${routeName}`); forgetFiles(routeName); };

export const api = {
  me: () => auth.user(),
  devices: () => get("v1/me/devices/").then((list) => list.map(fetched)),
  // signed out, a device is never readable: answer the API's 401 without asking
  device: memo(async (dongleId) => {
    if (!auth.isAuthenticated()) throw new ApiError(401, "signed out");
    return fetched(await get(`v1.1/devices/${dongleId}/`));
  }, undefined, 60e3),  // its online state ages
  deviceStats: memo((dongleId) => get(`v1.1/devices/${dongleId}/stats`), undefined, 60000),
  deviceLocation: memo((dongleId) => get(`v1/devices/${dongleId}/location`)),
  setDeviceAlias: (dongleId, alias) => request("PATCH", `v1/devices/${dongleId}/`, {body: {alias}}),
  deviceUsers: (dongleId) => get(`v1/devices/${dongleId}/users`),
  addDeviceUser: (dongleId, email) => request("POST", `v1/devices/${dongleId}/add_user`, {body: {email}}),
  // an empty body removes the signed-in user, so that's its own call and never a missing email
  removeDeviceUser: async (dongleId, email) => {
    if (!email) throw new Error("removing a user needs their email");
    return request("POST", `v1/devices/${dongleId}/del_user`, {body: {email}});
  },
  leaveDevice: (dongleId) => request("POST", `v1/devices/${dongleId}/del_user`, {body: {}}),
  unpairDevice: (dongleId) => request("POST", `v1/devices/${dongleId}/unpair`),
  // a form post, as connect sends it; its 401 is the device's pair token failing, not ours, so never auth.expired
  async pilotPair(pairToken) {
    const resp = await fetch(`${API}/v2/pilotpair/`, {method: "POST", headers: {Authorization: `JWT ${auth.token()}`},
      body: new URLSearchParams({pair_token: pairToken})});
    if (!resp.ok) throw new ApiError(resp.status, await resp.text());
    return resp.json();
  },
  // the owner's comma prime billing; 403 and 404 mean there's none this account can see
  primeSubscription: (dongleId) => billing("GET", "v1/prime/subscription", {params: {dongle_id: dongleId}})
    .catch((e) => { if (e.status === 403 || e.status === 404) return null; throw e; }),
  // prime's other billing calls, as connect makes them. Checkout and the portal answer {url} on Stripe, which comes back
  // to <origin>/<dongle>/prime (from checkout with ?stripe_success=<session id> or ?stripe_cancelled=1)
  prime: {
    subscribeInfo: (dongle_id) => billing("GET", "v1/prime/subscribe_info", {params: {dongle_id}}),
    checkout: (dongle_id, sim_id, plan) => billing("POST", "v1/prime/stripe_checkout", {body: {dongle_id, sim_id, plan}}),
    session: (dongle_id, session_id) => billing("GET", "v1/prime/stripe_session", {params: {dongle_id, session_id}}),
    portal: (dongle_id) => billing("GET", "v1/prime/stripe_portal", {params: {dongle_id}}),
    switchPlan: (dongle_id, plan, sim_id = null) => billing("POST", "v1/prime/switch_plan", {body: {dongle_id, plan, sim_id}}),
    cancel: (dongle_id) => billing("POST", "v1/prime/cancel", {body: {dongle_id}}),
  },
  // the referral code and rewards; 403 for accounts that don't own a device eligible for them
  referrals: () => billing("GET", "v1/referrals"),
  // signed blob urls, oldest first
  bootlogs: memo((dongleId) => get(`v1/devices/${dongleId}/bootlogs`)),
  crashlogs: memo((dongleId) => get(`v1/devices/${dongleId}/crashlogs`)),

  // routes that overlap [start, end] in unix millis, newest first
  routes: memo((dongleId, start, end, limit = 50) => get(`v1/devices/${dongleId}/routes_segments`, {start, end, limit})),
  preservedRoutes: (dongleId) => get(`v1/devices/${dongleId}/routes/preserved`),
  // the device listing carries the share credentials and utc times; v1/route is the fallback for public routes
  route: memo(async (routeName) => {
    const dongleId = routeName.split("|")[0];
    const [r] = auth.isAuthenticated() ? await get(`v1/devices/${dongleId}/routes_segments`, {route_str: routeName}).catch(() => []) : [];
    if (r) return r;
    return utcTimes(await get(`v1/route/${routeName}/`));
  }),
  routeFiles,
  setRoutePublic: (routeName, isPublic) => request("PATCH", `v1/route/${routeName}/`, {body: {is_public: isPublic}}),
  setRoutePreserved: (routeName, preserved) => request(preserved ? "POST" : "DELETE", `v1/route/${routeName}/preserve`),

  // paths are "<route>--<segment>/<file name>" without the dongle id
  uploadUrls: async (dongleId, paths) => (await request("POST", `v1/${dongleId}/upload_urls/`, {body: {paths, expiry_days: 7}})).map((r) => r.url),
  athenaOfflineQueue: (dongleId) => get(`v1/devices/${dongleId}/athena_offline_queue`),
  // JSON-RPC on the device; with an expiry, athena queues the call while the device is offline
  async athena(dongleId, method, params, expiry) {
    const resp = await request("POST", dongleId, {host: ATHENA, body: {id: 0, jsonrpc: "2.0", method, params, expiry}}).catch((e) => {
      // athena answers browsers only on localhost:3000 (CORS), where the API takes any port: a fetch that never left
      throw e instanceof TypeError && location.hostname === "localhost" && location.port !== "3000"
        ? new Error(`athena.comma.ai doesn't answer pages on port ${location.port}: serve ycpe on localhost:3000`) : e;
    });
    if (resp.error) throw new Error(resp.error.data?.message || resp.error.message || String(resp.error));
    return resp.result;
  },

  // public routes need no share credentials
  qcameraUrl: (route) => `${API}/v1/route/${route.fullname}/qcamera.m3u8` +
    (route.share_sig ? "?" + new URLSearchParams({exp: route.share_exp, sig: route.share_sig}) : ""),
  // per-segment derived assets live next to the route on the CDN, or are derived from what its device has (route.p2p,
  // data/live/p2p.js); null for routes in neither
  segmentAsset: (route, segment, name) => route.p2p?.segs.has(segment) ? `${route.p2p.base}${route.fullname.split("|")[1]}--${segment}/${name}`
    : route.url ? `${route.url}/${segment}/${name}` : null,
};

// connect's version check: "0.10" is at least "0.9.4"; a device that doesn't say is older than anything
export function versionAtLeast(device, version) {
  if (!device.openpilot_version) return false;
  const have = device.openpilot_version.split(".");
  for (const [i, want] of version.split(".").map(Number).entries()) {
    const v = have[i] ? parseInt(have[i], 10) : 0;
    if (!Number.isInteger(v) || v < want) return false;
    if (v > want) return true;
  }
  return true;
}

export const SEGMENT = 60;  // nominal seconds per segment, until a segment's real span is known

// the segment a timeline slot plays: a route opened with a range (data/sources.js routeRecord) plays its segments
// back to back, so slot k is segment_numbers[k]; otherwise the slot is the segment
export const segmentAt = (route, slot) => route.range ? route.segment_numbers[slot] : slot;
// the timeline slot at time t of duration (the last runs to the end), and the segment playing there
export const slotAt = (t, duration) => Math.max(0, Math.min(Math.floor(t / SEGMENT), Math.ceil(duration / SEGMENT) - 1));
export const segmentAtTime = (route, t, duration) => segmentAt(route, slotAt(t, duration));
// how many slots the timeline has: a range's segments, else the route's
export const slotCount = (route) => route.range ? route.segment_numbers.length : (route.maxqlog ?? -1) + 1;
const memoKey = (route) => `${route.fullname}/${route.range ?? ""}`;

// a per-segment asset for each slot, with the seconds its times move by to land there. A few requests at a time:
// issuing one per segment at once is a long task on long routes. One starts now, and each answer adds another
// worker up to 8, so no single task issues them all
async function assets(route, name) {
  const out = new Array(slotCount(route));
  const workers = [];
  let next = 0;
  const worker = async () => {
    while (next < out.length) {
      const slot = next++, n = segmentAt(route, slot);
      const url = api.segmentAsset(route, n, name);
      const resp = url && await fetch(url).catch(() => null);
      if (workers.length < 8 && next < out.length) workers.push(worker());
      out[slot] = {shift: (slot - n) * SEGMENT, data: resp?.ok ? await resp.json() : []};
    }
  };
  workers.push(worker());
  for (let i = 0; i < workers.length; i++) await workers[i];
  return out;
}

// GPS fixes [{t (route seconds), lat, lng, speed, dist}] from the per-segment coords.json
export const routeCoords = memo(async (route) => (await assets(route, "coords.json")).flatMap(({shift, data}) =>
  shift ? data.map((c) => ({...c, t: c.t + shift})) : data), memoKey);

// engaged, alert, override and bookmark spans from the per-segment events, in route milliseconds
export const routeEvents = memo(async (route) => {
  const events = (await assets(route, "events.json")).flatMap(({shift, data}) => data.map((ev) => shift ? {...ev, route_offset_millis: ev.route_offset_millis + shift * 1000} : ev))
    .sort((a, b) => a.route_offset_millis - b.route_offset_millis);
  const spans = [];
  const open = {};
  const track = (kind, active, t) => {
    if (open[kind] && !active) {
      open[kind].end = t;
      open[kind] = null;
    } else if (!open[kind] && active) {
      open[kind] = {kind, start: t, end: null};
      spans.push(open[kind]);
    }
  };
  for (const ev of events) {
    const t = ev.route_offset_millis;
    if (ev.type === "user_flag" || ev.type === "user_bookmark") spans.push({kind: "bookmark", start: t, end: t + 1000});
    if (ev.type !== "state") continue;
    track("engaged", ev.data.enabled, t);
    track("alert", ev.data.alertStatus === "userPrompt" || ev.data.alertStatus === 1, t);
    track("critical", ev.data.alertStatus === "critical" || ev.data.alertStatus === 2, t);
    track("override", ev.data.state === "overriding" || ev.data.state === "preEnabled", t);
  }
  const duration = route.end_time_utc_millis - route.start_time_utc_millis;
  for (const s of spans) if (s.end === null) s.end = duration;
  return spans;
}, memoKey);

export function engagedFraction(spans, duration) {
  const ms = spans.reduce((sum, s) => sum + (s.kind === "engaged" ? s.end - s.start : 0), 0);
  return duration > 0 ? Math.min(1, ms / duration) : 0;
}
