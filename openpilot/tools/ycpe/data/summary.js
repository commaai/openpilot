// a segment as comma's servers sum it up from its qlog (events.json, coords.json, sprite.jpg), for a segment read from
// its device: run in the log worker on the decompressed qlog. Times are route milliseconds or seconds, from the route's
// initData, which every segment repeats.
import {decode, index} from "./message.js";

const SPRITE = [128, 80, 12];  // a sprite's frames' size and count: one per 5 s, as the servers cut them
const M_PER_MI = 1609.344;
const DAY = 86400e3, EPOCH = Date.UTC(2016, 0);  // a wall clock before this wasn't set yet

// → {start (wall ms at route time 0, or null), end (route s of the segment's last message), events, coords, miles,
// thumbnail (jpeg bytes or null), init: {version, gitBranch, gitRemote, gitCommit}, platform}
export function summarize(schema, bytes) {
  const idx = index(schema, bytes);
  const all = (service) => {
    const s = idx.get(service);
    return s ? s.at.map((at, k) => [s.mono[k], decode(schema, bytes.subarray(at, at + s.size[k]))[service]]) : [];
  };
  const first = (service) => all(service)[0] ?? [];
  const [mono0, init] = first("initData");
  if (mono0 === undefined) throw new Error("no initData in the qlog");
  const ms = (mono) => Math.round((mono - mono0) / 1e6);

  let last = mono0;
  for (const s of idx.values()) last = Math.max(last, s.mono.at(-1));

  // state changes, as the servers' events.json has them
  const events = [];
  let was = "";
  for (const [mono, s] of all("selfdriveState")) {
    const data = {enabled: s.enabled, alertStatus: s.alertStatus, state: s.state}, key = JSON.stringify(data);
    if (key !== was) events.push({type: "state", route_offset_millis: ms(mono), data});
    was = key;
  }
  for (const [mono] of all("userBookmark")) events.push({type: "user_bookmark", route_offset_millis: ms(mono)});

  const gps = idx.has("gpsLocationExternal") ? "gpsLocationExternal" : "gpsLocation";
  const fixes = all(gps).filter(([, g]) => g.hasFix && (g.latitude || g.longitude));
  const coords = fixes.map(([mono, g]) => ({t: ms(mono) / 1000, lat: g.latitude, lng: g.longitude, speed: Math.round(g.speed * 1000) / 1000}));
  // the distance by the speed between fixes, which a parked car's wandering fixes don't add to
  let dist = 0;
  for (let k = 1; k < coords.length; k++) dist += (coords[k - 1].speed + coords[k].speed) / 2 * (coords[k].t - coords[k - 1].t) / M_PER_MI;

  // the wall clock at route time 0: from the clock as it ran, else from a GPS fix
  const clocks = all("clocks").filter(([, c]) => c.wallTimeNanos / 1e6 > EPOCH);
  const wall = clocks.length ? clocks[0][1].wallTimeNanos / 1e6 - ms(clocks[0][0])
    : init.wallTimeNanos / 1e6 > EPOCH ? init.wallTimeNanos / 1e6
    : fixes.length ? fixes[0][1].unixTimestampMillis - ms(fixes[0][0]) : null;

  const [, thumb] = first("thumbnail"), [, cp] = first("carParams");
  return {
    start: wall > EPOCH && wall < Date.now() + DAY ? Math.round(wall) : null,
    end: ms(last) / 1000, events, coords, miles: dist, thumbnail: thumb?.thumbnail ?? null,
    init: {version: init.version, gitBranch: init.gitBranch, gitRemote: init.gitRemote, gitCommit: init.gitCommit},
    platform: cp?.carFingerprint || null,
  };
}

// a sprite of the thumbnail, cropped to the frames' aspect and repeated in every frame (a qlog has one a minute)
export async function sprite(jpeg) {
  const [w, h, n] = SPRITE, image = await createImageBitmap(new Blob([jpeg], {type: "image/jpeg"}));
  const sw = Math.min(image.width, image.height * w / h), sh = sw * h / w;
  const canvas = new OffscreenCanvas(w * n, h), g = canvas.getContext("2d");
  for (let k = 0; k < n; k++) g.drawImage(image, (image.width - sw) / 2, (image.height - sh) / 2, sw, sh, k * w, 0, w, h);
  image.close();
  return new Uint8Array(await (await canvas.convertToBlob({type: "image/jpeg", quality: 0.85})).arrayBuffer());
}
