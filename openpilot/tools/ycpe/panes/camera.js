// the camera pane: qcamera through hls.js, or full-res road/wide/driver video decoded in a worker (WebCodecs,
// else wasm). It follows the clock: each render shows the frame at clock.t, or the newest one decoded so far.
// Each open camera publishes its segments to status.js; while the playhead waits on one, the pane says so.
// Once logs are loading, the onroad alert at the playhead shows over the picture, as in cabana.
import {SEGMENT, api, segmentAt, slotCount} from "/api.js";
import {h, css, idle, listeners} from "/dom.js";
import {icon} from "/icons.js";
import {status} from "/status.js";
import {CAMERA_NAMES, SOURCES, routeCameraFiles, routeCameras} from "/data/sources.js";
import {FPS, SEGMENT_FRAMES, cameraTime, frameAt} from "/data/video/frames.js";
import {HTTP_HINTS} from "/data/errors.js";
import {frameRenderer} from "/data/video/gl.js";
import {liveVideo} from "/panes/live.js";
import {userMode} from "/pages/connect/mode.js";
import {cnIcon} from "/pages/connect/icons.js";
import {progress as cnProgress} from "/pages/cnui.js";

css(new URL("./camera.css", import.meta.url));  // not awaited: shared, see can/common.js

const ALERT_STATUS = ["normal", "prompt", "critical"];  // selfdriveState.alertStatus
// each camera's lane in status.js, in this order
const LANES = ["fcamera", "ecamera", "dcamera", "qcamera"];
const lane = (camera) => ({label: CAMERA_NAMES[camera].lane, order: LANES.indexOf(camera) + 1});
const AHEAD = 8;          // frames decoded ahead of the playhead while playing
const BACK = 19;          // frames kept behind the playhead for stepping backwards while paused (one GOP)
const SCRUB_MS = 100;     // seeks closer together than this are a scrub: keyframes only until it settles
const MIN_RATE = 0.0625;  // the slowest <video> playbackRate; slower playback seeks frame by frame
const QCAMERA_BYTES_PER_S = 37e3;
const HLS = "https://cdn.jsdelivr.net/npm/hls.js@1.6.7/dist/hls.light.min.js";  // 348 KB, too big to vendor
const HLS_SRI = "sha384-voUqi4Z0V5OBtD0Fe5jaAgsk8ZD/RDweFf6rHo9CrwrIyfJh304PNzV/VxKIWfMG";
const SOFTWARE = "This browser has no hardware HEVC decoder (Chrome on Linux needs VA-API), so video decodes in software.";
const UNBUILT = "full-res needs hardware HEVC or a built hevc.wasm (tools/ycpe/data/video/build.sh)";
const NO_AUDIO = "Enable audio recording through the \"Record and Upload Microphone Audio\" toggle on your device";
const MUTED = "ycpe_muted";
// connect's words for a video that isn't there (user mode)
const NOT_UPLOADED = "This video segment has not uploaded yet or has been deleted.", UNABLE = "Unable to load video";

// why hls.js gave up on a fragment, for the status panel: the HTTP answer, else its own detail ("fragLoadTimeOut")
function hlsReason(data) {
  const code = data.response?.code, detail = data.details?.replace(/([A-Z])/g, " $1").toLowerCase();
  const why = code ? `HTTP ${code}${HTTP_HINTS[code] ? ` · ${HTTP_HINTS[code]}` : ""}` : code === 0 ? "network error (offline, blocked, or the connection dropped)" : data.error?.message;
  return [why, detail].filter(Boolean).join(" · ") || "failed";
}

// the qcamera's sound (the device's microphone, when it records it): muted until unmuted, as connect starts, and the
// choice is kept. Chrome won't start sound before the page's first click or key, so until then it plays muted
export const sound = {...listeners(), muted: localStorage.getItem(MUTED) !== "0",
  silent: () => sound.muted || !navigator.userActivation.hasBeenActive,
  set(muted) {
    sound.muted = muted;
    localStorage.setItem(MUTED, muted ? "1" : "0");
    sound.emit();
  }};

// connect's mute button; show(has) keeps it current, has being whether the video has a sound track
export function muteButton(cls, size) {
  let shown = "", on = false;  // on: sound is heard, as last shown (a click is what lets Chrome play it)
  const el = h("button", {class: cls, onclick: () => sound.set(on)});
  return {el, show(has) {
    on = has && !sound.silent();
    if (shown === `${has} ${on}`) return;
    shown = `${has} ${on}`;
    el.disabled = !has;
    el.title = has ? "" : NO_AUDIO;
    el.ariaLabel = on ? "Mute" : "Unmute";
    el.replaceChildren(icon(on ? "volumeUp" : "volumeOff", size));
  }};
}

export function create(ctx, state) {
  // a live session's road camera stands in for the qcamera, which only a route has
  let camera = CAMERA_NAMES[state.camera] ? state.camera : "qcamera";
  if (ctx.route.live && camera === "qcamera") camera = "fcamera";
  let source = null;
  const note = h("div", {class: "camera-note", hidden: true});
  const bar = h("i");
  const waitText = h("span");
  const progress = h("div", {class: "camera-progress"}, bar);
  const glyph = h("span", {class: "camera-glyph"});  // user mode's, over the text: connect's spinner or its error
  const overlay = h("div", {class: "camera-buffering", hidden: true}, glyph, waitText, progress);
  let overlaid = "";
  const picker = h("select", {class: "camera-picker", title: "Camera", onchange: (e) => use(e.target.value)},
    Object.entries(CAMERA_NAMES).map(([k, {name}]) => h("option", {value: k}, name)));
  const alertEl = h("div", {class: "camera-alert", hidden: true});
  let alerted = "";
  const mute = muteButton("camera-mute", 16);  // shown for a video with sound
  const fromEl = h("div", {class: "camera-from", hidden: true});
  let fromShown = null;
  const el = h("div", {class: "camera-pane"});
  // audio: whether the video shown has a sound track; from(t): the source of the segment at t (data/sources.js), once known
  const pane = {name: "camera", el, audio: false, save: () => ({camera}), dispose,
    from: (t) => source.from?.(t) ?? null,
    render() {
      source.render();
      showAlert();
      showFrom();
      mute.el.hidden = !pane.audio;
      mute.show(pane.audio);
    }};

  // selfdriveState's alert at the playhead; the DOM changes only with it
  function showAlert() {
    const store = ctx.peekStore(), at = (f) => store.valueAt(`/selfdriveState/${f}`, ctx.clock.t);
    const text = store && at("alertSize") ? [at("alertText1"), at("alertText2")].filter(Boolean).join("\n") : "";
    const alertStatus = text ? ALERT_STATUS[at("alertStatus")] || "normal" : "";
    if (`${alertStatus} ${text}` === alerted) return;
    alerted = `${alertStatus} ${text}`;
    alertEl.hidden = !text;
    alertEl.textContent = text;
    alertEl.dataset.status = alertStatus;
  }

  // where the segment at the playhead comes from: the device itself, peer to peer, or comma's servers (or another source)
  function showFrom() {
    const from = pane.from(ctx.clock.t);
    if (from === fromShown) return;
    fromShown = from;
    fromEl.hidden = !from;
    fromEl.dataset.from = from;
    fromEl.textContent = {p2p: "device", api: "cloud"}[from] ?? SOURCES[from]?.label ?? from;
    fromEl.title = from === "p2p" ? "Straight from the device, peer to peer" : from === "api" ? "From comma's servers: the device is offline or no longer has it" : "";
  }

  // the overlay over the last frame, dimmed: text with a progress bar at f (0..1), text alone (f null), or nothing.
  // kind ("wait" or "absent") has user mode draw connect's spinner instead, or its error over the text
  const cover = (text, f, kind) => {
    const key = text === null ? "" : `${text} ${f}`;
    if (key === overlaid) return;  // renders run every frame while playing
    overlaid = key;
    overlay.hidden = text === null;
    if (userMode() && kind !== overlay.dataset.kind) glyph.replaceChildren(kind === "wait" ? cnProgress(50, "#fff", 4) : cnIcon("error"));
    overlay.dataset.kind = kind;
    el.classList.toggle("buffering", text !== null);
    if (text === null) return;
    waitText.textContent = text;
    progress.hidden = f === null;
    bar.style.width = `${(100 * (f || 0)).toFixed(1)}%`;
  };
  const ui = {
    say(text = "", title = "") {
      note.textContent = text;
      note.title = title || text;  // the note is cut to one line
      note.hidden = !text;
    },
    // the playhead waits on a segment: {text, f} with f the fraction loaded, or null
    wait: (b) => cover(b ? `buffering ${b.text}` : null, b?.f || 0, "wait"),
    // the playhead is where the camera has no file: why, or null; said: what connect says instead, in user mode
    absent: (why, said) => cover(userMode() && said || why, null, "absent"),
  };

  function show(src, why) {
    source?.dispose();
    source = src;
    ui.say(why);
    ui.absent(null);
    pane.audio = false;
    fromShown = null;
    el.replaceChildren(src.el, alertEl, overlay, picker, mute.el, note, fromEl);
    ctx.perf.invalidate(pane);
  }

  // the full-res canvas and its renderer outlive a switch of camera: a new WebGL context costs ~13 ms
  let screen = null;
  function fullresScreen() {
    if (!screen) {
      const canvas = h("canvas");
      screen = {canvas, restored: () => {}, draw: frameRenderer(canvas, () => screen.restored())};
    }
    screen.canvas.hidden = true;  // a canvas is black until its first frame, or shows the last camera's
    return screen;
  }

  function use(cam) {
    camera = picker.value = cam;
    if (ctx.route.live) show(liveVideo(ctx, pane, cam, CAMERA_NAMES[cam].name, {...ui, use}));
    else if (cam === "qcamera") show(qcamera(ctx, pane, ui));
    else show(fullres(ctx, pane, cam, fullresScreen(), {...ui, fail: (why) => show(qcamera(ctx, pane, ui), why)}));
  }

  const offs = ["t", "play"].map((ev) => ctx.clock.on(ev, () => ctx.perf.invalidate(pane)));
  offs.push(sound.on(() => ctx.perf.invalidate(pane)));
  let disposed = false;
  offs.push(ctx.onStore((store) => !disposed && offs.push(store.on("segment", () => ctx.perf.invalidate(pane)))));  // its alerts
  function dispose() {
    disposed = true;
    for (const off of offs) off?.();
    source.dispose();
  }

  use(camera);
  // a camera the route has no file of can't be picked; a live session's cameras are whatever the source sends
  if (!ctx.route.live) {
    routeCameras(ctx.route).then((have) => {
      if (disposed) return;
      for (const o of picker.options) {
        o.disabled = !have.has(o.value);
        o.textContent = `${CAMERA_NAMES[o.value].name}${o.disabled ? ctx.route.loose ? " (no files)" : " (not uploaded)" : ""}`;
      }
    }, () => {});
  }
  return pane;
}

// hls.js (the light build: no subtitles, alternate audio or DRM) loads with the first qcamera pane, or ahead of it as a
// pointer comes over a drive (prefetch), not with the page.
// It runs in the origin that holds the auth tokens, so the CDN's copy must match the pinned hash. It downloads right
// away but runs in idle time: its ~20 ms evaluation would otherwise pile onto the busy frames of a cold load. (Chrome's
// native HLS would skip it, but its player stalls the compositor ~65 ms on every start, and hangs on a seek past the
// video's last frame.)
let hlsReady = null;
const loadHls = () => hlsReady ||= new Promise((resolve, reject) => {
  const attrs = {integrity: HLS_SRI, crossorigin: "anonymous"};
  document.head.append(h("link", {rel: "preload", as: "script", href: HLS, ...attrs}));
  idle(() => document.head.append(h("script", {src: HLS, ...attrs, onload: () => resolve(window.Hls), onerror: reject})), 1000);
});
export const prefetch = () => loadHls().catch(() => {});

// the HLS player plays along with the clock and corrects drift by nudging its rate; paused, it seeks to each t.
// Where the route has no qcamera file there's nothing to wait for: the pane says so, and with none at all it drops
// its player. A segment that fails to load stops the player until the next seek, play or reconnect.
function qcamera(ctx, pane, {wait, absent}) {
  const video = h("video", {playsinline: true, preload: "auto"});
  video.muted = sound.silent();  // the property: the attribute set after creation doesn't mute it, and only a muted video plays unasked
  const lanes = status.source("qcamera", lane("qcamera"));
  const count = Math.ceil(ctx.clock.duration / SEGMENT);
  lanes.count(count);
  const loading = new Set();
  let hls = null, gone = false, files = null, list = null, src = null;  // files[k]: slot k's file, once known; list: our playlist's blob URL
  let failed = null, lastT = 0;  // failed: {n, t}, the segment that didn't load and the playhead then

  // segments the <video> has buffered, from its time ranges
  const update = () => {
    const r = video.buffered;
    let seconds = 0;
    for (let n = 0; n < count; n++) {
      const a = n * SEGMENT, b = Math.min(ctx.clock.duration, a + SEGMENT);
      let have = 0;
      for (let i = 0; i < r.length; i++) have += Math.max(0, Math.min(b, r.end(i)) - Math.max(a, r.start(i)));
      seconds += have;
      lanes.seg(n, files && !files[n] ? "missing" : have >= 0.98 * (b - a) ? "ready" : failed?.n === n ? "error" : loading.has(n) ? "loading" : "idle",
        {source: files?.[n]?.source, text: failed?.n === n ? failed.text : null});
    }
    lanes.bytes({memory: seconds * QCAMERA_BYTES_PER_S});
  };
  const retry = () => {
    if (!failed || gone || !hls) return;
    // connect keeps saying a segment is missing through a seek, until a fragment plays
    failed = userMode() && failed.missing ? {...failed, t: ctx.clock.t} : null;
    hls.loadSource(src);  // hls.js skips a failed fragment as a gap for good: start over, and render() seeks back
    update();
  };
  const listed = routeCameraFiles(ctx.route, "qcamera").catch(() => null).then((found) => {
    if (gone) return;
    files = found;
    if (hls && files && !files.some(Boolean)) {  // a player started on the API's playlist, with nothing to play
      hls.destroy();
      hls = null;
    }
    update();
    ctx.perf.invalidate(pane);
  });
  // the API's playlist doesn't wait on the listing, which only says what's missing (the daemon's walk of the sources
  // takes ~0.6 s); a range's, loose files' or a route on its device's playlist is made from it
  const own = ctx.route.loose || ctx.route.range || ctx.route.p2p;
  Promise.all([loadHls(), own && listed]).then(([Hls]) => {
    if (gone || files && !files.some(Boolean)) return;
    src = own ? list = playlist(ctx.route, files) : api.qcameraUrl(ctx.route);
    // no Media Source for hls.js (Safari before 17.1, some iOS 17 builds): Safari's own HLS plays the API's playlist,
    // though not one of ours from a blob
    if (!Hls.isSupported()) {
      if (list || !video.canPlayType("application/vnd.apple.mpegurl")) return absent("this browser can't play qcamera", UNABLE);
      video.src = src;
      return;
    }
    hls = new Hls({maxBufferLength: 20});
    // the codecs hls.js finds say whether there's sound, as connect reads it
    hls.on(Hls.Events.BUFFER_CODECS, (e, data) => {
      pane.audio = !!data.audio;
      sound.emit();
    });
    hls.on(Hls.Events.FRAG_LOADING, (e, {frag}) => { loading.add(frag.sn); update(); });
    hls.on(Hls.Events.FRAG_BUFFERED, (e, {frag}) => {
      loading.delete(frag.sn);
      if (failed?.missing && userMode()) failed = null;
      update();
    });
    hls.on(Hls.Events.ERROR, (e, data) => {
      // a fragment out of retries isn't fatal when there's no other level to switch to, but it never loads. User mode
      // says a missing one is missing at once, as connect does
      const {retryCount, retryConfig} = data.errorAction || {}, missing = data.response?.code === 404;
      if (!data.fatal && !(data.frag && retryConfig && retryCount >= retryConfig.maxNumRetry) && !(userMode() && missing)) return;  // hls.js retries
      if (data.type === Hls.ErrorTypes.MEDIA_ERROR) return hls.recoverMediaError();
      failed = {n: data.frag?.sn ?? Math.floor(video.currentTime / SEGMENT), t: ctx.clock.t, missing, text: hlsReason(data)};
      console.warn(`qcamera: segment ${failed.n} failed: ${failed.text}`, {url: data.frag?.url ?? data.url, source: files?.[failed.n]?.source, hls: data});
      loading.clear();
      update();
      ctx.perf.invalidate(pane);
    });
    hls.loadSource(src);
    hls.attachMedia(video);
  }, () => absent("hls.js failed to load", UNABLE));
  for (const ev of ["loadedmetadata", "seeked", "canplay", "waiting"]) video.addEventListener(ev, () => ctx.perf.invalidate(pane));
  video.addEventListener("progress", update);
  const offPlay = ctx.clock.on("play", retry);
  addEventListener("online", retry);
  // a segment the device couldn't serve came from comma's servers after all (data/live/p2p.js)
  const cloud = (e) => {
    for (const f of files || []) if (f?.url === e.detail) f.source = "api";
  };
  addEventListener("ycpe:p2p-cloud", cloud);

  return {
    el: video,
    from: (t) => files?.[Math.floor(t / SEGMENT)]?.source,
    render() {
      const {playing, rate} = ctx.clock, t = cameraTime(ctx.peekStore(), ctx.route, "qcamera", ctx.clock.t);
      const n = Math.floor(t / SEGMENT);
      // a seek retries: any move while paused, a jump while playing
      if (failed && (playing ? Math.abs(ctx.clock.t - lastT) > 1 : ctx.clock.t !== failed.t)) retry();
      lastT = ctx.clock.t;
      if (files && !files[n]) {
        lanes.buffering(null);
        absent(files.some(Boolean) ? `no qcamera for segment ${segmentAt(ctx.route, n)}` : "no qcamera for this route", NOT_UPLOADED);
        if (!video.paused) video.pause();
        return;
      }
      const stalled = video.readyState < 3 && (playing || video.seeking || video.readyState < 2);
      if (failed && stalled) {
        lanes.buffering(null);
        return absent(`segment ${segmentAt(ctx.route, failed.n)} failed to load · seek or play to retry`, failed.missing ? NOT_UPLOADED : UNABLE);
      }
      const b = stalled && {n, text: `segment ${segmentAt(ctx.route, n)}`};
      lanes.buffering(b || null);
      wait(b);
      if (video.muted !== sound.silent()) video.muted = sound.silent();  // sound comes on with the page's first click or key
      if (video.readyState < 1 || video.seeking) return;  // "seeked" renders again with the latest t
      const drift = video.currentTime - t;
      if (playing && rate >= MIN_RATE) {
        if (Math.abs(drift) > Math.max(1, rate)) video.currentTime = t;
        video.playbackRate = Math.abs(drift) < 1 / FPS ? rate : Math.max(MIN_RATE, rate * Math.min(2, Math.max(0.5, 1 - drift)));
        if (video.paused) video.play().catch(() => {});
      } else {
        if (!video.paused) video.pause();
        if (Math.abs(drift) > 0.5 / FPS) video.currentTime = t;
      }
    },
    dispose() {
      gone = true;
      offPlay();
      removeEventListener("online", retry);
      removeEventListener("ycpe:p2p-cloud", cloud);
      lanes.remove();
      hls?.destroy();
      if (list) URL.revokeObjectURL(list);
      video.removeAttribute("src");
      video.load();
    },
  };
}

// a window of decoded frames around the playhead, filled by the decoder worker
function fullres(ctx, pane, camera, screen, {say, wait, absent, fail}) {
  const {canvas, draw} = screen;
  screen.restored = () => { shown = -1; ctx.perf.invalidate(pane); };
  const worker = new Worker("/data/video/decoder.js", {type: "module"});
  const lanes = status.source(camera, lane(camera));
  const frames = new Map();  // n → VideoFrame, or I420 planes from the software decoder
  let ready = false, software = false, shown = -1, last = -1, asked = "", missingSince = 0, decoded = 0, fps = 0;
  let jumped = 0, settle = 0, scrubbing = false;  // when the playhead last jumped; a render once a scrub settles
  let gone = false;

  const badge = () => say([software && "software decode", software && fps && `${fps} fps`].filter(Boolean).join(" · "), SOFTWARE);
  let waitingOn = null;
  const waitText = (b) => {
    const f = b.total ? b.loaded / b.total : 0;
    return {n: b.n, text: `segment ${segmentAt(ctx.route, b.n)}${f ? ` · ${Math.round(100 * f)}%` : ""}`, f};
  };
  const buffering = (b) => {
    waitingOn = b;
    const w = b && waitText(b);
    lanes.buffering(w);
    wait(w);
  };

  let have = [], from = [];  // whether each slot has a file, and where that came from
  // a segment the device couldn't serve came from comma's servers after all (data/live/p2p.js)
  let cloud = null;
  sources(ctx.route, camera).then(({urls, keys, segs, ...src}) => {
    if (gone) return;
    have = segs.map((_, k) => !!urls[k]);
    from = src.from;
    cloud = (e) => urls.forEach((u, k) => { if (u === e.detail) from[k] = "api"; });
    addEventListener("ycpe:p2p-cloud", cloud);
    if (!have.some(Boolean)) return fail(`no ${CAMERA_NAMES[camera].name} camera files, showing qcamera`);
    lanes.count(segs.length);
    worker.postMessage({urls, keys});
    ready = true;
    ctx.perf.invalidate(pane);
  }).catch(() => gone || fail("camera files unavailable, showing qcamera"));

  worker.onmessage = ({data}) => {
    if (data.unbuilt) return fail(UNBUILT);
    if (data.unsupported) return fail("this browser can't decode HEVC, showing qcamera");
    if (data.backend) {
      software = data.backend !== "hardware";
      badge();
    } else if (data.seg !== undefined) {
      lanes.seg(data.seg, data.state, {...data, source: from[data.seg]});
    } else if (data.buffering !== undefined) {
      buffering(data.buffering);
    } else if (data.memory !== undefined) {
      let held = 0;
      for (const f of frames.values()) held += f.data?.byteLength ?? f.allocationSize();
      lanes.bytes({memory: data.memory + held, disk: data.disk});
      lanes.rate(data.rate);
      fps = (data.decoded - decoded) * 2;
      decoded = data.decoded;
      ctx.perf.mark(`${camera} decode`, `${fps} fps · ${frames.size} held`);
      badge();
    } else {
      frames.set(data.n, data.frame);
      ctx.perf.invalidate(pane);
    }
  };

  return {
    el: canvas,
    from: (t) => from[Math.floor(t / SEGMENT)],
    render() {
      if (!ready) return;
      const n = frameAt(ctx.peekStore(), ctx.route, camera, ctx.clock.t), slot = Math.floor(n / SEGMENT_FRAMES);
      if (!have[slot]) absent(`no ${CAMERA_NAMES[camera].name} camera for segment ${segmentAt(ctx.route, slot)}`);
      else wait(waitingOn && waitText(waitingOn));
      const playing = ctx.clock.playing, back = n < last ? BACK : 0, now = performance.now();
      if (!playing && Math.abs(n - last) > 1) {
        scrubbing = now - jumped < SCRUB_MS;
        jumped = now;
        clearTimeout(settle);
        settle = setTimeout(() => ctx.perf.invalidate(pane), SCRUB_MS);
      } else if (now - jumped >= SCRUB_MS) {
        scrubbing = false;
      }
      last = n;
      // hardware decoders have few output buffers, so playback keeps only what's ahead
      const lo = n - (playing ? 1 : BACK), closed = [], buffers = [];
      for (const [k, f] of frames) {
        if (k >= lo && k <= n + AHEAD) continue;
        if (f.data) buffers.push(f.data.buffer);  // planes go back to the worker for reuse
        else f.close();
        frames.delete(k);
        closed.push(k);
      }

      let best = -1;
      for (const k of frames.keys()) if (k <= n && k > best) best = k;
      if (best !== shown && best >= 0) {
        if (draw(frames.get(best))) {
          canvas.hidden = false;
          shown = best;
        } else {
          ctx.perf.invalidate(pane);  // the shaders are still linking
        }
      }
      // a keyframe (or older frame) stands in until the exact one decodes; that wait is the seek's time
      if (best === n && missingSince) {
        ctx.perf.mark(`${camera} seek`, `${Math.round(performance.now() - missingSince)} ms`);
        missingSince = 0;
      } else if (best !== n && !missingSince) {
        missingSince = performance.now();
      }

      const want = {at: n, to: n + (playing ? AHEAD : 2), back, playing, keyOnly: scrubbing};
      const key = `${want.at} ${want.to} ${scrubbing}`;
      if (key !== asked || closed.length) worker.postMessage({want, closed, buffers}, buffers);
      asked = key;
    },
    dispose() {
      gone = true;
      removeEventListener("ycpe:p2p-cloud", cloud);
      lanes.remove();
      worker.terminate();
      for (const f of frames.values()) f.close?.();
      frames.clear();
    },
  };
}

// the camera's per-segment files from the route's source: the device's HEVC, cached in OPFS under the logs' key
// scheme, unless the daemon has it on its disk. Loose routes (dropped files, direct links) have just the files they
// came with. All of it is by timeline slot (a range plays its segments back to back); segs[k] is slot k's
// segment, from[k] the source of its file.
async function sources(route, camera) {
  const files = await routeCameraFiles(route, camera);
  const segs = Array.from({length: slotCount(route)}, (_, k) => segmentAt(route, k));
  const urls = segs.map((_, k) => files[k]?.url);
  const keys = segs.map((n, k) => files[k] && `${route.fullname.replace("|", "/")}/${n}/${files[k].file}`);
  const from = segs.map((_, k) => files[k]?.source);
  return {urls, keys, segs, from};
}

// an HLS playlist of qcamera files by timeline slot, for a loose route (which the API doesn't have) or a range of
// a route; segments it lacks are gaps, and a jump to a segment not next to the last restarts the timestamps
function playlist(route, files) {
  const lines = ["#EXTM3U", "#EXT-X-VERSION:3", `#EXT-X-TARGETDURATION:${SEGMENT}`, "#EXT-X-PLAYLIST-TYPE:VOD"];
  for (let k = 0, last = null; k < slotCount(route); k++) {
    const n = segmentAt(route, k);
    if (last !== null && n !== last + 1) lines.push("#EXT-X-DISCONTINUITY");
    const f = files?.[k];
    lines.push(`#EXTINF:${SEGMENT},`, ...f ? [] : ["#EXT-X-GAP"], new URL(f?.url ?? `gap${n}.ts`, location.href).href);
    last = f ? n : null;
  }
  lines.push("#EXT-X-ENDLIST");
  return URL.createObjectURL(new Blob([lines.join("\n")], {type: "application/vnd.apple.mpegurl"}));
}
