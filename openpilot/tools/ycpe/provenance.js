// where the data shown comes from, for people: the device page's peer-to-peer chip, a route's sources line, and the
// status panel's Sources (each backend's health per device, and the last queries with what each tried)
import {h} from "/dom.js";
import {health} from "/data/health.js";
import {BACKENDS, describeTried, fellBack, label, queries} from "/data/query.js";

const AGO = new Intl.RelativeTimeFormat(undefined, {numeric: "auto", style: "narrow"});
const ago = (t) => {
  const s = Math.round((t - Date.now()) / 1000);
  return Math.abs(s) < 60 ? AGO.format(s, "second") : AGO.format(Math.round(s / 60), "minute");
};

// the state, as a dot's class and a few words
function said(e) {
  if (e.state === "up") return {cls: "up", text: "peer to peer", title: `The device answers peer to peer${e.ms != null ? ` (${e.ms} ms)` : ""}: drives, files and its state come straight from it`};
  if (e.state === "down") return {cls: e.until > Date.now() ? "down" : "off", text: "cloud only", title: `Peer to peer: ${e.reason}. Data comes from comma's servers instead`};
  if (e.state === "probing") return {cls: "probing", text: "connecting…", title: "Reaching the device peer to peer"};
  return {cls: "unknown", text: "peer to peer", title: "Not tried yet: the device is asked when its data is first needed"};
}

// whether the device page's data comes from the device itself (data/live/p2p.js), kept current as queries find out
export function p2pChip(device) {
  const dongle = device.dongle_id, dot = h("i"), text = h("span");
  const el = h("span", {class: "src-chip", role: "status"}, dot, text);
  const show = () => {
    const s = said(health.get("p2p", dongle));
    el.dataset.state = s.cls;
    text.textContent = s.text;
    el.title = s.title;
  };
  show();
  // its reason up front (an openpilot too old, the device offline), before anything has asked
  import("/data/live/p2p.js").then((m) => m.gate(dongle)).then(show, () => {});
  // pages are built before they're attached: it stops listening once it has been shown and is taken away
  let shown = false;
  const off = health.on((e) => {
    if (el.isConnected) shown = true;
    else if (shown) return off();
    if (!e || e.backend === "p2p" && e.key === dongle) show();
  });
  return el;
}

// a route record's sources (data/sources.js routeRecord's provenance), as a line for its menu
export function routeSources(route) {
  const p = route.provenance;
  if (!p) return null;
  const overlaid = p.overlay === "p2p" ? ", the device's own segments laid over it" : "";
  return h("div", {class: "src-line"}, h("span", {class: "src-badge", "data-from": p.from}, label(p.from)),
    h("span", {class: "muted small"}, `record from ${label(p.from)}${overlaid}`),
    fellBack(p.tried) && h("div", {class: "muted small"}, describeTried(p.tried)));
}

const what = (q) => [q.op, q.what].filter(Boolean).join(" · ");
const fromText = (q) => Array.isArray(q.from) ? q.from.map(label).join(", ") || "nothing" : q.from ? label(q.from) : "nothing";

// the status panel's section (app.js)
export function sourcesSection() {
  const states = h("div", {class: "src-states"}), recent = h("div", {class: "src-recent"});
  function update() {
    const all = health.all().filter((e) => e.state !== "unknown").sort((a, b) => a.backend.localeCompare(b.backend) || a.key.localeCompare(b.key));
    states.replaceChildren(...(all.length ? all.map((e) => h("div", {class: "src-state", "data-state": said(e).cls},
      h("i"), h("b", {}, label(e.backend)), e.key && h("span", {class: "mono muted"}, ` ${e.key.slice(0, 8)}`),
      h("span", {class: "muted"}, ` ${e.state}${e.ms != null && e.state === "up" ? ` · ${e.ms} ms` : ""}${e.reason ? ` · ${e.reason}` : ""} · ${ago(e.at)}`),
      e.state === "down" && e.until > Date.now() && h("span", {class: "muted"}, ` · skipped for ${Math.ceil((e.until - Date.now()) / 1000)} s`)))
      : [h("p", {class: "muted small"}, "Nothing asked yet.")]));
    // newest first; those that had to fall back stand out
    recent.replaceChildren(...queries.recent().slice(-12).reverse().map((q) => h("div", {class: `src-query${fellBack(q.tried) ? " fell" : ""}`},
      h("span", {}, what(q)), h("span", {class: "muted"}, ` ← ${fromText(q)}`),
      h("div", {class: "muted small"}, describeTried(q.tried) || "—"))));
  }
  update();
  const offs = [health.on(update), queries.on(update)], tick = setInterval(update, 1000);
  const about = Object.values(BACKENDS).filter((b) => b.about).map((b) => `${b.label}: ${b.about}`).join("\n");
  return {
    title: "Sources", actions: h("span", {class: "muted small", title: about}, "device first, then comma's servers"),
    body: h("div", {}, states, h("h5", {}, "Recent"), recent),
    closed: () => { offs.forEach((off) => off()); clearInterval(tick); },
  };
}
