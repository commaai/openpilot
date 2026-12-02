// the navigator: developer mode's left sidebar, always there. One box on top (the omnibox: Enter opens whatever it
// names, typing filters what's under it), then a file explorer of two levels. The top: the account's devices (each a
// link to its page, which has its drives and panels), what streams live, logs on this machine, and the routes opened
// lately. A drive opened goes down into its device: back to the top, the device's name (to its page), its drives with
// the open one marked. It follows the open place: the device shown is marked at the top.
import {auth} from "/api.js";
import {h, fmt} from "/dom.js";
import {icon} from "/icons.js";
import {daemon, needsDaemon} from "/daemon.js";
import {isOnline, link, onlineMark} from "/app.js";
import {onDeviceChange} from "/devices.js";
import {omnibox, recentRoutes, routePath} from "/pages/omnibox.js";
import {loginPath} from "/pages/login.js";
import {prefetchDevice, driveList, nearObserver} from "/pages/device.js";

const DEMO_ROUTE = "5beb9b58bd12b691|0000010a--a51155e496";
const WHEN = new Intl.DateTimeFormat(undefined, {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false});

// hooks: devices() and me() the account's; openRoute(name, t) a drive (at a time); openFiles(files) logs from this
// machine; search(path) where the omnibox goes
export function sidebar(hooks) {
  const search = omnibox({go: hooks.search, me: hooks.me, onMiss: hooks.onMiss});
  const input = search.querySelector("input");
  const devices = h("div", {class: "nav-devices"});
  const live = h("div"), local = h("div"), recent = h("div");
  const tree = h("div", {class: "nav-tree"},
    section("Devices", devices), section("Live", live), section("Local", local), section("Recent", recent));
  // a device's level: its drives (each device's list kept, as it was scrolled and filtered) under the top's Devices
  // heading, in its place, as the path there: "Devices › <device>", the first back to the top, the device to its page
  const where = h("a", {class: "nav-crumb nav-where"});
  const crumbs = h("h4", {class: "nav-crumbs"}, h("button", {class: "nav-crumb", title: "Back to the devices", onclick: () => up()}, "Devices"),
    h("span", {"aria-hidden": "true"}, "›"), where);
  const driveBox = h("div");
  const level = h("div", {class: "nav-tree nav-drives", hidden: true}, h("section", {class: "nav-section"}, crumbs, driveBox));
  const strips = nearObserver(level);  // the drives' strips fill as they near its view
  const lists = new Map();  // dongle id → its drive list
  let inside = null;  // the device whose drives show, or null: the top
  const scrolled = new Map();  // the top's scroll, and each device's, kept while the other level shows
  const el = h("nav", {class: "navigator", "aria-label": "Navigator"}, h("div", {class: "nav-search"}, search), tree, level);
  let groups = new Map();  // dongle id → its device row, kept across redraws
  let shown = {dongle: null, route: null, path: ""};
  let drawnFor;  // the devices list the tree was drawn from

  // a device: a link to its page, which has the rest
  function deviceGroup(device) {
    const dongle = device.dongle_id, mine = !!device.device_type;
    const label = h("span", {class: "nav-label"});
    const row = h("a", {class: "nav-row nav-device", href: `/${dongle}`, onclick: link(`/${dongle}`), onpointerenter: () => mine && prefetchDevice(dongle)},
      mine ? onlineMark(device) : h("span", {class: "dot"}), label, device.alias !== dongle && h("span", {class: "nav-aside mono"}, dongle.slice(0, 6)));
    const named = () => {
      label.textContent = fmt.deviceName(device);
      row.dataset.text = `${label.textContent} ${dongle}`.toLowerCase();
    };
    named();
    return {el: row, row, dongle, known: mine, named};
  }

  // the account's devices, and the open drive's device when it isn't one of them (a public drive): that one by its id
  function drawDevices() {
    const list = hooks.devices(), old = groups;
    const stranger = shown.dongle && !list?.some((d) => d.dongle_id === shown.dongle);
    drawnFor = list;
    // a group drawn before the device's record was in (by its id alone) is drawn again from it
    const kept = (d) => old.get(d.dongle_id)?.known || !d.device_type ? old.get(d.dongle_id) : null;
    groups = new Map([...list || [], ...stranger ? [{dongle_id: shown.dongle, alias: shown.dongle}] : []]
      .map((d) => [d.dongle_id, kept(d) ?? deviceGroup(d)]));
    devices.replaceChildren(...[...groups.values()].map((g) => g.el));
    if (!auth.isAuthenticated()) devices.append(h("p", {class: "nav-note muted"}, h("a", {href: loginPath(), onclick: link(loginPath())}, "Sign in"), " to see your devices"));
    else devices.append(h("button", {class: "nav-row", onclick: () => import("/pages/pair.js").then((m) => m.openPair())},
      icon("add", 12), h("span", {class: "nav-label"}, "add device…")));
  }

  function drawLive() {
    const source = (path, on, label, detail, why) => why
      ? h("div", {class: "nav-row off", title: why}, h("span", {class: "dot"}), h("span", {class: "nav-label"}, label))
      : h("a", {class: `nav-row ${path.split("?")[0] === shown.live ? "on" : ""}`, href: path, onclick: link(path), title: detail, "data-text": label.toLowerCase()},
        h("span", {class: `dot ${on ? "online" : ""}`}), h("span", {class: "nav-label"}, label));
    live.replaceChildren(
      source("/live/local", daemon.present, "openpilot here", "a webrtcd on this computer: openpilot, the simulator or tools/replay",
        daemon.present ? null : needsDaemon("Streaming from this computer")),
      source("/live/panda", !!navigator.usb, "panda over USB", "CAN and panda health, receive only",
        navigator.usb ? null : "needs WebUSB, which this browser doesn't have"),
      source(`/live/replay?route=${encodeURIComponent(DEMO_ROUTE)}`, true, "demo replay", "a demo route's log played back as if it were live"),
      ...(hooks.devices() || []).filter(isOnline).map((d) => source(`/${d.dongle_id}/live`, true, fmt.deviceName(d), "stream through athena")));
  }

  function drawLocal() {
    const picker = (label, attrs) => {
      const file = h("input", {type: "file", multiple: true, hidden: true, ...attrs, onchange: () => hooks.openFiles([...file.files])});
      return h("label", {class: "nav-row", title: "rlog, qlog and camera files; or drop them anywhere"}, icon("upload", 12), h("span", {class: "nav-label"}, label), file);
    };
    const open = shown.loose && h("a", {class: "nav-row on", href: shown.path}, icon("check", 12), h("span", {class: "nav-label mono"}, shown.loose));
    local.replaceChildren(...[picker("open files…"), picker("open a folder…", {webkitdirectory: true}), open].filter(Boolean));
  }

  function drawRecent() {
    const alias = (dongle) => { const d = hooks.devices()?.find((d) => d.dongle_id === dongle); return d ? fmt.deviceName(d) : dongle.slice(0, 6); };
    recent.replaceChildren(...recentRoutes().slice(0, 8).map((r) => h("a", {class: "nav-row", href: routePath(r.name),
      onclick: link(routePath(r.name), () => hooks.openRoute(r.name)), "data-text": `${r.name} ${alias(r.name.split("|")[0])}`.toLowerCase(), title: r.name},
      h("span", {class: "nav-label"}, WHEN.format(r.start)), h("span", {class: "nav-aside"}, alias(r.name.split("|")[0])))));
  }

  // the level shown keeps its scroll while it's away: "" the top, else the device
  const save = () => scrolled.set(tree.hidden ? inside : "", (tree.hidden ? level : tree).scrollTop);
  function reveal(key) {
    tree.hidden = key !== "";
    level.hidden = key === "";
    (key === "" ? tree : level).scrollTop = scrolled.get(key) ?? 0;
  }
  // down into a device's drives, the open drive marked when it's that device's
  const deviceOf = (dongle) => hooks.devices()?.find((d) => d.dongle_id === dongle) ?? {dongle_id: dongle, alias: dongle};
  function into(dongle) {
    save();
    inside = dongle;
    const device = deviceOf(dongle);
    where.textContent = fmt.deviceName(device);
    where.href = `/${dongle}`;
    where.onclick = link(`/${dongle}`);
    if (!lists.has(dongle)) lists.set(dongle, driveList(device, {compact: true, browse: !!device.device_type && auth.isAuthenticated(),
      onOpen: (name) => hooks.openRoute(name), observer: strips}));
    const list = lists.get(dongle);
    if (driveBox.firstChild !== list) driveBox.replaceChildren(list);
    reveal(dongle);
    list.filter(input.value);
    list.show(shown.dongle === dongle ? shown.route : null);
  }
  // back to the devices
  function up() {
    save();
    inside = null;
    reveal("");
  }

  // what's open marked (and opened to)
  function mark() {
    for (const a of devices.querySelectorAll(".nav-row.on")) a.classList.remove("on");
    groups.get(shown.dongle)?.row.classList.add("on");
  }

  // the typed text keeps the rows that have it
  function filter() {
    const q = input.value.trim().toLowerCase();
    const has = (row) => !q || row.dataset.text?.includes(q);
    for (const g of groups.values()) g.el.hidden = !has(g.row);
    for (const list of [live, recent]) {
      for (const row of list.children) row.hidden = !has(row);
      list.parentElement.hidden = [...list.children].every((row) => row.hidden);
    }
    if (inside) lists.get(inside)?.filter(input.value);
  }
  input.addEventListener("input", filter);
  // a device renamed (in either mode's settings) is named anew
  onDeviceChange((dongle) => {
    groups.get(dongle)?.named();
    if (dongle === inside) where.textContent = fmt.deviceName(deviceOf(dongle));
    filter();
  });

  function draw() {
    if (drawnFor !== hooks.devices() || shown.dongle && !groups.has(shown.dongle)) drawDevices();
    drawLive();
    drawLocal();
    drawRecent();
    filter();
  }
  draw();
  reveal("");
  // signing in or out: the lists are another account's
  auth.on(() => {
    lists.clear();
    driveBox.replaceChildren();
    if (inside) into(inside);
  });

  return {
    el,
    // the place shown: {dongle, route (its record), loose (local logs' name), live (a session's path), path}
    show(place) {
      const moved = place.route?.fullname !== shown.route?.fullname || place.dongle !== shown.dongle;
      shown = {...shown, ...place};
      draw();
      mark();
      // a drive opened: down into its device, the drive marked; else the device's list as it is, its drive unmarked
      if (moved && shown.route && shown.dongle) into(shown.dongle);
      else if (inside) lists.get(inside)?.show(shown.dongle === inside ? shown.route : null);
      if (moved) el.querySelector(".nav-row.on")?.scrollIntoView({block: "nearest"});
    },
    focus: () => input.focus(),
  };
}

const section = (title, body) => h("section", {class: "nav-section"}, h("h4", {}, title), body);
