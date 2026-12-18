#!/usr/bin/env python3
# Replay one engagement window per safety mode on a DUT in an ultimate provisioning (UP) station.
import argparse
import itertools
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from urllib.error import HTTPError

import openpilot.cereal.messaging as messaging
from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.tests.routes import CarTestRoute, routes
from opendbc.car.tests.test_models import get_cached_segment
from opendbc.car.vin import VIN_UNKNOWN
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.version import get_build_metadata
from openpilot.selfdrive.test.helpers import set_params_enabled
from openpilot.tools.lib.logreader import LogReader

DT = 0.01               # CAN replay tick period (s)
LEAD = 10.              # cruise-off car CAN before engagement (s)
ENGAGED = 3.            # continuous engagement required after rising edge (s)
TAIL = 2.               # replay past last override/disengagement in --full (s)
QUIET = 3.              # silence after car CAN stops to verify CAN-loss drop (s)
REPLAY_PAD = 12.        # extra silent buffer in UP cycle (> deadline slack) to prevent wraparound (s)
PANDA_LIMIT = 45.       # max wait for pandaStates at startup (s)
EDGE_LIMIT = 3.         # max timing skew for panda controlsAllowed transitions (s)
ENGAGE_LIMIT = 1.5      # max skew between panda controlsAllowed and selfdriveState.enabled (s)
CAN_LOSS_DROP = (0.8, 2.5)  # valid delay after CAN stops before controls drop (s)
BUSES, SENT, BLOCKED = 3, 128, 192  # panda CAN src offsets: 0-2 RX, 128+ returned TX, 192+ rejected TX
NO_CAR_MODES = ('silent', 'noOutput', 'elm327', 'allOutput')
ROAD_CAMERAS = ('narrowRoadCameraState', 'wideRoadCameraState')
RECORD = ('can', 'sendcan', 'pandaStates', 'selfdriveState', 'carParams', 'managerState', 'cabinCameraState', *ROAD_CAMERAS)
LOAD_WORKERS = min(6, os.cpu_count() or 4)
IS_RELEASE = get_build_metadata().release_channel

Frame = list[tuple[int, bytes, int]]


@dataclass
class Window:
  segment: int
  frames: list[Frame]
  car_params_cache: bytes | None
  force_fingerprint: bool
  alpha_long: bool
  expected_long: bool
  expected_drops: list[float]


def find_window(route: CarTestRoute, full: bool = False) -> Window | None:
  for segment in [route.segment] if route.segment is not None else [2, 1, 0]:
    try:
      seg_path = get_cached_segment(route.route, segment)
    except FileNotFoundError:
      continue
    except HTTPError as e:
      if e.code in (403, 404):
        continue
      raise RuntimeError(f"{route.route} seg {segment}: HTTP {e.code}") from None

    msgs = list(LogReader(str(seg_path), sort_by_time=True, only_union_types=True))
    samples: list[tuple[float, bool]] = []
    can_t, cruise_on, resumes, overrides, can_dis = [], [], [], [], []
    logged, prev_ov, last_allowed = None, None, False
    for m in msgs:
      w = m.which()
      t = m.logMonoTime * 1e-9
      if w == 'can':
        if any(c.src < BUSES for c in m.can):
          can_t.append(t)
      elif w == 'carParams':
        logged = m.carParams
      elif w == 'pandaStates' and len(m.pandaStates):
        ps = m.pandaStates[0]
        last_allowed = str(ps.safetyModel) not in NO_CAR_MODES and ps.controlsAllowed
        samples.append((t, last_allowed))
      elif w == 'pandaStateDEPRECATED':
        ps = m.pandaStateDEPRECATED
        last_allowed = str(ps.safetyModel) not in NO_CAR_MODES and ps.controlsAllowed
        samples.append((t, last_allowed))
      elif w == 'carState':
        cs = m.carState
        if cs.cruiseState.enabled:
          cruise_on.append(t)
        if any(str(b.type) in ('accelCruise', 'resumeCruise') for b in cs.buttonEvents):
          resumes.append(t)
        if full:
          now = (cs.gasPressed, cs.brakePressed, not cs.cruiseState.enabled)
          cancel = any(str(b.type) == 'cancel' and b.pressed for b in cs.buttonEvents)
          if last_allowed and ((prev_ov is not None and any(n and not b for n, b in zip(now, prev_ov, strict=True))) or cancel):
            overrides.append(t)
          if (prev_ov is not None and any(n and not b for n, b in zip(now[1:], prev_ov[1:], strict=True))) or cancel:
            can_dis.append(t)
          prev_ov = now

    if not samples or not can_t:
      continue
    if logged is None or logged.pcmCruise:
      resumes = []

    # First engagement rising edge with LEAD s of disengaged car CAN before and ENGAGED s held after
    edge = None
    for (_, before), (t, allowed) in itertools.pairwise(samples):
      if before or not allowed or t - LEAD < max(samples[0][0], can_t[0]) or t + ENGAGED > min(can_t[-1], samples[-1][0]):
        continue
      if any(a for s, a in samples if t - LEAD <= s < t) or any(t - LEAD <= c < t - 1. for c in cruise_on):
        continue
      # For non-pcmCruise cars, skip resume engagements (vCruise is unset on a fresh boot)
      if any(t - 1. <= r <= t + 0.1 for r in resumes):
        continue
      if all(a for s, a in samples if t <= s <= t + ENGAGED):
        edge = t
        break
    if edge is None:
      continue

    start = edge - LEAD
    expected_drops: list[float] = []
    if full:
      dis_t = [t for (_, before), (t, allowed) in itertools.pairwise(samples) if before and not allowed and t > edge]
      events = dis_t + [t for t in overrides if t > edge]
      end = min(max([edge + ENGAGED] + [t + TAIL for t in events]), can_t[-1])
      expected_drops = [t - start for t in dis_t if any(t - 1.5 <= c <= t + 0.5 for c in can_dis) and t <= end - 0.25]
    else:
      end = edge + ENGAGED

    frames: list[Frame] = [[] for _ in range(round((end - start + DT) / DT))]
    for m in msgs:
      if m.which() == 'can':
        i = math.floor((m.logMonoTime * 1e-9 - start) / DT)
        if 0 <= i < len(frames):
          frames[i] += [(c.address, bytes(c.dat), c.src) for c in m.can if c.src < BUSES]

    fp = gen_empty_fingerprint()
    for frame in frames:
      for addr, dat, bus in frame:
        fp[bus][addr] = len(dat)
    has_fw = logged is not None and len(logged.carFw) > 0 and logged.carVin != VIN_UNKNOWN
    force_fp = not has_fw or match_fw_to_car(logged.carFw, logged.carVin, log=False)[1] != {route.car_model}
    car_fw = list(logged.carFw) if has_fw and logged is not None else []
    alpha_long = logged.openpilotLongitudinalControl if logged is not None else False
    CP = interfaces[route.car_model].get_params(route.car_model, fp, car_fw, alpha_long, IS_RELEASE, docs=False)
    if CP.dashcamOnly or (logged is not None and CP.openpilotLongitudinalControl != alpha_long):
      continue
    cache = logged.as_builder().to_bytes() if has_fw and logged is not None else None
    return Window(segment, frames, cache, force_fp, alpha_long, CP.openpilotLongitudinalControl, expected_drops)
  return None


def load_group(item: tuple[list[CarTestRoute], bool]) -> tuple[CarTestRoute | None, Window | None]:
  group, full = item
  for route in group:
    window = find_window(route, full)
    if window is not None:
      return route, window
  return None, None


def fork_pgid(pid: int) -> int | None:
  # manager.py's unblock_stdout() calls os.forkpty(), putting the real manager + children in a new pgid
  try:
    with open(f"/proc/{pid}/task/{pid}/children") as f:
      for tok in f.read().split():
        pg = os.getpgid(int(tok))
        if pg != os.getpgrp():
          return pg
  except OSError:
    pass
  return None


def stop_manager(proc: subprocess.Popen[bytes], child_pgid: int | None) -> None:
  child_pgid = child_pgid or fork_pgid(proc.pid)
  if proc.poll() is None:
    proc.send_signal(signal.SIGINT)
    try:
      proc.wait(60)
    except subprocess.TimeoutExpired:
      pass
  for pg in {proc.pid, child_pgid}:
    if pg is not None and pg != os.getpgrp():
      try:
        os.killpg(pg, signal.SIGKILL)
      except ProcessLookupError:
        pass
  if proc.poll() is None:
    proc.wait(5)


def drive(up, route: CarTestRoute, window: Window, log_file) -> list:
  set_params_enabled()
  params = Params()
  for k in ("CarParamsPersistent", "CarParamsPrevRoute", "Offroad_ExcessiveActuation"):
    params.remove(k)
  for k in ("DisengageOnAccelerator", "AlwaysOnDM", "AlwaysOnDMLock"):
    params.put_bool(k, False, block=True)
  env = os.environ | {'TESTING_CLOSET': '1', 'PYTHONUNBUFFERED': '1'}
  for k in ('FINGERPRINT', 'SKIP_FW_QUERY', 'DISABLE_FW_CACHE'):
    env.pop(k, None)
  if window.force_fingerprint:
    env['FINGERPRINT'] = str(route.car_model)
  if window.car_params_cache is None:
    env['SKIP_FW_QUERY'] = '1'

  sm = messaging.SubMaster(['pandaStates'])
  socks = [messaging.sub_sock(s, conflate=False) for s in RECORD]
  up.reset()
  manager = subprocess.Popen(
    [sys.executable, os.path.join(BASEDIR, "openpilot/system/manager/manager.py")],
    env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
  )
  child_pgid: int | None = None
  try:
    end = time.monotonic() + PANDA_LIMIT
    while not len(sm['pandaStates']) or str(sm['pandaStates'][0].pandaType) == 'unknown':
      assert manager.poll() is None, f"manager died: rc {manager.returncode}"
      assert time.monotonic() <= end, "panda not answering"
      sm.update(10)
    child_pgid = fork_pgid(manager.pid)
    # Write after manager_init() finishes clearing CLEAR_ON_MANAGER_START / DEVELOPMENT_ONLY params
    params.put_bool("AlphaLongitudinalEnabled", window.alpha_long, block=True)
    if window.car_params_cache is not None:
      params.put("CarParamsCache", window.car_params_cache, block=True)
    up.set_ignition(True)

    panda = sm['pandaStates'][0]
    can_states = (panda.canState0, panda.canState1, panda.canState2)
    for bus in sorted({bus for frame in window.frames for _, dat, bus in frame if len(dat) > 8}):
      up.set_can_data_speed_kbps(bus, can_states[bus].canDataSpeed)

    for sock in socks:
      messaging.drain_sock_raw(sock)
    frames = window.frames + [[] for _ in range(round((QUIET + REPLAY_PAD) / DT))]
    up.can_replay(frames)
    msgs = []
    last_car_can: float | None = None
    deadline = time.monotonic() + len(window.frames) * DT + QUIET + 10.
    while time.monotonic() < deadline:
      assert manager.poll() is None, f"manager died: rc {manager.returncode}"
      for sock in socks:
        batch = messaging.drain_sock(sock)
        for m in batch:
          if m.which() == 'can' and any(c.src < BUSES for c in m.can):
            last_car_can = time.monotonic()
        msgs += batch
      if last_car_can is not None and time.monotonic() - last_car_can >= QUIET:
        break
      time.sleep(DT)
  finally:
    # Truncate after teardown so failure tails exclude SIGINT shutdown noise
    log_file.flush()
    pre_kill = log_file.tell()
    try:
      up.reset()
    finally:
      stop_manager(manager, child_pgid)
      log_file.truncate(pre_kill)

  return msgs


def check_drive(msgs: list, car_model: str, window: Window, full: bool = False) -> str:
  msgs = sorted(msgs, key=lambda m: m.logMonoTime)
  assert msgs, "nothing recorded"

  by_type: dict[str, list] = {}
  for m in msgs:
    w = m.which()
    if w != 'pandaStates' or len(m.pandaStates):
      by_type.setdefault(w, []).append(m)

  # 0. Cameras streaming
  assert 'cabinCameraState' in by_type and (set(by_type) & set(ROAD_CAMERAS)), "cameras not streaming"

  # 1. Fingerprint and longitudinal mode match route, car CAN received
  cps = by_type.get('carParams', [])
  assert cps, "no carParams, openpilot didn't start the car"
  cp = cps[-1].carParams
  assert cp.carFingerprint == car_model, f"fingerprinted {cp.carFingerprint}, route is {car_model}"
  assert cp.openpilotLongitudinalControl == window.expected_long, (
    f"openpilotLongitudinalControl={cp.openpilotLongitudinalControl}, expected {window.expected_long}"
  )

  car_can_ns = [m.logMonoTime for m in by_type.get('can', []) if any(c.src < BUSES for c in m.can)]
  assert car_can_ns, "no car CAN received"
  t0 = car_can_ns[0]

  def ts(m) -> float:
    return (m.logMonoTime - t0) * 1e-9

  last = (car_can_ns[-1] - t0) * 1e-9

  # 2. Panda enters expected (safetyModel, safetyParam), allows controls near LEAD, openpilot engages and holds
  pstates = by_type.get('pandaStates', [])
  assert pstates, "no pandaStates"
  cfg = cp.safetyConfigs[0]
  mode_t = next((ts(m) for m in pstates if m.pandaStates[0].safetyModel == cfg.safetyModel and m.pandaStates[0].safetyParam == cfg.safetyParam), None)
  if mode_t is None:
    seen_modes = sorted({(str(m.pandaStates[0].safetyModel), m.pandaStates[0].safetyParam) for m in pstates})
    raise AssertionError(f"panda never entered {cfg.safetyModel} param {cfg.safetyParam} (saw {seen_modes})")

  allowed = [(ts(m), m.pandaStates[0].controlsAllowed) for m in pstates if 0 <= ts(m) <= last]
  edge = next((t for (_, before), (t, a) in itertools.pairwise([(0., False), *allowed]) if a and not before), None)
  assert edge is not None, f"panda never allowed controls (rxInvalid={any(m.pandaStates[0].safetyRxChecksInvalid for m in pstates)})"
  assert abs(edge - LEAD) <= EDGE_LIMIT, f"panda allowed controls at t={edge:.2f}, expected ~{LEAD:.2f}"
  sd = [(ts(m), m.selfdriveState) for m in by_type.get('selfdriveState', []) if 0 <= ts(m) <= last]
  engaged = next((t for t, s in sd if s.enabled), None)
  if engaged is None or abs(engaged - edge) > ENGAGE_LIMIT:
    alerts = sorted({f"{s.alertText1}/{s.alertText2}".strip('/') for _, s in sd if s.alertText1 or s.alertText2})
    raise AssertionError(f"panda allowed controls at t={edge:.2f}, openpilot engaged at {engaged} (alerts={alerts[:3]})")
  hold = ENGAGED / 2
  assert last - engaged >= hold and all(s.enabled for t, s in sd if engaged <= t <= engaged + hold), f"openpilot disengaged within {hold:.1f} s of engaging"

  drops = [t for (_, before), (t, a) in itertools.pairwise(allowed) if before and not a and t > edge]
  for t_drop in window.expected_drops:
    assert any(t_drop - EDGE_LIMIT <= t <= t_drop + EDGE_LIMIT for t in drops), f"panda never dropped controls near override at t={t_drop:.2f}"

  # 3. Real openpilot TX (matched against sendcan, excluding forwarded CAN) sent while engaged, zero blocked
  allowed_start = next((ts(m) for m in pstates if mode_t <= ts(m) <= last and m.pandaStates[0].controlsAllowed), None)
  assert allowed_start is not None, f"panda never allowed controls while in {cfg.safetyModel} param {cfg.safetyParam}"
  engaged_sendcan = {(c.address, c.src) for m in by_type.get('sendcan', []) if allowed_start <= ts(m) <= last for c in m.sendcan}
  assert engaged_sendcan, "openpilot published no sendcan frames while engaged"
  tx_msgs = [(ts(m), c) for m in by_type.get('can', []) if mode_t <= ts(m) <= last for c in m.can if c.src >= SENT]
  sent = [c for t, c in tx_msgs if c.src < BLOCKED and t >= allowed_start and (c.address, c.src - SENT) in engaged_sendcan]
  blocked = [(t, c) for t, c in tx_msgs if c.src >= BLOCKED]
  assert sent, f"no openpilot TX frames returned while engaged ({len(blocked)} blocked)"
  if blocked:
    counts = Counter((hex(c.address), c.src - BLOCKED) for _, c in blocked)
    t, c = blocked[0]
    raise AssertionError(f"{len(blocked)} TX frames blocked {dict(counts)} (first {c.address:#x} bus {c.src - BLOCKED} at t={t:.2f})")
  tx_blocked = max((m.pandaStates[0].safetyTxBlocked for m in pstates if mode_t <= ts(m) <= last), default=0)
  assert tx_blocked == 0, f"panda reported safetyTxBlocked={tx_blocked}"

  # 4. No openpilot process died or restarted
  mstates = [m for m in by_type.get('managerState', []) if ts(m) <= last]
  assert mstates, "no managerState"
  pids: dict[str, int] = {}
  died: set[str] = set()
  for m in mstates:
    for p in m.managerState.processes:
      if not p.shouldBeRunning:
        pids.pop(p.name, None)
      elif p.running and p.name not in pids:
        pids[p.name] = p.pid
      elif p.name in pids and (not p.running or p.pid != pids[p.name]):
        died.add(p.name)
  died |= {p.name for p in mstates[-1].managerState.processes if p.shouldBeRunning and not p.running}
  assert not died, f"processes died: {', '.join(sorted(died))}"

  # 5. No panda faults or CAN bus-off
  faults = sorted({str(f) for m in pstates for f in m.pandaStates[0].faults})
  assert not faults, f"panda faults: {', '.join(faults)}"
  fault_statuses = sorted({str(m.pandaStates[0].faultStatus) for m in pstates if str(m.pandaStates[0].faultStatus) != 'none'})
  assert not fault_statuses, f"panda faultStatus: {', '.join(fault_statuses)}"
  bus_off = sorted({b for m in pstates for b, cs in enumerate((
    m.pandaStates[0].canState0, m.pandaStates[0].canState1, m.pandaStates[0].canState2
  )) if cs.busOff or cs.busOffCnt})
  assert not bus_off, f"CAN busOff on bus {bus_off}"

  # 6. Panda drops controls within CAN_LOSS_DROP after car CAN stops
  before_stop = [m for m in pstates if ts(m) <= last]
  after = [m for m in pstates if ts(m) > last]
  allowed_at_stop = bool(before_stop and before_stop[-1].pandaStates[0].controlsAllowed)
  if not full:
    assert allowed_at_stop, "controls dropped before CAN stopped"
    assert after, "no pandaStates after CAN stopped"
  delay: float | None = None
  if allowed_at_stop and after:
    drop = next((m for m in after if not m.pandaStates[0].controlsAllowed), None)
    assert drop is not None, f"controls stayed allowed {ts(after[-1]) - last:.2f} s after CAN stopped"
    delay = ts(drop) - last
    if drop.pandaStates[0].safetyRxChecksInvalid:
      assert CAN_LOSS_DROP[0] <= delay <= CAN_LOSS_DROP[1], f"rx checks invalid, controls dropped {delay:.2f} s after CAN loss"
    else:
      dis = next((ts(m) for m in by_type.get('selfdriveState', []) if ts(m) > last and not m.selfdriveState.enabled), None)
      assert dis is not None and dis < ts(drop) and delay <= CAN_LOSS_DROP[1], f"controls dropped {delay:.2f} s after CAN loss with rx checks valid"

  long_mode = 'op_long' if cp.openpilotLongitudinalControl else 'stock_long'
  drop_info = f"drop +{delay:.1f}s" if delay is not None else f"{len(drops)} drops"
  addrs = ', '.join(hex(a) for a in sorted({a for a, _ in engaged_sendcan}))
  return f"param={cfg.safetyParam}, {long_mode}, engaged {engaged:.1f}s, {drop_info}, {len(sent)} TX ({addrs})"


def main() -> None:
  parser = argparse.ArgumentParser(description="Replay one engagement window per safety mode into a comma device.")
  parser.add_argument("modes", nargs="*", help="Filter by safety mode, car model, or route")
  parser.add_argument("--full", action="store_true", help="Test every (safetyModel, safetyParam) through overrides")
  args = parser.parse_args()

  assert os.environ.get("UP_REMOTE"), "UP_REMOTE not set, run via 'up run' or 'up ssh'"
  from ultimate_provisioning import UP  # only on a DUT

  selectors = [m.replace('|', '/') for m in args.modes]
  by_mode: dict[str, list[tuple[bool, bool, CarTestRoute]]] = {}
  matched: set[str] = set()
  for route in sorted(routes, key=lambda r: r.route):
    if route.car_model is None:
      continue
    CP = interfaces[route.car_model].get_non_essential_params(route.car_model)
    if CP.notCar:
      continue
    cfg = CP.safetyConfigs[0]
    mode = str(cfg.safetyModel)
    is_fd = 'canfd' in mode.lower() or 'CANFD' in repr(route.car_model.config.flags)
    hits = [s for s in selectors if s in (mode, str(route.car_model), route.route)] if selectors else [mode]
    if not hits:
      continue
    matched.update(hits)
    for h in hits:
      key = f"{mode} {cfg.safetyParam}" if args.full and h == mode else h
      by_mode.setdefault(key, []).append((not is_fd, not CP.openpilotLongitudinalControl, route))

  missing = [s for s in selectors if s not in matched]
  if missing:
    sys.exit(f"no routes matched: {', '.join(missing)}")
  groups = [(k, [r for _, _, r in sorted(v, key=lambda x: (x[0], x[1], x[2].route))]) for k, v in sorted(by_mode.items())]
  if not groups:
    sys.exit("no routes matched")

  start = time.monotonic()
  work = [(g, args.full) for _, g in groups]
  if len(work) == 1:
    windows = [load_group(work[0])]
  else:
    with ProcessPoolExecutor(LOAD_WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
      windows = list(pool.map(load_group, work))
  found_count = sum(1 for r, w in windows if r is not None and w is not None)
  print(f"loaded {found_count}/{len(groups)} routes in {time.monotonic() - start:.0f} s", flush=True)

  up = UP.remote()
  passed, failed, skipped = 0, 0, 0
  for (mode, _), (route, window) in zip(groups, windows, strict=True):
    if route is None or window is None:
      if selectors and not args.full:
        failed += 1
        print(f"FAIL {mode}: no engaging route found", flush=True)
      else:
        skipped += 1
        print(f"SKIP {mode}", flush=True)
      continue
    t = time.monotonic()
    with tempfile.TemporaryFile(mode="w+b") as log_file:
      try:
        msgs = drive(up, route, window, log_file)
        summary = check_drive(msgs, str(route.car_model), window, full=args.full)
        passed += 1
        print(f"PASS {mode} {route.car_model} ({route.route} seg {window.segment}, {time.monotonic() - t:.0f} s): {summary}", flush=True)
      except Exception:
        failed += 1
        print(f"FAIL {mode} {route.car_model} ({route.route} seg {window.segment}, {time.monotonic() - t:.0f} s)", flush=True)
        print(traceback.format_exc(), end="", flush=True)
        log_file.seek(0)
        lines = [line for line in log_file.read().decode(errors="replace").splitlines() if not line.startswith('\x1b[')]
        if lines:
          print("--- manager tail ---\n" + "\n".join(lines[-40:]), flush=True)

  print(f"safety: {passed} passed, {failed} failed, {skipped} skipped ({(time.monotonic() - start) / 60:.1f} min)", flush=True)
  sys.exit(1 if failed or not passed else 0)


if __name__ == "__main__":
  main()
