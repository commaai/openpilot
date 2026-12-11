#!/usr/bin/env python3

import contextlib
import math
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from openpilot.common.test import OpenpilotTestCase
from openpilot.common.utils import sudo_write, tabulate

from openpilot.cereal import log
import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.basedir import BASEDIR
from openpilot.common.timeout import Timeout
from openpilot.common.params import Params
from openpilot.selfdrive.selfdrived.events import EVENTS, ET, Alert
from openpilot.selfdrive.test.helpers import set_params_enabled, release_only, processes_context, log_collector
from openpilot.common.hardware import HARDWARE
from openpilot.common.hardware.hw import Paths
from openpilot.common.mock import mock_messages
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.selfdrive.modeld.helpers import chestnut_present, chestnut_compiled
from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.lib.log_time_series import msgs_to_time_series

"""
CPU usage budget
* each process is entitled to at least 8%
* total CPU usage of openpilot (sum(PROCS.values())
  should not exceed MAX_TOTAL_CPU
"""

TEST_DURATION = 25
DRIVE_DURATION = 60 * 60
LOG_OFFSET = 8

# with SLOWDISK=1, every disk access takes 100ms once onroad (see slowdisk.c),
# so blocking on the disk in a loop fails the timing tests
SLOWDISK = "SLOWDISK" in os.environ
SLOWDISK_FLAG = "/dev/shm/slowdisk"
SLOWDISK_LOG = "/dev/shm/slowdisk.log"
SLOWDISK_EXEMPT = ["./loggerd"]  # writing to disk is its job

MAX_TOTAL_CPU = 350.  # total for all 8 cores
PROCS = {
  # Baseline CPU usage by process
  "openpilot.selfdrive.controls.controlsd": 16.0,
  "openpilot.selfdrive.selfdrived.selfdrived": 16.0,
  "openpilot.selfdrive.car.card": 26.0,
  "./loggerd": 14.0,
  "./encoderd": 13.0,
  "./camerad": 10.0,
  "openpilot.selfdrive.controls.plannerd": 8.0,
  "openpilot.selfdrive.ui.ui": 40.0,
  "openpilot.system.sensord.sensord": 13.0,
  "openpilot.selfdrive.controls.radard": 2.0,
  "openpilot.selfdrive.modeld.modeld": 22.0,
  "openpilot.selfdrive.modeld.dmonitoringmodeld": 18.0,
  "openpilot.system.hardware.hardwared": 4.0,
  "openpilot.selfdrive.locationd.calibrationd": 2.0,
  "openpilot.selfdrive.locationd.torqued": 5.0,
  "openpilot.selfdrive.locationd.locationd": 25.0,
  "openpilot.selfdrive.locationd.paramsd": 9.0,
  "openpilot.selfdrive.locationd.lagd": 11.0,
  "openpilot.selfdrive.ui.soundd": 3.0,
  "openpilot.selfdrive.monitoring.dmonitoringd": 4.0,
  "openpilot.system.proclogd": 7.0,
  "openpilot.system.logmessaged": 1.0,
  "openpilot.system.tombstoned": 0,
  "openpilot.system.journald": 1.0,
  "openpilot.system.micd": 5.0,
  "openpilot.system.timed": 0,
  "openpilot.selfdrive.pandad.pandad": 0,
  "openpilot.system.loggerd.uploader": 15.0,
  "openpilot.system.loggerd.deleter": 1.0,
  "./pandad": 40.0,
  "openpilot.system.qcomgpsd.qcomgpsd": 1.0,
  "openpilot.system.ubloxd.ubloxd": 2.0,
  "openpilot.system.ubloxd.pigeond": 5.0,
}

TIMINGS = {
  # rtols: max/min, rsd
  "can": [2.5, 0.35],
  "pandaStates": [2.5, 0.35],
  "peripheralState": [2.5, 0.35],
  "sendcan": [2.5, 0.35],
  "carState": [2.5, 0.35],
  "carControl": [2.5, 0.35],
  "controlsState": [2.5, 0.35],
  "selfdriveState": [2.5, 0.35],
  "longitudinalPlan": [2.5, 0.5],
  "driverAssistance": [2.5, 0.5],
  "narrowRoadCameraState": [2.5, 0.35],
  "cabinCameraState": [2.5, 0.35],
  "modelV2": [2.5, 0.35],
  "driverStateV2": [2.5, 0.40],
  "driverMonitoringState": [2.5, 0.40],
  "deviceMotion": [2.5, 0.35],
  "vehicleParameters": [2.5, 0.35],
  "wideRoadCameraState": [1.5, 0.35],
}

LOGS_SIZE = {  # MB per segment
  "qlog.zst": 0.5,
  "rlog.zst": 8.1,
  "qcamera.ts": 2.3,
}
LOGS_SIZE.update(dict.fromkeys(['ecamera.hevc', 'fcamera.hevc', 'dcamera.hevc'], 76.5))


def cputime_total(ct):
  return ct.cpuUser + ct.cpuSystem + ct.cpuChildrenUser + ct.cpuChildrenSystem


class TestOnroad(OpenpilotTestCase):
  COMMA_HARDWARE_TEST = True

  def setUp(self):
    # Hardware setup is handled once for the full onroad test in setup_class.
    unittest.TestCase.setUp(self)

  @classmethod
  def setup_class(cls):
    if "DEBUG" in os.environ:
      segs = filter(lambda x: os.path.exists(os.path.join(x, "rlog.zst")), Path(Paths.log_root()).iterdir())
      segs = sorted(segs, key=lambda x: x.stat().st_mtime)
      cls.lr = list(LogReader(os.path.join(segs[-1], "rlog.zst")))
      cls.msgs = defaultdict(list)
      for m in cls.lr:
        cls.msgs[m.which()].append(m)
      cls.ts = msgs_to_time_series(cls.lr)
      return

    # setup env
    params = Params()
    params.remove("CurrentRoute")
    params.put_bool("RecordFront", True, block=True)
    set_params_enabled()
    os.environ['REPLAY'] = '1'
    os.environ['MSGQ_PREALLOC'] = '1'
    os.environ['TESTING_CLOSET'] = '1'
    if os.path.exists(Paths.log_root()):
      shutil.rmtree(Paths.log_root())

    env = dict(os.environ)
    if SLOWDISK:
      slowdisk = os.path.join(tempfile.mkdtemp(), "slowdisk.so")
      subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-o", slowdisk, os.path.join(BASEDIR, "openpilot/selfdrive/test/slowdisk.c")])
      env.update(LD_PRELOAD=slowdisk, SLOWDISK_FLAG=SLOWDISK_FLAG, SLOWDISK_LOG=SLOWDISK_LOG, SLOWDISK_EXEMPT=",".join(SLOWDISK_EXEMPT))
      for f in (SLOWDISK_FLAG, SLOWDISK_LOG):
        with contextlib.suppress(FileNotFoundError):
          os.unlink(f)

    # start manager and run openpilot for TEST_DURATION
    proc = None
    try:
      manager_path = os.path.join(BASEDIR, "openpilot/system/manager/manager.py")
      cls.manager_st = time.monotonic()
      proc = subprocess.Popen(["python", manager_path], env=env)

      sm = messaging.SubMaster(['carState'])
      with Timeout(30, "controls didn't start"):
        while not sm.seen['carState']:
          sm.update(1000)

      route = params.get("CurrentRoute")
      assert route is not None

      segs = list(Path(Paths.log_root()).glob(f"{route}--*"))
      assert len(segs) == 1

      if SLOWDISK:
        # slow down the disk once controls are running
        sm = messaging.SubMaster(['selfdriveState', 'sendcan'])
        with Timeout(30, "controls didn't start"):
          while not all(sm.seen.values()):
            sm.update(1000)
        Path(SLOWDISK_FLAG).touch()
      time.sleep(TEST_DURATION)
    finally:
      with contextlib.suppress(FileNotFoundError):
        os.unlink(SLOWDISK_FLAG)
      if proc is not None:
        proc.terminate()
        if proc.wait(60) is None:
          proc.kill()

    cls.lr = list(LogReader(os.path.join(str(segs[0]), "rlog.zst")))
    cls.msgs = defaultdict(list)
    for m in cls.lr:
      cls.msgs[m.which()].append(m)
    cls.ts = msgs_to_time_series(cls.lr)
    log_path = segs[0]

    cls.log_sizes = {}
    for f in log_path.iterdir():
      assert f.is_file()
      cls.log_sizes[f] = f.stat().st_size / 1e6

  @unittest.skipUnless(SLOWDISK, "needs SLOWDISK=1")
  def test_slow_disk(self):
    # not an assert itself, the timing tests fail if any of these are on a realtime path
    with contextlib.suppress(FileNotFoundError), open(SLOWDISK_LOG) as f:
      accesses = Counter(tuple(l.rstrip("\n").split("\t")) for l in f)
      print(tabulate([[*k, v] for k, v in accesses.most_common(30)], ["process", "thread", "op", "path", "count"]))

  def test_service_frequencies(self, subtests):
    for s, msgs in self.msgs.items():
      if s in ('initData', 'sentinel'):
        continue

      # skip gps services for now
      if s in ('ubloxGnss', 'ubloxRaw', 'gnssMeasurements', 'gpsLocation', 'gpsLocationExternal', 'qcomGnss'):
        continue

      duration = TEST_DURATION - 5.0  # subtract some selfdrived initializing time
      with subtests.test(service=s):
        assert len(msgs) >= math.floor(SERVICE_LIST[s].frequency*int(duration*0.8))

  def test_manager_starting_time(self):
    st = self.ts['managerState']['t'][0]
    assert (st - self.manager_st) < 15.0, f"manager.py took {st - self.manager_st}s to publish the first 'managerState' msg"

  def test_cloudlog_size(self):
    msgs = self.msgs['logMessage']

    total_size = sum(len(m.as_builder().to_bytes()) for m in msgs)
    assert total_size < 3.5e5

    cnt = Counter(json.loads(m.logMessage)['filename'] for m in msgs)
    big_logs = [f for f, n in cnt.most_common(3) if n / sum(cnt.values()) > 30.]
    assert len(big_logs) == 0, f"Log spam: {big_logs}"

  def test_log_sizes(self, subtests):
    # TODO: this isn't super stable between different devices
    for f, sz in self.log_sizes.items():
      rate = LOGS_SIZE[f.name]/60.
      minn = rate * TEST_DURATION * 0.5
      maxx = rate * TEST_DURATION * 1.5
      with subtests.test(file=f.name):
        assert minn < sz <  maxx

  def test_ui_timings(self):
    result = "\n"
    result += "------------------------------------------------\n"
    result += "-------------- UI Draw Timing ------------------\n"
    result += "------------------------------------------------\n"

    # other processes preempt ui while starting up
    offset = int(20 * LOG_OFFSET)
    ts = self.ts['uiDebug']['cpuTimeMillis'][offset:]
    result += f"min  {min(ts):.2f}ms\n"
    result += f"max  {max(ts):.2f}ms\n"
    result += f"std  {np.std(ts):.2f}ms\n"
    result += f"mean {np.mean(ts):.2f}ms\n"
    result += "------------------------------------------------\n"
    print(result)

    assert max(ts) < 250.
    assert np.mean(ts) < 20.  # TODO: ~6-11ms, increase consistency
    #self.assertLess(np.std(ts), 5.)

    # some slow frames are expected since camerad/modeld can preempt ui
    veryslow = [x for x in ts if x > 40.]
    assert len(veryslow) < 5, f"Too many slow frame draw times: {veryslow}"

  def test_cpu_usage(self, subtests):
    print("\n------------------------------------------------")
    print("------------------ CPU Usage -------------------")
    print("------------------------------------------------")

    plogs_by_proc = defaultdict(list)
    for pl in self.msgs['procLog']:
      for x in pl.procLog.procs:
        if len(x.cmdline) > 0:
          n = list(x.cmdline)[0]
          plogs_by_proc[n].append(x)

    # only the procs that run on this device, e.g. the GPS daemon and uploader vary
    all_procs = {p.name for p in self.msgs['managerState'][0].managerState.processes if p.shouldBeRunning}
    procs = {k: v for k, v in PROCS.items() if re.split(r'[./]', k)[-1] in all_procs}

    cpu_ok = True
    dt = (self.msgs['procLog'][-1].logMonoTime - self.msgs['procLog'][0].logMonoTime) / 1e9
    header = ['process', 'usage', 'expected', 'max allowed', 'test result']
    rows = []
    for proc_name, expected in procs.items():

      error = ""
      usage = 0.
      x = plogs_by_proc[proc_name]
      if len(x) > 2:
        cpu_time = cputime_total(x[-1]) - cputime_total(x[0])
        usage = cpu_time / dt * 100.

        max_allowed = max(expected * 1.8, expected + 5.0)
        if usage > max_allowed:
          error = "❌ USING MORE CPU THAN EXPECTED ❌"
          cpu_ok = False

      else:
        error = "❌ NO METRICS FOUND ❌"
        cpu_ok = False

      rows.append([proc_name, usage, expected, max_allowed, error or "✅"])
    print(tabulate(rows, header, tablefmt="simple_grid", stralign="center", numalign="center", floatfmt=".2f"))

    # Ensure there's no missing procs
    for p in all_procs:
      with subtests.test(proc=p):
        assert any(p in pp for pp in PROCS.keys()), f"Expected CPU usage missing for {p}"

    # total CPU check
    procs_tot = sum([(max(x) if isinstance(x, tuple) else x) for x in procs.values()])
    with subtests.test(name="total CPU"):
      assert procs_tot < MAX_TOTAL_CPU, "Total CPU budget exceeded"
    print("------------------------------------------------")
    print(f"Total allocated CPU usage is {procs_tot}%, budget is {MAX_TOTAL_CPU}%, {MAX_TOTAL_CPU-procs_tot:.1f}% left")
    print("------------------------------------------------")

    assert cpu_ok

  def test_memory_usage(self):
    print("\n------------------------------------------------")
    print("--------------- Memory Usage -------------------")
    print("------------------------------------------------")

    from openpilot.selfdrive.test.mem_usage import print_report
    print_report(self.msgs['procLog'], self.msgs['deviceState'])

    offset = int(SERVICE_LIST['deviceState'].frequency * LOG_OFFSET)
    mems = [m.deviceState.memoryUsagePercent for m in self.msgs['deviceState'][offset:]]
    print("MSGQ (/dev/shm/) usage: ", subprocess.check_output(["du", "-hs", "/dev/shm"]).split()[0].decode())

    # check for big leaks. note that memory usage is
    # expected to go up while the MSGQ buffers fill up
    assert np.average(mems) <= 80, "Average memory usage too high"
    assert np.max(np.diff(mems)) <= 4, "Max memory increase too high"
    assert np.average(np.diff(mems)) <= 1, "Average memory increase too high"

  def test_camera_frame_timings(self, subtests):
    # test timing within a single camera
    result = "\n"
    result += "------------------------------------------------\n"
    result += "-----------------  SOF Timing ------------------\n"
    result += "------------------------------------------------\n"
    for name in ['narrowRoadCameraState', 'wideRoadCameraState', 'cabinCameraState']:
      ts = self.ts[name]['timestampSof']
      d_ms = np.diff(ts) / 1e6
      d50 = np.abs(d_ms-50)
      result += f"{name} sof delta vs 50ms: min  {min(d50):.2f}ms\n"
      result += f"{name} sof delta vs 50ms: max  {max(d50):.2f}ms\n"
      result += f"{name} sof delta vs 50ms: mean {d50.mean():.2f}ms\n"
      with subtests.test(camera=name):
        assert max(d50) < 5.0, f"high SOF delta vs 50ms: {max(d50)}"
    result += "------------------------------------------------\n"
    print(result)

  def test_camera_sync(self, subtests):
    cam_states = ['narrowRoadCameraState', 'wideRoadCameraState', 'cabinCameraState']
    encode_cams = ['narrowRoadEncodeIdx', 'wideRoadEncodeIdx', 'cabinEncodeIdx']
    for cams in (cam_states, encode_cams):
      with subtests.test(cams=cams):
        # sanity checks within a single cam
        for cam in cams:
          with subtests.test(test="frame_skips", camera=cam):
            assert set(np.diff(self.ts[cam]['frameId'])) == {1, }, "Frame ID skips"

            # EOF > SOF
            eof_sof_diff = self.ts[cam]['timestampEof'] - self.ts[cam]['timestampSof']
            assert np.all(eof_sof_diff > 0)
            assert np.all(eof_sof_diff < 50*1e6)

        first_fid = {min(self.ts[c]['frameId']) for c in cams}
        if cams[0].endswith('CameraState'):
          # camerad guarantees that all cams start on frame ID 0
          # (note loggerd also needs to start up fast enough to catch it)
          assert min(first_fid) < 100, "Cameras start on frame ID too high"
        else:
          # encoderd synchronizes all camera encoders to the same starting frame
          assert len(first_fid) == 1, "Camera encoders don't start on same frame ID"

        # we don't do a full segment rotation, so these might not match exactly
        last_fid = {max(self.ts[c]['frameId']) for c in cams}
        assert max(last_fid) - min(last_fid) < 10

        timestamps = {
          cam: dict(zip(self.ts[cam]['frameId'], self.ts[cam]['timestampSof'], strict=True))
          for cam in cams
        }
        common_frame_ids = set.intersection(*(set(ts) for ts in timestamps.values()))
        assert common_frame_ids, "Cameras have no overlapping frame IDs"

        for frame_id in sorted(common_frame_ids):
          # road and wide cameras (first two) should be synced within 2ms
          ts = {cam: timestamps[cam][frame_id] / 1e6 for cam in cams[:2]}
          diff = max(ts.values()) - min(ts.values())
          assert diff < 2, f"Cameras not synced properly: {frame_id=}, {diff=:.1f}ms, {ts=}"

          # cabin camera should be staggered ~25ms from road camera
          offset_ms = abs(timestamps[cams[2]][frame_id] - timestamps[cams[0]][frame_id]) / 1e6
          assert 20 < offset_ms < 30, f"cabin camera stagger out of range at frame {frame_id}: {offset_ms:.1f}ms"

  def test_camera_encoder_matches(self, subtests):
    # sanity check that the frame metadata is consistent with the encoded frames
    pairs = [('narrowRoadCameraState', 'narrowRoadEncodeIdx'),
             ('wideRoadCameraState', 'wideRoadEncodeIdx'),
             ('cabinCameraState', 'cabinEncodeIdx')]
    for cam, enc in pairs:
      with subtests.test(camera=cam, encoder=enc):
        cam_frames = {fid: (sof, eof) for fid, sof, eof in zip(
          self.ts[cam]['frameId'],
          self.ts[cam]['timestampSof'],
          self.ts[cam]['timestampEof'],
          strict=True,
        )}
        for i, fid in enumerate(self.ts[enc]['frameId']):
          cam_sof, cam_eof = cam_frames[fid]
          enc_sof, enc_eof = self.ts[enc]['timestampSof'][i], self.ts[enc]['timestampEof'][i]
          assert enc_sof == cam_sof, f"SOF mismatch: frameId={fid}, enc_sof={enc_sof}, cam_sof={cam_sof}"
          assert enc_eof == cam_eof, f"EOF mismatch: frameId={fid}, enc_eof={enc_eof}, cam_eof={cam_eof}"

  def test_model_execution_timings(self, subtests):
    result = "\n"
    result += "------------------------------------------------\n"
    result += "----------------- Model Timing -----------------\n"
    result += "------------------------------------------------\n"
    cfgs = [
      # since multiple processes use the GPU and can preempt each other,
      # these numbers are not fully self-contained.
      ("modelV2", 0.06, 0.040),

      # can miss cycles here and there, just important the avg frequency is 20Hz
      ("driverStateV2", 0.3, 0.05),
    ]
    for (s, instant_max, avg_max) in cfgs:
      ts = [getattr(m, s).modelExecutionTime for m in self.msgs[s] if (m.logMonoTime*1e-9 - self.ts[s]['t'][0]) > LOG_OFFSET]
      result += f"'{s}' execution time: min  {min(ts):.5f}s\n"
      result += f"'{s}' execution time: max {max(ts):.5f}s\n"
      result += f"'{s}' execution time: mean {np.mean(ts):.5f}s\n"
      with subtests.test(s):
        assert max(ts) < instant_max, f"high '{s}' execution time: {max(ts)}"
        assert np.mean(ts) < avg_max, f"high avg '{s}' execution time: {np.mean(ts)}"
    result += "------------------------------------------------\n"
    print(result)

  def test_timings(self):
    passed = True
    print("\n------------------------------------------------")
    print("----------------- Service Timings --------------")
    print("------------------------------------------------")

    header = ['service', 'max', 'min', 'mean', 'expected mean', 'rsd', 'max allowed rsd', 'test result']
    rows = []
    for s, (maxmin, rsd) in TIMINGS.items():
      offset = int(SERVICE_LIST[s].frequency * LOG_OFFSET)
      msgs = [m.logMonoTime for m in self.msgs[s][offset:]]
      if not len(msgs):
        raise Exception(f"missing {s}")

      ts = np.diff(msgs) / 1e9
      dt = 1 / SERVICE_LIST[s].frequency

      errors = []
      if not np.allclose(np.mean(ts), dt, rtol=0.03, atol=0):
        errors.append("❌ FAILED MEAN TIMING CHECK ❌")
      if not np.allclose([np.max(ts), np.min(ts)], dt, rtol=maxmin, atol=0):
        errors.append("❌ FAILED MAX/MIN TIMING CHECK ❌")
      if (np.std(ts)/dt) > rsd:
        errors.append("❌ FAILED RSD TIMING CHECK ❌")
      passed = not errors and passed
      rows.append([s, *(np.array([np.max(ts), np.min(ts), np.mean(ts), dt])*1e3), np.std(ts)/dt, rsd, "\n".join(errors) or "✅"])

    print(tabulate(rows, header, tablefmt="simple_grid", stralign="center", numalign="center", floatfmt=".2f"))
    assert passed

  @release_only
  @unittest.skipIf(HARDWARE.get_device_type() == "mici", "mici has no startup alert")
  def test_startup(self):
    startup_alert = self.ts['selfdriveState']['alertText1'][0]
    expected = EVENTS[log.OnroadEvent.EventName.startup][ET.PERMANENT]
    assert isinstance(expected, Alert)
    assert startup_alert == expected.alert_text_1, "wrong startup alert"

  def test_engagable(self):
    no_entries = Counter()
    for m in self.msgs['onroadEvents']:
      for evt in m.onroadEvents:
        if evt.noEntry:
          no_entries[evt.name] += 1

    offset = int(SERVICE_LIST['selfdriveState'].frequency * LOG_OFFSET)
    eng = [m.selfdriveState.engageable for m in self.msgs['selfdriveState'][offset:]]
    assert all(eng), \
           f"Not engageable for whole segment:\n- selfdriveState.engageable: {Counter(eng)}\n- No entry events: {no_entries}"


CHESTNUT_VBUS = "/sys/kernel/debug/regulator/smb2-vbus/enable"

@contextlib.contextmanager
def chestnut_models(services):
  assert chestnut_present() and chestnut_compiled()
  Params().put("CarParams", get_demo_car_params().to_bytes(), block=True)
  sm = messaging.SubMaster(services)
  pm = messaging.PubMaster(['deviceState'])
  device_state = messaging.new_message('deviceState')
  device_state.deviceState.deviceType = HARDWARE.get_device_type()
  device_state_bytes = device_state.to_bytes()
  with processes_context(['camerad', 'calibrationd', 'modeld', 'dmonitoringmodeld']) as procs:
    with Timeout(60, "camera models didn't start"):
      while not all(sm.seen.values()) or not sm.valid['modelV2']:
        pm.send('deviceState', device_state_bytes)
        sm.update(1000)
    yield sm, procs

@unittest.skip("small model forced")
@unittest.skipUnless(HARDWARE.get_device_type() == "mici", "requires MICI")
class TestChestnutOnroad(OpenpilotTestCase):
  COMMA_HARDWARE_TEST = True

  @mock_messages(['deviceMotion'])
  def test_big_model(self, subtests):
    services = ['narrowRoadCameraState', 'wideRoadCameraState', 'cabinCameraState', 'modelV2', 'driverStateV2']
    with chestnut_models(services) as (sm, _):
      # test big model and camera timings
      with log_collector(services) as (logs, _):
        time.sleep(TEST_DURATION)

      # test small model fallback by cutting VBUS which simulates usb disconnect
      try:
        sudo_write("0", CHESTNUT_VBUS)
        with Timeout(10, "modeld didn't fall back to the small model"):
          while sm['modelV2'].big:
            sm.update(1000)
      finally:
        sudo_write("1", CHESTNUT_VBUS)

      # test small model keeps running
      with log_collector(['modelV2']) as (small_model_logs, _):
        time.sleep(3)

      with Timeout(10, "chestnut did not enumerate"):
        while not chestnut_present():
          time.sleep(0.5)

    msgs = {s: [m for m in logs if m.which() == s] for s in services}
    for service, messages in msgs.items():
      with subtests.test(service=service):
        expected = TEST_DURATION * SERVICE_LIST[service].frequency
        assert np.isclose(len(messages), expected, rtol=0.05, atol=2), f"{service}: expected {expected}, got {len(messages)}"
        assert all(m.valid for m in messages)
        frame_ids = [getattr(m, service).frameId for m in messages]
        assert np.all(np.diff(frame_ids) > 0), f"{service}: repeated or reordered frames"

    camera_frames = {m.narrowRoadCameraState.frameId for m in msgs['narrowRoadCameraState']}
    model_frames = {m.modelV2.frameId for m in msgs['modelV2']}
    assert len(camera_frames & model_frames) >= TEST_DURATION * SERVICE_LIST['modelV2'].frequency * 0.9
    assert all(m.modelV2.big for m in msgs['modelV2']), "chestnut fell back to the small model"
    assert all(np.isfinite(m.modelV2.position.x).all() for m in msgs['modelV2'])
    assert Params().get("ChestnutActive") is False
    expected = 3 * SERVICE_LIST['modelV2'].frequency
    assert np.isclose(len(small_model_logs), expected, rtol=0.05, atol=2), f"small model: expected {expected}, got {len(small_model_logs)}"


@unittest.skip("small model forced")
@unittest.skipUnless(HARDWARE.get_device_type() == "mici", "requires MICI")
class TestChestnutDrive(OpenpilotTestCase):
  COMMA_HARDWARE_TEST = True

  @mock_messages(['deviceMotion'])
  def test_big_model_drive(self):
    with chestnut_models(['modelV2']) as (sm, procs):
      start = last = time.monotonic()
      while (now := time.monotonic()) - start < DRIVE_DURATION:
        sm.update(1000)
        if sm.updated['modelV2']:
          assert sm['modelV2'].big, f"chestnut fell back to the small model after {(now - start) / 60:.1f} minutes"
          last = now
        elif now - last > 1:
          time.sleep(30)  # a crashed process only exits once apport has its core dump
          exited = {p.name: p.proc.exitcode for p in procs if p.proc.exitcode is not None}
          raise AssertionError(f"no modelV2 after {(now - start) / 60:.1f} minutes, exited: {exited}")


if __name__ == "__main__":
  unittest.main()
