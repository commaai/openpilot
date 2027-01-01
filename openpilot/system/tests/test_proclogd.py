"""Check /proc lifetime boundaries with fake file reads and real procLog messages."""
import io
import unittest
from unittest import mock

from openpilot.cereal import messaging
from openpilot.system import proclogd


class TestProcLogd(unittest.TestCase):
  def setUp(self):
    # Keep RSS over the smaps threshold regardless of the host page size.
    self.stat = {'pid': 1234, 'name': 'sample', 'starttime': 1000, 'state': 'S', 'ppid': 1, 'utime': 10, 'stime': 5,
                 'cutime': 0, 'cstime': 0, 'priority': 20, 'nice': 0, 'num_threads': 1, 'vms': 16 << 20,
                 'rss': (8 << 20) // proclogd.PAGE_SIZE, 'processor': 0}
    self.live = [self.stat]
    self.files = mock.Mock(side_effect=[io.BytesIO(b'python\0job1\0'), io.BytesIO(b'python\0job2\0')])
    self.exe = mock.Mock(side_effect=['/job1', '/job2'])
    self.smaps = mock.Mock(side_effect=[{'pss': n << 20, 'pss_anon': n << 19, 'pss_shmem': n << 17} for n in (1, 2)])
    keys = 'MemTotal: MemFree: MemAvailable: Buffers: Cached: Active: Inactive: Shmem:'.split()
    # Patch the module's os reference only. Do not replace the global readlink.
    self.enterContext(mock.patch.multiple(
      proclogd, _proc_cache={}, _smaps_cache={}, _smaps_cycle=0, _procs=lambda: self.live,
      _read_smaps=self.smaps, _cpu_times=list, _mem_info=lambda: dict.fromkeys(keys, 0),
      os=mock.Mock(readlink=self.exe)))
    self.enterContext(mock.patch.object(proclogd, 'open', self.files, create=True))

  def snapshot(self):
    msg = messaging.new_message('procLog', valid=True)
    proclogd.build_proc_log_message(msg)
    return msg.procLog.procs

  def test_pid_reuse_refreshes_process_data(self):
    self.snapshot()
    self.stat['starttime'] = 2000
    proc = self.snapshot()[0]
    self.assertAlmostEqual(proc.startTime, 2000 / proclogd.JIFFY, places=4)
    self.assertEqual(proc.exe, '/job2')
    self.assertEqual(list(proc.cmdline), ['python', 'job2'])
    self.assertEqual((proc.memPss, proc.memPssAnon, proc.memPssShmem), (2 << 20, 2 << 19, 2 << 17))
    for read in (self.files, self.exe, self.smaps):
      self.assertEqual(read.call_count, 2)

  def test_stable_process_reuses_cached_reads(self):
    first, second = self.snapshot()[0], self.snapshot()[0]
    self.assertEqual(first.exe, second.exe)
    self.assertEqual(list(first.cmdline), list(second.cmdline))
    self.assertEqual(first.memPss, second.memPss)
    self.exe.assert_called_once_with('/proc/1234/exe')
    self.files.assert_called_once_with('/proc/1234/cmdline', 'rb')
    self.smaps.assert_called_once_with(1234)

  def test_empty_process_list_clears_caches(self):
    self.snapshot()
    self.assertTrue(proclogd._proc_cache and proclogd._smaps_cache)
    self.live.clear()
    self.assertEqual(len(self.snapshot()), 0)
    self.assertEqual(proclogd._proc_cache, {})
    self.assertEqual(proclogd._smaps_cache, {})
