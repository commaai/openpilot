import unittest, time

from extra.bench_log import BenchEvent, WallTimeEvent, bench_log, _events

class TestBenchLog(unittest.TestCase):
  def setUp(self):
    _events.clear()

  def test_wall_time_event(self):
    for event in BenchEvent:
      with WallTimeEvent(event) as wte:
        time.sleep(0.01)
      self.assertGreater(wte.time, 0)

    for event in reversed(BenchEvent):
      with WallTimeEvent(event):
        time.sleep(0.02)

    for event in BenchEvent:
      field = f"{event.value}_wall"
      self.assertEqual(len(_events[field]), 2)
      self.assertGreater(_events[field][0], 0)
      self.assertGreater(_events[field][1], 0)

  def test_bench_log(self):
    bench_log("prefill_tok_s", 1234.5)
    bench_log("decode_tok_s", 56.7)
    with WallTimeEvent("custom_wall") as wte:
      time.sleep(0.01)

    self.assertEqual(_events["prefill_tok_s"], [1234.5])
    self.assertEqual(_events["decode_tok_s"], [56.7])
    self.assertEqual(_events["custom_wall"], [wte.time])

if __name__ == '__main__':
  unittest.main()
