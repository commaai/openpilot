"""The horn guess line on the road view: its text from modelRequests t / hornProbs, nothing without a horn output."""
import multiprocessing


def text_checks():
  # the UI modules load raylib, keep that out of the test process
  from openpilot.selfdrive.ui.mici.onroad.horn_indicator import horn_text

  t = [0., 2., 4., 6., 8., 10.]
  assert horn_text(t, [0.012, 0.1, 0.25, 0.3, 0.35, 0.4]) == ("horn now 1.2% · 2s 10% · 4s 25%", 0.25)
  # a calibrated head is well under 1% almost all the time: tenths of a percent
  assert horn_text(t, [0.0004, 0.003, 0.0061, 0.01, 0.01, 0.01]) == ("horn now 0.0% · 2s 0.3% · 4s 0.6%", 0.0061)
  # a model without a horn output, or lists that do not match: no line
  assert horn_text(t, []) is None
  assert horn_text(t, [0.1, 0.2]) is None
  # a probability that is not finite is left out
  assert horn_text(t, [float('nan'), 0.6, 0.2, 0.3, 0.35, 0.4]) == ("horn 2s 60% · 4s 20%", 0.6)


def test_horn_text():
  process = multiprocessing.get_context("spawn").Process(target=text_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0
