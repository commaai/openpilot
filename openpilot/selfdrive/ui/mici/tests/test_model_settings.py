"""The models description of the V4 row marks the model driving now and the one the switch selects for the next drive."""
import multiprocessing


def status_checks():
  # the UI modules load raylib, keep that out of the test process
  from openpilot.common.prefix import OpenpilotPrefix
  with OpenpilotPrefix():
    from openpilot.selfdrive.modeld.parallax.heads import head, v4
    from openpilot.selfdrive.ui.ui_state import ui_state
    from openpilot.selfdrive.ui.mici.layouts.settings.model import model_status

    ui_state.parallax_model_name = v4.NAME
    ui_state.params.put_bool("ParallaxV4", False, block=True)
    assert model_status(True, v4.NAME) == "driving now"
    assert model_status(False, head.NAME) == "next drive"
    ui_state.params.put_bool("ParallaxV4", True, block=True)
    assert model_status(True, v4.NAME) == "driving now, next drive"
    assert model_status(False, head.NAME) == ""
    # before modeld has started: no model driving
    ui_state.parallax_model_name = None
    assert model_status(True, v4.NAME) == "next drive"


def test_model_status():
  process = multiprocessing.get_context("spawn").Process(target=status_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0
