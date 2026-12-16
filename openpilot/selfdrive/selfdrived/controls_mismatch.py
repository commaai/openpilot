# panda safety_tick is 1 Hz, so rx checks stay invalid for about a second after pandad sets the safety mode
RX_CHECKS_INVALID_GRACE_S = 2.


def controls_mismatch(safety_mismatch: bool, rx_checks_invalid: bool, mismatch_counter: int, time_s: float) -> bool:
  """Whether selfdrived should raise controlsMismatch.

  The safety model can take 10s to publish back from panda. Rx checks are only
  late for about a second at startup, and a real receive failure while driving
  should still disable once that grace has passed. The actuator mismatch counter
  is unchanged.
  """
  return ((safety_mismatch and time_s > 10.) or
          (rx_checks_invalid and time_s > RX_CHECKS_INVALID_GRACE_S) or
          mismatch_counter >= 200)
