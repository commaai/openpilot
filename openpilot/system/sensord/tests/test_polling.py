"""Check that the timed temperature loop handles every attempt at its configured rate."""
import unittest
from unittest import mock

from openpilot.cereal.services import SERVICE_LIST
from openpilot.system.sensord import sensord


class TestPolling(unittest.TestCase):
  def test_keep_time_on_every_attempt_and_one_valid_publish(self):
    service = "temperatureSensor"
    sample = object()
    sensor, event = mock.Mock(), mock.Mock()
    # Bound the test independently of the rate limiter, even on an invalid read.
    event.is_set.side_effect = [False, False, False, True]
    sensor.get_event.side_effect = [object(), RuntimeError("read failure"), sample]
    sensor.is_data_valid.side_effect = [False, True]
    with (mock.patch.object(sensord.messaging, "PubMaster") as publisher,
          mock.patch.object(sensord.messaging, "new_message") as new_message,
          mock.patch.object(sensord, "Ratekeeper") as timer,
          mock.patch.object(sensord, "cloudlog") as logger):
      sensord.polling_loop(sensor, service, event)

    publisher.assert_called_once_with([service])
    timer.assert_called_once_with(SERVICE_LIST[service].frequency, print_delay_threshold=None)
    new_message.assert_called_once_with(service, valid=True)
    self.assertIs(getattr(new_message.return_value, service), sample)
    publisher.return_value.send.assert_called_once_with(service, new_message.return_value)
    logger.exception.assert_called_once()
    self.assertEqual(sensor.get_event.call_count, 3)
    self.assertEqual(timer.return_value.keep_time.call_count, 3)
