import socket
import unittest
from unittest.mock import patch

from openpilot.tools.lib.filereader import internal_source_available


class TestFileReader(unittest.TestCase):
  def setUp(self):
    internal_source_available.cache_clear()

  def tearDown(self):
    internal_source_available.cache_clear()

  def test_socket_failures_mean_internal_source_is_unavailable(self):
    errors = [
      socket.gaierror(),
      ConnectionRefusedError(),
      TimeoutError(),
      OSError(),
    ]
    for i, error in enumerate(errors):
      with self.subTest(error=type(error).__name__), patch("socket.socket") as socket_mock:
        socket_mock.return_value.__enter__.return_value.connect.side_effect = error
        assert not internal_source_available(f"http://data-raw-{i}.example/")

  def test_successful_socket_connect_means_internal_source_is_available(self):
    with patch("socket.socket") as socket_mock:
      assert internal_source_available("http://data-raw.example/")
      socket_mock.return_value.__enter__.return_value.connect.assert_called_once_with(("data-raw.example", 80))
