import base64
import unittest
from unittest.mock import Mock, patch

from openpilot.common.esim import lpa


class TestAuthenticateServer(unittest.TestCase):
  def authenticate(self, response, matching_id=""):
    with patch.object(lpa, "es10x_command", return_value=response):
      return lpa.authenticate_server(Mock(spec=lpa.AtClient), "", "", "", "", matching_id)

  def test_rejection(self):
    for transaction_id, matching_id in ((b"transaction-one", "matching-id"), (b"transaction-two", "")):
      for code, name in ((0x0A, "unknown"), (0x05, "invalidServerSignature")):
        with self.subTest(transaction_id=transaction_id, matching_id=matching_id, code=code):
          error = lpa.encode_tlv(0x80, transaction_id) + lpa.encode_tlv(0x02, bytes([code]))
          response = lpa.encode_tlv(0xBF38, lpa.encode_tlv(0xA1, error))
          with self.assertRaises(RuntimeError) as exc:
            self.authenticate(response, matching_id)
          self.assertEqual(str(exc.exception), f"AuthenticateServer rejected by eUICC: {name} (0x{code:02X})")

  def test_missing_or_empty_error_code(self):
    for integer in (b"", bytes.fromhex("02 00")):
      with self.subTest(integer=integer):
        error = lpa.encode_tlv(0x80, b"transaction-id") + integer
        response = lpa.encode_tlv(0xBF38, lpa.encode_tlv(0xA1, error))
        with self.assertRaises(RuntimeError) as exc:
          self.authenticate(response)
        self.assertEqual(str(exc.exception), "Malformed AuthenticateServerResponse: missing or empty authenticateErrorCode")

  def test_oversized_error(self):
    for error, field in ((b"\xff" * 256, "error payload"), (lpa.encode_tlv(0x02, b"\x01" * 5), "authenticateErrorCode")):
      with self.subTest(field=field):
        response = lpa.encode_tlv(0xBF38, lpa.encode_tlv(0xA1, error))
        with self.assertRaises(RuntimeError) as exc:
          self.authenticate(response)
        self.assertEqual(str(exc.exception), f"Malformed AuthenticateServerResponse: oversized {field}")

  def test_success(self):
    response = bytes.fromhex("BF 38 05 A0 03 80 01 AB")
    self.assertEqual(base64.b64decode(self.authenticate(response)), response)
