import unittest
from unittest.mock import patch

from urllib3.response import HTTPResponse

from openpilot.tools.lib.url_file import URLFile


class TestURLFileMultipart(unittest.TestCase):
  def check_ranges(self, boundary, parts, content_type=None):
    ranges = []
    body = b""
    offset = 0
    for part in parts:
      end = offset + len(part)
      ranges.append((offset, end))
      header = f"--{boundary}\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {offset}-{end - 1}/100\r\n\r\n"
      body += header.encode() + part + b"\r\n"
      offset = end + 1
    body += f"--{boundary}--\r\n".encode()
    response = HTTPResponse(body=body, status=206, headers={"Content-Type": content_type or f'multipart/byteranges; boundary="{boundary}"'})

    with patch.object(URLFile, "_request", return_value=response):
      self.assertEqual(URLFile("http://example.invalid/file", cache=False).get_multi_range(ranges), parts)

  def test_mixed_case_boundary(self):
    self.check_ranges("ByteRange", [b"abc", b"def"], "Multipart/ByteRanges; BOUNDARY=ByteRange")

  def test_trailing_crlf(self):
    self.check_ranges("boundary", [b"\xff\x00\r\n", b"def\r", b"ghi\n"])

  def test_delimiter_like_payload(self):
    self.check_ranges("boundary", [b"abc--boundarydef", b"--"])

  def test_plain_payload(self):
    self.check_ranges("boundary", [b"abc", b"def"])

  def test_single_range(self):
    response = HTTPResponse(body=b"abc\r\n", status=206, headers={"Content-Type": "application/octet-stream"})
    with patch.object(URLFile, "_request", return_value=response):
      self.assertEqual(URLFile("http://example.invalid/file", cache=False).get_multi_range([(0, 5)]), [b"abc\r\n"])
