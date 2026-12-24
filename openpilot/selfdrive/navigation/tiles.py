"""Byte ranges of the hosted PMTiles basemap, cached on disk."""
import re
import time
from pathlib import Path

import requests

from openpilot.common.api import Api
from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.selfdrive.navigation.pmtiles import HEADER_LENGTH

CACHE_LIMIT = 64 * 1024 * 1024
MERGE_GAP = 256 * 1024  # tiles this close together in the archive are fetched in one range request


class ArchiveChanged(OSError):
  """There is a new archive: the offsets, and all tiles loaded before, are no longer valid."""


class NoNetwork(OSError):
  """The archive cannot be reached now."""


class RemoteTiles:
  def __init__(self):
    self.cache = Path(Paths.comma_home() if PC else '/data') / 'navigation' / 'tiles'
    self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    self.session = requests.Session()
    self.api = Api(Params().get('DongleId'))
    self.url = ''
    self.expires = 0
    self.etag = None
    self.size = 0
    version = self.cache / 'version'
    try:
      try:
        header = self._fetch(0, HEADER_LENGTH)  # learns the archive's ETag and size
      except NoNetwork:
        header = self._saved_header(version)  # a start without network: the tiles of the last drives are still here
        if header is None:
          raise
      if not version.exists() or version.read_text() != f'{self.etag} {self.size}':
        for cached in self.cache.iterdir():  # a new archive has new offsets
          cached.unlink()
        version.write_text(f'{self.etag} {self.size}')
      self._store(0, header)
    except Exception:
      self.close()
      raise

  def _saved_header(self, version: Path) -> bytes | None:
    """The header of the archive that the tiles on disk are from. With network again, a changed archive is seen at the first fetch (If-Match)."""
    try:
      etag, size = version.read_text().rsplit(' ', 1)
      header = (self.cache / f'0-{HEADER_LENGTH}').read_bytes()
      self.etag, self.size = etag, int(size)
    except (OSError, ValueError):
      return None
    return header

  def _fetch(self, offset: int, length: int) -> bytes:
    try:
      if time.time() >= self.expires - 60:  # noqa: TID251 - SAS expiry is a Unix timestamp
        response = self.api.get(f'v1/{self.api.dongle_id}/nav/tiles', access_token=self.api.get_token(), timeout=10)
        response.raise_for_status()
        metadata = response.json()
        self.url, self.expires = metadata['url'], metadata['expires']
      headers = {'Range': f'bytes={offset}-{offset + length - 1}', 'Accept-Encoding': 'identity'}
      if self.etag is not None:
        headers['If-Match'] = self.etag
      with self.session.get(self.url, headers=headers, timeout=10, stream=True) as response:
        if response.status_code == 412:  # the If-Match above
          raise ArchiveChanged('Map archive changed (412)')
        if response.status_code != 206:
          self.expires = 0  # ask for a new address next time
          raise OSError(f'Map tile range request failed ({response.status_code})')
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
        if match is None or tuple(map(int, match.groups()[:2])) != (offset, offset + length - 1):
          raise OSError('Invalid map tile range response')
        size = int(match[3])
        etag = response.headers.get('ETag')
        if not etag or (self.etag is not None and (etag != self.etag or size != self.size)):
          raise ArchiveChanged('Map archive changed during read')
        data = bytearray()
        for chunk in response.iter_content(chunk_size=min(length + 1, 65536)):
          data.extend(chunk)
          if len(data) > length:
            raise OSError('Oversized map tile range response')
        if len(data) != length:
          raise OSError('Truncated map tile range response')
        self.size, self.etag = size, etag
        return bytes(data)
    except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as e:
      # requests exceptions contain the signed URL; keep it out of logs.
      status = getattr(getattr(e, 'response', None), 'status_code', None)
      error = NoNetwork if isinstance(e, (requests.ConnectionError, requests.Timeout)) else OSError
      raise error(f'Unable to fetch map tiles ({type(e).__name__}, status {status})') from None

  def _store(self, offset: int, data: bytes):
    (self.cache / f'{offset}-{len(data)}').write_bytes(data)

  def _trim(self):
    files = [(cached.stat().st_mtime, cached.stat().st_size, cached) for cached in self.cache.iterdir() if re.fullmatch(r'\d+-\d+', cached.name)]
    size = sum(cached_size for _, cached_size, _ in files)
    for _, cached_size, cached in sorted(files):
      if size <= CACHE_LIMIT:
        break
      cached.unlink(missing_ok=True)
      size -= cached_size

  def read(self, offset: int, length: int) -> bytes:
    cached = self.cache / f'{offset}-{length}'
    try:
      data = cached.read_bytes()
      if len(data) == length:
        cached.touch()  # the ones in use, like the directories, are the last to go
        return data
    except FileNotFoundError:
      pass
    data = self._fetch(offset, length)
    self._store(offset, data)
    self._trim()
    return data

  def prefetch(self, ranges):
    """Cache (offset, length) ranges ahead of reads, fetching neighboring ones in a single request."""
    missing = sorted((offset, length) for offset, length in set(ranges) if not (self.cache / f'{offset}-{length}').exists())
    if not missing:
      return
    groups = [[missing[0]]]
    for offset, length in missing[1:]:
      last_offset, last_length = groups[-1][-1]
      if offset - (last_offset + last_length) <= MERGE_GAP:
        groups[-1].append((offset, length))
      else:
        groups.append([(offset, length)])
    for group in groups:
      start, end = group[0][0], group[-1][0] + group[-1][1]
      data = self._fetch(start, end - start)
      for offset, length in group:
        self._store(offset, data[offset - start:offset - start + length])
    self._trim()

  def close(self):
    self.session.close()
