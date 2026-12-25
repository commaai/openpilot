import os
import secrets
import time
import requests
from dataclasses import asdict, dataclass, field

from openpilot.common.hardware.hw import Paths
from openpilot.common.utils import atomic_write


WEBRTCD_PORT = 5001

@dataclass
class StreamRequestBody:
  sdp: str
  cameras: list[str]
  enabled: bool
  bridge_services_in: list[str] = field(default_factory=list)
  bridge_services_out: list[str] = field(default_factory=list)
  raw: bool = False  # bridge services as raw capnp bytes instead of JSON


def webrtcd_token_path() -> str:
  return os.path.join(Paths.config_root(), "webrtcd_token")


def write_webrtcd_token() -> str:
  token = secrets.token_urlsafe(32)
  path = webrtcd_token_path()
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with atomic_write(path, overwrite=True) as f:
    f.write(token)
  os.chmod(path, 0o600)
  return token


def read_webrtcd_token() -> str | None:
  try:
    with open(webrtcd_token_path()) as f:
      return f.read().strip() or None
  except OSError:
    return None


def _auth_headers() -> dict[str, str]:
  token = read_webrtcd_token()
  return {"Authorization": f"Bearer {token}"} if token else {}


def post_stream_request(body: StreamRequestBody) -> dict:
  t_start = time.monotonic()
  try:
    resp = requests.post(f"http://localhost:{WEBRTCD_PORT}/stream", json=asdict(body), headers=_auth_headers(), timeout=10)
    t_end = time.monotonic()
    ret = resp.json()
    ret["time"] = (t_end - t_start) * 1000
    return ret
  except requests.ConnectTimeout as e:
    raise Exception("device took too long to respond.") from e
  except requests.ConnectionError as e:
    raise Exception("turn car ignition off to use livestreaming.") from e


def wait_for_webrtcd(max_retries: float = 10) -> None:
  attempts = 0
  while attempts < max_retries:
    try:
      if requests.get(f"http://localhost:{WEBRTCD_PORT}/schema", headers=_auth_headers(), timeout=1).ok:
        return
    except requests.ConnectionError:
      pass
    attempts += 1
    time.sleep(0.5)
  raise TimeoutError("livestreaming service did not initialize in time.")
