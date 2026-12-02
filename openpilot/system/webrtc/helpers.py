import time
import requests
from dataclasses import asdict, dataclass, field


WEBRTCD_PORT = 5001

@dataclass
class StreamRequestBody:
  sdp: str
  cameras: list[str]
  enabled: bool
  bridge_services_in: list[str] = field(default_factory=list)
  bridge_services_out: list[str] = field(default_factory=list)
  raw: bool = False  # bridge services as raw capnp bytes instead of JSON
  services: list[str] = field(default_factory=list)  # sent as logged, a capnp Event per message on the "cereal" channel
  files: bool = False  # the "files" channel: the log root, read-only (device/files.py)
  developer_mode: bool = False  # send JSON bridge services at 100Hz instead of 5Hz


def post_stream_request(body: StreamRequestBody) -> dict:
  t_start = time.monotonic()
  try:
    resp = requests.post(f"http://localhost:{WEBRTCD_PORT}/stream", json=asdict(body), timeout=10)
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
      if requests.get(f"http://localhost:{WEBRTCD_PORT}/schema", timeout=1).ok:
        return
    except requests.ConnectionError:
      attempts += 1
      time.sleep(0.5)
  raise TimeoutError("livestreaming service did not initialize in time.")
