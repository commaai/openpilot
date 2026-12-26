import time, atexit, uuid
from collections import defaultdict
from enum import Enum

from tinygrad.device import Device
from tinygrad.helpers import getenv

class BenchEvent(Enum):
  LOAD_WEIGHTS = "load_weights"
  STEP = "step"
  FULL = "full"
  MLPERF_INIT = "mlperf_init"
  MLPERF_RUN = "mlperf_run"

_events: dict[str, list[float]] = defaultdict(list)

def bench_log(field: str, value: float): _events[field].append(value)

class WallTimeEvent:
  def __init__(self, event: str | BenchEvent):
    self.field = f"{event.value}_wall" if isinstance(event, BenchEvent) else event
  def __enter__(self):
    self.start = time.perf_counter()
    return self
  def __exit__(self, *_):
    self.time = time.perf_counter() - self.start
    bench_log(self.field, self.time)
    return False

if (BENCHMARK_LOG := getenv("BENCHMARK_LOG", "")) and (INFLUXDB_HOST := getenv("INFLUXDB_HOST", "")):
  from influxdb_client_3 import InfluxDBClient3, Point, WriteOptions, write_client_options
  from influxdb_client_3.write_client.client.write_api import WriteType

  @atexit.register
  def write_events():
    if not _events: return

    ref, commit = getenv("GITHUB_REF_NAME", ""), getenv("GITHUB_SHA", "")
    run, attempt = getenv("GITHUB_RUN_NUMBER", ""), getenv("GITHUB_RUN_ATTEMPT", "")

    points = []
    for field, values in _events.items():
      run_id = str(uuid.uuid4())
      for i, value in enumerate(values):
        point = Point(BENCHMARK_LOG.replace(":", "_").replace(".", "_")).tag("id", run_id).tag("index", i)
        point = point.tag("device", Device.DEFAULT).tag("attempt", attempt).tag("ref", ref).tag("commit", commit)
        points.append(point.field(field, value).field("x", run))

    wco = write_client_options(write_options=WriteOptions(write_type=WriteType.synchronous, retry_interval=5000, max_retries=5,
                                                          max_retry_delay=30000, exponential_base=2))
    with InfluxDBClient3(host=INFLUXDB_HOST, org=getenv("INFLUXDB_ORG", "tiny"), token=getenv("INFLUXDB_TOKEN", ""),
                         auth_scheme="Basic", database="benchmarks", write_client_options=wco) as client:
      client.write(points)
