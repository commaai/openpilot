#!/usr/bin/env python3

import argparse
from collections import defaultdict

from opendbc.car.fingerprints import FW_VERSIONS, MIGRATION
from opendbc.car.fw_versions import MODEL_TO_BRAND, match_fw_to_car
from opendbc.car.structs import CarParams
from openpilot.tools.lib.logreader import LogReader, ReadMode

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Auto fingerprint from a route")
  parser.add_argument("route", help="The route name to use")
  parser.add_argument("platform", help="The platform, or leave empty to auto-determine using fuzzy", default=None, nargs="?")
  args = parser.parse_args()

  lr = LogReader(args.route, ReadMode.QLOG)
  CP = lr.first("carParams")
  assert CP is not None, "No carParams in route"

  carPlatform = MIGRATION.get(CP.carFingerprint, CP.carFingerprint)

  if args.platform is not None:
    platform = args.platform
  elif carPlatform != "MOCK":
    platform = carPlatform
  else:
    _, matches = match_fw_to_car(CP.carFw, CP.carVin, log=False)
    assert len(matches) == 1, f"Unable to auto-determine platform, matches: {matches}"
    platform = list(matches)[0]

  brand = MODEL_TO_BRAND[platform]
  ecu_name = {v: k for k, v in CarParams.Ecu.schema.enumerants.items()}

  fw_versions: dict[tuple, set[bytes]] = defaultdict(set)
  for key, versions in FW_VERSIONS.get(platform, {}).items():
    fw_versions[key] |= set(versions)

  for fw in CP.carFw:
    if fw.brand == brand and not fw.logging:
      subAddr = None if fw.subAddress == 0 else fw.subAddress
      fw_versions[(fw.ecu.raw, fw.address, subAddr)].add(fw.fwVersion)

  print(f"FW versions for {platform}, update opendbc/car/{brand}/fingerprints.py with:\n")
  print(f"  CAR.{platform}: {{")
  for (ecu, addr, subAddr), versions in fw_versions.items():
    print(f"    (Ecu.{ecu_name[ecu]}, {addr:#x}, {subAddr if subAddr is None else hex(subAddr)}): [")
    for version in sorted(versions):
      print(f"      {version!r},")
    print("    ],")
  print("  },")
