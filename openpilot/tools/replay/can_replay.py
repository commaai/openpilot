#!/usr/bin/env python3
import argparse

from openpilot.selfdrive.pandad import can_capnp_to_list
from openpilot.tools.lib.logreader import LogReader, save_log


def load_route(route_or_segment_name):
  print("Loading log...")
  lr = LogReader(route_or_segment_name)
  CP = lr.first("carParams")
  print(f"carFingerprint: '{CP.carFingerprint}'")
  return [m for m in lr if m.which() in ('carParams', 'can')]


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="On a DUT, have its UP replay a route's CAN messages in a loop until this `up run` or `up ssh` ends.",
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("route_or_segment_name", nargs='?', default="77611a1fac303767/2020-03-24--09-50-38/2:4", help="The route, segment or file to replay.")
  parser.add_argument("--save", metavar="FILE.zst", help="Save the route's CAN to this file instead, to replay it later without the network.")
  args = parser.parse_args()

  msgs = load_route(args.route_or_segment_name)
  if args.save:
    save_log(args.save, msgs)
    raise SystemExit

  can_msgs = [m[1] for m in can_capnp_to_list([m.as_builder().to_bytes() for m in msgs if m.which() == 'can'])]

  from ultimate_provisioning import UP  # only on a DUT, from its UP's up run or up ssh
  up = UP.remote()
  up.reset()
  up.set_ignition(True)
  up.can_replay([[m for m in send if m[-1] <= 2] for send in can_msgs])
