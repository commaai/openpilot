"""Where the car is on its route: ONE rule, the same bytes in the training repo and on the car. numpy only.

The place is the spot of the route's line that is nearest to the GPS fix. But a car that drives a few metres beside the line is nearer to the road after a
sharp corner than to its own road before it reaches the corner. So a spot counts only where the line goes the car's way. Where it does not, the place moves
forward as far as the car drove, and no farther: before the corner the route stays, and behind a missed corner the place is soon on a road that goes another
way, which is how a wrong turn is noticed.
"""
import numpy as np

ANOTHER_WAY_DEG = 60.  # the line's direction is farther than this from the car's = it does not go the car's way
AHEAD_M = 3.           # the line's direction at a spot: from it to this far ahead
PAST_M = 10.           # the place goes at most this far past the nearest spot by the distance driven: a car that comes back finds the route again


def goes_the_way(line, dist, s, course):
  """does the line (metres, east and north; dist = metres along it) go in the direction course (degrees from north) at s metres. course not known: yes"""
  if course is None or not np.isfinite(course):
    return True
  s = min(max(s, 0.), dist[-1]-AHEAD_M)
  a, b = (np.array([np.interp(x, dist, line[:, axis]) for axis in (0, 1)]) for x in (max(s, 0.), min(max(s, 0.)+AHEAD_M, dist[-1])))
  if not (b-a).any():
    return True
  way = np.degrees(np.arctan2(*(b-a)))
  return bool(abs((way-course+180) % 360-180) <= ANOTHER_WAY_DEG)


def step(last, nearest, same_way, driven):
  """(metres along the route at this fix, is it the nearest spot). last: what this gave for the fix before, None = the first fix of the route; nearest: metres
  along at the nearest spot; same_way: goes_the_way there; driven: metres the car drove forward since the fix before"""
  if last is None:
    return nearest, True
  place, sure = last
  if same_way:
    return (max(place, nearest) if sure else nearest), True   # the place never goes back while the car is on its way
  return min(place+max(driven, 0.), max(place, nearest+PAST_M)), False
