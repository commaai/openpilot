"""Which Parallax plan the onroad UI draws (param ParallaxPlanView), shared by modeld and the UI. modeld writes the views the head
fills to ParallaxPlanViews at start. The model settings get the views of the selected head from its weights (head_views)."""
from enum import IntEnum

import numpy as np


class PlanView(IntEnum):
  TIME = 0  # the time plan, the 10 s path
  DISTANCE = 1  # the plan by distance along the path, the metre path


# s, a time plan that goes past this is the 10 s path; heads up to v3.10 plan to 6 s and fill no view (the UI draws their plan as is)
TIME_VIEW_MIN = 6.0


def head_views(heads) -> set[PlanView]:
  """The UI plan views a head fills: the 10 s path when its time plan goes past TIME_VIEW_MIN, the metre path with a distance plan"""
  views = set()
  if heads.has_plan and float(np.max(heads.params["plan_horizons"])) > TIME_VIEW_MIN:
    views.add(PlanView.TIME)
  if getattr(heads, "has_distance_plan", False):
    views.add(PlanView.DISTANCE)
  return views


def parse_views(value: str | None) -> set[PlanView]:
  """ParallaxPlanViews ("0,1") as a set"""
  views = set()
  for part in (value or "").split(","):
    if part.strip().isdigit() and int(part) in list(PlanView):
      views.add(PlanView(int(part)))
  return views


def format_views(views) -> str:
  return ",".join(str(int(v)) for v in sorted(views))


def next_view(view: PlanView, views: set[PlanView]) -> PlanView:
  """The view after this one that is in views, for a tap on the settings row; the same view when views has no other"""
  for step in range(1, len(PlanView) + 1):
    candidate = PlanView((view + step) % len(PlanView))
    if candidate in views:
      return candidate
  return view
