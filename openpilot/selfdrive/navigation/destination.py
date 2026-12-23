"""The destination the driver picks on the device, and the places picked before. All of it stays in params."""

MAX_RECENTS = 8


def same_place(a: dict, b: dict) -> bool:
  return (a['latitude'], a['longitude']) == (b['latitude'], b['longitude'])


def get_destination(params, onroad: bool) -> dict | None:
  """Where the car goes: while it is off, the place the next drive starts with."""
  destination = params.get("NavDestination")
  return destination if destination is not None or onroad else params.get("NavDefaultDestination")


def get_recents(params) -> list[dict]:
  return params.get("NavRecentDestinations") or []


def add_recents(params, places: list[dict]):
  """The newest first, each place once."""
  recents: list[dict] = []
  for place in places + get_recents(params):
    if not any(same_place(place, recent) for recent in recents):
      recents.append(place)
  params.put("NavRecentDestinations", recents[:MAX_RECENTS])


def unnamed_destination(params) -> list[dict]:
  """A destination that was not picked on the device is not in the recents yet: with this it can be picked again."""
  destination = get_destination(params, onroad=False)
  if destination is None or any(same_place(destination, recent) for recent in get_recents(params)):
    return []
  return [{'name': 'last destination', 'address': ''} | destination]


def set_destination(params, place: dict):
  """navd takes it within a second. The default brings it back after a stop with the car off."""
  place = {key: place[key] for key in ('name', 'address', 'latitude', 'longitude')}
  add_recents(params, [place] + unnamed_destination(params))
  params.put("NavDefaultDestination", place)
  params.put("NavDestination", place)


def stop_navigation(params):
  add_recents(params, unnamed_destination(params))
  params.remove("NavDefaultDestination")
  params.remove("NavDestination")
