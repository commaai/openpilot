class MovingAverage:
  def __init__(self, window_size: int):
    self.window_size: int = window_size
    self.buffer: list[float] = [0.0] * window_size
    self.index: int = 0
    self.count: int = 0
    self.sum: float = 0.0

  def add_value(self, new_value: float):
    # Update the sum: subtract the value being replaced and add the new value
    index, buffer, window_size = self.index, self.buffer, self.window_size
    self.sum = self.sum - buffer[index] + new_value
    buffer[index] = new_value

    # Update the index in a circular manner
    index += 1
    self.index = index if index < window_size else index % window_size

    # Track the number of added values (for partial windows)
    if self.count < window_size:
      self.count += 1

  def get_average(self) -> float:
    if self.count == 0:
      return float('nan')
    return self.sum / self.count
