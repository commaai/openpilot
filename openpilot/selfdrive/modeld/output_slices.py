"""Read output sections from a trusted compiled model before allocating inference buffers."""
import base64
import io
import math
import pickle


class _SliceReader(pickle.Unpickler):
  def find_class(self, module, name):
    if (module, name) == ('builtins', 'slice'):
      return slice
    raise pickle.UnpicklingError('unexpected model output type')


def model_output_slices(artifact: dict) -> dict[str, slice]:
  """Both model daemons index a flattened tensor with a mapping of named, contiguous slices."""
  encoded = artifact['metadata']['metadata']['output_slices']
  width = math.prod(artifact['output_specs']['outputs'][0])
  # The exporter wraps base64 lines. Only the slice type is required by this field.
  if not isinstance(encoded, (str, bytes)) or not 0 < len(encoded) <= 65536:
    raise ValueError('invalid model output metadata size')
  if isinstance(encoded, str):
    encoded = encoded.encode('ascii')
  stream = io.BytesIO(base64.b64decode(b''.join(encoded.split()), validate=True))
  try:
    sections = _SliceReader(stream).load()
  except (pickle.UnpicklingError, EOFError, TypeError, OverflowError) as e:
    raise ValueError('invalid model output metadata') from e
  if not isinstance(sections, dict) or not sections or stream.read(1):
    raise ValueError('expected one model output map')
  for name, section in sections.items():
    if not isinstance(name, str) or not name or not isinstance(section, slice):
      raise ValueError('expected named model output slices')
    if (type(section.start) is not int or type(section.stop) is not int or
        not 0 <= section.start < section.stop <= width or
        (section.step is not None and (type(section.step) is not int or section.step != 1))):
      raise ValueError('model output slice outside tensor or non-contiguous')
  return sections
