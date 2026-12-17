"""Add the frozen Parallax v3 observations to the Big driving model for offline compilation."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from .taps import CHECKPOINT, SCHEMA, STOCK, WIDTH

BIG_HASH = '566a4f637f27abb7aed1a952f30f713ff272d2662d2ace89dd924a7fe0e8a905'
# This identifies the original fit including provenance. The packaged file contains only the affine map.
PROJ_HASH = '6848c7650b194f2cb27193f8c63dae6078a55c3af1d26fc2de4a8f45250dec06'
PACKAGED_HASH = '180ea8848f33030a91438bc1439e7c1f70c2315906e46768dec524bcc4de3163'
PROJECTION = Path(__file__).with_name('projection.npz')


def sha(path: Path) -> str:
  with path.open('rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def build(model: Path) -> onnx.ModelProto:
  if sha(model) != BIG_HASH or sha(PROJECTION) != PACKAGED_HASH:
    raise ValueError('Expected the frozen Big model and the Parallax v3 projection')
  graph = onnx.load(model, load_external_data=False)
  meta = {x.key: x.value for x in graph.metadata_props}
  if meta['model_checkpoint'] != CHECKPOINT:
    raise ValueError('Unexpected Big checkpoint')
  with np.load(PROJECTION, allow_pickle=False) as p:
    if str(p['checkpoint']) != BIG_HASH or str(p['tap']) != 'layer_norm_36':
      raise ValueError('Incorrect Stage 3 projection')
    weight, bias = p['weight'], p['bias']
  if weight.shape != (1024, 24) or bias.shape != (24,) or weight.dtype != np.float32 or bias.dtype != np.float32:
    raise ValueError('Wrong Stage 3 projection dimensions or dtype')

  g = graph.graph
  values = {x.name: (x.type.tensor_type.elem_type, tuple(d.dim_value for d in x.type.tensor_type.shape.dim)) for x in (*g.output, *g.value_info)}
  if values['outputs'] != (T.FLOAT, (1, STOCK)) or g.output[0].name != 'outputs':
    raise ValueError('Unexpected output layout')
  for name, shape in [('layer_norm_36', (1, 8, 16, 1024)), ('select_4', (1, 512)), ('view_39', (1, 32, 512))]:
    if values[name] != (T.FLOAT16, shape):
      raise ValueError(f'Unexpected tensor {name}')

  # Preserve every original queue consumer of the stock row. Only the terminal copy has extra cells.
  for node in g.node:
    for edges in (node.input, node.output):
      for j, edge in enumerate(edges):
        if edge == 'outputs':
          edges[j] = 'px_stock'
  g.value_info.append(h.make_tensor_value_info('px_stock', T.FLOAT, [1, STOCK]))
  g.output[0].type.tensor_type.shape.dim[1].dim_value = WIDTH
  for key, x in [('px_w', weight), ('px_b', bias), ('px_shape', np.array([1, 3072], np.int64))]:
    g.initializer.append(nh.from_array(x, name=key))

  def add(op, inputs, name, **attrs):
    g.node.append(h.make_node(op, inputs, [name], name='px_node_' + name, **attrs))

  add('Cast', ['layer_norm_36'], 'px_spatial', to=T.FLOAT)
  add('MatMul', ['px_spatial', 'px_w'], 'px_mixed')
  add('Add', ['px_mixed', 'px_b'], 'px_centered')
  add('Reshape', ['px_centered', 'px_shape'], 'px_vector')
  # Mirror the simulator's half-precision storage of projected Stage 3 cells.
  add('Cast', ['px_vector'], 'px_half', to=T.FLOAT16)
  add('Cast', ['px_half'], 'px_stage', to=T.FLOAT)
  add('Cast', ['select_4'], 'px_summary', to=T.FLOAT)
  add('Concat', ['px_stock', 'px_stage', 'px_summary'], 'outputs', axis=1)
  for key, value in [('parallax_schema', SCHEMA), ('parallax_source', BIG_HASH), ('parallax_projection', PROJ_HASH)]:
    graph.metadata_props.add(key=key, value=value)
  return graph


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('model', type=Path)
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(args.output)
  graph = build(args.model)
  onnx.checker.check_model(graph)
  with args.output.open('xb') as f:
    onnx.save(graph, f, save_as_external_data=False)
  print(sha(args.output), args.output)


if __name__ == '__main__':
  main()
