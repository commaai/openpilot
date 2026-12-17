"""Isolated test fixture for ModelState.run with a compiled CPU NV12 warp and real Big recurrent ONNX."""
from pathlib import Path
import pickle

import numpy as np
from tinygrad import Tensor
from tinygrad.codegen.compile import lower_and_compile

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.modeld import ModelState
from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
from openpilot.selfdrive.modeld.parallax.vision.replay import Replay
from openpilot.selfdrive.modeld.parallax.vision.taps import CHECKPOINT, WIDTH
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import SLICES

CAM_W, CAM_H = 1344, 760
STRIDE, Y_HEIGHT, UV_HEIGHT, _ = get_nv12_info(CAM_W,CAM_H)
FRAME_SIZE = STRIDE*(Y_HEIGHT+UV_HEIGHT)
IMAGE_SHAPE = (2,6,128,256)
DTYPE = {'tensor(uint8)': np.uint8, 'tensor(float)': np.float32}


def nv12_pair(packed: np.ndarray) -> np.ndarray:
  """Embed two already aligned 512 by 256 images in full NV12 buffers for identity warping."""
  if packed.shape!=IMAGE_SHAPE or packed.dtype!=np.uint8:
    raise ValueError('Expected one uint8 packed narrow and wide model pair')
  target = np.zeros((2,Y_HEIGHT+UV_HEIGHT,STRIDE),dtype=np.uint8)
  for index,(row,col) in enumerate(((0,0),(1,0),(0,1),(1,1))):
    target[:,row:256:2,col:512:2] = packed[:,index]
  target[:,Y_HEIGHT:Y_HEIGHT+128,:512:2] = packed[:,4]
  target[:,Y_HEIGHT:Y_HEIGHT+128,1:512:2] = packed[:,5]
  return target.reshape(2,FRAME_SIZE)


class HostState(ModelState):
  """Use ModelState's own input packing, desire-edge extraction, warp, queue swaps and parser."""

  def __init__(self, model_path: str | Path, warp_path: str | Path):
    self.model_device = 'CPU'
    self.chestnut = False
    self.checkpoint = CHECKPOINT
    self.parallax_row = None
    self.parallax_runner = ParallaxRunner()
    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN,dtype=np.float32)
    self.vision_input_names = ('img','big_img')
    self.frame_copy_size = FRAME_SIZE
    self.engine = Replay(model_path).engine
    self.output_slices = {name: slice(*bounds) for name, bounds in SLICES.items()}
    self.input_shapes = {q.name:(tuple(q.shape),np.dtype(DTYPE[q.type])) for q in self.engine.get_inputs()}
    self.output_names = [q.name for q in self.engine.get_outputs()]
    self.state_pairs = {key:'next_'+key for key in self.input_shapes if 'next_'+key in self.output_names}
    self.outputs = {q.name:Tensor(np.zeros(q.shape,dtype=DTYPE[q.type]),device='CPU').realize() for q in self.engine.get_outputs()}
    self.pack_inputs()
    with Path(warp_path).open('rb') as stream:
      warp = pickle.load(stream)
    if tuple(warp['input_specs']['input_frame'][0])!=(2,FRAME_SIZE) or warp['input_specs']['input_frame'][2]!='CPU':
      raise ValueError('Expected the 1344 by 760 CPU driving warp')
    self.run_warp = warp['run']
    self.run_warp.captured._linear = lower_and_compile(self.run_warp.captured._linear)
    self.parser = Parser()

  def run_model(self, output_buffers, **inputs):
    arrays = self.engine.run(self.output_names,{key:value.numpy() for key,value in inputs.items()})
    for key,array in zip(self.output_names,arrays,strict=True):
      output_buffers[key] = Tensor(array,device='CPU').realize()
    row = arrays[self.output_names.index('outputs')]
    if row.shape!=(1,WIDTH) or not np.isfinite(row).all():
      raise ValueError('Invalid synthetic replay output')

  def copy_outputs(self):
    return self.outputs['outputs']


def make_state(model_path: str | Path, warp_path: str | Path) -> HostState:
  return HostState(model_path,warp_path)


def run_packed(state: HostState, packed, pulse, action, traffic):
  camera = nv12_pair(packed)
  eye = np.eye(3,dtype=np.float32)
  inputs = {'desire_pulse':np.array(pulse,dtype=np.float32,copy=True), 'action_t':action, 'traffic_convention':traffic}
  result = state.run(dict(zip(state.vision_input_names,camera,strict=True)),dict.fromkeys(state.vision_input_names,eye),inputs)
  np.testing.assert_array_equal(state.input_queues['new_img'].numpy(),packed)
  return result
