import numpy as np
import platform
from pathlib import Path

from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.constants import Semantics
from metadrive.engine.asset_loader import AssetLoader
from panda3d.core import Texture, GraphicsOutput, Shader, NodePath


def configure_skybox(engine):
  # MetaDrive's macOS skybox uses GLSL 1.20, which cannot render correctly
  # in the OpenGL core context used by its RGB cameras. Use its GLSL 1.50 shaders.
  if platform.system() == "Darwin" and engine.sky_box is not None:
    shader = Shader.load(Shader.SL_GLSL, AssetLoader.file_path("../shaders", "skybox.vert.glsl"),
                         AssetLoader.file_path("../shaders", "skybox.frag.glsl"))
    engine.sky_box.origin.setShader(shader, 1)


class CopyRamRGBCamera(RGBCamera):
  """Camera which copies its content into RAM during the render process, for faster image grabbing."""
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.cpu_texture = Texture()
    self.buffer.addRenderTexture(self.cpu_texture, GraphicsOutput.RTMCopyRam)

  def _setup_effect(self):
    super()._setup_effect()
    # The minimal MetaDrive distribution ships a sample terrain shader that
    # ignores the semantic map. Render the road, markings and grass explicitly.
    shader = Shader.load(Shader.SL_GLSL, AssetLoader.file_path("../shaders", "terrain.vert.glsl"),
                         str(Path(__file__).with_name("terrain.frag.glsl")))
    state = NodePath("sim-terrain-state")
    state.setShader(shader)
    self.get_cam().node().setTagState(Semantics.TERRAIN.label, state.getState())

  def get_rgb_array_cpu(self):
    origin_img = self.cpu_texture
    img = np.frombuffer(origin_img.getRamImageAs("RGB").getData(), dtype=np.uint8)
    img = img.reshape((origin_img.getYSize(), origin_img.getXSize(), 3))
    img = img[::-1]  # Flip on vertical axis
    return img


class RGBCameraWide(CopyRamRGBCamera):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    lens = self.get_lens()
    lens.setFov(120)
    lens.setNear(0.1)


class RGBCameraRoad(CopyRamRGBCamera):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    lens = self.get_lens()
    lens.setFov(40)
    lens.setNear(0.1)
