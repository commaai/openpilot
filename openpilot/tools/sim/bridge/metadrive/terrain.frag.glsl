#version 150

in vec2 terrain_uv;
in vec3 vtx_pos;
out vec4 color;

uniform sampler2D attribute_tex;
uniform sampler2D road_tex;
uniform sampler2D grass_tex;
uniform sampler2D white_tex;
uniform sampler2D yellow_tex;
uniform sampler2D crosswalk_tex;
uniform float elevation_texture_ratio;

void main() {
  // MetaDrive stores the semantic map in the central portion of the terrain:
  // ground=0.0, yellow=0.1, road=0.2, white=0.3, crosswalk=0.4 + angle/1000.
  vec2 map_uv = (terrain_uv - 0.5) * elevation_texture_ratio + 0.5;
  float semantic = texture(attribute_tex, map_uv).r;
  vec2 surface_uv = vtx_pos.xy / 8.0;
  vec3 surface = texture(grass_tex, surface_uv).rgb;
  if (all(greaterThanEqual(map_uv, vec2(0.0))) && all(lessThanEqual(map_uv, vec2(1.0)))) {
    if (semantic > 0.05 && semantic < 0.15) {
      surface = texture(yellow_tex, surface_uv).rgb;
    } else if (semantic >= 0.15 && semantic < 0.25) {
      surface = texture(road_tex, surface_uv).rgb;
    } else if (semantic >= 0.25 && semantic < 0.35) {
      surface = texture(white_tex, surface_uv).rgb;
    } else if (semantic >= 0.35) {
      float angle = radians((semantic - 0.4) * 1000.0);
      mat2 rotation = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
      surface = texture(crosswalk_tex, rotation * surface_uv).rgb;
    }
  }
  color = vec4(surface, 1.0);
}
