# Earth Textures (`assets/textures/`)

All textures are **4096×2048 equirectangular** (`2:1`), seamlessly wrapped across longitude (`-180°` to `+180°`), aligned at prime-meridian offset `0`, generated deterministically by [generate_earth_textures.py](generate_earth_textures.py).

## Files

| File | Format | Colorspace | Description |
| --- | --- | --- | --- |
| `earth_albedo.png` | PNG RGB 8-bit | `sRGB` | Photorealistic Earth color map supersampled from 8K base imagery, graded for deep ocean bathymetry and crisp coastal/land contrast. |
| `earth_bump.png` | PNG Grayscale 16-bit (`I;16`) | `Non-Color` | Topographic elevation map flattened over oceans with subtle high-frequency ridge micro-relief. |
| `earth_roughness.png` | PNG Grayscale 8-bit (`L`) | `Non-Color` | Physically calibrated PBR roughness (oceans `0.16–0.23` for sharp solar glint, ice `0.48–0.54`, forests `0.76–0.84`, deserts `0.87–0.94`). |
| `earth_lights.png` | PNG RGB 8-bit | `sRGB` | Night-side warm amber/white urban clusters with blue ambient floor removed, masked strictly to land/coastal urban piers (pure black over open oceans). |
| `earth_clouds.png` | PNG Grayscale 8-bit (`L`) | `Non-Color` | Seamless wispy cloud density map (`0` = clear, `1` = dense storm core) for alpha/mix shading and cast cloud shadows. |
| `earth_altered_albedo.png` | PNG RGB 8-bit | `sRGB` | Post-cataclysm Earth: darkened slate oceans, coastal sediment plumes computed via wrapped Euclidean distance transform, flooded low-elevation plains from `elev_bump`, ochre/ash-stained continents, soot-streaked polar ice. |
| `earth_altered_clouds.png` | PNG Grayscale 8-bit (`L`) | `Non-Color` | Post-cataclysm cloud density featuring zonal atmospheric shear, ash/dust streak bands, and 5 massive logarithmic-spiral hyper-cyclones with clear storm eyes. |

## Provenance & Licensing

Base maps used by `generate_earth_textures.py`:
- **Day, Night, and Cloud maps (`8k_earth_daymap.jpg`, `8k_earth_nightmap.jpg`, `8k_earth_clouds.jpg`)**: Solar System Scope (`https://www.solarsystemscope.com/textures/`), licensed **CC Attribution 4.0 International**, derived from NASA Blue Marble / Black Marble / Visible Earth imagery.
- **Topography & Water mask (`elev_bump_4k.jpg`, `water_4k.png`)**: Derived from public-domain NASA Visible Earth / SRTM / GEBCO bathymetry datasets via `turban/webgl-earth`.
- **Altered maps, roughness, bump flattening, light extraction, and hyper-cyclone vortices**: 100% procedurally computed in `generate_earth_textures.py` using NumPy, SciPy, and Pillow.

## Reproducing

```bash
/opt/pyenv/shims/python3 assets/textures/generate_earth_textures.py --cleanup
```
