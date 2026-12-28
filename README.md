# GSD HD Texture Pack

HD stage replacement textures and companion material maps for **Mobile Suit Gundam SEED Destiny: Federation vs. Z.A.F.T. II** (`gundzaft2` / `gundzaft2p` / `gundzaft2pf`) running on the **Play!** Vulkan renderer.

## Coverage (v0.1.0 — All 11 VS Stages, 157 textures)
99 HD stage textures (up to 2K for primary ground/terrain sheets) + 58 companion `_nrm.png` material maps across every VS stage:

| Stage | Albedos | `_nrm` Maps | Highlights |
| --- | :---: | :---: | --- |
| **Armory One (City)** | 14 | 9 | 2K roads, intersections, tarmac, skyscrapers, landmark tower, viaduct, stadium, skybox |
| **Off the Coast of Orb** | 4 | 1 | 2K seabed rock & sand, ship hulls & waves, warship backdrop, ocean skybox |
| **Indian Ocean Frontline Base** | 7 | 4 | 2K base tarmac & roads, grassy hills, hangars, palm trees, sunset skybox |
| **Gulnahan Desert Canyon** | 11 | 7 | Canyon cliffs & slopes, desert floor, fortress walls, industrial pipes, desert sky |
| **Dardanelles Strait** | 9 | 3 | 2K rocky coast terrain, grassy cliffs, rusty fortress steel, warships, coastal sky |
| **Off Crete** | 8 | 5 | Submerged base deck, underwater ruins & dock walls, seabed rock, sun rays |
| **Berlin** | 10 | 6 | 2K snowy plaza & ruins, European facades, winter skyscrapers, snowy roads & trees |
| **Eastern Europe Snowfield** | 9 | 6 | 2K mountain range sheet, snow drifts & ridges, cliff faces, snowy pines, winter sky |
| **Heaven's Base** | 7 | 5 | 2K snow-dusted compound tarmac, bunker walls, Arctic peaks, storm sky |
| **Orb National Defense HQ** | 10 | 5 | 2K aerial island & concrete plaza, HQ main facade, bunker gate, lawns & trees |
| **Inside Requiem** | 10 | 7 | Armored ring decks, reactor pipes, station bulkheads, glowing energy emitters & hex barrier |

## Installation

### Automatic (Recommended)
Open **GSD Lobby**, click **HD Pack**, and click **Download**. The lobby client downloads the latest release archive from GitHub, verifies SHA-256 integrity, extracts the textures into Play!'s `textures/replacements/` directory, and enables **HD Textures** automatically.

### Manual
1. Download the latest `gsd-hd-pack-v*.zip` from [Releases](https://github.com/cmlchung/gsd-hd-pack/releases).
2. Extract its contents into:
   - **Windows:** `Documents\Play Data Files\textures\replacements\`
   - **Android:** `<App Data>/textures/replacements/`
3. Enable **Options -> HD Textures** in Play! (Vulkan renderer).

## Material Map Convention (`_nrm.png`)
Companion material maps are automatically paired by matching the 16-hex-character texture hash prefix (`<hash>_nrm.png` or `<hash>_<label>_nrm.png`):
- **R / G:** Tangent-space normal `(Nx, Ny)` for directional bevel relief
- **B:** Specular / glass reflection mask (`0` = matte grass/concrete, `1` = reflective glass/metal)
- **A:** Micro-cavity ambient occlusion (`0..1`)

## Tools
- `tools/upscale_esrgan.py` — Local GPU 4x upscaler using Real-ESRGAN weights (`RealESRGAN_x4plus.pth` / `RealESRGAN_x4plus_anime_6B.pth` placed in `tools/weights/`), with alpha-edge RGB dilation to prevent dark halos.
- `tools/gen_materials.py` — Generates companion `_nrm.png` material maps (normal, specular mask, cavity AO) for opaque 3D terrain and architecture.
- `tools/build_release.py` — Packages `manifest.json` and `textures/` into `dist/gsd-hd-pack-v<version>.zip` (downscaling `>= 1024px` `_nrm.png` maps by 2x for compact downloads, embedding `pack_info.json`, and printing the SHA-256 digest).

```bash
python tools/build_release.py
```
