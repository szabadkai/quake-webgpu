# Quake 1 — WebGPU RTX-Lite

**Live Demo:** https://szabadkai.github.io/quake-webgpu/

An unofficial browser port of **Quake (1996)** pairing id Software's authentic GPLv2 `WinQuake` C engine (compiled to WebAssembly via Emscripten) with a custom **TypeScript + WGSL WebGPU compute ray-tracing renderer**.

> **Game Data Notice:** No Quake `.pak` files are included in this repository or hosted build. You must supply your own legitimately owned `pak0.pak` (and optionally `pak1.pak` for full registered episodes). Drag and drop them onto the page—files are stored locally in your browser's IndexedDB and never leave your device.

## Highlights

- **Authentic Quake 1 WASM Core:** Full single-player game logic, QuakeC VM, BSP physics, sound effects (`Web Audio` 22 kHz stereo), console, menus, and status bar.
- **4 Live Render Modes (`Alt+1..4`):**
  - **RTX-Lite:** Deferred PBR G-buffer + half-res WebGPU compute BVH ray-traced soft shadows, 1-bounce GI, glossy reflections, full-res GGX specular, volumetric fires, and HDR bloom.
  - **PBR + RT:** Classic lightmap lighting augmented with PBR materials, real-time RT shadows, and reflections.
  - **Classic:** Authentic 1996 Quake lightmap look with crisp pixel art.
  - **Split:** Interactive draggable split-screen comparing Classic 1996 vs WebGPU RTX-Lite side by side.
- **Zero-Buzz Temporal + Spatial Denoising:** Deterministic top-2 shadowed lights with R2/IGN quasi-random sampling, SVGF-style history accumulation, 3-pass edge-aware À-Trous spatial filtering, bilateral upsampling, and 3-level wrapped Toksvig mipmaps.
- **Modernized Effects & Smooth Motion:** Procedural domain-warped volumetric torch/brazier flames with rising embers, Quake `.spr` explosion sprites, premultiplied-alpha sparks & smoke, Quakespasm-style 120–144 Hz monster transform/pose interpolation, Hor+ widescreen FOV, high-DPI crosshair, hideable overlay (`Alt+H`), and a minimal FPS counter.

## Requirements

- A browser with **WebGPU** enabled (Chrome / Edge 113+, Safari 26+, or Firefox Nightly).
- Your own Quake 1 `pak0.pak` (and optional `pak1.pak`).

## Controls

| Input | Action |
| --- | --- |
| Click Viewport | Capture mouse (Pointer Lock) & play |
| `W A S D` / `Space` / `Click` | Move, jump, shoot |
| `1–8` / Mouse Wheel | Switch weapons |
| `Alt+1` .. `Alt+4` | Switch render mode (RTX-Lite / PBR+RT / Classic / Split) |
| `Alt+H` | Hide / show web overlay |
| `` ` `` (Backtick) | Quake developer console |
| `ESC` | Unlock mouse / Quake menu |

## Local Development

```bash
npm install
npm run dev
```

Open `http://127.0.0.1:5173/` and drag-and-drop your `pak0.pak` (and `pak1.pak`) onto the loader—or place them in `public/id1/` for automatic local loading (ignored by git).

### Production Build

```bash
npm run build
```

Deploy the `dist/` directory to any static host (GitHub Pages, Cloudflare Pages, Vercel, Netlify). Relative asset paths (`base: './'`) work on both root domains and subpaths.

### Rebuilding the WASM Engine Core (Optional)

Pre-built `public/quake.mjs` and `public/quake.wasm` are already included. If you modify the C engine under `engine/src/` or `engine/upstream/WinQuake/`, rebuild them with [Emscripten](https://emscripten.org/):

```bash
npm run build:wasm
```

## License & Legal

This project is licensed under the **GNU General Public License v2.0** (see [LICENSE](./LICENSE)), matching the upstream `id-Software/Quake` source code.

Quake is a registered trademark of id Software LLC / ZeniMax Media Inc. This is an independent, unofficial fan project and is not affiliated with or endorsed by id Software, ZeniMax, or Microsoft.
