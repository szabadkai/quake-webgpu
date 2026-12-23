<div align="center">

# QUAKE WEBGPU

**1996 Quake (`WinQuake` → WebAssembly) with a custom WebGPU compute ray-tracing renderer.**

[![Play Live](https://img.shields.io/badge/PLAY_LIVE-szabadkai.github.io%2Fquake--webgpu-ff8c38?style=for-the-badge)](https://szabadkai.github.io/quake-webgpu/)
[![WebGPU](https://img.shields.io/badge/WebGPU-WGSL_Compute_RT-1b1720?style=for-the-badge)](https://gpuweb.github.io/gpuweb/)
[![License: GPL v2](https://img.shields.io/badge/License-GPLv2-1b1720?style=for-the-badge)](./LICENSE)

<br />

![Quake WebGPU RTX-Lite — Intro Hall at 120 FPS](docs/hero-start.jpg)

</div>

---

### Classic 1996 vs. WebGPU RTX-Lite

Drag the live split-screen divider (`Alt+4`) anywhere in real time—or switch between **RTX-Lite**, **PBR + RT**, **Classic**, and **Split** (`Alt+1`–`Alt+4`).

![Live Split-Screen Comparison — Classic 1996 vs WebGPU RTX-Lite](docs/split-e1m1.jpg)

<table>
  <tr>
    <td><img src="docs/e1m2-rtx.jpg" alt="e1m2 Castle of the Damned — RTX-Lite at 120 FPS" /></td>
    <td><img src="docs/combat-grunt.jpg" alt="e1m1 Slipgate Complex — Close-Up Combat" /></td>
  </tr>
  <tr>
    <td align="center"><sub><b>e1m2 — Castle of the Damned</b> · Volumetric torches, sky bounce &amp; RT shadows</sub></td>
    <td align="center"><sub><b>e1m1 — Slipgate Complex</b> · Crisp pixel-art PBR &amp; smooth 144 Hz monster interpolation</sub></td>
  </tr>
</table>

---

### Play in Your Browser

1. Open **[szabadkai.github.io/quake-webgpu](https://szabadkai.github.io/quake-webgpu/)** in a WebGPU browser (Chrome/Edge 113+ or Safari 26+).
2. Drop your own `pak0.pak` (and optional `pak1.pak`) onto the page—files stay local in browser IndexedDB and are never uploaded.

**Controls:** `WASD` move · `Space` jump · `Mouse` look & shoot · `1–8` / wheel weapons · `Alt+1–4` render mode · `Alt+H` hide UI · `` ` `` console · `ESC` menu

---

### Under the Hood

- **WASM Engine Core (`engine/`):** Authentic `id-Software/Quake` (`WinQuake`) compiled via Emscripten (~322 KB `.wasm`) with zero-copy scene export, 22 kHz Web Audio stereo PCM, 144 Hz tick pacing, and Quakespasm-style per-entity origin, angle, and pose interpolation so 10 Hz `MOVETYPE_STEP` monsters glide smoothly.
- **WebGPU Compute RT Pipeline (`src/renderer/`):**
  - Full-HD deferred PBR G-buffer (`nearest` mag + 3-level wrapped Toksvig mipmaps to keep 64×64 textures razor-sharp without shimmer).
  - Binned SAH BVH built per map in TypeScript + half-res compute ray tracing (deterministic top-2 shadowed lights, R2/IGN sampling, firefly-clamped 1-bounce GI, glossy reflections).
  - SVGF temporal accumulation + 3-pass edge-aware À-Trous spatial denoiser + joint bilateral upsampling + full-res GGX specular.
  - Procedural domain-warped volumetric GPU fires with rising embers, Quake `.spr` explosion sprites, premultiplied-alpha sparks/smoke, and emitter-only HDR bloom.

---

### Local Build

```bash
npm install
npm run dev        # http://127.0.0.1:5173 (drop PAKs or put in public/id1/)
npm run build      # production bundle -> dist/
npm run build:wasm # optional: recompile engine/ with Emscripten
```

---

<sub>Licensed under <a href="./LICENSE">GPLv2</a> (matching upstream <code>id-Software/Quake</code>). No copyrighted game assets are included. Quake is a trademark of id Software / ZeniMax Media; this is an independent fan project.</sub>
