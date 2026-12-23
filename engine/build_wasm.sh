#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM="$ROOT/engine/upstream/WinQuake"
CUSTOM="$ROOT/engine/src"
OUT_DIR="$ROOT/public"

source "$HOME/emsdk/emsdk_env.sh" >/dev/null 2>&1

mkdir -p "$OUT_DIR"

UPSTREAM_SRCS=(
  "$UPSTREAM/chase.c"
  "$UPSTREAM/cl_demo.c"
  "$UPSTREAM/cl_input.c"
  "$UPSTREAM/cl_main.c"
  "$UPSTREAM/cl_parse.c"
  "$UPSTREAM/cl_tent.c"
  "$UPSTREAM/cmd.c"
  "$UPSTREAM/common.c"
  "$UPSTREAM/console.c"
  "$UPSTREAM/crc.c"
  "$UPSTREAM/cvar.c"
  "$UPSTREAM/host.c"
  "$UPSTREAM/host_cmd.c"
  "$UPSTREAM/keys.c"
  "$UPSTREAM/mathlib.c"
  "$UPSTREAM/menu.c"
  "$UPSTREAM/model.c"
  "$UPSTREAM/net_loop.c"
  "$UPSTREAM/net_main.c"
  "$UPSTREAM/net_none.c"
  "$UPSTREAM/net_vcr.c"
  "$UPSTREAM/nonintel.c"
  "$UPSTREAM/pr_cmds.c"
  "$UPSTREAM/pr_edict.c"
  "$UPSTREAM/pr_exec.c"
  "$UPSTREAM/r_efrag.c"
  "$UPSTREAM/r_light.c"
  "$UPSTREAM/r_part.c"
  "$UPSTREAM/sbar.c"
  "$UPSTREAM/screen.c"
  "$UPSTREAM/snd_dma.c"
  "$UPSTREAM/snd_mem.c"
  "$UPSTREAM/snd_mix.c"
  "$UPSTREAM/sv_main.c"
  "$UPSTREAM/sv_move.c"
  "$UPSTREAM/sv_phys.c"
  "$UPSTREAM/sv_user.c"
  "$UPSTREAM/view.c"
  "$UPSTREAM/wad.c"
  "$UPSTREAM/world.c"
  "$UPSTREAM/zone.c"
  "$UPSTREAM/cd_null.c"
)

CUSTOM_SRCS=(
  "$CUSTOM/sys_wasm.c"
  "$CUSTOM/in_wasm.c"
  "$CUSTOM/snd_wasm.c"
  "$CUSTOM/vid_draw_wasm.c"
  "$CUSTOM/r_webgpu_bridge.c"
)

echo "Compiling Quake 1 WASM core with emcc..."
emcc -O2 \
  -I"$UPSTREAM" \
  -I"$CUSTOM" \
  -Dstricmp=strcasecmp \
  -Wno-implicit-function-declaration \
  -Wno-deprecated-non-prototype \
  -Wno-pointer-sign \
  -Wno-incompatible-pointer-types \
  -Wno-return-type \
  -Wno-format \
  -Wno-parentheses \
  -Wno-dangling-else \
  -Wno-shift-op-parentheses \
  -Wno-bitwise-op-parentheses \
  -Wno-logical-op-parentheses \
  "${UPSTREAM_SRCS[@]}" \
  "${CUSTOM_SRCS[@]}" \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sEXPORT_NAME="createQuakeModule" \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=134217728 \
  -sSTACK_SIZE=2097152 \
  -sFORCE_FILESYSTEM=1 \
  -sEXPORTED_RUNTIME_METHODS='["FS","HEAPU8","HEAPU32","HEAP32","HEAPF32","HEAP16","ccall","cwrap","UTF8ToString"]' \
  -sEXPORTED_FUNCTIONS='["_q_init","_q_frame","_q_key_event","_q_mouse_move","_q_cmd","_q_resize","_q_get_key_dest","_q_get_map_export_ptr","_q_get_frame_export_ptr","_q_snd_get_buffer_ptr","_q_snd_get_ring_frames","_q_snd_get_speed","_q_snd_pull_frames","_q_snd_get_chunk_start"]' \
  -o "$OUT_DIR/quake.mjs"

echo "Built $OUT_DIR/quake.mjs and $OUT_DIR/quake.wasm"
ls -lh "$OUT_DIR/quake.mjs" "$OUT_DIR/quake.wasm"
