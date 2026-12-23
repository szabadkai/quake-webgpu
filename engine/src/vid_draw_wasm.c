#include <stdlib.h>
#include <string.h>
#include "quakedef.h"
#include "webgpu_bridge.h"

// Global video symbols expected by Quake core
unsigned short d_8to16table[256];
unsigned       d_8to24table[256];

// 2D RGBA overlay framebuffer (cleared to transparent each frame)
#define MAX_OVERLAY_W 960
#define MAX_OVERLAY_H 540

static uint32_t g_overlay_w = 480;
static uint32_t g_overlay_h = 270;
static uint8_t  g_overlay_rgba[MAX_OVERLAY_W * MAX_OVERLAY_H * 4];
static uint8_t  g_dummy_vidbuf[MAX_OVERLAY_W * MAX_OVERLAY_H];
static uint8_t  g_palette_rgba[256 * 4];
static uint8_t  g_cur_palette_rgba[256 * 4];
static qboolean g_palette_loaded = false;

byte   *draw_chars = NULL;
qpic_t *draw_disc = NULL;
qpic_t *draw_backtile = NULL;

typedef struct cachepic_s {
    char         name[MAX_QPATH];
    cache_user_t cache;
} cachepic_t;

#define MAX_CACHED_PICS 128
static cachepic_t menu_cachepics[MAX_CACHED_PICS];
static int        menu_numcachepics = 0;

void WGPU_ResizeOverlay(int w, int h) {
    if (w < 320) w = 320;
    if (h < 200) h = 200;
    if (w > MAX_OVERLAY_W) w = MAX_OVERLAY_W;
    if (h > MAX_OVERLAY_H) h = MAX_OVERLAY_H;
    g_overlay_w = (uint32_t)w;
    g_overlay_h = (uint32_t)h;
}

uint32_t WGPU_GetOverlayWidth(void) { return g_overlay_w; }
uint32_t WGPU_GetOverlayHeight(void) { return g_overlay_h; }
uint8_t *WGPU_GetOverlayRGBA(void) { return g_overlay_rgba; }
uint8_t *WGPU_GetPaletteRGBA(void) { return g_palette_rgba; }

void WGPU_OverlayBeginFrame(void) {
    memset(g_overlay_rgba, 0, g_overlay_w * g_overlay_h * 4);
    // Force status bar to redraw every frame since we clear the transparent overlay
    Sbar_Changed();
}

void WGPU_OverlayEndFrame(void) {
}

static inline void put_pixel_idx(int x, int y, uint8_t idx, uint8_t alpha) {
    if ((unsigned)x >= g_overlay_w || (unsigned)y >= g_overlay_h)
        return;
    uint8_t *dst = &g_overlay_rgba[((uint32_t)y * g_overlay_w + (uint32_t)x) * 4];
    const uint8_t *pal = &g_palette_rgba[idx * 4];
    dst[0] = pal[0];
    dst[1] = pal[1];
    dst[2] = pal[2];
    dst[3] = alpha;
}

// ============================================================================
// VID Interface
// ============================================================================

void VID_SetPalette(unsigned char *palette) {
    for (int i = 0; i < 256; i++) {
        uint8_t r = palette[i * 3 + 0];
        uint8_t g = palette[i * 3 + 1];
        uint8_t b = palette[i * 3 + 2];
        g_cur_palette_rgba[i * 4 + 0] = r;
        g_cur_palette_rgba[i * 4 + 1] = g;
        g_cur_palette_rgba[i * 4 + 2] = b;
        g_cur_palette_rgba[i * 4 + 3] = (i == 255) ? 0 : 255;

        if (!g_palette_loaded) {
            g_palette_rgba[i * 4 + 0] = r;
            g_palette_rgba[i * 4 + 1] = g;
            g_palette_rgba[i * 4 + 2] = b;
            g_palette_rgba[i * 4 + 3] = (i == 255) ? 0 : 255;
        }

        d_8to24table[i] = ((unsigned)r) | ((unsigned)g << 8) | ((unsigned)b << 16) | (255u << 24);
        d_8to16table[i] = (unsigned short)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
    }
    g_palette_loaded = true;
}

void VID_ShiftPalette(unsigned char *palette) {
    // Capture screen cshifts cleanly for the WebGPU post-processing pass
    // instead of baking them into the 2D HUD palette.
    float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
    for (int i = 0; i < NUM_CSHIFTS; i++) {
        float a2 = cl.cshifts[i].percent / 255.0f;
        if (a2 <= 0.0f) continue;
        a2 *= 0.5f;
        if (a2 > 0.7f) a2 = 0.7f;
        float r2 = cl.cshifts[i].destcolor[0] / 255.0f;
        float g2 = cl.cshifts[i].destcolor[1] / 255.0f;
        float b2 = cl.cshifts[i].destcolor[2] / 255.0f;
        float new_a = a + a2 * (1.0f - a);
        if (new_a > 0.0001f) {
            r = (r * a + r2 * a2 * (1.0f - a)) / new_a;
            g = (g * a + g2 * a2 * (1.0f - a)) / new_a;
            b = (b * a + b2 * a2 * (1.0f - a)) / new_a;
            a = new_a;
        }
    }
    WGPU_SetCShift(r, g, b, a);
    (void)palette;
}

void VID_Init(unsigned char *palette) {
    g_palette_loaded = false;
    VID_SetPalette(palette);

    vid.width = g_overlay_w;
    vid.height = g_overlay_h;
    vid.conwidth = g_overlay_w;
    vid.conheight = g_overlay_h;
    vid.rowbytes = g_overlay_w;
    vid.conrowbytes = g_overlay_w;
    vid.maxwarpwidth = WARP_WIDTH;
    vid.maxwarpheight = WARP_HEIGHT;
    vid.aspect = ((float)g_overlay_h / (float)g_overlay_w) * (320.0f / 240.0f);
    vid.numpages = 1;
    vid.colormap = host_colormap;
    vid.fullbright = 256 - LittleLong(*((int *)vid.colormap + 2048));
    vid.buffer = g_dummy_vidbuf;
    vid.conbuffer = g_dummy_vidbuf;
    vid.direct = NULL;
    vid.recalc_refdef = 1;
}

void VID_Shutdown(void) {
}

void VID_Update(vrect_t *rects) {
    (void)rects;
}

int VID_SetMode(int modenum, unsigned char *palette) {
    (void)modenum;
    VID_SetPalette(palette);
    return 1;
}

void VID_HandlePause(qboolean pause) {
    (void)pause;
}

// ============================================================================
// Draw Interface (Crisp RGBA 2D Overlay for HUD, Console, Menus)
// ============================================================================

qpic_t *Draw_PicFromWad(char *name) {
    return W_GetLumpName(name);
}

qpic_t *Draw_CachePic(char *path) {
    cachepic_t *pic;
    int i;
    for (pic = menu_cachepics, i = 0; i < menu_numcachepics; pic++, i++) {
        if (!strcmp(path, pic->name))
            break;
    }
    if (i == menu_numcachepics) {
        if (menu_numcachepics == MAX_CACHED_PICS)
            Sys_Error("menu_numcachepics == MAX_CACHED_PICS");
        menu_numcachepics++;
        strcpy(pic->name, path);
    }
    qpic_t *dat = (qpic_t *)Cache_Check(&pic->cache);
    if (dat)
        return dat;

    COM_LoadCacheFile(path, &pic->cache);
    dat = (qpic_t *)pic->cache.data;
    if (!dat)
        Sys_Error("Draw_CachePic: failed to load %s", path);
    SwapPic(dat);
    return dat;
}

void Draw_Init(void) {
    draw_chars = W_GetLumpName("conchars");
    draw_disc = W_GetLumpName("disc");
    draw_backtile = W_GetLumpName("backtile");
}

void Draw_Character(int x, int y, int num) {
    if (!draw_chars) return;
    num &= 255;
    if (num == 32) return; // space
    if (y <= -8 || y >= (int)g_overlay_h) return;
    if (x <= -8 || x >= (int)g_overlay_w) return;

    int row = num >> 4;
    int col = num & 15;
    const byte *src = draw_chars + (row << 10) + (col << 3);

    for (int py = 0; py < 8; py++) {
        int dy = y + py;
        if (dy < 0 || dy >= (int)g_overlay_h) {
            src += 128;
            continue;
        }
        for (int px = 0; px < 8; px++) {
            uint8_t c = src[px];
            if (c != 0) {
                put_pixel_idx(x + px, dy, c, 255);
            }
        }
        src += 128;
    }
}

void Draw_String(int x, int y, char *str) {
    while (*str) {
        Draw_Character(x, y, *str);
        str++;
        x += 8;
    }
}

void Draw_DebugChar(char num) {
    (void)num;
}

void Draw_Pic(int x, int y, qpic_t *pic) {
    if (!pic) return;
    const byte *src = pic->data;
    for (int py = 0; py < pic->height; py++) {
        int dy = y + py;
        if (dy >= 0 && dy < (int)g_overlay_h) {
            for (int px = 0; px < pic->width; px++) {
                uint8_t c = src[px];
                put_pixel_idx(x + px, dy, c, 255);
            }
        }
        src += pic->width;
    }
}

void Draw_TransPic(int x, int y, qpic_t *pic) {
    if (!pic) return;
    const byte *src = pic->data;
    for (int py = 0; py < pic->height; py++) {
        int dy = y + py;
        if (dy >= 0 && dy < (int)g_overlay_h) {
            for (int px = 0; px < pic->width; px++) {
                uint8_t c = src[px];
                if (c != TRANSPARENT_COLOR) {
                    put_pixel_idx(x + px, dy, c, 255);
                }
            }
        }
        src += pic->width;
    }
}

void Draw_TransPicTranslate(int x, int y, qpic_t *pic, byte *translation) {
    if (!pic) return;
    const byte *src = pic->data;
    for (int py = 0; py < pic->height; py++) {
        int dy = y + py;
        if (dy >= 0 && dy < (int)g_overlay_h) {
            for (int px = 0; px < pic->width; px++) {
                uint8_t c = src[px];
                if (c != TRANSPARENT_COLOR) {
                    put_pixel_idx(x + px, dy, translation ? translation[c] : c, 255);
                }
            }
        }
        src += pic->width;
    }
}

void Draw_ConsoleBackground(int lines) {
    if (lines <= 0) return;
    qpic_t *conback = Draw_CachePic("gfx/conback.lmp");
    int max_y = lines > (int)g_overlay_h ? (int)g_overlay_h : lines;
    // Semi-transparent console when pulled partway down, opaque when fullscreen
    uint8_t alpha = (lines >= (int)g_overlay_h) ? 245 : 210;

    if (conback && conback->width > 0 && conback->height > 0) {
        for (int y = 0; y < max_y; y++) {
            int sy = ((y + (int)g_overlay_h - lines) * conback->height) / (int)g_overlay_h;
            if (sy < 0) sy = 0;
            if (sy >= conback->height) sy = conback->height - 1;
            const byte *row = conback->data + sy * conback->width;
            for (int x = 0; x < (int)g_overlay_w; x++) {
                int sx = (x * conback->width) / (int)g_overlay_w;
                put_pixel_idx(x, y, row[sx], alpha);
            }
        }
    } else {
        for (int y = 0; y < max_y; y++) {
            for (int x = 0; x < (int)g_overlay_w; x++) {
                uint8_t *dst = &g_overlay_rgba[((uint32_t)y * g_overlay_w + (uint32_t)x) * 4];
                dst[0] = 18; dst[1] = 14; dst[2] = 12; dst[3] = alpha;
            }
        }
    }
}

void Draw_BeginDisc(void) {}
void Draw_EndDisc(void) {}

void Draw_TileClear(int x, int y, int w, int h) {
    // Keep margins transparent so the full-viewport WebGPU 3D scene shows behind the status bar!
    (void)x; (void)y; (void)w; (void)h;
}

void Draw_Fill(int x, int y, int w, int h, int c) {
    uint8_t idx = (uint8_t)(c & 255);
    for (int py = y; py < y + h; py++) {
        for (int px = x; px < x + w; px++) {
            put_pixel_idx(px, py, idx, 255);
        }
    }
}

void Draw_FadeScreen(void) {
    // Darken the overlay with a translucent vignette so the live WebGPU 3D world gleams behind menus
    for (uint32_t i = 0; i < g_overlay_w * g_overlay_h; i++) {
        uint8_t *dst = &g_overlay_rgba[i * 4];
        if (dst[3] == 0) {
            dst[0] = 8;
            dst[1] = 6;
            dst[2] = 6;
            dst[3] = 135;
        } else {
            dst[0] = (uint8_t)((dst[0] * 110) >> 8);
            dst[1] = (uint8_t)((dst[1] * 110) >> 8);
            dst[2] = (uint8_t)((dst[2] * 110) >> 8);
        }
    }
}
