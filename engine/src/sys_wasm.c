#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <emscripten.h>

#include "quakedef.h"
#include "webgpu_bridge.h"

qboolean isDedicated = false;

#define MAX_HANDLES 64
static FILE *sys_handles[MAX_HANDLES];
static double sys_start_time = 0.0;
static qboolean sys_initialized = false;

static int findhandle(void) {
    for (int i = 1; i < MAX_HANDLES; i++) {
        if (!sys_handles[i])
            return i;
    }
    Sys_Error("Sys_FileOpen: out of handles");
    return -1;
}

static int filelength(FILE *f) {
    long pos = ftell(f);
    fseek(f, 0, SEEK_END);
    long end = ftell(f);
    fseek(f, pos, SEEK_SET);
    return (int)end;
}

int Sys_FileOpenRead(char *path, int *hndl) {
    int i = findhandle();
    FILE *f = fopen(path, "rb");
    if (!f) {
        *hndl = -1;
        return -1;
    }
    sys_handles[i] = f;
    *hndl = i;
    return filelength(f);
}

int Sys_FileOpenWrite(char *path) {
    int i = findhandle();
    FILE *f = fopen(path, "wb");
    if (!f)
        Sys_Error("Error opening %s: %s", path, strerror(errno));
    sys_handles[i] = f;
    return i;
}

void Sys_FileClose(int handle) {
    if (handle > 0 && handle < MAX_HANDLES && sys_handles[handle]) {
        fclose(sys_handles[handle]);
        sys_handles[handle] = NULL;
    }
}

void Sys_FileSeek(int handle, int position) {
    if (handle > 0 && handle < MAX_HANDLES && sys_handles[handle]) {
        fseek(sys_handles[handle], position, SEEK_SET);
    }
}

int Sys_FileRead(int handle, void *dest, int count) {
    if (handle > 0 && handle < MAX_HANDLES && sys_handles[handle]) {
        return (int)fread(dest, 1, count, sys_handles[handle]);
    }
    return 0;
}

int Sys_FileWrite(int handle, void *data, int count) {
    if (handle > 0 && handle < MAX_HANDLES && sys_handles[handle]) {
        return (int)fwrite(data, 1, count, sys_handles[handle]);
    }
    return 0;
}

int Sys_FileTime(char *path) {
    struct stat buf;
    if (stat(path, &buf) == -1)
        return -1;
    return (int)buf.st_mtime;
}

void Sys_mkdir(char *path) {
    mkdir(path, 0777);
}

void Sys_MakeCodeWriteable(unsigned long startaddr, unsigned long length) {
    (void)startaddr;
    (void)length;
}

void Sys_Error(char *error, ...) {
    va_list argptr;
    char text[1024];
    va_start(argptr, error);
    vsnprintf(text, sizeof(text), error, argptr);
    va_end(argptr);

    fprintf(stderr, "[Quake Sys_Error] %s\n", text);
    EM_ASM({
        if (Module && Module.onQuakeError) {
            Module.onQuakeError(UTF8ToString($0));
        }
    }, text);
    emscripten_force_exit(1);
}

void Sys_Printf(char *fmt, ...) {
    va_list argptr;
    char text[1024];
    va_start(argptr, fmt);
    vsnprintf(text, sizeof(text), fmt, argptr);
    va_end(argptr);

    EM_ASM({
        if (Module && Module.onQuakePrint) {
            Module.onQuakePrint(UTF8ToString($0));
        }
    }, text);
}

void Sys_Quit(void) {
    Host_Shutdown();
}

double Sys_FloatTime(void) {
    double now = emscripten_get_now() * 0.001;
    if (sys_start_time == 0.0)
        sys_start_time = now;
    return now - sys_start_time;
}

char *Sys_ConsoleInput(void) {
    return NULL;
}

void Sys_Sleep(void) {
}

void Sys_SendKeyEvents(void) {
}

void Sys_HighFPPrecision(void) {
}

void Sys_LowFPPrecision(void) {
}

// ============================================================================
// Exported JS Entry Points
// ============================================================================

static quakeparms_t g_parms;
static char *g_argv[] = { "quake-webgpu", "-basedir", "/" };

EMSCRIPTEN_KEEPALIVE
int q_init(int overlay_w, int overlay_h) {
    if (sys_initialized)
        return 1;

    WGPU_ResizeOverlay(overlay_w, overlay_h);

    g_parms.memsize = 32 * 1024 * 1024; // 32 MB hunk for full maps & mods
    g_parms.membase = malloc(g_parms.memsize);
    if (!g_parms.membase) {
        fprintf(stderr, "Failed to allocate Quake hunk\n");
        return 0;
    }
    memset(g_parms.membase, 0, g_parms.memsize);
    g_parms.basedir = "/";
    g_parms.cachedir = "";

    COM_InitArgv(3, g_argv);
    g_parms.argc = com_argc;
    g_parms.argv = com_argv;

    Host_Init(&g_parms);

    // Modern comfortable defaults (WASD + mouselook + slim HUD viewsize 110 + crosshair)
    Cbuf_AddText("viewsize 110\n");
    Cbuf_AddText("crosshair 1\n");
    Cbuf_AddText("fov 95\n");
    Cbuf_AddText("sensitivity 4\n");
    Cbuf_AddText("+mlook\n");
    Cbuf_AddText("bind w +forward\n");
    Cbuf_AddText("bind s +back\n");
    Cbuf_AddText("bind a +moveleft\n");
    Cbuf_AddText("bind d +moveright\n");
    Cbuf_AddText("bind SPACE +jump\n");
    Cbuf_AddText("bind MOUSE1 +attack\n");
    Cbuf_AddText("bind MOUSE2 +jump\n");
    Cbuf_AddText("bind e +use\n");
    Cbuf_AddText("bind MWHEELUP \"impulse 10\"\n");
    Cbuf_AddText("bind MWHEELDOWN \"impulse 12\"\n");
    Cbuf_AddText("sv_aim 1\n");
    Cbuf_AddText("cl_forwardspeed 400\n");
    Cbuf_AddText("cl_backspeed 400\n");
    Cbuf_AddText("cl_sidespeed 350\n");
    Cbuf_Execute();

    sys_initialized = true;
    return 1;
}

EMSCRIPTEN_KEEPALIVE
void q_frame(float dt) {
    if (!sys_initialized)
        return;
    if (dt < 0.0005f) dt = 0.0005f;
    if (dt > 0.08f) dt = 0.08f;

    Host_Frame(dt);
}

EMSCRIPTEN_KEEPALIVE
void q_key_event(int key, int down) {
    if (!sys_initialized)
        return;
    Key_Event(key, down ? true : false);
}

EMSCRIPTEN_KEEPALIVE
void q_mouse_move(float dx, float dy) {
    if (!sys_initialized)
        return;
    WGPU_MouseAccumulate(dx, dy);
}

EMSCRIPTEN_KEEPALIVE
void q_cmd(const char *cmd) {
    if (!sys_initialized || !cmd)
        return;
    Cbuf_AddText((char *)cmd);
    Cbuf_AddText("\n");
}

EMSCRIPTEN_KEEPALIVE
void q_resize(int overlay_w, int overlay_h) {
    WGPU_ResizeOverlay(overlay_w, overlay_h);
    if (sys_initialized) {
        vid.width = overlay_w;
        vid.height = overlay_h;
        vid.conwidth = overlay_w;
        vid.conheight = overlay_h;
        vid.rowbytes = overlay_w;
        vid.conrowbytes = overlay_w;
        vid.aspect = ((float)overlay_h / (float)overlay_w) * (320.0f / 240.0f);
        vid.recalc_refdef = 1;
        scr_fullupdate = 0;
        Sbar_Changed();
    }
}

EMSCRIPTEN_KEEPALIVE
int q_get_key_dest(void) {
    return (int)key_dest;
}
