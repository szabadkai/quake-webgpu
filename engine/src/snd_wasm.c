#include <stdlib.h>
#include <string.h>
#include <emscripten.h>
#include "quakedef.h"
#include "webgpu_bridge.h"

// Stereo 16-bit PCM ring buffer at 22050 Hz
#define SND_SPEED         22050
#define SND_CHANNELS      2
#define SND_SAMPLEBITS    16
#define SND_RING_FRAMES   8192                      // stereo frames
#define SND_RING_SAMPLES  (SND_RING_FRAMES * SND_CHANNELS) // mono samples
#define SND_RING_BYTES    (SND_RING_SAMPLES * (SND_SAMPLEBITS / 8))

static uint8_t  g_snd_buffer[SND_RING_BYTES];
static int      g_snd_inited = 0;
static double   g_snd_start_time = 0.0;
static uint32_t g_snd_read_frames = 0;

qboolean SNDDMA_Init(void) {
    memset(g_snd_buffer, 0, sizeof(g_snd_buffer));
    shm = &sn;
    shm->splitbuffer = 0;
    shm->samplebits = SND_SAMPLEBITS;
    shm->speed = SND_SPEED;
    shm->channels = SND_CHANNELS;
    shm->samples = SND_RING_SAMPLES; // mono samples in ring buffer
    shm->samplepos = 0;
    shm->submission_chunk = 1;
    shm->buffer = g_snd_buffer;
    shm->soundalive = true;
    shm->gamealive = true;

    g_snd_start_time = emscripten_get_now() * 0.001;
    g_snd_read_frames = 0;
    g_snd_inited = 1;
    return true;
}

int SNDDMA_GetDMAPos(void) {
    if (!g_snd_inited)
        return 0;
    double elapsed = (emscripten_get_now() * 0.001) - g_snd_start_time;
    if (elapsed < 0.0) elapsed = 0.0;
    uint64_t frames = (uint64_t)(elapsed * SND_SPEED);
    shm->samplepos = (int)((frames * SND_CHANNELS) % SND_RING_SAMPLES);
    return shm->samplepos;
}

void SNDDMA_Shutdown(void) {
    g_snd_inited = 0;
}

void SNDDMA_Submit(void) {
}

// ============================================================================
// Exported audio accessors for Web Audio JS pump
// ============================================================================

EMSCRIPTEN_KEEPALIVE
uint32_t q_snd_get_buffer_ptr(void) {
    return (uint32_t)(uintptr_t)g_snd_buffer;
}

EMSCRIPTEN_KEEPALIVE
uint32_t q_snd_get_ring_frames(void) {
    return SND_RING_FRAMES;
}

EMSCRIPTEN_KEEPALIVE
uint32_t q_snd_get_speed(void) {
    return SND_SPEED;
}

// Returns number of newly painted stereo frames available since last pull,
// and writes the starting ring frame index into *out_start (via return/getter).
static uint32_t g_last_chunk_start = 0;

extern int sound_started;

EMSCRIPTEN_KEEPALIVE
uint32_t q_snd_pull_frames(void) {
    if (!g_snd_inited || !sound_started)
        return 0;
    uint32_t painted = (uint32_t)paintedtime;
    if (g_snd_read_frames == 0 && painted > 0) {
        g_snd_read_frames = painted > 512 ? painted - 512 : 0;
    }
    int32_t diff = (int32_t)(painted - g_snd_read_frames);
    if (diff <= 0)
        return 0;
    if (diff > SND_RING_FRAMES / 2) {
        g_snd_read_frames = painted - (SND_RING_FRAMES / 4);
        diff = SND_RING_FRAMES / 4;
    }
    g_last_chunk_start = g_snd_read_frames % SND_RING_FRAMES;
    g_snd_read_frames = painted;
    return (uint32_t)diff;
}

EMSCRIPTEN_KEEPALIVE
uint32_t q_snd_get_chunk_start(void) {
    return g_last_chunk_start;
}
