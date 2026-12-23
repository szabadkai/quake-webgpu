#ifndef WEBGPU_BRIDGE_H
#define WEBGPU_BRIDGE_H

#include <stdint.h>

// Surface flags exported to WebGPU
#define QSURF_SKY         (1u << 0)
#define QSURF_WATER       (1u << 1)
#define QSURF_LAVA        (1u << 2)
#define QSURF_SLIME       (1u << 3)
#define QSURF_TELEPORT    (1u << 4)
#define QSURF_TURB        (1u << 5)
#define QSURF_EMISSIVE    (1u << 6)
#define QSURF_NOLIGHTMAP  (1u << 7)

// Alias instance flags
#define QALIAS_FULLBRIGHT  (1u << 0)
#define QALIAS_VIEWMODEL   (1u << 1)
#define QALIAS_DOUBLE_EYES (1u << 2)

// 64 bytes (16 floats / u32s) — directly uploadable as WebGPU vertex buffer!
typedef struct {
    float    pos[3];
    uint32_t tex_id;
    float    normal[3];
    uint32_t surf_flags;
    float    tangent[3];
    uint32_t styles_packed; // s0 | (s1<<8) | (s2<<16) | (s3<<24)
    float    uv[2];
    float    lm_uv[2];
} QWorldVertex;

// 16 bytes
typedef struct {
    uint32_t first_vert;
    uint32_t vert_count;
    uint32_t first_tri;
    uint32_t tri_count;
} QSubmodelRange;

// 40 bytes
typedef struct {
    char     name[16];
    uint32_t width;
    uint32_t height;
    uint32_t pixel_ptr; // byte* in WASM memory
    int32_t  anim_next;
    int32_t  alt_anim;
    uint32_t flags;
} QTextureInfo;

// 36 bytes
typedef struct {
    uint32_t submodel_id;
    float    origin[3];
    float    angles[3];
    uint32_t frame;
    uint32_t effects;
} QBrushInstance;

// 52 bytes
typedef struct {
    uint32_t model_id;
    uint32_t frame0;
    uint32_t frame1;
    float    lerp;
    float    origin[3];
    float    angles[3];
    uint32_t skin_id;
    float    ambient_light;
    uint32_t effects;
    uint32_t flags;
} QAliasInstance;

// 104 bytes
typedef struct {
    char     name[64];
    uint32_t num_verts;    // expanded vertices (with seam duplicates)
    uint32_t num_tris;
    uint32_t num_poses;
    uint32_t num_skins;
    uint32_t skin_width;
    uint32_t skin_height;
    uint32_t indices_ptr;  // uint32_t[num_tris * 3]
    uint32_t uvs_ptr;      // float[num_verts * 2]
    uint32_t poses_ptr;    // float[num_poses * num_verts * 6] (pos3 + norm3)
    uint32_t skins_ptr;    // uint8_t[num_skins * skin_width * skin_height]
} QAliasModelInfo;

// 44 bytes
typedef struct {
    float    origin[3];
    float    up;
    float    down;
    float    left;
    float    right;
    uint32_t width;
    uint32_t height;
    uint32_t pixel_ptr;
    uint32_t sprite_type;
} QSpriteInstance;

// 32 bytes
typedef struct {
    float origin[3];
    float radius;
    float color[3];
    float intensity;
} QDLight;

// 16 bytes
typedef struct {
    float    pos[3];
    uint32_t color_idx;
} QParticle;

// Map-level static export descriptor (updated on R_NewMap or brush growth)
typedef struct {
    uint32_t map_gen;
    uint32_t brush_gen;
    uint32_t num_world_verts;
    uint32_t world_verts_ptr;
    uint32_t num_submodels;
    uint32_t submodels_ptr;
    uint32_t num_textures;
    uint32_t textures_ptr;
    uint32_t lm_width;
    uint32_t lm_height;
    uint32_t lm_rgba_ptr;
    uint32_t entities_ptr;
    uint32_t entities_len;
    uint32_t palette_rgba_ptr; // 256 * 4 RGBA bytes
    uint32_t num_alias_models;
    uint32_t alias_models_ptr;
    char     map_name[64];
} QMapExport;

// Per-frame state exported every frame
typedef struct {
    float    vieworg[3];
    float    viewangles[3];
    float    vpn[3];
    float    vright[3];
    float    vup[3];
    float    fov_x;
    float    fov_y;
    float    cl_time;
    float    frametime;
    float    realtime;
    uint32_t map_gen;
    uint32_t brush_gen;
    uint32_t alias_gen;
    uint32_t frame_index;
    uint32_t overlay_width;
    uint32_t overlay_height;
    uint32_t overlay_rgba_ptr;
    float    cshift[4];
    uint32_t in_water;
    uint32_t key_dest;
    uint32_t cls_state;
    uint32_t cl_intermission;
    uint32_t view_rendered;
    uint32_t num_brush_instances;
    uint32_t brush_instances_ptr;
    uint32_t num_alias_instances;
    uint32_t alias_instances_ptr;
    uint32_t num_sprite_instances;
    uint32_t sprite_instances_ptr;
    uint32_t num_dlights;
    uint32_t dlights_ptr;
    uint32_t num_particles;
    uint32_t particles_ptr;
    uint32_t has_viewmodel;
    QAliasInstance viewmodel;
    float    lightstyles[64];
} QFrameExport;

// Internal C helpers shared across our WASM platform files
void WGPU_OverlayBeginFrame(void);
void WGPU_OverlayEndFrame(void);
uint32_t WGPU_GetOverlayWidth(void);
uint32_t WGPU_GetOverlayHeight(void);
uint8_t *WGPU_GetOverlayRGBA(void);
uint8_t *WGPU_GetPaletteRGBA(void);
void WGPU_SetCShift(float r, float g, float b, float a);
void WGPU_MouseAccumulate(float dx, float dy);
void WGPU_ResizeOverlay(int w, int h);

#endif
