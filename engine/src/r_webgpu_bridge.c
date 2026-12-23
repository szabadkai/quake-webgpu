#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <emscripten.h>

#include "quakedef.h"
#include "r_local.h"
#include "webgpu_bridge.h"

// ============================================================================
// Globals required by WinQuake core (model.c, screen.c, view.c, r_part.c, r_light.c, r_efrag.c)
// ============================================================================

refdef_t     r_refdef;
vec3_t       r_origin, vpn, vright, vup;
vec3_t       modelorg, r_entorigin;
entity_t    *currententity;
entity_t     r_worldentity;
mleaf_t     *r_viewleaf, *r_oldviewleaf;
texture_t   *r_notexture_mip;

int          r_visframecount = 0;
int          r_framecount = 0;
int          reinit_surfcache = 0;
qboolean     r_cache_thrash = false;
int          r_pixbytes = 1;
qboolean     r_dowarp = false;
int          d_con_indirect = 0;
int          d_spanpixcount = 0;
float        r_aliasuvscale = 1.0f;
float        xscaleshrink = 1.0f;
float        yscaleshrink = 1.0f;
qboolean     r_drawpolys = false;
qboolean     r_drawculledpolys = false;
qboolean     r_worldpolysbacktofront = false;
qboolean     r_recursiveaffinetriangles = false;

affinetridesc_t r_affinetridesc;
spritedesc_t    r_spritedesc;
zpointdesc_t    r_zpointdesc;
polydesc_t      r_polydesc;

int          d_lightstylevalue[256];
int          c_surf = 0;
int          r_cnumsurfs = 0;

// CVars referenced by Quake core / menus / commands
cvar_t r_draworder    = {"r_draworder", "0"};
cvar_t r_speeds       = {"r_speeds", "0"};
cvar_t r_timegraph    = {"r_timegraph", "0"};
cvar_t r_graphheight  = {"r_graphheight", "10"};
cvar_t r_clearcolor   = {"r_clearcolor", "2"};
cvar_t r_waterwarp    = {"r_waterwarp", "1"};
cvar_t r_fullbright   = {"r_fullbright", "0"};
cvar_t r_drawentities = {"r_drawentities", "1"};
cvar_t r_drawviewmodel= {"r_drawviewmodel", "1"};
cvar_t r_aliasstats   = {"r_polymodelstats", "0"};
cvar_t r_dspeeds      = {"r_dspeeds", "0"};
cvar_t r_drawflat     = {"r_drawflat", "0"};
cvar_t r_ambient      = {"r_ambient", "0"};
cvar_t r_reportsurfout= {"r_reportsurfout", "0"};
cvar_t r_maxsurfs     = {"r_maxsurfs", "0"};
cvar_t r_numsurfs     = {"r_numsurfs", "0"};
cvar_t r_reportedgeout= {"r_reportedgeout", "0"};
cvar_t r_maxedges     = {"r_maxedges", "0"};
cvar_t r_numedges     = {"r_numedges", "0"};
cvar_t r_aliastransbase = {"r_aliastransbase", "200"};
cvar_t r_aliastransadj  = {"r_aliastransadj", "100"};

// Quake vertex normals table for alias models (162 normals)
#define NUMVERTEXNORMALS 162
float r_avertexnormals[NUMVERTEXNORMALS][3] = {
#include "anorms.h"
};

// Static fallback "notexture" mip
static byte g_notex_data[sizeof(texture_t) + 16*16 + 8*8 + 4*4 + 2*2];

// ============================================================================
// Export Buffers (Zero-copy shared with WebGPU TypeScript)
// ============================================================================

#define MAX_WORLD_VERTS      524288
#define MAX_SUBMODELS        512
#define MAX_BRIDGE_TEXTURES  1024
#define MAX_ALIAS_MODELS     256
#define MAX_BRUSH_INSTANCES  512
#define MAX_ALIAS_INSTANCES  512
#define MAX_SPRITE_INSTANCES 256
#define MAX_PARTICLES_EXPORT 4096
#define MAX_DLIGHTS_EXPORT   64

#define LM_ATLAS_W           2048
#define LM_ATLAS_H           2048

static QWorldVertex    *g_world_verts = NULL;
static uint32_t         g_num_world_verts = 0;

static QSubmodelRange   g_submodels[MAX_SUBMODELS];
static model_t         *g_submodel_ptrs[MAX_SUBMODELS];
static uint32_t         g_num_submodels = 0;

static QTextureInfo     g_textures[MAX_BRIDGE_TEXTURES];
static texture_t       *g_texture_ptrs[MAX_BRIDGE_TEXTURES];
static uint32_t         g_num_textures = 0;

static uint8_t         *g_lm_rgba = NULL;
static int              g_lm_allocated[LM_ATLAS_W];

static QAliasModelInfo  g_alias_models[MAX_ALIAS_MODELS];
static model_t         *g_alias_model_ptrs[MAX_ALIAS_MODELS];
static uint32_t         g_num_alias_models = 0;
static uint32_t         g_alias_gen = 0;

// Dynamic allocations owned by alias cache (freed on map change)
typedef struct {
    uint32_t *indices;
    float    *uvs;
    float    *poses;
    uint8_t  *skins;
} AliasAlloc;
static AliasAlloc       g_alias_allocs[MAX_ALIAS_MODELS];

static QBrushInstance   g_brush_instances[MAX_BRUSH_INSTANCES];
static uint32_t         g_num_brush_instances = 0;

static QAliasInstance   g_alias_instances[MAX_ALIAS_INSTANCES];
static uint32_t         g_num_alias_instances = 0;

static QSpriteInstance  g_sprite_instances[MAX_SPRITE_INSTANCES];
static uint32_t         g_num_sprite_instances = 0;

static QDLight          g_dlights[MAX_DLIGHTS_EXPORT];
static uint32_t         g_num_dlights = 0;

static QParticle        g_particles[MAX_PARTICLES_EXPORT];
static uint32_t         g_num_particles = 0;

static QMapExport       g_map_export;
static QFrameExport     g_frame_export;
static float            g_cshift[4] = {0, 0, 0, 0};

// Per-entity smooth pose + transform interpolation tracker (Quakespasm/FitzQuake R_LerpMove)
// Smoothly interpolates BOTH 10Hz vertex poses AND 10Hz MOVETYPE_STEP monster origins/angles
// (eliminates choppy/jumpy dog sprints, grunt walks, and snapping turns at 60-144 FPS!).
// 0..MAX_EDICTS-1 = cl_entities, MAX_EDICTS = cl.viewent, MAX_EDICTS+1.. = cl_static_entities
#define MAX_LERP_TRACKERS (MAX_EDICTS + MAX_STATIC_ENTITIES + 16)
typedef struct {
    const entity_t *ent;
    const model_t  *model;
    // Pose interpolation
    int             prev_pose;
    int             curr_pose;
    double          pose_time;
    float           pose_duration;
    // Transform interpolation (origin + shortest-arc angles)
    vec3_t          prev_origin;
    vec3_t          curr_origin;
    vec3_t          disp_origin;
    vec3_t          prev_angles;
    vec3_t          curr_angles;
    vec3_t          disp_angles;
    double          move_time;
    float           move_duration;
    double          last_seen_time;
} EntityLerpState;
static EntityLerpState g_lerp_states[MAX_LERP_TRACKERS];

void WGPU_SetCShift(float r, float g, float b, float a) {
    g_cshift[0] = r;
    g_cshift[1] = g;
    g_cshift[2] = b;
    g_cshift[3] = a;
}

// ============================================================================
// Helper: Classify Quake texture flags by name
// ============================================================================

static int starts_with_ci(const char *s, const char *prefix) {
    while (*prefix) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*prefix))
            return 0;
        s++; prefix++;
    }
    return 1;
}

static int contains_ci(const char *s, const char *sub) {
    size_t n = strlen(sub);
    if (!n) return 1;
    for (; *s; s++) {
        size_t i = 0;
        while (i < n && tolower((unsigned char)s[i]) == tolower((unsigned char)sub[i])) i++;
        if (i == n) return 1;
    }
    return 0;
}

static uint32_t classify_texture_flags(const char *name) {
    uint32_t flags = 0;
    if (!name || !name[0]) return 0;
    if (starts_with_ci(name, "sky")) {
        flags |= QSURF_SKY | QSURF_NOLIGHTMAP;
    } else if (name[0] == '*') {
        flags |= QSURF_TURB | QSURF_NOLIGHTMAP;
        if (contains_ci(name, "lava"))
            flags |= QSURF_LAVA | QSURF_EMISSIVE;
        else if (contains_ci(name, "slime"))
            flags |= QSURF_SLIME | QSURF_EMISSIVE;
        else if (contains_ci(name, "teleport"))
            flags |= QSURF_TELEPORT | QSURF_EMISSIVE;
        else
            flags |= QSURF_WATER;
    }
    if (contains_ci(name, "light") || contains_ci(name, "flame") ||
        starts_with_ci(name, "+a") || contains_ci(name, "slip") ||
        contains_ci(name, "exit") || contains_ci(name, "rune")) {
        flags |= QSURF_EMISSIVE;
    }
    return flags;
}

// ============================================================================
// Lightmap Atlas Allocator (Single 2048x2048 RGBA8 atlas for up to 4 styles)
// ============================================================================

static void lm_atlas_reset(void) {
    if (!g_lm_rgba) {
        g_lm_rgba = (uint8_t *)malloc(LM_ATLAS_W * LM_ATLAS_H * 4);
    }
    memset(g_lm_rgba, 0, LM_ATLAS_W * LM_ATLAS_H * 4);
    memset(g_lm_allocated, 0, sizeof(g_lm_allocated));
}

static int lm_atlas_alloc(int w, int h, int *out_x, int *out_y) {
    // Pad by 1 texel on all sides to avoid bilinear bleeding across charts
    int pw = w + 2;
    int ph = h + 2;
    int best = LM_ATLAS_H;
    int best_x = -1;

    for (int i = 0; i <= LM_ATLAS_W - pw; i++) {
        int best2 = 0;
        int j;
        for (j = 0; j < pw; j++) {
            if (g_lm_allocated[i + j] >= best)
                break;
            if (g_lm_allocated[i + j] > best2)
                best2 = g_lm_allocated[i + j];
        }
        if (j == pw) {
            best_x = i;
            best = best2;
        }
    }

    if (best_x < 0 || best + ph > LM_ATLAS_H)
        return 0;

    for (int i = 0; i < pw; i++)
        g_lm_allocated[best_x + i] = best + ph;

    *out_x = best_x + 1;
    *out_y = best + 1;
    return 1;
}

// ============================================================================
// Texture Registration for Brush Models
// ============================================================================

static int register_brush_texture(texture_t *tx) {
    if (!tx) tx = r_notexture_mip;
    for (uint32_t i = 0; i < g_num_textures; i++) {
        if (g_texture_ptrs[i] == tx)
            return (int)i;
    }
    if (g_num_textures >= MAX_BRIDGE_TEXTURES)
        return 0;

    uint32_t idx = g_num_textures++;
    g_texture_ptrs[idx] = tx;

    QTextureInfo *info = &g_textures[idx];
    memset(info, 0, sizeof(*info));
    strncpy(info->name, tx->name, 15);
    info->width = tx->width;
    info->height = tx->height;
    info->pixel_ptr = (uint32_t)(uintptr_t)((byte *)tx + tx->offsets[0]);
    info->anim_next = -1;
    info->alt_anim = -1;
    info->flags = classify_texture_flags(tx->name);
    return (int)idx;
}

static void resolve_texture_anim_links(void) {
    for (uint32_t i = 0; i < g_num_textures; i++) {
        texture_t *tx = g_texture_ptrs[i];
        if (!tx) continue;
        if (tx->anim_next && tx->anim_next != tx) {
            g_textures[i].anim_next = register_brush_texture(tx->anim_next);
        }
        if (tx->alternate_anims && tx->alternate_anims != tx) {
            g_textures[i].alt_anim = register_brush_texture(tx->alternate_anims);
        }
    }
}

// ============================================================================
// Brush Model Extraction (World BSP + *1..*N Submodels + b_*.bsp Pickups)
// ============================================================================

static int register_brush_model(model_t *mod) {
    if (!mod || mod->type != mod_brush)
        return -1;
    for (uint32_t i = 0; i < g_num_submodels; i++) {
        if (g_submodel_ptrs[i] == mod)
            return (int)i;
    }
    if (g_num_submodels >= MAX_SUBMODELS)
        return -1;

    if (!g_world_verts) {
        g_world_verts = (QWorldVertex *)malloc(MAX_WORLD_VERTS * sizeof(QWorldVertex));
    }

    // Register all textures referenced by this brush model (including anim chains)
    for (int t = 0; t < mod->numtextures; t++) {
        texture_t *tx = mod->textures[t];
        if (!tx) continue;
        register_brush_texture(tx);
        texture_t *cur = tx->anim_next;
        int guard = 0;
        while (cur && cur != tx && guard++ < 16) {
            register_brush_texture(cur);
            cur = cur->anim_next;
        }
        if (tx->alternate_anims) {
            register_brush_texture(tx->alternate_anims);
            cur = tx->alternate_anims->anim_next;
            guard = 0;
            while (cur && cur != tx->alternate_anims && guard++ < 16) {
                register_brush_texture(cur);
                cur = cur->anim_next;
            }
        }
    }
    resolve_texture_anim_links();

    uint32_t sub_idx = g_num_submodels++;
    g_submodel_ptrs[sub_idx] = mod;
    uint32_t start_vert = g_num_world_verts;

    int first_surf = mod->firstmodelsurface;
    int num_surfs  = mod->nummodelsurfaces;

    for (int s = 0; s < num_surfs; s++) {
        msurface_t *fa = &mod->surfaces[first_surf + s];
        if (!fa->texinfo || !fa->texinfo->texture)
            continue;
        if (fa->numedges < 3)
            continue;

        texture_t *tx = fa->texinfo->texture;
        int tex_id = register_brush_texture(tx);
        uint32_t sflags = g_textures[tex_id].flags;
        if (fa->flags & SURF_DRAWSKY)  sflags |= QSURF_SKY | QSURF_NOLIGHTMAP;
        if (fa->flags & SURF_DRAWTURB) sflags |= QSURF_TURB | QSURF_NOLIGHTMAP;

        // Outward plane normal
        vec3_t normal;
        if (fa->flags & SURF_PLANEBACK) {
            normal[0] = -fa->plane->normal[0];
            normal[1] = -fa->plane->normal[1];
            normal[2] = -fa->plane->normal[2];
        } else {
            VectorCopy(fa->plane->normal, normal);
        }
        VectorNormalize(normal);

        // Compute tangent from texinfo->vecs[0] orthogonalized against normal
        vec3_t tangent;
        float dot_tn = DotProduct(fa->texinfo->vecs[0], normal);
        tangent[0] = fa->texinfo->vecs[0][0] - normal[0] * dot_tn;
        tangent[1] = fa->texinfo->vecs[0][1] - normal[1] * dot_tn;
        tangent[2] = fa->texinfo->vecs[0][2] - normal[2] * dot_tn;
        float tlen = Length(tangent);
        if (tlen > 0.0001f) {
            tangent[0] /= tlen; tangent[1] /= tlen; tangent[2] /= tlen;
        } else {
            tangent[0] = 1.0f; tangent[1] = 0.0f; tangent[2] = 0.0f;
        }

        // Pack 4-channel lightmap (up to 4 lightstyles) into RGBA8 atlas
        int lm_x = 0, lm_y = 0;
        int has_lm = 0;
        uint32_t styles_packed = 0xFFFFFFFFu;

        if (!(sflags & QSURF_NOLIGHTMAP) && fa->samples && mod->lightdata) {
            int smax = (fa->extents[0] >> 4) + 1;
            int tmax = (fa->extents[1] >> 4) + 1;
            if (smax > 0 && tmax > 0 && smax <= 256 && tmax <= 256) {
                if (lm_atlas_alloc(smax, tmax, &lm_x, &lm_y)) {
                    has_lm = 1;
                    int surf_size = smax * tmax;
                    uint8_t st[4] = {255, 255, 255, 255};
                    for (int m = 0; m < MAXLIGHTMAPS && m < 4 && fa->styles[m] != 255; m++) {
                        st[m] = fa->styles[m];
                        const byte *src = fa->samples + m * surf_size;
                        for (int ty = 0; ty < tmax; ty++) {
                            for (int txp = 0; txp < smax; txp++) {
                                uint8_t val = src[ty * smax + txp];
                                int ax = lm_x + txp;
                                int ay = lm_y + ty;
                                g_lm_rgba[(ay * LM_ATLAS_W + ax) * 4 + m] = val;
                            }
                        }
                    }
                    // Extrude 1-texel border clamp so bilinear sampling never bleeds black
                    for (int txp = -1; txp <= smax; txp++) {
                        int sx = txp < 0 ? 0 : (txp >= smax ? smax - 1 : txp);
                        int ax = lm_x + txp;
                        // Top border
                        memcpy(&g_lm_rgba[((lm_y - 1) * LM_ATLAS_W + ax) * 4],
                               &g_lm_rgba[(lm_y * LM_ATLAS_W + lm_x + sx) * 4], 4);
                        // Bottom border
                        memcpy(&g_lm_rgba[((lm_y + tmax) * LM_ATLAS_W + ax) * 4],
                               &g_lm_rgba[((lm_y + tmax - 1) * LM_ATLAS_W + lm_x + sx) * 4], 4);
                    }
                    for (int ty = 0; ty < tmax; ty++) {
                        int ay = lm_y + ty;
                        memcpy(&g_lm_rgba[(ay * LM_ATLAS_W + lm_x - 1) * 4],
                               &g_lm_rgba[(ay * LM_ATLAS_W + lm_x) * 4], 4);
                        memcpy(&g_lm_rgba[(ay * LM_ATLAS_W + lm_x + smax) * 4],
                               &g_lm_rgba[(ay * LM_ATLAS_W + lm_x + smax - 1) * 4], 4);
                    }
                    styles_packed = (uint32_t)st[0] | ((uint32_t)st[1] << 8) |
                                    ((uint32_t)st[2] << 16) | ((uint32_t)st[3] << 24);
                }
            }
        }
        if (!has_lm) {
            sflags |= QSURF_NOLIGHTMAP;
        }

        // Gather polygon vertices
        int nverts = fa->numedges;
        if (nverts > 64) nverts = 64;
        QWorldVertex poly[64];

        float inv_tw = tx->width  ? (1.0f / (float)tx->width)  : 1.0f;
        float inv_th = tx->height ? (1.0f / (float)tx->height) : 1.0f;

        for (int i = 0; i < nverts; i++) {
            int lindex = mod->surfedges[fa->firstedge + i];
            float *vec;
            if (lindex > 0) {
                vec = mod->vertexes[mod->edges[lindex].v[0]].position;
            } else {
                vec = mod->vertexes[mod->edges[-lindex].v[1]].position;
            }

            float raw_s = DotProduct(vec, fa->texinfo->vecs[0]) + fa->texinfo->vecs[0][3];
            float raw_t = DotProduct(vec, fa->texinfo->vecs[1]) + fa->texinfo->vecs[1][3];

            QWorldVertex *v = &poly[i];
            v->pos[0] = vec[0];
            v->pos[1] = vec[1];
            v->pos[2] = vec[2];
            v->tex_id = (uint32_t)tex_id;
            v->normal[0] = normal[0];
            v->normal[1] = normal[1];
            v->normal[2] = normal[2];
            v->surf_flags = sflags;
            v->tangent[0] = tangent[0];
            v->tangent[1] = tangent[1];
            v->tangent[2] = tangent[2];
            v->styles_packed = styles_packed;
            v->uv[0] = raw_s * inv_tw;
            v->uv[1] = raw_t * inv_th;

            if (has_lm) {
                float ls = (raw_s - fa->texturemins[0] + (float)lm_x * 16.0f + 8.0f) / ((float)LM_ATLAS_W * 16.0f);
                float lt = (raw_t - fa->texturemins[1] + (float)lm_y * 16.0f + 8.0f) / ((float)LM_ATLAS_H * 16.0f);
                v->lm_uv[0] = ls;
                v->lm_uv[1] = lt;
            } else {
                v->lm_uv[0] = 0.0f;
                v->lm_uv[1] = 0.0f;
            }
        }

        // Fan-triangulate ensuring CCW winding relative to outward surface normal
        for (int i = 1; i < nverts - 1; i++) {
            if (g_num_world_verts + 3 > MAX_WORLD_VERTS)
                break;

            QWorldVertex v0 = poly[0];
            QWorldVertex v1 = poly[i];
            QWorldVertex v2 = poly[i + 1];

            vec3_t e1, e2, cr;
            VectorSubtract(v1.pos, v0.pos, e1);
            VectorSubtract(v2.pos, v0.pos, e2);
            CrossProduct(e1, e2, cr);
            if (DotProduct(cr, normal) < 0.0f) {
                QWorldVertex tmp = v1;
                v1 = v2;
                v2 = tmp;
            }

            g_world_verts[g_num_world_verts++] = v0;
            g_world_verts[g_num_world_verts++] = v1;
            g_world_verts[g_num_world_verts++] = v2;
        }
    }

    g_submodels[sub_idx].first_vert = start_vert;
    g_submodels[sub_idx].vert_count = g_num_world_verts - start_vert;
    g_submodels[sub_idx].first_tri  = start_vert / 3;
    g_submodels[sub_idx].tri_count  = (g_num_world_verts - start_vert) / 3;

    g_map_export.brush_gen++;
    g_map_export.num_world_verts = g_num_world_verts;
    g_map_export.world_verts_ptr = (uint32_t)(uintptr_t)g_world_verts;
    g_map_export.num_submodels   = g_num_submodels;
    g_map_export.submodels_ptr   = (uint32_t)(uintptr_t)g_submodels;
    g_map_export.num_textures    = g_num_textures;
    g_map_export.textures_ptr    = (uint32_t)(uintptr_t)g_textures;
    return (int)sub_idx;
}

// ============================================================================
// Alias Model (.mdl) Extraction & Caching (All Poses + Skins + Seam UV Fix)
// ============================================================================

static int g_alias_frame_offsets[MAX_ALIAS_MODELS][256];
static int g_alias_skin_offsets[MAX_ALIAS_MODELS][64];

static void free_alias_cache(void) {
    for (uint32_t i = 0; i < g_num_alias_models; i++) {
        free(g_alias_allocs[i].indices);
        free(g_alias_allocs[i].uvs);
        free(g_alias_allocs[i].poses);
        free(g_alias_allocs[i].skins);
        memset(&g_alias_allocs[i], 0, sizeof(AliasAlloc));
    }
    g_num_alias_models = 0;
    memset(g_alias_models, 0, sizeof(g_alias_models));
    memset(g_alias_model_ptrs, 0, sizeof(g_alias_model_ptrs));
    memset(g_alias_frame_offsets, 0, sizeof(g_alias_frame_offsets));
    memset(g_alias_skin_offsets, 0, sizeof(g_alias_skin_offsets));
    g_map_export.num_alias_models = 0;
    g_map_export.alias_models_ptr = (uint32_t)(uintptr_t)g_alias_models;
    g_alias_gen++;
}

// Resolve pose index inside flattened pose array for a given entity->frame & time
static int resolve_alias_pose(aliashdr_t *hdr, int frame, float time_val, int *out_pose_offset_table) {
    mdl_t *mdl = (mdl_t *)((byte *)hdr + hdr->model);
    if (frame < 0 || frame >= mdl->numframes)
        frame = 0;
    int base_pose = out_pose_offset_table ? out_pose_offset_table[frame] : frame;
    if (hdr->frames[frame].type == ALIAS_SINGLE)
        return base_pose;

    maliasgroup_t *grp = (maliasgroup_t *)((byte *)hdr + hdr->frames[frame].frame);
    int n = grp->numframes;
    float *intervals = (float *)((byte *)hdr + grp->intervals);
    float full = intervals[n - 1];
    float target = time_val - ((int)(time_val / full)) * full;
    int i;
    for (i = 0; i < n - 1; i++) {
        if (intervals[i] > target)
            break;
    }
    return base_pose + i;
}

static int register_alias_model(model_t *mod) {
    if (!mod || mod->type != mod_alias)
        return -1;
    for (uint32_t i = 0; i < g_num_alias_models; i++) {
        if (g_alias_model_ptrs[i] == mod)
            return (int)i;
    }
    if (g_num_alias_models >= MAX_ALIAS_MODELS)
        return -1;

    aliashdr_t *hdr = (aliashdr_t *)Mod_Extradata(mod);
    if (!hdr) return -1;
    mdl_t *mdl = (mdl_t *)((byte *)hdr + hdr->model);
    stvert_t *stverts = (stvert_t *)((byte *)hdr + hdr->stverts);
    mtriangle_t *tris = (mtriangle_t *)((byte *)hdr + hdr->triangles);
    maliasskindesc_t *skindesc = (maliasskindesc_t *)((byte *)hdr + hdr->skindesc);

    uint32_t mid = g_num_alias_models++;
    g_alias_model_ptrs[mid] = mod;

    // 1. Expand vertices to handle onseam back-facing UV shift (+skinwidth/2)
    int base_verts = mdl->numverts;
    int *back_dup = (int *)malloc(base_verts * sizeof(int));
    for (int i = 0; i < base_verts; i++) back_dup[i] = -1;

    int expanded_verts = base_verts;
    for (int t = 0; t < mdl->numtris; t++) {
        if (!tris[t].facesfront) {
            for (int k = 0; k < 3; k++) {
                int vi = tris[t].vertindex[k];
                if (stverts[vi].onseam && back_dup[vi] < 0) {
                    back_dup[vi] = expanded_verts++;
                }
            }
        }
    }

    int *src_vert_map = (int *)malloc(expanded_verts * sizeof(int));
    float *uvs = (float *)malloc(expanded_verts * 2 * sizeof(float));
    float inv_sw = 1.0f / (float)mdl->skinwidth;
    float inv_sh = 1.0f / (float)mdl->skinheight;

    for (int i = 0; i < base_verts; i++) {
        src_vert_map[i] = i;
        float s = (float)(stverts[i].s >> 16) + 0.5f;
        float tv = (float)(stverts[i].t >> 16) + 0.5f;
        uvs[i * 2 + 0] = s * inv_sw;
        uvs[i * 2 + 1] = tv * inv_sh;
        if (back_dup[i] >= 0) {
            int d = back_dup[i];
            src_vert_map[d] = i;
            uvs[d * 2 + 0] = (s + (float)mdl->skinwidth * 0.5f) * inv_sw;
            uvs[d * 2 + 1] = tv * inv_sh;
        }
    }

    // Build triangle indices — swap (1,2) so Quake CW MDL faces become CCW front-facing!
    uint32_t *indices = (uint32_t *)malloc(mdl->numtris * 3 * sizeof(uint32_t));
    for (int t = 0; t < mdl->numtris; t++) {
        int idx[3];
        for (int k = 0; k < 3; k++) {
            int vi = tris[t].vertindex[k];
            if (!tris[t].facesfront && stverts[vi].onseam && back_dup[vi] >= 0)
                vi = back_dup[vi];
            idx[k] = vi;
        }
        indices[t * 3 + 0] = (uint32_t)idx[0];
        indices[t * 3 + 1] = (uint32_t)idx[2];
        indices[t * 3 + 2] = (uint32_t)idx[1];
    }

    // 2. Count & flatten all poses (single frames + frame groups)
    int total_poses = 0;
    for (int f = 0; f < mdl->numframes; f++) {
        if (f < 256) g_alias_frame_offsets[mid][f] = total_poses;
        if (hdr->frames[f].type == ALIAS_SINGLE) {
            total_poses += 1;
        } else {
            maliasgroup_t *grp = (maliasgroup_t *)((byte *)hdr + hdr->frames[f].frame);
            total_poses += grp->numframes;
        }
    }

    float *poses = (float *)malloc((size_t)total_poses * expanded_verts * 6 * sizeof(float));
    int p_cursor = 0;
    for (int f = 0; f < mdl->numframes; f++) {
        int subcount = 1;
        maliasgroup_t *grp = NULL;
        if (hdr->frames[f].type != ALIAS_SINGLE) {
            grp = (maliasgroup_t *)((byte *)hdr + hdr->frames[f].frame);
            subcount = grp->numframes;
        }
        for (int sf = 0; sf < subcount; sf++) {
            trivertx_t *tvs = grp
                ? (trivertx_t *)((byte *)hdr + grp->frames[sf].frame)
                : (trivertx_t *)((byte *)hdr + hdr->frames[f].frame);
            float *dst = poses + (size_t)p_cursor * expanded_verts * 6;
            for (int v = 0; v < expanded_verts; v++) {
                int sv = src_vert_map[v];
                const trivertx_t *tv = &tvs[sv];
                dst[v * 6 + 0] = tv->v[0] * mdl->scale[0] + mdl->scale_origin[0];
                dst[v * 6 + 1] = tv->v[1] * mdl->scale[1] + mdl->scale_origin[1];
                dst[v * 6 + 2] = tv->v[2] * mdl->scale[2] + mdl->scale_origin[2];
                int ni = tv->lightnormalindex;
                if (ni < 0 || ni >= NUMVERTEXNORMALS) ni = 0;
                dst[v * 6 + 3] = r_avertexnormals[ni][0];
                dst[v * 6 + 4] = r_avertexnormals[ni][1];
                dst[v * 6 + 5] = r_avertexnormals[ni][2];
            }
            p_cursor++;
        }
    }

    // 3. Count & flatten all skins
    int total_skins = 0;
    for (int s = 0; s < mdl->numskins; s++) {
        if (s < 64) g_alias_skin_offsets[mid][s] = total_skins;
        if (skindesc[s].type == ALIAS_SKIN_SINGLE) {
            total_skins += 1;
        } else {
            maliasskingroup_t *sg = (maliasskingroup_t *)((byte *)hdr + skindesc[s].skin);
            total_skins += sg->numskins;
        }
    }
    int skin_bytes = mdl->skinwidth * mdl->skinheight;
    uint8_t *skins = (uint8_t *)malloc((size_t)total_skins * skin_bytes);
    int s_cursor = 0;
    for (int s = 0; s < mdl->numskins; s++) {
        if (skindesc[s].type == ALIAS_SKIN_SINGLE) {
            byte *src = (byte *)hdr + skindesc[s].skin;
            memcpy(skins + (size_t)s_cursor * skin_bytes, src, skin_bytes);
            s_cursor++;
        } else {
            maliasskingroup_t *sg = (maliasskingroup_t *)((byte *)hdr + skindesc[s].skin);
            for (int ss = 0; ss < sg->numskins; ss++) {
                byte *src = (byte *)hdr + sg->skindescs[ss].skin;
                memcpy(skins + (size_t)s_cursor * skin_bytes, src, skin_bytes);
                s_cursor++;
            }
        }
    }

    free(back_dup);
    free(src_vert_map);

    g_alias_allocs[mid].indices = indices;
    g_alias_allocs[mid].uvs     = uvs;
    g_alias_allocs[mid].poses   = poses;
    g_alias_allocs[mid].skins   = skins;

    QAliasModelInfo *info = &g_alias_models[mid];
    memset(info, 0, sizeof(*info));
    strncpy(info->name, mod->name, 63);
    info->num_verts   = (uint32_t)expanded_verts;
    info->num_tris    = (uint32_t)mdl->numtris;
    info->num_poses   = (uint32_t)total_poses;
    info->num_skins   = (uint32_t)total_skins;
    info->skin_width  = (uint32_t)mdl->skinwidth;
    info->skin_height = (uint32_t)mdl->skinheight;
    info->indices_ptr = (uint32_t)(uintptr_t)indices;
    info->uvs_ptr     = (uint32_t)(uintptr_t)uvs;
    info->poses_ptr   = (uint32_t)(uintptr_t)poses;
    info->skins_ptr   = (uint32_t)(uintptr_t)skins;

    g_alias_gen++;
    g_map_export.num_alias_models = g_num_alias_models;
    g_map_export.alias_models_ptr = (uint32_t)(uintptr_t)g_alias_models;
    return (int)mid;
}

static int resolve_alias_skin(int mid, model_t *mod, int skinnum) {
    aliashdr_t *hdr = (aliashdr_t *)Mod_Extradata(mod);
    if (!hdr) return 0;
    mdl_t *mdl = (mdl_t *)((byte *)hdr + hdr->model);
    maliasskindesc_t *skindesc = (maliasskindesc_t *)((byte *)hdr + hdr->skindesc);
    if (skinnum < 0 || skinnum >= mdl->numskins) skinnum = 0;
    int base = (skinnum < 64) ? g_alias_skin_offsets[mid][skinnum] : 0;
    if (skindesc[skinnum].type == ALIAS_SKIN_SINGLE)
        return base;
    maliasskingroup_t *sg = (maliasskingroup_t *)((byte *)hdr + skindesc[skinnum].skin);
    int n = sg->numskins;
    float *intervals = (float *)((byte *)hdr + sg->intervals);
    float full = intervals[n - 1];
    float target = (float)cl.time - ((int)(cl.time / full)) * full;
    int i;
    for (i = 0; i < n - 1; i++) {
        if (intervals[i] > target)
            break;
    }
    return base + i;
}

static EntityLerpState *get_entity_lerp_slot(const entity_t *ent) {
    uint32_t h = 0;
    if (ent == &cl.viewent) {
        h = MAX_EDICTS;
    } else if (ent >= cl_entities && ent < cl_entities + MAX_EDICTS) {
        h = (uint32_t)(ent - cl_entities);
    } else if (ent >= cl_static_entities && ent < cl_static_entities + MAX_STATIC_ENTITIES) {
        h = MAX_EDICTS + 1 + (uint32_t)(ent - cl_static_entities);
    } else {
        h = MAX_LERP_TRACKERS - 1 - (((uint32_t)(uintptr_t)ent >> 4) & 7u);
    }
    return &g_lerp_states[h];
}

static float lerp_angle_deg(float from_deg, float to_deg, float t) {
    float d = to_deg - from_deg;
    while (d > 180.0f) d -= 360.0f;
    while (d < -180.0f) d += 360.0f;
    return from_deg + d * t;
}

static void get_smooth_entity_transform(const entity_t *ent, model_t *mod,
                                        int allow_transform_lerp,
                                        float out_org[3], float out_ang[3]) {
    if (!allow_transform_lerp) {
        out_org[0] = ent->origin[0];
        out_org[1] = ent->origin[1];
        out_org[2] = ent->origin[2];
        out_ang[0] = ent->angles[0];
        out_ang[1] = ent->angles[1];
        out_ang[2] = ent->angles[2];
        return;
    }

    EntityLerpState *st = get_entity_lerp_slot(ent);
    int reset = (st->ent != ent || st->model != mod ||
                 st->last_seen_time <= 0.0 ||
                 (cl.time - st->last_seen_time) > 0.25 ||
                 cl.time < st->last_seen_time);

    int is_rotate = (mod && (mod->flags & EF_ROTATE)) ? 1 : 0;

    if (reset) {
        st->ent = ent;
        st->model = mod;
        VectorCopy(ent->origin, st->prev_origin);
        VectorCopy(ent->origin, st->curr_origin);
        VectorCopy(ent->origin, st->disp_origin);
        VectorCopy(ent->angles, st->prev_angles);
        VectorCopy(ent->angles, st->curr_angles);
        VectorCopy(ent->angles, st->disp_angles);
        st->move_time = cl.time;
        st->move_duration = 0.1f;
        st->prev_pose = 0;
        st->curr_pose = 0;
        st->pose_time = cl.time;
        st->pose_duration = 0.1f;
        // Sentinel so get_smooth_alias_pose() also resets prev_pose = curr_pose = target_pose cleanly
        st->last_seen_time = -1.0;
    } else {
        float dx = ent->origin[0] - st->curr_origin[0];
        float dy = ent->origin[1] - st->curr_origin[1];
        float dz = ent->origin[2] - st->curr_origin[2];
        float dist2 = dx * dx + dy * dy + dz * dz;

        float da0 = fabsf(ent->angles[0] - st->curr_angles[0]);
        float da1 = is_rotate ? 0.0f : fabsf(ent->angles[1] - st->curr_angles[1]);
        float da2 = fabsf(ent->angles[2] - st->curr_angles[2]);
        int origin_changed = dist2 > 0.0001f;
        int angle_changed = (da0 > 0.01f || da1 > 0.01f || da2 > 0.01f);

        if (dist2 > 120.0f * 120.0f) {
            // Teleport (>120 units — safely above dog's 64-unit sprint step!): snap immediately
            VectorCopy(ent->origin, st->prev_origin);
            VectorCopy(ent->origin, st->curr_origin);
            VectorCopy(ent->origin, st->disp_origin);
            VectorCopy(ent->angles, st->prev_angles);
            VectorCopy(ent->angles, st->curr_angles);
            VectorCopy(ent->angles, st->disp_angles);
            st->move_time = cl.time;
            st->move_duration = 0.1f;
        } else if (origin_changed || angle_changed) {
            // Advance displayed transform to current cl.time FIRST so there is zero 1-frame pause at step boundaries!
            float old_dur = st->move_duration > 0.001f ? st->move_duration : 0.001f;
            float old_frac = (float)(cl.time - st->move_time) / old_dur;
            if (old_frac < 0.0f) old_frac = 0.0f;
            if (old_frac > 1.0f) old_frac = 1.0f;
            for (int i = 0; i < 3; i++) {
                st->disp_origin[i] = st->prev_origin[i] + (st->curr_origin[i] - st->prev_origin[i]) * old_frac;
                st->disp_angles[i] = lerp_angle_deg(st->prev_angles[i], st->curr_angles[i], old_frac);
            }

            float elapsed = (float)(cl.time - st->move_time);
            // Start from currently displayed smoothed transform for C0 continuity (zero pop, zero 1-frame stall!)
            VectorCopy(st->disp_origin, st->prev_origin);
            VectorCopy(ent->origin, st->curr_origin);
            VectorCopy(st->disp_angles, st->prev_angles);
            VectorCopy(ent->angles, st->curr_angles);
            st->move_time = cl.time;

            if (elapsed > 0.15f) {
                // First step out of idle -> standard 10Hz Quake monster step duration
                st->move_duration = 0.10f;
            } else if (elapsed >= 0.055f) {
                // Active 10Hz MOVETYPE_STEP cadence (dogs, grunts, knights, ogres, fiends!)
                st->move_duration = elapsed;
                if (st->move_duration > 0.115f) st->move_duration = 0.115f;
            } else {
                // Smooth 60-144Hz continuous physics (leaping dogs, rockets, doors, plats):
                // decay duration smoothly so transitions from 10Hz run -> mid-air leap never snap!
                float decayed = st->move_duration * 0.65f;
                st->move_duration = (elapsed > decayed) ? elapsed : decayed;
                if (st->move_duration < 0.006f) st->move_duration = 0.006f;
            }
        }
    }

    float dur = st->move_duration > 0.001f ? st->move_duration : 0.001f;
    float frac = (float)(cl.time - st->move_time) / dur;
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;

    for (int i = 0; i < 3; i++) {
        st->disp_origin[i] = st->prev_origin[i] + (st->curr_origin[i] - st->prev_origin[i]) * frac;
        st->disp_angles[i] = lerp_angle_deg(st->prev_angles[i], st->curr_angles[i], frac);
    }
    if (is_rotate) {
        st->disp_angles[1] = ent->angles[1];
    }

    out_org[0] = st->disp_origin[0];
    out_org[1] = st->disp_origin[1];
    out_org[2] = st->disp_origin[2];
    out_ang[0] = st->disp_angles[0];
    out_ang[1] = st->disp_angles[1];
    out_ang[2] = st->disp_angles[2];
}

static void get_smooth_alias_pose(const entity_t *ent, int mid, model_t *mod,
                                  uint32_t *out_f0, uint32_t *out_f1, float *out_lerp) {
    aliashdr_t *hdr = (aliashdr_t *)Mod_Extradata(mod);
    if (!hdr) { *out_f0 = 0; *out_f1 = 0; *out_lerp = 0.0f; return; }
    int target_pose = resolve_alias_pose(hdr, ent->frame, (float)(cl.time + ent->syncbase),
                                         g_alias_frame_offsets[mid]);
    if (target_pose < 0) target_pose = 0;
    if ((uint32_t)target_pose >= g_alias_models[mid].num_poses)
        target_pose = (int)g_alias_models[mid].num_poses - 1;

    EntityLerpState *st = get_entity_lerp_slot(ent);
    int reset = (st->ent != ent || st->model != mod ||
                 st->last_seen_time <= 0.0 ||
                 (cl.time - st->last_seen_time) > 0.25 ||
                 cl.time < st->last_seen_time);

    if (reset) {
        st->ent = ent;
        st->model = mod;
        st->prev_pose = target_pose;
        st->curr_pose = target_pose;
        st->pose_time = cl.time;
        st->pose_duration = 0.1f;
        VectorCopy(ent->origin, st->prev_origin);
        VectorCopy(ent->origin, st->curr_origin);
        VectorCopy(ent->origin, st->disp_origin);
        VectorCopy(ent->angles, st->prev_angles);
        VectorCopy(ent->angles, st->curr_angles);
        VectorCopy(ent->angles, st->disp_angles);
        st->move_time = cl.time;
        st->move_duration = 0.1f;
    } else if (st->curr_pose != target_pose) {
        float elapsed = (float)(cl.time - st->pose_time);
        st->prev_pose = st->curr_pose;
        st->curr_pose = target_pose;
        st->pose_time = cl.time;
        if (elapsed >= 0.035f && elapsed <= 0.14f) {
            st->pose_duration = elapsed;
        } else {
            st->pose_duration = 0.10f; // Standard 10Hz Quake animation tick
        }
    }
    st->last_seen_time = cl.time;

    float pdur = st->pose_duration > 0.01f ? st->pose_duration : 0.10f;
    float dt = (float)(cl.time - st->pose_time);
    float lerp = dt / pdur;
    if (lerp < 0.0f) lerp = 0.0f;
    if (lerp > 1.0f) lerp = 1.0f;
    *out_f0 = (uint32_t)st->prev_pose;
    *out_f1 = (uint32_t)st->curr_pose;
    *out_lerp = lerp;
}

// ============================================================================
// Entity Collection Helper
// ============================================================================

static void emit_entity(entity_t *ent) {
    if (!ent || !ent->model)
        return;

    int is_dynamic = (ent >= cl_entities && ent < cl_entities + MAX_EDICTS);
    model_t *mod = ent->model;
    if (mod->type == mod_brush) {
        if (g_num_brush_instances >= MAX_BRUSH_INSTANCES) return;
        int sub_id = register_brush_model(mod);
        if (sub_id < 0) return;
        float org[3], ang[3];
        get_smooth_entity_transform(ent, mod, is_dynamic, org, ang);
        if (is_dynamic) {
            get_entity_lerp_slot(ent)->last_seen_time = cl.time;
        }
        QBrushInstance *bi = &g_brush_instances[g_num_brush_instances++];
        bi->submodel_id = (uint32_t)sub_id;
        bi->origin[0] = org[0];
        bi->origin[1] = org[1];
        bi->origin[2] = org[2];
        bi->angles[0] = ang[0];
        bi->angles[1] = ang[1];
        bi->angles[2] = ang[2];
        bi->frame = (uint32_t)ent->frame;
        bi->effects = (uint32_t)ent->effects;
    } else if (mod->type == mod_alias) {
        if (g_num_alias_instances >= MAX_ALIAS_INSTANCES) return;
        int mid = register_alias_model(mod);
        if (mid < 0) return;

        float org[3], ang[3];
        get_smooth_entity_transform(ent, mod, is_dynamic, org, ang);
        uint32_t f0 = 0, f1 = 0;
        float lerp = 0.0f;
        get_smooth_alias_pose(ent, mid, mod, &f0, &f1, &lerp);

        QAliasInstance *ai = &g_alias_instances[g_num_alias_instances++];
        ai->model_id = (uint32_t)mid;
        ai->frame0 = f0;
        ai->frame1 = f1;
        ai->lerp = lerp;
        ai->origin[0] = org[0];
        ai->origin[1] = org[1];
        ai->origin[2] = org[2];
        ai->angles[0] = ang[0];
        ai->angles[1] = ang[1];
        ai->angles[2] = ang[2];
        ai->skin_id = (uint32_t)resolve_alias_skin(mid, mod, ent->skinnum);
        vec3_t lp_org = { org[0], org[1], org[2] };
        int lp = R_LightPoint(lp_org);
        if (lp < 16) lp = 16;
        ai->ambient_light = (float)lp / 128.0f;
        ai->effects = (uint32_t)ent->effects;
        ai->flags = 0;
        if (!strcmp(mod->name, "progs/flame.mdl") ||
            !strcmp(mod->name, "progs/flame2.mdl") ||
            !strcmp(mod->name, "progs/bolt.mdl") ||
            !strcmp(mod->name, "progs/bolt2.mdl") ||
            !strcmp(mod->name, "progs/bolt3.mdl") ||
            !strcmp(mod->name, "progs/laser.mdl") ||
            !strcmp(mod->name, "progs/lavaball.mdl")) {
            ai->flags |= QALIAS_FULLBRIGHT;
            ai->ambient_light = 2.0f;
        }
        if (!strcmp(mod->name, "progs/eyes.mdl")) {
            ai->flags |= QALIAS_DOUBLE_EYES;
        }
    } else if (mod->type == mod_sprite) {
        if (g_num_sprite_instances >= MAX_SPRITE_INSTANCES) return;
        msprite_t *psprite = (msprite_t *)mod->cache.data;
        if (!psprite) return;
        int frame = ent->frame;
        if (frame < 0 || frame >= psprite->numframes) frame = 0;
        mspriteframe_t *sf = NULL;
        if (psprite->frames[frame].type == SPR_SINGLE) {
            sf = psprite->frames[frame].frameptr;
        } else {
            mspritegroup_t *sg = (mspritegroup_t *)psprite->frames[frame].frameptr;
            float full = sg->intervals[sg->numframes - 1];
            float target = (float)(cl.time + ent->syncbase);
            target -= ((int)(target / full)) * full;
            int i;
            for (i = 0; i < sg->numframes - 1; i++) {
                if (sg->intervals[i] > target) break;
            }
            sf = sg->frames[i];
        }
        if (!sf) return;
        QSpriteInstance *si = &g_sprite_instances[g_num_sprite_instances++];
        si->origin[0] = ent->origin[0];
        si->origin[1] = ent->origin[1];
        si->origin[2] = ent->origin[2];
        si->up = sf->up;
        si->down = sf->down;
        si->left = sf->left;
        si->right = sf->right;
        si->width = (uint32_t)sf->width;
        si->height = (uint32_t)sf->height;
        si->pixel_ptr = (uint32_t)(uintptr_t)&sf->pixels[0];
        si->sprite_type = (uint32_t)psprite->type;
    }
}

// ============================================================================
// Core Quake R_* & D_* Renderer Hooks
// ============================================================================

void R_InitTextures(void) {
    r_notexture_mip = (texture_t *)g_notex_data;
    memset(g_notex_data, 0, sizeof(g_notex_data));
    strcpy(r_notexture_mip->name, "notexture");
    r_notexture_mip->width = 16;
    r_notexture_mip->height = 16;
    r_notexture_mip->offsets[0] = sizeof(texture_t);
    r_notexture_mip->offsets[1] = r_notexture_mip->offsets[0] + 16 * 16;
    r_notexture_mip->offsets[2] = r_notexture_mip->offsets[1] + 8 * 8;
    r_notexture_mip->offsets[3] = r_notexture_mip->offsets[2] + 4 * 4;
    byte *dest = (byte *)r_notexture_mip + r_notexture_mip->offsets[0];
    for (int y = 0; y < 16; y++) {
        for (int x = 0; x < 16; x++) {
            dest[y * 16 + x] = ((y < 8) ^ (x < 8)) ? 14 : 6;
        }
    }
}

void R_Init(void) {
    Cvar_RegisterVariable(&r_draworder);
    Cvar_RegisterVariable(&r_speeds);
    Cvar_RegisterVariable(&r_timegraph);
    Cvar_RegisterVariable(&r_graphheight);
    Cvar_RegisterVariable(&r_clearcolor);
    Cvar_RegisterVariable(&r_waterwarp);
    Cvar_RegisterVariable(&r_fullbright);
    Cvar_RegisterVariable(&r_drawentities);
    Cvar_RegisterVariable(&r_drawviewmodel);
    Cvar_RegisterVariable(&r_aliasstats);
    Cvar_RegisterVariable(&r_dspeeds);
    Cvar_RegisterVariable(&r_drawflat);
    Cvar_RegisterVariable(&r_ambient);
    Cvar_RegisterVariable(&r_reportsurfout);
    Cvar_RegisterVariable(&r_maxsurfs);
    Cvar_RegisterVariable(&r_numsurfs);
    Cvar_RegisterVariable(&r_reportedgeout);
    Cvar_RegisterVariable(&r_maxedges);
    Cvar_RegisterVariable(&r_numedges);
    Cvar_RegisterVariable(&r_aliastransbase);
    Cvar_RegisterVariable(&r_aliastransadj);

    R_InitParticles();
    R_InitTextures();
    for (int i = 0; i < 256; i++)
        d_lightstylevalue[i] = 256;
}

void R_InitSky(texture_t *mt) {
    (void)mt;
}

void R_ViewChanged(vrect_t *pvrect, int lineadj, float aspect) {
    (void)lineadj;
    (void)aspect;
    if (pvrect) {
        r_refdef.vrect = *pvrect;
    }
}

void R_SetVrect(vrect_t *pvrectin, vrect_t *pvrect, int lineadj) {
    int h = vid.height - lineadj;
    if (h < 1) h = 1;
    pvrect->x = pvrectin->x;
    pvrect->y = pvrectin->y;
    pvrect->width = pvrectin->width;
    pvrect->height = pvrectin->height < h ? pvrectin->height : h;
}

void R_NewMap(void) {
    R_ClearParticles();
    r_viewleaf = NULL;
    r_oldviewleaf = NULL;
    r_framecount = 1;
    r_visframecount = 1;

    memset(g_lerp_states, 0, sizeof(g_lerp_states));
    free_alias_cache();

    g_num_world_verts = 0;
    g_num_submodels = 0;
    g_num_textures = 0;
    lm_atlas_reset();

    if (!cl.worldmodel)
        return;

    // 1. Register world BSP as submodel 0
    register_brush_model(cl.worldmodel);

    // 2. Register all precached brush submodels (*1..*N doors/plats + b_*.bsp pickups)
    for (int i = 1; i < MAX_MODELS; i++) {
        model_t *m = cl.model_precache[i];
        if (!m) break;
        if (m->type == mod_brush) {
            register_brush_model(m);
        }
    }

    g_map_export.map_gen++;
    g_map_export.lm_width  = LM_ATLAS_W;
    g_map_export.lm_height = LM_ATLAS_H;
    g_map_export.lm_rgba_ptr = (uint32_t)(uintptr_t)g_lm_rgba;
    g_map_export.entities_ptr = (uint32_t)(uintptr_t)cl.worldmodel->entities;
    g_map_export.entities_len = cl.worldmodel->entities ? (uint32_t)strlen(cl.worldmodel->entities) : 0;
    g_map_export.palette_rgba_ptr = (uint32_t)(uintptr_t)WGPU_GetPaletteRGBA();
    memset(g_map_export.map_name, 0, sizeof(g_map_export.map_name));
    strncpy(g_map_export.map_name, cl.worldmodel->name, 63);
}

// Particle hooks called from r_part.c: R_DrawParticles()
void D_StartParticles(void) {
    g_num_particles = 0;
}

void D_DrawParticle(particle_t *p) {
    if (g_num_particles >= MAX_PARTICLES_EXPORT)
        return;
    QParticle *dst = &g_particles[g_num_particles++];
    dst->pos[0] = p->org[0];
    dst->pos[1] = p->org[1];
    dst->pos[2] = p->org[2];
    dst->color_idx = (uint32_t)((int)p->color & 255);
}

void D_EndParticles(void) {
}

void R_RenderView(void) {
    if (!cl.worldmodel)
        return;

    r_framecount++;
    g_frame_export.frame_index++;

    VectorCopy(r_refdef.vieworg, r_origin);
    AngleVectors(r_refdef.viewangles, vpn, vright, vup);
    r_viewleaf = Mod_PointInLeaf(r_origin, cl.worldmodel);
    if (r_viewleaf) {
        V_SetContentsColor(r_viewleaf->contents);
    }

    // Update animated lightstyles (0..63)
    R_AnimateLight();

    // Advance & export Quake particle system
    R_DrawParticles();

    // Collect visible brush, alias, and sprite entities
    g_num_brush_instances = 0;
    g_num_alias_instances = 0;
    g_num_sprite_instances = 0;

    if (r_drawentities.value) {
        // Static map entities (torches, wall flames, lamps)
        for (int i = 0; i < cl.num_statics; i++) {
            emit_entity(&cl_static_entities[i]);
        }
        // Dynamic entities (monsters, doors, plats, rockets, items, lightning bolts)
        for (int i = 0; i < cl_numvisedicts; i++) {
            emit_entity(cl_visedicts[i]);
        }
    }

    // Export first-person weapon viewmodel
    g_frame_export.has_viewmodel = 0;
    if (r_drawviewmodel.value && !chase_active.value && r_drawentities.value &&
        !(cl.items & IT_INVISIBILITY) && cl.stats[STAT_HEALTH] > 0 &&
        cl.viewent.model && cl.viewent.model->type == mod_alias && !cl.intermission) {
        int mid = register_alias_model(cl.viewent.model);
        if (mid >= 0) {
            uint32_t f0 = 0, f1 = 0;
            float lerp = 0.0f;
            get_smooth_alias_pose(&cl.viewent, mid, cl.viewent.model, &f0, &f1, &lerp);
            QAliasInstance *vm = &g_frame_export.viewmodel;
            vm->model_id = (uint32_t)mid;
            vm->frame0 = f0;
            vm->frame1 = f1;
            vm->lerp = lerp;
            vm->origin[0] = cl.viewent.origin[0];
            vm->origin[1] = cl.viewent.origin[1];
            vm->origin[2] = cl.viewent.origin[2];
            vm->angles[0] = cl.viewent.angles[0];
            vm->angles[1] = cl.viewent.angles[1];
            vm->angles[2] = cl.viewent.angles[2];
            vm->skin_id = (uint32_t)resolve_alias_skin(mid, cl.viewent.model, cl.viewent.skinnum);
            int lp = R_LightPoint(cl.viewent.origin);
            if (lp < 32) lp = 32;
            vm->ambient_light = (float)lp / 128.0f;
            vm->effects = (uint32_t)cl.viewent.effects;
            vm->flags = QALIAS_VIEWMODEL;
            g_frame_export.has_viewmodel = 1;
        }
    }

    // Export dynamic lights with rich color classification
    g_num_dlights = 0;
    for (int i = 0; i < MAX_DLIGHTS && g_num_dlights < MAX_DLIGHTS_EXPORT; i++) {
        dlight_t *dl = &cl_dlights[i];
        if (dl->die < cl.time || dl->radius <= 1.0f)
            continue;
        QDLight *out = &g_dlights[g_num_dlights++];
        out->origin[0] = dl->origin[0];
        out->origin[1] = dl->origin[1];
        out->origin[2] = dl->origin[2];
        out->radius    = dl->radius;
        out->intensity = 1.6f;

        // Classify dynamic light color from Quake entity key / radius
        float cr = 1.0f, cg = 0.68f, cb = 0.28f; // Default warm muzzle/rocket fire
        if (dl->key == cl.viewentity && (cl.items & IT_QUAD)) {
            cr = 0.25f; cg = 0.55f; cb = 1.0f; // Quad damage electric blue!
            out->intensity = 2.0f;
        } else if (dl->key == cl.viewentity && (cl.items & IT_INVULNERABILITY)) {
            cr = 1.0f; cg = 0.18f; cb = 0.15f; // Pentagram crimson!
            out->intensity = 2.0f;
        } else if (dl->radius >= 300.0f) {
            cr = 1.0f; cg = 0.48f; cb = 0.12f; // Rocket explosion fiery orange!
            out->intensity = 2.6f;
        } else if (dl->key > 0 && dl->key < cl.num_entities && cl_entities[dl->key].model) {
            const char *mname = cl_entities[dl->key].model->name;
            if (contains_ci(mname, "missile") || contains_ci(mname, "lavaball")) {
                cr = 1.0f; cg = 0.45f; cb = 0.10f;
                out->intensity = 2.2f;
            } else if (contains_ci(mname, "laser") || contains_ci(mname, "w_spike")) {
                cr = 0.4f; cg = 1.0f; cb = 0.3f;
                out->intensity = 1.8f;
            } else if (contains_ci(mname, "quaddama")) {
                cr = 0.25f; cg = 0.55f; cb = 1.0f;
                out->intensity = 1.8f;
            }
        }
        out->color[0] = cr;
        out->color[1] = cg;
        out->color[2] = cb;
    }

    // Fill frame export header
    VectorCopy(r_refdef.vieworg, g_frame_export.vieworg);
    VectorCopy(r_refdef.viewangles, g_frame_export.viewangles);
    VectorCopy(vpn, g_frame_export.vpn);
    VectorCopy(vright, g_frame_export.vright);
    VectorCopy(vup, g_frame_export.vup);
    g_frame_export.fov_x = r_refdef.fov_x;
    g_frame_export.fov_y = r_refdef.fov_y;
    g_frame_export.cl_time = (float)cl.time;
    g_frame_export.frametime = (float)host_frametime;
    g_frame_export.realtime = (float)realtime;
    g_frame_export.map_gen = g_map_export.map_gen;
    g_frame_export.brush_gen = g_map_export.brush_gen;
    g_frame_export.alias_gen = g_alias_gen;

    int contents = r_viewleaf ? r_viewleaf->contents : CONTENTS_EMPTY;
    if (contents == CONTENTS_LAVA) g_frame_export.in_water = 3;
    else if (contents == CONTENTS_SLIME) g_frame_export.in_water = 2;
    else if (contents == CONTENTS_WATER) g_frame_export.in_water = 1;
    else g_frame_export.in_water = 0;

    g_frame_export.view_rendered = 1;
    g_frame_export.num_brush_instances = g_num_brush_instances;
    g_frame_export.brush_instances_ptr = (uint32_t)(uintptr_t)g_brush_instances;
    g_frame_export.num_alias_instances = g_num_alias_instances;
    g_frame_export.alias_instances_ptr = (uint32_t)(uintptr_t)g_alias_instances;
    g_frame_export.num_sprite_instances = g_num_sprite_instances;
    g_frame_export.sprite_instances_ptr = (uint32_t)(uintptr_t)g_sprite_instances;
    g_frame_export.num_dlights = g_num_dlights;
    g_frame_export.dlights_ptr = (uint32_t)(uintptr_t)g_dlights;
    g_frame_export.num_particles = g_num_particles;
    g_frame_export.particles_ptr = (uint32_t)(uintptr_t)g_particles;

    for (int i = 0; i < 64; i++) {
        g_frame_export.lightstyles[i] = (float)d_lightstylevalue[i] / 256.0f;
    }
}

// Stubs for unused software rasterizer hooks called by screen.c / model.c / host.c
void D_Init(void) {}
void D_FlushCaches(void) {}
void D_DeleteSurfaceCache(void) {}
void D_InitCaches(void *buffer, int size) { (void)buffer; (void)size; }
int  D_SurfaceCacheForRes(int w, int h) { (void)w; (void)h; return 0; }
void D_EnableBackBufferAccess(void) {
    // Called right before SCR_UpdateScreen() draws 2D HUD/Console/Menus;
    // clearing here ensures skipped >72Hz frames retain the previous HUD cleanly!
    WGPU_OverlayBeginFrame();
}
void D_DisableBackBufferAccess(void) {}
void D_UpdateRects(vrect_t *prect) { (void)prect; }
void D_BeginDirectRect(int x, int y, byte *pbitmap, int width, int height) {
    (void)x; (void)y; (void)pbitmap; (void)width; (void)height;
}
void D_EndDirectRect(int x, int y, int width, int height) {
    (void)x; (void)y; (void)width; (void)height;
}
void D_Aff8Patch(void *pcolormap) { (void)pcolormap; }
void D_PolysetDraw(void) {}
void D_PolysetDrawFinalVerts(finalvert_t *fv, int numverts) { (void)fv; (void)numverts; }
void D_DrawPoly(void) {}
void D_DrawSprite(void) {}
void D_DrawSurfaces(void) {}
void D_DrawZPoint(void) {}
void D_ViewChanged(void) {}
void D_SetupFrame(void) {}
void R_InitEfrags(void) {}

// ============================================================================
// Exported Accessors for TypeScript WebGPU Renderer
// ============================================================================

EMSCRIPTEN_KEEPALIVE
uint32_t q_get_map_export_ptr(void) {
    g_map_export.palette_rgba_ptr = (uint32_t)(uintptr_t)WGPU_GetPaletteRGBA();
    return (uint32_t)(uintptr_t)&g_map_export;
}

EMSCRIPTEN_KEEPALIVE
uint32_t q_get_frame_export_ptr(void) {
    // Always keep overlay, cshift, key_dest, cls_state fresh even on title screen (no 3D map yet)
    g_frame_export.overlay_width    = WGPU_GetOverlayWidth();
    g_frame_export.overlay_height   = WGPU_GetOverlayHeight();
    g_frame_export.overlay_rgba_ptr = (uint32_t)(uintptr_t)WGPU_GetOverlayRGBA();
    g_frame_export.cshift[0]        = g_cshift[0];
    g_frame_export.cshift[1]        = g_cshift[1];
    g_frame_export.cshift[2]        = g_cshift[2];
    g_frame_export.cshift[3]        = g_cshift[3];
    g_frame_export.key_dest         = (uint32_t)key_dest;
    g_frame_export.cls_state        = (uint32_t)cls.state;
    g_frame_export.cl_intermission  = (uint32_t)cl.intermission;
    g_frame_export.map_gen          = g_map_export.map_gen;
    g_frame_export.brush_gen        = g_map_export.brush_gen;
    g_frame_export.alias_gen        = g_alias_gen;
    if (cls.state != ca_connected || !cl.worldmodel) {
        g_frame_export.view_rendered = 0;
    }
    return (uint32_t)(uintptr_t)&g_frame_export;
}
