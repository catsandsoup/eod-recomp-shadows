// native_renderer.cpp - GS-thread side of the native renderer (native_renderer.h): which GS draws
// belong to native objects, the objects' GS state, and the plume renderer that draws them.
#include "../core/r7_audit.h"
#include "../../src/detail_fov_policy.h"
#include "../../src/core/engine.h"
#include "../../src/core/track_world.h"
#include "core/diff_harness.h"
#include "core/config.h"
#include "core/eod_tracy.h"
#include "core/log.h"
#include "platform/platform.h"
#include "core/host_file.h"
#include "core/trace.h"
#include "native_renderer.h"
#include "cooked_interior.h"
#include "draw_batcher.h"
#include "hud_trace.h"
#include "visual_inspector.h"
#include "gs/resident_vram.h"
#include "editor_environment.h"
#include "../remaster/remaster_renderer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <mutex>
#include <new>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include "../gs/gs_env.h"
#include "../gs/gs_hw.h"
#include "../gs/gs_mem.h"
#include "../gs/gs_state.h"
#include "../gs/modern_scene.h"
#include "../gs/texture_replacements.h"

#ifdef EOD_PLUME
#include "plume_budget.h"
#include "plume_device.h"
#include "plume_scene.h"
#include "plume_vulkan.h"
#include "sun_cascades.h"
#endif
#include "world_visibility.h"
#ifndef EOD_R7_RELEASE
#include "custom_world_raster.h"
#endif

namespace gs {
extern bool g_skip_frame;  // gs_draw.cpp
extern uint32_t g_env_serial;
}

namespace native {
extern std::atomic<uint64_t> g_track_gen;  // native_feed.cpp: increments on track.grf reload
namespace {
std::atomic<uint64_t> g_fge_draws{0};
std::atomic<uint64_t> g_mip_clamped{0};   // EE TEX1.MXL above the levels the GS state decodes
std::atomic<uint64_t> g_mip_textures{0};  // textures decoded with mip levels
std::atomic<uint64_t> g_mip_rt{0};        // lookups whose level n lies in GPU-rendered pages (levels < n used)
uint64_t g_runk_ok = 0, g_runk_bad = 0;  // EE per-run TEX1.K against the GS K sequence (run_k_check)
std::atomic<uint64_t> g_afail_second{0};
std::atomic<uint64_t> g_k_mixed{0};       // batches whose VU1 runs have different K deltas (first used)  // objects drawn with an alpha-test-failed second pass
std::atomic<uint64_t> g_blend_ad{0};      // ALPHA.C = Ad draws (DST_ALPHA factor: Ad/255, not Ad/128)  // native draws with PRIM.FGE set (src/native_fog.cpp)

// ---- per EE frame counters (the frame a record was queued in) ----
struct FrameStats {
    uint32_t objects = 0;     // records the GS was told about (OBJ)
    uint32_t drawn = 0;       // accounted native records, including proven empty and frustum-rejected records
    uint32_t empty = 0;       // empty geometry or an alpha test that rejects the entire batch
    uint32_t culled = 0;      // records outside the current view
    uint32_t recorded = 0;    // records for which Plume recorded geometry
    uint32_t skipped = 0;     // frame skipped by the GS (FrameSkip): nothing drawn, as the GS
    uint32_t lost = 0;        // not drawn: no mesh, no surface or no renderer
    uint32_t textured = 0, untextured_rt = 0, skinned = 0, posed = 0, flushes = 0, mipmapped = 0;
    uint64_t suppressed = 0;  // GS primitives not drawn because they were a native object's
    // by Packet::kind (queue, world, water, shadow, flare)
    std::vector<bool> received;  // EE serials observed on the ordered stream, for shutdown reconciliation
    uint32_t k_objects[KIND_COUNT] = {}, k_drawn[KIND_COUNT] = {}, k_skipped[KIND_COUNT] = {}, k_lost[KIND_COUNT] = {};
};
std::map<uint64_t, FrameStats> g_frames;
uint64_t g_newest_frame = 0;
// P1 (docs/NATIVE_RENDERER_SUCCESS.md): frames whose submitted draws equal what Plume drew
struct Parity {
    uint64_t frames = 0, world_equal = 0, water_equal = 0, world_submitted = 0, world_drawn = 0, water_submitted = 0,
             water_drawn = 0, skipped_frames = 0;
    uint64_t queue_equal = 0, queue_submitted = 0, queue_drawn = 0;  // draw queue records (R1/R3)
    uint64_t shadow_equal = 0, shadow_submitted = 0, shadow_drawn = 0;  // projected shadows (R4 A1)
    uint64_t flare_equal = 0, flare_submitted = 0, flare_drawn = 0;     // sun/light flares (R4 A1)
    uint64_t particle_equal = 0, particle_submitted = 0, particle_drawn = 0;
    uint64_t sprite_equal = 0, sprite_submitted = 0, sprite_drawn = 0;
    uint64_t imm_equal = 0, imm_submitted = 0, imm_drawn = 0;
    uint64_t cockpit_equal = 0, cockpit_submitted = 0, cockpit_drawn = 0;
    uint64_t hud_equal = 0, hud_submitted = 0, hud_drawn = 0;
};
Parity g_parity;
uint64_t g_only_dropped = 0;  // EOD_NATIVE_ONLY: GS primitives not drawn
uint64_t g_scene_clear_count = 0;
uint64_t g_frontend_depth_clear_count = 0;
// EOD_NATIVE_ONLY: what the dropped GS primitives were, by (frame buffer, texture, primitive kind),
// with their screen box (px), printed every EOD_NATIVE_LOG frames: geometry with no native owner.
struct DropKey {
    uint32_t fbp, tbp, kind;
    bool operator<(const DropKey &o) const { return std::tie(fbp, tbp, kind) < std::tie(o.fbp, o.tbp, o.kind); }
};
struct DropStat {
    uint64_t prims = 0;
    int box[4] = {1 << 20, 1 << 20, -(1 << 20), -(1 << 20)};
};
std::map<DropKey, DropStat> g_drops;
void note_drop(const gs::Env &e, const gs::Vertex &v, const gs::Vertex *b, const gs::Vertex *c) {
#ifdef EOD_R7_RELEASE
    fatal("R7 unowned draw near scene frame %llu: prim=%x fb=%x texture=%x scissor=%d,%d..%d,%d "
          "vertices=%d,%d %d,%d %d,%d rgba=%u,%u,%u,%u ztest=%d zmask=%d fbmask=%08x",
          (unsigned long long)g_newest_frame, (unsigned)(gs::st.prim & 7), e.fbp,
          e.tme ? e.tbp : ~0u, e.scx0, e.scy0, e.scx1, e.scy1, v.x, v.y,
          b ? b->x : 0, b ? b->y : 0, c ? c->x : 0, c ? c->y : 0,
          v.r, v.g, v.b, v.a, e.ztst, e.zmsk, e.fbmsk);
#else
    DropStat &d = g_drops[{(uint32_t)e.fbp, e.tme ? (uint32_t)e.tbp : 0xFFFFFFFFu, b ? (c ? 3u : 2u) : 1u}];
    d.prims++;
    for (const gs::Vertex *p : {&v, b, c}) {
        if (!p) continue;
        const int x = p->x >> 4, y = p->y >> 4;
        d.box[0] = std::min(d.box[0], x), d.box[1] = std::min(d.box[1], y);
        d.box[2] = std::max(d.box[2], x), d.box[3] = std::max(d.box[3], y);
    }
#endif
}
void report_drops(uint64_t frame) {
    for (auto &[k, d] : g_drops)
        std::fprintf(stderr, "[native] gs frame %llu native-only dropped fb %x tex %x %s: %llu prims box %d,%d..%d,%d\n",
                     (unsigned long long)frame, k.fbp, k.tbp, k.kind == 3 ? "tri" : k.kind == 2 ? "sprite/line" : "point",
                     (unsigned long long)d.prims, d.box[0], d.box[1], d.box[2], d.box[3]);
    g_drops.clear();
}

uint64_t log_every() {
    static const uint64_t n = [] {
        const char *e = std::getenv("EOD_NATIVE_LOG");
        return e ? std::strtoull(e, nullptr, 10) : 300ull;
    }();
    return n;
}

// ---- the object whose GS commands are arriving ----
bool g_active = false, g_finalized = false, g_have_env = false;
std::map<int32_t, uint64_t> g_world_strip_recorded_by_view;
#ifdef EOD_PLUME
uint64_t g_world_strip_reference_prims;
uint32_t g_world_strip_reference_env;
#endif
enum class StripDecline { Object, Material, State, Mesh, Target, Framebuffer, Indices, Texture, Sampler, Pipeline, Queue, Count };
uint64_t g_world_strip_declines[size_t(StripDecline::Count)];

[[maybe_unused]] bool decline_world_strip(StripDecline reason) {
    ++g_world_strip_declines[size_t(reason)];
    return false;
}
Packet g_cur;
gs::Env g_env;          // its GS state at its first draw
uint64_t g_xyoffset = 0;

double depth_range(uint32_t zpsm) {
    switch (zpsm & 0xF) {
    case 0x0: return 4294967296.0;
    case 0x1: return 16777216.0;
    default: return 65536.0;
    }
}

uint64_t context_xyoffset() {
    const uint64_t attr = (gs::st.prmodecont & 1) ? gs::st.prim : gs::st.prmode;
    return gs::st.ctx[(attr >> 9) & 1].xyoffset;
}

// ---- Live model-to-livery binding registry (EE / UI -> render_queue -> Plume) ----
std::mutex g_model_livery_mutex;
std::unordered_map<uint32_t, uint64_t> g_model_liveries;
std::atomic<uint32_t> g_model_livery_count{0};

#ifdef EOD_PLUME
#include "material_table.inc"
using namespace scene;
#include "native_sun_cascades_spv.inc"
#include "native_modern_spv.inc"

constexpr uint32_t kAuthoredPaint = 1u << 17; // Modern mode.x, exclusive to live body liveries
constexpr uint32_t kAuthoredEnvironment = 1u << 31; // Modern mode.z, above the material class
enum : uint32_t { M_TME = 0x1, M_TCC = 0x2, M_TFX_SHIFT = 2, M_ATE = 0x10, M_ATST_SHIFT = 5, M_AFAIL_DISCARD = 0x100,
                  M_CFIX = 0x200, M_SPEC = 0x400, M_FGE = 0x800, M_HUD_2D = 0x1000u, M_EMISSIVE_HDR = 0x2000u,
                  M_DISCARD_ZERO_A = 0x8000u, M_STORE_ZERO_A = 0x4000u, M_SKY_FAR = 0x10000u,
                  // stage R5 A2: GS texture addressing (TEX0 size, TEX1, CLAMP) and the AFAIL second pass
                  M_TW_SHIFT = 12, M_TH_SHIFT = 16, M_MXL_SHIFT = 20, M_MMAG = 1u << 23, M_MMIN_SHIFT = 24,
                  M_WMS_SHIFT = 27, M_WMT_SHIFT = 29, M_FAILED = 1u << 31 };
// mode.z bits 16..27: TEX1.K (signed 7.4), 28..29: TEX1.L, 30: TEX1.LCM
enum : uint32_t { Z_K_SHIFT = 16, Z_L_SHIFT = 28, Z_LCM = 1u << 30 };

// mode.w of a projected-shadow draw (native_shaders.hlsl shadow_ps, stage R5 A3)
enum : uint32_t { S_ON = 1u << 31, S_COMPOSITE = 1u << 30 };

struct GpuMesh {
    std::shared_ptr<Mesh> cpu;
    std::shared_ptr<plume::RenderBuffer> buf;  // vertices, indices, optional billboard instances
    uint64_t vertex_offset = 0;
    uint64_t index_offset = 0;
    uint64_t billboard_offset = 0;
    sun_cascades::Bounds sun_bounds;
    float bmin[3] = {0.0f, 0.0f, 0.0f};
    float bmax[3] = {0.0f, 0.0f, 0.0f};
    bool has_bounds = false;
    uint64_t world_track_gen = 0;
    uint64_t world_chunk_key = 0;
    uint64_t last_used_vb = 0;
    // R0.2b: Static Mega-VBO placement (shared vertex buffer + pre-rebased indices)
    uint32_t mega_page = ~0u;
    uint32_t mega_base_vertex = 0;
    std::vector<uint32_t> mega_indices;
};

struct Texture {
    std::unique_ptr<plume::RenderTexture> tex;
    std::unique_ptr<plume::RenderBuffer> staging;  // until the upload is recorded
    std::unique_ptr<plume::RenderDescriptorSet> sets[16];  // per sampler (8..15: the Modern look, stage R6)
    uint32_t w = 0, h = 0, levels = 1;
    uint32_t texel_bytes = 4; // 4 = R8G8B8A8_UNORM, 8 = R16G16B16A16_FLOAT (HDRI .hibl packs)
    // Levels the guest texture itself has (its TEX1 MXL + 1): the GS sampler (MXL) reads only these.
    // Game textures carry a full box-filtered chain past them for the hardware trilinear sampler.
    uint32_t guest_levels = 1;
    uint64_t offset[14] = {};  // a full 8192-pixel mip chain
    uint64_t bytes = 0;       // staging size (texture_bytes accounting)
    uint64_t key = 0, last_use = 0;
    bool pending_upload = false;
    uint64_t replacement_id = 0;
    uint32_t paint_material_bits = 0;
    Texture *stock_map = nullptr;  // Renderer owns one persistent map per opted-in material.
    int32_t mat = -1;                 // material record (stage R6), -1: none
    uint32_t pbr_packed_orm = 0;      // Layer 2A: Filament Material-Bible ORM fallback (R=ao, G=rough, B=metal, A=coat)
    int32_t pbr_pack_idx = -1;        // Layer 2A: index into g_pbr_pack (-1 = use uniform Material-Bible fallback)
    std::unique_ptr<plume::RenderDescriptorSet> gbuf_pbr_sets[4]; // cached {alpha, smp, nrm, orm} by clamp_u|(clamp_v<<1)
    uint32_t sky_top = 0, sky_hor = 0;  // a sky texture's mean upper / lower colour (RGBA8)
    uint8_t alpha_min = 0, alpha_max = 255;  // exact decoded texel alpha bounds across all mips
    // What the staging buffer holds when it is only parts of the texture; empty: all of it.
    struct Part { uint32_t level, x, y, w, h; uint64_t offset; };
    std::vector<Part> parts;
};
struct PreparedWorldStrip {
    Texture *texture = nullptr;
    GpuMesh *mesh = nullptr;
    plume::RenderPipeline *pipelines[2] = {};
    plume::RenderDescriptorSet *sets[2] = {};
    uint32_t pipeline = 0;
    uint32_t sampler = 0;
};
PreparedWorldStrip g_world_strip_reference;
std::unique_ptr<QueueMaterial> g_queue_material;
bool g_queue_omitted, g_queue_reference;
uint64_t g_queue_first_suppressed;
uint64_t g_queue_objects_eligible, g_queue_draws_ready, g_queue_draws_omitted, g_queue_draws_reference;
uint64_t g_queue_state_declines, g_queue_geometry_declines;
struct QueueResources {
    std::shared_ptr<GpuMesh> mesh;
    std::shared_ptr<Texture> texture;
};
std::map<std::weak_ptr<QueueReady>, QueueResources, std::owner_less<>> g_queue_resources;
uint64_t g_queue_mat_good, g_queue_mat_bad, g_queue_texels, g_queue_mismatch;
std::map<std::tuple<uint64_t, uint64_t, uint16_t, int32_t>, bool> g_queue_verified;

struct AddrEntry {
    Texture *tex = nullptr;
    uint32_t stamp = 0;  // g_vram_clock when the pages were last checked
};

struct Item {
    Packet p;
    double a[4][4];        // model -> GS screen
    float ox, oy, zscale;
    PushConstants pc;
    uint32_t pipeline;     // pipeline key
    Texture *tex;
    uint32_t sampler;
    int32_t sc[4];         // scissor, GS pixels (x0, y0, x1, y1 inclusive)
    GpuMesh *mesh;
    bool second = false;   // the alpha-test-failed pass of the previous item (not counted again)
    PreparedWorldStrip world_strip;
    bool world_strip_reference = false;
    std::shared_ptr<QueueReady> queue_ready;
    bool queue_omitted = false, queue_reference = false;
    std::vector<int32_t> run_k;  // TEX1.K per VU1 run (Mesh::k_runs), when they differ
};

bool uses_static_queue_projection(const Packet &p, const Mesh &mesh) {
    return p.kind == KIND_QUEUE && p.program == 0x02A8 && !(p.itop & 0x200) && !mesh.skinned && !mesh.posed;
}

struct Target {
    uint32_t fbp, fbw, fpsm, zbp, zpsm, rows;
    bool depth;
    bool operator==(const Target &o) const {
        return fbp == o.fbp && fbw == o.fbw && fpsm == o.fpsm && zbp == o.zbp && zpsm == o.zpsm && rows == o.rows &&
               depth == o.depth;
    }
};

enum class SceneStage { Reflection, Water, Particles, Count };
using SceneRect = std::array<int32_t, 4>;  // scaled, exclusive right/bottom
struct SceneSnapshot {
    std::unique_ptr<plume::RenderTexture> color, depth;
    std::unique_ptr<plume::RenderBuffer> params;
    std::unique_ptr<plume::RenderDescriptorSet> set;
    SceneRect rect{};
    uint32_t width = 0, height = 0, surface_width = 0, surface_height = 0;
    uint64_t color_source = 0, depth_source = 0;
    bool captured = false;
};
struct SceneView {
    SceneRect rect{};
    Target target{};
    uint64_t color_source = 0, depth_source = 0;
    uint64_t color_ownership = 0, depth_ownership = 0;
    Packet camera{};
    float ox = 0, oy = 0;
    bool world_drawn = false, blocked = false;
    std::array<std::unique_ptr<SceneSnapshot>, size_t(SceneStage::Count)> inputs;
};

// Retained until the submission using these objects has finished on the GPU.
struct Trash {
    uint64_t vb;
    std::unique_ptr<plume::RenderBuffer> buf;
    std::unique_ptr<plume::RenderTexture> tex;
    std::unique_ptr<plume::RenderDescriptorSet> sets[16];
    std::unique_ptr<plume::RenderFramebuffer> fb;
    std::unique_ptr<SceneSnapshot> scene_input;
    std::unique_ptr<Texture> texture;  // whole: draws waiting in the current batch still point at it
};

struct SunCaster {
    float model[12];
    float clip_rows[4][4] = {};
    bool has_clip_rows = false;
    sun_cascades::Bounds bounds;
    const plume::RenderBuffer *buffer;
    plume::RenderDescriptorSet *ate_set = nullptr;
    Texture *tex = nullptr;
    uint64_t vertex_offset, index_offset;
    uint32_t vertex_bytes, index_count, kind;
    RenderPassTag pass_tag = RenderPassTag::PASS_PROP;
    uint32_t pbr_packed_orm = 0;
    uint8_t sampler_clamp = 0; // bit0=clamp_u, bit1=clamp_v
    uint8_t surface_kind = 1;  // 1=matte dynamic prop/tire/interior, 2=car body/painted metal
    bool is_prelit = false;
};

struct SunDynLight {
    float pos[3];
    float radius;
    float col[3];
    float intensity;
};

struct SunView {
    Packet camera{}, shadow{};
    uint64_t color_image = 0, depth_image = 0, xy = 0;
    uint64_t color_ownership = 0, depth_ownership = 0;
    int32_t sc[4] = {0, 0, 639, 447};
    Target target{};
    sun_cascades::Vec3 sun{};
    bool have_sun = false, valid = false, prepared = false, armed = false;
    std::vector<SunCaster> casters;
    std::vector<SunDynLight> dyn_lights;

    void reset() {
        valid = have_sun = prepared = armed = false;
        sc[0] = 0; sc[1] = 0; sc[2] = 639; sc[3] = 447;
        casters.clear();
        dyn_lights.clear();
    }
};

struct SunMaps {
    static constexpr uint32_t kBloomMips = 5;
    bool attempted = false;
    std::unique_ptr<plume::RenderTexture> depth[2], sky_vis_depth;
    std::unique_ptr<plume::RenderFramebuffer> framebuffer[2], sky_vis_fb;
    std::unique_ptr<plume::RenderPipelineLayout> caster_layout, caster_ate_layout, gbuf_layout, gbuf_ate_layout, gbuf_pbr_layout, receiver_layout, composite_layout;
    std::unique_ptr<plume::RenderPipelineLayout> hdr_haze_layout, bloom_layout, hdr_tonemap_layout, grass_layout;
    std::unique_ptr<plume::RenderPipeline> caster_pipeline, caster_ate_pipeline, gbuf_pipeline, gbuf_ate_pipeline, gbuf_pbr_pipeline, gbuf_pbr_ate_pipeline, receiver_pipeline, mask_pipeline, composite_pipeline;
    std::unique_ptr<plume::RenderPipeline> hdr_haze_pipeline, bloom_down_pipeline, bloom_up_pipeline, hdr_tonemap_pipeline, grass_pipeline;
    std::unique_ptr<plume::RenderTexture> scene_color, scene_depth, shadow_mask, ao_mask, gi_mask, albedo_copy, gbuf_normal, gbuf_mat, gbuf_depth;
    std::unique_ptr<plume::RenderTexture> hdr_color, hdr_hazed, bloom_mip[kBloomMips], taa_hist;
    std::unique_ptr<plume::RenderBuffer> night_ubo, grass_ubo;
    std::unique_ptr<plume::RenderSampler> hdri_sampler, micro_sampler;
    std::unique_ptr<plume::RenderDescriptorSet> receiver_set, composite_set, hdr_haze_set, hdr_tonemap_set, grass_set;
    std::unique_ptr<plume::RenderDescriptorSet> bloom_down_set[kBloomMips], bloom_up_set[kBloomMips - 1];
    std::unique_ptr<plume::RenderFramebuffer> scene_framebuffer, mask_fb, gbuf_fb, hdr_fb, hdr_fx_fb, hdr_hazed_fb, bloom_fb[kBloomMips];
    uint32_t bloom_size[kBloomMips][2] = {};
    float prev_vp[4][4] = {};
    bool taa_hist_valid = false;
    uint64_t taa_last_track_gen = 0;
    uint64_t color_image = 0, depth_image = 0;
    sun_cascades::CascadeHistory cascade_history{};
    sun_cascades::View cached_far_view{};
    sun_cascades::SkyVisHistory sky_vis_history{};
    sun_cascades::SkyVisBox cached_sky_vis{};
    bool last_is_day = true;
    struct CachedTower { float pos[3]; float radius; float weight; };
    std::vector<CachedTower> last_night_towers;
    std::vector<SunDynLight> dyn_lights_cur;
    std::vector<SunDynLight> dyn_lights_prev;
    uint64_t suppressed_ps2_shadows = 0;
    uint64_t suppressed_fake_shadows = 0;
    uint64_t mask_valid_vb = ~0ull;
    uint32_t size[2] = {}, mask_size[2] = {}, mask_scale = 1;
    uint32_t resolution = sun_cascades::kResolution;
    uint64_t scene_binds = 0, composites = 0, armed = 0, resolved = 0;
};

std::mutex g_ee_floodlights_mtx;
std::vector<std::array<float, 3>> g_ee_floodlights;

struct ModernFastShaders {
    std::unique_ptr<plume::RenderShader> vs_modern;
    std::unique_ptr<plume::RenderShader> ps_opaque;
    std::unique_ptr<plume::RenderShader> ps_scene_opaque;
    std::unique_ptr<plume::RenderShader> ps_water_opaque;
    std::unique_ptr<plume::RenderShader> ps_unlit_opaque;
    std::unique_ptr<plume::RenderShader> ps_pbr_ate;
    std::unique_ptr<plume::RenderShader> ps_scene_ate;
    std::unique_ptr<plume::RenderShader> ps_unlit_ate;
    std::unique_ptr<plume::RenderShader> ps_depth_only;
    std::unordered_map<uint64_t, std::unique_ptr<plume::RenderPipeline>> pipelines;
    bool ready = false;
};

struct Renderer {
    bool tried = false;
    std::atomic<bool> ok{false};
    plume::VulkanDevice *dev = nullptr;
    std::unique_ptr<plume::RenderCommandQueue> queue;
    std::unique_ptr<plume::RenderCommandList> list;
    PipelineCache scene;
    PipelineCache scene_hdr;
    ModernFastShaders modern_fast;
    bool static_queue_projection = false;
    std::unique_ptr<plume::RenderBuffer> environment_buffer;
    std::unique_ptr<plume::RenderDescriptorSet> environment_set;
    std::unique_ptr<plume::RenderSampler> samplers[16];
    Texture white;
    std::unordered_map<int32_t, std::unique_ptr<Texture>> stock_maps;
    uint64_t stock_map_bytes = 0;
    std::unordered_map<uint32_t, std::shared_ptr<GpuMesh>> meshes;
    std::shared_ptr<plume::RenderBuffer> transient_upload;
    uint64_t transient_upload_used = 0;
    uint64_t transient_upload_meshes = 0, transient_upload_pages = 0;
    struct CookedDraw {
        uint64_t sort_key;   // (pipe_key << 32) | tex_idx
        uint32_t obj_idx;
        uint32_t part_idx;
        uint32_t pipe_key;
        uint32_t tex_idx;
        uint32_t mode_x;
        uint32_t mode_y;
        uint32_t covered;    // coplanar surfaces on top of this one (MeshPart::reserved)
    };
    struct CookedTrackGpu {
        uint64_t generation = 0;
        const eod::core::TrackWorld *world = nullptr;
        std::unique_ptr<plume::RenderBuffer> vb;
        std::unique_ptr<plume::RenderBuffer> ib;
        uint64_t vb_bytes = 0;
        uint64_t ib_bytes = 0;
        std::vector<std::unique_ptr<Texture>> textures;
        std::vector<uint8_t> tex_additive;
        std::vector<uint8_t> tex_skyline_cutout;
        std::vector<uint8_t> tex_sky_wire;
        std::vector<uint8_t> tex_fake_shadow;
        std::vector<uint8_t> tex_non_caster;
        std::vector<uint8_t> tex_emissive_lamp;
        struct DeferredCookedPass {
            double vp_cx[4]{}, vp_cy[4]{}, vp_cz[4]{}, vp_cw[4]{};
            int32_t sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
            uint32_t pipe_add = 0, pipe_blend = 0;
            std::vector<CookedDraw> draws;
        } deferred_hdr;
        std::unique_ptr<plume::RenderBuffer> grass_vb;
        uint32_t grass_count = 0;
        float ground_rgb[3] = {0.26f, 0.21f, 0.16f};
        float sky_top_rgb[3] = {0.22f, 0.42f, 0.80f};
        float sky_hor_rgb[3] = {0.58f, 0.68f, 0.82f};
        bool has_cooked_sky = false;
        uint32_t last_event_mask = 0xFFFFFFFFu;
        std::vector<CookedDraw> draws;
        uint64_t frames_drawn = 0;
        uint64_t total_objects_tested = 0;
        uint64_t total_objects_visible = 0;
        uint64_t total_draws = 0;
        double upload_ms = 0.0;
    } cooked_track, cooked_interior;
    InteriorPlacement interior_view{};
    uint64_t frustum_tested_total = 0, frustum_culled_total = 0;
    std::unordered_map<uint64_t, std::shared_ptr<Texture>> textures;  // by content
    std::unordered_map<uint64_t, Texture *> replacements;  // by package entry, material and alpha domain
    std::unordered_map<uint64_t, AddrEntry> by_addr;
    std::unordered_map<uint64_t, Texture *> resident_textures;  // R0.2a: O(1) resident GPU textures by shadow upload hash
    struct ResidentFastSlot { uint64_t key = 0; Texture *tex = nullptr; };
    std::array<ResidentFastSlot, 512> resident_fast{};
    VramTexMemoCache vram_memo;
    XXH3_state_t *hash_state = XXH3_createState();
    uint64_t texture_bytes = 0, decoded = 0, tex_evictions = 0;
    // this vblank's surface wrappers and framebuffers (the backend may recycle its images later)
    std::unordered_map<uint64_t, std::unique_ptr<plume::RenderTexture>> wrappers;
    std::map<std::pair<uint64_t, uint64_t>, std::unique_ptr<plume::RenderFramebuffer>> framebuffers;
    std::deque<Trash> trash;
    struct ProjBufferSlot {
        std::unique_ptr<plume::RenderBuffer> buf;
        void *mapped = nullptr;
        uint32_t capacity = 0;
        uint32_t cursor = 0;
        uint64_t vb = ~0ull;
        ProjBufferSlot() = default;
        ProjBufferSlot(ProjBufferSlot &&o) noexcept
            : buf(std::move(o.buf)), mapped(o.mapped), capacity(o.capacity), cursor(o.cursor), vb(o.vb) {
            o.mapped = nullptr;
            o.capacity = 0;
            o.cursor = 0;
        }
        ProjBufferSlot &operator=(ProjBufferSlot &&o) noexcept {
            if (this != &o) {
                if (buf && mapped) buf->unmap();
                buf = std::move(o.buf);
                mapped = o.mapped;
                capacity = o.capacity;
                cursor = o.cursor;
                vb = o.vb;
                o.mapped = nullptr;
                o.capacity = 0;
                o.cursor = 0;
            }
            return *this;
        }
        ~ProjBufferSlot() {
            if (buf && mapped) buf->unmap();
        }
    };
    std::vector<ProjBufferSlot> proj_pool;
    // R0.2b: Static Mega-VBO pages (shared across static world & car/prop chunks)
    struct MegaVbPage {
        std::unique_ptr<plume::RenderBuffer> buf;
        void *mapped = nullptr;
        uint32_t capacity_verts = 0;
        uint32_t used_verts = 0;
        uint32_t flushed_verts = 0;
        MegaVbPage() = default;
        MegaVbPage(MegaVbPage &&o) noexcept
            : buf(std::move(o.buf)), mapped(o.mapped), capacity_verts(o.capacity_verts),
              used_verts(o.used_verts), flushed_verts(o.flushed_verts) {
            o.mapped = nullptr; o.capacity_verts = o.used_verts = o.flushed_verts = 0;
        }
        MegaVbPage &operator=(MegaVbPage &&o) noexcept {
            if (this != &o) {
                if (buf && mapped) buf->unmap();
                buf = std::move(o.buf);
                mapped = o.mapped;
                capacity_verts = o.capacity_verts;
                used_verts = o.used_verts;
                flushed_verts = o.flushed_verts;
                o.mapped = nullptr; o.capacity_verts = o.used_verts = o.flushed_verts = 0;
            }
            return *this;
        }
        ~MegaVbPage() {
            if (buf && mapped) buf->unmap();
        }
    };
    std::vector<MegaVbPage> mega_vb_pages;
    // R0.2b: Per-vblank ring of merged index buffers for batched drawIndexedInstanced
    struct BatchIbSlot {
        std::unique_ptr<plume::RenderBuffer> buf;
        void *mapped = nullptr;
        uint32_t capacity_indices = 0;
        uint32_t cursor = 0;
        uint64_t vb = ~0ull;
        BatchIbSlot() = default;
        BatchIbSlot(BatchIbSlot &&o) noexcept
            : buf(std::move(o.buf)), mapped(o.mapped), capacity_indices(o.capacity_indices),
              cursor(o.cursor), vb(o.vb) {
            o.mapped = nullptr; o.capacity_indices = o.cursor = 0;
        }
        BatchIbSlot &operator=(BatchIbSlot &&o) noexcept {
            if (this != &o) {
                if (buf && mapped) buf->unmap();
                buf = std::move(o.buf);
                mapped = o.mapped;
                capacity_indices = o.capacity_indices;
                cursor = o.cursor;
                vb = o.vb;
                o.mapped = nullptr; o.capacity_indices = o.cursor = 0;
            }
            return *this;
        }
        ~BatchIbSlot() {
            if (buf && mapped) buf->unmap();
        }
    };
    std::vector<BatchIbSlot> batch_ib_pool;
    struct PreparedDraw {
        uint32_t item_idx = 0;
        uint32_t key = 0;
        uint32_t fast_variant = 0;
        uint32_t material = 0;
        uint64_t pipe_id = 0;
        uint32_t first_instance = 0;
        uint32_t samp = 0;
        uint32_t strip_set_idx = 0;
        SceneStage stage = SceneStage::Count;
        Texture *tex = nullptr;
        plume::RenderDescriptorSet *tex_set = nullptr;
        int32_t sc[4] = {0, 0, 0, 0};
        PushConstants pc{};
        PushConstants mpc{};
        bool static_queue = false;
        bool vfx_billboard = false;
        bool split_runs = false;
        uint8_t bias_tier = 0;
    };
    std::vector<PreparedDraw> prepared_draws;
    std::vector<batch::BatchItemMeta> batch_meta;
    std::vector<batch::BatchRun> batch_runs;
    batch::BatchScratch batch_scratch;
    struct MergedSlice {
        uint32_t first_index = 0;
        uint32_t index_count = 0;
        bool valid = false;
    };
    std::vector<MergedSlice> merged_slices;
    // R0.2b telemetry
    uint64_t r02b_items_total = 0;
    uint64_t r02b_draws_total = 0;
    uint64_t r02b_merged_runs = 0;
    uint64_t r02b_shadow_items_total = 0;
    uint64_t r02b_shadow_draws_total = 0;
    uint64_t cmd_obj_finalize_total = 0;
    uint64_t cmd_direct_finalize_total = 0;
    uint64_t r02b_win_items = 0, r02b_win_draws = 0;
    uint64_t r02b_win_world_items = 0, r02b_win_world_draws = 0;
    uint64_t r02b_win_queue_items = 0, r02b_win_queue_draws = 0;
    uint64_t r02b_win_shadow_items = 0, r02b_win_shadow_draws = 0;
    uint64_t r02b_win_frames = 0;
    uint64_t r02b_win_obj_fin = 0, r02b_win_dir_fin = 0;
    uint64_t r02b_last_log_us = 0;
    uint64_t prof_obj_fin_us = 0, prof_flush_prep_us = 0, prof_flush_vk_us = 0;
    uint64_t prof_native_begin_us = 0, prof_shadow_us = 0, prof_flushes = 0;
    struct ShadowZSetSlot {
        std::unique_ptr<plume::RenderDescriptorSet> set;
        uint64_t last_vb = 0;
    };
    std::vector<ShadowZSetSlot> shadow_zset_pool;
    std::deque<std::pair<uint64_t, uint64_t>> submission_vblanks; // last vblank recorded per submission
    uint64_t first_uncompleted_vblank = 0;
    std::deque<std::pair<uint64_t, std::shared_ptr<GpuMesh>>> retired_meshes;
    uint64_t vb = 0;
    std::vector<Item> pending;
    Target target{};
    uint64_t strip_color = 0, strip_depth = 0;
    plume::RenderFramebuffer *strip_framebuffer = nullptr;
    // adaptive full-RenderScale shadow accumulation buffer (removes PS2 320x512 cap)
    std::vector<Item> shadow_pending;
    struct DeferredFxItem {
        Target target;
        Item item;
    };
    std::vector<DeferredFxItem> deferred_fx;
    bool draining_deferred_fx = false;
    uint32_t pass_counts[static_cast<size_t>(RenderPassTag::PASS_COUNT)] = {};
    uint64_t pbr_frames = 0;
    uint64_t revert_frames = 0;
    SunView sun_view;
    SunMaps sun_maps;
    bool hybrid_shadow_prepared = false;
    int split_shadow_view = -1;
    Target main_target{};
    bool has_main_target = false;
    bool remaster_3d_seen = false;
    bool remaster_drawn = false;
    uint64_t main_xy = 0;
    int32_t main_sc[4] = {};
    Texture shadow_mask;
    std::unique_ptr<plume::RenderFramebuffer> shadow_fb;
    uint64_t shadow_fb_depth = 0;
    std::unique_ptr<plume::RenderBuffer> quad_buf;
    // The game renders at most four camera views (0x3D1A74). Each stage records
    // at most one copy in a view, even when GS ordering splits a native flush.
    std::array<SceneView, 4> scene_views;
    uint64_t scene_frame = ~0ull;
    bool scene_blit = false;
    uint32_t scene_captures[size_t(SceneStage::Count)] = {}, scene_draws[size_t(SceneStage::Count)] = {};
    uint32_t scene_material_draws[6] = {};
    std::vector<Texture *> uploads;
    std::deque<std::pair<uint32_t, uint64_t>> transient;  // one-draw meshes (id, vblank they arrived)
    // F9 Visual Inspector frame snapshot (populated only while visual_inspector::is_active()).
    struct CachedPickDraw {
        std::shared_ptr<Mesh> cpu;
        PushConstants pc{};
        uint32_t kind = 0;
        uint32_t pipe_key = 0;
        uint8_t bias_tier = 0;
        bool has_depth = true;
        bool alpha_test = false;
        std::string tex_name;
        int32_t sc[4] = {0, 0, 0, 0};
        double gw = 640.0;
        double gh = 448.0;
        uint32_t draw_idx = 0;
        const char *source = "classic_flush";
    };
    struct CachedCookedPass {
        const eod::core::TrackWorld *world = nullptr;
        uint64_t generation = 0;
        double vp_cx[4]{}, vp_cy[4]{}, vp_cz[4]{}, vp_cw[4]{};
        int32_t sx0 = 0, sy0 = 0, sx1 = 639, sy1 = 447;
        double gw = 640.0, gh = 448.0;
        struct Draw {
            uint32_t obj_idx = 0;
            uint32_t part_idx = 0;
            uint32_t tex_idx = UINT32_MAX;
            uint32_t pipe_key = 0;
            uint32_t mode_x = 0;
            uint8_t bias_tier = 0;
            uint32_t draw_idx = 0;
        };
        std::vector<Draw> draws;
    };
    struct PickFrameCache {
        std::vector<CachedPickDraw> draws;
        std::vector<CachedCookedPass> cooked;
        void clear() {
            draws.clear();
            cooked.clear();
        }
        bool empty() const { return draws.empty() && cooked.empty(); }
    };
    std::mutex pick_mtx;
    PickFrameCache pick_frame_cur;
    PickFrameCache pick_frame_last;
};
Renderer g_r;

static std::string format_inspect_tex_name(const Texture *tex) {
    if (!tex) return "white";
    char tbuf[64];
    if (tex->replacement_id != 0)
        std::snprintf(tbuf, sizeof(tbuf), "tex:0x%llx(repl:0x%llx)",
                      (unsigned long long)tex->key, (unsigned long long)tex->replacement_id);
    else
        std::snprintf(tbuf, sizeof(tbuf), "tex:0x%llx", (unsigned long long)tex->key);
    return std::string(tbuf);
}

static bool pick_cached_draw(const Renderer::CachedPickDraw &d, int cap_w, int cap_h,
                             float ndc_x, float ndc_y) {
    if (!d.cpu || d.cpu->indices.size() < 3u) return false;
    const double gx = (double(ndc_x) * 0.5 + 0.5) * d.gw;
    const double gy = (double(ndc_y) * 0.5 + 0.5) * d.gh;
    if (gx < double(d.sc[0]) - 0.5 || gx > double(d.sc[2]) + 1.5 ||
        gy < double(d.sc[1]) - 0.5 || gy > double(d.sc[3]) + 1.5) {
        return false;
    }
    const auto &verts = d.cpu->vertices;
    const auto &idxs = d.cpu->indices;
    auto project_v = [&](const Vertex &v, float out[4]) {
        out[0] = d.pc.cx[0] * v.p[0] + d.pc.cx[1] * v.p[1] + d.pc.cx[2] * v.p[2] + d.pc.cx[3];
        out[1] = d.pc.cy[0] * v.p[0] + d.pc.cy[1] * v.p[1] + d.pc.cy[2] * v.p[2] + d.pc.cy[3];
        out[2] = d.pc.cz[0] * v.p[0] + d.pc.cz[1] * v.p[1] + d.pc.cz[2] * v.p[2] + d.pc.cz[3];
        out[3] = d.pc.cw[0] * v.p[0] + d.pc.cw[1] * v.p[1] + d.pc.cw[2] * v.p[2] + d.pc.cw[3];
    };
    const bool is_hud = (d.kind == KIND_HUD);
    const bool check_depth = d.has_depth && !is_hud;
    bool any_hit = false;
    float best_z = check_depth ? -1.0f : -1e9f;
    float best_w = -1.0f;
    float hud_x0 = 1e9f, hud_y0 = 1e9f, hud_x1 = -1e9f, hud_y1 = -1e9f;
    for (size_t k = 0; k + 2u < idxs.size(); k += 3u) {
        const uint32_t i0 = idxs[k], i1 = idxs[k + 1u], i2 = idxs[k + 2u];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
        float c0[4], c1[4], c2[4];
        project_v(verts[i0], c0);
        project_v(verts[i1], c1);
        project_v(verts[i2], c2);
        if (is_hud) {
            const float *cs[3] = {c0, c1, c2};
            for (const float *c : cs) {
                if (c[3] <= 1e-5f) continue;
                const float sx = ((c[0] / c[3]) * 0.5f + 0.5f) * static_cast<float>(cap_w);
                const float sy = ((c[1] / c[3]) * 0.5f + 0.5f) * static_cast<float>(cap_h);
                hud_x0 = std::min(hud_x0, sx);
                hud_y0 = std::min(hud_y0, sy);
                hud_x1 = std::max(hud_x1, sx);
                hud_y1 = std::max(hud_y1, sy);
            }
        }
        float hz = 0.0f, hw = -1.0f;
        if (visual_inspector::test_projected_triangle(c0, c1, c2, ndc_x, ndc_y, hz, hw, check_depth)) {
            if (!any_hit || hz > best_z) {
                any_hit = true;
                best_z = hz;
                best_w = hw;
            }
        }
    }
    if (!any_hit) return false;
    visual_inspector::InspectHit hit{};
    hit.source = is_hud ? "hud_ui" : d.source;
    hit.depth_ndc = best_z;
    hit.linear_depth_m = best_w;
    hit.draw_submission_index = d.draw_idx;
    hit.kind = visual_inspector::kind_to_string(d.kind);
    hit.tex_name_or_id = d.tex_name;
    hit.pipeline_key = d.pipe_key;
    hit.bias_tier = d.bias_tier;
    visual_inspector::decode_bias_tier(d.bias_tier, hit.depth_bias, hit.depth_bias_clamp, hit.slope_scaled_depth_bias);
    hit.cull_mode = "NONE";
    hit.blend_mode = visual_inspector::decode_pipeline_blend_mode(d.pipe_key);
    hit.alpha_test = d.alpha_test;
    if (is_hud) {
        char wbuf[48];
        std::snprintf(wbuf, sizeof(wbuf), "retail_hud#%u", static_cast<unsigned>(d.draw_idx));
        hit.ui_widget_id = wbuf;
        if (hud_x1 >= hud_x0 && hud_y1 >= hud_y0) {
            hit.ui_rect = {hud_x0, hud_y0, hud_x1, hud_y1};
            hit.has_ui_rect = true;
        }
    }
    visual_inspector::record_hit(std::move(hit), std::source_location::current());
    return true;
}

static void pick_cached_cooked_pass(const Renderer::CachedCookedPass &pass, float ndc_x, float ndc_y) {
    if (!pass.world || pass.world != eod::engine::active_track() ||
        pass.generation != eod::engine::active_generation()) {
        return;
    }
    const double gx = (double(ndc_x) * 0.5 + 0.5) * pass.gw;
    const double gy = (double(ndc_y) * 0.5 + 0.5) * pass.gh;
    if (gx < double(pass.sx0) - 0.5 || gx > double(pass.sx1) + 1.5 ||
        gy < double(pass.sy0) - 0.5 || gy > double(pass.sy1) + 1.5) {
        return;
    }
    const eod::core::TrackWorld *world = pass.world;
    const auto verts = world->file().get<eod::assets::Vertex>(eod::assets::Section::Vertices);
    const auto indices = world->file().get<uint32_t>(eod::assets::Section::Indices);
    for (const auto &d : pass.draws) {
        if (d.obj_idx >= world->world_matrices.size() || d.part_idx >= world->mesh_parts.size()) continue;
        if (d.obj_idx < world->world_aabbs.size()) {
            const auto &bb = world->world_aabbs[d.obj_idx];
            if (bb.max[0] >= bb.min[0] && bb.max[1] >= bb.min[1] && bb.max[2] >= bb.min[2]) {
                float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
                int pos_w = 0;
                for (int ci = 0; ci < 8; ++ci) {
                    const double wx = (ci & 1) ? bb.max[0] : bb.min[0];
                    const double wy = (ci & 2) ? bb.max[1] : bb.min[1];
                    const double wz = (ci & 4) ? bb.max[2] : bb.min[2];
                    const double cw = pass.vp_cw[0] * wx + pass.vp_cw[1] * wy + pass.vp_cw[2] * wz + pass.vp_cw[3];
                    if (cw > 1e-5) {
                        ++pos_w;
                        const float sx = static_cast<float>((pass.vp_cx[0] * wx + pass.vp_cx[1] * wy + pass.vp_cx[2] * wz + pass.vp_cx[3]) / cw);
                        const float sy = static_cast<float>((pass.vp_cy[0] * wx + pass.vp_cy[1] * wy + pass.vp_cy[2] * wz + pass.vp_cy[3]) / cw);
                        min_x = std::min(min_x, sx);
                        max_x = std::max(max_x, sx);
                        min_y = std::min(min_y, sy);
                        max_y = std::max(max_y, sy);
                    }
                }
                if (pos_w == 0) continue;
                if (pos_w == 8 && (ndc_x < min_x - 1e-4f || ndc_x > max_x + 1e-4f ||
                                   ndc_y < min_y - 1e-4f || ndc_y > max_y + 1e-4f)) continue;
            }
        }
        const auto &part = world->mesh_parts[d.part_idx];
        const float *M = world->world_matrices[d.obj_idx].m;
        float cx[4], cy[4], cz[4], cw[4];
        for (int c = 0; c < 4; ++c) {
            const float *col = M + c * 4;
            const double c0 = col[0], c1 = col[1], c2 = col[2], c3 = col[3];
            cx[c] = float(pass.vp_cx[0] * c0 + pass.vp_cx[1] * c1 + pass.vp_cx[2] * c2 + pass.vp_cx[3] * c3);
            cy[c] = float(pass.vp_cy[0] * c0 + pass.vp_cy[1] * c1 + pass.vp_cy[2] * c2 + pass.vp_cy[3] * c3);
            cz[c] = float(pass.vp_cz[0] * c0 + pass.vp_cz[1] * c1 + pass.vp_cz[2] * c2 + pass.vp_cz[3] * c3);
            cw[c] = float(pass.vp_cw[0] * c0 + pass.vp_cw[1] * c1 + pass.vp_cw[2] * c2 + pass.vp_cw[3] * c3);
        }
        auto project_cv = [&](const eod::assets::Vertex &v, float out[4]) {
            out[0] = cx[0] * v.p[0] + cx[1] * v.p[1] + cx[2] * v.p[2] + cx[3];
            out[1] = cy[0] * v.p[0] + cy[1] * v.p[1] + cy[2] * v.p[2] + cy[3];
            out[2] = cz[0] * v.p[0] + cz[1] * v.p[1] + cz[2] * v.p[2] + cz[3];
            out[3] = cw[0] * v.p[0] + cw[1] * v.p[1] + cw[2] * v.p[2] + cw[3];
        };
        bool any_hit = false;
        float best_z = -1.0f;
        float best_w = -1.0f;
        const uint32_t i_end = std::min<uint32_t>(part.first_index + part.index_count, static_cast<uint32_t>(indices.size()));
        for (uint32_t k = part.first_index; k + 2u < i_end; k += 3u) {
            const uint32_t v0 = part.base_vertex + indices[k];
            const uint32_t v1 = part.base_vertex + indices[k + 1u];
            const uint32_t v2 = part.base_vertex + indices[k + 2u];
            if (v0 >= verts.size() || v1 >= verts.size() || v2 >= verts.size()) continue;
            float c0[4], c1[4], c2[4];
            project_cv(verts[v0], c0);
            project_cv(verts[v1], c1);
            project_cv(verts[v2], c2);
            float hz = 0.0f, hw = -1.0f;
            if (visual_inspector::test_projected_triangle(c0, c1, c2, ndc_x, ndc_y, hz, hw, true)) {
                if (!any_hit || hz > best_z) {
                    any_hit = true;
                    best_z = hz;
                    best_w = hw;
                }
            }
        }
        if (!any_hit) continue;
        visual_inspector::InspectHit hit{};
        hit.source = "cooked_world";
        hit.depth_ndc = best_z;
        hit.linear_depth_m = best_w;
        hit.draw_submission_index = d.draw_idx;
        hit.kind = "KIND_WORLD";
        if (d.tex_idx < world->textures.size()) {
            const auto tname = world->str(world->textures[d.tex_idx].name);
            hit.tex_name_or_id = tname.empty() ? ("cooked_tex#" + std::to_string(d.tex_idx)) : std::string(tname);
        } else if (part.material < world->materials.size()) {
            const auto mname = world->str(world->materials[part.material].name);
            hit.tex_name_or_id = mname.empty() ? "white" : std::string(mname);
        } else {
            hit.tex_name_or_id = "white";
        }
        hit.pipeline_key = d.pipe_key;
        hit.bias_tier = d.bias_tier;
        visual_inspector::decode_bias_tier(d.bias_tier, hit.depth_bias, hit.depth_bias_clamp, hit.slope_scaled_depth_bias);
        hit.cull_mode = "NONE";
        hit.blend_mode = visual_inspector::decode_pipeline_blend_mode(d.pipe_key);
        hit.alpha_test = (d.mode_x & M_ATE) != 0;
        visual_inspector::record_hit(std::move(hit), std::source_location::current());
    }
}

static bool repick_visual_inspector_cached() {
    if (!visual_inspector::is_capture_requested()) return false;
    Renderer::PickFrameCache snap;
    {
        std::lock_guard<std::mutex> lk(g_r.pick_mtx);
        if (!g_r.pick_frame_last.empty()) {
            snap = g_r.pick_frame_last;
        } else if (!g_r.pick_frame_cur.empty()) {
            snap = g_r.pick_frame_cur;
        } else {
            return false;
        }
    }
    int cap_px = 0, cap_py = 0, cap_w = 1280, cap_h = 720;
    float ndc_x = 0.0f, ndc_y = 0.0f;
    visual_inspector::capture_query(cap_px, cap_py, cap_w, cap_h, ndc_x, ndc_y);
    visual_inspector::clear_scene_hits();
    for (const auto &d : snap.draws) {
        pick_cached_draw(d, cap_w, cap_h, ndc_x, ndc_y);
    }
    for (const auto &p : snap.cooked) {
        pick_cached_cooked_pass(p, ndc_x, ndc_y);
    }
    visual_inspector::mark_scene_picked();
    return true;
}

// ---- stage R6: material records and the Classic / Modern look (docs/NATIVE_RENDERER.md "Stage R6")
enum : uint32_t {
    C_GENERIC = 0, C_UNLIT = 1, C_PAINT = 2, C_GLASS = 3, C_WATER = 4, C_CHROME = 5,
    C_VFX_FIRE = 6, C_VFX_SMOKE = 7, C_VFX_SPARK = 8,
    C_FOLIAGE = 9, C_GRASS_HAY = 10, C_MASONRY = 11, C_WOOD = 12, C_RUST_METAL = 13, C_INTERIOR = 14
};
enum StockSurface : uint32_t { STOCK_NONE, STOCK_PAINT, STOCK_DIRT, STOCK_RUBBER };
struct Material {
    StockSurface stock = STOCK_NONE;
    std::string map_path;
    std::string id, surface;
    uint32_t cls = C_GENERIC, metal4 = 0, rough4 = 12;
    bool emissive = false, height = false, low = false;
    float conf = 0;
};
struct MatKey {
    uint64_t ik, pk;
    uint32_t w, h;
};
std::vector<Material> g_mats;
std::unordered_map<uint64_t, std::vector<std::pair<MatKey, int32_t>>> g_mat_by_ik;
size_t g_mat_records = 0, g_mat_bound = 0;
std::atomic<uint32_t> g_look_toggles{0};
// statistics: draws drawn in each look, draws with a material, Modern draws whose texture has a
// low-confidence record (the 318 needs_human records)
uint64_t g_draws_textured = 0, g_draws_material = 0, g_draws_all = 0, g_textures_material = 0, g_textures_indexed = 0;
uint64_t g_draws_vfx[3] = {};  // Modern GPU VFX draws: fire, smoke, spark
constexpr uint32_t kMaxVfxVolumeDrawsPerVblank = 256;
uint64_t g_vfx_budget_vb = ~0ull;
uint32_t g_vfx_billboards_this_vb = 0;
uint32_t g_vfx_volume_this_vb = 0;
uint32_t g_vfx_billboard_peak = 0;
uint64_t g_vfx_billboards = 0, g_vfx_budget_fallbacks = 0;
uint64_t g_vfx_volume_draws[5] = {};  // indexed by VfxProfile
uint64_t g_pk_fallback = 0, g_sets_late = 0;
std::map<int32_t, uint32_t> g_low_seen;  // record -> bbox lines logged
float g_sun_world[3] = {0.0f, 1.0f, 0.0f}, g_sun_col[3] = {64, 64, 64};
uint32_t g_sky_top = 0, g_sky_hor = 0;
bool g_sky_seen = false;

// ---- stage R6 A2: EOD_NATIVE_ONLY=1 Plume-side clear state (guardrail row 1) ----
struct OnlyClear {
    bool color = false, depth = false;
    float r = 0, g = 0, b = 0, a = 1, z = 0;
};
std::unordered_map<uint32_t, OnlyClear> g_only_clears;

// ---- stage R6 A2: Native Vulkan GPU Timestamp Timer (guardrail row 8, EOD_GPU_TIMING=1) ----
struct GpuTimer {
    static constexpr uint32_t kRing = 8;
    static constexpr uint32_t kQueries = 64;  // up to 32 native passes per vblank
    struct Slot {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t used = 0;
        uint32_t spans[kQueries / 2] = {};    // bit 0: is_shadow, upper bits: start query index
        uint32_t n_spans = 0;
        uint32_t draws = 0;
        uint64_t vb = 0;
        uint8_t look = 0;
        bool reset_done = false;
        bool pending = false;
    };
    bool enabled = false;
    double ts_period = 1.0;  // nanoseconds per tick
    Slot slots[kRing]{};
    uint32_t cur = 0;
    // Per-look GPU timing accumulators (0 = Classic, 1 = Modern)
    double sum_ms[2] = {}, max_ms[2] = {}, shadow_ms[2] = {};
    uint64_t frames[2] = {}, draws[2] = {};
    // Per-span breakdown (EOD_GPU_PROF=1)
    double span_sum_ms[8] = {};
    uint64_t span_cnt[8] = {};
    uint64_t mf_draws[10] = {};
    uint64_t afail_spec = 0, afail_mixed = 0, afail_other = 0;
};
GpuTimer g_gpu;

void gpu_timer_init() {
    auto env_on = [](const char *k) {
        const char *v = std::getenv(k);
        return v && *v && *v != '0';
    };
    if (!env_on("EOD_GPU_TIMING") && !env_on("EOD_GPU_PROF")) return;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_r.dev->physicalDevice, &props);
    if (!props.limits.timestampComputeAndGraphics || props.limits.timestampPeriod <= 0.0f) return;
    g_gpu.ts_period = (double)props.limits.timestampPeriod;
    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = GpuTimer::kQueries;
    for (uint32_t i = 0; i < GpuTimer::kRing; i++) {
        if (vkCreateQueryPool(g_r.dev->vk, &ci, nullptr, &g_gpu.slots[i].pool) != VK_SUCCESS) {
            for (uint32_t j = 0; j < i; j++) {
                vkDestroyQueryPool(g_r.dev->vk, g_gpu.slots[j].pool, nullptr);
                g_gpu.slots[j].pool = VK_NULL_HANDLE;
            }
            return;
        }
    }
    g_gpu.enabled = true;
    std::fprintf(stderr, "[r6] native Vulkan GPU timer ready (timestampPeriod %.2f ns)\n", g_gpu.ts_period);
}

void gpu_timer_collect_slot(GpuTimer::Slot &s, bool wait) {
    if (!s.pending || !s.pool || s.used == 0) return;
    uint64_t ts[GpuTimer::kQueries]{};
    const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT | (wait ? VK_QUERY_RESULT_WAIT_BIT : 0u);
    if (vkGetQueryPoolResults(g_r.dev->vk, s.pool, 0, s.used, sizeof ts, ts, sizeof(uint64_t), flags) != VK_SUCCESS)
        return;
    double main_ns = 0.0, sh_ns = 0.0;
    for (uint32_t i = 0; i < s.n_spans; i++) {
        const uint32_t q0 = s.spans[i] >> 1;
        const bool is_sh = (s.spans[i] & 1u) != 0;
        if (q0 + 1 < s.used && ts[q0 + 1] >= ts[q0]) {
            const double dt = (double)(ts[q0 + 1] - ts[q0]) * g_gpu.ts_period;
            if (is_sh) sh_ns += dt;
            else main_ns += dt;
            if (i < 8) {
                g_gpu.span_sum_ms[i] += dt / 1e6;
                g_gpu.span_cnt[i]++;
            }
        }
    }
    const double total_ms = (main_ns + sh_ns) / 1e6;
    const double sh_ms = sh_ns / 1e6;
    const int l = s.look ? 1 : 0;
    // Row 8 compares the looks over the same stretch of play: once a toggle has happened, the
    // frames before it (boot, menus, loading, pre-race in one look only) are dropped.
    static bool toggled_once = false;
    if (!toggled_once && g_look_toggles.load(std::memory_order_relaxed)) {
        toggled_once = true;
        for (int k = 0; k < 2; k++) g_gpu.sum_ms[k] = g_gpu.max_ms[k] = g_gpu.shadow_ms[k] = 0.0, g_gpu.frames[k] = g_gpu.draws[k] = 0;
    }
    g_gpu.sum_ms[l] += total_ms;
    g_gpu.shadow_ms[l] += sh_ms;
    g_gpu.max_ms[l] = std::max(g_gpu.max_ms[l], total_ms);
    g_gpu.frames[l]++;
    g_gpu.draws[l] += s.draws;
    EOD_PLOT("native_gpu_us", (int64_t)std::llround(total_ms * 1000.0));
    EOD_PLOT("native_gpu_shadow_us", (int64_t)std::llround(sh_ms * 1000.0));
    if (l) EOD_PLOT("native_gpu_modern_us", (int64_t)std::llround(total_ms * 1000.0));
    else EOD_PLOT("native_gpu_classic_us", (int64_t)std::llround(total_ms * 1000.0));
    s.pending = false;
    s.reset_done = false;
    s.used = 0;
    s.n_spans = 0;
    s.draws = 0;
}

uint32_t gpu_timer_begin(VkCommandBuffer cmd, bool is_shadow, bool modern) {
    if (!g_gpu.enabled) return ~0u;
    GpuTimer::Slot &s = g_gpu.slots[g_gpu.cur];
    if (s.pending) gpu_timer_collect_slot(s, true);
    if (!s.reset_done) {
        vkCmdResetQueryPool(cmd, s.pool, 0, GpuTimer::kQueries);
        s.reset_done = true;
        s.used = 0;
        s.n_spans = 0;
        s.draws = 0;
        s.look = modern ? 1 : 0;
    }
    if (s.used + 2 > GpuTimer::kQueries || s.n_spans >= GpuTimer::kQueries / 2) return ~0u;
    const uint32_t q0 = s.used;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.pool, q0);
    s.spans[s.n_spans++] = (q0 << 1) | (is_shadow ? 1u : 0u);
    s.used += 2;
    return q0;
}

void gpu_timer_end(VkCommandBuffer cmd, uint32_t q0, uint32_t draw_count) {
    if (!g_gpu.enabled || q0 == ~0u) return;
    GpuTimer::Slot &s = g_gpu.slots[g_gpu.cur];
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.pool, q0 + 1);
    s.draws += draw_count;
}

void gpu_timer_end_vblank(uint64_t vb) {
    if (!g_gpu.enabled) return;
    for (uint32_t i = 0; i < GpuTimer::kRing; i++)
        if (g_gpu.slots[i].pending) gpu_timer_collect_slot(g_gpu.slots[i], false);
    GpuTimer::Slot &s = g_gpu.slots[g_gpu.cur];
    if (s.used > 0) {
        s.vb = vb;
        s.pending = true;
        g_gpu.cur = (g_gpu.cur + 1) % GpuTimer::kRing;
    }
}

void load_materials() {
    const char *text = k_material_tsv;
    std::string buf;
    if (const char *path = std::getenv("EOD_MATERIALS")) {  // a regenerated table without a rebuild
        if (FILE *f = std::fopen(path, "rb")) {
            char tmp[65536];
            size_t n;
            while ((n = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.append(tmp, n);
            std::fclose(f);
            text = buf.c_str();
        }
    }
    std::unordered_map<std::string, int32_t> by_id;
    const char *p = text;
    while (*p) {
        const char *e = std::strchr(p, '\n');
        if (!e) e = p + std::strlen(p);
        std::string line(p, e);
        p = *e ? e + 1 : e;
        if (line.empty() || line[0] == '/' || line[0] == 's') continue;
        std::vector<std::string> f;
        size_t a = 0;
        for (;;) {
            const size_t b = line.find('\t', a);
            f.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + 1;
        }
        if (f.size() < 13) continue;
        int32_t idx;
        auto it = by_id.find(f[0]);
        if (it == by_id.end()) {
            Material m;
            m.id = f[0];
            m.surface = f[5];
            const float metal = std::strtof(f[6].c_str(), nullptr), rough = std::strtof(f[7].c_str(), nullptr);
            m.metal4 = (uint32_t)std::lround(std::clamp(metal, 0.0f, 1.0f) * 15.0f);
            m.rough4 = (uint32_t)std::lround(std::clamp(rough, 0.0f, 1.0f) * 15.0f);
            m.height = f[8] != "none";
            m.emissive = f[9] == "1";
            m.conf = std::strtof(f[11].c_str(), nullptr);
            m.low = f[12] == "1";
            const std::string &su = m.surface;
            if (su == "car_paint") m.stock = STOCK_PAINT;
            else if (su == "dirt" || su == "gravel" || su == "mud" || su == "sand") m.stock = STOCK_DIRT;
            else if (su == "rubber") m.stock = STOCK_RUBBER;
            if (su == "fx" || su == "emissive_light" || su == "sky" || su == "backdrop" || su == "crowd_sprite" ||
                su == "fake_shadow" || su == "ui")
                m.cls = C_UNLIT;
            else if (su == "vfx_fire" || su == "vfx_smoke" || su == "vfx_spark") {
                // Modern GPU VFX is on by default since R6 A5 (guardrails 4..8 pass with it);
                // EOD_MODERN_VFX=0 keeps these records unlit fx cards
                static const bool vfx = !std::getenv("EOD_MODERN_VFX") || *std::getenv("EOD_MODERN_VFX") != '0';
                m.cls = !vfx ? C_UNLIT : su == "vfx_fire" ? C_VFX_FIRE : su == "vfx_smoke" ? C_VFX_SMOKE : C_VFX_SPARK;
            }
            else if (su == "car_paint") m.cls = C_PAINT;
            else if (su == "glass") m.cls = C_GLASS, m.rough4 = std::min(m.rough4, 2u);
            else if (su == "water") m.cls = C_WATER, m.rough4 = std::min(m.rough4, 3u);
            else if (su == "chrome" || (su == "metal_bare" && m.metal4 >= 12 && m.rough4 <= 8))
                m.cls = C_CHROME;
            else if (su == "foliage_cutout" || su == "bark") m.cls = C_FOLIAGE;
            else if (su == "grass_ground") m.cls = C_GRASS_HAY;
            else if (su == "concrete" || su == "brick" || su == "rock" || su == "asphalt") m.cls = C_MASONRY;
            else if (su == "wood") m.cls = C_WOOD;
            else if (su == "metal_rusty" || su == "metal_painted" || su == "metal_bare") m.cls = C_RUST_METAL;
            else if (su == "car_interior" || su == "fabric" || su == "plastic") m.cls = C_INTERIOR;
            // Optional column 14 names a linear packed HTX map relative to the custom table.
            if (m.stock != STOCK_NONE && f.size() >= 14 && !f[13].empty() && f[13] != "-") {
                if (const char *table = std::getenv("EOD_MATERIALS"))
                    m.map_path = host_path_utf8(host_path(table).parent_path() /
                                  host_path(f[13]));
            }
            idx = (int32_t)g_mats.size();
            g_mats.push_back(m);
            by_id[f[0]] = idx;
        } else {
            idx = it->second;
        }
        if (f[1] != "-") {
            MatKey k{std::strtoull(f[1].c_str(), nullptr, 16), std::strtoull(f[2].c_str(), nullptr, 16),
                     (uint32_t)std::atoi(f[3].c_str()), (uint32_t)std::atoi(f[4].c_str())};
            auto &v = g_mat_by_ik[k.ik];
            v.push_back({k, idx});
        }
    }
    g_mat_records = g_mats.size();
    std::unordered_set<int32_t> bound;
    for (auto &kv : g_mat_by_ik)
        for (auto &q : kv.second) bound.insert(q.second);
    g_mat_bound = bound.size();
    std::fprintf(stderr, "[r6] material records loaded: %zu (%zu with a runtime texture key); look %s\n", g_mat_records,
                 g_mat_bound, g_config.plume_modern ? "Modern" : "Classic");
}

// Read the original identity once for both material tags and HOSTTEX lookup.
template<class ReadIndex>
MatKey indexed_texture_key(const gs::Env &e, const uint32_t *palette, ReadIndex read_index,
                           std::vector<uint8_t> &plane) {
    const bool eight = e.tpsm == gs::PSMT8 || e.tpsm == gs::PSMT8H;
    g_textures_indexed++;
    plane.resize((size_t)e.tw * e.th);
    for (uint32_t y = 0; y < e.th; y++)
        for (uint32_t x = 0; x < e.tw; x++)
            plane[(size_t)y * e.tw + x] = read_index(x, y, 0);
    return {gs::hosttex::index_key(eight ? 8 : 4, e.tw, e.th, plane.data()),
            gs::hosttex::palette_key(palette, eight ? 256 : 16), e.tw, e.th};
}

int32_t material_of(const MatKey &key) {
    auto it = g_mat_by_ik.find(key.ik);
    if (it == g_mat_by_ik.end()) return -1;
    int32_t any = -1;
    for (const auto &q : it->second) {
        if (q.first.w != key.w || q.first.h != key.h) continue;
        if (q.first.pk == key.pk) return q.second;
        if (any < 0) any = q.second;
    }
    if (any >= 0) g_pk_fallback++;
    return any;
}

// ============================================================================
// LAYER 2A: MATERIAL-BIBLE CALIBRATED FALLBACKS & VERTICAL-SLICE PBR PACK LOADER
// ============================================================================
struct PbrPackEntry {
    uint64_t ik = 0, pk = 0;
    uint32_t w = 0, h = 0;
    std::string tex_name_low;
    std::string bible_class;
    uint32_t packed_orm = 0;
    float normal_str = 0.0f;
    uint8_t uv_clamp = 0u; // 0 = tiling WRAP/WRAP, 3 = atlas/strip CLAMP/CLAMP (Phase 0.1!)
    std::string nrm_path, orm_path, alb_path;
    bool gpu_attempted = false;
    std::unique_ptr<Texture> nrm_tex, orm_tex, alb_tex;
};

std::vector<PbrPackEntry> g_pbr_pack;
std::unordered_map<uint64_t, std::vector<int32_t>> g_pbr_by_ik;
std::unordered_map<std::string, int32_t> g_pbr_by_name;
std::string g_pbr_micro_detail_path;
std::unique_ptr<Texture> g_pbr_micro_detail_tex;
std::unique_ptr<Texture> g_pbr_neutral_detail_tex;
bool g_pbr_micro_detail_attempted = false;
uint64_t g_pbr_pack_bytes = 0;

inline uint32_t pack_orm_u32(float ao, float rough, float metal, float coat) {
    const uint32_t r = uint32_t(std::lround(std::clamp(ao, 0.35f, 1.0f) * 255.0f)) & 255u;
    const uint32_t g = uint32_t(std::lround(std::clamp(rough, 0.08f, 0.98f) * 255.0f)) & 255u;
    const uint32_t b = uint32_t(std::lround(std::clamp(metal, 0.0f, 1.0f) * 255.0f)) & 255u;
    const uint32_t a = uint32_t(std::lround(std::clamp(coat, 0.0f, 1.0f) * 255.0f)) & 255u;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

inline float u32_as_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t pbr_bible_orm_for_material(const Material *mat, bool is_car_body, std::string_view name_low) {
    // Filament / Frostbite Material Bible bands (pbr_layer2a_spec.md Bucket 2)
    if (!name_low.empty()) {
        if (name_low.find("bale") != std::string_view::npos || name_low.find("hay") != std::string_view::npos ||
            name_low.find("straw") != std::string_view::npos)
            return pack_orm_u32(1.0f, 0.93f, 0.0f, 0.0f);
        if (name_low.find("tire") != std::string_view::npos || name_low.find("tread") != std::string_view::npos ||
            name_low.find("rubber") != std::string_view::npos)
            return pack_orm_u32(1.0f, 0.86f, 0.0f, 0.0f);
        if (name_low.find("chrome") != std::string_view::npos || name_low.find("bumper") != std::string_view::npos)
            return pack_orm_u32(1.0f, 0.24f, 1.00f, 0.0f);
        if (name_low.find("fig-8") != std::string_view::npos || name_low.find("dirt") != std::string_view::npos ||
            name_low.find("mud") != std::string_view::npos)
            return pack_orm_u32(1.0f, 0.90f, 0.0f, 0.0f);
    }
    if (mat) {
        const std::string_view su = mat->surface;
        if (su == "car_paint")     return pack_orm_u32(1.0f, 0.62f, 0.00f, 0.05f);
        if (su == "chrome")        return pack_orm_u32(1.0f, 0.24f, 1.00f, 0.00f);
        if (su == "metal_bare")    return (mat->metal4 >= 12u && mat->rough4 <= 8u)
                                              ? pack_orm_u32(1.0f, 0.26f, 1.00f, 0.00f)
                                              : pack_orm_u32(1.0f, 0.44f, 1.00f, 0.00f);
        if (su == "metal_rusty")   return pack_orm_u32(1.0f, 0.84f, 0.00f, 0.00f);
        if (su == "metal_painted") return pack_orm_u32(1.0f, 0.64f, 0.00f, 0.04f);
        if (su == "rubber")        return pack_orm_u32(1.0f, 0.86f, 0.00f, 0.00f);
        if (su == "dirt" || su == "mud" || su == "gravel" || su == "sand" || su == "grass" || su == "grass_ground")
            return pack_orm_u32(1.0f, 0.90f, 0.00f, 0.00f);
        if (su == "hay" || su == "straw") return pack_orm_u32(1.0f, 0.93f, 0.00f, 0.00f);
        if (su == "concrete" || su == "brick" || su == "rock" || su == "asphalt" || su == "wood" || su == "bark" || su == "foliage_cutout")
            return pack_orm_u32(1.0f, 0.88f, 0.00f, 0.00f);
        if (su == "glass")         return pack_orm_u32(1.0f, 0.14f, 0.00f, 0.00f);
        if (su == "car_interior" || su == "fabric" || su == "plastic" || su == "sign_decal")
            return pack_orm_u32(1.0f, 0.86f, 0.00f, 0.00f);
    }
    return is_car_body ? pack_orm_u32(1.0f, 0.62f, 0.00f, 0.05f) : pack_orm_u32(1.0f, 0.88f, 0.00f, 0.00f);
}

void load_pbr_pack() {
    g_pbr_pack.clear();
    g_pbr_by_ik.clear();
    g_pbr_by_name.clear();
    std::vector<std::filesystem::path> candidates;
    if (const char *env = std::getenv("EOD_PBR_PACK"); env && *env) {
        std::filesystem::path p = host_path(env);
        if (std::filesystem::is_directory(p)) p /= "manifest.tsv";
        candidates.push_back(p);
    }
    candidates.push_back(std::filesystem::path("assets/pbr_pack/manifest.tsv"));
    candidates.push_back(std::filesystem::path("../assets/pbr_pack/manifest.tsv"));
    std::filesystem::path manifest_path;
    for (const auto &c : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(c, ec)) {
            manifest_path = c;
            break;
        }
    }
    if (manifest_path.empty()) return;
    const std::string path_utf8 = host_path_utf8(manifest_path);
    std::unique_ptr<FILE, decltype(&std::fclose)> f(host_fopen(path_utf8.c_str(), "rb"), &std::fclose);
    if (!f) return;
    std::string text;
    char buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f.get())) > 0) text.append(buf, n);
    const std::filesystem::path base_dir = manifest_path.parent_path();
    {
        std::error_code ec;
        const auto md = base_dir / "world_micro_detail.htx";
        if (std::filesystem::is_regular_file(md, ec)) g_pbr_micro_detail_path = host_path_utf8(md);
    }
    const char *p = text.c_str();
    while (*p) {
        const char *e = std::strchr(p, '\n');
        if (!e) e = p + std::strlen(p);
        std::string line(p, e);
        p = *e ? e + 1 : e;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        size_t a = 0;
        for (;;) {
            const size_t b = line.find('\t', a);
            cols.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + 1;
        }
        if (cols.size() < 13) continue;
        PbrPackEntry pe{};
        pe.ik = (cols[0] != "-") ? std::strtoull(cols[0].c_str(), nullptr, 16) : 0ull;
        pe.pk = (cols[1] != "-") ? std::strtoull(cols[1].c_str(), nullptr, 16) : 0ull;
        pe.w = uint32_t(std::atoi(cols[2].c_str()));
        pe.h = uint32_t(std::atoi(cols[3].c_str()));
        pe.tex_name_low = cols[4];
        for (char &ch : pe.tex_name_low) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
        pe.bible_class = cols[5];
        const float rough = std::strtof(cols[6].c_str(), nullptr);
        const float metal = std::strtof(cols[7].c_str(), nullptr);
        const float coat = std::strtof(cols[8].c_str(), nullptr);
        pe.packed_orm = pack_orm_u32(1.0f, rough, metal, coat);
        pe.normal_str = std::clamp(std::strtof(cols[9].c_str(), nullptr), 0.0f, 1.0f);
        if (cols[10] != "-") pe.nrm_path = host_path_utf8(base_dir / host_path(cols[10]));
        if (cols[11] != "-") pe.orm_path = host_path_utf8(base_dir / host_path(cols[11]));
        if (cols[12] != "-") pe.alb_path = host_path_utf8(base_dir / host_path(cols[12]));
        if (cols.size() >= 14) pe.uv_clamp = uint8_t(std::atoi(cols[13].c_str()) & 3);
        const int32_t idx = int32_t(g_pbr_pack.size());
        g_pbr_pack.push_back(std::move(pe));
        if (g_pbr_pack[size_t(idx)].ik != 0ull) g_pbr_by_ik[g_pbr_pack[size_t(idx)].ik].push_back(idx);
        if (!g_pbr_pack[size_t(idx)].tex_name_low.empty() && g_pbr_pack[size_t(idx)].tex_name_low != "-") {
            g_pbr_by_name.try_emplace(g_pbr_pack[size_t(idx)].tex_name_low, idx);
        }
    }
    std::fprintf(stderr, "[pbr-2a] loaded %zu vertical-slice PBR pack entries from %s\n",
                 g_pbr_pack.size(), path_utf8.c_str());
}

int32_t find_pbr_pack_entry(uint64_t ik, uint64_t pk, uint32_t w, uint32_t h, std::string_view name_low) {
    if (ik != 0ull) {
        if (auto it = g_pbr_by_ik.find(ik); it != g_pbr_by_ik.end()) {
            int32_t fallback = -1;
            for (int32_t idx : it->second) {
                const auto &e = g_pbr_pack[size_t(idx)];
                if (e.w == w && e.h == h) {
                    if (e.pk == pk) return idx;
                    if (fallback < 0) fallback = idx;
                }
            }
            if (fallback >= 0) return fallback;
        }
    }
    if (!name_low.empty()) {
        if (auto it = g_pbr_by_name.find(std::string(name_low)); it != g_pbr_by_name.end()) return it->second;
    }
    return -1;
}

uint8_t *prepare_upload(Texture &t, uint32_t w, uint32_t h, uint32_t mip_count);

uint8_t *prepare_upload_bc7(Texture &t, uint32_t w, uint32_t h, uint32_t mip_count);

std::unique_ptr<Texture> load_pbr_htx_file(const std::string &path) {
    if (path.empty()) return nullptr;
    std::unique_ptr<FILE, decltype(&std::fclose)> file(host_fopen(path.c_str(), "rb"), &std::fclose);
    uint8_t bytes[gs::hosttex::kHtxHeaderBytes];
    if (!file || std::fseek(file.get(), 0, SEEK_END) != 0) return nullptr;
    const long length = std::ftell(file.get());
    std::rewind(file.get());
    if (length < long(sizeof(bytes)) || std::fread(bytes, 1, sizeof(bytes), file.get()) != sizeof(bytes)) return nullptr;

    // Phase 4A: Native Hardware BC7 (EODHTX2) support — 4x smaller on disk & VRAM!
    const bool is_bc7 = (std::memcmp(bytes, "EODHTX2", 7) == 0 && bytes[7] == 1u);
    if (is_bc7) {
        const uint32_t w = uint32_t(bytes[8]) | (uint32_t(bytes[9]) << 8);
        const uint32_t h = uint32_t(bytes[10]) | (uint32_t(bytes[11]) << 8);
        const uint32_t levels = uint32_t(bytes[12]);
        if (!w || !h || !levels || levels > 12u) return nullptr;
        constexpr uint64_t kPbrBudgetBytes = 1536ull << 20;
        if (g_pbr_pack_bytes + uint64_t(length) > kPbrBudgetBytes) return nullptr;
        auto tex = std::make_unique<Texture>();
        uint8_t *dst = prepare_upload_bc7(*tex, w, h, levels);
        if (!dst) return nullptr;
        bool complete = true;
        for (uint32_t level = 0; level < levels && complete; ++level) {
            const uint32_t lw = std::max(1u, w >> level);
            const uint32_t lh = std::max(1u, h >> level);
            const uint32_t bx = (lw + 3u) / 4u;
            const uint32_t by = (lh + 3u) / 4u;
            const uint32_t bx_pad = (bx + 15u) & ~15u;
            const uint32_t src_row = bx * 16u;
            const uint32_t dst_row = bx_pad * 16u;
            for (uint32_t ty = 0; ty < by && complete; ++ty) {
                complete = std::fread(dst + tex->offset[level] + size_t(ty) * dst_row, 1, src_row, file.get()) == src_row;
            }
        }
        tex->staging->unmap();
        if (!complete) return nullptr;
        tex->pending_upload = true;
        g_pbr_pack_bytes += tex->bytes;
        g_r.uploads.push_back(tex.get());
        return tex;
    }

    gs::hosttex::HtxHeader header{};
    std::string why;
    if (!gs::hosttex::parse_htx_header(bytes, size_t(length), header, why)) {
        std::fprintf(stderr, "[pbr-2a] invalid HTX %s: %s\n", path.c_str(), why.c_str());
        return nullptr;
    }
    constexpr uint64_t kPbrBudgetBytes = 1536ull << 20;
    if (g_pbr_pack_bytes + uint64_t(length) > kPbrBudgetBytes) return nullptr;
    auto tex = std::make_unique<Texture>();
    uint8_t *dst = prepare_upload(*tex, header.width, header.height, header.levels);
    if (!dst) return nullptr;
    bool complete = true;
    for (uint32_t level = 0; level < header.levels && complete; ++level) {
        const uint32_t row = 4u * std::max(1u, uint32_t(header.width) >> level);
        const uint32_t height = std::max(1u, uint32_t(header.height) >> level);
        for (uint32_t y = 0; y < height && complete; ++y)
            complete = std::fread(dst + tex->offset[level] + size_t(y) * ((row + 255u) & ~255u),
                                  1, row, file.get()) == row;
    }
    tex->staging->unmap();
    if (!complete) return nullptr;
    tex->pending_upload = true;
    g_pbr_pack_bytes += tex->bytes;
    g_r.uploads.push_back(tex.get());
    return tex;
}

PbrPackEntry *ensure_pbr_pack_gpu(int32_t idx) {
    if (idx < 0 || size_t(idx) >= g_pbr_pack.size()) return nullptr;
    auto &pe = g_pbr_pack[size_t(idx)];
    if (!pe.gpu_attempted) {
        pe.gpu_attempted = true;
        if (!pe.nrm_path.empty()) pe.nrm_tex = load_pbr_htx_file(pe.nrm_path);
        if (!pe.orm_path.empty()) pe.orm_tex = load_pbr_htx_file(pe.orm_path);
        if (!pe.alb_path.empty()) pe.alb_tex = load_pbr_htx_file(pe.alb_path);
        if (pe.nrm_tex || pe.orm_tex || pe.alb_tex) {
            std::fprintf(stderr, "[pbr-2a] resident %s (%s) nrm=%d orm=%d alb=%d (total %.1f MB)\n",
                         pe.tex_name_low.c_str(), pe.bible_class.c_str(),
                         pe.nrm_tex != nullptr, pe.orm_tex != nullptr, pe.alb_tex != nullptr,
                         double(g_pbr_pack_bytes) / (1024.0 * 1024.0));
        }
    }
    return &pe;
}

plume::RenderDescriptorSetDesc gbuf_pbr_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::TEXTURE, 0, 1},
        {plume::RenderDescriptorRangeType::SAMPLER, 1, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 2, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 3, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 4);
}

// Pre-create all 4 clamp-mode G-Buffer PBR descriptor sets at texture/track load time
// so Pass 1B NEVER calls host_fopen, fread, or createDescriptorSet mid-frame!
void prewarm_pbr_texture(Texture *t) {
    if (!t || t->pbr_pack_idx < 0 || !g_r.dev) return;
    PbrPackEntry *pe = ensure_pbr_pack_gpu(t->pbr_pack_idx);
    if (!pe) return;
    t->pbr_packed_orm = pe->packed_orm;
    if (!pe->nrm_tex && !pe->orm_tex) return;
    const auto sampled = plume::RenderTextureLayout::SHADER_READ;
    for (uint32_t slot = 0; slot < 4u; ++slot) {
        if (t->gbuf_pbr_sets[slot]) continue;
        auto ds = g_r.dev->createDescriptorSet(gbuf_pbr_desc());
        if (!ds) continue;
        const uint32_t samp = 8u | ((slot & 1u) ? 2u : 0u) | ((slot & 2u) ? 4u : 0u);
        ds->setTexture(0, t->tex ? t->tex.get() : g_r.white.tex.get(), sampled);
        ds->setSampler(1, g_r.samplers[samp].get());
        ds->setTexture(2, pe->nrm_tex ? pe->nrm_tex->tex.get() : g_r.white.tex.get(), sampled);
        ds->setTexture(3, pe->orm_tex ? pe->orm_tex->tex.get() : g_r.white.tex.get(), sampled);
        t->gbuf_pbr_sets[slot] = std::move(ds);
    }
}

// Hot-path lookup ONLY: zero disk I/O and zero descriptor allocation during rendering!
plume::RenderDescriptorSet *gbuf_pbr_set(Texture *t, uint8_t clamp_mask, uint32_t &out_flags) {
    out_flags = 0u;
    if (!t || t->pbr_pack_idx < 0 || size_t(t->pbr_pack_idx) >= g_pbr_pack.size()) return nullptr;
    const auto &pe = g_pbr_pack[size_t(t->pbr_pack_idx)];
    if (!pe.nrm_tex && !pe.orm_tex) return nullptr;
    const uint32_t slot = uint32_t(clamp_mask) & 3u;
    auto &ds = t->gbuf_pbr_sets[slot];
    if (!ds || !static_cast<plume::VulkanDescriptorSet *>(ds.get())->vk) return nullptr;
    const uint32_t nstr8 = uint32_t(std::lround(pe.normal_str * 255.0f)) & 255u;
    out_flags = (pe.orm_tex ? 1u : 0u) | (pe.nrm_tex ? 2u : 0u) | (nstr8 << 8u);
    return ds.get();
}

bool ensure_sun_maps();

enum ModernFastVariant : uint32_t {
    MF_NONE = 0,
    MF_OPAQUE = 1,
    MF_SCENE_OPAQUE = 2,
    MF_WATER_OPAQUE = 3,
    MF_UNLIT_OPAQUE = 4,
    MF_PBR_ATE = 5,
    MF_SCENE_ATE = 6,
    MF_UNLIT_ATE = 7,
    MF_DEPTH_ONLY = 8,
};

// Specialize only textured, non-emissive PBR draws. The few class/height/metal
// combinations are shared across all texture identities and roughness values.
uint32_t lit_material_key(uint32_t variant, const PushConstants &pc) {
    if (variant != MF_OPAQUE && variant != MF_PBR_ATE &&
        variant != MF_SCENE_OPAQUE && variant != MF_SCENE_ATE)
        return 0;
    const uint32_t mz = pc.mode[2], cls = (mz >> 27) & 15u;
    if (!(pc.mode[0] & M_TME) || (mz & (1u << 24)) || cls == C_UNLIT || (cls >= C_VFX_FIRE && cls <= C_VFX_SPARK))
        return 0;
    return 1 + (cls | ((mz >> 25) & 1u) << 4 | uint32_t(((mz >> 16) & 15u) != 0) << 5);
}

uint64_t modern_pipeline_id(uint32_t key, uint32_t variant, uint32_t material) {
    return uint64_t(material) << 40 | uint64_t(variant) << 32 | key;
}

plume::RenderPipeline *modern_fast_pipeline(uint32_t key, uint32_t variant, uint32_t material) {
    if (!g_r.modern_fast.ready || variant == MF_NONE) return nullptr;
    const uint64_t map_key = modern_pipeline_id(key, variant, material);
    auto &slot = g_r.modern_fast.pipelines[map_key];
    if (slot) return slot.get();
    plume::RenderShader *ps = nullptr;
    switch (variant) {
    case MF_OPAQUE: ps = g_r.modern_fast.ps_opaque.get(); break;
    case MF_SCENE_OPAQUE: ps = g_r.modern_fast.ps_scene_opaque.get(); break;
    case MF_WATER_OPAQUE: ps = g_r.modern_fast.ps_water_opaque.get(); break;
    case MF_UNLIT_OPAQUE: ps = g_r.modern_fast.ps_unlit_opaque.get(); break;
    case MF_PBR_ATE: ps = g_r.modern_fast.ps_pbr_ate.get(); break;
    case MF_SCENE_ATE: ps = g_r.modern_fast.ps_scene_ate.get(); break;
    case MF_UNLIT_ATE: ps = g_r.modern_fast.ps_unlit_ate.get(); break;
    case MF_DEPTH_ONLY: ps = g_r.modern_fast.ps_depth_only.get(); break;
    default: return nullptr;
    }
    const uint32_t blend = key & 15, zfunc = (key >> 4) & 3, mask = (key >> 8) & 15;
    const uint32_t cull = (key >> 12) & 3;
    const bool zwrite = (key >> 6) & 1, depth = (key >> 7) & 1, blend_alpha = (key >> 14) & 1;
    const plume::RenderInputSlot in(0, sizeof(Vertex));
    const plume::RenderInputElement el[] = {
        plume::RenderInputElement("POSITION", 0, 0, plume::RenderFormat::R32G32B32_FLOAT, 0, 0),
        plume::RenderInputElement("TEXCOORD", 0, 1, plume::RenderFormat::R32G32_FLOAT, 0, 12),
        plume::RenderInputElement("NORMAL", 0, 2, plume::RenderFormat::R8G8B8A8_SINT, 0, 20),
        plume::RenderInputElement("COLOR", 0, 3, plume::RenderFormat::R8G8B8A8_UNORM, 0, 24)};
    plume::RenderGraphicsPipelineDesc d;
    d.pipelineLayout = g_r.scene.layout();
    d.vertexShader = g_r.modern_fast.vs_modern.get();
    d.pixelShader = ps;
    const plume::RenderSpecConstant material_constant(0, material - 1);
    if (material) {
        d.specConstants = &material_constant;
        d.specConstantsCount = 1;
    }
    d.inputSlots = &in;
    d.inputSlotsCount = 1;
    d.inputElements = el;
    d.inputElementsCount = 4;
    d.primitiveTopology = plume::RenderPrimitiveTopology::TRIANGLE_LIST;
    d.cullMode = cull == 1 ? plume::RenderCullMode::BACK : cull == 2 ? plume::RenderCullMode::FRONT : plume::RenderCullMode::NONE;
    d.depthClipEnabled = (key & K_NOCLIP) == 0;
    d.renderTargetCount = 1;
    d.renderTargetFormat[0] = plume::RenderFormat::R8G8B8A8_UNORM;
    if (depth) {
        d.depthTargetFormat = plume::RenderFormat::D32_FLOAT;
        d.depthEnabled = true;
        d.depthWriteEnabled = zwrite;
        d.depthFunction = zfunc == 0   ? plume::RenderComparisonFunction::ALWAYS
                          : zfunc == 1 ? plume::RenderComparisonFunction::GREATER_EQUAL
                          : zfunc == 2 ? plume::RenderComparisonFunction::GREATER
                                       : plume::RenderComparisonFunction::NEVER;
    }
    using B = plume::RenderBlend;
    using O = plume::RenderBlendOperation;
    plume::RenderBlendDesc &b = d.renderTargetBlend[0];
    b.blendEnabled = blend != B_OPAQUE;
    b.blendOp = (blend == B_REVSUB || blend == B_SHADOW) ? O::REV_SUBTRACT : O::ADD;
    if (key & K_GENERIC) {
        const bool cd = (key & K_CDST) != 0;
        auto factor = [&](uint32_t f) {
            switch (f & 3) {
            case 0: return B::ZERO;
            case 1: return B::ONE;
            case 2: return cd ? B::DEST_ALPHA : B::SRC1_ALPHA;
            default: return cd ? B::INV_DEST_ALPHA : B::INV_SRC1_ALPHA;
            }
        };
        const uint32_t sf = (key >> 16) & 3, df = (key >> 18) & 3, op = (key >> 20) & 3;
        b.blendEnabled = !(sf == 1 && df == 0 && op == 0);
        b.srcBlend = factor(sf);
        b.dstBlend = factor(df);
        b.blendOp = op == 1 ? O::SUBTRACT : op == 2 ? O::REV_SUBTRACT : O::ADD;
    } else {
        switch (blend) {
        case B_MIX: b.srcBlend = B::SRC1_ALPHA, b.dstBlend = B::INV_SRC1_ALPHA; break;
        case B_ADD: b.srcBlend = B::SRC1_ALPHA, b.dstBlend = B::ONE; break;
        case B_REVSUB: b.srcBlend = B::SRC1_ALPHA, b.dstBlend = B::ONE; break;
        case B_SCALE: b.srcBlend = B::SRC1_ALPHA, b.dstBlend = B::ZERO; break;
        case B_DST_ADD: b.srcBlend = B::ONE, b.dstBlend = B::SRC1_ALPHA; break;
        case B_INV_MIX: b.srcBlend = B::INV_SRC1_ALPHA, b.dstBlend = B::SRC1_ALPHA; break;
        case B_KEEP: b.srcBlend = B::ZERO, b.dstBlend = B::ONE; break;
        case B_SHADOW: b.srcBlend = B::ONE, b.dstBlend = B::INV_SRC1_ALPHA; break;
        default: b.srcBlend = B::ONE, b.dstBlend = B::ZERO; break;
        }
    }
    if (blend_alpha) {
        b.srcBlendAlpha = B::ONE;
        b.dstBlendAlpha = B::ONE;
        b.blendOpAlpha = b.blendOp;
    } else {
        b.srcBlendAlpha = B::ONE;
        b.dstBlendAlpha = B::ZERO;
        b.blendOpAlpha = O::ADD;
    }
    if (key & K_STRAIGHT_ALPHA) b = plume::RenderBlendDesc::AlphaBlend();
    b.renderTargetWriteMask = (uint8_t)mask;
    slot = g_r.dev->createGraphicsPipeline(d);
    if (slot && !static_cast<plume::VulkanGraphicsPipeline *>(slot.get())->vk) slot.reset();
    return slot.get();
}

bool init() {
    if (g_r.tried) return g_r.ok;
    g_r.tried = true;
#ifdef EOD_HW_SELECT
    if (!gs::hw::vulkan_active()) {
        std::fprintf(stderr, "[native] needs the Vulkan renderer: the GS draws everything\n");
        return false;
    }
#endif
    auto *dev = static_cast<plume::VulkanDevice *>(plume_device::render_device());
    if (!dev) {
        std::fprintf(stderr, "[native] no plume device (EOD_PLUME=0?): the GS draws everything\n");
        return false;
    }
    g_r.dev = dev;
    const auto supports_blit = [dev](VkFormat format) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(dev->physicalDevice, format, &props);
        constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        return (props.optimalTilingFeatures & required) == required;
    };
    g_r.scene_blit = supports_blit(VK_FORMAT_R8G8B8A8_UNORM) && supports_blit(VK_FORMAT_D32_SFLOAT);
    VkPhysicalDeviceFloatControlsProperties float_controls{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceProperties2 gpu_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    gpu_properties.pNext = &float_controls;
    vkGetPhysicalDeviceProperties2(dev->physicalDevice, &gpu_properties);
    g_r.static_queue_projection = gpu_properties.properties.apiVersion >= VK_API_VERSION_1_2 &&
                                  float_controls.shaderSignedZeroInfNanPreserveFloat32;
    g_r.queue = dev->createCommandQueue(plume::RenderCommandListType::DIRECT);
    if (g_r.queue) g_r.list = g_r.queue->createCommandList();
    if (!g_r.list || !g_r.scene.initialize(*dev)) {
        std::fprintf(stderr, "[native] plume setup failed: the GS draws everything\n");
        return false;
    }
    const uint32_t prewarmed = g_r.scene.prewarm_classic_pipelines(g_config.plume_modern);
    uint32_t prewarmed_hdr = 0;
    if (g_r.scene_hdr.initialize(*dev, plume::RenderFormat::R16G16B16A16_FLOAT, true)) {
        prewarmed_hdr = g_r.scene_hdr.prewarm_hdr_fx_pipelines();
    }
    LOG(LOG_CORE, "[R02B_PSO] prewarmed %u Classic + %u HDR-FX pipelines at init (total=%zu)",
        prewarmed, prewarmed_hdr, g_r.scene.size() + g_r.scene_hdr.size());
    visual_inspector::set_repick_callback(repick_visual_inspector_cached);
    float environment[8]{};
    if (const auto *authored = environment_override()) {
        std::copy(authored->fog_color.begin(), authored->fog_color.end(), environment);
        environment[4] = authored->fog_start;
        environment[5] = authored->fog_end;
        environment[6] = authored->fog_density;
        environment[7] = authored->ambient_intensity;
    }
    g_r.environment_buffer = dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(sizeof environment, plume::RenderBufferFlag::CONSTANT));
    g_r.environment_set = dev->createDescriptorSet(environment_desc());
    if (!g_r.environment_buffer || !g_r.environment_set) return false;
    void *mapped = g_r.environment_buffer->map();
    if (!mapped) return false;
    std::memcpy(mapped, environment, sizeof environment);
    g_r.environment_buffer->unmap();
    g_r.environment_set->setBuffer(0, g_r.environment_buffer.get(), sizeof environment);
    // the Modern look's samplers (8..15): trilinear, 16x anisotropic (clamped to device limit),
    // every level the texture holds; bit 1 / 2 the GS CLAMP.WMS / WMT (clamp, else repeat)
    const char *aniso_env = std::getenv("EOD_MODERN_ANISO");
    const uint32_t want_aniso = (aniso_env && *aniso_env) ? std::clamp<uint32_t>((uint32_t)std::atoi(aniso_env), 1u, 16u) : 16u;
    const uint32_t max_aniso = std::clamp<uint32_t>(
        (uint32_t)std::floor(gpu_properties.properties.limits.maxSamplerAnisotropy), 1u, want_aniso);
    for (uint32_t i = 8; i < 16; i++) {
        plume::RenderSamplerDesc s;
        s.minFilter = s.magFilter = plume::RenderFilter::LINEAR;
        s.mipmapMode = plume::RenderMipmapMode::LINEAR;
        s.addressU = (i & 2) ? plume::RenderTextureAddressMode::CLAMP : plume::RenderTextureAddressMode::WRAP;
        s.addressV = (i & 4) ? plume::RenderTextureAddressMode::CLAMP : plume::RenderTextureAddressMode::WRAP;
        s.addressW = plume::RenderTextureAddressMode::CLAMP;
        s.anisotropyEnabled = max_aniso > 1u;
        s.maxAnisotropy = max_aniso;
        g_r.samplers[i] = dev->createSampler(s);
    }
    load_materials();
    load_pbr_pack();
    g_r.modern_fast.vs_modern = dev->createShader(k_native_vs_modern, sizeof k_native_vs_modern, "vs_modern", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_opaque = dev->createShader(k_native_ps_modern_opaque, sizeof k_native_ps_modern_opaque, "ps_modern_opaque", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_scene_opaque = dev->createShader(k_native_ps_modern_scene_opaque, sizeof k_native_ps_modern_scene_opaque, "ps_modern_scene_opaque", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_water_opaque = dev->createShader(k_native_ps_modern_water_opaque, sizeof k_native_ps_modern_water_opaque, "ps_modern_water_opaque", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_unlit_opaque = dev->createShader(k_native_ps_modern_unlit_opaque, sizeof k_native_ps_modern_unlit_opaque, "ps_modern_unlit_opaque", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_pbr_ate = dev->createShader(k_native_ps_modern_pbr_ate, sizeof k_native_ps_modern_pbr_ate, "ps_modern_pbr_ate", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_scene_ate = dev->createShader(k_native_ps_modern_scene_ate, sizeof k_native_ps_modern_scene_ate, "ps_modern_scene_ate", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_unlit_ate = dev->createShader(k_native_ps_modern_unlit_ate, sizeof k_native_ps_modern_unlit_ate, "ps_modern_unlit_ate", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ps_depth_only = dev->createShader(k_native_ps_modern_depth_only, sizeof k_native_ps_modern_depth_only, "ps_modern_depth_only", plume::RenderShaderFormat::SPIRV);
    g_r.modern_fast.ready = g_r.modern_fast.vs_modern && g_r.modern_fast.ps_opaque &&
                            g_r.modern_fast.ps_scene_opaque && g_r.modern_fast.ps_water_opaque &&
                            g_r.modern_fast.ps_unlit_opaque && g_r.modern_fast.ps_pbr_ate &&
                            g_r.modern_fast.ps_scene_ate && g_r.modern_fast.ps_unlit_ate &&
                            g_r.modern_fast.ps_depth_only;
    for (uint32_t i = 0; i < 8; i++) {
        plume::RenderSamplerDesc s;
        s.minFilter = s.magFilter = (i & 1) ? plume::RenderFilter::LINEAR : plume::RenderFilter::NEAREST;
        s.mipmapMode = plume::RenderMipmapMode::NEAREST;
        s.addressU = (i & 2) ? plume::RenderTextureAddressMode::CLAMP : plume::RenderTextureAddressMode::WRAP;
        s.addressV = (i & 4) ? plume::RenderTextureAddressMode::CLAMP : plume::RenderTextureAddressMode::WRAP;
        s.addressW = plume::RenderTextureAddressMode::CLAMP;
        s.maxLOD = 0;
        g_r.samplers[i] = dev->createSampler(s);
    }
    // 1x1 texture for untextured objects (the set layout has a texture)
    g_r.white.tex = dev->createTexture(plume::RenderTextureDesc::Texture2D(1, 1, 1, plume::RenderFormat::R8G8B8A8_UNORM));
    g_r.white.staging = dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(256));
    const uint32_t px = 0x80808080u;
    std::memcpy(g_r.white.staging->map(), &px, 4);
    g_r.white.staging->unmap();
    g_r.white.w = g_r.white.h = 1;
    g_r.white.pending_upload = true;
    g_r.uploads.push_back(&g_r.white);
    gpu_timer_init();
    g_r.ok.store(true, std::memory_order_release);
    std::fprintf(stderr, "[native] plume renderer ready (%s)\n", dev->description.name.c_str());
    return true;
}

plume::RenderDescriptorSet *texture_set(Texture *t, uint32_t sampler) {
    auto make = [&](uint32_t i) {
        auto &s = t->sets[i];
        if (!s) {
            s = g_r.dev->createDescriptorSet(texture_desc());
            s->setTexture(0, t->tex.get(), plume::RenderTextureLayout::SHADER_READ);
            s->setSampler(1, g_r.samplers[i].get());
            const Texture *map = t->stock_map ? t->stock_map : &g_r.white;
            s->setTexture(2, map->tex.get(), plume::RenderTextureLayout::SHADER_READ);
        }
        return s.get();
    };
    // stage R6: a texture's Modern sets (8..15, one per CLAMP.WMS / WMT pair: the Modern look
    // addresses with the sampler) are made with its first set, so a look toggle creates none (P5)
    if (g_look_toggles.load() && !t->sets[sampler] && t->sets[0] && t->sets[8]) g_sets_late++;  // P5: must stay 0
    if (t != &g_r.shadow_mask && !t->sets[sampler]) {
        for (uint32_t i = sampler >= 8 ? 0 : 8; i < 16; i += 2) make(i == 0 ? 0 : i);  // and the Classic set 0
        if (sampler >= 8) {
            // Also pre-warm Classic linear mip-0 car body samplers (1,3,5,7) so look toggles stay late-free.
            for (uint32_t i = 1; i < 8; i += 2) make(i);
        }
    }
    return make(sampler);
}

// One texel of the next mip level: the rounded mean of the 2x2 (or 2x1 / 1x2 at a 1-wide edge)
// texels under it in the level above (RGBA8 rows of `row` bytes).
uint32_t box_texel(const uint8_t *above, uint32_t row, uint32_t aw, uint32_t ah, uint32_t u, uint32_t v) {
    const uint32_t x0 = std::min(2 * u, aw - 1), x1 = std::min(2 * u + 1, aw - 1);
    const uint32_t y0 = std::min(2 * v, ah - 1), y1 = std::min(2 * v + 1, ah - 1);
    const auto at = [&](uint32_t x, uint32_t y) { return reinterpret_cast<const uint32_t *>(above + (size_t)y * row)[x]; };
    const uint32_t c[4] = {at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1)};
    uint32_t out = 0;
    for (int b = 0; b < 32; b += 8) {
        uint32_t sum = 2;
        for (uint32_t k : c) sum += (k >> b) & 0xFF;
        out |= (sum >> 2) << b;
    }
    return out;
}

uint8_t *prepare_upload_fmt(Texture &t, uint32_t w, uint32_t h, uint32_t mip_count,
                            plume::RenderFormat fmt, uint32_t bpp) {
    const uint32_t max_side = g_r.dev->physicalDeviceProperties.limits.maxImageDimension2D;
    if (w > max_side || h > max_side || mip_count > std::size(t.offset)) return nullptr;
    t.w = w;
    t.h = h;
    t.levels = mip_count;
    t.guest_levels = mip_count;
    t.texel_bytes = bpp;
    t.bytes = 0;
    for (uint32_t l = 0; l < t.levels; l++) {
        const uint32_t lw = std::max(1u, w >> l), lh = std::max(1u, h >> l);
        t.offset[l] = t.bytes;
        t.bytes += (uint64_t)((lw * bpp + 255u) & ~255u) * lh;
        t.bytes = (t.bytes + 511ull) & ~511ull;
    }
    t.tex = g_r.dev->createTexture(plume::RenderTextureDesc::Texture2D(w, h, mip_count, fmt));
    if (!t.tex || !static_cast<plume::VulkanTexture *>(t.tex.get())->imageView) return nullptr;
    t.staging = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(t.bytes));
    if (!t.staging || !static_cast<plume::VulkanBuffer *>(t.staging.get())->vk) return nullptr;
    return static_cast<uint8_t *>(t.staging->map());
}

uint8_t *prepare_upload(Texture &t, uint32_t w, uint32_t h, uint32_t mip_count) {
    return prepare_upload_fmt(t, w, h, mip_count, plume::RenderFormat::R8G8B8A8_UNORM, 4u);
}

uint8_t *prepare_upload_bc7(Texture &t, uint32_t w, uint32_t h, uint32_t mip_count) {
    t.w = w;
    t.h = h;
    t.levels = mip_count;
    t.guest_levels = mip_count;
    t.texel_bytes = 16u; // Sentinel for hardware BC7_UNORM (4x4 blocks, 16 bytes/block)!
    t.bytes = 0;
    for (uint32_t l = 0; l < t.levels; ++l) {
        const uint32_t lw = std::max(1u, w >> l);
        const uint32_t lh = std::max(1u, h >> l);
        const uint32_t bx_pad = (((lw + 3u) / 4u) + 15u) & ~15u;
        const uint32_t by = (lh + 3u) / 4u;
        t.offset[l] = t.bytes;
        t.bytes += uint64_t(bx_pad) * 16ull * uint64_t(by);
        t.bytes = (t.bytes + 511ull) & ~511ull;
    }
    t.tex = g_r.dev->createTexture(plume::RenderTextureDesc::Texture2D(w, h, mip_count, plume::RenderFormat::BC7_UNORM));
    if (!t.tex || !static_cast<plume::VulkanTexture *>(t.tex.get())->imageView) return nullptr;
    t.staging = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(t.bytes));
    if (!t.staging || !static_cast<plume::VulkanBuffer *>(t.staging.get())->vk) return nullptr;
    return static_cast<uint8_t *>(t.staging->map());
}

// HTX masks use the same validated full mip chain as host colour replacements. Their
// channels are linear material data, so upload them unchanged (including the wear channel).
Texture *stock_material_map(int32_t id) {
    if (id < 0 || g_mats[size_t(id)].map_path.empty()) return nullptr;
    auto [it, fresh] = g_r.stock_maps.try_emplace(id);
    if (!fresh) return it->second.get();
    const auto &material = g_mats[size_t(id)];
    const char *path = material.map_path.c_str();
    std::unique_ptr<FILE, decltype(&std::fclose)> file(host_fopen(path, "rb"), &std::fclose);
    gs::hosttex::HtxHeader header{};
    std::string why;
    uint8_t bytes[gs::hosttex::kHtxHeaderBytes];
    if (!file || std::fseek(file.get(), 0, SEEK_END) != 0) {
        std::fprintf(stderr, "[stock-material] cannot open %s\n", path);
        return nullptr;
    }
    const long length = std::ftell(file.get());
    std::rewind(file.get());
    if (length < 0 || std::fread(bytes, 1, sizeof(bytes), file.get()) != sizeof(bytes) ||
        !gs::hosttex::parse_htx_header(bytes, size_t(length), header, why)) {
        std::fprintf(stderr, "[stock-material] invalid %s: %s\n", path, why.c_str());
        return nullptr;
    }
    constexpr size_t budget = 64u << 20;
    if (g_r.stock_map_bytes + size_t(length) > budget) {
        std::fprintf(stderr, "[stock-material] map budget exhausted, skipping %s\n", path);
        return nullptr;
    }
    auto map = std::make_unique<Texture>();
    uint8_t *dst = prepare_upload(*map, header.width, header.height, header.levels);
    if (!dst) return nullptr;
    bool complete = true;
    for (uint32_t level = 0; level < header.levels && complete; level++) {
        const uint32_t row = 4 * std::max(1u, uint32_t(header.width) >> level);
        const uint32_t height = std::max(1u, uint32_t(header.height) >> level);
        for (uint32_t y = 0; y < height && complete; y++)
            complete = std::fread(dst + map->offset[level] + size_t(y) * ((row + 255) & ~255u),
                                  1, row, file.get()) == row;
    }
    map->staging->unmap();
    if (!complete) return nullptr;
    map->pending_upload = true;
    g_r.stock_map_bytes += map->bytes;
    g_r.uploads.push_back(map.get());
    it->second = std::move(map);
    std::fprintf(stderr, "[stock-material] loaded %s mask %ux%u from %s\n",
                 material.id.c_str(), header.width, header.height, path);
    return it->second.get();
}

// The compatibility texture from GS memory (TEX0 as its first draw had it). The texture manager
// uploads each bucket's texture into one of two shared slots (TEX0 0x2BC4 / 0x2FC8 in races), so
// textures are cached by content: the bytes of the GS memory pages they occupy plus the TEX0
// fields that decide the decoding (block offset, width, format, size, CLUT, TEXA). An address
// whose pages were not written since it was last looked at reuses its entry without hashing.
// Render-target textures (pages a GPU surface holds newer than the CPU copy) are not decoded.
// `levels`: the mip levels beyond the base the draw's TEX1.MXL selects (stage R5 A2), each read at
// its MIPTBP address (0x35F9A0 writes MIPTBP1/2 from the level offsets 0x35F278 computes).
Texture *texture(const gs::Env &e, FrameStats &fs, uint32_t levels, bool exact_region = false,
                 bool cached_only = false, const QueueTexture *queue = nullptr) {
    if (!e.tme || e.tw == 0 || e.th == 0 || e.tw > 1024 || e.th > 1024) return nullptr;
    // the GS state decodes levels only as far as its own TEX1 asks (gs_draw.cpp setup_env)
    const uint32_t decodable = (e.mmin >= 2 && e.mxl > 0) ? (uint32_t)std::min(e.mxl, 6) : 0;
    if (levels > decodable) {
        g_mip_clamped.fetch_add(1);
        levels = decodable;
    }
    const auto base = [&](uint32_t level) { return e.mip_tbp[level]; };
    const auto pitch = [&](uint32_t level) { return e.mip_tbw[level]; };
    const bool indexed = e.tpsm == gs::PSMT8 || e.tpsm == gs::PSMT4 || e.tpsm == gs::PSMT8H ||
                         e.tpsm == gs::PSMT4HL || e.tpsm == gs::PSMT4HH;
    const uint32_t *palette = queue ? queue->colors.data() : e.pal;
    const uint64_t palette_hash = queue ? queue->palette_hash : e.pal_hash;
    // R0.2a Resident Native GPU Texture O(1) fast path: resolve directly from shadow
    // slot linear upload hashes + palette hash without touching gs::vram[] or page_range().
    uint64_t res_key = 0;
    bool have_res_key = false;
    if (!queue && !exact_region && gs::shadow_vram_enabled()) {
        const gs::ShadowSlot *mips[7]{};
        uint32_t mip_tbw[7]{};
        bool all_shadow = true;
        const uint32_t bpp = uint32_t(gs::bits_per_pixel(e.tpsm));
        for (uint32_t l = 0; l <= levels; ++l) {
            const gs::ShadowSlot *s = gs::shadow_lookup_slot(base(l));
            const uint32_t lw = std::max(1u, e.tw >> l), lh = std::max(1u, e.th >> l);
            const uint32_t tbw = pitch(l);
            const uint32_t need_bytes = uint32_t((uint64_t(lw) * lh * bpp + 7u) >> 3);
            if (!s || s->meta.byte_size < need_bytes) {
                all_shadow = false;
                break;
            }
            const gs::SwizzleTab *T = gs::swizzle_table(e.tpsm, tbw);
            const int32_t max_off = T->rowB[(lh - 1) & 2047] + T->colB[(lw - 1) & 2047];
            if (max_off < 0 || s->block_count < uint32_t(max_off) + 1u) {
                all_shadow = false;
                break;
            }
            mips[l] = s;
            mip_tbw[l] = tbw;
        }
        if (all_shadow) {
            const uint32_t texa_bits = e.tpsm == gs::PSMCT32 ? 0u : (e.ta0 | (e.ta1 << 8) | (uint32_t(e.aem) << 16));
            res_key = gs::resident_texture_key(mips, mip_tbw, levels + 1, e.tpsm, e.tw, e.th,
                                               indexed ? palette_hash : 0ull, texa_bits);
            have_res_key = true;
            auto &fslot = g_r.resident_fast[(res_key ^ (res_key >> 16)) & 511u];
            if (fslot.key == res_key && fslot.tex) {
                gs::shadow_stats().resident_tex_hits++;
                fslot.tex->last_use = g_r.vb;
                return fslot.tex;
            }
            if (const auto rit = g_r.resident_textures.find(res_key); rit != g_r.resident_textures.end()) {
                gs::shadow_stats().resident_tex_hits++;
                fslot = {res_key, rit->second};
                rit->second->last_use = g_r.vb;
                return rit->second;
            }
            gs::shadow_stats().resident_tex_misses++;
            if (cached_only) return nullptr;
            // First-time miss: materialize the linear upload bytes into gs::vram[] once.
            for (uint32_t l = 0; l <= levels; ++l) gs::shadow_materialize_slot(base(l));
        }
    }
    // Preserve the compatibility draw's available mip range while its GS bank is live.
    uint32_t first = 0, count = 0;
    const bool skip_vram_checks = (queue != nullptr);
    if (!skip_vram_checks) {
        gs::page_range(base(0), pitch(0), e.tpsm, 0, 0, (int)e.tw, (int)e.th, first, count);
        if (!(exact_region ? gs::hw::native_texture_region_on_cpu(e) : gs::hw::native_texture_on_cpu(first, count))) {
            if (!cached_only) fs.untextured_rt++;
            return nullptr;
        }
        if (!have_res_key) gs::shadow_materialize_pages(first, count);
        for (uint32_t l = 1; l <= levels; l++) {
            uint32_t f2, c2;
            gs::page_range(base(l), pitch(l), e.tpsm, 0, 0, std::max(1, (int)e.tw >> l), std::max(1, (int)e.th >> l), f2, c2);
            if (!gs::hw::native_texture_on_cpu(f2, c2)) {
                if (!cached_only) g_mip_rt.fetch_add(1);
                levels = l - 1;
                break;
            }
            if (!have_res_key) gs::shadow_materialize_pages(f2, c2);
        }
    }
    const auto read_index = [&](uint32_t u, uint32_t v, uint32_t level) -> uint8_t {
        if (queue) return queue->indices[queue_texture_offset(level) + v * (kQueueTextureWidth >> level) + u];
        return uint8_t(gs::read_pixel(e.tpsm, int(u), int(v), base(level), pitch(level)));
    };
    const auto texel = [&](uint32_t u, uint32_t v, uint32_t level) {
        if (queue) return palette[read_index(u, v, level)];
        return gs::tex_fetch(e, int(u), int(v), int(level));
    };
    AddrEntry *address = nullptr;
    VramTexMemoKey memo_key{};
    bool have_memo_key = false;
    uint64_t key = 0;
    if (queue) {
        const uint64_t identity[] = {queue->content_hash, palette_hash, levels};
        key = XXH3_64bits_withSeed(identity, sizeof identity, 0x50534D5438ull);
    } else {
        uint64_t mip_hash = 0;
        uint32_t max_page_gen = 0;
        for (uint32_t i = 0; i < count; ++i)
            max_page_gen = std::max(max_page_gen, gs::g_page_gen[(first + i) % gs::kPages]);
        if (levels) {
            for (uint32_t l = 1; l <= levels; l++) {
                const uint64_t mv = base(l) | (uint64_t(pitch(l)) << 32);
                mip_hash ^= mv + 0x9E3779B97F4A7C15ull + (mip_hash << 6) + (mip_hash >> 2);
                uint32_t f2, c2;
                gs::page_range(base(l), pitch(l), e.tpsm, 0, 0, std::max(1, (int)e.tw >> l), std::max(1, (int)e.th >> l), f2, c2);
                for (uint32_t i = 0; i < c2; ++i)
                    max_page_gen = std::max(max_page_gen, gs::g_page_gen[(f2 + i) % gs::kPages]);
            }
        }
        const uint32_t texa_bits = e.tpsm == gs::PSMCT32 ? 0u : (e.ta0 | (e.ta1 << 8) | (uint32_t(e.aem) << 16));
        memo_key = VramTexMemoKey{
            base(0),
            pitch(0),
            e.tpsm,
            e.tw,
            e.th,
            indexed ? palette_hash : 0ull,
            texa_bits | (levels << 17) | ((e.cpsm & 0x3Fu) << 20),
            max_page_gen,
            mip_hash
        };
        have_memo_key = true;
        // O(1) per-texture page-generation memoization: stays hot even when unrelated VRAM pages change.
        if (const auto *hit = g_r.vram_memo.find_direct(memo_key)) {
            if (auto *cached_tex = static_cast<Texture *>(hit->user_ptr)) {
                cached_tex->last_use = g_r.vb;
                return cached_tex;
            }
            key = hit->texture_key;
        } else {
            uint64_t k[5] = {(base(0) & 31) | (uint64_t)pitch(0) << 32, e.tpsm | (uint64_t)e.tw << 16 | (uint64_t)e.th << 32,
                             indexed ? palette_hash : 0,
                             e.tpsm == gs::PSMCT32 ? 0 : (e.ta0 | e.ta1 << 8 | (uint64_t)e.aem << 16), 0};
            k[4] = base(0);
            k[1] |= (uint64_t)levels << 48;
            uint64_t mk[6] = {};
            for (uint32_t l = 1; l <= levels; l++) mk[l - 1] = base(l) | (uint64_t)pitch(l) << 32;
            const uint64_t addr_key = XXH3_64bits(k, sizeof k) ^ (levels ? XXH3_64bits(mk, sizeof mk) : 0);
            address = &g_r.by_addr[addr_key];
            if (address->tex) {
                bool ok = true;
                for (uint32_t i = 0; i < count && ok; i++)
                    if (gs::g_page_gen[(first + i) % gs::kPages] > address->stamp) ok = false;
                for (uint32_t l = 1; l <= levels && ok; l++) {
                    uint32_t f2, c2;
                    gs::page_range(base(l), pitch(l), e.tpsm, 0, 0, std::max(1, (int)e.tw >> l), std::max(1, (int)e.th >> l), f2, c2);
                    for (uint32_t i = 0; i < c2 && ok; i++)
                        if (gs::g_page_gen[(f2 + i) % gs::kPages] > address->stamp) ok = false;
                }
                if (ok) {
                    address->stamp = gs::g_vram_clock;
                    g_r.vram_memo.insert_direct(memo_key, address->tex->key, address->tex);
                    address->tex->last_use = g_r.vb;
                    return address->tex;
                }
            }
            // content key
            XXH3_state_t *st = g_r.hash_state;
            XXH3_64bits_reset(st);
            XXH3_64bits_update(st, k, sizeof k - sizeof k[4]);
            // the 256-byte GS memory blocks the texture covers (pages also hold other textures and CLUTs)
            {
                int bw = 8, bh = 8;
                switch (e.tpsm) {
                case gs::PSMCT16: case gs::PSMCT16S: bw = 16, bh = 8; break;
                case gs::PSMT8: bw = 16, bh = 16; break;
                case gs::PSMT4: bw = 32, bh = 16; break;
                default: break;  // 32-bit layouts (CT32, CT24, T8H, T4HL, T4HH)
                }
                for (uint32_t l = 0; l <= levels; l++) {
                    const uint32_t bp = base(l), bwid = pitch(l);
                    const int lw = std::max(1, (int)e.tw >> l), lh = std::max(1, (int)e.th >> l);
                    for (int y = 0; y < lh; y += bh)
                        for (int x = 0; x < lw; x += bw) {
                            uint32_t byte;
                            switch (e.tpsm) {
                            case gs::PSMCT16: byte = gs::addr16(x, y, bp, bwid) * 2; break;
                            case gs::PSMCT16S: byte = gs::addr16s(x, y, bp, bwid) * 2; break;
                            case gs::PSMT8: byte = gs::addr8(x, y, bp, bwid); break;
                            case gs::PSMT4: byte = gs::addr4(x, y, bp, bwid) / 2; break;
                            default: byte = gs::addr32(x, y, bp, bwid) * 4; break;
                            }
                            XXH3_64bits_update(st, gs::vram + ((byte & ~255u) & (gs::kVramSize - 1)), 256);
                        }
                }
            }
            key = XXH3_64bits_digest(st);
            address->stamp = gs::g_vram_clock;
        }
    }
    if (const auto it = g_r.textures.find(key); it != g_r.textures.end()) {
        Texture *cached = it->second.get();
        if (address) address->tex = cached;
        if (have_memo_key) g_r.vram_memo.insert_direct(memo_key, key, cached);
        if (have_res_key) {
            g_r.resident_textures[res_key] = cached;
            g_r.resident_fast[(res_key ^ (res_key >> 16)) & 511u] = {res_key, cached};
        }
        cached->last_use = g_r.vb;
        return cached;
    }
    if (cached_only) {
        if (have_memo_key) g_r.vram_memo.insert_direct(memo_key, key, nullptr);
        return nullptr;
    }
    auto next = std::make_shared<Texture>();
    Texture &t = *next;
    t.key = key;
    t.last_use = g_r.vb;
    const auto *store = gs::hw::native_host_textures();
    const gs::hosttex::Entry *replacement = nullptr;
    const bool candidate = store && store->has_dims(e.tw, e.th);
    int found = -1;
    // Texture creation is confined to the GS thread. Reuse the exact index
    // plane hashed for material/host replacement lookup when expanding mip 0.
    static std::vector<uint8_t> base_indices;
    const bool have_indices = indexed && (!g_mats.empty() || candidate);
    if (have_indices) {
        const MatKey id = indexed_texture_key(e, palette, read_index, base_indices);
        t.mat = material_of(id);
        t.stock_map = stock_material_map(t.mat);
        const Material *mrec = t.mat >= 0 ? &g_mats[size_t(t.mat)] : nullptr;
        t.pbr_packed_orm = pbr_bible_orm_for_material(mrec, false, {});
        t.pbr_pack_idx = find_pbr_pack_entry(id.ik, id.pk, id.w, id.h, {});
        if (t.pbr_pack_idx >= 0) {
            prewarm_pbr_texture(&t);
        }
        if (candidate) {
            std::string why;
            found = store->find(id.ik, id.pk, id.w, id.h, why);
            if (found >= 0) replacement = &store->entries()[(size_t)found];
        }
    }
    bool gs_alpha = true;
    uint64_t replacement_id = 0;
    if (replacement) {
        // Match the GS backend's choice from the used source texels, including decoded mips.
        for (uint32_t l = 0; l <= levels && gs_alpha; l++) {
            const uint32_t lw = std::max(1u, e.tw >> l), lh = std::max(1u, e.th >> l);
            for (uint32_t y = 0; y < lh && gs_alpha; y++)
                for (uint32_t x = 0; x < lw && gs_alpha; x++)
                    gs_alpha = gs::hosttex::gs_alpha_domain(texel(x, y, l) >> 24);
        }
        // Distinct guest placements and mip selections can refer to the same large host image.
        replacement_id = 1 + ((uint64_t)found << 33 | (uint64_t)(t.mat + 1) << 1 | (uint64_t)gs_alpha);
        if (const auto it = g_r.replacements.find(replacement_id); it != g_r.replacements.end()) {
            if (address) address->tex = it->second;
            if (have_memo_key) g_r.vram_memo.insert_direct(memo_key, key, it->second);
            if (have_res_key) g_r.resident_textures[res_key] = it->second;
            it->second->last_use = g_r.vb;
            return it->second;
        }
    }
    uint8_t *dst = replacement ? prepare_upload(t, replacement->w, replacement->h, replacement->levels) : nullptr;
    if (dst) t.replacement_id = replacement_id;
    else {
        if (replacement)
            std::fprintf(stderr, "[native] host texture %s %ux%u unavailable, keeping game texture\n",
                         replacement->asset_id.c_str(), replacement->w, replacement->h);
        t.staging.reset();
        t.tex.reset();
        uint32_t chain = 1;
        while (chain < std::size(t.offset) && (std::max(e.tw, e.th) >> chain)) chain++;
        dst = prepare_upload(t, e.tw, e.th, std::max(levels + 1, chain));
        t.guest_levels = std::min(levels + 1, t.levels);
        if (!dst) {
            if (address) address->tex = nullptr;
            return nullptr;
        }
    }
    uint32_t alpha_lo = 255, alpha_hi = 0;
    for (uint32_t l = 0; l < t.levels; l++) {
        const uint32_t lw = std::max(1u, t.w >> l), lh = std::max(1u, t.h >> l), row = (lw * 4 + 255) & ~255u;
        uint8_t *level = dst + t.offset[l];
        if (t.replacement_id) {
            const uint8_t *src = replacement->data + gs::hosttex::htx_level_offset(t.w, t.h, l);
            for (uint32_t v = 0; v < lh; v++)
                gs::hosttex::convert_texels(src + (size_t)v * lw * 4, level + (size_t)v * row, lw, gs_alpha, alpha_lo, alpha_hi);
        } else {
            for (uint32_t v = 0; v < lh; v++) {
                auto *line = reinterpret_cast<uint32_t *>(level + (size_t)v * row);
                for (uint32_t u = 0; u < lw; u++) {
                    uint32_t c;
                    if (l == 0 && have_indices) c = palette[base_indices[size_t(v) * lw + u]];
                    else if (l < t.guest_levels) c = texel(u, v, l);
                    else c = box_texel(dst + t.offset[l - 1], ((std::max(1u, t.w >> (l - 1)) * 4 + 255) & ~255u),
                                       std::max(1u, t.w >> (l - 1)), std::max(1u, t.h >> (l - 1)), u, v);
                    line[u] = c;
                    const uint32_t a8 = c >> 24;
                    if (a8 < alpha_lo) alpha_lo = a8;
                    if (a8 > alpha_hi) alpha_hi = a8;
                }
            }
        }
    }
    t.alpha_min = (uint8_t)std::min(alpha_lo, 255u);
    t.alpha_max = (uint8_t)std::min(alpha_hi, 255u);
    // stage R6: the material record, and a sky texture's upper / lower mean colour (the Modern IBL)
    if (t.mat >= 0) g_textures_material++;
    if (t.mat >= 0 && g_mats[(size_t)t.mat].surface == "sky") {
        const uint32_t row = (t.w * 4 + 255) & ~255u;
        double sum[2][3] = {};
        for (uint32_t v = 0; v < t.h; v++) {
            const uint32_t *line = reinterpret_cast<const uint32_t *>(dst + (size_t)v * row);
            const int half = v * 2 < t.h ? 0 : 1;
            for (uint32_t u = 0; u < t.w; u++)
                for (int c = 0; c < 3; c++) sum[half][c] += (line[u] >> (8 * c)) & 0xFF;
        }
        const double n = (double)t.w * std::max(1u, t.h / 2);
        auto pack = [&](const double *s3) {
            uint32_t r = 0;
            for (int c = 0; c < 3; c++) r |= (uint32_t)std::min(255.0, s3[c] / n) << (8 * c);
            return r;
        };
        t.sky_top = pack(sum[0]);
        t.sky_hor = pack(sum[1]);
    }
    t.staging->unmap();
    t.pending_upload = true;
    g_r.uploads.push_back(&t);
    g_r.texture_bytes += t.bytes;
    if (t.replacement_id) {
        g_r.replacements.emplace(t.replacement_id, &t);
        std::fprintf(stderr, "[native] host texture bound %s (%s) %ux%u, %u mips, alpha %u..%u\n",
                     replacement->asset_id.c_str(), replacement->package_id.c_str(), t.w, t.h, t.levels, alpha_lo, alpha_hi);
    }
    g_r.textures.emplace(key, std::move(next));
    if (address) address->tex = &t;
    if (have_memo_key) g_r.vram_memo.insert_direct(memo_key, key, &t);
    if (have_res_key) g_r.resident_textures[res_key] = &t;
    if (levels) g_mip_textures.fetch_add(1);
    g_r.decoded++;
    return &t;
}

// Adaptive LRU texture eviction: default 1,024 MB budget (configurable via EOD_TEX_CACHE_MB),
// trimming only cold textures (> 120 vblanks stale) in bounded incremental batches (<= 16/frame)
// so cache maintenance never introduces a frame hitch.
void evict_textures() {
    static const uint64_t budget_bytes = compute_adaptive_tex_budget_bytes(std::getenv("EOD_TEX_CACHE_MB"));
    if (g_r.texture_bytes < budget_bytes) return;
    struct Candidate {
        uint64_t last_use = ~0ull;
        uint64_t key = 0;
    };
    std::array<Candidate, kMaxTexEvictionsPerFrame> coldest{};
    uint32_t count = 0;
    for (const auto &kv : g_r.textures) {
        Texture *t = kv.second.get();
        if (t->last_use + kTexEvictStaleVblanks < g_r.vb && !t->pending_upload && kv.second.use_count() == 1) {
            if (count < kMaxTexEvictionsPerFrame) {
                coldest[count++] = Candidate{t->last_use, kv.first};
            } else {
                uint32_t newest = 0;
                for (uint32_t i = 1; i < kMaxTexEvictionsPerFrame; ++i)
                    if (coldest[i].last_use > coldest[newest].last_use) newest = i;
                if (t->last_use < coldest[newest].last_use)
                    coldest[newest] = Candidate{t->last_use, kv.first};
            }
        }
    }
    if (count == 0) return;
    std::sort(coldest.begin(), coldest.begin() + count,
              [](const Candidate &a, const Candidate &b) { return a.last_use < b.last_use; });
    uint32_t evicted = 0;
    for (uint32_t i = 0; i < count && g_r.texture_bytes >= budget_bytes; ++i) {
        auto it = g_r.textures.find(coldest[i].key);
        if (it == g_r.textures.end()) continue;
        Texture *t = it->second.get();
        if (t->replacement_id) g_r.replacements.erase(t->replacement_id);
        for (auto a = g_r.by_addr.begin(); a != g_r.by_addr.end();)
            a = a->second.tex == t ? g_r.by_addr.erase(a) : std::next(a);
        Trash tr{g_r.vb};
        tr.tex = std::move(t->tex);
        for (int s = 0; s < 16; s++) tr.sets[s] = std::move(t->sets[s]);
        for (int s = 0; s < 4; s++) {
            if (t->gbuf_pbr_sets[s]) {
                Trash pbr_tr{g_r.vb};
                pbr_tr.sets[0] = std::move(t->gbuf_pbr_sets[s]);
                g_r.trash.push_back(std::move(pbr_tr));
            }
        }
        g_r.trash.push_back(std::move(tr));
        g_r.texture_bytes -= t->bytes;
        g_r.textures.erase(it);
        ++evicted;
    }
    if (evicted > 0) {
        g_r.tex_evictions += evicted;
        g_r.vram_memo.clear();
        g_r.resident_textures.clear();
        g_r.resident_fast.fill({});
    }
}

// Follows one picture that is being edited, so that only its changed parts reach the GPU.
struct LiveRegions {
    std::vector<LiveryRegion> changed;    // since the last upload
    std::vector<LiveryRegion> uploading;  // in a staging buffer that is not recorded yet
    std::vector<std::vector<uint8_t>> mips;  // levels 1.., built at the first partial change
    void reset() { *this = {}; }
};

struct LiveLivery {
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<uint8_t> cpu_rgba;
    uint32_t paint_material_bits = 0;
    bool dirty = false;     // all of it changed
    LiveRegions regions, map_regions;
    bool cleared = false;
    std::unique_ptr<Texture> gpu_tex;
    uint32_t map_w=0,map_h=0;
    std::vector<uint8_t> map_rgba;
    bool map_dirty=false;
    std::unique_ptr<Texture> gpu_map;
};

std::mutex g_live_livery_mutex;
std::unordered_map<uint64_t, std::unique_ptr<LiveLivery>> g_live_liveries;
std::atomic<bool> g_live_livery_cleared_pending{false};

void fill_live_livery_mips(uint8_t *dst, const Texture &t, const uint8_t *rgba, uint32_t w, uint32_t h) {
    const uint32_t row0 = (w * 4 + 255) & ~255u;
    const size_t src_row = static_cast<size_t>(w) * 4u;
    for (uint32_t y = 0; y < h; ++y)
        std::memcpy(dst + t.offset[0] + static_cast<size_t>(y) * row0, rgba + static_cast<size_t>(y) * src_row, src_row);
    for (uint32_t l = 1; l < t.levels; ++l) {
        const uint32_t aw = std::max(1u, w >> (l - 1)), ah = std::max(1u, h >> (l - 1));
        const uint32_t arow = (aw * 4 + 255) & ~255u;
        const uint32_t lw = std::max(1u, w >> l), lh = std::max(1u, h >> l);
        const uint32_t lrow = (lw * 4 + 255) & ~255u;
        const uint8_t *above = dst + t.offset[l - 1];
        uint8_t *cur = dst + t.offset[l];
        for (uint32_t v = 0; v < lh; ++v) {
            uint32_t *out_row = reinterpret_cast<uint32_t *>(cur + static_cast<size_t>(v) * lrow);
            for (uint32_t u = 0; u < lw; ++u) out_row[u] = box_texel(above, arow, aw, ah, u, v);
        }
    }
}

// Copies the changed parts of a picture, and of every smaller mip they reach, into
// a new staging buffer. False when there is none to be had; nothing is lost then.
bool stage_live_regions(Texture &t, LiveRegions &live, const std::vector<uint8_t> &rgba, uint32_t w, uint32_t h) {
    const auto size = [&](uint32_t l) { return std::pair{std::max(1u, w >> l), std::max(1u, h >> l)}; };
    const auto shrink = [&](std::vector<uint8_t> &out, const uint8_t *above, uint32_t l, const LiveryRegion &r) {
        const auto [aw, ah] = size(l - 1);
        const uint32_t lw = size(l).first;
        for (uint32_t v = r.y; v < r.y + r.height; ++v) {
            auto *row = reinterpret_cast<uint32_t *>(out.data()) + size_t(v) * lw;
            for (uint32_t u = r.x; u < r.x + r.width; ++u) row[u] = box_texel(above, aw * 4, aw, ah, u, v);
        }
    };
    const auto level = [&](uint32_t l) -> const uint8_t * { return l ? live.mips[l - 1].data() : rgba.data(); };
    const bool fresh = live.mips.size() != t.levels - 1;
    if (fresh) {
        live.mips.assign(t.levels - 1, {});
        for (uint32_t l = 1; l < t.levels; ++l) {
            const auto [lw, lh] = size(l);
            live.mips[l - 1].resize(size_t(lw) * lh * 4);
            shrink(live.mips[l - 1], level(l - 1), l, {0, 0, lw, lh});
        }
    }
    auto regions = live.changed;
    if (t.pending_upload) regions.insert(regions.end(), live.uploading.begin(), live.uploading.end());
    const auto uploading = regions;
    std::vector<Texture::Part> parts;
    uint64_t bytes = 0;
    for (uint32_t l = 0; l < t.levels; ++l) {
        if (l) {
            const auto [lw, lh] = size(l);
            std::vector<LiveryRegion> next;
            for (const auto &r : regions) {
                const uint32_t x0 = r.x >> 1, y0 = r.y >> 1;
                const uint32_t x1 = std::min(lw, (r.x + r.width + 1) >> 1), y1 = std::min(lh, (r.y + r.height + 1) >> 1);
                if (x0 >= x1 || y0 >= y1) continue;
                if (next.empty() || l < 6) { next.push_back({x0, y0, x1 - x0, y1 - y0}); continue; }
                // The parts all but touch by now, so carry on with one around them.
                auto &all = next.front();
                const uint32_t right = std::max(all.x + all.width, x1), bottom = std::max(all.y + all.height, y1);
                all.x = std::min(all.x, x0); all.y = std::min(all.y, y0);
                all.width = right - all.x; all.height = bottom - all.y;
            }
            regions = std::move(next);
            if (!fresh) for (const auto &r : regions) shrink(live.mips[l - 1], level(l - 1), l, r);
        }
        for (const auto &r : regions) {
            parts.push_back({l, r.x, r.y, r.width, r.height, bytes});
            bytes = (bytes + uint64_t((r.width * 4 + 255) & ~255u) * r.height + 511) & ~511ull;
        }
    }
    auto staging = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(bytes));
    auto *dst = staging && static_cast<plume::VulkanBuffer *>(staging.get())->vk ? static_cast<uint8_t *>(staging->map()) : nullptr;
    if (!dst) { live.mips.clear(); return false; }
    for (const auto &p : parts) {
        const size_t row = size_t(size(p.level).first) * 4, pitch = (p.w * 4 + 255) & ~255u;
        for (uint32_t y = 0; y < p.h; ++y)
            std::memcpy(dst + p.offset + y * pitch, level(p.level) + (p.y + y) * row + size_t(p.x) * 4, size_t(p.w) * 4);
    }
    staging->unmap();
    t.staging = std::move(staging);
    t.parts = std::move(parts);
    if (!t.pending_upload) { t.pending_upload = true; g_r.uploads.push_back(&t); }
    live.uploading = uploading;
    live.changed.clear();
    return true;
}

// A partial upload can join one that waits, unless that one is the whole texture.
bool can_stage_regions(const Texture &t) { return !t.pending_upload || !t.parts.empty(); }

// Takes in a picture, whole or only the regions that changed.
void take_live_picture(std::vector<uint8_t> &kept, bool same_size, bool &dirty, LiveRegions &live, uint32_t w, uint32_t h,
                       const uint8_t *rgba, std::span<const LiveryRegion> regions) {
    if (!same_size || regions.empty() || (regions.size() == 1 && regions[0].width >= w && regions[0].height >= h)) {
        kept.assign(rgba, rgba + size_t(w) * h * 4);
        live.reset();
        dirty = true;
        return;
    }
    for (auto r : regions) {
        if (r.x >= w || r.y >= h) continue;
        r.width = std::min(r.width, w - r.x);
        r.height = std::min(r.height, h - r.y);
        for (uint32_t y = r.y; y < r.y + r.height; ++y) {
            const size_t at = (size_t(y) * w + r.x) * 4;
            std::memcpy(kept.data() + at, rgba + at, size_t(r.width) * 4);
        }
        if (!dirty) live.changed.push_back(r);
    }
}

void retire_live_livery_gpu(std::unique_ptr<Texture> &tex) {
    if (!tex) return;
    Trash tr{g_r.vb};
    tr.texture = std::move(tex);
    g_r.trash.push_back(std::move(tr));
}

void reap_cleared_live_liveries() {
    if (!g_live_livery_cleared_pending.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(g_live_livery_mutex);
    for (auto it = g_live_liveries.begin(); it != g_live_liveries.end();) {
        if (it->second->cleared) {
            retire_live_livery_gpu(it->second->gpu_tex);
            retire_live_livery_gpu(it->second->gpu_map);
            it = g_live_liveries.erase(it);
        } else {
            ++it;
        }
    }
    g_live_livery_cleared_pending.store(false, std::memory_order_release);
}

void resolve_live_material(LiveLivery &entry) {
    if (!entry.map_dirty && entry.map_regions.changed.empty()) return;
    const uint32_t w=entry.map_w,h=entry.map_h;
    if (!entry.map_dirty && entry.gpu_map && can_stage_regions(*entry.gpu_map)) {
        stage_live_regions(*entry.gpu_map,entry.map_regions,entry.map_rgba,w,h);
        entry.gpu_map->last_use=g_r.vb;
        return;
    }
    entry.map_regions.reset();
    if(entry.map_rgba.empty() || !w || !h) {
        if(entry.gpu_map) {
            retire_live_livery_gpu(entry.gpu_tex);
            retire_live_livery_gpu(entry.gpu_map);
            entry.dirty=true;
        }
        entry.map_dirty=false;return;
    }
    uint32_t levels=1;
    for(uint32_t x=w,y=h;x>1||y>1;x=std::max(1u,x>>1),y=std::max(1u,y>>1))++levels;
    if(entry.gpu_map && (entry.gpu_map->w!=w || entry.gpu_map->h!=h)) {
        retire_live_livery_gpu(entry.gpu_tex);
        retire_live_livery_gpu(entry.gpu_map);
        entry.dirty=true;
    }
    if(!entry.gpu_map) {
        auto map=std::make_unique<Texture>();
        auto* dst=prepare_upload(*map,w,h,levels);
        if(!dst){entry.map_dirty=true;return;}
        fill_live_livery_mips(dst,*map,entry.map_rgba.data(),w,h);
        map->staging->unmap();
        map->pending_upload=true;g_r.uploads.push_back(map.get());
        // Existing descriptor sets refer to white; retire them before binding this map.
        retire_live_livery_gpu(entry.gpu_tex);
        entry.gpu_map=std::move(map);
        entry.dirty=true;
    } else {
        auto& map=*entry.gpu_map;
        if(!map.pending_upload || !map.staging || !map.parts.empty())
            map.staging=g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(map.bytes));
        auto *dst=map.staging?static_cast<uint8_t*>(map.staging->map()):nullptr;
        if(!dst){entry.map_dirty=true;return;}
        map.parts.clear();
        fill_live_livery_mips(dst,map,entry.map_rgba.data(),w,h);
        map.staging->unmap();
        if(!map.pending_upload){map.pending_upload=true;g_r.uploads.push_back(&map);}
    }
    entry.gpu_map->last_use=g_r.vb;
    entry.map_dirty=false;
}

Texture *resolve_live_livery_texture(uint64_t livery_id) {
    if (livery_id == 0 || !g_r.dev) return nullptr;
    std::lock_guard<std::mutex> lk(g_live_livery_mutex);
    auto it = g_live_liveries.find(livery_id);
    if (it == g_live_liveries.end()) return nullptr;
    LiveLivery &entry = *it->second;
    if (entry.cleared || entry.w == 0 || entry.h == 0 || entry.cpu_rgba.empty()) return nullptr;
    resolve_live_material(entry);
    if(entry.gpu_map)entry.gpu_map->last_use=g_r.vb;
    if (!entry.dirty && entry.gpu_tex && entry.gpu_tex->tex && !entry.regions.changed.empty()) {
        if (can_stage_regions(*entry.gpu_tex)) stage_live_regions(*entry.gpu_tex, entry.regions, entry.cpu_rgba, entry.w, entry.h);
        else entry.dirty = true;
    }
    if (!entry.dirty && entry.gpu_tex && entry.gpu_tex->tex) {
        entry.gpu_tex->last_use = g_r.vb;
        entry.gpu_tex->paint_material_bits = entry.paint_material_bits;
        return entry.gpu_tex.get();
    }
    entry.regions.reset();
    const uint32_t w = entry.w, h = entry.h;
    uint32_t mip_count = 1;
    for (uint32_t mw = w, mh = h; mw > 1 || mh > 1; mw = std::max(1u, mw >> 1), mh = std::max(1u, mh >> 1))
        ++mip_count;
    constexpr uint32_t kMaxLiveryMips = 14u;
    mip_count = std::min(mip_count, kMaxLiveryMips);

    if (entry.gpu_tex && entry.gpu_tex->tex &&
        entry.gpu_tex->w == w && entry.gpu_tex->h == h && entry.gpu_tex->levels == mip_count) {
        Texture &t = *entry.gpu_tex;
        uint8_t *dst = nullptr;
        if (t.pending_upload && t.staging && t.parts.empty()) {
            dst = static_cast<uint8_t *>(t.staging->map());
        } else {
            t.staging = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(t.bytes));
            if (t.staging && static_cast<plume::VulkanBuffer *>(t.staging.get())->vk)
                dst = static_cast<uint8_t *>(t.staging->map());
        }
        if (!dst) { entry.dirty = true; return &t; }
        t.parts.clear();
        fill_live_livery_mips(dst, t, entry.cpu_rgba.data(), w, h);
        t.staging->unmap();
        if (!t.pending_upload) {
            t.pending_upload = true;
            g_r.uploads.push_back(&t);
        }
        t.last_use = g_r.vb;
        t.paint_material_bits = entry.paint_material_bits;
        entry.dirty = false;
        return &t;
    }

    retire_live_livery_gpu(entry.gpu_tex);
    auto tex = std::make_unique<Texture>();
    uint8_t *dst = prepare_upload(*tex, w, h, mip_count);
    if (!dst) {
        entry.dirty = false;
        return nullptr;
    }
    tex->replacement_id = livery_id;
    tex->paint_material_bits = entry.paint_material_bits;
    tex->stock_map = entry.gpu_map.get();
    fill_live_livery_mips(dst, *tex, entry.cpu_rgba.data(), w, h);
    tex->staging->unmap();
    tex->pending_upload = true;
    tex->last_use = g_r.vb;
    g_r.uploads.push_back(tex.get());
    entry.gpu_tex = std::move(tex);
    entry.dirty = false;
    return entry.gpu_tex.get();
}

void record_uploads(plume::RenderCommandList *cl) {
    reap_cleared_live_liveries();
    for (Texture *t : g_r.uploads) {
        if (!t->pending_upload || !t->tex) continue;
        cl->barriers(plume::RenderBarrierStage::COPY, plume::RenderTextureBarrier(t->tex.get(), plume::RenderTextureLayout::COPY_DEST));
        for (const auto &p : t->parts)
            cl->copyTextureRegion(plume::RenderTextureCopyLocation::Subresource(t->tex.get(), p.level),
                                  plume::RenderTextureCopyLocation::PlacedFootprint(t->staging.get(), plume::RenderFormat::R8G8B8A8_UNORM,
                                                                                    p.w, p.h, 1, ((p.w * 4 + 255) & ~255u) / 4, p.offset),
                                  p.x, p.y);
        if (t->parts.empty()) for (uint32_t l = 0; l < t->levels; l++) {
            const uint32_t lw = std::max(1u, t->w >> l), lh = std::max(1u, t->h >> l);
            if (t->texel_bytes == 16u) {
                const uint32_t bx_pad = (((lw + 3u) / 4u) + 15u) & ~15u;
                cl->copyTextureRegion(plume::RenderTextureCopyLocation::Subresource(t->tex.get(), l),
                                      plume::RenderTextureCopyLocation::PlacedFootprint(t->staging.get(), plume::RenderFormat::BC7_UNORM,
                                                                                        lw, lh, 1, bx_pad * 4u, t->offset[l]));
            } else {
                const uint32_t bpp = (t->texel_bytes == 8u) ? 8u : 4u;
                const auto rfmt = (bpp == 8u) ? plume::RenderFormat::R16G16B16A16_FLOAT : plume::RenderFormat::R8G8B8A8_UNORM;
                const uint32_t row = (lw * bpp + 255u) & ~255u;
                cl->copyTextureRegion(plume::RenderTextureCopyLocation::Subresource(t->tex.get(), l),
                                      plume::RenderTextureCopyLocation::PlacedFootprint(t->staging.get(), rfmt,
                                                                                        lw, lh, 1, row / bpp, t->offset[l]));
            }
        }
        cl->barriers(plume::RenderBarrierStage::GRAPHICS,
                     plume::RenderTextureBarrier(t->tex.get(), plume::RenderTextureLayout::SHADER_READ));
        t->parts.clear();
        t->pending_upload = false;
        Trash tr{g_r.vb};  // the staging buffer outlives the copy
        tr.buf = std::move(t->staging);
        g_r.trash.push_back(std::move(tr));
    }
    g_r.uploads.clear();
}

// Append-only pages keep one-draw meshes from creating one Vulkan/Metal buffer each.
// Every mesh pins its own page until the existing GPU retirement queue releases it.
std::shared_ptr<plume::RenderBuffer> new_mesh_buffer(uint64_t bytes) {
    auto buffer = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(
        bytes, plume::RenderBufferFlag::VERTEX | plume::RenderBufferFlag::INDEX));
    if (!buffer || !static_cast<plume::VulkanBuffer *>(buffer.get())->vk) return {};
    return buffer;
}

uint8_t *map_mesh_upload(GpuMesh &mesh, uint64_t bytes) {
    constexpr uint64_t page_size = 1024 * 1024;
    if (mesh.cpu->transient && bytes <= page_size) {
        // Padding keeps writes and flushes in a different non-coherent atom from earlier draws.
        const uint64_t alignment = std::max<uint64_t>(16, g_r.dev->physicalDeviceProperties.limits.nonCoherentAtomSize);
        uint64_t offset = (g_r.transient_upload_used + alignment - 1) & ~(alignment - 1);
        if (!g_r.transient_upload || offset + bytes > page_size) {
            g_r.transient_upload = new_mesh_buffer(page_size);
            g_r.transient_upload_used = offset = 0;
            if (g_r.transient_upload) ++g_r.transient_upload_pages;
        }
        if (g_r.transient_upload) {
            auto *mapped = static_cast<uint8_t *>(g_r.transient_upload->map());
            if (mapped) {
                mesh.buf = g_r.transient_upload;
                mesh.vertex_offset = offset;
                g_r.transient_upload_used = offset + bytes;
                ++g_r.transient_upload_meshes;
                return mapped + offset;
            }
        }
    }
    mesh.vertex_offset = 0;
    mesh.buf = new_mesh_buffer(bytes);
    return mesh.buf ? static_cast<uint8_t *>(mesh.buf->map()) : nullptr;
}

// R0.2b: Static Mega-VBO + Merged Index Buffer ring helpers
void append_to_mega_vb(GpuMesh &m) {
    if (!g_r.dev || !m.cpu || m.cpu->transient || !m.cpu->billboards.empty() ||
        m.cpu->vertices.empty() || m.cpu->indices.empty() || m.mega_page != ~0u)
        return;
    constexpr uint32_t kMegaPageVerts = 524288u; // ~14.6 MB per page
    const uint32_t vcount = static_cast<uint32_t>(m.cpu->vertices.size());
    if (vcount > kMegaPageVerts) return;
    uint32_t page_idx = ~0u;
    if (!g_r.mega_vb_pages.empty()) {
        auto &last = g_r.mega_vb_pages.back();
        if (last.buf && last.mapped && last.used_verts + vcount <= last.capacity_verts)
            page_idx = static_cast<uint32_t>(g_r.mega_vb_pages.size() - 1);
    }
    if (page_idx == ~0u) {
        Renderer::MegaVbPage page;
        const uint64_t bytes = uint64_t(kMegaPageVerts) * sizeof(Vertex);
        page.buf = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(
            bytes, plume::RenderBufferFlag::VERTEX));
        if (!page.buf || !static_cast<plume::VulkanBuffer *>(page.buf.get())->vk) return;
        page.mapped = page.buf->map();
        if (!page.mapped) return;
        page.capacity_verts = kMegaPageVerts;
        page_idx = static_cast<uint32_t>(g_r.mega_vb_pages.size());
        g_r.mega_vb_pages.push_back(std::move(page));
    }
    auto &page = g_r.mega_vb_pages[page_idx];
    const uint32_t base = page.used_verts;
    std::memcpy(static_cast<uint8_t *>(page.mapped) + uint64_t(base) * sizeof(Vertex),
                m.cpu->vertices.data(), uint64_t(vcount) * sizeof(Vertex));
    page.used_verts = base + vcount;
    m.mega_page = page_idx;
    m.mega_base_vertex = base;
    m.mega_indices.resize(m.cpu->indices.size());
    const uint32_t *src_idx = m.cpu->indices.data();
    uint32_t *dst_idx = m.mega_indices.data();
    const size_t icount = m.cpu->indices.size();
    for (size_t k = 0; k < icount; ++k) dst_idx[k] = src_idx[k] + base;
}

void flush_mega_vb_dirty() {
    if (!g_r.dev) return;
    const uint64_t atom = std::max<uint64_t>(16, g_r.dev->physicalDeviceProperties.limits.nonCoherentAtomSize);
    for (auto &page : g_r.mega_vb_pages) {
        if (!page.buf || page.flushed_verts >= page.used_verts) continue;
        const uint64_t start_byte = (uint64_t(page.flushed_verts) * sizeof(Vertex)) & ~(atom - 1);
        const uint64_t end_byte = uint64_t(page.used_verts) * sizeof(Vertex);
        const uint64_t total_bytes = uint64_t(page.capacity_verts) * sizeof(Vertex);
        uint64_t flush_len = ((end_byte - start_byte) + atom - 1) & ~(atom - 1);
        if (start_byte + flush_len > total_bytes) flush_len = VK_WHOLE_SIZE;
        auto *vbuf = static_cast<plume::VulkanBuffer *>(page.buf.get());
        vmaFlushAllocation(g_r.dev->allocator, vbuf->allocation, start_byte, flush_len);
        page.flushed_verts = page.used_verts;
    }
}

Renderer::BatchIbSlot *acquire_batch_ib_slot(uint32_t min_indices) {
    if (!g_r.dev) return nullptr;
    for (auto &slot : g_r.batch_ib_pool) {
        if (slot.vb == g_r.vb && slot.buf && slot.mapped &&
            slot.cursor + min_indices <= slot.capacity_indices)
            return &slot;
    }
    Renderer::BatchIbSlot *reuse = nullptr;
    for (auto &slot : g_r.batch_ib_pool) {
        if (slot.vb != g_r.vb && slot.vb + 8 <= g_r.vb && slot.vb < g_r.first_uncompleted_vblank) {
            reuse = &slot;
            break;
        }
    }
    const uint32_t want = std::max<uint32_t>(524288u, min_indices * 2u);
    if (reuse) {
        if (reuse->capacity_indices < want || !reuse->buf || !reuse->mapped) {
            if (reuse->buf && reuse->mapped) { reuse->buf->unmap(); reuse->mapped = nullptr; }
            if (reuse->buf) {
                Trash t{g_r.vb};
                t.buf = std::move(reuse->buf);
                g_r.trash.push_back(std::move(t));
            }
            reuse->buf = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(
                uint64_t(want) * sizeof(uint32_t), plume::RenderBufferFlag::INDEX));
            if (!reuse->buf || !static_cast<plume::VulkanBuffer *>(reuse->buf.get())->vk) {
                reuse->buf.reset();
                reuse->capacity_indices = 0;
                return nullptr;
            }
            reuse->mapped = reuse->buf->map();
            reuse->capacity_indices = reuse->mapped ? want : 0;
        }
        reuse->vb = g_r.vb;
        reuse->cursor = 0;
        return reuse->mapped ? reuse : nullptr;
    }
    Renderer::BatchIbSlot slot;
    slot.buf = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(
        uint64_t(want) * sizeof(uint32_t), plume::RenderBufferFlag::INDEX));
    if (!slot.buf || !static_cast<plume::VulkanBuffer *>(slot.buf.get())->vk) return nullptr;
    slot.mapped = slot.buf->map();
    if (!slot.mapped) return nullptr;
    slot.capacity_indices = want;
    slot.cursor = 0;
    slot.vb = g_r.vb;
    g_r.batch_ib_pool.push_back(std::move(slot));
    return &g_r.batch_ib_pool.back();
}

void flush_batch_ib_range(Renderer::BatchIbSlot &slot, uint32_t first_idx, uint32_t end_idx) {
    if (!g_r.dev || !slot.buf || end_idx <= first_idx) return;
    const uint64_t atom = std::max<uint64_t>(16, g_r.dev->physicalDeviceProperties.limits.nonCoherentAtomSize);
    const uint64_t start_byte = (uint64_t(first_idx) * sizeof(uint32_t)) & ~(atom - 1);
    const uint64_t end_byte = uint64_t(end_idx) * sizeof(uint32_t);
    const uint64_t total_bytes = uint64_t(slot.capacity_indices) * sizeof(uint32_t);
    uint64_t flush_len = ((end_byte - start_byte) + atom - 1) & ~(atom - 1);
    if (start_byte + flush_len > total_bytes) flush_len = VK_WHOLE_SIZE;
    auto *vbuf = static_cast<plume::VulkanBuffer *>(slot.buf.get());
    vmaFlushAllocation(g_r.dev->allocator, vbuf->allocation, start_byte, flush_len);
}

GpuMesh *gpu_mesh(uint32_t id) {
    auto it = g_r.meshes.find(id);
    if (it == g_r.meshes.end()) return nullptr;
    GpuMesh &m = *it->second;
    if (!m.buf && !m.cpu->indices.empty()) {
        const uint64_t vb = m.cpu->vertices.size() * sizeof(Vertex);
        m.index_offset = (vb + 15) & ~15ull;
        const uint64_t index_end = m.index_offset + m.cpu->indices.size() * sizeof(uint32_t);
        uint64_t size = index_end;
        const auto &billboards = m.cpu->billboards;
        if (!billboards.empty() && billboards.size() * 6 == m.cpu->indices.size()) {
            m.billboard_offset = (index_end + 15) & ~15ull;
            size = m.billboard_offset + billboards.size() * sizeof(EffectBillboard);
        }
        auto *p = map_mesh_upload(m, size);
        if (!p && m.billboard_offset) {
            m.billboard_offset = 0;
            size = index_end;
            p = map_mesh_upload(m, size);
        }
        if (!p) {
            m.buf.reset();
            m.billboard_offset = 0;
            return &m;
        }
        std::memcpy(p, m.cpu->vertices.data(), vb);
        std::memcpy(p + m.index_offset, m.cpu->indices.data(), m.cpu->indices.size() * 4);
        if (m.billboard_offset)
            std::memcpy(p + m.billboard_offset, billboards.data(), billboards.size() * sizeof(EffectBillboard));
        auto *buffer = static_cast<plume::VulkanBuffer *>(m.buf.get());
        vmaFlushAllocation(g_r.dev->allocator, buffer->allocation, m.vertex_offset, size);
        m.buf->unmap();
        m.index_offset += m.vertex_offset;
        if (m.billboard_offset) m.billboard_offset += m.vertex_offset;
        append_to_mega_vb(m);
        if (!m.cpu->vertices.empty() && (!m.cpu->transient || sun_cascades_enabled())) {
            for (size_t k = 0; k < 3; ++k) m.bmin[k] = m.bmax[k] = m.cpu->vertices.front().p[k];
            for (const Vertex &v : m.cpu->vertices) {
                for (size_t k = 0; k < 3; ++k) {
                    if (v.p[k] < m.bmin[k]) m.bmin[k] = v.p[k];
                    if (v.p[k] > m.bmax[k]) m.bmax[k] = v.p[k];
                }
            }
            m.has_bounds = true;
            if (sun_cascades_enabled()) {
                const sun_cascades::Vec3 lo{m.bmin[0], m.bmin[1], m.bmin[2]};
                const sun_cascades::Vec3 hi{m.bmax[0], m.bmax[1], m.bmax[2]};
                m.sun_bounds = {sun_cascades::scale(sun_cascades::add(lo, hi), 0.5),
                                sun_cascades::scale(sun_cascades::sub(hi, lo), 0.5)};
            }
        }
    }
    return &m;
}

std::unique_ptr<plume::VulkanTexture> make_wrapper(uint64_t image, uint32_t w, uint32_t h, bool depth) {
    auto t = std::make_unique<plume::VulkanTexture>(g_r.dev, (VkImage)image);
    t->desc = plume::RenderTextureDesc::Texture2D(w, h, 1, depth ? plume::RenderFormat::D32_FLOAT : plume::RenderFormat::R8G8B8A8_UNORM,
                                                  depth ? plume::RenderTextureFlag::DEPTH_TARGET : plume::RenderTextureFlag::RENDER_TARGET);
    t->imageFormat = depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    t->fillSubresourceRange();
    t->createImageView(t->imageFormat);
    return t;
}

plume::RenderTexture *wrapper(uint64_t image, uint32_t w, uint32_t h, bool depth) {
    const uint64_t key = image ^ ((uint64_t)w << 48) ^ ((uint64_t)h << 32) ^ (depth ? 1 : 0);
    auto &slot = g_r.wrappers[key];
    if (!slot) slot = make_wrapper(image, w, h, depth);
    auto *t = static_cast<plume::VulkanTexture *>(slot.get());
    t->textureLayout = plume::RenderTextureLayout::GENERAL;  // the backend keeps every image there
    t->barrierStages = plume::RenderBarrierStage::GRAPHICS | plume::RenderBarrierStage::COPY;
    return t;
}

// water surfaces drawn per viewport (split screen: one per view)
void water_view_drawn(size_t triangles, const int32_t sc[4], float ox, float oy) {
    // a view is told apart by where the GS puts it: scissor and XYOFFSET
    static std::map<std::array<int32_t, 6>, std::array<uint64_t, 2>> views;
    auto &n = views[{sc[0], sc[1], sc[2], sc[3], (int32_t)ox, (int32_t)oy}];
    n[0]++;
    n[1] += triangles;
    if ((n[0] & 127) == 0)
        for (auto &v : views)
            std::fprintf(stderr, "[native] water drawn by plume in the view at GS scissor %d,%d-%d,%d XYOFFSET %d,%d: draws %llu triangles %llu\n",
                         v.first[0], v.first[1], v.first[2], v.first[3], v.first[4], v.first[5],
                         (unsigned long long)v.second[0], (unsigned long long)v.second[1]);
}

void ensure_shadow_resources(uint32_t w, uint32_t h) {
    if (!g_r.quad_buf) {
        // full-screen NDC quad (vs_main with identity cx..cw maps p.xy directly to NDC)
        const Vertex qv[4] = {
            {{-1.0f, -1.0f, 0.0f}, {0.0f, 0.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{ 1.0f, -1.0f, 0.0f}, {1.0f, 0.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{-1.0f,  1.0f, 0.0f}, {0.0f, 1.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{ 1.0f,  1.0f, 0.0f}, {1.0f, 1.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
        };
        const uint32_t qi[6] = {0, 1, 2, 2, 1, 3};
        const uint64_t vb = sizeof qv, ib = sizeof qi;
        g_r.quad_buf = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(
            vb + ib, plume::RenderBufferFlag::VERTEX | plume::RenderBufferFlag::INDEX));
        if (g_r.quad_buf) {
            uint8_t *p = (uint8_t *)g_r.quad_buf->map();
            std::memcpy(p, qv, vb);
            std::memcpy(p + vb, qi, ib);
            g_r.quad_buf->unmap();
        }
    }
    if (!g_r.shadow_mask.tex || g_r.shadow_mask.w != w || g_r.shadow_mask.h != h) {
        if (g_r.shadow_mask.tex) {
            Trash t{g_r.vb};
            t.tex = std::move(g_r.shadow_mask.tex);
            for (int i = 0; i < 16; i++) t.sets[i] = std::move(g_r.shadow_mask.sets[i]);
            g_r.trash.push_back(std::move(t));
        }
        if (g_r.shadow_fb) {
            Trash t{g_r.vb};
            t.fb = std::move(g_r.shadow_fb);
            g_r.trash.push_back(std::move(t));
            g_r.shadow_fb_depth = 0;
        }
        g_r.shadow_mask.tex = g_r.dev->createTexture(
            plume::RenderTextureDesc::ColorTarget(w, h, plume::RenderFormat::R8G8B8A8_UNORM));
        g_r.shadow_mask.w = w;
        g_r.shadow_mask.h = h;
    }
}

// Legacy R6 plume_modern scene-reflection helper only (NEVER used by decoupled GI/Shadow/PBR path!).
bool same_modern_scene_camera(const Packet &a, const Packet &b) {
    const uint64_t df = a.frame >= b.frame ? (a.frame - b.frame) : (b.frame - a.frame);
    return df <= 3 && a.near_z == b.near_z && a.far_z == b.far_z &&
           a.fov_scale == b.fov_scale && a.aspect == b.aspect &&
           std::memcmp(a.rotation, b.rotation, sizeof a.rotation) == 0 &&
           std::memcmp(a.position, b.position, sizeof a.position) == 0 &&
           std::memcmp(a.viewport, b.viewport, sizeof a.viewport) == 0;
}

// Explicit dynamic local light extraction — strictly scoped to PASS_PARTICLE / PASS_FLARE
// and explicitly material-flagged emissive / fire / spark draws (Heuristic #9 removed).
void observe_dynamic_light(const Item &it) {
    const Packet &p = it.p;
    SunMaps &maps = g_r.sun_maps;
    if (!it.mesh || !it.mesh->cpu || it.second) return;
    if (maps.dyn_lights_cur.size() >= 32) return;

    const Material *mat = it.tex && it.tex->mat >= 0 ? &g_mats[static_cast<size_t>(it.tex->mat)] : nullptr;

    auto push_merged = [&](float wx, float wy, float wz, float rad, float r, float g, float b, float inten) {
        if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) return;
        for (auto &dl : maps.dyn_lights_cur) {
            const float dx = dl.pos[0] - wx, dy = dl.pos[1] - wy, dz = dl.pos[2] - wz;
            if (dx * dx + dy * dy + dz * dz < 6.25f) { // merge within 2.5m
                dl.intensity = std::min(dl.intensity + inten * 0.35f, 5.0f);
                dl.radius = std::max(dl.radius, rad);
                return;
            }
        }
        if (maps.dyn_lights_cur.size() < 32) {
            maps.dyn_lights_cur.push_back({{wx, wy, wz}, rad, {r, g, b}, inten});
        }
    };

    if (p.pass_tag == RenderPassTag::PASS_PARTICLE) {
        const bool is_fire = (mat && (mat->cls == C_VFX_FIRE || mat->cls == C_VFX_SPARK || mat->emissive));
        if (!is_fire) return;
        const auto &bbs = it.mesh->cpu->billboards;
        if (!bbs.empty()) {
            const size_t step = std::max<size_t>(1, bbs.size() / 8);
            for (size_t i = 0; i < bbs.size(); i += step) {
                const auto &bb = bbs[i];
                if (bb.rgba[3] < 8) continue;
                const float r = float(bb.rgba[0]) / 128.0f;
                const float g = float(bb.rgba[1]) / 128.0f;
                const float b = float(bb.rgba[2]) / 128.0f;
                float cr = 1.00f, cg = 0.44f, cb = 0.10f;
                float rad = std::clamp(bb.radius * 5.5f + 5.5f, 6.5f, 11.5f);
                float inten = std::clamp(bb.radius * 2.5f + 2.4f, 2.4f, 4.2f);
                if (r > g * 1.45f && r > b * 1.65f) {
                    cr = 1.00f; cg = 0.14f; cb = 0.06f;
                    rad = 6.2f; inten = 2.0f;
                } else if (b > r * 1.45f && b > g * 1.25f) {
                    cr = 0.16f; cg = 0.42f; cb = 1.00f;
                    rad = 7.5f; inten = 2.4f;
                }
                push_merged(bb.center[0], bb.center[1], bb.center[2], rad, cr, cg, cb, inten);
            }
        }
        return;
    }

    if ((p.pass_tag == RenderPassTag::PASS_VEHICLE || p.pass_tag == RenderPassTag::PASS_PROP) &&
        mat && (mat->emissive || mat->cls == C_VFX_FIRE || mat->cls == C_VFX_SPARK)) {
        const auto &b = it.mesh->sun_bounds;
        const float lx = float(b.center[0]), ly = float(b.center[1]), lz = float(b.center[2]);
        const float wx = p.model[0] * lx + p.model[1] * ly + p.model[2] * lz + p.model[3];
        const float wy = p.model[4] * lx + p.model[5] * ly + p.model[6] * lz + p.model[7];
        const float wz = p.model[8] * lx + p.model[9] * ly + p.model[10] * lz + p.model[11];
        const bool is_warn = (mat->emissive && mat->cls != C_VFX_FIRE);
        push_merged(wx, wy, wz, is_warn ? 6.2f : 8.0f,
                    1.00f, is_warn ? 0.16f : 0.44f, is_warn ? 0.06f : 0.10f,
                    is_warn ? 1.9f : 3.0f);
    }
}

// Explicit RenderPassTag caster collection (Heuristics #2, #5, #6 completely removed!).
// Only PASS_VEHICLE and PASS_PROP submit here; NEVER resets sun_view on camera shake or AI draws.
void observe_sun_caster(const Item &it) {
    const Packet &p = it.p;
    if (p.pass_tag != RenderPassTag::PASS_VEHICLE && p.pass_tag != RenderPassTag::PASS_PROP)
        return;
    if (!it.mesh || !it.mesh->buf) return;
    // Skip AFAIL second pass when Pass 1 already emitted the solid mesh (unless Pass 1 was NEVER).
    const uint32_t atst = (it.pc.mode[0] >> M_ATST_SHIFT) & 7u;
    if (it.second && !(p.pass_tag == RenderPassTag::PASS_VEHICLE && atst == 0u))
        return;

    const Material *mat = it.tex && it.tex->mat >= 0 ? &g_mats[static_cast<size_t>(it.tex->mat)] : nullptr;
    if (mat && (mat->surface == "fake_shadow" || mat->surface == "sky" || mat->surface == "backdrop" ||
                mat->surface == "water" || mat->surface == "glass" || mat->surface == "emissive_light" ||
                mat->surface == "fx" || mat->cls == C_GLASS || mat->cls == C_WATER || mat->cls == C_UNLIT ||
                (mat->cls >= C_VFX_FIRE && mat->cls <= C_VFX_SPARK) || mat->emissive)) {
        return;
    }

    const bool is_cutout = (p.pass_tag == RenderPassTag::PASS_PROP) && mat && (mat->cls == C_FOLIAGE);
    plume::RenderDescriptorSet *ate_set = nullptr;
    if (is_cutout) {
        if (!it.tex) return;
        const uint32_t mx = it.pc.mode[0];
        const uint32_t samp = 8 | (((mx >> M_WMS_SHIFT) & 3) ? 2u : 0u) | (((mx >> M_WMT_SHIFT) & 3) ? 4u : 0u);
        ate_set = texture_set(it.tex, samp);
        if (!ate_set || !static_cast<plume::VulkanDescriptorSet *>(ate_set)->vk) return;
    }

    const GpuMesh &mesh = *it.mesh;
    SunCaster caster{};
    std::copy_n(p.model, 12, caster.model);
    // Preserve the exact clip matrix computed by flush() so Pass 1B G-Buffer matches main scene depth bit-for-bit!
    std::memcpy(caster.clip_rows[0], it.pc.cx, 16);
    std::memcpy(caster.clip_rows[1], it.pc.cy, 16);
    std::memcpy(caster.clip_rows[2], it.pc.cz, 16);
    std::memcpy(caster.clip_rows[3], it.pc.cw, 16);
    caster.has_clip_rows = true;
    caster.bounds = mesh.sun_bounds;
    caster.buffer = mesh.buf.get();
    caster.ate_set = ate_set;
    caster.tex = it.tex;
    caster.vertex_offset = mesh.vertex_offset;
    caster.index_offset = mesh.index_offset;
    caster.vertex_bytes = static_cast<uint32_t>(mesh.cpu->vertices.size() * sizeof(Vertex));
    caster.index_count = static_cast<uint32_t>(mesh.cpu->indices.size());
    caster.kind = p.kind;
    caster.pass_tag = p.pass_tag;
    caster.is_prelit = (!mesh.cpu->vertices.empty() && mesh.cpu->vertices[0].n[3] == 0);
    const bool is_car_body = (p.pass_tag == RenderPassTag::PASS_VEHICLE) ||
                             (mat && (mat->cls == C_PAINT || mat->cls == C_CHROME || mat->cls == C_RUST_METAL));
    caster.surface_kind = is_car_body ? 2u : 1u;
    const uint32_t mx = it.pc.mode[0];
    caster.sampler_clamp = uint8_t((((mx >> M_WMS_SHIFT) & 3u) ? 1u : 0u) | (((mx >> M_WMT_SHIFT) & 3u) ? 2u : 0u));
    if (it.tex && it.tex->pbr_packed_orm != 0u) {
        caster.pbr_packed_orm = it.tex->pbr_packed_orm;
    } else {
        caster.pbr_packed_orm = pbr_bible_orm_for_material(mat, is_car_body, {});
    }
    g_r.sun_view.casters.push_back(caster);
}

struct SunConstants {
    float ray[3][4];
    float box[2][4];
    float depth_fade[4], surface[4], transition[4];
};
static_assert(sizeof(SunConstants) == 128, "cascade push constant layout");

struct NightTowerGpu {
    float axis_x[4];
    float axis_y[4];
    float axis_z[4];
    float params[4];
    float pos_r[4];
    float col_i[4];
};

struct DynLightGpu {
    float pos_r[4];
    float col_i[4];
};

struct GiShadowConstants {
    float world_ray[3][4];
    float cam_pos_day[4];
    float sun_dir_int[4];
    float sun_col_exp[4];
    float sky_top_amb[4];
    float sky_hor_fog[4];
    float ground_meta[4];
    float extra[4];
    float sky_vis_box[4];
    float sky_vis_meta[4];
    NightTowerGpu towers[4];
    DynLightGpu dyn_lights[8];
    float hdri_meta[4];
    float hdri_hor[4];
    float hdri_sh9[9][4];
    float ssr_vp[4][4];
    float prev_vp[4][4];
    float taa_meta[4];
};
static_assert(sizeof(GiShadowConstants) == 1152, "GI+shadow+HDRI+SSR+TAA UBO layout");

// Phase 2: GPU-Instanced 3D Infield & Trackside Grass (1 draw call, live 12-car flattening!)
struct GrassInstance {
    float pos_h[4];    // xyz = world base (+Y UP), w = blade height (m)
    float rot_col[4];  // x = yaw_rad, y = lean, z = color_seed (0..1), w = ground_vlum
};
static_assert(sizeof(GrassInstance) == 32, "GrassInstance stride");

struct GrassUniforms {
    float vp[4][4];
    float time_cam[4];
    float sun_axis[3][4];
    float sun_box[4];
    float sun_meta[4];
    float cars[12][4];
};
static_assert(sizeof(GrassUniforms) == 352, "GrassUniforms UBO layout");

// Phase 1: Resident Per-Track Prefiltered FP16 HDRI IBL + 4K Sky Dome (.hibl) loader
struct HiblFileHeader {
    char magic[4];
    uint32_t version;
    float sun_azimuth;
    float sun_elevation;
    uint32_t flags;
    float horizon_tint[4];
    float sh9[9][4];
    uint32_t sky_w, sky_h;
    uint32_t spec_w, spec_h, spec_mips, reserved;
};

struct HdriPackGpu {
    bool valid = false;
    bool attempted = false;
    float sun_azimuth = 0.0f;
    float sun_elevation = 0.6f;
    uint32_t flags = 0;
    uint32_t spec_mips = 1;
    float horizon_tint[4] = {};
    float sh9[9][4] = {};
    std::unique_ptr<Texture> sky_tex;
    std::unique_ptr<Texture> spec_tex;
};

std::unordered_map<std::string, HdriPackGpu> g_hdri_packs;
std::string g_hdri_bound_preset;
std::atomic<bool> g_classic_sky{false};

std::string hdri_preset_for_track(std::string_view track_name, bool is_day) {
    if (!track_name.empty()) {
        std::string s(track_name);
        for (char &ch : s) if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
        if (s.find("SPRING") != std::string::npos) return "spring1_day";
        if (s.find("MANKATO") != std::string::npos) return "mankato_day";
        if (s.find("DENNISON") != std::string::npos) return "dennison_day";
        if (s.find("DUNDAS") != std::string::npos) return "dundas_day";
        if (s.find("EAGAN") != std::string::npos) return "eagan_day";
        if (s.find("HASTINGS") != std::string::npos) return "hastings_night";
        if (s.find("KENYON") != std::string::npos) return "kenyon_night";
        if (s.find("ANOKA") != std::string::npos || s.find("GILROY") != std::string::npos) return "anoka_night";
        if (s.find("BAXTER") != std::string::npos || s.find("BEMIDJI") != std::string::npos) return "baxter_night";
        if (s.find("AFTON") != std::string::npos || s.find("WOODLY") != std::string::npos ||
            s.find("HOMEBASE") != std::string::npos || s.find("WELCH") != std::string::npos) return "afton_day";
    }
    return is_day ? "afton_day" : "anoka_night";
}

HdriPackGpu *ensure_hdri_pack(const std::string &preset) {
    auto &entry = g_hdri_packs[preset];
    if (entry.attempted) return entry.valid ? &entry : nullptr;
    entry.attempted = true;
    std::vector<std::filesystem::path> cands = {
        std::filesystem::path("assets/hdri_pack") / (preset + ".hibl"),
        std::filesystem::path("../assets/hdri_pack") / (preset + ".hibl"),
    };
    std::filesystem::path found;
    for (const auto &c : cands) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(c, ec)) { found = c; break; }
    }
    if (found.empty()) return nullptr;
    const std::string p_utf8 = host_path_utf8(found);
    std::unique_ptr<FILE, decltype(&std::fclose)> f(host_fopen(p_utf8.c_str(), "rb"), &std::fclose);
    if (!f) return nullptr;
    HiblFileHeader hdr{};
    if (std::fread(&hdr, 1, sizeof hdr, f.get()) != sizeof hdr ||
        std::memcmp(hdr.magic, "HIBL", 4) != 0 || hdr.version != 1u ||
        hdr.sky_w == 0 || hdr.sky_h == 0 || hdr.spec_w == 0 || hdr.spec_h == 0 ||
        hdr.spec_mips == 0 || hdr.spec_mips > 12u) {
        std::fprintf(stderr, "[hdri] invalid .hibl header in %s\n", p_utf8.c_str());
        return nullptr;
    }

    auto read_fp16_tex = [&](uint32_t w, uint32_t h, uint32_t mips) -> std::unique_ptr<Texture> {
        auto tex = std::make_unique<Texture>();
        uint8_t *dst = prepare_upload_fmt(*tex, w, h, mips, plume::RenderFormat::R16G16B16A16_FLOAT, 8u);
        if (!dst) return nullptr;
        bool ok = true;
        for (uint32_t l = 0; l < mips && ok; ++l) {
            const uint32_t lw = std::max(1u, w >> l);
            const uint32_t lh = std::max(1u, h >> l);
            const uint32_t row = lw * 8u;
            const uint32_t pitch = (row + 255u) & ~255u;
            for (uint32_t y = 0; y < lh && ok; ++y) {
                ok = (std::fread(dst + tex->offset[l] + size_t(y) * pitch, 1, row, f.get()) == row);
            }
        }
        tex->staging->unmap();
        if (!ok) return nullptr;
        tex->pending_upload = true;
        g_r.uploads.push_back(tex.get());
        return tex;
    };

    entry.sky_tex = read_fp16_tex(hdr.sky_w, hdr.sky_h, 1u);
    entry.spec_tex = read_fp16_tex(hdr.spec_w, hdr.spec_h, hdr.spec_mips);
    if (!entry.sky_tex || !entry.spec_tex) {
        entry.sky_tex.reset();
        entry.spec_tex.reset();
        return nullptr;
    }
    entry.sun_azimuth = hdr.sun_azimuth;
    entry.sun_elevation = hdr.sun_elevation;
    entry.flags = hdr.flags;
    entry.spec_mips = hdr.spec_mips;
    std::memcpy(entry.horizon_tint, hdr.horizon_tint, sizeof entry.horizon_tint);
    std::memcpy(entry.sh9, hdr.sh9, sizeof entry.sh9);
    entry.valid = true;
    std::fprintf(stderr, "[hdri] loaded resident %s (sky=%ux%u, spec=%ux%u %u mips, sun_az=%.1f deg, flags=%u)\n",
                 preset.c_str(), hdr.sky_w, hdr.sky_h, hdr.spec_w, hdr.spec_h, hdr.spec_mips,
                 hdr.sun_azimuth * 57.2957795f, hdr.flags);
    return &entry;
}

plume::RenderDescriptorSetDesc sun_receiver_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::TEXTURE, 0, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 1, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 2, 1},
        {plume::RenderDescriptorRangeType::CONSTANT_BUFFER, 3, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 4, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 5, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 6);
}

plume::RenderTexture *ensure_micro_detail_tex() {
    if (!g_pbr_micro_detail_attempted) {
        g_pbr_micro_detail_attempted = true;
        if (!g_pbr_micro_detail_path.empty()) {
            g_pbr_micro_detail_tex = load_pbr_htx_file(g_pbr_micro_detail_path);
            if (g_pbr_micro_detail_tex) {
                std::fprintf(stderr, "[pbr-2a] loaded 1K world micro-detail overlay (%ux%u, %u mips)\n",
                             g_pbr_micro_detail_tex->w, g_pbr_micro_detail_tex->h, g_pbr_micro_detail_tex->levels);
            }
        }
    }
    if (g_pbr_micro_detail_tex && g_pbr_micro_detail_tex->tex) return g_pbr_micro_detail_tex->tex.get();
    if (!g_pbr_neutral_detail_tex) {
        auto t = std::make_unique<Texture>();
        if (uint8_t *dst = prepare_upload(*t, 1, 1, 1)) {
            dst[0] = 128; dst[1] = 128; dst[2] = 128; dst[3] = 255;
            t->staging->unmap();
            t->pending_upload = true;
            g_r.uploads.push_back(t.get());
            g_pbr_neutral_detail_tex = std::move(t);
        }
    }
    return (g_pbr_neutral_detail_tex && g_pbr_neutral_detail_tex->tex)
               ? g_pbr_neutral_detail_tex->tex.get()
               : g_r.white.tex.get();
}

plume::RenderDescriptorSetDesc sun_composite_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::TEXTURE, 0, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 1, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 2, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 3, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 4, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 5, 1},
        {plume::RenderDescriptorRangeType::CONSTANT_BUFFER, 6, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 7, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 8, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 9, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 10, 1},
        {plume::RenderDescriptorRangeType::SAMPLER, 11, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 12, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 13, 1},
        {plume::RenderDescriptorRangeType::SAMPLER, 14, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 15);
}

plume::RenderDescriptorSetDesc hdr_haze_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::TEXTURE, 0, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 1, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 2, 1},
        {plume::RenderDescriptorRangeType::CONSTANT_BUFFER, 3, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 4);
}

plume::RenderDescriptorSetDesc bloom_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::TEXTURE, 0, 1},
        {plume::RenderDescriptorRangeType::SAMPLER, 1, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 2);
}

plume::RenderDescriptorSetDesc hdr_tonemap_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::TEXTURE, 0, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 1, 1},
        {plume::RenderDescriptorRangeType::SAMPLER, 2, 1},
        {plume::RenderDescriptorRangeType::CONSTANT_BUFFER, 3, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 4, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 5, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 6);
}

plume::RenderDescriptorSetDesc grass_desc() {
    static const plume::RenderDescriptorRange ranges[] = {
        {plume::RenderDescriptorRangeType::CONSTANT_BUFFER, 0, 1},
        {plume::RenderDescriptorRangeType::CONSTANT_BUFFER, 1, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 2, 1},
        {plume::RenderDescriptorRangeType::TEXTURE, 3, 1},
    };
    return plume::RenderDescriptorSetDesc(ranges, 4);
}

bool ensure_sun_maps() {
    SunMaps &maps = g_r.sun_maps;
    if (maps.attempted) return maps.caster_pipeline && maps.gbuf_pipeline && maps.mask_pipeline &&
                               maps.composite_pipeline && maps.hdr_haze_pipeline &&
                               maps.bloom_down_pipeline && maps.bloom_up_pipeline && maps.hdr_tonemap_pipeline;
    VkFormatProperties formats{};
    vkGetPhysicalDeviceFormatProperties(g_r.dev->physicalDevice, VK_FORMAT_D32_SFLOAT, &formats);
    maps.attempted = true;
    constexpr VkFormatFeatureFlags flags = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if ((formats.optimalTilingFeatures & flags) != flags) return false;
    using namespace plume;
    namespace Stage = RenderShaderStageFlag;
    const uint32_t max_dim = g_r.dev->physicalDeviceProperties.limits.maxImageDimension2D;
    const uint32_t res = compute_sun_cascade_resolution(std::getenv("EOD_SUN_CASCADE_RES"), max_dim);
    maps.resolution = res;
    const RenderPushConstantRange caster_pc(0, 0, 0, sizeof(SunConstants), Stage::VERTEX);
    const RenderPushConstantRange gbuf_pc(0, 0, 0, sizeof(SunConstants), Stage::VERTEX | Stage::PIXEL);
    const RenderPushConstantRange receiver_pc(0, 0, 0, sizeof(SunConstants), Stage::PIXEL);
    const RenderDescriptorSetDesc desc = sun_receiver_desc();
    const RenderDescriptorSetDesc comp_desc = sun_composite_desc();
    const RenderDescriptorSetDesc tex_desc = scene::texture_desc();
    const RenderDescriptorSetDesc pbr_desc = gbuf_pbr_desc();
    const RenderDescriptorSetDesc haze_d = hdr_haze_desc();
    const RenderDescriptorSetDesc bloom_d = bloom_desc();
    const RenderDescriptorSetDesc tm_d = hdr_tonemap_desc();
    const RenderDescriptorSetDesc gr_d = grass_desc();
    maps.caster_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&caster_pc, 1, nullptr, 0, false, true));
    maps.caster_ate_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&caster_pc, 1, &tex_desc, 1, false, true));
    maps.gbuf_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&gbuf_pc, 1, nullptr, 0, false, true));
    maps.gbuf_ate_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&gbuf_pc, 1, &tex_desc, 1, false, true));
    maps.gbuf_pbr_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&gbuf_pc, 1, &pbr_desc, 1, false, true));
    maps.receiver_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&receiver_pc, 1, &desc, 1));
    maps.composite_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&receiver_pc, 1, &comp_desc, 1));
    maps.hdr_haze_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&receiver_pc, 1, &haze_d, 1));
    maps.bloom_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&receiver_pc, 1, &bloom_d, 1));
    maps.hdr_tonemap_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(&receiver_pc, 1, &tm_d, 1));
    maps.grass_layout = g_r.dev->createPipelineLayout(RenderPipelineLayoutDesc(nullptr, 0, &gr_d, 1, false, true));
    auto caster = g_r.dev->createShader(k_native_vs_sun_caster, sizeof k_native_vs_sun_caster, "vs_sun_caster", RenderShaderFormat::SPIRV);
    auto caster_ate_vs = g_r.dev->createShader(k_native_vs_sun_caster_ate, sizeof k_native_vs_sun_caster_ate, "vs_sun_caster_ate", RenderShaderFormat::SPIRV);
    auto caster_ate_ps = g_r.dev->createShader(k_native_ps_sun_caster_ate, sizeof k_native_ps_sun_caster_ate, "ps_sun_caster_ate", RenderShaderFormat::SPIRV);
    auto gbuf_vs = g_r.dev->createShader(k_native_vs_gbuf, sizeof k_native_vs_gbuf, "vs_gbuf", RenderShaderFormat::SPIRV);
    auto gbuf_ps = g_r.dev->createShader(k_native_ps_gbuf, sizeof k_native_ps_gbuf, "ps_gbuf", RenderShaderFormat::SPIRV);
    auto gbuf_ate_vs = g_r.dev->createShader(k_native_vs_gbuf_ate, sizeof k_native_vs_gbuf_ate, "vs_gbuf_ate", RenderShaderFormat::SPIRV);
    auto gbuf_ate_ps = g_r.dev->createShader(k_native_ps_gbuf_ate, sizeof k_native_ps_gbuf_ate, "ps_gbuf_ate", RenderShaderFormat::SPIRV);
    auto gbuf_pbr_ps = g_r.dev->createShader(k_native_ps_gbuf_pbr, sizeof k_native_ps_gbuf_pbr, "ps_gbuf_pbr", RenderShaderFormat::SPIRV);
    auto gbuf_pbr_ate_ps = g_r.dev->createShader(k_native_ps_gbuf_pbr_ate, sizeof k_native_ps_gbuf_pbr_ate, "ps_gbuf_pbr_ate", RenderShaderFormat::SPIRV);
    auto quad = g_r.dev->createShader(k_native_vs_sun_receiver, sizeof k_native_vs_sun_receiver, "vs_sun_receiver", RenderShaderFormat::SPIRV);
    auto resolve = g_r.dev->createShader(k_native_ps_sun_receiver, sizeof k_native_ps_sun_receiver, "ps_sun_receiver", RenderShaderFormat::SPIRV);
    auto composite = g_r.dev->createShader(k_native_ps_sun_composite, sizeof k_native_ps_sun_composite, "ps_sun_composite", RenderShaderFormat::SPIRV);
    auto hdr_haze = g_r.dev->createShader(k_native_ps_hdr_haze, sizeof k_native_ps_hdr_haze, "ps_hdr_haze", RenderShaderFormat::SPIRV);
    auto bloom_dn = g_r.dev->createShader(k_native_ps_bloom_downsample, sizeof k_native_ps_bloom_downsample, "ps_bloom_downsample", RenderShaderFormat::SPIRV);
    auto bloom_up = g_r.dev->createShader(k_native_ps_bloom_upsample, sizeof k_native_ps_bloom_upsample, "ps_bloom_upsample", RenderShaderFormat::SPIRV);
    auto hdr_tm = g_r.dev->createShader(k_native_ps_hdr_tonemap, sizeof k_native_ps_hdr_tonemap, "ps_hdr_tonemap", RenderShaderFormat::SPIRV);
    auto grass_vs = g_r.dev->createShader(k_native_vs_grass_3d, sizeof k_native_vs_grass_3d, "vs_grass_3d", RenderShaderFormat::SPIRV);
    auto grass_ps = g_r.dev->createShader(k_native_ps_grass_3d, sizeof k_native_ps_grass_3d, "ps_grass_3d", RenderShaderFormat::SPIRV);
    if (!maps.caster_layout || !maps.caster_ate_layout || !maps.gbuf_layout || !maps.gbuf_ate_layout ||
        !maps.gbuf_pbr_layout || !maps.receiver_layout || !maps.composite_layout ||
        !maps.hdr_haze_layout || !maps.bloom_layout || !maps.hdr_tonemap_layout || !maps.grass_layout ||
        !caster || !caster_ate_vs || !caster_ate_ps || !gbuf_vs || !gbuf_ps || !gbuf_ate_vs || !gbuf_ate_ps ||
        !gbuf_pbr_ps || !gbuf_pbr_ate_ps || !quad || !resolve || !composite ||
        !hdr_haze || !bloom_dn || !bloom_up || !hdr_tm || !grass_vs || !grass_ps) return false;
    for (size_t i = 0; i < 2; ++i) {
        maps.depth[i] = g_r.dev->createTexture(RenderTextureDesc::DepthTarget(res, res, RenderFormat::D32_FLOAT));
        if (!maps.depth[i]) return false;
        maps.framebuffer[i] = g_r.dev->createFramebuffer(RenderFramebufferDesc(nullptr, 0, maps.depth[i].get()));
        if (!maps.framebuffer[i]) return false;
    }
    const uint32_t sv_res = sun_cascades::kSkyVisResolution;
    maps.sky_vis_depth = g_r.dev->createTexture(RenderTextureDesc::DepthTarget(sv_res, sv_res, RenderFormat::D32_FLOAT));
    if (!maps.sky_vis_depth) return false;
    maps.sky_vis_fb = g_r.dev->createFramebuffer(RenderFramebufferDesc(nullptr, 0, maps.sky_vis_depth.get()));
    if (!maps.sky_vis_fb) return false;
    maps.night_ubo = g_r.dev->createBuffer(RenderBufferDesc::UploadBuffer(sizeof(GiShadowConstants), RenderBufferFlag::CONSTANT));
    maps.grass_ubo = g_r.dev->createBuffer(RenderBufferDesc::UploadBuffer(sizeof(GrassUniforms), RenderBufferFlag::CONSTANT));
    if (!maps.night_ubo || !maps.grass_ubo) return false;
    if (void *p = maps.night_ubo->map()) {
        std::memset(p, 0, sizeof(GiShadowConstants));
        maps.night_ubo->unmap();
    }
    if (void *p = maps.grass_ubo->map()) {
        std::memset(p, 0, sizeof(GrassUniforms));
        maps.grass_ubo->unmap();
    }
    maps.grass_set = g_r.dev->createDescriptorSet(gr_d);
    if (!maps.grass_set) return false;
    maps.grass_set->setBuffer(0, maps.night_ubo.get(), sizeof(GiShadowConstants));
    maps.grass_set->setBuffer(1, maps.grass_ubo.get(), sizeof(GrassUniforms));
    maps.grass_set->setTexture(2, maps.depth[0].get(), RenderTextureLayout::SHADER_READ);
    maps.grass_set->setTexture(3, maps.sky_vis_depth.get(), RenderTextureLayout::SHADER_READ);
    // Dedicated 1x Trilinear sampler for FP16 equirectangular HDRI sky + prefiltered specular (NO 16x aniso!)
    {
        RenderSamplerDesc hs;
        hs.minFilter = hs.magFilter = RenderFilter::LINEAR;
        hs.mipmapMode = RenderMipmapMode::LINEAR;
        hs.addressU = RenderTextureAddressMode::WRAP;
        hs.addressV = RenderTextureAddressMode::CLAMP;
        hs.addressW = RenderTextureAddressMode::CLAMP;
        hs.anisotropyEnabled = false;
        hs.maxAnisotropy = 1;
        maps.hdri_sampler = g_r.dev->createSampler(hs);
        RenderSamplerDesc ms;
        ms.minFilter = ms.magFilter = RenderFilter::LINEAR;
        ms.mipmapMode = RenderMipmapMode::LINEAR;
        ms.addressU = RenderTextureAddressMode::WRAP;
        ms.addressV = RenderTextureAddressMode::WRAP;
        ms.addressW = RenderTextureAddressMode::CLAMP;
        ms.anisotropyEnabled = true;
        ms.maxAnisotropy = 4;
        maps.micro_sampler = g_r.dev->createSampler(ms);
        if (!maps.hdri_sampler || !maps.micro_sampler) return false;
    }

    const RenderInputSlot slot(0, sizeof(Vertex));
    const RenderInputElement full_elems[] = {
        RenderInputElement("POSITION", 0, 0, RenderFormat::R32G32B32_FLOAT, 0, 0),
        RenderInputElement("TEXCOORD", 0, 1, RenderFormat::R32G32_FLOAT, 0, 12),
        RenderInputElement("NORMAL",   0, 2, RenderFormat::R8G8B8A8_SINT, 0, 20),
        RenderInputElement("COLOR",    0, 3, RenderFormat::R8G8B8A8_UNORM, 0, 24)};
    RenderGraphicsPipelineDesc d;
    d.pipelineLayout = maps.caster_layout.get();
    d.vertexShader = caster.get();
    d.inputSlots = &slot;
    d.inputSlotsCount = 1;
    d.inputElements = full_elems;
    d.inputElementsCount = 1;
    d.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
    d.cullMode = RenderCullMode::NONE;
    d.depthTargetFormat = RenderFormat::D32_FLOAT;
    d.depthEnabled = d.depthWriteEnabled = true;
    d.depthFunction = RenderComparisonFunction::LESS_EQUAL;
    maps.caster_pipeline = g_r.dev->createGraphicsPipeline(d);

    d.pipelineLayout = maps.caster_ate_layout.get();
    d.vertexShader = caster_ate_vs.get();
    d.pixelShader = caster_ate_ps.get();
    d.inputElementsCount = 2;
    maps.caster_ate_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Pass 1B: 2-MRT World-Normal + Linear PBR ORM G-Buffer (Reversed-Z GREATER_EQUAL matching main scene!)
    d = RenderGraphicsPipelineDesc{};
    d.pipelineLayout = maps.gbuf_layout.get();
    d.vertexShader = gbuf_vs.get();
    d.pixelShader = gbuf_ps.get();
    d.inputSlots = &slot;
    d.inputSlotsCount = 1;
    d.inputElements = full_elems;
    d.inputElementsCount = 4;
    d.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
    d.cullMode = RenderCullMode::NONE;
    d.renderTargetCount = 2;
    d.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
    d.renderTargetFormat[1] = RenderFormat::R8G8B8A8_UNORM;
    d.renderTargetBlend[0] = RenderBlendDesc{};
    d.renderTargetBlend[0].renderTargetWriteMask = 15;
    d.renderTargetBlend[1] = RenderBlendDesc{};
    d.renderTargetBlend[1].renderTargetWriteMask = 15;
    d.depthTargetFormat = RenderFormat::D32_FLOAT;
    d.depthEnabled = d.depthWriteEnabled = true;
    d.depthFunction = RenderComparisonFunction::GREATER_EQUAL;
    maps.gbuf_pipeline = g_r.dev->createGraphicsPipeline(d);

    d.pipelineLayout = maps.gbuf_ate_layout.get();
    d.vertexShader = gbuf_ate_vs.get();
    d.pixelShader = gbuf_ate_ps.get();
    maps.gbuf_ate_pipeline = g_r.dev->createGraphicsPipeline(d);

    d.pipelineLayout = maps.gbuf_pbr_layout.get();
    d.vertexShader = gbuf_vs.get();
    d.pixelShader = gbuf_pbr_ps.get();
    maps.gbuf_pbr_pipeline = g_r.dev->createGraphicsPipeline(d);

    d.vertexShader = gbuf_ate_vs.get();
    d.pixelShader = gbuf_pbr_ate_ps.get();
    maps.gbuf_pbr_ate_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Pass 2A: 3-MRT Shadow + Bent-Normal GTAO + SSGI/Contact mask buffer
    d = RenderGraphicsPipelineDesc{};
    d.pipelineLayout = maps.receiver_layout.get();
    d.vertexShader = quad.get();
    d.pixelShader = resolve.get();
    d.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
    d.cullMode = RenderCullMode::NONE;
    d.renderTargetCount = 3;
    d.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    d.renderTargetFormat[1] = RenderFormat::R16G16B16A16_FLOAT;
    d.renderTargetFormat[2] = RenderFormat::R8G8B8A8_UNORM;
    d.renderTargetBlend[0] = RenderBlendDesc{};
    d.renderTargetBlend[0].renderTargetWriteMask = 15;
    d.renderTargetBlend[1] = RenderBlendDesc{};
    d.renderTargetBlend[1].renderTargetWriteMask = 15;
    d.renderTargetBlend[2] = RenderBlendDesc{};
    d.renderTargetBlend[2].renderTargetWriteMask = 15;
    maps.mask_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Pass 2B: Full-screen Decoupled GI + PBR Resolve -> TRUE LINEAR HDR R16G16B16A16_FLOAT!
    d = RenderGraphicsPipelineDesc{};
    d.pipelineLayout = maps.composite_layout.get();
    d.vertexShader = quad.get();
    d.pixelShader = composite.get();
    d.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
    d.cullMode = RenderCullMode::NONE;
    d.renderTargetCount = 1;
    d.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
    d.renderTargetBlend[0] = RenderBlendDesc{};
    d.renderTargetBlend[0].renderTargetWriteMask = 15;
    maps.composite_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Layer 7 Pass 3A: True 3D Depth-Based Aerial Perspective + Night Stadium Haze -> R16G16B16A16_FLOAT
    d.pipelineLayout = maps.hdr_haze_layout.get();
    d.pixelShader = hdr_haze.get();
    maps.hdr_haze_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Layer 7 Pass 3B: 5-Mip Karis HDR Bloom Downsample -> R16G16B16A16_FLOAT (opaque write)
    d.pipelineLayout = maps.bloom_layout.get();
    d.pixelShader = bloom_dn.get();
    maps.bloom_down_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Layer 7 Pass 3B: 5-Mip Tent HDR Bloom Upsample -> R16G16B16A16_FLOAT (hardware ADD: ONE + ONE)
    d.pixelShader = bloom_up.get();
    d.renderTargetBlend[0].blendEnabled = true;
    d.renderTargetBlend[0].srcBlend = RenderBlend::ONE;
    d.renderTargetBlend[0].dstBlend = RenderBlend::ONE;
    d.renderTargetBlend[0].blendOp = RenderBlendOperation::ADD;
    d.renderTargetBlend[0].srcBlendAlpha = RenderBlend::ONE;
    d.renderTargetBlend[0].dstBlendAlpha = RenderBlend::ONE;
    d.renderTargetBlend[0].blendOpAlpha = RenderBlendOperation::ADD;
    maps.bloom_up_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Layer 7 Pass 3C: Linear AgX Filmic Tonemap + Exact sRGB Encode -> s.color (R8G8B8A8_UNORM, mask=7!)
    d = RenderGraphicsPipelineDesc{};
    d.pipelineLayout = maps.hdr_tonemap_layout.get();
    d.vertexShader = quad.get();
    d.pixelShader = hdr_tm.get();
    d.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
    d.cullMode = RenderCullMode::NONE;
    d.renderTargetCount = 1;
    d.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
    d.renderTargetBlend[0] = RenderBlendDesc{};
    d.renderTargetBlend[0].renderTargetWriteMask = 7; // Preserve retail framebuffer alpha!
    maps.hdr_tonemap_pipeline = g_r.dev->createGraphicsPipeline(d);

    // Phase 2: GPU-Instanced 3D Grass -> R16G16B16A16_FLOAT + Reversed-Z D32_FLOAT (GREATER_EQUAL)
    {
        const RenderInputSlot gr_slot(0, sizeof(GrassInstance), RenderInputSlotClassification::PER_INSTANCE_DATA);
        const RenderInputElement gr_elems[] = {
            RenderInputElement("POSITION", 0, 0, RenderFormat::R32G32B32A32_FLOAT, 0, 0),
            RenderInputElement("TEXCOORD", 0, 1, RenderFormat::R32G32B32A32_FLOAT, 0, 16),
        };
        RenderGraphicsPipelineDesc gd{};
        gd.pipelineLayout = maps.grass_layout.get();
        gd.vertexShader = grass_vs.get();
        gd.pixelShader = grass_ps.get();
        gd.inputSlots = &gr_slot;
        gd.inputSlotsCount = 1;
        gd.inputElements = gr_elems;
        gd.inputElementsCount = 2;
        gd.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
        gd.cullMode = RenderCullMode::NONE;
        gd.depthTargetFormat = RenderFormat::D32_FLOAT;
        gd.depthEnabled = true;
        gd.depthWriteEnabled = true;
        gd.depthFunction = RenderComparisonFunction::GREATER_EQUAL;
        gd.renderTargetCount = 1;
        gd.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
        gd.renderTargetBlend[0] = RenderBlendDesc{};
        gd.renderTargetBlend[0].renderTargetWriteMask = 15;
        maps.grass_pipeline = g_r.dev->createGraphicsPipeline(gd);
    }

    auto valid_pl = [](std::unique_ptr<RenderPipeline> &p) {
        if (p && !static_cast<VulkanGraphicsPipeline *>(p.get())->vk) p.reset();
    };
    valid_pl(maps.caster_pipeline);
    valid_pl(maps.caster_ate_pipeline);
    valid_pl(maps.gbuf_pipeline);
    valid_pl(maps.gbuf_ate_pipeline);
    valid_pl(maps.gbuf_pbr_pipeline);
    valid_pl(maps.gbuf_pbr_ate_pipeline);
    valid_pl(maps.mask_pipeline);
    valid_pl(maps.composite_pipeline);
    valid_pl(maps.hdr_haze_pipeline);
    valid_pl(maps.bloom_down_pipeline);
    valid_pl(maps.bloom_up_pipeline);
    valid_pl(maps.hdr_tonemap_pipeline);
    valid_pl(maps.grass_pipeline);
    return maps.caster_pipeline && maps.caster_ate_pipeline && maps.gbuf_pipeline &&
           maps.gbuf_ate_pipeline && maps.gbuf_pbr_pipeline && maps.gbuf_pbr_ate_pipeline &&
           maps.mask_pipeline && maps.composite_pipeline && maps.hdr_haze_pipeline &&
           maps.bloom_down_pipeline && maps.bloom_up_pipeline && maps.hdr_tonemap_pipeline;
}

bool bind_sun_target(const gs::hw::NativeSurfaces &surface) {
    SunMaps &maps = g_r.sun_maps;
    if (maps.receiver_set && maps.composite_set && maps.hdr_haze_set && maps.hdr_tonemap_set &&
        maps.shadow_mask && maps.ao_mask && maps.gi_mask && maps.mask_fb &&
        maps.albedo_copy && maps.gbuf_normal && maps.gbuf_mat && maps.gbuf_depth && maps.gbuf_fb && maps.sky_vis_depth &&
        maps.hdr_color && maps.hdr_hazed && maps.hdr_fb && maps.hdr_fx_fb && maps.hdr_hazed_fb &&
        maps.bloom_mip[0] && maps.bloom_fb[0] &&
        maps.color_image == surface.color && maps.depth_image == surface.depth &&
        maps.size[0] == surface.width && maps.size[1] == surface.height)
        return true;

    if (maps.receiver_set || maps.composite_set || maps.hdr_haze_set || maps.hdr_tonemap_set) {
        Trash t{g_r.vb};
        t.sets[0] = std::move(maps.receiver_set);
        t.sets[1] = std::move(maps.composite_set);
        t.fb = std::move(maps.scene_framebuffer);
        t.tex = std::move(maps.scene_color);
        g_r.trash.push_back(std::move(t));
        Trash t2{g_r.vb};
        t2.sets[0] = std::move(maps.hdr_haze_set);
        t2.sets[1] = std::move(maps.hdr_tonemap_set);
        t2.fb = std::move(maps.hdr_fx_fb);
        t2.tex = std::move(maps.scene_depth);
        g_r.trash.push_back(std::move(t2));
    }
    const uint32_t sw = surface.width, sh = surface.height;
    const uint32_t mscale = (sw >= 1280u) ? 2u : 1u;
    const uint32_t mw = std::max(1u, sw / mscale);
    const uint32_t mh = std::max(1u, sh / mscale);
    if (!maps.shadow_mask || !maps.ao_mask || !maps.gi_mask || maps.mask_size[0] != mw || maps.mask_size[1] != mh) {
        if (maps.shadow_mask) { Trash q{g_r.vb}; q.fb = std::move(maps.mask_fb); q.tex = std::move(maps.shadow_mask); g_r.trash.push_back(std::move(q)); }
        if (maps.ao_mask)     { Trash q{g_r.vb}; q.tex = std::move(maps.ao_mask); g_r.trash.push_back(std::move(q)); }
        if (maps.gi_mask)     { Trash q{g_r.vb}; q.tex = std::move(maps.gi_mask); g_r.trash.push_back(std::move(q)); }
        maps.shadow_mask = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(mw, mh, plume::RenderFormat::R8G8B8A8_UNORM));
        maps.ao_mask     = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(mw, mh, plume::RenderFormat::R16G16B16A16_FLOAT));
        maps.gi_mask     = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(mw, mh, plume::RenderFormat::R8G8B8A8_UNORM));
        if (!maps.shadow_mask || !maps.ao_mask || !maps.gi_mask) return false;
        const plume::RenderTexture *m_att[] = {maps.shadow_mask.get(), maps.ao_mask.get(), maps.gi_mask.get()};
        maps.mask_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(m_att, 3));
        if (!maps.mask_fb) return false;
        maps.mask_size[0] = mw;
        maps.mask_size[1] = mh;
        maps.mask_scale = mscale;
    }
    if (!maps.albedo_copy || !maps.gbuf_normal || !maps.gbuf_mat || !maps.gbuf_depth ||
        !maps.hdr_color || !maps.hdr_hazed || !maps.bloom_mip[0] || !maps.taa_hist || maps.size[0] != sw || maps.size[1] != sh) {
        if (maps.gbuf_normal) { Trash q{g_r.vb}; q.fb = std::move(maps.gbuf_fb); q.tex = std::move(maps.gbuf_normal); g_r.trash.push_back(std::move(q)); }
        if (maps.gbuf_mat)    { Trash q{g_r.vb}; q.tex = std::move(maps.gbuf_mat); g_r.trash.push_back(std::move(q)); }
        if (maps.gbuf_depth)  { Trash q{g_r.vb}; q.tex = std::move(maps.gbuf_depth); g_r.trash.push_back(std::move(q)); }
        if (maps.albedo_copy) { Trash q{g_r.vb}; q.tex = std::move(maps.albedo_copy); g_r.trash.push_back(std::move(q)); }
        if (maps.taa_hist)    { Trash q{g_r.vb}; q.tex = std::move(maps.taa_hist); g_r.trash.push_back(std::move(q)); }
        maps.taa_hist_valid = false;
        if (maps.hdr_color)   { Trash q{g_r.vb}; q.fb = std::move(maps.hdr_fb); q.tex = std::move(maps.hdr_color); g_r.trash.push_back(std::move(q)); }
        if (maps.hdr_hazed)   { Trash q{g_r.vb}; q.fb = std::move(maps.hdr_hazed_fb); q.tex = std::move(maps.hdr_hazed); g_r.trash.push_back(std::move(q)); }
        for (uint32_t m = 0; m < SunMaps::kBloomMips; ++m) {
            if (maps.bloom_mip[m] || maps.bloom_fb[m] || maps.bloom_down_set[m]) {
                Trash q{g_r.vb};
                q.fb = std::move(maps.bloom_fb[m]);
                q.tex = std::move(maps.bloom_mip[m]);
                q.sets[0] = std::move(maps.bloom_down_set[m]);
                if (m + 1 < SunMaps::kBloomMips) q.sets[1] = std::move(maps.bloom_up_set[m]);
                g_r.trash.push_back(std::move(q));
            }
        }
        maps.albedo_copy = g_r.dev->createTexture(plume::RenderTextureDesc::Texture2D(sw, sh, 1, plume::RenderFormat::R8G8B8A8_UNORM));
        maps.taa_hist    = g_r.dev->createTexture(plume::RenderTextureDesc::Texture2D(sw, sh, 1, plume::RenderFormat::R8G8B8A8_UNORM));
        maps.gbuf_normal = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(sw, sh, plume::RenderFormat::R16G16B16A16_FLOAT));
        maps.gbuf_mat    = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(sw, sh, plume::RenderFormat::R8G8B8A8_UNORM));
        maps.gbuf_depth  = g_r.dev->createTexture(plume::RenderTextureDesc::DepthTarget(sw, sh, plume::RenderFormat::D32_FLOAT));
        maps.hdr_color   = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(sw, sh, plume::RenderFormat::R16G16B16A16_FLOAT));
        maps.hdr_hazed   = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(sw, sh, plume::RenderFormat::R16G16B16A16_FLOAT));
        if (!maps.albedo_copy || !maps.taa_hist || !maps.gbuf_normal || !maps.gbuf_mat || !maps.gbuf_depth || !maps.hdr_color || !maps.hdr_hazed)
            return false;
        const plume::RenderTexture *gb_att[] = {maps.gbuf_normal.get(), maps.gbuf_mat.get()};
        maps.gbuf_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(gb_att, 2, maps.gbuf_depth.get()));
        const plume::RenderTexture *hc_att[] = {maps.hdr_color.get()};
        maps.hdr_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(hc_att, 1));
        const plume::RenderTexture *hh_att[] = {maps.hdr_hazed.get()};
        maps.hdr_hazed_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(hh_att, 1));
        if (!maps.gbuf_fb || !maps.hdr_fb || !maps.hdr_hazed_fb) return false;

        uint32_t bw = std::max(1u, sw / 2u), bh = std::max(1u, sh / 2u);
        for (uint32_t m = 0; m < SunMaps::kBloomMips; ++m) {
            maps.bloom_size[m][0] = bw;
            maps.bloom_size[m][1] = bh;
            maps.bloom_mip[m] = g_r.dev->createTexture(plume::RenderTextureDesc::ColorTarget(bw, bh, plume::RenderFormat::R16G16B16A16_FLOAT));
            if (!maps.bloom_mip[m]) return false;
            const plume::RenderTexture *bm_att[] = {maps.bloom_mip[m].get()};
            maps.bloom_fb[m] = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(bm_att, 1));
            if (!maps.bloom_fb[m]) return false;
            bw = std::max(1u, bw / 2u);
            bh = std::max(1u, bh / 2u);
        }
        const auto sampled_init = plume::RenderTextureLayout::SHADER_READ;
        // Sampler 14 = linear filter + CLAMP U + CLAMP V (ideal for bloom pyramid!)
        plume::RenderSampler *lin_clamp = g_r.samplers[14].get();
        for (uint32_t m = 0; m < SunMaps::kBloomMips; ++m) {
            maps.bloom_down_set[m] = g_r.dev->createDescriptorSet(bloom_desc());
            if (!maps.bloom_down_set[m]) return false;
            plume::RenderTexture *src_tex = (m == 0) ? maps.hdr_hazed.get() : maps.bloom_mip[m - 1].get();
            maps.bloom_down_set[m]->setTexture(0, src_tex, sampled_init);
            maps.bloom_down_set[m]->setSampler(1, lin_clamp);
        }
        for (uint32_t m = 0; m + 1 < SunMaps::kBloomMips; ++m) {
            maps.bloom_up_set[m] = g_r.dev->createDescriptorSet(bloom_desc());
            if (!maps.bloom_up_set[m]) return false;
            maps.bloom_up_set[m]->setTexture(0, maps.bloom_mip[m + 1].get(), sampled_init);
            maps.bloom_up_set[m]->setSampler(1, lin_clamp);
        }
    }
    auto color = make_wrapper(surface.color, sw, sh, false);
    auto depth = make_wrapper(surface.depth, sw, sh, true);
    const plume::RenderTexture *attachments[] = {color.get()};
    auto framebuffer = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(attachments, 1));
    const plume::RenderTexture *hdr_fx_att[] = {maps.hdr_color.get()};
    auto hdr_fx_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(hdr_fx_att, 1, depth.get()));
    auto set = g_r.dev->createDescriptorSet(sun_receiver_desc());
    auto cset = g_r.dev->createDescriptorSet(sun_composite_desc());
    auto hset = g_r.dev->createDescriptorSet(hdr_haze_desc());
    auto tmset = g_r.dev->createDescriptorSet(hdr_tonemap_desc());
    if (!framebuffer || !hdr_fx_fb || !set || !cset || !hset || !tmset ||
        !static_cast<plume::VulkanFramebuffer *>(framebuffer.get())->vk ||
        !static_cast<plume::VulkanFramebuffer *>(hdr_fx_fb.get())->vk ||
        !static_cast<plume::VulkanDescriptorSet *>(set.get())->vk ||
        !static_cast<plume::VulkanDescriptorSet *>(cset.get())->vk ||
        !static_cast<plume::VulkanDescriptorSet *>(hset.get())->vk ||
        !static_cast<plume::VulkanDescriptorSet *>(tmset.get())->vk) return false;
    const auto sampled = plume::RenderTextureLayout::SHADER_READ;
    set->setTexture(0, depth.get(), sampled);
    set->setTexture(1, maps.depth[0].get(), sampled);
    set->setTexture(2, maps.depth[1].get(), sampled);
    set->setBuffer(3, maps.night_ubo.get(), sizeof(GiShadowConstants));
    set->setTexture(4, maps.albedo_copy.get(), sampled);
    set->setTexture(5, maps.gbuf_normal.get(), sampled);

    cset->setTexture(0, maps.shadow_mask.get(), sampled);
    cset->setTexture(1, maps.ao_mask.get(), sampled);
    cset->setTexture(2, depth.get(), sampled);
    cset->setTexture(3, maps.albedo_copy.get(), sampled);
    cset->setTexture(4, maps.gbuf_normal.get(), sampled);
    cset->setTexture(5, maps.gbuf_depth.get(), sampled);
    cset->setBuffer(6, maps.night_ubo.get(), sizeof(GiShadowConstants));
    cset->setTexture(7, maps.sky_vis_depth.get(), sampled);
    cset->setTexture(8, maps.gi_mask.get(), sampled);
    cset->setTexture(9, maps.gbuf_mat.get(), sampled);
    cset->setTexture(10, ensure_micro_detail_tex(), sampled);
    cset->setSampler(11, maps.micro_sampler.get());
    cset->setTexture(12, g_r.white.tex.get(), sampled);
    cset->setTexture(13, g_r.white.tex.get(), sampled);
    cset->setSampler(14, maps.hdri_sampler.get()); // Dedicated 1x Trilinear WRAP_U+CLAMP_V for FP16 HDRI!
    g_hdri_bound_preset.clear();

    hset->setTexture(0, maps.hdr_color.get(), sampled);
    hset->setTexture(1, depth.get(), sampled);
    hset->setTexture(2, maps.sky_vis_depth.get(), sampled);
    hset->setBuffer(3, maps.night_ubo.get(), sizeof(GiShadowConstants));

    tmset->setTexture(0, maps.hdr_hazed.get(), sampled);
    tmset->setTexture(1, maps.bloom_mip[0].get(), sampled);
    tmset->setSampler(2, g_r.samplers[14].get());
    tmset->setBuffer(3, maps.night_ubo.get(), sizeof(GiShadowConstants));
    tmset->setTexture(4, depth.get(), sampled);
    tmset->setTexture(5, maps.taa_hist.get(), sampled);

    maps.scene_color = std::move(color);
    maps.scene_depth = std::move(depth);
    maps.scene_framebuffer = std::move(framebuffer);
    maps.hdr_fx_fb = std::move(hdr_fx_fb);
    maps.receiver_set = std::move(set);
    maps.composite_set = std::move(cset);
    maps.hdr_haze_set = std::move(hset);
    maps.hdr_tonemap_set = std::move(tmset);
    maps.color_image = surface.color;
    maps.depth_image = surface.depth;
    maps.size[0] = sw;
    maps.size[1] = sh;
    ++maps.scene_binds;
    std::fprintf(stderr, "[sun] Layer 7 HDR+Bloom+AgX bound %ux%u (mask %ux%u, bloom 5-mip %ux%u..%ux%u)\n",
                 sw, sh, mw, mh, maps.bloom_size[0][0], maps.bloom_size[0][1],
                 maps.bloom_size[SunMaps::kBloomMips - 1][0], maps.bloom_size[SunMaps::kBloomMips - 1][1]);
    return true;
}

std::atomic<int> g_shadow_debug_mode{0}; // 0=Final, 1=Cascade/AO Mask, 2=Contact+GTAO, 3=Stock PS2 Classic A/B
std::mutex g_shadow_lab_mtx;
ShadowLabStats g_shadow_lab_stats{};
bool g_shadow_sun_ov_enabled = false;
float g_shadow_sun_ov_dir[3] = {0.35f, -0.82f, -0.45f};

// Resolve authoritative light direction directly from EE ViewportRenderFinish snapshot (zero guessing!).
sun_cascades::Vec3 resolve_viewport_sun_dir(const Packet &vp_pkt) {
    bool has_ov = false;
    float ov_dir[3] = {};
    {
        std::lock_guard<std::mutex> lk(g_shadow_lab_mtx);
        has_ov = g_shadow_sun_ov_enabled;
        std::memcpy(ov_dir, g_shadow_sun_ov_dir, sizeof(ov_dir));
    }
    if (has_ov) return sun_cascades::unit({ov_dir[0], ov_dir[1], ov_dir[2]});
    if (vp_pkt.editor_environment && environment_override()) {
        const auto *eo = environment_override();
        return sun_cascades::unit({eo->sun_dir[0], std::max(0.10, -double(eo->sun_dir[1])), eo->sun_dir[2]});
    }
    const bool is_day = sun_cascades::daylight(vp_pkt.fogcol);
    if (is_day) {
        const double sl2 = double(vp_pkt.light[0]) * vp_pkt.light[0] +
                           double(vp_pkt.light[1]) * vp_pkt.light[1] +
                           double(vp_pkt.light[2]) * vp_pkt.light[2];
        if (std::isfinite(sl2) && sl2 > 1e-6 && vp_pkt.light[1] < -0.05f) {
            return sun_cascades::unit({-double(vp_pkt.light[0]), -double(vp_pkt.light[1]), -double(vp_pkt.light[2])});
        }
    } else if (g_ram) {
        uint32_t fcnt = 0;
        std::memcpy(&fcnt, g_ram + 0x003DBF68u, 4);
        fcnt = std::min(fcnt, 24u);
        const double cx = vp_pkt.position[0], cy = vp_pkt.position[1], cz = vp_pkt.position[2];
        double best_d2 = 1e18, bx = 0.0, by = 0.0, bz = 0.0;
        bool found = false;
        for (uint32_t fi = 0; fi < fcnt; ++fi) {
            float fpos[3] = {};
            std::memcpy(fpos, g_ram + 0x003DBB48u + fi * 0x2Cu + 0x04u, 12);
            if (!std::isfinite(fpos[0]) || !std::isfinite(fpos[1]) || !std::isfinite(fpos[2])) continue;
            const double dx = fpos[0] - cx, dy = fpos[1] - cy, dz = fpos[2] - cz;
            const double d2 = dx * dx + dz * dz;
            if (dy > 4.0 && d2 < best_d2 && d2 > 1.0) {
                best_d2 = d2; bx = dx; by = dy; bz = dz; found = true;
            }
        }
        if (found) {
            const double horiz = std::sqrt(bx * bx + bz * bz);
            const double scale_h = (horiz > 1e-4) ? (std::min(horiz, by * 1.15) / horiz) : 0.0;
            return sun_cascades::unit({bx * scale_h, std::max(by, 12.0), bz * scale_h});
        }
    }
    return sun_cascades::unit({0.38, 0.84, -0.38});
}

inline bool decoupled_gi_active() {
    return !g_config.remaster_engine && !g_config.plume_modern &&
           g_shadow_debug_mode.load(std::memory_order_relaxed) != 3 &&
           eod::engine::active_track() != nullptr && !g_r.interior_view.model;
}

uint32_t draw_sun_cascades(plume::RenderCommandList &list, const gs::hw::NativeSurfaces &surface,
                           const SunView &input, plume::RenderTexture *color, uint32_t boundary) {
    using namespace sun_cascades;
    using namespace plume;
    const uint64_t t_start_us = platform_time_us();
    const int dbg_mode = g_shadow_debug_mode.load(std::memory_order_relaxed);
    if (dbg_mode == 3) return 0; // Stock PS2 Classic A/B bypass
    if (!ensure_sun_maps() || !bind_sun_target(surface)) return 0;
    const uint32_t res = g_r.sun_maps.resolution;
    const Packet &camera = input.camera;
    const Vec3 origin{camera.position[0], camera.position[1], camera.position[2]};
    const Vec3 forward{camera.rotation[6], camera.rotation[7], camera.rotation[8]};
    const View fresh_view = make_view(origin, forward, input.sun, res);
    bool cut_invalidated = false;
    const bool update_far = should_update_far_cascade(
        g_r.sun_maps.resolved, origin, forward, input.sun, g_r.sun_maps.cascade_history, cut_invalidated, input.sc);
    View view = fresh_view;
    if (update_far || !g_r.sun_maps.cascade_history.valid) {
        g_r.sun_maps.cached_far_view = fresh_view;
        g_r.sun_maps.cascade_history.valid = true;
    } else {
        view.box[1] = g_r.sun_maps.cached_far_view.box[1];
    }
    Packet world = camera;
    std::fill_n(world.model, 12, 0.0f);
    world.model[0] = world.model[5] = world.model[10] = 1;
    double screen[4][4];
    screen_matrix(world, screen);
    Rows clip;
    const double w = surface.gs_width, h = surface.gs_height;
    const double ox = static_cast<double>(input.xy & 0xFFFF) / 16;
    const double oy = static_cast<double>(input.xy >> 32 & 0xFFFF) / 16;
    const double dz = depth_range(input.target.zpsm);
    for (size_t i = 0; i < 4; ++i) {
        clip[0][i] = (2 / w) * screen[0][i] + ((0.5 - ox) * 2 / w - 1) * screen[3][i];
        clip[1][i] = (2 / h) * screen[1][i] + ((0.5 - oy) * 2 / h - 1) * screen[3][i];
        clip[2][i] = screen[2][i] / dz;
        clip[3][i] = screen[3][i];
    }
    const Reprojection ray = make_reprojection(clip, view.axis);
    const std::array<Vec3, 3> world_axes = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    const Reprojection world_ray = make_reprojection(clip, world_axes);
    if (!ray.valid || !world_ray.valid) return 0;

    enum class Casters { All, World, Queue, None };
    static const Casters caster_filter = [] {
        const char *v = std::getenv("EOD_NATIVE_SUN_CASTERS");
        if (!v) return Casters::All;
        if (std::strcmp(v, "world") == 0) return Casters::World;
        if (std::strcmp(v, "queue") == 0) return Casters::Queue;
        if (std::strcmp(v, "none") == 0) return Casters::None;
        return Casters::All;
    }();
    static const bool env_mask = [] {
        const char *v = std::getenv("EOD_NATIVE_SUN_MASK");
        return v && v[0] == '1';
    }();

    SunMaps &maps = g_r.sun_maps;
    SunConstants pc{};
    uint32_t counts[2][2]{};
    constexpr auto graphics = RenderBarrierStage::GRAPHICS;
    constexpr auto sampled = RenderTextureLayout::SHADER_READ;
    const eod::core::TrackWorld *cooked_world = eod::engine::active_track();
    const auto &ct = g_r.cooked_track;
    const bool have_cooked = cooked_world && ct.vb && ct.ib && ct.generation == eod::engine::active_generation() &&
                             !g_r.interior_view.model;

    const bool is_day = sun_cascades::daylight(input.shadow.fogcol);
    bool has_sun_ov = false;
    {
        std::lock_guard<std::mutex> lk(g_shadow_lab_mtx);
        has_sun_ov = g_shadow_sun_ov_enabled;
    }
    const bool has_editor_sun = input.shadow.editor_environment && environment_override();

    // Select up to 4 angularly-separated real FlareSource[24] stadium floodlight towers on night tracks!
    std::vector<NightTower> night_towers;
    const uint32_t tile_res = std::max(256u, res / 2u);
    if (!is_day && !has_sun_ov && !has_editor_sun && g_ram) {
        uint32_t fcnt = 0;
        std::memcpy(&fcnt, g_ram + 0x003DBF68u, 4);
        fcnt = std::min(fcnt, 24u);
        std::vector<Vec3> raw_towers;
        raw_towers.reserve(fcnt);
        for (uint32_t fi = 0; fi < fcnt; ++fi) {
            float fpos[3] = {};
            std::memcpy(fpos, g_ram + 0x003DBB48u + fi * 0x2Cu + 0x04u, 12);
            raw_towers.push_back({fpos[0], fpos[1], fpos[2]});
        }
        night_towers = select_night_towers(origin, forward, raw_towers, tile_res);
    }
    const bool use_night_atlas = (night_towers.size() >= 2);

    // Helper: rasterize all opaque & alpha-tested cooked track + dynamic casters into active shadow viewport
    auto rasterize_shadow_view = [&](const View &sview, const Box &sbox, uint32_t &world_cnt, uint32_t &queue_cnt) {
        list.setGraphicsPipelineLayout(maps.caster_layout.get());
        list.setPipeline(maps.caster_pipeline.get());
        const double half_arr[3] = {sbox.radius, sbox.radius, sbox.half_depth};
        if (have_cooked && caster_filter != Casters::None && caster_filter != Casters::Queue) {
            const RenderVertexBufferView vbv(ct.vb->at(0), ct.vb_bytes);
            const RenderInputSlot slot(0, sizeof(Vertex));
            list.setVertexBuffers(0, &vbv, 1, &slot);
            const RenderIndexBufferView ibv(ct.ib->at(0), ct.ib_bytes, RenderFormat::R32_UINT);
            list.setIndexBuffer(&ibv);
            const size_t n_obj = cooked_world->object_count();
            const uint32_t ev_mask = ct.last_event_mask;
            // 1A. Opaque cooked track world
            for (size_t oi = 0; oi < n_obj; ++oi) {
                if (!cooked_world->object_alive(oi)) continue;
                if (oi < cooked_world->cold.size()) {
                    const auto &cold = cooked_world->cold[oi];
                    if (cold.flags & eod::assets::OBJ_EVENT_MEMBER) continue;
                    if (cold.lod_level > 0) continue;
                }
                const uint32_t mid = cooked_world->model_ids[oi];
                if (mid >= cooked_world->models.size()) continue;
                const auto &mdl = cooked_world->models[mid];
                if (mdl.subtype != 0 && mdl.subtype != 20) continue;
                if (mdl.subtype == 20) {
                    if (oi >= cooked_world->cold.size()) continue;
                    const int32_t cm = cooked_world->cold[oi].cond_mode;
                    if (cm <= 0 || (ev_mask & (1u << (uint32_t(cm - 1) & 31u))) == 0) continue;
                }
                const uint32_t p_begin = mdl.first_part, p_end = mdl.first_blend_part;
                if (p_begin >= p_end) continue;

                const auto &bb = cooked_world->world_aabbs[oi];
                const Vec3 wc{0.5 * (bb.min[0] + bb.max[0]), 0.5 * (bb.min[1] + bb.max[1]), 0.5 * (bb.min[2] + bb.max[2])};
                const Vec3 we{0.5 * (bb.max[0] - bb.min[0]), 0.5 * (bb.max[1] - bb.min[1]), 0.5 * (bb.max[2] - bb.min[2])};
                bool inside = true;
                for (size_t ax = 0; ax < 3; ++ax) {
                    const Vec3 a = sview.axis[ax];
                    const double proj_c = dot(a, wc) - sbox.center[ax];
                    const double proj_e = std::abs(a[0]) * we[0] + std::abs(a[1]) * we[1] + std::abs(a[2]) * we[2];
                    if (std::abs(proj_c) > half_arr[ax] + proj_e) { inside = false; break; }
                }
                if (!inside) continue;

                const float *M = cooked_world->world_matrices[oi].m;
                const float model[12] = {M[0], M[4], M[8], M[12], M[1], M[5], M[9], M[13], M[2], M[6], M[10], M[14]};
                bool pushed_pc = false;
                for (uint32_t pi = p_begin; pi < p_end && pi < cooked_world->mesh_parts.size(); ++pi) {
                    const auto &part = cooked_world->mesh_parts[pi];
                    if (!part.index_count) continue;
                    if (part.material < cooked_world->materials.size()) {
                        const auto &mat = cooked_world->materials[part.material];
                        if (mat.alpha != eod::assets::AlphaKind::Opaque) continue;
                        if (mat.texture < ct.tex_non_caster.size() && ct.tex_non_caster[mat.texture]) continue;
                    }
                    if (!pushed_pc) {
                        for (size_t ax = 0; ax < 3; ++ax) {
                            const Vec3 a = sview.axis[ax];
                            const double inv_ext = 1.0 / (half_arr[ax] * (ax == 2 ? 2.0 : 1.0));
                            pc.ray[ax][0] = static_cast<float>((a[0] * model[0] + a[1] * model[4] + a[2] * model[8])  * inv_ext);
                            pc.ray[ax][1] = static_cast<float>((a[0] * model[1] + a[1] * model[5] + a[2] * model[9])  * inv_ext);
                            pc.ray[ax][2] = static_cast<float>((a[0] * model[2] + a[1] * model[6] + a[2] * model[10]) * inv_ext);
                            const double t = a[0] * model[3] + a[1] * model[7] + a[2] * model[11] - sbox.center[ax];
                            pc.ray[ax][3] = static_cast<float>(t * inv_ext + (ax == 2 ? 0.5 : 0.0));
                        }
                        list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
                        pushed_pc = true;
                    }
                    list.drawIndexedInstanced(part.index_count, 1, part.first_index, int32_t(part.base_vertex), 0);
                    ++world_cnt;
                }
            }
            // 1B. Alpha-cutout trees & catch-fences in ALL cascades & night tiles!
            if (maps.caster_ate_pipeline) {
                list.setGraphicsPipelineLayout(maps.caster_ate_layout.get());
                list.setPipeline(maps.caster_ate_pipeline.get());
                plume::RenderDescriptorSet *bound_ate = nullptr;
                for (size_t oi = 0; oi < n_obj; ++oi) {
                    if (!cooked_world->object_alive(oi)) continue;
                    if (oi < cooked_world->cold.size()) {
                        const auto &cold = cooked_world->cold[oi];
                        if (cold.flags & eod::assets::OBJ_EVENT_MEMBER) continue;
                        if (cold.lod_level > 0) continue;
                    }
                    const uint32_t mid = cooked_world->model_ids[oi];
                    if (mid >= cooked_world->models.size()) continue;
                    const auto &mdl = cooked_world->models[mid];
                    if (mdl.subtype != 0 && mdl.subtype != 20) continue;
                    if (mdl.subtype == 20) {
                        if (oi >= cooked_world->cold.size()) continue;
                        const int32_t cm = cooked_world->cold[oi].cond_mode;
                        if (cm <= 0 || (ev_mask & (1u << (uint32_t(cm - 1) & 31u))) == 0) continue;
                    }
                    const uint32_t p_begin = mdl.first_part, p_end = mdl.first_blend_part;
                    if (p_begin >= p_end) continue;
                    const auto &bb = cooked_world->world_aabbs[oi];
                    const Vec3 wc{0.5 * (bb.min[0] + bb.max[0]), 0.5 * (bb.min[1] + bb.max[1]), 0.5 * (bb.min[2] + bb.max[2])};
                    const Vec3 we{0.5 * (bb.max[0] - bb.min[0]), 0.5 * (bb.max[1] - bb.min[1]), 0.5 * (bb.max[2] - bb.min[2])};
                    bool inside = true;
                    for (size_t ax = 0; ax < 3; ++ax) {
                        const Vec3 a = sview.axis[ax];
                        const double proj_c = dot(a, wc) - sbox.center[ax];
                        const double proj_e = std::abs(a[0]) * we[0] + std::abs(a[1]) * we[1] + std::abs(a[2]) * we[2];
                        if (std::abs(proj_c) > half_arr[ax] + proj_e) { inside = false; break; }
                    }
                    if (!inside) continue;

                    const float *M = cooked_world->world_matrices[oi].m;
                    const float model[12] = {M[0], M[4], M[8], M[12], M[1], M[5], M[9], M[13], M[2], M[6], M[10], M[14]};
                    bool pushed_pc = false;
                    for (uint32_t pi = p_begin; pi < p_end && pi < cooked_world->mesh_parts.size(); ++pi) {
                        const auto &part = cooked_world->mesh_parts[pi];
                        if (!part.index_count || part.material >= cooked_world->materials.size()) continue;
                        const auto &mat = cooked_world->materials[part.material];
                        if (mat.alpha != eod::assets::AlphaKind::Cutout) continue;
                        if (mat.texture >= ct.textures.size() || !ct.textures[mat.texture]) continue;
                        if (mat.texture < ct.tex_non_caster.size() && ct.tex_non_caster[mat.texture]) continue;
                        plume::RenderDescriptorSet *ds = texture_set(ct.textures[mat.texture].get(), 8);
                        if (!ds || !static_cast<plume::VulkanDescriptorSet *>(ds)->vk) continue;
                        if (bound_ate != ds) { list.setGraphicsDescriptorSet(ds, 0); bound_ate = ds; }
                        if (!pushed_pc) {
                            for (size_t ax = 0; ax < 3; ++ax) {
                                const Vec3 a = sview.axis[ax];
                                const double inv_ext = 1.0 / (half_arr[ax] * (ax == 2 ? 2.0 : 1.0));
                                pc.ray[ax][0] = static_cast<float>((a[0] * model[0] + a[1] * model[4] + a[2] * model[8])  * inv_ext);
                                pc.ray[ax][1] = static_cast<float>((a[0] * model[1] + a[1] * model[5] + a[2] * model[9])  * inv_ext);
                                pc.ray[ax][2] = static_cast<float>((a[0] * model[2] + a[1] * model[6] + a[2] * model[10]) * inv_ext);
                                const double t = a[0] * model[3] + a[1] * model[7] + a[2] * model[11] - sbox.center[ax];
                                pc.ray[ax][3] = static_cast<float>(t * inv_ext + (ax == 2 ? 0.5 : 0.0));
                            }
                            list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
                            pushed_pc = true;
                        }
                        list.drawIndexedInstanced(part.index_count, 1, part.first_index, int32_t(part.base_vertex), 0);
                        ++world_cnt;
                    }
                }
                list.setGraphicsPipelineLayout(maps.caster_layout.get());
                list.setPipeline(maps.caster_pipeline.get());
            }
        }
        // 1C. Dynamic vehicles, buses, deformed cars, tires, hay bales, props
        bool any_ate = false;
        for (const SunCaster &caster : input.casters) {
            if (caster.ate_set) { any_ate = true; continue; }
            if (caster_filter == Casters::None || (caster_filter == Casters::World && caster.kind != KIND_WORLD) ||
                (caster_filter == Casters::Queue && caster.kind != KIND_QUEUE))
                continue;
            if (!caster_rows(sview, sbox, caster.model, caster.bounds, pc.ray)) continue;
            list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
            bind_indexed_mesh(list, *caster.buffer, caster.vertex_bytes, caster.index_offset,
                              caster.index_count * sizeof(uint32_t), caster.vertex_offset);
            list.drawIndexedInstanced(caster.index_count, 1, 0, 0, 0);
            if (caster.kind == KIND_QUEUE) ++queue_cnt; else ++world_cnt;
        }
        if (any_ate && maps.caster_ate_pipeline) {
            list.setGraphicsPipelineLayout(maps.caster_ate_layout.get());
            list.setPipeline(maps.caster_ate_pipeline.get());
            plume::RenderDescriptorSet *bound_ate = nullptr;
            for (const SunCaster &caster : input.casters) {
                if (!caster.ate_set) continue;
                if (caster_filter == Casters::None || (caster_filter == Casters::World && caster.kind != KIND_WORLD) ||
                    (caster_filter == Casters::Queue && caster.kind != KIND_QUEUE))
                    continue;
                if (!caster_rows(sview, sbox, caster.model, caster.bounds, pc.ray)) continue;
                if (bound_ate != caster.ate_set) { list.setGraphicsDescriptorSet(caster.ate_set, 0); bound_ate = caster.ate_set; }
                list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
                bind_indexed_mesh(list, *caster.buffer, caster.vertex_bytes, caster.index_offset,
                                  caster.index_count * sizeof(uint32_t), caster.vertex_offset);
                list.drawIndexedInstanced(caster.index_count, 1, 0, 0, 0);
                if (caster.kind == KIND_QUEUE) ++queue_cnt; else ++world_cnt;
            }
        }
    };

    // ---- PASS 1: RASTERIZE SHADOW MAPS (DAY 2-CASCADE CSM OR NIGHT 4-TOWER CROSSING ATLAS) ----
    if (use_night_atlas) {
        const RenderTextureBarrier write(maps.depth[0].get(), RenderTextureLayout::DEPTH_WRITE);
        list.barriers(graphics, &write, 1);
        list.setFramebuffer(maps.framebuffer[0].get());
        list.setViewports(RenderViewport(0, 0, res, res));
        list.setScissors(RenderRect(0, 0, res, res));
        list.clearDepth(true, 1.0f);
        for (size_t ti = 0; ti < night_towers.size(); ++ti) {
            const uint32_t tx = (static_cast<uint32_t>(ti) & 1u) * tile_res;
            const uint32_t ty = ((static_cast<uint32_t>(ti) >> 1u) & 1u) * tile_res;
            list.setViewports(RenderViewport(float(tx), float(ty), float(tile_res), float(tile_res)));
            list.setScissors(RenderRect(int32_t(tx), int32_t(ty), int32_t(tx + tile_res), int32_t(ty + tile_res)));
            rasterize_shadow_view(night_towers[ti].view, night_towers[ti].view.box[0], counts[0][0], counts[0][1]);
        }
        list.setFramebuffer(nullptr);
    } else {
        for (size_t i = 0; i < 2; ++i) {
            if (i == 1 && !update_far) continue;
            const RenderTextureBarrier write(maps.depth[i].get(), RenderTextureLayout::DEPTH_WRITE);
            list.barriers(graphics, &write, 1);
            list.setFramebuffer(maps.framebuffer[i].get());
            list.setViewports(RenderViewport(0, 0, res, res));
            list.setScissors(RenderRect(0, 0, res, res));
            list.clearDepth(true, 1.0f);
            rasterize_shadow_view(view, view.box[i], counts[i][0], counts[i][1]);
            list.setFramebuffer(nullptr);
        }
    }

    // ---- PASS 1A: TOP-DOWN ORTHOGRAPHIC SKY-VISIBILITY ROOF OCCLUSION (GAP 2, 512x512 D32_FLOAT) ----
    bool sky_vis_invalidated = false;
    const uint32_t ev_mask = ct.last_event_mask;
    const bool update_sky_vis = have_cooked && maps.sky_vis_depth && maps.sky_vis_fb &&
        should_update_sky_vis(maps.resolved, origin, ct.generation, ev_mask, maps.sky_vis_history, sky_vis_invalidated);
    if (update_sky_vis) {
        maps.cached_sky_vis = make_sky_vis_box(origin, kSkyVisResolution, kSkyVisRadius);
        const RenderTextureBarrier sv_write(maps.sky_vis_depth.get(), RenderTextureLayout::DEPTH_WRITE);
        list.barriers(graphics, &sv_write, 1);
        list.setFramebuffer(maps.sky_vis_fb.get());
        list.setViewports(RenderViewport(0, 0, float(kSkyVisResolution), float(kSkyVisResolution)));
        list.setScissors(RenderRect(0, 0, int32_t(kSkyVisResolution), int32_t(kSkyVisResolution)));
        list.clearDepth(true, 1.0f);
        list.setGraphicsPipelineLayout(maps.caster_layout.get());
        list.setPipeline(maps.caster_pipeline.get());
        const RenderVertexBufferView vbv(ct.vb->at(0), ct.vb_bytes);
        const RenderInputSlot slot(0, sizeof(Vertex));
        list.setVertexBuffers(0, &vbv, 1, &slot);
        const RenderIndexBufferView ibv(ct.ib->at(0), ct.ib_bytes, RenderFormat::R32_UINT);
        list.setIndexBuffer(&ibv);
        const size_t n_obj = cooked_world->object_count();
        for (size_t oi = 0; oi < n_obj; ++oi) {
            if (!cooked_world->object_alive(oi)) continue;
            if (oi < cooked_world->cold.size()) {
                const auto &cold = cooked_world->cold[oi];
                if (cold.flags & eod::assets::OBJ_EVENT_MEMBER) continue;
                if (cold.lod_level > 0) continue;
            }
            const uint32_t mid = cooked_world->model_ids[oi];
            if (mid >= cooked_world->models.size()) continue;
            const auto &mdl = cooked_world->models[mid];
            if (mdl.subtype != 0 && mdl.subtype != 20) continue;
            if (mdl.subtype == 20) {
                if (oi >= cooked_world->cold.size()) continue;
                const int32_t cm = cooked_world->cold[oi].cond_mode;
                if (cm <= 0 || (ev_mask & (1u << (uint32_t(cm - 1) & 31u))) == 0) continue;
            }
            const uint32_t p_begin = mdl.first_part, p_end = mdl.first_blend_part;
            if (p_begin >= p_end) continue;
            const auto &bb = cooked_world->world_aabbs[oi];
            const float *M = cooked_world->world_matrices[oi].m;
            const float model[12] = {M[0], M[4], M[8], M[12], M[1], M[5], M[9], M[13], M[2], M[6], M[10], M[14]};
            if (!sky_vis_caster_rows(maps.cached_sky_vis, model,
                                     {bb.min[0], bb.min[1], bb.min[2]},
                                     {bb.max[0], bb.max[1], bb.max[2]}, pc.ray))
                continue;
            bool pushed_pc = false;
            for (uint32_t pi = p_begin; pi < p_end && pi < cooked_world->mesh_parts.size(); ++pi) {
                const auto &part = cooked_world->mesh_parts[pi];
                if (!part.index_count) continue;
                if (part.material < cooked_world->materials.size()) {
                    const auto &mat = cooked_world->materials[part.material];
                    if (mat.alpha != eod::assets::AlphaKind::Opaque) continue;
                    if (mat.texture < ct.tex_non_caster.size() && ct.tex_non_caster[mat.texture]) continue;
                }
                if (!pushed_pc) {
                    list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
                    pushed_pc = true;
                }
                list.drawIndexedInstanced(part.index_count, 1, part.first_index, int32_t(part.base_vertex), 0);
            }
        }
        list.setFramebuffer(nullptr);
    }

    // ---- PASS 1B: 2-MRT WORLD-SPACE NORMAL + LINEAR PBR ORM G-BUFFER (Exact Viewport Scissor for 1P/2P/4P) ----
    if (!g_r.uploads.empty()) record_uploads(&list);
    const int32_t sc_x0 = std::clamp(input.sc[0] * surface.scale, 0, int32_t(surface.width));
    const int32_t sc_y0 = std::clamp(input.sc[1] * surface.scale, 0, int32_t(surface.height));
    const int32_t sc_x1 = std::clamp((input.sc[2] + 1) * surface.scale, sc_x0 + 1, int32_t(surface.width));
    const int32_t sc_y1 = std::clamp((input.sc[3] + 1) * surface.scale, sc_y0 + 1, int32_t(surface.height));
    {
        const RenderTextureBarrier gb_in[] = {
            {maps.gbuf_normal.get(), RenderTextureLayout::COLOR_WRITE},
            {maps.gbuf_mat.get(),    RenderTextureLayout::COLOR_WRITE},
            {maps.gbuf_depth.get(),  RenderTextureLayout::DEPTH_WRITE},
        };
        list.barriers(graphics, gb_in, 3);
        list.setFramebuffer(maps.gbuf_fb.get());
        list.setViewports(RenderViewport(0, 0, float(surface.width), float(surface.height)));
        list.setScissors(RenderRect(sc_x0, sc_y0, sc_x1, sc_y1));
        list.clearColor(0, RenderColor(0.0f, 0.0f, 0.0f, 0.0f));
        list.clearColor(1, RenderColor(1.0f, 0.90f, 0.0f, 0.0f));
        list.clearDepth(true, 0.0f);

        const double ws = camera.w_scale > 0 ? double(camera.w_scale) : 1.0;
        double vp[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) vp[r][c] = clip[r][c] * ws;

        auto fill_gbuf_pc = [&](const float M[12], float surf_kind, float is_prelit, uint32_t packed_orm, uint32_t packed_flg) {
            for (int c = 0; c < 4; ++c) {
                const double c0 = M[c], c1 = M[4 + c], c2 = M[8 + c], c3 = (c == 3) ? 1.0 : 0.0;
                pc.ray[0][c] = float(vp[0][0] * c0 + vp[0][1] * c1 + vp[0][2] * c2 + vp[0][3] * c3);
                pc.ray[1][c] = float(vp[1][0] * c0 + vp[1][1] * c1 + vp[1][2] * c2 + vp[1][3] * c3);
                pc.ray[2][c] = float(vp[2][0] * c0 + vp[2][1] * c1 + vp[2][2] * c2 + vp[2][3] * c3);
                pc.box[0][c] = float(vp[3][0] * c0 + vp[3][1] * c1 + vp[3][2] * c2 + vp[3][3] * c3);
            }
            std::memcpy(pc.box[1],      M + 0, 16);
            std::memcpy(pc.depth_fade,  M + 4, 16);
            std::memcpy(pc.surface,     M + 8, 16);
            pc.transition[0] = surf_kind;
            pc.transition[1] = is_prelit;
            pc.transition[2] = u32_as_float(packed_orm);
            pc.transition[3] = u32_as_float(packed_flg);
        };

        enum class GbufPipe { None, Plain, Ate, Pbr, PbrAte };
        GbufPipe cur_pipe = GbufPipe::None;
        plume::RenderDescriptorSet *bound_ds = nullptr;
        auto select_gbuf_pipe = [&](GbufPipe want) {
            if (cur_pipe == want) return;
            cur_pipe = want;
            bound_ds = nullptr;
            switch (want) {
            case GbufPipe::Plain:
                list.setGraphicsPipelineLayout(maps.gbuf_layout.get());
                list.setPipeline(maps.gbuf_pipeline.get());
                break;
            case GbufPipe::Ate:
                list.setGraphicsPipelineLayout(maps.gbuf_ate_layout.get());
                list.setPipeline(maps.gbuf_ate_pipeline.get());
                break;
            case GbufPipe::Pbr:
                list.setGraphicsPipelineLayout(maps.gbuf_pbr_layout.get());
                list.setPipeline(maps.gbuf_pbr_pipeline.get());
                break;
            case GbufPipe::PbrAte:
                list.setGraphicsPipelineLayout(maps.gbuf_pbr_layout.get());
                list.setPipeline(maps.gbuf_pbr_ate_pipeline.get());
                break;
            default: break;
            }
        };

        struct GbufTrackDraw {
            GbufPipe pipe;
            plume::RenderDescriptorSet *ds;
            size_t obj_idx;
            uint32_t part_idx;
            uint32_t orm_u32;
            uint32_t pbr_flg;
        };
        static std::vector<GbufTrackDraw> gbuf_track_draws;
        gbuf_track_draws.clear();
        select_gbuf_pipe(GbufPipe::Plain);
        if (have_cooked) {
            const float vp_cx_f[4] = {float(vp[0][0]), float(vp[0][1]), float(vp[0][2]), float(vp[0][3])};
            const float vp_cy_f[4] = {float(vp[1][0]), float(vp[1][1]), float(vp[1][2]), float(vp[1][3])};
            const float vp_cz_f[4] = {float(vp[2][0]), float(vp[2][1]), float(vp[2][2]), float(vp[2][3])};
            const float vp_cw_f[4] = {float(vp[3][0]), float(vp[3][1]), float(vp[3][2]), float(vp[3][3])};
            const auto frust = world_visibility::frustum6_from_clip_rows(vp_cx_f, vp_cy_f, vp_cz_f, vp_cw_f);
            const bool dbg_missing = (dbg_mode == 10);
            const size_t n_obj = cooked_world->object_count();
            for (size_t oi = 0; oi < n_obj; ++oi) {
                if (!cooked_world->object_alive(oi)) continue;
                if (oi < cooked_world->cold.size()) {
                    const auto &cold = cooked_world->cold[oi];
                    if (cold.flags & eod::assets::OBJ_EVENT_MEMBER) continue;
                    if (cold.lod_level > 0) continue;
                }
                const uint32_t mid = cooked_world->model_ids[oi];
                if (mid >= cooked_world->models.size()) continue;
                const auto &mdl = cooked_world->models[mid];
                if (mdl.subtype != 0 && mdl.subtype != 20) continue;
                if (mdl.subtype == 20) {
                    if (oi >= cooked_world->cold.size()) continue;
                    const int32_t cm = cooked_world->cold[oi].cond_mode;
                    if (cm <= 0 || (ev_mask & (1u << (uint32_t(cm - 1) & 31u))) == 0) continue;
                }
                if (frust.valid && world_visibility::aabb_outside_frustum_simd(frust, cooked_world->world_aabbs[oi].min, cooked_world->world_aabbs[oi].max))
                    continue;
                const uint32_t p_begin = mdl.first_part;
                const uint32_t p_end = mdl.first_part + mdl.part_count;
                if (p_begin >= p_end) continue;
                for (uint32_t pi = p_begin; pi < p_end && pi < cooked_world->mesh_parts.size(); ++pi) {
                    const auto &part = cooked_world->mesh_parts[pi];
                    if (!part.index_count) continue;
                    bool is_cutout = false;
                    bool is_emissive_lamp = false;
                    Texture *ctex = nullptr;
                    if (part.material < cooked_world->materials.size()) {
                        const auto &mat = cooked_world->materials[part.material];
                        if (mat.texture < ct.tex_emissive_lamp.size() && ct.tex_emissive_lamp[mat.texture]) {
                            is_emissive_lamp = true;
                        }
                        if (is_emissive_lamp) {
                            is_cutout = (mat.alpha != eod::assets::AlphaKind::Opaque);
                        } else {
                            if (pi >= mdl.first_blend_part) continue;
                            if (mat.alpha == eod::assets::AlphaKind::Cutout) is_cutout = true;
                            else if (mat.alpha != eod::assets::AlphaKind::Opaque) continue;
                            if (mat.texture < ct.tex_non_caster.size() && ct.tex_non_caster[mat.texture]) continue;
                        }
                        if (mat.texture < ct.textures.size()) ctex = ct.textures[mat.texture].get();
                        if (is_cutout && !ctex) continue;
                    } else if (pi >= mdl.first_blend_part) {
                        continue;
                    }
                    const uint32_t orm_u32 = (ctex && ctex->pbr_packed_orm) ? ctex->pbr_packed_orm : pack_orm_u32(1.0f, 0.88f, 0.0f, 0.0f);
                    const uint8_t clamp_mask = (ctex && ctex->pbr_pack_idx >= 0 && size_t(ctex->pbr_pack_idx) < g_pbr_pack.size())
                        ? g_pbr_pack[size_t(ctex->pbr_pack_idx)].uv_clamp : 0u;
                    uint32_t pbr_flg = is_emissive_lamp ? 8u : 0u;
                    plume::RenderDescriptorSet *pbr_ds = (!is_emissive_lamp && ctex && maps.gbuf_pbr_pipeline) ? gbuf_pbr_set(ctex, clamp_mask, pbr_flg) : nullptr;
                    GbufPipe want_pipe = GbufPipe::Plain;
                    plume::RenderDescriptorSet *want_ds = nullptr;
                    if (pbr_ds) {
                        want_pipe = is_cutout ? GbufPipe::PbrAte : GbufPipe::Pbr;
                        want_ds = pbr_ds;
                    } else if (is_cutout) {
                        plume::RenderDescriptorSet *ds = texture_set(ctex, 8);
                        if (!ds || !static_cast<plume::VulkanDescriptorSet *>(ds)->vk) continue;
                        want_pipe = GbufPipe::Ate;
                        want_ds = ds;
                    }
                    if (dbg_missing && !is_emissive_lamp && (want_pipe == GbufPipe::Plain || want_pipe == GbufPipe::Ate))
                        pbr_flg |= 4u;
                    gbuf_track_draws.push_back({want_pipe, want_ds, oi, pi, orm_u32, pbr_flg});
                }
            }
            std::sort(gbuf_track_draws.begin(), gbuf_track_draws.end(), [](const GbufTrackDraw &a, const GbufTrackDraw &b) {
                if (a.pipe != b.pipe) return uint32_t(a.pipe) < uint32_t(b.pipe);
                return a.ds < b.ds;
            });

            const RenderVertexBufferView vbv(ct.vb->at(0), ct.vb_bytes);
            const RenderInputSlot slot(0, sizeof(Vertex));
            list.setVertexBuffers(0, &vbv, 1, &slot);
            const RenderIndexBufferView ibv(ct.ib->at(0), ct.ib_bytes, RenderFormat::R32_UINT);
            list.setIndexBuffer(&ibv);
            for (const auto &gd : gbuf_track_draws) {
                select_gbuf_pipe(gd.pipe);
                if (gd.ds && bound_ds != gd.ds) { list.setGraphicsDescriptorSet(gd.ds, 0); bound_ds = gd.ds; }
                const float *M = cooked_world->world_matrices[gd.obj_idx].m;
                const float model[12] = {M[0], M[4], M[8], M[12], M[1], M[5], M[9], M[13], M[2], M[6], M[10], M[14]};
                fill_gbuf_pc(model, 0.0f, 1.0f, gd.orm_u32, gd.pbr_flg);
                list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
                const auto &part = cooked_world->mesh_parts[gd.part_idx];
                list.drawIndexedInstanced(part.index_count, 1, part.first_index, int32_t(part.base_vertex), 0);
            }
        }
        // Dynamic PASS_VEHICLE & PASS_PROP casters: sorted by (GbufPipe, DescriptorSet) & exact clip_rows!
        struct GbufCasterDraw {
            GbufPipe pipe;
            plume::RenderDescriptorSet *ds;
            size_t idx;
            uint32_t pbr_flg;
        };
        static std::vector<GbufCasterDraw> gbuf_caster_draws;
        gbuf_caster_draws.clear();
        gbuf_caster_draws.reserve(input.casters.size());
        for (size_t ci = 0; ci < input.casters.size(); ++ci) {
            const SunCaster &caster = input.casters[ci];
            const bool is_ate_c = (caster.ate_set != nullptr);
            uint32_t pbr_flg = 0u;
            plume::RenderDescriptorSet *pbr_ds = (caster.tex && maps.gbuf_pbr_pipeline)
                ? gbuf_pbr_set(caster.tex, caster.sampler_clamp, pbr_flg) : nullptr;
            GbufPipe want_pipe = GbufPipe::Plain;
            plume::RenderDescriptorSet *want_ds = nullptr;
            if (pbr_ds) {
                want_pipe = is_ate_c ? GbufPipe::PbrAte : GbufPipe::Pbr;
                want_ds = pbr_ds;
            } else if (is_ate_c) {
                want_pipe = GbufPipe::Ate;
                want_ds = caster.ate_set;
            }
            if (dbg_mode == 10 && (want_pipe == GbufPipe::Plain || want_pipe == GbufPipe::Ate))
                pbr_flg |= 4u;
            gbuf_caster_draws.push_back({want_pipe, want_ds, ci, pbr_flg});
        }
        // One-shot live runtime PBR coverage dump when dbg_pbr_missing (debug_mode == 10) is active
        // and EOD_PBR_AUDIT_OUT specifies an output file path.
        if (dbg_mode == 10) {
            const char *audit_out = std::getenv("EOD_PBR_AUDIT_OUT");
            static uint64_t last_dump_frame = ~0ull;
            if (audit_out && audit_out[0] != '\0' && last_dump_frame != input.shadow.frame) {
                last_dump_frame = input.shadow.frame;
                if (FILE *fp = std::fopen(audit_out, "w")) {
                    std::fprintf(fp, "role\tmapped\tdraws\tw\th\tsurface\tmat_id\ttex_key\n");
                    struct StatRow { std::string role; bool mapped; uint32_t draws; uint32_t w; uint32_t h; std::string surf; std::string id; uint64_t tkey; };
                    std::unordered_map<uint64_t, StatRow> seen;
                    auto rec_tex = [&](const char *role, const Texture *tx, bool mapped) {
                        const uint64_t t_id = tx ? (tx->key ? tx->key : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tx))) : 0ull;
                        const uint64_t k = t_id ^ (uint64_t(role[0]) << 56) ^ (mapped ? (1ull << 63) : 0ull);
                        auto &r = seen[k];
                        if (r.draws == 0) {
                            r.role = role;
                            r.mapped = mapped;
                            r.w = tx ? tx->w : 0;
                            r.h = tx ? tx->h : 0;
                            r.tkey = tx ? tx->key : 0ull;
                            if (tx && tx->mat >= 0 && size_t(tx->mat) < g_mats.size()) {
                                r.surf = g_mats[size_t(tx->mat)].surface;
                                r.id = g_mats[size_t(tx->mat)].id;
                            } else {
                                r.surf = "unmatched";
                                r.id = "-";
                            }
                        }
                        r.draws++;
                    };
                    if (have_cooked) {
                        for (const auto &gd : gbuf_track_draws) {
                            const auto &part = cooked_world->mesh_parts[gd.part_idx];
                            const Texture *tx = nullptr;
                            if (part.material < cooked_world->materials.size()) {
                                const uint32_t ti = cooked_world->materials[part.material].texture;
                                if (ti < ct.textures.size()) tx = ct.textures[ti].get();
                            }
                            rec_tex("PASS_TRACK", tx, gd.pipe == GbufPipe::Pbr || gd.pipe == GbufPipe::PbrAte);
                        }
                    }
                    for (const auto &cd : gbuf_caster_draws) {
                        const SunCaster &c = input.casters[cd.idx];
                        const char *role = (c.pass_tag == RenderPassTag::PASS_VEHICLE) ? "PASS_VEHICLE" : "PASS_PROP";
                        rec_tex(role, c.tex, cd.pipe == GbufPipe::Pbr || cd.pipe == GbufPipe::PbrAte);
                    }
                    for (const auto &kv : seen) {
                        const auto &r = kv.second;
                        std::fprintf(fp, "%s\t%d\t%u\t%u\t%u\t%s\t%s\t%016llx\n",
                                     r.role.c_str(), r.mapped ? 1 : 0, r.draws, r.w, r.h,
                                     r.surf.c_str(), r.id.c_str(),
                                     (unsigned long long)r.tkey);
                    }
                    std::fclose(fp);
                }
            }
        }
        std::sort(gbuf_caster_draws.begin(), gbuf_caster_draws.end(), [](const GbufCasterDraw &a, const GbufCasterDraw &b) {
            if (a.pipe != b.pipe) return uint32_t(a.pipe) < uint32_t(b.pipe);
            return a.ds < b.ds;
        });
        for (const auto &cd : gbuf_caster_draws) {
            const SunCaster &caster = input.casters[cd.idx];
            select_gbuf_pipe(cd.pipe);
            if (cd.ds && bound_ds != cd.ds) { list.setGraphicsDescriptorSet(cd.ds, 0); bound_ds = cd.ds; }
            fill_gbuf_pc(caster.model, float(caster.surface_kind), caster.is_prelit ? 1.0f : 0.0f,
                         caster.pbr_packed_orm, cd.pbr_flg);
            if (caster.has_clip_rows) {
                // Use the exact clip matrix computed by flush() for bit-identical depth parity!
                std::memcpy(pc.ray[0], caster.clip_rows[0], 16);
                std::memcpy(pc.ray[1], caster.clip_rows[1], 16);
                std::memcpy(pc.ray[2], caster.clip_rows[2], 16);
                std::memcpy(pc.box[0], caster.clip_rows[3], 16);
            }
            list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
            bind_indexed_mesh(list, *caster.buffer, caster.vertex_bytes, caster.index_offset,
                              caster.index_count * sizeof(uint32_t), caster.vertex_offset);
            list.drawIndexedInstanced(caster.index_count, 1, 0, 0, 0);
        }
        list.setFramebuffer(nullptr);
    }

    // ---- UPLOAD DECOUPLED GI + ROOF VISIBILITY + NIGHT POOLS + DYNAMIC LOCAL LIGHTS UBO ----
    auto srgb_to_lin_ch = [](float c) -> float {
        c = std::clamp(c, 0.0f, 1.0f);
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    auto smoothstep_f = [](float e0, float e1, float x) -> float {
        const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    // Automatic multi-regime detection from real EE fogcol + sun elevation (GAP 4 & 8)
    const uint32_t fog = input.shadow.fogcol;
    const float fog_r = float(fog & 0xFFu);
    const float fog_g = float((fog >> 8) & 0xFFu);
    const float fog_b = float((fog >> 16) & 0xFFu);
    const float fog_lum = 0.2126f * fog_r + 0.7152f * fog_g + 0.0722f * fog_b;
    const float fog_chroma = std::max({fog_r, fog_g, fog_b}) - std::min({fog_r, fog_g, fog_b});
    const float overcast_t = is_day ? (smoothstep_f(155.0f, 105.0f, fog_lum) * smoothstep_f(32.0f, 10.0f, fog_chroma)) : 0.0f;
    const float dusk_t = is_day ? std::clamp((0.50f - float(input.sun[1])) / 0.30f, 0.0f, 1.0f) : 0.0f;

    GiShadowConstants ubo{};
    std::memcpy(ubo.world_ray, world_ray.rows, sizeof ubo.world_ray);
    ubo.cam_pos_day[0] = float(origin[0]);
    ubo.cam_pos_day[1] = float(origin[1]);
    ubo.cam_pos_day[2] = float(origin[2]);
    ubo.cam_pos_day[3] = is_day ? 1.0f : 0.0f;

    ubo.sun_dir_int[0] = float(input.sun[0]);
    ubo.sun_dir_int[1] = float(input.sun[1]);
    ubo.sun_dir_int[2] = float(input.sun[2]);
    // Calibrated ~75-80% direct sun / ~20-25% cool sky fill on clear daytime tracks (sunlit dirt ~0.35-0.55 linear before AgX)
    const float clear_sun_int = 4.65f + 0.30f * dusk_t;
    const float overcast_sun_int = 1.65f;
    ubo.sun_dir_int[3] = is_day ? (clear_sun_int * (1.0f - overcast_t) + overcast_sun_int * overcast_t) : 1.45f;

    // GAP 8C: Warm-Sun Key (creamy daylight / golden dusk) blended with real track VU1 dir light color
    float sun_r = 1.12f + 0.14f * dusk_t;
    float sun_g = 1.01f - 0.10f * dusk_t;
    float sun_b = 0.83f - 0.28f * dusk_t;
    if (overcast_t > 0.01f) {
        sun_r = sun_r * (1.0f - overcast_t) + 0.96f * overcast_t;
        sun_g = sun_g * (1.0f - overcast_t) + 0.98f * overcast_t;
        sun_b = sun_b * (1.0f - overcast_t) + 1.02f * overcast_t;
    }
    if (g_ram && is_day) {
        float vl[3] = {};
        std::memcpy(vl, g_ram + 0x004D7C90u, 12);
        const float max_v = std::max({vl[0], vl[1], vl[2], 1e-4f});
        if (std::isfinite(max_v) && max_v > 18.0f) {
            const float nr = srgb_to_lin_ch(vl[0] / max_v);
            const float ng = srgb_to_lin_ch(vl[1] / max_v);
            const float nb = srgb_to_lin_ch(vl[2] / max_v);
            const float keep = 0.28f + 0.25f * dusk_t;
            sun_r = sun_r * (1.0f - keep) + nr * keep * 1.12f;
            sun_g = sun_g * (1.0f - keep) + ng * keep * 1.04f;
            sun_b = sun_b * (1.0f - keep) + nb * keep * 0.96f;
        }
    }
    if (!is_day) { sun_r = 1.04f; sun_g = 0.98f; sun_b = 0.88f; }
    ubo.sun_col_exp[0] = sun_r;
    ubo.sun_col_exp[1] = sun_g;
    ubo.sun_col_exp[2] = sun_b;
    // Per-track physical Exposure EV (decouples midday dirt/concrete from night stadiums under neutral AgX 1.0!)
    float track_ev = is_day ? 0.94f : 1.18f;
    if (cooked_world) {
        std::string tn(cooked_world->name());
        for (char &ch : tn) if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
        if (is_day) {
            if (tn.find("EAGAN") != std::string::npos || tn.find("MANKATO") != std::string::npos ||
                tn.find("DENNISON") != std::string::npos) track_ev = 0.86f;
            else if (tn.find("DUNDAS") != std::string::npos) track_ev = 1.00f;
            else track_ev = 0.94f; // Woodly/Afton, Welch, Spring 1, Homebase
        } else {
            if (tn.find("HASTINGS") != std::string::npos || tn.find("KENYON") != std::string::npos) track_ev = 1.32f;
            else track_ev = 1.20f; // Anoka, Gilroy, Baxter, Bemidji
        }
    }
    ubo.sun_col_exp[3] = track_ev;

    maps.last_is_day = is_day;
    maps.last_night_towers.clear();

    if (is_day) {
        // GAP 8C: Distinctly Cool-Blue Sky Dome Fill contrasting against Warm Direct Sunlight!
        float st[3] = {0.14f, 0.40f, 1.08f};
        float sh[3] = {0.36f, 0.54f, 0.90f};
        if (dusk_t > 0.01f) {
            st[0] = st[0] * (1.0f - dusk_t) + 0.18f * dusk_t;
            st[1] = st[1] * (1.0f - dusk_t) + 0.25f * dusk_t;
            st[2] = st[2] * (1.0f - dusk_t) + 0.64f * dusk_t;
            sh[0] = sh[0] * (1.0f - dusk_t) + 0.68f * dusk_t;
            sh[1] = sh[1] * (1.0f - dusk_t) + 0.46f * dusk_t;
            sh[2] = sh[2] * (1.0f - dusk_t) + 0.36f * dusk_t;
        }
        if (overcast_t > 0.01f) {
            st[0] = st[0] * (1.0f - overcast_t) + 0.46f * overcast_t;
            st[1] = st[1] * (1.0f - overcast_t) + 0.50f * overcast_t;
            st[2] = st[2] * (1.0f - overcast_t) + 0.58f * overcast_t;
            sh[0] = sh[0] * (1.0f - overcast_t) + 0.54f * overcast_t;
            sh[1] = sh[1] * (1.0f - overcast_t) + 0.56f * overcast_t;
            sh[2] = sh[2] * (1.0f - overcast_t) + 0.60f * overcast_t;
        }
        if (g_sky_seen && (g_sky_top || g_sky_hor)) {
            const float tr = srgb_to_lin_ch((g_sky_top & 0xFF) / 255.0f);
            const float tg = srgb_to_lin_ch(((g_sky_top >> 8) & 0xFF) / 255.0f);
            const float tb = srgb_to_lin_ch(((g_sky_top >> 16) & 0xFF) / 255.0f);
            const float hr = srgb_to_lin_ch((g_sky_hor & 0xFF) / 255.0f);
            const float hg = srgb_to_lin_ch(((g_sky_hor >> 8) & 0xFF) / 255.0f);
            const float hb = srgb_to_lin_ch(((g_sky_hor >> 16) & 0xFF) / 255.0f);
            const float tl = std::max(0.2126f * tr + 0.7152f * tg + 0.0722f * tb, 0.05f);
            const float hl = std::max(0.2126f * hr + 0.7152f * hg + 0.0722f * hb, 0.05f);
            const float t_gain = std::clamp(0.42f / tl, 0.55f, 1.85f);
            const float h_gain = std::clamp(0.54f / hl, 0.55f, 1.85f);
            // Keep clear-day sky dome blue chroma crisp (white clouds in g_sky_top shouldn't wash out blue shadows!)
            const float sky_w = 0.28f + 0.30f * overcast_t;
            st[0] = st[0] * (1.0f - sky_w) + tr * t_gain * sky_w;
            st[1] = st[1] * (1.0f - sky_w) + tg * t_gain * sky_w;
            st[2] = st[2] * (1.0f - sky_w) + tb * t_gain * sky_w;
            sh[0] = sh[0] * (1.0f - sky_w) + hr * h_gain * sky_w;
            sh[1] = sh[1] * (1.0f - sky_w) + hg * h_gain * sky_w;
            sh[2] = sh[2] * (1.0f - sky_w) + hb * h_gain * sky_w;
        } else if (ct.has_cooked_sky) {
            for (int c = 0; c < 3; ++c) {
                st[c] = st[c] * 0.70f + ct.sky_top_rgb[c] * 0.30f;
                sh[c] = sh[c] * 0.70f + ct.sky_hor_rgb[c] * 0.30f;
            }
        }
        ubo.sky_top_amb[0] = st[0]; ubo.sky_top_amb[1] = st[1]; ubo.sky_top_amb[2] = st[2];
        // Clear sunny day uses 0.48 indirect fill (~75-80% direct sun / ~20-25% cool blue sky fill);
        // Overcast lifts indirect fill to 0.88 so cloudy tracks stay soft & balanced!
        ubo.sky_top_amb[3] = 0.48f * (1.0f - overcast_t) + 0.88f * overcast_t;
        ubo.sky_hor_fog[0] = sh[0]; ubo.sky_hor_fog[1] = sh[1]; ubo.sky_hor_fog[2] = sh[2];
        ubo.sky_hor_fog[3] = 0.0f;
        const float gl = std::max(0.2126f * ct.ground_rgb[0] + 0.7152f * ct.ground_rgb[1] + 0.0722f * ct.ground_rgb[2], 0.04f);
        const float gg = std::clamp(0.36f / gl, 0.70f, 2.20f);
        ubo.ground_meta[0] = ct.ground_rgb[0] * gg;
        ubo.ground_meta[1] = ct.ground_rgb[1] * gg;
        ubo.ground_meta[2] = ct.ground_rgb[2] * gg;
        ubo.ground_meta[3] = float(tile_res);
    } else {
        // GAP 7: TRUE MIDNIGHT NIGHT INDIRECT FLOOR (cool deep-indigo sky fill, dark unlit pockets ~18-28/255!)
        ubo.sky_top_amb[0] = 0.044f; ubo.sky_top_amb[1] = 0.068f; ubo.sky_top_amb[2] = 0.142f;
        ubo.sky_top_amb[3] = 0.78f;
        ubo.sky_hor_fog[0] = 0.056f; ubo.sky_hor_fog[1] = 0.074f; ubo.sky_hor_fog[2] = 0.128f;
        ubo.sky_hor_fog[3] = use_night_atlas ? float(night_towers.size()) : 0.0f;
        ubo.ground_meta[0] = 0.042f; ubo.ground_meta[1] = 0.040f; ubo.ground_meta[2] = 0.050f;
        ubo.ground_meta[3] = float(tile_res);
        if (use_night_atlas) {
            for (size_t ti = 0; ti < night_towers.size(); ++ti) {
                const auto &nt = night_towers[ti];
                const auto &tb = nt.view.box[0];
                auto &gt = ubo.towers[ti];
                gt.axis_x[0] = float(nt.view.axis[0][0]); gt.axis_x[1] = float(nt.view.axis[0][1]); gt.axis_x[2] = float(nt.view.axis[0][2]);
                gt.axis_x[3] = float(tb.center[0] - dot(nt.view.axis[0], origin));
                gt.axis_y[0] = float(nt.view.axis[1][0]); gt.axis_y[1] = float(nt.view.axis[1][1]); gt.axis_y[2] = float(nt.view.axis[1][2]);
                gt.axis_y[3] = float(tb.center[1] - dot(nt.view.axis[1], origin));
                gt.axis_z[0] = float(nt.view.axis[2][0]); gt.axis_z[1] = float(nt.view.axis[2][1]); gt.axis_z[2] = float(nt.view.axis[2][2]);
                gt.axis_z[3] = float(tb.center[2] - tb.half_depth - dot(nt.view.axis[2], origin));
                gt.params[0] = float(2.0 * tb.radius);
                gt.params[1] = float(0.5 / tb.half_depth);
                gt.params[2] = float(nt.weight);
                gt.params[3] = float(ti);
                gt.pos_r[0]  = float(nt.world_pos[0]); gt.pos_r[1] = float(nt.world_pos[1]); gt.pos_r[2] = float(nt.world_pos[2]);
                // Arena-calibrated motivated stadium floodlight throw radius:
                // Sweeps smoothly across both the banked oval AND infield without blowing out outer concrete walls!
                const float pole_h = std::max(10.0f, float(nt.world_pos[1] - origin[1]));
                const float hdx = float(nt.world_pos[0] - origin[0]);
                const float hdz = float(nt.world_pos[2] - origin[2]);
                const float hdist = std::sqrt(hdx * hdx + hdz * hdz);
                const float eff_r = (pole_h >= 17.5f)
                    ? std::clamp(std::max(pole_h * 2.65f, hdist * 0.92f), 46.0f, 64.0f)
                    : std::clamp(std::max(pole_h * 2.55f, hdist * 0.78f), 36.0f, 48.0f);
                gt.pos_r[3]  = eff_r;
                // Warm stadium halide/sodium key lamps contrasting cleanly against cool deep-indigo night fill!
                const bool warm = (ti & 1u) == 0u;
                gt.col_i[0]  = warm ? 1.14f : 1.04f;
                gt.col_i[1]  = warm ? 0.98f : 0.99f;
                gt.col_i[2]  = warm ? 0.75f : 0.88f;
                // Physical multi-tower normalization: prevents 4 overlapping towers on compact ovals (Baxter/Bemidji)
                // from stacking to 4x daylight exposure while keeping Anoka/Hastings/Gilroy pools dramatic!
                const float tower_norm = 1.0f / std::sqrt(std::max(1.0f, float(night_towers.size()) * 0.58f));
                const float prox_w = (pole_h >= 17.5f)
                    ? (0.76f + 0.32f * float(nt.weight))
                    : std::clamp(0.42f + 0.68f * float(nt.weight), 0.42f, 1.05f);
                gt.col_i[3]  = (pole_h >= 17.5f ? 14.5f : 11.2f) * prox_w * tower_norm;
                maps.last_night_towers.push_back({{gt.pos_r[0], gt.pos_r[1], gt.pos_r[2]}, eff_r, float(nt.weight)});
            }
        }
    }

    // GAP 6: Merge current-frame & previous-frame dynamic local point lights (captures particles/flames/bus lights
    // submitted both before AND after ShadowComposite!) and pack up to 8 nearest to the camera!
    std::vector<SunDynLight> all_dyn = maps.dyn_lights_prev;
    all_dyn.insert(all_dyn.end(), maps.dyn_lights_cur.begin(), maps.dyn_lights_cur.end());
    maps.dyn_lights_prev = std::move(maps.dyn_lights_cur);
    maps.dyn_lights_cur.clear();
    uint32_t n_dyn = 0;
    if (!all_dyn.empty()) {
        std::vector<std::pair<float, size_t>> order;
        order.reserve(all_dyn.size());
        for (size_t di = 0; di < all_dyn.size(); ++di) {
            const auto &dl = all_dyn[di];
            const float dx = dl.pos[0] - float(origin[0]);
            const float dy = dl.pos[1] - float(origin[1]);
            const float dz = dl.pos[2] - float(origin[2]);
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < 85.0f * 85.0f) order.push_back({d2, di});
        }
        std::sort(order.begin(), order.end());
        n_dyn = static_cast<uint32_t>(std::min<size_t>(order.size(), 8u));
        for (uint32_t i = 0; i < n_dyn; ++i) {
            const auto &dl = all_dyn[order[i].second];
            ubo.dyn_lights[i].pos_r[0] = dl.pos[0];
            ubo.dyn_lights[i].pos_r[1] = dl.pos[1];
            ubo.dyn_lights[i].pos_r[2] = dl.pos[2];
            ubo.dyn_lights[i].pos_r[3] = dl.radius;
            ubo.dyn_lights[i].col_i[0] = dl.col[0];
            ubo.dyn_lights[i].col_i[1] = dl.col[1];
            ubo.dyn_lights[i].col_i[2] = dl.col[2];
            ubo.dyn_lights[i].col_i[3] = dl.intensity * (is_day ? 0.65f : 1.25f);
        }
    }

    ubo.extra[0] = float(maps.mask_scale);
    ubo.extra[1] = dusk_t;
    ubo.extra[2] = overcast_t;
    ubo.extra[3] = float(n_dyn);
    ubo.sky_vis_box[0] = float(maps.cached_sky_vis.cx);
    ubo.sky_vis_box[1] = float(maps.cached_sky_vis.cz);
    ubo.sky_vis_box[2] = float(maps.cached_sky_vis.top_y);
    ubo.sky_vis_box[3] = float(1.0 / std::max(maps.cached_sky_vis.span_y, 1.0));
    ubo.sky_vis_meta[0] = float(0.5 / std::max(maps.cached_sky_vis.radius, 1.0));
    ubo.sky_vis_meta[1] = (have_cooked && maps.sky_vis_history.valid) ? 1.0f : 0.0f;
    ubo.sky_vis_meta[2] = float(kSkyVisResolution);
    ubo.sky_vis_meta[3] = is_day ? 0.85f : 0.45f; // GAP 3 SSGI bounce strength

    // Phase 1: Per-Track Visually Matched FP16 HDRI IBL + Option 1 Visible 4K Sky Dome!
    const std::string_view trk_name = cooked_world ? cooked_world->name() : std::string_view{};
    const std::string hdri_preset = hdri_preset_for_track(trk_name, is_day);
    HdriPackGpu *hdri = ensure_hdri_pack(hdri_preset);
    if (hdri && hdri->valid && hdri->sky_tex && hdri->spec_tex) {
        if (!g_r.uploads.empty()) record_uploads(&list);
        if (g_hdri_bound_preset != hdri_preset && maps.composite_set) {
            maps.composite_set->setTexture(12, hdri->sky_tex->tex.get(), sampled);
            maps.composite_set->setTexture(13, hdri->spec_tex->tex.get(), sampled);
            g_hdri_bound_preset = hdri_preset;
        }
        const float track_sun_az = std::atan2(float(input.sun[0]), float(input.sun[2]));
        // Rotate HDRI around +Y so its real sun disc aligns 1:1 with the track's 3D directional sun!
        // Note: hdri_rotate_y(d, yaw) maps d -> +yaw, so yaw = hdri_sun_az - track_sun_az maps track sun onto hdri sun!
        float yaw = hdri->sun_azimuth - track_sun_az;
        if (hdri_preset == "spring1_day") yaw += 0.55f; // distinct cloud composition for Spring 1
        const bool vis_sky = !g_classic_sky.load(std::memory_order_relaxed);
        const bool proc_night = (hdri->flags & 2u) != 0u;
        const uint32_t hflags = 1u | (vis_sky ? 2u : 0u) | (proc_night ? 4u : 0u);
        ubo.hdri_meta[0] = yaw;
        ubo.hdri_meta[1] = float(std::max(1u, hdri->spec_mips) - 1u);
        ubo.hdri_meta[2] = float(hflags);
        ubo.hdri_meta[3] = is_day ? 1.14f : 1.18f;
        std::memcpy(ubo.hdri_hor, hdri->horizon_tint, sizeof ubo.hdri_hor);
        std::memcpy(ubo.hdri_sh9, hdri->sh9, sizeof ubo.hdri_sh9);
    } else {
        std::fill_n(ubo.hdri_meta, 4, 0.0f);
        std::fill_n(ubo.hdri_hor, 4, 0.0f);
        std::memset(ubo.hdri_sh9, 0, sizeof ubo.hdri_sh9);
    }

    // Phase 3B + Phase 4C: Exact Reversed-Z world->clip matrix for SSR & Reprojection TAA!
    const int eff_mode = (dbg_mode != 0) ? dbg_mode : (env_mask ? 1 : 0);
    const uint64_t cur_tgen = eod::engine::active_generation();
    const bool taa_reset = cut_invalidated || (maps.taa_last_track_gen != cur_tgen) || (eff_mode != 0);
    {
        const double ws_ssr = camera.w_scale > 0 ? double(camera.w_scale) : 1.0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) ubo.ssr_vp[r][c] = float(clip[r][c] * ws_ssr);
        if (maps.taa_hist_valid && !taa_reset) {
            std::memcpy(ubo.prev_vp, maps.prev_vp, sizeof ubo.prev_vp);
            ubo.taa_meta[0] = 1.0f;
            ubo.taa_meta[1] = 0.72f;
            ubo.taa_meta[2] = 0.14f;
            ubo.taa_meta[3] = 0.0f;
        } else {
            std::memcpy(ubo.prev_vp, ubo.ssr_vp, sizeof ubo.prev_vp);
            ubo.taa_meta[0] = 0.0f;
            ubo.taa_meta[1] = 0.0f;
            ubo.taa_meta[2] = 0.0f;
            ubo.taa_meta[3] = 0.0f;
        }
    }

    if (void *dst = maps.night_ubo->map()) {
        std::memcpy(dst, &ubo, sizeof ubo);
        maps.night_ubo->unmap();
    }

    // ---- COPY ALBEDO BEFORE PASS 2A (so Pass 2A SSGI & Pass 2B Composite share exact zero-cost copy!) ----
    const RenderTextureBarrier copy_in[] = {
        {color, RenderTextureLayout::COPY_SOURCE},
        {maps.albedo_copy.get(), RenderTextureLayout::COPY_DEST},
    };
    list.barriers(RenderBarrierStage::COPY, copy_in, 2);
    const RenderBox full_box(0, 0, int32_t(surface.width), int32_t(surface.height));
    list.copyTextureRegion(RenderTextureCopyLocation::Subresource(maps.albedo_copy.get(), 0),
                           RenderTextureCopyLocation::Subresource(color, 0), 0, 0, 0, &full_box);

    // ---- PASS 2A: 3-MRT SHADOW + BENT-NORMAL GTAO + SSGI/CONTACT MASK ----
    std::memcpy(pc.ray, ray.rows, sizeof pc.ray);
    for (size_t i = 0; i < 2; ++i) {
        const Box &box = view.box[i];
        pc.box[i][0] = static_cast<float>(box.center[0] - dot(view.axis[0], origin));
        pc.box[i][1] = static_cast<float>(box.center[1] - dot(view.axis[1], origin));
        pc.box[i][2] = static_cast<float>(box.center[2] - box.half_depth - dot(view.axis[2], origin));
        pc.box[i][3] = static_cast<float>(2 * box.radius);
        pc.depth_fade[i] = static_cast<float>(0.5 / box.half_depth);
    }
    pc.depth_fade[2] = kFarFadeStart;
    pc.depth_fade[3] = kFarFadeEnd;
    pc.transition[0] = kNearBlendStart;
    pc.transition[1] = kNearBlendEnd;
    pc.transition[2] = camera.near_z;
    pc.transition[3] = float(res);

    pc.surface[0] = 1.0f / surface.width;
    pc.surface[1] = 1.0f / surface.height;
    pc.surface[2] = float(eff_mode);
    pc.surface[3] = std::clamp((float)g_config.modern_shadows / 100.0f, 0.0f, 1.0f);

    const uint32_t mscale = std::max(1u, maps.mask_scale);
    const int32_t m_x0 = std::clamp(sc_x0 / int32_t(mscale), 0, int32_t(maps.mask_size[0]));
    const int32_t m_y0 = std::clamp(sc_y0 / int32_t(mscale), 0, int32_t(maps.mask_size[1]));
    const int32_t m_x1 = std::clamp((sc_x1 + int32_t(mscale) - 1) / int32_t(mscale), m_x0 + 1, int32_t(maps.mask_size[0]));
    const int32_t m_y1 = std::clamp((sc_y1 + int32_t(mscale) - 1) / int32_t(mscale), m_y0 + 1, int32_t(maps.mask_size[1]));

    const RenderTextureBarrier mask_in[] = {
        {maps.depth[0].get(), sampled},
        {maps.depth[1].get(), sampled},
        {maps.albedo_copy.get(), sampled},
        {maps.gbuf_normal.get(), sampled},
        {maps.shadow_mask.get(), RenderTextureLayout::COLOR_WRITE},
        {maps.ao_mask.get(),     RenderTextureLayout::COLOR_WRITE},
        {maps.gi_mask.get(),     RenderTextureLayout::COLOR_WRITE},
    };
    list.barriers(graphics, mask_in, 7);
    list.setFramebuffer(maps.mask_fb.get());
    list.setViewports(RenderViewport(0, 0, float(maps.mask_size[0]), float(maps.mask_size[1])));
    list.setScissors(RenderRect(m_x0, m_y0, m_x1, m_y1));
    list.setGraphicsPipelineLayout(maps.receiver_layout.get());
    list.setPipeline(maps.mask_pipeline.get());
    list.setGraphicsDescriptorSet(maps.receiver_set.get(), 0);
    list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
    list.drawInstanced(3, 1, 0, 0);
    list.setFramebuffer(nullptr);

    // ---- PASS 2B: DECOUPLED GI + PBR RESOLVE -> TRUE LINEAR HDR (R16G16B16A16_FLOAT) ----
    const RenderTextureBarrier comp_in[] = {
        {maps.shadow_mask.get(), sampled},
        {maps.ao_mask.get(),     sampled},
        {maps.gi_mask.get(),     sampled},
        {maps.gbuf_mat.get(),    sampled},
        {maps.gbuf_depth.get(),  sampled},
        {maps.sky_vis_depth.get(), sampled},
        {maps.hdr_color.get(), RenderTextureLayout::COLOR_WRITE},
    };
    list.barriers(graphics, comp_in, 7);
    list.setFramebuffer(maps.hdr_fb.get());
    list.setViewports(RenderViewport(0, 0, float(surface.width), float(surface.height)));
    list.setScissors(RenderRect(sc_x0, sc_y0, sc_x1, sc_y1));
    list.setGraphicsPipelineLayout(maps.composite_layout.get());
    list.setPipeline(maps.composite_pipeline.get());
    list.setGraphicsDescriptorSet(maps.composite_set.get(), 0);
    list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
    list.drawInstanced(3, 1, 0, 0);
    list.setFramebuffer(nullptr);

    // ---- PHASE 2: GPU-INSTANCED 3D INFIELD & TRACKSIDE GRASS (DIRECTLY INTO LINEAR HDR + REVERSED-Z!) ----
    if (eff_mode == 0 && have_cooked && ct.grass_vb && ct.grass_count > 0 && maps.grass_pipeline && maps.grass_set) {
        GrassUniforms gu{};
        const double ws_g = camera.w_scale > 0 ? double(camera.w_scale) : 1.0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) gu.vp[r][c] = float(clip[r][c] * ws_g);
        uint32_t n_cars = 0;
        if (g_ram) {
            for (uint32_t s = 0; s < 16u && n_cars < 12u; ++s) {
                uint32_t car = 0;
                std::memcpy(&car, g_ram + 0x00447458u + s * 4u, 4);
                if (car < 0x00100000u || car + 0xA0u >= EE_RAM_SIZE || (car & 3u) != 0u) continue;
                float cp[3] = {};
                std::memcpy(cp, g_ram + car + 0x64u + 36u, 12);
                if (!std::isfinite(cp[0]) || !std::isfinite(cp[1]) || !std::isfinite(cp[2])) continue;
                gu.cars[n_cars][0] = cp[0];
                gu.cars[n_cars][1] = cp[1];
                gu.cars[n_cars][2] = cp[2];
                gu.cars[n_cars][3] = 2.65f;
                ++n_cars;
            }
        }
        gu.time_cam[0] = float(g_r.vb) / 60.0f;
        gu.time_cam[1] = 1.0f;
        gu.time_cam[2] = 50.0f; // Crisp near-to-mid turf fade (29..50m) keeps 1M-blade clumps >= 75 FPS at Retina!
        gu.time_cam[3] = float(n_cars);
        for (int ax = 0; ax < 3; ++ax) {
            gu.sun_axis[ax][0] = float(view.axis[ax][0]);
            gu.sun_axis[ax][1] = float(view.axis[ax][1]);
            gu.sun_axis[ax][2] = float(view.axis[ax][2]);
            gu.sun_axis[ax][3] = 0.0f;
        }
        gu.sun_box[0] = float(view.box[0].center[0]);
        gu.sun_box[1] = float(view.box[0].center[1]);
        gu.sun_box[2] = float(view.box[0].center[2] - view.box[0].half_depth);
        gu.sun_box[3] = float(2.0 * view.box[0].radius);
        gu.sun_meta[0] = float(0.5 / view.box[0].half_depth);
        gu.sun_meta[1] = float(res);
        gu.sun_meta[2] = pc.surface[3];
        gu.sun_meta[3] = 0.0f;
        if (void *gdst = maps.grass_ubo->map()) {
            std::memcpy(gdst, &gu, sizeof gu);
            maps.grass_ubo->unmap();
        }
        const RenderTextureBarrier gr_in[] = {
            {maps.hdr_color.get(), RenderTextureLayout::COLOR_WRITE},
            {maps.scene_depth.get(), RenderTextureLayout::DEPTH_WRITE},
        };
        list.barriers(graphics, gr_in, 2);
        list.setFramebuffer(maps.hdr_fx_fb.get());
        list.setViewports(RenderViewport(0, 0, float(surface.width), float(surface.height)));
        list.setScissors(RenderRect(sc_x0, sc_y0, sc_x1, sc_y1));
        list.setGraphicsPipelineLayout(maps.grass_layout.get());
        list.setPipeline(maps.grass_pipeline.get());
        list.setGraphicsDescriptorSet(maps.grass_set.get(), 0);
        const RenderVertexBufferView gvbv(ct.grass_vb->at(0), uint64_t(ct.grass_count) * sizeof(GrassInstance));
        const RenderInputSlot gr_slot(0, sizeof(GrassInstance), RenderInputSlotClassification::PER_INSTANCE_DATA);
        list.setVertexBuffers(0, &gvbv, 1, &gr_slot);
        list.drawInstanced(45, ct.grass_count, 0, 0); // 5 crossed blades/clump x 9 verts = 45 verts!
        list.setFramebuffer(nullptr);
        const RenderTextureBarrier gr_out(maps.scene_depth.get(), sampled);
        list.barriers(graphics, &gr_out, 1);
    }

    // ---- PASS 2C: DEFERRED PASS_PARTICLE & PASS_FLARE + COOKED ADDITIVE LIGHTS / SKY WIRES INTO LINEAR HDR ----
    uint32_t hdr_fx_draws = 0;
    const bool have_cooked_hdr_draws = !g_r.cooked_track.deferred_hdr.draws.empty() && g_r.cooked_track.vb && g_r.cooked_track.ib && g_r.cooked_track.world;
    if ((!g_r.deferred_fx.empty() || have_cooked_hdr_draws) && g_r.scene_hdr.layout() && (eff_mode == 0 || eff_mode == 8 || eff_mode == 9)) {
        // Ensure any freshly queued particle/flare meshes & textures are uploaded before binding!
        for (const auto &dfx : g_r.deferred_fx) {
            if (dfx.item.mesh && !dfx.item.mesh->buf && dfx.item.mesh->cpu)
                gpu_mesh(dfx.item.p.mesh);
        }
        if (!g_r.uploads.empty()) record_uploads(&list);

        const RenderTextureBarrier fx_in[] = {
            {maps.hdr_color.get(), RenderTextureLayout::COLOR_WRITE},
            {maps.scene_depth.get(), RenderTextureLayout::DEPTH_WRITE},
        };
        list.barriers(graphics, fx_in, 2);
        list.setFramebuffer(maps.hdr_fx_fb.get());
        list.setViewports(RenderViewport(0, 0, float(surface.width), float(surface.height)));
        list.setGraphicsPipelineLayout(g_r.scene_hdr.layout());
        if (g_r.environment_set) list.setGraphicsDescriptorSet(g_r.environment_set.get(), 1);
        const int sc = std::max(1, surface.scale);
        const uint32_t gw = surface.width / uint32_t(sc), gh = surface.height / uint32_t(sc);
        const double inv_gw2 = 2.0 / double(std::max(1u, gw));
        const double inv_gh2 = 2.0 / double(std::max(1u, gh));
        RenderPipeline *bound_fx_pipe = nullptr;
        RenderDescriptorSet *bound_fx_ds = nullptr;
        std::vector<Renderer::DeferredFxItem> remaining_fx;
        // Phase 1 Option 1: draw PASS_SKY horizon landmark cards FIRST (z=0.0, GEQUAL on sky pixels only),
        // then foreground PASS_PARTICLE & PASS_FLARE!
        std::stable_partition(g_r.deferred_fx.begin(), g_r.deferred_fx.end(), [](const Renderer::DeferredFxItem &d) {
            return d.item.p.pass_tag == RenderPassTag::PASS_SKY;
        });
        for (auto &dfx : g_r.deferred_fx) {
            const bool is_sky_card = (dfx.item.p.pass_tag == RenderPassTag::PASS_SKY);
            const bool target_match = is_sky_card
                ? (dfx.target.fbp == input.target.fbp && dfx.target.rows == input.target.rows)
                : (dfx.target == input.target);
            if (!target_match) {
                remaining_fx.push_back(std::move(dfx));
                continue;
            }
            Item &it = dfx.item;
            if (!it.mesh || !it.mesh->buf || !it.mesh->cpu || it.mesh->cpu->indices.empty()) continue;
            uint32_t fkey = it.pipeline & ~(K_MODERN | K_SCENE_INPUTS | K_BOOTSTRAP_QUAD | K_VFX_BILLBOARD | K_STATIC_QUEUE);
            if (is_sky_card) {
                // Force GEQUAL depth test, zwrite=0: passes ONLY on sky pixels (depth==0.0), occluded behind hills/walls/cars!
                fkey = (fkey & ~0xF0u) | (1u << 4) | (0u << 6) | (1u << 7);
            }
            RenderPipeline *fp = g_r.scene_hdr.pipeline(fkey);
            if (!fp || !static_cast<VulkanGraphicsPipeline *>(fp)->vk) continue;
            Texture *ft = it.tex ? it.tex : &g_r.white;
            uint32_t fsamp = it.tex ? it.sampler : 0u;
            RenderDescriptorSet *fds = ft->sets[fsamp] ? ft->sets[fsamp].get() : texture_set(ft, fsamp);
            if (!fds || !static_cast<VulkanDescriptorSet *>(fds)->vk) continue;

            PushConstants fpc = it.pc;
            const double kx = (0.5 - it.ox) * inv_gw2 - 1.0, ky = (0.5 - it.oy) * inv_gh2 - 1.0;
            const double ws_fx = it.p.w_scale > 0 ? double(it.p.w_scale) : 1.0;
            for (int c = 0; c < 4; ++c) {
                fpc.cx[c] = float((it.a[0][c] * inv_gw2 + it.a[3][c] * kx) * ws_fx);
                fpc.cy[c] = float((it.a[1][c] * inv_gh2 + it.a[3][c] * ky) * ws_fx);
                fpc.cz[c] = is_sky_card ? 0.0f : float(it.a[2][c] * it.zscale * ws_fx);
                fpc.cw[c] = float(it.a[3][c] * ws_fx);
            }
            // Phase 3A: Volumetric Lit Dust & Smoke + True HDR Emissive Flares/Sparks!
            const uint32_t bmode = fkey & 15u;
            const bool is_gen = (fkey & K_GENERIC) != 0;
            const bool is_add = is_gen ? (((fkey >> 18) & 3u) == 1u && ((fkey >> 20) & 3u) == 0u)
                                       : (bmode == B_ADD || bmode == B_DST_ADD);
            if (is_sky_card) {
                fpc.light[3] = is_day ? 1.0f : 0.72f;
            } else if (it.p.pass_tag == RenderPassTag::PASS_FLARE) {
                fpc.light[3] = is_day ? 3.2f : 13.5f;
            } else if (is_add) {
                fpc.light[3] = is_day ? 2.4f : 4.2f;
            } else {
                // Alpha-blended PASS_PARTICLE (dust clouds, tire smoke, roostertails):
                // Evaluate real volumetric world-space lighting (daytime sun + Henyey-Greenstein backlit
                // amber scattering; nighttime 4-tower stadium floodlight pools + live fire/exhaust lights)!
                const float *M = it.p.model;
                const float px = M[12], py = M[13], pz = M[14];
                const float dx = px - float(origin[0]), dy = py - float(origin[1]), dz = pz - float(origin[2]);
                const float dlen = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float vx = (dlen > 1e-3f) ? (dx / dlen) : 0.0f;
                const float vy = (dlen > 1e-3f) ? (dy / dlen) : 0.0f;
                const float vz = (dlen > 1e-3f) ? (dz / dlen) : 1.0f;
                float lr = 0.0f, lg = 0.0f, lb = 0.0f;
                if (is_day) {
                    const float cos_s = std::max(0.0f, vx * ubo.sun_dir_int[0] + vy * ubo.sun_dir_int[1] + vz * ubo.sun_dir_int[2]);
                    const float hg = std::pow(cos_s, 3.5f) * (1.0f - overcast_t * 0.75f);
                    const float sun_w = 0.56f * (1.0f - overcast_t * 0.45f) + 0.82f * hg;
                    const float sky_w = 0.44f + 0.30f * overcast_t;
                    lr = (ubo.sky_hor_fog[0] * sky_w + ubo.sun_col_exp[0] * sun_w * 1.06f) * ubo.sun_col_exp[3];
                    lg = (ubo.sky_hor_fog[1] * sky_w + ubo.sun_col_exp[1] * sun_w * 0.98f) * ubo.sun_col_exp[3];
                    lb = (ubo.sky_hor_fog[2] * sky_w + ubo.sun_col_exp[2] * sun_w * 0.84f) * ubo.sun_col_exp[3];
                } else {
                    // Cool dark night sky floor (ZERO glowing 2004 brown dust clouds in unlit dark pockets!)
                    lr = ubo.sky_top_amb[0] * 1.45f + 0.045f;
                    lg = ubo.sky_top_amb[1] * 1.45f + 0.055f;
                    lb = ubo.sky_top_amb[2] * 1.45f + 0.080f;
                    // Real 4-tower stadium floodlight pools illuminate dust kicked up under light poles!
                    for (size_t ti = 0; ti < night_towers.size() && ti < 4u; ++ti) {
                        const auto &tw = ubo.towers[ti];
                        const float tx = tw.pos_r[0] - px, ty = tw.pos_r[1] - py, tz = tw.pos_r[2] - pz;
                        const float td2 = tx * tx + ty * ty + tz * tz;
                        const float tdist = std::sqrt(std::max(td2, 1.0f));
                        const float dsoft = std::sqrt(td2 + 14.0f * 14.0f);
                        const float rnorm = dsoft / std::max(tw.pos_r[3], 24.0f);
                        const float invsq = 1.0f / (1.0f + rnorm * rnorm * 1.85f);
                        const float ly = ty / tdist;
                        const float cone = std::clamp((ly - 0.06f) / 0.36f, 0.0f, 1.0f);
                        const float atten = invsq * (0.08f + 0.92f * cone) * tw.col_i[3] * 0.14f;
                        lr += tw.col_i[0] * atten;
                        lg += tw.col_i[1] * atten;
                        lb += tw.col_i[2] * atten;
                    }
                    // Live dynamic fire/exhaust/beacon lights illuminate nearby smoke plumes!
                    for (uint32_t di = 0; di < n_dyn && di < 8u; ++di) {
                        const auto &dl = ubo.dyn_lights[di];
                        const float fx = dl.pos_r[0] - px, fy = dl.pos_r[1] - py, fz = dl.pos_r[2] - pz;
                        const float fd2 = fx * fx + fy * fy + fz * fz;
                        const float fr = std::max(dl.pos_r[3], 1.0f);
                        if (fd2 < fr * fr) {
                            const float w = 1.0f - fd2 / (fr * fr);
                            const float atten = (w * w / (1.0f + fd2 * 0.25f)) * dl.col_i[3] * 0.45f;
                            lr += dl.col_i[0] * atten;
                            lg += dl.col_i[1] * atten;
                            lb += dl.col_i[2] * atten;
                        }
                    }
                    lr *= ubo.sun_col_exp[3];
                    lg *= ubo.sun_col_exp[3];
                    lb *= ubo.sun_col_exp[3];
                }
                fpc.light[0] = std::clamp(lr, 0.06f, 3.5f);
                fpc.light[1] = std::clamp(lg, 0.06f, 3.5f);
                fpc.light[2] = std::clamp(lb, 0.06f, 3.5f);
                fpc.light[3] = -1.0f; // Sentinel: RGB volumetric particle tint in ps_hdr_fx!
            }

            if (fp != bound_fx_pipe) { list.setPipeline(fp); bound_fx_pipe = fp; }
            if (fds != bound_fx_ds) { list.setGraphicsDescriptorSet(fds, 0); bound_fx_ds = fds; }
            const int32_t fx0 = std::max(0, it.sc[0]) * sc, fy0 = std::max(0, it.sc[1]) * sc;
            const int32_t fx1 = std::max(fx0, std::min(int32_t(gw), it.sc[2] + 1) * sc);
            const int32_t fy1 = std::max(fy0, std::min(int32_t(gh), it.sc[3] + 1) * sc);
            list.setScissors(RenderRect(fx0, fy0, fx1, fy1));
            bind_indexed_mesh(list, *it.mesh->buf, uint32_t(it.mesh->cpu->vertices.size() * sizeof(Vertex)),
                              it.mesh->index_offset, uint32_t(it.mesh->cpu->indices.size() * sizeof(uint32_t)),
                              it.mesh->vertex_offset);
            list.setGraphicsPushConstants(0, &fpc, 0, sizeof fpc);
            list.drawIndexedInstanced(uint32_t(it.mesh->cpu->indices.size()), 1, 0, 0, 0);
            ++hdr_fx_draws;
        }
        // Also draw deferred cooked world additive bridge/lamp glow quads (glare.tex, lt-1.tex) and
        // sky-crossing translucent powerlines (pline1.tex) AFTER Opaque PBR Composite so they render
        // cleanly over the procedural sky with depth test against foreground geometry and soft HDR bloom!
        if (have_cooked_hdr_draws) {
            auto &ct = g_r.cooked_track;
            auto &dh = ct.deferred_hdr;
            const auto *world = ct.world;
            const RenderVertexBufferView vbv(ct.vb->at(0), ct.vb_bytes);
            const RenderInputSlot slot(0, sizeof(Vertex));
            list.setVertexBuffers(0, &vbv, 1, &slot);
            const RenderIndexBufferView ibv(ct.ib->at(0), ct.ib_bytes, RenderFormat::R32_UINT);
            list.setIndexBuffer(&ibv);
            list.setScissors(RenderRect(dh.sx0, dh.sy0, dh.sx1, dh.sy1));
            for (const auto &d : dh.draws) {
                const bool is_add_draw = (d.pipe_key == dh.pipe_add);
                RenderPipeline *fp = g_r.scene_hdr.pipeline(d.pipe_key);
                if (!fp || !static_cast<VulkanGraphicsPipeline *>(fp)->vk) continue;
                Texture *ft = (d.tex_idx < ct.textures.size() && ct.textures[d.tex_idx]) ? ct.textures[d.tex_idx].get() : &g_r.white;
                RenderDescriptorSet *fds = texture_set(ft, 8);
                if (!fds || !static_cast<VulkanDescriptorSet *>(fds)->vk) continue;
                if (fp != bound_fx_pipe) { list.setPipeline(fp); bound_fx_pipe = fp; }
                if (fds != bound_fx_ds) { list.setGraphicsDescriptorSet(fds, 0); bound_fx_ds = fds; }
                const float *M = world->world_matrices[d.obj_idx].m;
                PushConstants fpc{};
                for (int c = 0; c < 4; ++c) {
                    const float *col = M + c * 4;
                    const double c0 = col[0], c1 = col[1], c2 = col[2], c3 = col[3];
                    fpc.cx[c] = float(dh.vp_cx[0] * c0 + dh.vp_cx[1] * c1 + dh.vp_cx[2] * c2 + dh.vp_cx[3] * c3);
                    fpc.cy[c] = float(dh.vp_cy[0] * c0 + dh.vp_cy[1] * c1 + dh.vp_cy[2] * c2 + dh.vp_cy[3] * c3);
                    fpc.cz[c] = float(dh.vp_cz[0] * c0 + dh.vp_cz[1] * c1 + dh.vp_cz[2] * c2 + dh.vp_cz[3] * c3);
                    fpc.cw[c] = float(dh.vp_cw[0] * c0 + dh.vp_cw[1] * c1 + dh.vp_cw[2] * c2 + dh.vp_cw[3] * c3);
                }
                fpc.mode[0] = d.mode_x;
                fpc.mode[1] = d.mode_y;
                fpc.mode[2] = 0u;
                fpc.mode[3] = 0u;
                fpc.light[0] = 1.0f;
                fpc.light[1] = 1.0f;
                fpc.light[2] = 1.0f;
                // Bridge/lamp additive bulbs bloom softly at night without giant white squares;
                // translucent sky powerlines (pline1.tex) preserve subtle crisp wire contrast.
                fpc.light[3] = is_add_draw ? (is_day ? 1.5f : 3.6f) : (is_day ? 1.0f : 0.72f);
                const auto &part = world->mesh_parts[d.part_idx];
                list.setGraphicsPushConstants(0, &fpc, 0, sizeof fpc);
                list.drawIndexedInstanced(part.index_count, 1, part.first_index, int32_t(part.base_vertex), 0);
                ++hdr_fx_draws;
            }
            dh.draws.clear();
        }
        list.setFramebuffer(nullptr);
        g_r.deferred_fx = std::move(remaining_fx);
        const RenderTextureBarrier fx_out(maps.scene_depth.get(), sampled);
        list.barriers(graphics, &fx_out, 1);
    }

    // ---- LAYER 7 PASS 3A: TRUE 3D DEPTH-BASED AERIAL PERSPECTIVE + NIGHT STADIUM HAZE ----
    {
        const RenderTextureBarrier haze_in[] = {
            {maps.hdr_color.get(), sampled},
            {maps.hdr_hazed.get(), RenderTextureLayout::COLOR_WRITE},
        };
        list.barriers(graphics, haze_in, 2);
        list.setFramebuffer(maps.hdr_hazed_fb.get());
        list.setViewports(RenderViewport(0, 0, float(surface.width), float(surface.height)));
        list.setScissors(RenderRect(sc_x0, sc_y0, sc_x1, sc_y1));
        list.setGraphicsPipelineLayout(maps.hdr_haze_layout.get());
        list.setPipeline(maps.hdr_haze_pipeline.get());
        list.setGraphicsDescriptorSet(maps.hdr_haze_set.get(), 0);
        list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
        list.drawInstanced(3, 1, 0, 0);
        list.setFramebuffer(nullptr);
    }

    // ---- LAYER 7 PASS 3B: 5-MIP KARIS-AVERAGED HDR BLOOM PYRAMID (THRESHOLD STRICTLY > 1.00!) ----
    const bool run_bloom = (eff_mode == 0 || eff_mode == 8);
    if (run_bloom) {
        const RenderTextureBarrier h_read(maps.hdr_hazed.get(), sampled);
        list.barriers(graphics, &h_read, 1);
        list.setGraphicsPipelineLayout(maps.bloom_layout.get());
        list.setPipeline(maps.bloom_down_pipeline.get());
        SunConstants bpc{};
        for (uint32_t m = 0; m < SunMaps::kBloomMips; ++m) {
            const RenderTextureBarrier bm_w(maps.bloom_mip[m].get(), RenderTextureLayout::COLOR_WRITE);
            list.barriers(graphics, &bm_w, 1);
            const uint32_t src_w = (m == 0) ? surface.width : maps.bloom_size[m - 1][0];
            const uint32_t src_h = (m == 0) ? surface.height : maps.bloom_size[m - 1][1];
            const uint32_t dst_w = maps.bloom_size[m][0];
            const uint32_t dst_h = maps.bloom_size[m][1];
            bpc.surface[0] = 1.0f / float(std::max(1u, src_w));
            bpc.surface[1] = 1.0f / float(std::max(1u, src_h));
            bpc.surface[2] = float(m);
            bpc.surface[3] = 1.25f; // Strict HDR threshold (threshold - knee = 1.00 EXACT: 0 SDR diffuse bloom!)
            bpc.transition[0] = 0.25f; // Soft knee
            bpc.transition[1] = 1.0f;
            bpc.transition[2] = 1.0f / float(std::max(1u, dst_w));
            bpc.transition[3] = 1.0f / float(std::max(1u, dst_h));
            list.setFramebuffer(maps.bloom_fb[m].get());
            list.setViewports(RenderViewport(0, 0, float(dst_w), float(dst_h)));
            list.setScissors(RenderRect(0, 0, int32_t(dst_w), int32_t(dst_h)));
            list.setGraphicsDescriptorSet(maps.bloom_down_set[m].get(), 0);
            list.setGraphicsPushConstants(0, &bpc, 0, sizeof bpc);
            list.drawInstanced(3, 1, 0, 0);
            list.setFramebuffer(nullptr);
            const RenderTextureBarrier bm_r(maps.bloom_mip[m].get(), sampled);
            list.barriers(graphics, &bm_r, 1);
        }
        // Progressive additive tent upsample: mip 4 -> 3 -> 2 -> 1 -> 0
        list.setPipeline(maps.bloom_up_pipeline.get());
        for (int m = int(SunMaps::kBloomMips) - 2; m >= 0; --m) {
            const uint32_t src_w = maps.bloom_size[m + 1][0];
            const uint32_t src_h = maps.bloom_size[m + 1][1];
            const uint32_t dst_w = maps.bloom_size[m][0];
            const uint32_t dst_h = maps.bloom_size[m][1];
            const RenderTextureBarrier bm_w(maps.bloom_mip[m].get(), RenderTextureLayout::COLOR_WRITE);
            list.barriers(graphics, &bm_w, 1);
            bpc.surface[0] = 1.0f / float(std::max(1u, src_w));
            bpc.surface[1] = 1.0f / float(std::max(1u, src_h));
            bpc.transition[1] = 1.0f;
            bpc.transition[2] = 1.0f / float(std::max(1u, dst_w));
            bpc.transition[3] = 1.0f / float(std::max(1u, dst_h));
            list.setFramebuffer(maps.bloom_fb[m].get());
            list.setViewports(RenderViewport(0, 0, float(dst_w), float(dst_h)));
            list.setScissors(RenderRect(0, 0, int32_t(dst_w), int32_t(dst_h)));
            list.setGraphicsDescriptorSet(maps.bloom_up_set[m].get(), 0);
            list.setGraphicsPushConstants(0, &bpc, 0, sizeof bpc);
            list.drawInstanced(3, 1, 0, 0);
            list.setFramebuffer(nullptr);
            const RenderTextureBarrier bm_r(maps.bloom_mip[m].get(), sampled);
            list.barriers(graphics, &bm_r, 1);
        }
    } else {
        const RenderTextureBarrier h_read[] = {
            {maps.hdr_hazed.get(), sampled},
            {maps.bloom_mip[0].get(), sampled},
        };
        list.barriers(graphics, h_read, 2);
    }

    // ---- LAYER 7 PASS 3C: LINEAR AgX TONEMAP + REPROJECTION TAA + sRGB ENCODE -> s.color (BIT-EXACT HUD AFTER!) ----
    {
        const RenderTextureBarrier tm_in[] = {
            {color, RenderTextureLayout::COLOR_WRITE},
            {maps.taa_hist.get(), sampled},
        };
        list.barriers(graphics, tm_in, 2);
        list.setFramebuffer(maps.scene_framebuffer.get());
        list.setViewports(RenderViewport(0, 0, float(surface.width), float(surface.height)));
        list.setScissors(RenderRect(sc_x0, sc_y0, sc_x1, sc_y1));
        list.setGraphicsPipelineLayout(maps.hdr_tonemap_layout.get());
        list.setPipeline(maps.hdr_tonemap_pipeline.get());
        list.setGraphicsDescriptorSet(maps.hdr_tonemap_set.get(), 0);
        list.setGraphicsPushConstants(0, &pc, 0, sizeof pc);
        list.drawInstanced(3, 1, 0, 0);
        list.setFramebuffer(nullptr);

        // Save pre-HUD resolved frame into TAA history buffer (PASS_HUD runs strictly AFTER this -> 0-diff HUD!)
        if (eff_mode == 0) {
            const RenderTextureBarrier taa_cp[] = {
                {color, RenderTextureLayout::COPY_SOURCE},
                {maps.taa_hist.get(), RenderTextureLayout::COPY_DEST},
            };
            list.barriers(RenderBarrierStage::COPY, taa_cp, 2);
            list.copyTextureRegion(RenderTextureCopyLocation::Subresource(maps.taa_hist.get(), 0),
                                   RenderTextureCopyLocation::Subresource(color, 0));
            const RenderTextureBarrier taa_done[] = {
                {color, RenderTextureLayout::COLOR_WRITE},
                {maps.taa_hist.get(), sampled},
            };
            list.barriers(graphics, taa_done, 2);
            std::memcpy(maps.prev_vp, ubo.ssr_vp, sizeof maps.prev_vp);
            maps.taa_hist_valid = true;
            maps.taa_last_track_gen = cur_tgen;
        } else {
            maps.taa_hist_valid = false;
        }
    }

    const auto drawn = ++maps.resolved;
    const double cpu_ms = static_cast<double>(platform_time_us() - t_start_us) * 0.001;
    {
        std::lock_guard<std::mutex> lk(g_shadow_lab_mtx);
        g_shadow_lab_stats.passes = drawn;
        g_shadow_lab_stats.frame = input.shadow.frame;
        g_shadow_lab_stats.width = surface.width;
        g_shadow_lab_stats.height = surface.height;
        g_shadow_lab_stats.resolution = res;
        g_shadow_lab_stats.debug_mode = eff_mode;
        g_shadow_lab_stats.deferred_fx_draws = hdr_fx_draws;
        g_shadow_lab_stats.is_day = is_day;
        g_shadow_lab_stats.cut_invalidated = cut_invalidated;
        g_shadow_lab_stats.far_updated = update_far;
        g_shadow_lab_stats.sun_dir[0] = static_cast<float>(input.sun[0]);
        g_shadow_lab_stats.sun_dir[1] = static_cast<float>(input.sun[1]);
        g_shadow_lab_stats.sun_dir[2] = static_cast<float>(input.sun[2]);
        g_shadow_lab_stats.opacity = pc.surface[3];
        g_shadow_lab_stats.near_world = counts[0][0];
        g_shadow_lab_stats.near_queue = counts[0][1];
        g_shadow_lab_stats.far_world = counts[1][0];
        g_shadow_lab_stats.far_queue = counts[1][1];
        g_shadow_lab_stats.night_tower_count = use_night_atlas ? static_cast<uint32_t>(night_towers.size()) : 0u;
        g_shadow_lab_stats.suppressed_ps2_shadows = maps.suppressed_ps2_shadows;
        g_shadow_lab_stats.suppressed_fake_shadows = maps.suppressed_fake_shadows;
        g_shadow_lab_stats.cpu_ms = cpu_ms;
    }
    if (drawn <= 8 || drawn % 120 == 0)
        std::fprintf(stderr, "[sun] pass %llu frame=%llu scale=%d near=%u/%u far=%u/%u night_towers=%u dyn=%u "
                             "sun=%.3f,%.3f,%.3f fog=%06x ov=%.2f sc=(%d,%d,%d,%d) cpu=%.2fms\n",
                     static_cast<unsigned long long>(drawn), static_cast<unsigned long long>(input.shadow.frame), surface.scale,
                     counts[0][0], counts[0][1], counts[1][0], counts[1][1],
                     use_night_atlas ? static_cast<unsigned>(night_towers.size()) : 0u, n_dyn,
                     input.sun[0], input.sun[1], input.sun[2], input.shadow.fogcol, overcast_t,
                     input.sc[0], input.sc[1], input.sc[2], input.sc[3], cpu_ms);
    return counts[0][0] + counts[0][1] + counts[1][0] + counts[1][1] + 1;
}
void flush_shadows(bool ordered_composite = false) {
    if (g_r.shadow_pending.empty()) return;
    if (!g_r.has_main_target) {
        for (const Item &it : g_r.shadow_pending) {
            g_frames[it.p.frame].lost++;
            g_frames[it.p.frame].k_lost[KIND_SHADOW]++;
        }
        g_r.shadow_pending.clear();
        return;
    }
    const uint64_t t_sh0 = platform_time_us();
    const Target &tg = g_r.main_target;
    gs::Env e{};
    e.fbp = tg.fbp, e.fbw = tg.fbw, e.fpsm_mem = tg.fpsm, e.zbp = tg.zbp, e.zpsm = tg.zpsm, e.scy1 = (int)tg.rows - 1;
    gs::hw::NativeSurfaces s{};
    if (!gs::hw::native_begin(e, true, s) || !s.depth) {
        if (s.cmd) gs::hw::native_end();
        for (const Item &it : g_r.shadow_pending) {
            g_frames[it.p.frame].lost++;
            g_frames[it.p.frame].k_lost[KIND_SHADOW]++;
        }
        g_r.shadow_pending.clear();
        return;
    }
    // Replace legacy PS2 blocky shadow-volume pass cleanly with deterministic Plume GI+PBR
    // (armed/executed unconditionally at ViewportRenderFinish 0x20F2D8 — NEVER gated on KIND_SHADOW!).
    const bool suppress_ps2_shadow_vols = decoupled_gi_active();
    if (suppress_ps2_shadow_vols) {
        for (const Item &it : g_r.shadow_pending) {
            FrameStats &fs = g_frames[it.p.frame];
            fs.drawn++;
            fs.k_drawn[KIND_SHADOW]++;
        }
        g_r.sun_maps.suppressed_ps2_shadows += g_r.shadow_pending.size();
        gs::hw::native_end();
        g_r.shadow_pending.clear();
        return;
    }

    // Stage R5 A3 / S5: decoupled shadow accumulation target. Keeps 100% pixel-identical behavior
    // at RenderScale 1..3 (Classic/P6 parity) while capping 4K/6x/8x shadow accumulation fill-rate
    // cleanly via compute_shadow_target_extent (override via EOD_SHADOW_SCALE).
    const int sc = s.scale;
    static const uint32_t max_shadow_scale = resolve_max_shadow_scale(std::getenv("EOD_SHADOW_SCALE"));
    const Packet &p0 = g_r.shadow_pending.front().p;
    int32_t rt_w = p0.shadow_rt[0], rt_h = p0.shadow_rt[1];
    int32_t vx = p0.shadow_rt[2], vy = p0.shadow_rt[3], vw = p0.shadow_rt[4], vh = p0.shadow_rt[5];
    if (rt_w <= 0 || rt_h <= 0 || vw <= 0 || vh <= 0 || rt_w > 4095 || rt_h > 4095) {
        rt_w = (int32_t)std::min<uint32_t>(s.gs_width, 320u), rt_h = (int32_t)std::min<uint32_t>(s.gs_height, 512u);
        vx = 0, vy = 0, vw = (int32_t)s.gs_width, vh = (int32_t)s.gs_height;
    }
    const ShadowTargetExtent sh_ext =
        compute_shadow_target_extent((uint32_t)rt_w, (uint32_t)rt_h, (uint32_t)std::max(1, sc), max_shadow_scale);
    {
        static unsigned logged;
        if (logged++ < 8)
            std::fprintf(stderr, "[native] shadow target %dx%d -> %ux%u (eff %ux%u, sh_scale %u) view %d,%d %dx%d scale %d gs %ux%u items %zu frame %llu sc %d,%d-%d,%d\n",
                         rt_w, rt_h, sh_ext.tex_w, sh_ext.tex_h, sh_ext.eff_rt_w, sh_ext.eff_rt_h, sh_ext.shadow_scale,
                         vx, vy, vw, vh, sc, s.gs_width, s.gs_height, g_r.shadow_pending.size(),
                         (unsigned long long)p0.frame, g_r.main_sc[0], g_r.main_sc[1], g_r.main_sc[2], g_r.main_sc[3]);
    }
    ensure_shadow_resources(sh_ext.tex_w, sh_ext.tex_h);
    if (!g_r.shadow_mask.tex || !g_r.quad_buf) {
        gs::hw::native_end();
        for (const Item &it : g_r.shadow_pending) {
            g_frames[it.p.frame].lost++;
            g_frames[it.p.frame].k_lost[KIND_SHADOW]++;
        }
        g_r.shadow_pending.clear();
        return;
    }
    g_frames[g_r.shadow_pending.front().p.frame].flushes++;
    auto *vl = static_cast<plume::VulkanCommandList *>(g_r.list.get());
    plume::RenderCommandList *cl = vl;
    const VkCommandBuffer own = vl->vk;
    vl->vk = (VkCommandBuffer)s.cmd;
    record_uploads(cl);

    plume::RenderTexture *color = wrapper(s.color, s.width, s.height, false);
    plume::RenderTexture *depth = wrapper(s.depth, s.width, s.height, true);
    plume::RenderTexture *smask = g_r.shadow_mask.tex.get();
    // the main depth, read by the volume pass as 0x362968's Z copy (reused from persistent pool)
    plume::RenderDescriptorSet *zset = nullptr;
    for (auto &slot : g_r.shadow_zset_pool) {
        if (slot.last_vb + 8 <= g_r.vb && slot.last_vb < g_r.first_uncompleted_vblank) {
            zset = slot.set.get();
            slot.last_vb = g_r.vb;
            break;
        }
    }
    if (!zset) {
        auto ds = g_r.dev->createDescriptorSet(texture_desc());
        ds->setTexture(2, g_r.white.tex.get(), plume::RenderTextureLayout::SHADER_READ);
        ds->setSampler(1, g_r.samplers[2 | 4].get());
        zset = ds.get();
        g_r.shadow_zset_pool.push_back({std::move(ds), g_r.vb});
    }
    zset->setTexture(0, depth, plume::RenderTextureLayout::SHADER_READ);
    const uint32_t geo = S_ON | (uint32_t)(sc & 63) << 24 | (sh_ext.eff_rt_h & 0xFFF) << 12 | (sh_ext.eff_rt_w & 0xFFF);
    const uint32_t view_xy = (uint32_t)(vx & 0xFFFF) | (uint32_t)(vy & 0xFFFF) << 16;
    const uint32_t view_wh = (uint32_t)(vw & 0xFFFF) | (uint32_t)(vh & 0xFFFF) << 16;

    // Pass 1: shadow volumes into the target (0x363708 counts, z test against the main depth)
    const uint32_t gpu_q = gpu_timer_begin((VkCommandBuffer)s.cmd, true, g_config.plume_modern);
    uint32_t sh_draws = 0;
    plume::RenderTextureBarrier in1[2] = {plume::RenderTextureBarrier(smask, plume::RenderTextureLayout::COLOR_WRITE),
                                          plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::SHADER_READ)};
    cl->barriers(plume::RenderBarrierStage::GRAPHICS, in1, 2);
    if (!g_r.shadow_fb) {
        const plume::RenderTexture *ca[1] = {smask};
        g_r.shadow_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(ca, 1, nullptr));
        g_r.shadow_fb_depth = 0;
    }
    cl->setFramebuffer(g_r.shadow_fb.get());
    // main GS pixel x -> target pixel (x - vx) eff_rt_w / vw (exact mapping at scale sc)
    const double kx = (double)sh_ext.eff_rt_w / vw, ky = (double)sh_ext.eff_rt_h / vh;
    const double gw = s.gs_width, gh = s.gs_height;
    cl->setViewports(plume::RenderViewport((float)(-vx * kx * sc), (float)(-vy * ky * sc), (float)(gw * kx * sc),
                                           (float)(gh * ky * sc)));
    cl->setScissors(plume::RenderRect(0, 0, (int32_t)sh_ext.tex_w, (int32_t)sh_ext.tex_h));
    cl->clearColor(0, plume::RenderColor(0, 0, 0, 0));  // 0x362968's Z write clears the target to 0
    cl->setGraphicsPipelineLayout(g_r.scene.layout());
    cl->setGraphicsDescriptorSet(zset, 0);
    if (g_r.scene.dynamic_depth_bias()) cl->setDepthBias(0.0f, 0.0f, 0.0f);
    uint32_t bound = ~0u;
    uint32_t intensity = 0;
    int32_t comp_sc[4] = {g_r.main_sc[0], g_r.main_sc[1], g_r.main_sc[2], g_r.main_sc[3]};
    static const uint32_t test_variant = std::getenv("EOD_NATIVE_SHADOW_TEST") ? (uint32_t)std::atoi(std::getenv("EOD_NATIVE_SHADOW_TEST")) & 3u : 0u;
    g_r.batch_meta.clear();
    g_r.batch_meta.reserve(g_r.shadow_pending.size());
    for (uint32_t idx = 0; idx < (uint32_t)g_r.shadow_pending.size(); ++idx) {
        Item &it = g_r.shadow_pending[idx];
        FrameStats &fs = g_frames[it.p.frame];
        intensity = it.p.pass;
        if (!it.mesh || !it.mesh->buf) {
            fs.drawn++;
            fs.k_drawn[KIND_SHADOW]++;
            fs.empty++;
            continue;
        }
        PushConstants &pc = it.pc;
        const double ox = (0.5 - it.ox) * 2.0 / gw - 1.0, oy = (0.5 - it.oy) * 2.0 / gh - 1.0;
        for (int c = 0; c < 4; c++) {
            pc.cx[c] = (float)(it.a[0][c] * 2.0 / gw + it.a[3][c] * ox);
            pc.cy[c] = (float)(it.a[1][c] * 2.0 / gh + it.a[3][c] * oy);
            pc.cz[c] = (float)(it.a[2][c] * it.zscale);
            pc.cw[c] = (float)it.a[3][c];
        }
        pc.mode[0] = test_variant;  // diagnostic only (native_shaders.hlsl shadow_ps)
        pc.mode[1] = view_xy;
        pc.mode[2] = view_wh;
        pc.mode[3] = geo;
        batch::BatchItemMeta meta{};
        meta.item_index = idx;
        meta.pipe_id = it.pipeline;
        meta.mega_page = it.mesh->mega_page;
        std::memcpy(meta.pc_words, &pc, sizeof pc);
        meta.batch_eligible = (it.mesh->mega_page != ~0u && !it.mesh->mega_indices.empty());
        // Shadow volume pass 1 is purely additive/subtractive (B_ADD / B_REVSUB, no depth write),
        // so grouping identical (pipeline, mega_page, pc) chunks is mathematically commutative.
        meta.opaque_reorderable = meta.batch_eligible;
        meta.key_hash = batch::compute_batch_key_hash(meta);
        g_r.batch_meta.push_back(meta);
    }
    flush_mega_vb_dirty();
    batch::build_draw_batches(g_r.batch_meta, g_r.batch_runs, g_r.batch_scratch);
    uint32_t sh_merged_indices = 0;
    for (const auto &run : g_r.batch_runs) {
        if (!run.merged) continue;
        for (uint32_t k = 0; k < run.count; ++k)
            sh_merged_indices += (uint32_t)g_r.shadow_pending[g_r.batch_meta[run.first_meta + k].item_index].mesh->mega_indices.size();
    }
    Renderer::BatchIbSlot *sh_ib = sh_merged_indices ? acquire_batch_ib_slot(sh_merged_indices) : nullptr;
    const uint32_t sh_ib_start = sh_ib ? sh_ib->cursor : 0;
    g_r.merged_slices.assign(g_r.batch_runs.size(), {});
    if (sh_ib && sh_merged_indices) {
        auto *dst = static_cast<uint32_t *>(sh_ib->mapped);
        for (size_t ri = 0; ri < g_r.batch_runs.size(); ++ri) {
            const auto &run = g_r.batch_runs[ri];
            if (!run.merged) continue;
            uint32_t total = 0;
            for (uint32_t k = 0; k < run.count; ++k)
                total += (uint32_t)g_r.shadow_pending[g_r.batch_meta[run.first_meta + k].item_index].mesh->mega_indices.size();
            if (sh_ib->cursor + total > sh_ib->capacity_indices) continue;
            const uint32_t first_idx = sh_ib->cursor;
            uint32_t off = first_idx;
            for (uint32_t k = 0; k < run.count; ++k) {
                const auto &mi = g_r.shadow_pending[g_r.batch_meta[run.first_meta + k].item_index].mesh->mega_indices;
                std::memcpy(dst + off, mi.data(), mi.size() * sizeof(uint32_t));
                off += (uint32_t)mi.size();
            }
            sh_ib->cursor = off;
            g_r.merged_slices[ri] = {first_idx, total, true};
        }
        flush_batch_ib_range(*sh_ib, sh_ib_start, sh_ib->cursor);
    }
    const plume::RenderBuffer *sh_bound_vb = nullptr;
    const plume::RenderBuffer *sh_bound_ib = nullptr;
    for (size_t ri = 0; ri < g_r.batch_runs.size(); ++ri) {
        const auto &run = g_r.batch_runs[ri];
        const auto &slice = g_r.merged_slices[ri];
        const Item &it0 = g_r.shadow_pending[g_r.batch_meta[run.first_meta].item_index];
        if (it0.pipeline != bound) {
            cl->setPipeline(g_r.scene.pipeline(it0.pipeline));
            bound = it0.pipeline;
        }
        if (slice.valid) {
            const auto &pg = g_r.mega_vb_pages[it0.mesh->mega_page];
            if (sh_bound_vb != pg.buf.get()) {
                const plume::RenderVertexBufferView vbv(pg.buf->at(0), pg.capacity_verts * sizeof(Vertex));
                const plume::RenderInputSlot slot(0, sizeof(Vertex));
                cl->setVertexBuffers(0, &vbv, 1, &slot);
                sh_bound_vb = pg.buf.get();
            }
            if (sh_bound_ib != sh_ib->buf.get()) {
                const plume::RenderIndexBufferView ibv(sh_ib->buf->at(0), sh_ib->capacity_indices * sizeof(uint32_t),
                                                       plume::RenderFormat::R32_UINT);
                cl->setIndexBuffer(&ibv);
                sh_bound_ib = sh_ib->buf.get();
            }
            cl->setGraphicsPushConstants(0, &it0.pc, 0, sizeof it0.pc);
            cl->drawIndexedInstanced(slice.index_count, 1, slice.first_index, 0, 0);
            sh_draws++;
            for (uint32_t k = 0; k < run.count; ++k) {
                const Item &it = g_r.shadow_pending[g_r.batch_meta[run.first_meta + k].item_index];
                FrameStats &fs = g_frames[it.p.frame];
                fs.recorded++;
                fs.drawn++;
                fs.k_drawn[KIND_SHADOW]++;
            }
        } else {
            for (uint32_t k = 0; k < run.count; ++k) {
                const Item &it = g_r.shadow_pending[g_r.batch_meta[run.first_meta + k].item_index];
                cl->setGraphicsPushConstants(0, &it.pc, 0, sizeof it.pc);
                const GpuMesh &m = *it.mesh;
                bind_indexed_mesh(*cl, *m.buf, (uint32_t)(m.cpu->vertices.size() * sizeof(Vertex)), m.index_offset,
                                  (uint32_t)(m.cpu->indices.size() * sizeof(uint32_t)), m.vertex_offset);
                sh_bound_vb = sh_bound_ib = nullptr;
                cl->drawIndexedInstanced((uint32_t)m.cpu->indices.size(), 1, 0, 0, 0);
                sh_draws++;
                FrameStats &fs = g_frames[it.p.frame];
                fs.recorded++;
                fs.drawn++;
                fs.k_drawn[KIND_SHADOW]++;
            }
        }
    }
    g_r.r02b_shadow_items_total += g_r.batch_meta.size();
    g_r.r02b_shadow_draws_total += sh_draws;
    g_r.r02b_win_shadow_items += g_r.batch_meta.size();
    g_r.r02b_win_shadow_draws += sh_draws;
    g_r.prof_shadow_us += platform_time_us() - t_sh0;
    cl->setFramebuffer(nullptr);

    // Pass 2: composite onto the main colour (0x362E70)
    // diagnostic: EOD_NATIVE_SHADOW_OFF=1 no composite, =2 white mask (A/B against the replay's nortt mask)
    static const int shadow_off = std::getenv("EOD_NATIVE_SHADOW_OFF") ? std::atoi(std::getenv("EOD_NATIVE_SHADOW_OFF")) : 0;
    if (intensity > 0 && shadow_off != 1) {
        plume::RenderTextureBarrier in2[2] = {plume::RenderTextureBarrier(smask, plume::RenderTextureLayout::SHADER_READ),
                                              plume::RenderTextureBarrier(color, plume::RenderTextureLayout::COLOR_WRITE)};
        cl->barriers(plume::RenderBarrierStage::GRAPHICS, in2, 2);
        auto &cfb = g_r.framebuffers[{s.color, 0}];
        if (!cfb) {
            const plume::RenderTexture *ca[1] = {color};
            cfb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(ca, 1, nullptr));
        }
        cl->setFramebuffer(cfb.get());
        cl->setViewports(plume::RenderViewport(0, 0, (float)s.width, (float)s.height));
        cl->setGraphicsPipelineLayout(g_r.scene.layout());
        if (g_r.scene.dynamic_depth_bias()) cl->setDepthBias(0.0f, 0.0f, 0.0f);
        // no depth, RGB write mask (0x7), no cull
        cl->setPipeline(g_r.scene.pipeline((shadow_off == 2 ? B_OPAQUE : B_SHADOW) | (0x7u << 8)));
        cl->setGraphicsDescriptorSet(texture_set(&g_r.shadow_mask, 2 | 4), 0);
        PushConstants cpc{};
        cpc.cx[0] = 1.0f; cpc.cy[1] = 1.0f; cpc.cz[2] = 1.0f; cpc.cw[3] = 1.0f;
        cpc.light[0] = (float)intensity;  // TEXA.TA0 = *0x4D8BF8
        cpc.mode[0] = shadow_off == 2 ? 1u : 0u;  // =2: shadow pixels painted white (diagnostic)
        cpc.mode[1] = view_xy;
        cpc.mode[2] = view_wh;
        cpc.mode[3] = geo | S_COMPOSITE;
        cl->setGraphicsPushConstants(0, &cpc, 0, sizeof cpc);
        // the strips cover the view (0x362E70: x from vx - 0.9375, 32 pixels each)
        const int32_t x0 = std::max({0, comp_sc[0], vx}) * sc, y0 = std::max({0, comp_sc[1], vy}) * sc;
        const int32_t x1 = std::min({(int32_t)gw, comp_sc[2] + 1, vx + vw}) * sc;
        const int32_t y1 = std::min({(int32_t)gh, comp_sc[3] + 1, vy + vh}) * sc;
        cl->setScissors(plume::RenderRect(x0, y0, std::max(x0, x1), std::max(y0, y1)));
        bind_indexed_mesh(*cl, *g_r.quad_buf, 4 * sizeof(Vertex), 4 * sizeof(Vertex), 6 * sizeof(uint32_t));
        cl->drawIndexedInstanced(6, 1, 0, 0, 0);
        sh_draws++;
        cl->setFramebuffer(nullptr);
    }
    gpu_timer_end((VkCommandBuffer)s.cmd, gpu_q, sh_draws);
    plume::RenderTextureBarrier out[2] = {plume::RenderTextureBarrier(color, plume::RenderTextureLayout::GENERAL),
                                          plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::GENERAL)};
    cl->barriers(plume::RenderBarrierStage::GRAPHICS | plume::RenderBarrierStage::COPY, out, 2);
    vl->vk = own;
    gs::hw::native_end();
    g_r.shadow_pending.clear();
}

// ---- stage R6 at flush ----------------------------------------------------------------------
// Both looks: this frame's sun (the world light of a lit queue object: the VU1 vf12 source) and the
// sky colours (the texture the table tags `sky`), so a toggle has them at once.
void r6_observe(const Item &it) {
    if (it.p.kind == KIND_QUEUE && it.mesh && !it.mesh->cpu->vertices.empty() && it.mesh->cpu->vertices[0].n[3] != 0) {
        const double l = std::sqrt((double)it.p.light[0] * it.p.light[0] + (double)it.p.light[1] * it.p.light[1] +
                                   (double)it.p.light[2] * it.p.light[2]);
        if (l > 1e-6) {
            for (int c = 0; c < 3; c++) g_sun_world[c] = (float)(it.p.light[c] / l), g_sun_col[c] = it.p.colour_a[c];
        }
    }
    if (it.tex && it.tex->mat >= 0 && (it.tex->sky_top | it.tex->sky_hor)) {
        g_sky_top = it.tex->sky_top, g_sky_hor = it.tex->sky_hor;
        g_sky_seen = true;
    }
}

uint32_t oct_encode(double x, double y, double z) {
    const double s = std::fabs(x) + std::fabs(y) + std::fabs(z);
    if (s < 1e-12) return 0x7FF7FFu;  // (0, 0, 1)
    double u = x / s, v = y / s;
    if (z < 0) {
        const double nu = (1.0 - std::fabs(v)) * (u >= 0 ? 1 : -1), nv = (1.0 - std::fabs(u)) * (v >= 0 ? 1 : -1);
        u = nu, v = nv;
    }
    const uint32_t a = (uint32_t)std::lround((u * 0.5 + 0.5) * 4095.0), b = (uint32_t)std::lround((v * 0.5 + 0.5) * 4095.0);
    return a | b << 12;
}

uint32_t vfx_fade_mode(const Item &it, const PushConstants &pc) {
    const uint32_t key = it.pipeline, sf = (key >> 16) & 3, df = (key >> 18) & 3, op = (key >> 20) & 3;
    const bool c_src = !(key & K_CDST) && !(pc.mode[0] & M_CFIX);
    if (df == 1 && sf != 0 && (op == 0 || op == 2)) return 2;
    if (c_src && op == 0 && sf == 2 && df == 3) return 1;
    if (c_src && op == 0 && sf == 3 && df == 2) return 3;
    return 0;
}

// The Modern push constants of an item (native_modern.hlsl header): everything the game decides
// (blend, tests, alpha, fog, FIX) stays as the Classic item has it.
bool has_authored_paint(const Item &it) {
    return it.p.kind == KIND_QUEUE && (it.pc.mode[0] & M_SPEC) &&
           it.p.livery_id && it.tex && it.tex->replacement_id == it.p.livery_id &&
           (it.tex->paint_material_bits & 0x40000000u) != 0;
}

void modern_patch(const Item &it, const PushConstants &pc, PushConstants &out) {
    out = pc;
    // Modern uses hardware samplers. Classic packs log2(texture width) into bits 12..15.
    // Remove its sampler fields before assigning any Modern-only shader flags.
    out.mode[0] &= 0xFFFu | M_FAILED;
    if ((it.pipeline & 0xF00u) == 0) {
        // Depth-only pass (colour write mask 0): keep alpha test / M_SPEC alpha intact, skip PBR/sky work.
        if (pc.mode[0] & M_SPEC) {
            float hz;
            std::memcpy(&hz, &pc.mode[3], 4);
            const uint32_t pk = ((uint32_t)pc.ambient[3] & 0xFFu) | oct_encode(pc.light[3], pc.diffuse[3], hz) << 8;
            std::memcpy(&out.ambient[3], &pk, 4);
        }
        out.mode[2] = (pc.mode[2] & 0xFFFFu) | (C_UNLIT << 27);
        return;
    }
    if (pc.mode[0] & M_SPEC) {
        // the Classic highlight alpha (VU1 0x948 with the game's q17 half vector, guardrail rows 4/5):
        // light.w / diffuse.w / mode.w are reused for the sky below, so the half vector goes into
        // ambient.w bits 8..31 (octahedral 12 + 12) next to the ITOP alpha in bits 0..7
        float hz;
        std::memcpy(&hz, &pc.mode[3], 4);
        const uint32_t pk = ((uint32_t)pc.ambient[3] & 0xFFu) | oct_encode(pc.light[3], pc.diffuse[3], hz) << 8;
        std::memcpy(&out.ambient[3], &pk, 4);
    }
    const uint32_t kind = it.p.kind;
    if (kind == KIND_HUD || kind == KIND_COCKPIT) {
        // Keep exact multi-pass retail sRGB & subtractive shadow blending for 2D HUD and 2D Cockpit overlays!
        out.mode[0] |= M_HUD_2D;
        out.mode[2] = (pc.mode[2] & 0xFFFFu) | (C_UNLIT << 27);
        return;
    }
    const bool surface = kind == KIND_QUEUE || kind == KIND_WORLD || kind == KIND_WATER;
    uint32_t cls = C_UNLIT, metal = 0, rough = 12, em = 0, height = 0, rec = 0;
    if (it.tex && it.tex->mat >= 0) {
        const Material &m = g_mats[(size_t)it.tex->mat];
        if (m.cls >= C_VFX_FIRE && m.cls <= C_VFX_SPARK &&
            (kind == KIND_PARTICLE || kind == KIND_SPRITE || kind == KIND_IMMEDIATE || kind == KIND_QUEUE)) {
            // Modern-only GPU procedural fire, smoke & sparks (stage R6 A2)
            cls = m.cls;
            metal = (kind == KIND_SPRITE && it.p.pass >= 2 && it.p.pass <= 8) ? it.p.pass : 1u;  // atlas grid dim
            height = (kind == KIND_PARTICLE || kind == KIND_SPRITE) ? 1u : 0u;                   // radial quad mask
            // how the game's GS blend fades this card (stage R6 A5, guardrail 7): 1 by the source
            // alpha (Cs C + Cd (1 - C)), 2 by the source colour (Cd kept whole), 3 inverse (Cs (1 - C)
            // + Cd C, C -> 1); 0 no fade: an opaque, FIX or destination-alpha blend has no coverage
            // the shader can lower, so it is drawn exactly as Classic (masking it made the blocks)
            {
                const uint32_t key = it.pipeline, sf = (key >> 16) & 3, df = (key >> 18) & 3, op = (key >> 20) & 3;
                rough = vfx_fade_mode(it, pc);
                static const bool vlog = std::getenv("EOD_VFX_LOG") != nullptr;
                static std::unordered_set<uint64_t> seen;
                const uint64_t sig = (uint64_t)m.cls | (uint64_t)kind << 4 | (uint64_t)(sf | df << 2 | op << 4) << 8 |
                                     (uint64_t)((key & K_CDST) ? 1 : 0) << 14 | (uint64_t)((pc.mode[0] & M_CFIX) ? 1 : 0) << 15 |
                                     (uint64_t)((pc.mode[0] & M_ATE) ? 1 : 0) << 16 | (uint64_t)rough << 17;
                if (vlog && seen.insert(sig).second && seen.size() <= 64)
                    std::fprintf(stderr, "[r6] vfx class %u kind %u blend sf %u df %u op %u cdst %d cfix %d ate %d -> fade %u (record %d)\n",
                                 m.cls, kind, sf, df, op, (key & K_CDST) ? 1 : 0, (pc.mode[0] & M_CFIX) ? 1 : 0,
                                 (pc.mode[0] & M_ATE) ? 1 : 0, rough, it.tex->mat);
            }
            rec = 1;
            out.mode[2] = (pc.mode[2] & 0xFFFFu) | metal << 16 | rough << 20 | em << 24 | height << 25 | rec << 26 | cls << 27;
            const float t_sec = (float)(g_r.vb % 60000ull) / 60.0f;
            std::memcpy(&out.mode[3], &t_sec, 4);
            if (!it.second) g_draws_vfx[cls - C_VFX_FIRE]++;
            return;
        }
    }
    if (surface && it.tex) {
        cls = C_GENERIC;
        if (it.tex->mat >= 0) {
            const Material &m = g_mats[(size_t)it.tex->mat];
            if (m.surface == "sky") out.mode[0] |= M_SKY_FAR;
            cls = m.cls, metal = m.metal4, rough = m.rough4, em = m.emissive, height = m.height, rec = 1;
        } else if (kind == KIND_WATER) {
            cls = C_WATER, rough = 2;
        }
    }
    if (has_authored_paint(it)) {
        // The injecter's texture is not registered in the stock texture database.
        // Preserve authored finish data and use the Modern body/scene-lighting path.
        const uint32_t bits = it.tex->paint_material_bits;
        cls = C_PAINT;
        metal = ((((bits >> 21) & 31u) * 15u) + 15u) / 31u;
        rough = ((((bits >> 16) & 31u) * 15u) + 15u) / 31u;
        em = height = 0;
        rec = 1;
        out.mode[0] |= kAuthoredPaint | (((bits >> 26) & 15u) << 18) | ((bits & 3u) << 22);
        if(it.tex->stock_map) out.mode[0] |= 1u<<24;
    }
    if (kind == KIND_FLARE || em != 0) out.mode[0] |= M_EMISSIVE_HDR;
    out.mode[2] = (pc.mode[2] & 0xFFFFu) | metal << 16 | rough << 20 | em << 24 | height << 25 | rec << 26 | cls << 27;
    const float *M = it.p.model;  // row-major 3x4, model -> world
    double det = 0;
    for (int c = 0; c < 3; c++) det += std::fabs((double)M[c]) + std::fabs((double)M[4 + c]) + std::fabs((double)M[8 + c]);
    const bool has_m = det > 1e-9;
    const bool prelit = it.mesh && !it.mesh->cpu->vertices.empty() && it.mesh->cpu->vertices[0].n[3] == 0;
    // daylight (guardrail 4): the sky texture's mean is not the sky the game draws (night skies are
    // modulated down); the game's horizon is its FOGCOL. Sky light and the prelit sun are scaled by
    // FOGCOL / sky-horizon luminance (1 by day, where the fog matches the horizon).
    const uint32_t fog = it.p.fogcol & 0xFFFFFF;
    static bool cached_sky_valid = false, cached_sky_seen = false;
    static uint32_t cached_in_top = 0, cached_in_hor = 0, cached_in_fog = 0;
    static uint32_t cached_top = 0, cached_hor = 0;
    static double cached_day = 1.0;
    if (!cached_sky_valid || cached_sky_seen != g_sky_seen || cached_in_top != g_sky_top ||
        cached_in_hor != g_sky_hor || cached_in_fog != fog) {
        cached_sky_valid = true;
        cached_sky_seen = g_sky_seen;
        cached_in_top = g_sky_top;
        cached_in_hor = g_sky_hor;
        cached_in_fog = fog;
        if (!g_sky_seen) {
            cached_top = cached_hor = fog;
            cached_day = 1.0;
        } else {
            auto lum8 = [](uint32_t c) { return 0.2126 * (c & 0xFF) + 0.7152 * (c >> 8 & 0xFF) + 0.0722 * (c >> 16 & 0xFF); };
            cached_day = std::min(1.0, lum8(fog) / std::max(1.0, lum8(g_sky_hor)));
            auto scale = [](uint32_t c, double d) {
                uint32_t r = 0;
                for (int k = 0; k < 3; k++) r |= (uint32_t)((c >> (8 * k) & 0xFF) * d + 0.5) << (8 * k);
                return r;
            };
            cached_top = scale(g_sky_top, cached_day);
            cached_hor = scale(g_sky_hor, cached_day);
        }
    }
    const uint32_t top = cached_top, hor = cached_hor;
    const double day = cached_day;
    const auto *authored = it.p.editor_environment && surface && cls != C_UNLIT && !em ? environment_override() : nullptr;
    if (authored) {
        out.mode[2] |= kAuthoredEnvironment;
        static const bool trace = std::getenv("EOD_ENV_TRACE") != nullptr;
        static bool traced = false;
        if (trace && !traced) {
            traced = true;
            std::fprintf(stderr, "[environment] native world draw with authored lighting and fog for %s\n", authored->track.c_str());
        }
    }
    if (prelit || authored) {
        for (int c = 0; c < 3; c++) {
            double l = 0;
            for (int r = 0; r < 3; r++) {
                const float axis = authored ? authored->sun_dir[r] : g_sun_world[r];
                l += (double)(has_m ? M[r * 4 + c] : (r == c ? 1.0f : 0.0f)) * axis;
            }
            out.light[c] = (float)l;
            out.diffuse[c] = authored ? authored->sun_color[c] * 128.0f : (float)(g_sun_col[c] * day);
        }
    }
    std::memcpy(&out.light[3], &top, 4);
    std::memcpy(&out.diffuse[3], &hor, 4);
    // world up is -y: the game's sun (vf12 source, pointing to the light) has y < 0 by day (Dundas
    // day run: -0.857), so the GS world is y-down
    const double ux = has_m ? -M[4] : 0, uy = has_m ? -M[5] : -1, uz = has_m ? -M[6] : 0;  // M^T (0, -1, 0)
    out.mode[3] = oct_encode(ux, uy, uz);
    // The upper byte is free on model draws. Effect pipelines pack their clock here instead.
    static const bool relight = !std::getenv("EOD_MODERN_STOCK_MATERIALS") ||
                                *std::getenv("EOD_MODERN_STOCK_MATERIALS") != '0';
    if (relight && !authored && !em && it.tex && it.tex->mat >= 0) {
        const auto &material = g_mats[size_t(it.tex->mat)];
        const bool ground = kind == KIND_WORLD && material.stock == STOCK_DIRT;
        const bool car = kind == KIND_QUEUE && (material.stock == STOCK_PAINT || material.stock == STOCK_RUBBER);
        if (ground || car) {
            out.mode[3] |= uint32_t(material.stock) << 24;
            if (it.tex->stock_map) out.mode[3] |= 1u << 26;
            static const bool trace = std::getenv("EOD_STOCK_MATERIAL_TRACE") != nullptr;
            static std::unordered_set<int32_t> seen;
            if (trace && seen.insert(it.tex->mat).second)
                std::fprintf(stderr, "[stock-material] %s %s kind=%u\n", material.id.c_str(),
                             material.surface.c_str(), kind);
        }
    }
}

enum VfxProfile : uint32_t {
    VFX_LEGACY, VFX_FIRE, VFX_SMOKE, VFX_EXHAUST, VFX_EMBER
};
constexpr uint32_t kVfxProfileShift = 22;
constexpr uint32_t kVfxProfileMask = 7u << kVfxProfileShift;
constexpr uint32_t kVfxVolumeActive = 1u << 31;  // sign bit of the nonnegative VFX clock

VfxProfile vfx_profile(const Item &it) {
    static const char *const volume_env = std::getenv("EOD_MODERN_VFX_VOLUME");
    if ((volume_env && *volume_env == '0') || !it.tex || it.tex->mat < 0 || !it.mesh ||
        (it.pipeline & 0xC0) != 0x80 || !(it.pipeline & 0x700))
        return VFX_LEGACY;
    const uint32_t compare = (it.pipeline >> 4) & 3;
    if (compare != 1 && compare != 2) return VFX_LEGACY;
    const Material &mat = g_mats[(size_t)it.tex->mat];
    const bool billboard = it.p.kind == KIND_PARTICLE || it.p.kind == KIND_SPRITE;
    if (mat.cls == C_VFX_SMOKE && billboard) return VFX_SMOKE;
    if (mat.cls == C_VFX_FIRE && (billboard || it.p.kind == KIND_IMMEDIATE)) {
        // RACE.RES exhaust assets loaded through the retail texture group at 0x3DC070.
        if (mat.id == "T2004" || mat.id == "T2005" || mat.id == "T2006") return VFX_EXHAUST;
        return VFX_FIRE;
    }
    if (it.p.kind == KIND_IMMEDIATE && it.mesh->cpu->has_spark_age && mat.id == "T2097" && mat.cls == C_VFX_SPARK)
        return VFX_EMBER;
    return VFX_LEGACY;
}

VfxProfile vfx_payload_profile(const PushConstants &pc) {
    const uint32_t cls = (pc.mode[2] >> 27) & 15;
    return cls >= C_VFX_FIRE && cls <= C_VFX_SPARK && (pc.mode[3] & kVfxVolumeActive)
        ? (VfxProfile)((pc.mode[2] & kVfxProfileMask) >> kVfxProfileShift) : VFX_LEGACY;
}

// Called after modern_patch and the instance budget check. Skip the scene
// snapshot whenever the draw will use the original R6 VFX shader behavior.
bool vfx_needs_scene_depth(const PushConstants &modern_pc) {
    static const char *const depth_env = std::getenv("EOD_MODERN_VFX_DEPTH");
    return (!depth_env || *depth_env != '0') && vfx_payload_profile(modern_pc) != VFX_LEGACY;
}

bool prepare_vfx(const Item &it, PushConstants &pc) {
    const uint32_t cls = (pc.mode[2] >> 27) & 15;
    if (cls < C_VFX_FIRE || cls > C_VFX_SPARK || !(pc.mode[2] & (3u << 20))) return false;
    const VfxProfile profile = vfx_profile(it);
    if (profile == VFX_LEGACY) return false;
    const bool billboard = it.p.kind == KIND_PARTICLE || it.p.kind == KIND_SPRITE;
    if (g_vfx_volume_this_vb >= kMaxVfxVolumeDrawsPerVblank) {
        g_vfx_budget_fallbacks++;
        return false;
    }
    if (billboard) {
        const uint32_t count = (uint32_t)it.mesh->cpu->billboards.size();
        if (!it.mesh->billboard_offset || count > kMaxEffectBillboardsPerVblank - g_vfx_billboards_this_vb) {
            g_vfx_budget_fallbacks++;
            return false;
        }
        g_vfx_billboards_this_vb += count;
        g_vfx_billboard_peak = std::max(g_vfx_billboard_peak, g_vfx_billboards_this_vb);
        std::copy_n(it.p.rotation, 3, pc.light);
        std::copy_n(it.p.rotation + 3, 3, pc.diffuse);
        pc.light[3] = it.p.kind == KIND_PARTICLE ? 1.0f : 0.0f;
    }
    g_vfx_volume_this_vb++;
    pc.mode[2] = (pc.mode[2] & ~kVfxProfileMask) | ((uint32_t)profile << kVfxProfileShift);
    // Effect animation shares the EE-submitted frame across camera projections.
    const float time = (float)(it.p.frame % 60000ull) / 60.0f;
    std::memcpy(&pc.mode[3], &time, sizeof time);
    pc.mode[3] |= kVfxVolumeActive;
    static const bool trace = std::getenv("EOD_VFX_LOG") != nullptr;
    static std::unordered_set<uint64_t> reported;
    const uint64_t identity = (uint64_t)it.tex->mat << 5 | (it.p.kind & 15u) << 1 | it.second;
    if (trace && reported.size() < 64 && reported.insert(identity).second) {
        std::fprintf(stderr, "[r6] volume VFX material %s profile %u kind %u fade %u, "
                     "EE frame %llu, scissor %d %d %d %d\n",
                     g_mats[(size_t)it.tex->mat].id.c_str(), profile, it.p.kind, (pc.mode[2] >> 20) & 3u,
                     (unsigned long long)it.p.frame, it.sc[0], it.sc[1], it.sc[2], it.sc[3]);
    }
    return billboard;
}

// A/B switches for the two color consumers. Soft particles use their own VFX switch.
bool scene_reflections_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("EOD_MODERN_REFLECTIONS");
        return !value || value[0] != '0';
    }();
    return enabled;
}

bool scene_water_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("EOD_MODERN_WATER");
        return !value || value[0] != '0';
    }();
    return enabled;
}

bool scene_capture_log() {
    static const bool enabled = std::getenv("EOD_NATIVE_SCENE_INPUT_LOG") != nullptr;
    return enabled;
}

void invalidate_scene_inputs() {
    for (auto &view : g_r.scene_views) {
        view.world_drawn = false;
        view.blocked = false;
        for (auto &snapshot : view.inputs)
            if (snapshot) snapshot->captured = false;
    }
}

SceneView *scene_view(const Item &it, const Target &tg, const gs::hw::NativeSurfaces &s, bool world) {
    if (!tg.depth || tg.fbp != 0x1180 || tg.fbw != 10 || tg.fpsm != gs::PSMCT32 ||
        tg.zbp != 0x2300 || tg.zpsm != gs::PSMZ16S || tg.rows > 448) return nullptr;
    // The exact-copy fallback is bounded to the same 2x footprint as the
    // normal downsampled images. Unsupported high-scale inputs keep base shading.
    if (!g_r.scene_blit && s.scale > 2) return nullptr;
    if (g_r.scene_frame != it.p.frame) {
        invalidate_scene_inputs();
        g_r.scene_frame = it.p.frame;
    }
    // Match the same projection and scissor used to draw this view. The GS
    // viewport center in screen_matrix is relative to XYOFFSET's 640x448 origin.
    const float *viewport = it.p.viewport;
    const float left = viewport[0] + 1727.9375f - it.ox;
    const float top = viewport[1] + 1823.9375f - it.oy;
    const float right = left + viewport[2], bottom = top + viewport[3];
    if (!(left >= -1.0f && top >= -1.0f && right <= s.gs_width + 1.0f && bottom <= s.gs_height + 1.0f &&
          viewport[2] >= 16.0f && viewport[3] >= 16.0f && it.p.near_z > 0.0f && it.p.far_z > it.p.near_z &&
          it.p.fov_scale > 0.0f && it.p.aspect > 0.0f && std::isfinite(it.p.far_z) &&
          std::isfinite(it.p.fov_scale) && std::isfinite(it.p.aspect)))
        return nullptr;
    const int32_t scale = s.scale;
    const SceneRect rect = {
        std::max({0, it.sc[0], int32_t(std::lround(left))}) * scale,
        std::max({0, it.sc[1], int32_t(std::lround(top))}) * scale,
        std::min({int32_t(s.gs_width), it.sc[2] + 1, int32_t(std::lround(right))}) * scale,
        std::min({int32_t(s.gs_height), int32_t(tg.rows), it.sc[3] + 1, int32_t(std::lround(bottom))}) * scale};
    if (rect[2] <= rect[0] || rect[3] <= rect[1]) return nullptr;
    SceneView *free = nullptr;
    SceneView *same_rect = nullptr;
    for (auto &view : g_r.scene_views) {
        if (view.world_drawn) {
            if (view.rect == rect && view.target == tg && view.ox == it.ox && view.oy == it.oy &&
                view.color_source == s.color && view.depth_source == s.depth &&
                view.color_ownership == s.color_ownership && view.depth_ownership == s.depth_ownership &&
                same_modern_scene_camera(view.camera, it.p) && view.camera.w_scale == it.p.w_scale)
                return view.blocked ? nullptr : &view;
            // Different cameras sharing an overlapping rectangle cannot make
            // each other's depth safe, even when both are drawn in one frame.
            if (rect[0] < view.rect[2] && view.rect[0] < rect[2] &&
                rect[1] < view.rect[3] && view.rect[1] < rect[3]) {
                if (world) view.blocked = true;
                return nullptr;
            }
        } else {
            if (!free) free = &view;
            if (view.rect == rect) same_rect = &view;
        }
    }
    if (same_rect) free = same_rect;
    if (!world || !free) return nullptr;
    free->rect = rect;
    free->target = tg;
    free->color_source = s.color;
    free->depth_source = s.depth;
    free->color_ownership = s.color_ownership;
    free->depth_ownership = s.depth_ownership;
    free->camera = it.p;
    free->ox = it.ox;
    free->oy = it.oy;
    free->world_drawn = true;
    return free;
}

SceneStage scene_surface_stage(const Item &it) {
    if (!(it.pipeline & (7u << 8)) || !(it.pc.mode[0] & M_TME)) return SceneStage::Count;
    if (it.p.kind == KIND_WATER && scene_water_enabled()) return SceneStage::Water;
    if (it.p.kind != KIND_QUEUE || !scene_reflections_enabled() || !it.tex)
        return SceneStage::Count;
    if (has_authored_paint(it))
        return it.second ? SceneStage::Count : SceneStage::Reflection;
    if (it.tex->mat < 0) return SceneStage::Count;
    const auto &material = g_mats[size_t(it.tex->mat)];
    if (material.emissive) return SceneStage::Count;
    // Pass 2 (alpha-fail fringe, a < 96) on C_PAINT car bodies only draws 1-px alpha cutouts;
    // keep full SSR on Pass 1 C_PAINT, C_CHROME, C_GLASS, and C_WATER.
    if (it.second && material.cls == C_PAINT) return SceneStage::Count;
    return material.cls == C_PAINT || material.cls == C_CHROME || material.cls == C_GLASS
        ? SceneStage::Reflection : SceneStage::Count;
}

bool allocate_scene_input(SceneSnapshot &input, const SceneRect &rect, uint32_t w, uint32_t h,
                          const gs::hw::NativeSurfaces &s, bool color) {
    using namespace plume;
    if (color)
        input.color = g_r.dev->createTexture(RenderTextureDesc::Texture2D(w, h, 1, RenderFormat::R8G8B8A8_UNORM));
    input.depth = g_r.dev->createTexture(RenderTextureDesc::DepthTarget(w, h, RenderFormat::D32_FLOAT));
    const float data[] = {float(rect[0]), float(rect[1]), float(rect[2] - rect[0]), float(rect[3] - rect[1]),
                          float(w), float(h), float(s.width), float(s.height)};
    input.params = g_r.dev->createBuffer(RenderBufferDesc::UploadBuffer(sizeof data, RenderBufferFlag::CONSTANT));
    input.set = g_r.dev->createDescriptorSet(scene_input_desc());
    const auto valid_texture = [](const std::unique_ptr<RenderTexture> &t) {
        return t && static_cast<VulkanTexture *>(t.get())->imageView != VK_NULL_HANDLE;
    };
    if ((color && !valid_texture(input.color)) || !valid_texture(input.depth) || !input.params ||
        !static_cast<VulkanBuffer *>(input.params.get())->vk || !input.set ||
        !static_cast<VulkanDescriptorSet *>(input.set.get())->vk) return false;
    auto *mapped = input.params->map();
    if (!mapped) return false;
    std::memcpy(mapped, data, sizeof data);
    input.params->unmap();
    input.set->setTexture(0, color ? input.color.get() : g_r.white.tex.get(), RenderTextureLayout::SHADER_READ);
    input.set->setTexture(1, input.depth.get(), RenderTextureLayout::SHADER_READ);
    input.set->setSampler(2, g_r.samplers[1 | 2 | 4].get());
    input.set->setBuffer(3, input.params.get(), sizeof data);
    input.rect = rect;
    input.width = w;
    input.height = h;
    input.surface_width = s.width;
    input.surface_height = s.height;
    return true;
}

void copy_scene_input(plume::VulkanCommandList &cl, plume::RenderTexture &dst, plume::RenderTexture &src,
                      const SceneRect &rect, uint32_t w, uint32_t h, bool depth) {
    using namespace plume;
    if (int32_t(w) == rect[2] - rect[0] && int32_t(h) == rect[3] - rect[1]) {
        const RenderBox box(rect[0], rect[1], rect[2], rect[3]);
        cl.copyTextureRegion(RenderTextureCopyLocation::Subresource(&dst, 0),
                             RenderTextureCopyLocation::Subresource(&src, 0), 0, 0, 0, &box);
        return;
    }
    const auto aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageBlit region{};
    region.srcSubresource = region.dstSubresource = {aspect, 0, 0, 1};
    region.srcOffsets[0] = {rect[0], rect[1], 0};
    region.srcOffsets[1] = {rect[2], rect[3], 1};
    region.dstOffsets[1] = {int32_t(w), int32_t(h), 1};
    vkCmdBlitImage(cl.vk, static_cast<VulkanTexture &>(src).vk, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   static_cast<VulkanTexture &>(dst).vk, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region, VK_FILTER_NEAREST);
}

plume::RenderDescriptorSet *capture_scene_input(plume::VulkanCommandList &cl, plume::RenderFramebuffer &fb,
                                                 plume::RenderTexture &color, plume::RenderTexture &depth,
                                                 SceneView &view, SceneStage stage,
                                                 const gs::hw::NativeSurfaces &s, bool *broke_pass = nullptr) {
    using namespace plume;
    if (broke_pass) *broke_pass = false;
    const bool need_color = stage != SceneStage::Particles;
    auto &slot = view.inputs[size_t(stage)];
    if (slot && slot->captured) {
        // An alias or a resize within an EE frame invalidates this phase's
        // snapshot. Decline the effect until the next frame instead of recopying.
        return slot->color_source == s.color && slot->depth_source == s.depth ? slot->set.get() : nullptr;
    }
    const SceneCaptureExtent cap_ext = compute_scene_capture_extent(
        (uint32_t)(view.rect[2] - view.rect[0]), (uint32_t)(view.rect[3] - view.rect[1]),
        (uint32_t)std::max(1, s.scale), g_r.scene_blit);
    const uint32_t w = cap_ext.width;
    const uint32_t h = cap_ext.height;
    if (!slot || slot->rect != view.rect || slot->width != w || slot->height != h ||
        slot->surface_width != s.width || slot->surface_height != s.height) {
        auto next = std::make_unique<SceneSnapshot>();
        if (!allocate_scene_input(*next, view.rect, w, h, s, need_color)) return nullptr;
        if (slot) {
            Trash old{g_r.vb};
            old.scene_input = std::move(slot);
            g_r.trash.push_back(std::move(old));
        }
        slot = std::move(next);
    }
    cl.setFramebuffer(nullptr);
    const RenderTextureBarrier before[] = {
        {&depth, RenderTextureLayout::COPY_SOURCE}, {slot->depth.get(), RenderTextureLayout::COPY_DEST},
        {&color, RenderTextureLayout::COPY_SOURCE}, {slot->color.get(), RenderTextureLayout::COPY_DEST}};
    static_cast<RenderCommandList &>(cl).barriers(RenderBarrierStage::COPY, before, need_color ? 4 : 2);
    copy_scene_input(cl, *slot->depth, depth, view.rect, w, h, true);
    if (need_color) copy_scene_input(cl, *slot->color, color, view.rect, w, h, false);
    const RenderTextureBarrier after[] = {
        {&depth, RenderTextureLayout::DEPTH_WRITE}, {slot->depth.get(), RenderTextureLayout::SHADER_READ},
        {&color, RenderTextureLayout::COLOR_WRITE}, {slot->color.get(), RenderTextureLayout::SHADER_READ}};
    static_cast<RenderCommandList &>(cl).barriers(RenderBarrierStage::GRAPHICS, after, need_color ? 4 : 2);
    cl.setFramebuffer(&fb);
    if (broke_pass) *broke_pass = true;
    slot->captured = true;
    slot->color_source = s.color;
    slot->depth_source = s.depth;
    if (scene_capture_log()) {
        ++g_r.scene_captures[size_t(stage)];
        std::fprintf(stderr, "[scene-input] frame %llu stage %zu target %x depth %x view %d,%d-%d,%d copy %ux%u\n",
                     (unsigned long long)g_r.scene_frame, size_t(stage), view.target.fbp, view.target.zbp,
                     view.rect[0], view.rect[1], view.rect[2], view.rect[3], w, h);
    }
    return slot->set.get();
}

// A low-confidence record's draw: its screen box (0..1 of the GS frame), for the in-context crops
// (cropped from that vblank's screenshot). At most 12 lines per record.
void r6_lowconf(const Item &it, double gw, double gh) {
    if (!it.tex || it.tex->mat < 0 || !g_mats[(size_t)it.tex->mat].low || !it.mesh) return;
    // on the vblanks a --screenshot-every EOD_R6_LOWCONF_EVERY run saves (default 60)
    static const uint64_t every = std::getenv("EOD_R6_LOWCONF_EVERY") ? std::strtoull(std::getenv("EOD_R6_LOWCONF_EVERY"), nullptr, 0) : 60;
    uint32_t &n = g_low_seen[it.tex->mat];
    if (n >= 12 || (every && g_r.vb % every)) return;
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const Vertex &v : it.mesh->cpu->vertices) {
        double o[4];
        for (int r = 0; r < 4; r++) o[r] = it.a[r][0] * v.p[0] + it.a[r][1] * v.p[1] + it.a[r][2] * v.p[2] + it.a[r][3];
        if (o[3] <= 1e-6) continue;
        const double x = o[0] / o[3] - it.ox, y = o[1] / o[3] - it.oy;
        x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x), y1 = std::max(y1, y);
    }
    x0 = std::max(0.0, x0), y0 = std::max(0.0, y0), x1 = std::min(gw, x1), y1 = std::min(gh, y1);
    if (x1 - x0 < 4 || y1 - y0 < 4) return;
    n++;
    const Material &m = g_mats[(size_t)it.tex->mat];
    // key: blend class (bits 0..3) / generic blend; mode.x: TCC, TFX, ATE, ATST (the game's render state:
    // the in-context evidence tools/material_lowconf.py reads)
    std::fprintf(stderr, "[r6] lowconf %s %s conf %.2f vb %llu box %.4f %.4f %.4f %.4f key %08x mx %08x\n", m.id.c_str(),
                 m.surface.c_str(), m.conf, (unsigned long long)g_r.vb, x0 / gw, y0 / gh, x1 / gw, y1 / gh, it.pipeline,
                 it.pc.mode[0]);
}

// One instance record per participating draw, uploaded into a persistent pooled ring buffer.
bool bind_static_queue_projections(plume::RenderCommandList &cl, double gw, double gh) {
    static std::vector<scene::StaticQueueProjection> projections;
    projections.clear();
    for (const Item &it : g_r.pending) {
        if (!it.mesh || !it.mesh->buf || !uses_static_queue_projection(it.p, *it.mesh->cpu)) continue;
        double a[4][4];
        screen_matrix(it.p, a, true);
        scene::StaticQueueProjection p{};
        for (int c = 0; c < 4; ++c) {
            p.x[c] = (float)a[0][c];
            p.y[c] = (float)a[1][c];
            p.w[c] = (float)a[3][c];
        }
        p.viewport[0] = it.ox;
        p.viewport[1] = it.oy;
        p.viewport[2] = (float)(2.0 / gw);
        p.viewport[3] = (float)(2.0 / gh);
        projections.push_back(p);
    }
    if (projections.empty()) return false;

    const uint32_t bytes = (uint32_t)(projections.size() * sizeof(projections[0]));
    auto *chosen = (decltype(g_r.proj_pool)::value_type *)nullptr;
    for (auto &slot : g_r.proj_pool) {
        if (slot.vb == g_r.vb) {
            chosen = &slot;
            break;
        }
    }
    if (!chosen) {
        for (auto &slot : g_r.proj_pool) {
            if (slot.vb != ~0ull && slot.vb + 8 <= g_r.vb && slot.vb < g_r.first_uncompleted_vblank) {
                slot.vb = g_r.vb;
                slot.cursor = 0;
                chosen = &slot;
                break;
            }
        }
    }
    if (!chosen) {
        g_r.proj_pool.emplace_back();
        chosen = &g_r.proj_pool.back();
        chosen->vb = g_r.vb;
        chosen->cursor = 0;
    }
    uint32_t offset = (chosen->cursor + 15u) & ~15u;
    if (!chosen->buf || !chosen->mapped || offset + bytes > chosen->capacity) {
        const uint32_t new_cap = std::max<uint32_t>(bytes, std::max<uint32_t>(65536u, chosen->capacity * 2u));
        auto new_buf = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(new_cap, plume::RenderBufferFlag::VERTEX));
        void *new_mapped = new_buf ? new_buf->map() : nullptr;
        if (!new_mapped) {
            static const bool reported = [] {
                std::fprintf(stderr, "[native] Classic static queue projection upload failed\n");
                return true;
            }();
            (void)reported;
            return false;
        }
        if (chosen->buf) {
            if (chosen->mapped) chosen->buf->unmap();
            Trash retired{g_r.vb};
            retired.buf = std::move(chosen->buf);
            g_r.trash.push_back(std::move(retired));
        }
        chosen->buf = std::move(new_buf);
        chosen->mapped = new_mapped;
        chosen->capacity = new_cap;
        chosen->cursor = 0;
        offset = 0;
    }
    std::memcpy(static_cast<uint8_t *>(chosen->mapped) + offset, projections.data(), bytes);
    chosen->cursor = offset + bytes;
    const plume::RenderVertexBufferView view(chosen->buf->at(offset), bytes);
    const plume::RenderInputSlot slot(1, sizeof(scene::StaticQueueProjection),
                                     plume::RenderInputSlotClassification::PER_INSTANCE_DATA);
    cl.setVertexBuffers(1, &view, 1, &slot);
    return true;
}

void flush() {
    if (!g_r.shadow_pending.empty()) flush_shadows();
    if (g_r.pending.empty()) return;
    const Target &tg = g_r.target;
    gs::Env e{};
    e.fbp = tg.fbp, e.fbw = tg.fbw, e.fpsm_mem = tg.fpsm, e.zbp = tg.zbp, e.zpsm = tg.zpsm, e.scy1 = (int)tg.rows - 1;
    gs::hw::NativeSurfaces s{};
    auto *strip_fb = g_r.strip_framebuffer;
    if (strip_fb) {
        uint64_t color, depth;
        if (!gs::hw::native_cached_targets(e, color, depth, true) ||
            color != g_r.strip_color || depth != g_r.strip_depth)
            fatal("prepared world strip target changed before recording");
    }
    const uint64_t t_nb0 = platform_time_us();
    if (!gs::hw::native_begin(e, tg.depth, s)) {
        if (strip_fb) fatal("prepared world strip target became unavailable");
        if (std::any_of(g_r.pending.begin(), g_r.pending.end(), [](const Item &it) {
                return it.queue_omitted || it.queue_reference;
            }))
            fatal("prepared queue dent target became unavailable");
        for (const Item &it : g_r.pending) g_frames[it.p.frame].lost++;
        g_r.pending.clear();
        return;
    }
    if (strip_fb && (s.color != g_r.strip_color || s.depth != g_r.strip_depth))
        fatal("prepared world strip target changed before recording");
    g_r.prof_native_begin_us += platform_time_us() - t_nb0;
    ++g_r.prof_flushes;
    g_frames[g_r.pending.front().p.frame].flushes++;
    auto *vl = static_cast<plume::VulkanCommandList *>(g_r.list.get());
    plume::RenderCommandList *cl = vl;
    const VkCommandBuffer own = vl->vk;
    vl->vk = (VkCommandBuffer)s.cmd;
    record_uploads(cl);
    auto use_attachment = [](const plume::VulkanTexture *attachment) -> plume::RenderTexture * {
        auto *texture = const_cast<plume::VulkanTexture *>(attachment);
        texture->textureLayout = plume::RenderTextureLayout::GENERAL;
        texture->barrierStages = plume::RenderBarrierStage::GRAPHICS | plume::RenderBarrierStage::COPY;
        return texture;
    };
    auto *prepared = static_cast<plume::VulkanFramebuffer *>(strip_fb);
    plume::RenderTexture *color = prepared ? use_attachment(prepared->colorAttachments[0])
                                           : wrapper(s.color, s.width, s.height, false);
    plume::RenderTexture *depth = prepared ? use_attachment(prepared->depthAttachment)
                                           : s.depth ? wrapper(s.depth, s.width, s.height, true) : nullptr;
    plume::RenderTextureBarrier in[2] = {plume::RenderTextureBarrier(color, plume::RenderTextureLayout::COLOR_WRITE),
                                         plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::DEPTH_WRITE)};
    cl->barriers(plume::RenderBarrierStage::GRAPHICS, in, depth ? 2 : 1);
    const bool modern = g_config.plume_modern && !g_config.remaster_engine;  // stage R6: one look per flush; Remaster uses Classic 2D/UI path
    const bool capture_sun = decoupled_gi_active() && !g_r.draining_deferred_fx;
    if (g_vfx_budget_vb != g_r.vb) {
        g_vfx_budget_vb = g_r.vb;
        g_vfx_billboards_this_vb = 0;
        g_vfx_volume_this_vb = 0;
    }
    const uint32_t gpu_q = gpu_timer_begin((VkCommandBuffer)s.cmd, false, modern);
    uint32_t pass_draws = 0;
    auto *fb = strip_fb;
    if (!fb) {
        auto &cached = g_r.framebuffers[{s.color, s.depth}];
        if (!cached) {
            const plume::RenderTexture *ca[1] = {color};
            cached = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(ca, 1, depth));
        }
        fb = cached.get();
    }
    cl->setFramebuffer(fb);
    cl->setViewports(plume::RenderViewport(0, 0, (float)s.width, (float)s.height));
    if (native_only() && native_only_level() == 1) {
        auto cit = g_only_clears.find(tg.fbp);
        if (cit != g_only_clears.end()) {
            cl->setScissors(plume::RenderRect(0, 0, (int32_t)s.width, (int32_t)s.height));
            if (cit->second.color)
                cl->clearColor(0, plume::RenderColor(cit->second.r, cit->second.g, cit->second.b, cit->second.a));
            if (depth && cit->second.depth)
                cl->clearDepth(true, cit->second.z);
            g_only_clears.erase(cit);
            invalidate_scene_inputs();
        }
    }
    cl->setGraphicsPipelineLayout(g_r.scene.layout());
    const bool dyn_bias = g_r.scene.dynamic_depth_bias();
    if (dyn_bias) cl->setDepthBias(0.0f, 0.0f, 0.0f);
    uint8_t bound_bias = 0;
    auto apply_bias_tier = [&](uint8_t tier) {
        if (!dyn_bias || tier == bound_bias) return;
        bound_bias = tier;
        // Reversed-Z (D32_FLOAT, GREATER_EQUAL, clear 0.0f): positive bias pulls coplanar
        // overlays/decals toward the camera; clamp prevents distant bleed-through on steep slopes.
        if (tier == 2u)      cl->setDepthBias(8.0f, 2.5e-4f, 1.5f);  // alpha-blend decal/overlay
        else if (tier == 1u) cl->setDepthBias(4.0f, 2.5e-4f, 1.0f);  // additive overlay
        else                 cl->setDepthBias(0.0f, 0.0f, 0.0f);
    };
    auto classic_bias_tier = [](uint32_t kind, uint32_t key) -> uint8_t {
        if (kind != KIND_WORLD && kind != KIND_QUEUE) return 0u;
        const bool zwrite = (key & (1u << 6)) != 0;
        const bool ztest = (key & (1u << 7)) != 0;
        if (zwrite || !ztest) return 0u;
        if (key & K_GENERIC) {
            const uint32_t sf = (key >> 16) & 3u;
            const uint32_t df = (key >> 18) & 3u;
            const uint32_t op = (key >> 20) & 3u;
            if (op == 0u && sf == 1u && df == 0u) return 0u;  // opaque
            if (op == 0u && sf == 0u && df == 1u) return 0u;  // keep (no rgb write)
            if (op == 0u && df == 1u && (sf == 1u || sf == 2u)) return 1u;  // additive
            return 2u;  // alpha blend / decal
        }
        const uint32_t blend_cls = key & 15u;
        if (key & K_STRAIGHT_ALPHA) return 2u;
        if (blend_cls == B_OPAQUE || blend_cls == B_KEEP) return 0u;
        if (blend_cls == B_ADD) return 1u;
        return 2u;
    };
    if (modern) cl->setGraphicsDescriptorSet(g_r.environment_set.get(), 1);
    const double gw = s.gs_width, gh = s.gs_height;
    const double inv_gw2 = 2.0 / gw, inv_gh2 = 2.0 / gh;
    const int sc = s.scale;
    const bool static_projections = !modern && g_r.static_queue_projection &&
                                    bind_static_queue_projections(*cl, gw, gh);
    uint32_t static_projection_index = 0;
    uint64_t bound = ~0ull;
    plume::RenderDescriptorSet *bound_tex_set = nullptr;
    int32_t bound_sc[4] = {-1, -1, -1, -1};
    const plume::RenderBuffer *bound_mesh_buf = nullptr;
    uint64_t bound_mesh_idx_off = ~0ull;
    bool bound_was_billboard = false;
    PushConstants mpc;
    plume::RenderDescriptorSet *bound_scene_input = nullptr;
    const Item *last_scene_world = nullptr;
    static const bool frustum_cull_on = [] {
        const char *v = std::getenv("EOD_FRUSTUM_CULL");
        return !v || v[0] != '0';
    }();
    static std::vector<uint8_t> culled_flags;
    culled_flags.clear();
    if (frustum_cull_on && !g_r.pending.empty()) {
        bool any_world = false;
        for (const Item &cand : g_r.pending) {
            if (cand.p.kind == KIND_WORLD && cand.mesh && cand.mesh->buf &&
                cand.mesh->has_bounds && !cand.mesh->cpu->transient) {
                any_world = true;
                break;
            }
        }
        if (any_world) {
            EOD_TRACE_ZONE("plume_frustum_cull");
            culled_flags.assign(g_r.pending.size(), 0u);
            uint64_t tested = 0, culled = 0;
            for (size_t idx = 0; idx < g_r.pending.size(); ++idx) {
                const Item &cand = g_r.pending[idx];
                if (cand.p.kind != KIND_WORLD || !cand.mesh || !cand.mesh->buf ||
                    !cand.mesh->has_bounds || cand.mesh->cpu->transient)
                    continue;
                const double kx = (0.5 - cand.ox) * inv_gw2 - 1.0;
                const double ky = (0.5 - cand.oy) * inv_gh2 - 1.0;
                const double ws = cand.p.w_scale > 0 ? (double)cand.p.w_scale : 1.0;
                float cx[4], cy[4], cz[4], cw[4];
                for (int c = 0; c < 4; ++c) {
                    cx[c] = (float)((cand.a[0][c] * inv_gw2 + cand.a[3][c] * kx) * ws);
                    cy[c] = (float)((cand.a[1][c] * inv_gh2 + cand.a[3][c] * ky) * ws);
                    cz[c] = (float)(cand.a[2][c] * cand.zscale * ws);
                    cw[c] = (float)(cand.a[3][c] * ws);
                }
                const world_visibility::Frustum6 f =
                    world_visibility::frustum6_from_clip_rows(cx, cy, cz, cw);
                if (!f.valid) continue;
                ++tested;
                if (world_visibility::aabb_outside_frustum_simd(f, cand.mesh->bmin, cand.mesh->bmax)) {
                    culled_flags[idx] = 1u;
                    ++culled;
                }
            }
            if (tested) {
                g_r.frustum_tested_total += tested;
                g_r.frustum_culled_total += culled;
                r7_audit::add(r7_audit::Counter::FrustumTested, tested);
                if (culled) r7_audit::add(r7_audit::Counter::FrustumCulled, culled);
            }
        }
    }
    const auto detail_pol = eod_detail::policy(g_config.detail, g_config.draw_distance);
    uint64_t last_fs_frame = ~0ull;
    FrameStats *last_fs = nullptr;
    if (!modern) {
        // R0.2b Classic Fast Path: prepare surviving items, coalesce static world/car/prop VU1 chunks
        // via StaticMegaVB + FrameBatchIB while preserving exact culling, ordering, and AFAIL parity.
        const uint64_t t_prep0 = platform_time_us();
        static const bool no_runs = std::getenv("EOD_R5A2_OFF") && (std::strtoul(std::getenv("EOD_R5A2_OFF"), nullptr, 0) & 8);
        g_r.prepared_draws.clear();
        g_r.batch_meta.clear();
        g_r.prepared_draws.reserve(g_r.pending.size());
        g_r.batch_meta.reserve(g_r.pending.size());
        for (size_t item_idx = 0; item_idx < g_r.pending.size(); ++item_idx) {
            Item &it = g_r.pending[item_idx];
            if (it.p.frame != last_fs_frame) {
                last_fs_frame = it.p.frame;
                last_fs = &g_frames[last_fs_frame];
            }
            FrameStats &fs = *last_fs;
            if (!culled_flags.empty() && culled_flags[item_idx]) {
                if (it.world_strip.texture) ++g_world_strip_recorded_by_view[it.sc[1]];
                if (capture_sun) {
                    const double kx_c = (0.5 - it.ox) * inv_gw2 - 1.0, ky_c = (0.5 - it.oy) * inv_gh2 - 1.0;
                    const double ws_c = it.p.w_scale > 0 ? (double)it.p.w_scale : 1.0;
                    for (int c = 0; c < 4; c++) {
                        it.pc.cx[c] = (float)((it.a[0][c] * inv_gw2 + it.a[3][c] * kx_c) * ws_c);
                        it.pc.cy[c] = (float)((it.a[1][c] * inv_gh2 + it.a[3][c] * ky_c) * ws_c);
                        it.pc.cz[c] = (float)(it.a[2][c] * it.zscale * ws_c);
                        it.pc.cw[c] = (float)(it.a[3][c] * ws_c);
                    }
                    observe_sun_caster(it);
                    observe_dynamic_light(it);
                }
                if (!it.second) {
                    fs.culled++;
                    fs.drawn++;
                    fs.k_drawn[it.p.kind % KIND_COUNT]++;
                }
                continue;
            }
            if (!it.mesh || !it.mesh->buf) {
                if (it.world_strip.texture) fatal("prepared world strip mesh changed before recording");
                if (it.second) continue;
                fs.drawn++;
                fs.k_drawn[it.p.kind % KIND_COUNT]++;
                fs.empty++;
                continue;
            }
            // Suppress legacy PS2 baked fake_shadow decal blobs when real-time Plume shadows are active.
        if (capture_sun && g_shadow_debug_mode.load(std::memory_order_relaxed) != 3 &&
            it.tex && it.tex->mat >= 0 && g_mats[(size_t)it.tex->mat].surface == "fake_shadow") {
            ++g_r.sun_maps.suppressed_fake_shadows;
            fs.drawn++;
            fs.k_drawn[it.p.kind % KIND_COUNT]++;
            continue;
        }
        if (!tg.depth) it.pipeline &= ~0xF0u;
            PushConstants &pc = it.pc;
            const double kx = (0.5 - it.ox) * inv_gw2 - 1.0, ky = (0.5 - it.oy) * inv_gh2 - 1.0;
            const double ws = it.p.w_scale > 0 ? (double)it.p.w_scale : 1.0;
            for (int c = 0; c < 4; c++) {
                pc.cx[c] = (float)((it.a[0][c] * inv_gw2 + it.a[3][c] * kx) * ws);
                pc.cy[c] = (float)((it.a[1][c] * inv_gh2 + it.a[3][c] * ky) * ws);
                pc.cz[c] = (float)(it.a[2][c] * it.zscale * ws);
                pc.cw[c] = (float)(it.a[3][c] * ws);
            }
            if (sc == 1 && it.p.kind == KIND_WORLD && !(it.p.itop & 0x200) &&
                it.tex && !it.tex->replacement_id && it.tex->guest_levels > 1 && (pc.mode[0] & M_ATE) &&
                !(pc.mode[0] & M_SPEC) && gw > 0 && gw < 4096 && gh > 0 && gh < 4096) {
                pc.mode[3] = 0x20000000u | (uint32_t)gw | (uint32_t)gh << 12;
            }
            // Phase 1: Decouple PS2 VU1 vertex lighting on explicit PASS_VEHICLE / PASS_PROP draws into
            // pure un-baked albedo (100% matched with deterministic ViewportRenderFinish composite — Heuristic #7 gone!).
            const bool was_car_body_spec = (pc.mode[0] & M_SPEC) != 0;
            if (capture_sun && (it.p.pass_tag == RenderPassTag::PASS_VEHICLE || it.p.pass_tag == RenderPassTag::PASS_PROP) &&
                (!it.second || was_car_body_spec || it.p.pass_tag == RenderPassTag::PASS_VEHICLE) &&
                it.mesh && !it.mesh->cpu->vertices.empty() && it.mesh->cpu->vertices[0].n[3] != 0) {
                const Material *mat = it.tex && it.tex->mat >= 0 ? &g_mats[static_cast<size_t>(it.tex->mat)] : nullptr;
                const bool shaded_q = (!mat) || (mat->cls != C_GLASS && mat->cls != C_WATER && mat->cls != C_UNLIT &&
                                                 !(mat->cls >= C_VFX_FIRE && mat->cls <= C_VFX_SPARK) && !mat->emissive);
                const bool custom_livery = was_car_body_spec && ((pc.mode[2] & 0xC0000000u) == 0xC0000000u);
                if (shaded_q && !custom_livery) {
                    pc.ambient[0] = 128.0f; pc.ambient[1] = 128.0f; pc.ambient[2] = 128.0f;
                    pc.diffuse[0] = 0.0f;   pc.diffuse[1] = 0.0f;   pc.diffuse[2] = 0.0f;
                    if (was_car_body_spec) {
                        pc.mode[0] &= ~(M_SPEC | (3u << M_TFX_SHIFT));
                        pc.mode[3] = 0u; // CRITICAL: clear half-vector hz bits so bit 31 never triggers shadow_ps(S_ON)!
                        pc.ambient[3] = 128.0f;
                    }
                }
            }
            // GAP 9: Transparent Dust & Smoke GI Shading at Night (strictly on explicit PASS_PARTICLE!)
            if (decoupled_gi_active() && !g_r.sun_maps.last_is_day &&
                it.p.pass_tag == RenderPassTag::PASS_PARTICLE && !it.second && it.mesh && it.mesh->cpu) {
                const Material *mat = it.tex && it.tex->mat >= 0 ? &g_mats[static_cast<size_t>(it.tex->mat)] : nullptr;
                const uint32_t bcls = it.pipeline & 15u;
                const bool is_add_vfx = (it.pipeline & K_GENERIC)
                    ? ((((it.pipeline >> 20) & 3u) == 0u) && (((it.pipeline >> 18) & 3u) == 1u))
                    : (bcls == B_ADD || bcls == B_DST_ADD);
                const bool is_emissive_vfx = is_add_vfx || (mat && (mat->cls == C_VFX_FIRE || mat->cls == C_VFX_SPARK || mat->emissive));
                if (!is_emissive_vfx && !(pc.mode[0] & M_FGE)) {
                    const auto &c = it.mesh->sun_bounds.center;
                    float pool_lit = 0.18f; // deep midnight floor
                    for (const auto &tw : g_r.sun_maps.last_night_towers) {
                        const float dx = tw.pos[0] - float(c[0]);
                        const float dy = tw.pos[1] - float(c[1]);
                        const float dz = tw.pos[2] - float(c[2]);
                        const float d = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1.0f));
                        const float rn = d / std::max(tw.radius, 16.0f);
                        const float inv_sq = 1.0f / (1.0f + rn * rn * 1.75f);
                        const float cone = std::clamp((dy / d - 0.08f) / 0.34f, 0.0f, 1.0f);
                        pool_lit += inv_sq * (0.24f + 0.76f * cone) * 0.65f;
                    }
                    const uint32_t F = static_cast<uint32_t>(std::clamp(pool_lit, 0.22f, 0.92f) * 255.0f);
                    // Blend toward deep cool midnight indigo (8, 13, 28) via existing M_FGE hardware path (zero shader churn!)
                    pc.mode[0] |= M_FGE;
                    pc.mode[1] = (pc.mode[1] & 0xFFu) | (8u << 8) | (13u << 16) | (28u << 24);
                    pc.mode[2] = (pc.mode[2] & ~0xFF00u) | ((F & 0xFFu) << 8);
                }
            }
            if (!it.second) {
                g_draws_all++;
                if (it.tex) g_draws_textured++;
                if (it.tex && it.tex->mat >= 0) g_draws_material++;
            }
            const bool eligible = g_r.static_queue_projection && uses_static_queue_projection(it.p, *it.mesh->cpu);
            const bool static_queue = static_projections && eligible;
            const uint32_t first_instance = static_queue ? static_projection_index++ : 0;
            const uint32_t key = static_queue ? (it.pipeline | scene::K_STATIC_QUEUE) : it.pipeline;
            Texture *t = it.tex ? it.tex : &g_r.white;
            uint32_t samp = it.tex ? it.sampler : 0;
            const uint32_t wms_mode = (pc.mode[0] >> M_WMS_SHIFT) & 3u;
            const uint32_t wmt_mode = (pc.mode[0] >> M_WMT_SHIFT) & 3u;
            const bool is_hud_or_shadow = (it.p.pass_tag == RenderPassTag::PASS_HUD || it.p.pass_tag == RenderPassTag::PASS_SHADOW);
            const bool is_car_body_spec = was_car_body_spec;
            const bool has_live_livery = it.p.livery_id != 0 && it.tex && it.tex->replacement_id == it.p.livery_id;
            // Detail High/Maximum: car bodies take the trilinear + anisotropic sampler over the full
            // chain (full resolution wherever the screen resolves it, no minification shimmer).
            const bool car_mip0 = !has_live_livery && !detail_pol.hw_aniso_filtering && eod_detail::use_car_mip0_sampler(
                false, it.tex != nullptr, is_car_body_spec, wms_mode, wmt_mode);
            const bool classic_hw_aniso = !car_mip0 && eod_detail::use_classic_hw_aniso(
                false, detail_pol, it.tex != nullptr, it.tex == &g_r.shadow_mask,
                is_hud_or_shadow, (pc.mode[3] & 0x80000000u) != 0, wms_mode, wmt_mode);
            if (car_mip0) {
                samp = eod_detail::car_mip0_sampler_index(wms_mode, wmt_mode);
                pc.mode[2] = (pc.mode[2] & ~(0xFFFu << Z_K_SHIFT)) | 0x80000000u;
            } else if (classic_hw_aniso) {
                samp = 8u | (wms_mode ? 2u : 0u) | (wmt_mode ? 4u : 0u);
                pc.mode[2] = (pc.mode[2] & ~(0xFFFu << Z_K_SHIFT)) | 0x80000000u;
            } else if (pc.mode[2] & 0x80000000u) {
                pc.mode[2] &= ~(0xFFFu << Z_K_SHIFT);
            }
            // Live authored paint opts into a physically based body shader. Hardware
            // texture filtering leaves these TEX1 fields unused; preserve all other draws.
            if (is_car_body_spec && (pc.mode[2] & 0x80000000u)) pc.mode[2] &= ~0x40000000u;
            if (has_live_livery && is_car_body_spec && t->paint_material_bits) {
                samp = 8u | (wms_mode ? 2u : 0u) | (wmt_mode ? 4u : 0u);
                // WMS is consumed by the already-selected hardware sampler; the authored shader can use those two bits.
                pc.mode[0] = (pc.mode[0] & ~(3u << M_WMS_SHIFT)) | ((t->paint_material_bits & 3u) << M_WMS_SHIFT);
                pc.mode[2] = (pc.mode[2] & 0xFFFFu) | 0x80000000u | (t->paint_material_bits & 0xFFFF0000u);
                pc.mode[0] = (pc.mode[0] & ~(1u<<12)) | (t->stock_map ? (1u<<12) : 0u);
            }
            const uint32_t strip_set_idx = eod_detail::world_strip_set_index(false, classic_hw_aniso);
            const auto &strip = it.world_strip;
            if (strip.texture &&
                (it.tex != strip.texture || it.mesh != strip.mesh || key != strip.pipeline ||
                 t->sets[samp].get() != strip.sets[strip_set_idx] || !it.run_k.empty()))
                fatal("prepared world strip draw route changed before recording");
            if (it.world_strip_reference &&
                (g_r.scene.pipeline(key) != strip.pipelines[0] || texture_set(t, samp) != strip.sets[strip_set_idx]))
                fatal("original world strip recording selected different resources");
            plume::RenderDescriptorSet *tex_set = nullptr;
            if (strip.texture) {
                tex_set = strip.sets[strip_set_idx];
            } else {
                // Layer 2A: Lookup already-resident delighted PBR albedo (ZERO mid-frame disk I/O!)
                Texture *draw_t = t;
                if (!has_live_livery && !is_hud_or_shadow && decoupled_gi_active() && t &&
                    t->pbr_pack_idx >= 0 && size_t(t->pbr_pack_idx) < g_pbr_pack.size()) {
                    const auto &pe = g_pbr_pack[size_t(t->pbr_pack_idx)];
                    if (pe.alb_tex && pe.alb_tex->tex) {
                        draw_t = pe.alb_tex.get();
                        samp = 8u | (wms_mode ? 2u : 0u) | (wmt_mode ? 4u : 0u);
                        pc.mode[2] = (pc.mode[2] & ~(0xFFFu << Z_K_SHIFT)) | 0x80000000u;
                    }
                }
                tex_set = draw_t->sets[samp] ? draw_t->sets[samp].get() : texture_set(draw_t, samp);
            }
            const int32_t x0 = std::max(0, it.sc[0]) * sc, y0 = std::max(0, it.sc[1]) * sc;
            const int32_t x1 = std::max(x0, std::min((int32_t)gw, it.sc[2] + 1) * sc);
            const int32_t y1 = std::max(y0, std::min((int32_t)gh, it.sc[3] + 1) * sc);
            const bool split_runs = !no_runs && !(pc.mode[2] & 0x80000000u) &&
                                    !it.run_k.empty() && it.run_k.size() == it.mesh->cpu->k_runs.size();

            Renderer::PreparedDraw pd{};
            const uint8_t bias_tier = classic_bias_tier(it.p.kind, key);
            pd.item_idx = (uint32_t)item_idx;
            pd.key = key;
            pd.pipe_id = uint64_t(key) | (uint64_t(bias_tier) << 32);
            pd.first_instance = first_instance;
            pd.samp = samp;
            pd.strip_set_idx = strip_set_idx;
            pd.tex = t;
            pd.tex_set = tex_set;
            pd.sc[0] = x0; pd.sc[1] = y0; pd.sc[2] = x1; pd.sc[3] = y1;
            pd.pc = pc;
            pd.static_queue = static_queue;
            pd.split_runs = split_runs;
            pd.bias_tier = bias_tier;
            const uint32_t pd_idx = (uint32_t)g_r.prepared_draws.size();
            g_r.prepared_draws.push_back(pd);

            batch::BatchItemMeta meta{};
            meta.item_index = pd_idx;
            meta.pipe_id = pd.pipe_id;
            meta.tex_set = reinterpret_cast<uintptr_t>(tex_set);
            meta.mega_page = it.mesh->mega_page;
            meta.sc[0] = x0; meta.sc[1] = y0; meta.sc[2] = x1; meta.sc[3] = y1;
            std::memcpy(meta.pc_words, &pc, sizeof pc);
            meta.first_instance = first_instance;
            meta.static_queue = static_queue;
            meta.is_second = it.second;
            meta.batch_eligible = (it.mesh->mega_page != ~0u && !it.mesh->mega_indices.empty() &&
                                   !split_runs && !strip.texture && !it.world_strip_reference);
            const uint32_t blend_cls = key & 15u;
            const uint32_t zf = (key >> 4) & 3u;
            const bool is_opaque_blend = (key & K_GENERIC)
                ? (((key >> 16) & 0x3Fu) == 1u)
                : (!(key & K_STRAIGHT_ALPHA) && blend_cls == B_OPAQUE);
            // Only reorder strict GREATER (zf == 2); GREATER_EQUAL (zf == 1) relies on PS2
            // submission order to break ties on coplanar track seams and decals.
            const bool opaque_depth = is_opaque_blend && ((key & 0xC0u) == 0xC0u) && (zf == 2u);
            meta.opaque_reorderable = meta.batch_eligible && opaque_depth && !it.second &&
                                      (it.p.kind == KIND_WORLD || it.p.kind == KIND_QUEUE);
            meta.key_hash = batch::compute_batch_key_hash(meta);
            g_r.batch_meta.push_back(meta);
            if (capture_sun) {
                observe_sun_caster(it);
                observe_dynamic_light(it);
            }
        }
        if (visual_inspector::is_active() || visual_inspector::is_capture_requested()) {
            const bool want_cache = visual_inspector::is_active();
            const bool want_live_pick = visual_inspector::is_capture_requested();
            bool have_last = false;
            if (want_live_pick) {
                std::lock_guard<std::mutex> lk(g_r.pick_mtx);
                have_last = !g_r.pick_frame_last.empty();
            }
            int cap_px = 0, cap_py = 0, cap_w = 1280, cap_h = 720;
            float ndc_x = 0.0f, ndc_y = 0.0f;
            if (want_live_pick && !have_last) {
                visual_inspector::capture_query(cap_px, cap_py, cap_w, cap_h, ndc_x, ndc_y);
            }
            std::lock_guard<std::mutex> lk(g_r.pick_mtx);
            for (size_t pd_i = 0; pd_i < g_r.prepared_draws.size(); ++pd_i) {
                const auto &pd = g_r.prepared_draws[pd_i];
                const Item &it = g_r.pending[pd.item_idx];
                if (it.second || !it.mesh || !it.mesh->cpu || it.mesh->cpu->indices.size() < 3u) continue;
                Renderer::CachedPickDraw cd{};
                cd.cpu = it.mesh->cpu;
                cd.pc = pd.pc;
                cd.kind = it.p.kind;
                cd.pipe_key = pd.key;
                cd.bias_tier = pd.bias_tier;
                cd.has_depth = tg.depth && ((pd.key & (1u << 7)) != 0);
                cd.alpha_test = (pd.pc.mode[0] & M_ATE) != 0;
                cd.tex_name = format_inspect_tex_name(it.tex);
                std::copy_n(it.sc, 4, cd.sc);
                cd.gw = gw;
                cd.gh = gh;
                cd.draw_idx = static_cast<uint32_t>(pd_i);
                cd.source = "classic_flush";
                if (want_live_pick && !have_last) {
                    pick_cached_draw(cd, cap_w, cap_h, ndc_x, ndc_y);
                }
                if (want_cache) {
                    g_r.pick_frame_cur.draws.push_back(std::move(cd));
                }
            }
            if (want_live_pick && !have_last) {
                visual_inspector::mark_scene_picked();
            }
        }
        flush_mega_vb_dirty();
        batch::build_draw_batches(g_r.batch_meta, g_r.batch_runs, g_r.batch_scratch);
        uint32_t merged_indices_needed = 0;
        for (const auto &run : g_r.batch_runs) {
            if (!run.merged) continue;
            for (uint32_t k = 0; k < run.count; ++k) {
                const uint32_t pd_idx = g_r.batch_meta[run.first_meta + k].item_index;
                merged_indices_needed += (uint32_t)g_r.pending[g_r.prepared_draws[pd_idx].item_idx].mesh->mega_indices.size();
            }
        }
        Renderer::BatchIbSlot *ib_slot = merged_indices_needed ? acquire_batch_ib_slot(merged_indices_needed) : nullptr;
        const uint32_t ib_flush_start = ib_slot ? ib_slot->cursor : 0;
        g_r.merged_slices.assign(g_r.batch_runs.size(), {});
        if (ib_slot && merged_indices_needed) {
            auto *ib_dst = static_cast<uint32_t *>(ib_slot->mapped);
            for (size_t ri = 0; ri < g_r.batch_runs.size(); ++ri) {
                const auto &run = g_r.batch_runs[ri];
                if (!run.merged) continue;
                uint32_t total = 0;
                for (uint32_t k = 0; k < run.count; ++k) {
                    const uint32_t pd_idx = g_r.batch_meta[run.first_meta + k].item_index;
                    total += (uint32_t)g_r.pending[g_r.prepared_draws[pd_idx].item_idx].mesh->mega_indices.size();
                }
                if (ib_slot->cursor + total > ib_slot->capacity_indices) continue;
                const uint32_t first_idx = ib_slot->cursor;
                uint32_t off = first_idx;
                for (uint32_t k = 0; k < run.count; ++k) {
                    const uint32_t pd_idx = g_r.batch_meta[run.first_meta + k].item_index;
                    const auto &mi = g_r.pending[g_r.prepared_draws[pd_idx].item_idx].mesh->mega_indices;
                    std::memcpy(ib_dst + off, mi.data(), mi.size() * sizeof(uint32_t));
                    off += (uint32_t)mi.size();
                }
                ib_slot->cursor = off;
                g_r.merged_slices[ri] = {first_idx, total, true};
            }
            flush_batch_ib_range(*ib_slot, ib_flush_start, ib_slot->cursor);
        }
        const uint64_t t_vk0 = platform_time_us();
        g_r.prof_flush_prep_us += t_vk0 - t_prep0;
        const plume::RenderBuffer *bound_mega_vb = nullptr;
        const plume::RenderBuffer *bound_mega_ib = nullptr;
        last_fs_frame = ~0ull;
        last_fs = nullptr;
        for (size_t ri = 0; ri < g_r.batch_runs.size(); ++ri) {
            const auto &run = g_r.batch_runs[ri];
            const auto &slice = g_r.merged_slices[ri];
            const auto &pd0 = g_r.prepared_draws[g_r.batch_meta[run.first_meta].item_index];
            Item &it0 = g_r.pending[pd0.item_idx];
            if (pd0.pipe_id != bound) {
                plume::RenderPipeline *p = it0.world_strip.texture ? it0.world_strip.pipelines[0] : g_r.scene.pipeline(pd0.key);
                cl->setPipeline(p);
                bound = pd0.pipe_id;
            }
            apply_bias_tier(pd0.bias_tier);
            if (pd0.tex_set != bound_tex_set) {
                cl->setGraphicsDescriptorSet(pd0.tex_set, 0);
                bound_tex_set = pd0.tex_set;
            }
            if (pd0.sc[0] != bound_sc[0] || pd0.sc[1] != bound_sc[1] || pd0.sc[2] != bound_sc[2] || pd0.sc[3] != bound_sc[3]) {
                cl->setScissors(plume::RenderRect(pd0.sc[0], pd0.sc[1], pd0.sc[2], pd0.sc[3]));
                std::copy_n(pd0.sc, 4, bound_sc);
            }
            if (slice.valid) {
                const auto &pg = g_r.mega_vb_pages[it0.mesh->mega_page];
                if (bound_was_billboard || bound_mega_vb != pg.buf.get()) {
                    const plume::RenderVertexBufferView vbv(pg.buf->at(0), pg.capacity_verts * sizeof(Vertex));
                    const plume::RenderInputSlot slot(0, sizeof(Vertex));
                    cl->setVertexBuffers(0, &vbv, 1, &slot);
                    bound_mega_vb = pg.buf.get();
                    bound_mesh_buf = nullptr;
                    bound_was_billboard = false;
                }
                if (bound_mega_ib != ib_slot->buf.get()) {
                    const plume::RenderIndexBufferView ibv(ib_slot->buf->at(0), ib_slot->capacity_indices * sizeof(uint32_t),
                                                           plume::RenderFormat::R32_UINT);
                    cl->setIndexBuffer(&ibv);
                    bound_mega_ib = ib_slot->buf.get();
                    bound_mesh_buf = nullptr;
                }
                cl->setGraphicsPushConstants(0, &pd0.pc, 0, sizeof pd0.pc);
                cl->drawIndexedInstanced(slice.index_count, 1, slice.first_index, 0, pd0.first_instance);
                pass_draws++;
                g_r.r02b_merged_runs++;
                if (it0.p.kind == KIND_WORLD) { g_r.r02b_win_world_draws++; g_r.r02b_win_world_items += run.count; }
                else if (it0.p.kind == KIND_QUEUE) { g_r.r02b_win_queue_draws++; g_r.r02b_win_queue_items += run.count; }
            } else {
                for (uint32_t k = 0; k < run.count; ++k) {
                    const auto &pd = g_r.prepared_draws[g_r.batch_meta[run.first_meta + k].item_index];
                    Item &it = g_r.pending[pd.item_idx];
                    const GpuMesh &m = *it.mesh;
                    if (bound_was_billboard || bound_mesh_buf != m.buf.get() || bound_mesh_idx_off != m.index_offset) {
                        bind_indexed_mesh(*cl, *m.buf, (uint32_t)(m.cpu->vertices.size() * sizeof(Vertex)), m.index_offset,
                                          (uint32_t)(m.cpu->indices.size() * sizeof(uint32_t)), m.vertex_offset);
                        bound_mesh_buf = m.buf.get();
                        bound_mesh_idx_off = m.index_offset;
                        bound_mega_vb = bound_mega_ib = nullptr;
                        bound_was_billboard = false;
                    }
                    if (pd.split_runs) {
                        PushConstants pc_run = pd.pc;
                        const size_t n_runs = it.run_k.size();
                        const size_t n_idx = m.cpu->indices.size();
                        for (size_t r = 0; r < n_runs; ) {
                            const Mesh::KRun &kr = m.cpu->k_runs[r];
                            if (kr.first + kr.count > n_idx) break;
                            const int32_t kv = it.run_k[r];
                            uint32_t first = kr.first, count = kr.count;
                            ++r;
                            while (r < n_runs && it.run_k[r] == kv &&
                                   m.cpu->k_runs[r].first == first + count &&
                                   first + count + m.cpu->k_runs[r].count <= n_idx) {
                                count += m.cpu->k_runs[r].count;
                                ++r;
                            }
                            pc_run.mode[2] = (pc_run.mode[2] & ~(0xFFFu << Z_K_SHIFT)) | ((uint32_t)kv & 0xFFF) << Z_K_SHIFT;
                            cl->setGraphicsPushConstants(0, &pc_run, 0, sizeof pc_run);
                            cl->drawIndexedInstanced(count, 1, first, 0, pd.first_instance);
                            pass_draws++;
                            if (it.p.kind == KIND_WORLD) g_r.r02b_win_world_draws++;
                            else if (it.p.kind == KIND_QUEUE) g_r.r02b_win_queue_draws++;
                        }
                    } else {
                        cl->setGraphicsPushConstants(0, &pd.pc, 0, sizeof pd.pc);
                        cl->drawIndexedInstanced((uint32_t)m.cpu->indices.size(), 1, 0, 0, pd.first_instance);
                        pass_draws++;
                        if (it.p.kind == KIND_WORLD) g_r.r02b_win_world_draws++;
                        else if (it.p.kind == KIND_QUEUE) g_r.r02b_win_queue_draws++;
                    }
                    if (it.p.kind == KIND_WORLD) g_r.r02b_win_world_items++;
                    else if (it.p.kind == KIND_QUEUE) g_r.r02b_win_queue_items++;
                }
            }
            for (uint32_t k = 0; k < run.count; ++k) {
                const auto &pd = g_r.prepared_draws[g_r.batch_meta[run.first_meta + k].item_index];
                Item &it = g_r.pending[pd.item_idx];
                const GpuMesh &m = *it.mesh;
                if (it.world_strip.texture) ++g_world_strip_recorded_by_view[it.sc[1]];
                if (it.queue_ready && !it.second) {
                    if (it.queue_ready->ready.load(std::memory_order_relaxed)) {
                        g_queue_draws_omitted += it.queue_omitted;
                        g_queue_draws_reference += it.queue_reference;
                    } else {
                        const bool ready = fb && depth && pd.tex && pd.tex->tex && !pd.tex->pending_upload &&
                                           g_queue_resources.count(it.queue_ready);
                        if (!ready && (it.queue_omitted || it.queue_reference))
                            fatal("queue dent draw lost a prepared resource");
                        if (ready) {
                            auto *classic = g_r.scene.pipeline(it.pipeline);
                            auto *modern_variant = g_r.scene.pipeline(it.pipeline | K_MODERN);
                            auto *classic_set = texture_set(pd.tex, it.sampler);
                            const uint32_t mx = pd.pc.mode[0];
                            auto *modern_set = texture_set(pd.tex, 8 | (((mx >> M_WMS_SHIFT) & 3) ? 2u : 0u) |
                                                                        (((mx >> M_WMT_SHIFT) & 3) ? 4u : 0u));
                            const bool valid = classic && modern_variant && classic_set && modern_set &&
                                static_cast<plume::VulkanGraphicsPipeline *>(classic)->vk &&
                                static_cast<plume::VulkanGraphicsPipeline *>(modern_variant)->vk &&
                                static_cast<plume::VulkanDescriptorSet *>(classic_set)->vk &&
                                static_cast<plume::VulkanDescriptorSet *>(modern_set)->vk;
                            if (!valid && (it.queue_omitted || it.queue_reference))
                                fatal("prepared queue dent pipeline or sampler became unavailable");
                            if (valid) {
                                if (!it.queue_ready->ready.exchange(true, std::memory_order_acq_rel)) ++g_queue_draws_ready;
                                g_queue_draws_omitted += it.queue_omitted;
                                g_queue_draws_reference += it.queue_reference;
                            }
                        }
                    }
                }
                if (it.second) continue;
                if (it.p.frame != last_fs_frame) {
                    last_fs_frame = it.p.frame;
                    last_fs = &g_frames[last_fs_frame];
                }
                FrameStats &fs = *last_fs;
                fs.recorded++;
                fs.drawn++;
                fs.k_drawn[it.p.kind % KIND_COUNT]++;
                if (it.p.kind == KIND_WATER) water_view_drawn(m.cpu->indices.size() / 3, it.sc, it.ox, it.oy);
                if (it.tex) fs.textured++;
                if (m.cpu->skinned) fs.skinned++;
                if (m.cpu->posed) fs.posed++;
            }
        }
        g_r.prof_flush_vk_us += platform_time_us() - t_vk0;
        g_r.r02b_items_total += g_r.batch_meta.size();
        g_r.r02b_draws_total += pass_draws;
        g_r.r02b_win_items += g_r.batch_meta.size();
        g_r.r02b_win_draws += pass_draws;
    } else
    for (size_t item_idx = 0; item_idx < g_r.pending.size(); ++item_idx) {
        Item &it = g_r.pending[item_idx];
        if (it.p.frame != last_fs_frame) {
            last_fs_frame = it.p.frame;
            last_fs = &g_frames[last_fs_frame];
        }
        FrameStats &fs = *last_fs;
        if (!culled_flags.empty() && culled_flags[item_idx]) {
            if (it.world_strip.texture) ++g_world_strip_recorded_by_view[it.sc[1]];
            if (capture_sun) {
                observe_sun_caster(it);
                observe_dynamic_light(it);
            }
            if (!it.second) {
                fs.culled++;
                fs.drawn++;
                fs.k_drawn[it.p.kind % KIND_COUNT]++;
            }
            continue;
        }
        if (!it.mesh || !it.mesh->buf) {
            if (it.world_strip.texture) fatal("prepared world strip mesh changed before recording");
            if (it.second) continue;
            fs.drawn++;
            fs.k_drawn[it.p.kind % KIND_COUNT]++;
            fs.empty++;
            continue;
        }
        // Suppress legacy PS2 baked fake_shadow decal blobs when real-time Plume shadows are active.
        if (capture_sun && g_shadow_debug_mode.load(std::memory_order_relaxed) != 3 &&
            it.tex && it.tex->mat >= 0 && g_mats[(size_t)it.tex->mat].surface == "fake_shadow") {
            ++g_r.sun_maps.suppressed_fake_shadows;
            fs.drawn++;
            fs.k_drawn[it.p.kind % KIND_COUNT]++;
            continue;
        }
        if (!tg.depth) it.pipeline &= ~0xF0u;
        // GS screen -> this surface's clip space (the backend's convention: ndc = (p + 0.5) * 2 / size - 1)
        PushConstants &pc = it.pc;
        const double kx = (0.5 - it.ox) * inv_gw2 - 1.0, ky = (0.5 - it.oy) * inv_gh2 - 1.0;
        // clip = screen * w_scale (a uniform scale draws the same pixels): clip w is the VU1 w, 1 / GS Q
        const double ws = it.p.w_scale > 0 ? (double)it.p.w_scale : 1.0;
        for (int c = 0; c < 4; c++) {
            pc.cx[c] = (float)((it.a[0][c] * inv_gw2 + it.a[3][c] * kx) * ws);
            pc.cy[c] = (float)((it.a[1][c] * inv_gh2 + it.a[3][c] * ky) * ws);
            pc.cz[c] = (float)(it.a[2][c] * it.zscale * ws);
            pc.cw[c] = (float)(it.a[3][c] * ws);
        }
        // Classic GS texel and alpha-test parity for the original world textures at 1×.
        // The primary and AFAIL passes both interpolate STQ over the same snapped XY.
        if (!modern && sc == 1 && it.p.kind == KIND_WORLD && !(it.p.itop & 0x200) &&
            it.tex && !it.tex->replacement_id && it.tex->guest_levels > 1 && (pc.mode[0] & M_ATE) &&
            !(pc.mode[0] & M_SPEC) && gw > 0 && gw < 4096 && gh > 0 && gh < 4096) {
            pc.mode[3] = 0x20000000u | (uint32_t)gw | (uint32_t)gh << 12;
        }
        if (modern) r6_observe(it);
        if (!it.second) {
            g_draws_all++;
            if (it.tex) g_draws_textured++;
            if (it.tex && it.tex->mat >= 0) g_draws_material++;
            if (modern) r6_lowconf(it, gw, gh);
        }
        const bool eligible = g_r.static_queue_projection && uses_static_queue_projection(it.p, *it.mesh->cpu);
        // Warm the Classic variant if the object first appears while Modern is active.
        if (modern && eligible) g_r.scene.pipeline(it.pipeline | scene::K_STATIC_QUEUE);
        const bool static_queue = static_projections && eligible;
        const uint32_t first_instance = static_queue ? static_projection_index++ : 0;
        uint32_t key = modern ? it.pipeline | K_MODERN :
                       static_queue ? it.pipeline | scene::K_STATIC_QUEUE : it.pipeline;
        SceneStage stage = depth ? scene_surface_stage(it) : SceneStage::Count;
        Texture *t = it.tex ? it.tex : &g_r.white;
        uint32_t samp = it.tex ? it.sampler : 0;
        const uint32_t wms_mode = (pc.mode[0] >> M_WMS_SHIFT) & 3u;
        const uint32_t wmt_mode = (pc.mode[0] >> M_WMT_SHIFT) & 3u;
        const bool is_hud_or_shadow = it.p.kind == KIND_HUD || it.p.kind == KIND_SHADOW;
        const bool is_car_body_spec = (pc.mode[0] & M_SPEC) != 0;
        const bool has_live_livery = it.p.livery_id != 0 && it.tex && it.tex->replacement_id == it.p.livery_id;
        const bool car_mip0 = !has_live_livery && !detail_pol.hw_aniso_filtering && eod_detail::use_car_mip0_sampler(
            modern, it.tex != nullptr, is_car_body_spec, wms_mode, wmt_mode);
        const bool classic_hw_aniso = !car_mip0 && eod_detail::use_classic_hw_aniso(
            modern, detail_pol, it.tex != nullptr, it.tex == &g_r.shadow_mask,
            is_hud_or_shadow, (pc.mode[3] & 0x80000000u) != 0, wms_mode, wmt_mode);
        if (car_mip0) {
            samp = eod_detail::car_mip0_sampler_index(wms_mode, wmt_mode);
            pc.mode[2] |= 0x80000000u;
        } else if (classic_hw_aniso) {
            samp = 8u | (wms_mode ? 2u : 0u) | (wmt_mode ? 4u : 0u);
            pc.mode[2] |= 0x80000000u;
        }
        const uint32_t strip_set_idx = eod_detail::world_strip_set_index(modern, classic_hw_aniso);
        bool vfx_billboard = false;
        if (modern) {
            const uint32_t mx = pc.mode[0];
            samp = 8 | (((mx >> M_WMS_SHIFT) & 3) ? 2u : 0u) | (((mx >> M_WMT_SHIFT) & 3) ? 4u : 0u);
            modern_patch(it, pc, mpc);
            vfx_billboard = prepare_vfx(it, mpc);
            if (vfx_billboard) {
                const auto *variant = g_r.scene.pipeline(key | K_VFX_BILLBOARD);
                if (variant && static_cast<const plume::VulkanGraphicsPipeline *>(variant)->vk) {
                    key |= K_VFX_BILLBOARD;
                } else {
                    vfx_billboard = false;
                    mpc.mode[2] &= ~kVfxProfileMask;
                    mpc.mode[3] &= ~kVfxVolumeActive;
                }
            }
            if (depth && stage == SceneStage::Count && vfx_needs_scene_depth(mpc))
                stage = SceneStage::Particles;
            if (stage != SceneStage::Count) {
                if (SceneView *view = scene_view(it, tg, s, false)) {
                    const bool authored_draw = (mpc.mode[2] & kAuthoredEnvironment) != 0 || (mpc.mode[0] & kAuthoredPaint) != 0;
                    const bool no_ate_draw = (mpc.mode[0] & M_ATE) == 0;
                    plume::RenderPipeline *variant = nullptr;
                    if (g_r.modern_fast.ready && !vfx_billboard && !authored_draw && stage != SceneStage::Particles) {
                        const uint32_t sv = (stage == SceneStage::Water)
                            ? (no_ate_draw ? MF_WATER_OPAQUE : MF_NONE)
                            : (no_ate_draw ? MF_SCENE_OPAQUE : MF_SCENE_ATE);
                        variant = sv != MF_NONE ? modern_fast_pipeline(key | K_SCENE_INPUTS, sv, lit_material_key(sv, mpc))
                                                : g_r.scene.pipeline(key | K_SCENE_INPUTS);
                    } else {
                        variant = g_r.scene.pipeline(key | K_SCENE_INPUTS);
                    }
                    if (variant && static_cast<plume::VulkanGraphicsPipeline *>(variant)->vk) {
                        bool broke_pass = false;
                        auto *input = capture_scene_input(*vl, *fb, *color, *depth, *view, stage, s, &broke_pass);
                        if (broke_pass) {
                            bound_sc[0] = -1;
                        }
                        if (input) {
                            key |= K_SCENE_INPUTS;
                            if (stage == SceneStage::Water) {
                                // The 0x325728 surface represents an animated dielectric.
                                // Preserve the stock ripple texture and give its projected
                                // waves the water lobe's low roughness.
                                const uint32_t rough4 = std::min(3u, (mpc.mode[2] >> 20) & 15u);
                                mpc.mode[2] = (mpc.mode[2] & ~((15u << 27) | (3u << 24) | (255u << 16))) |
                                              (C_WATER << 27) | (rough4 << 20);
                            }
                            if (bound_scene_input != input) {
                                cl->setGraphicsDescriptorSet(input, 2);
                                bound_scene_input = input;
                            }
                            if (scene_capture_log()) {
                                ++g_r.scene_draws[size_t(stage)];
                                const uint32_t cls = (mpc.mode[2] >> 27) & 15u;
                                if (cls < std::size(g_r.scene_material_draws)) ++g_r.scene_material_draws[cls];
                            }
                        }
                    }
                }
            }
        }
        const auto &strip = it.world_strip;
        if (strip.texture &&
            (it.tex != strip.texture || it.mesh != strip.mesh || key != (strip.pipeline | (modern ? K_MODERN : 0)) ||
             t->sets[samp].get() != strip.sets[strip_set_idx] || vfx_billboard || !it.run_k.empty()))
            fatal("prepared world strip draw route changed before recording");
        if (it.world_strip_reference &&
            (g_r.scene.pipeline(key) != strip.pipelines[modern] || texture_set(t, samp) != strip.sets[strip_set_idx]))
            fatal("original world strip recording selected different resources");
        uint32_t fast_variant = MF_NONE;
        if (modern && g_r.modern_fast.ready && !vfx_billboard && !strip.texture && !it.world_strip_reference) {
            const uint32_t write_mask = (key >> 8) & 15u;
            const bool authored_draw = (mpc.mode[2] & kAuthoredEnvironment) != 0 || (mpc.mode[0] & kAuthoredPaint) != 0;
            const uint32_t cls = (mpc.mode[2] >> 27) & 15u;
            const bool is_vfx = cls >= C_VFX_FIRE && cls <= C_VFX_SPARK;
            const bool unlit_draw = cls == C_UNLIT || ((mpc.mode[2] & (1u << 24)) != 0) || ((mpc.mode[0] & M_TME) == 0);
            // Zero-alpha cutout discard on depth-read-only SRC1_ALPHA blended draws (e.g. M_FAILED pass 2):
            // a == 0 contributes 0*Cs + Cd (invisible) and writes no depth, so discarding early skips PBR/SSR/ROP.
            const bool zwrite_off = (key & 0x40u) == 0;
            const uint32_t sf = (key >> 16) & 3u, df = (key >> 18) & 3u, op = (key >> 20) & 3u;
            // Ordinary GS blending replaces destination alpha even when RGB is unchanged.
            const bool preserves_alpha = !(write_mask & 8u) || (key & (1u << 14));
            const bool zero_rgb_contribution = zwrite_off && (key & K_GENERIC) && !(key & K_CDST) &&
                                     !(mpc.mode[0] & M_CFIX) && sf == 2u && (df == 1u || df == 3u) && op == 0u;
            if (zero_rgb_contribution && ((mpc.mode[0] & M_ATE) || is_vfx)) {
                mpc.mode[0] |= preserves_alpha ? M_DISCARD_ZERO_A : M_STORE_ZERO_A;
            }
            const bool no_ate = (mpc.mode[0] & (M_ATE | M_DISCARD_ZERO_A | M_STORE_ZERO_A)) == 0;
            if (write_mask == 0) {
                fast_variant = MF_DEPTH_ONLY;
            } else if (!is_vfx && !authored_draw) {
                if ((key & K_SCENE_INPUTS) != 0) {
                    if (cls == C_WATER) fast_variant = no_ate ? MF_WATER_OPAQUE : MF_NONE;
                    else fast_variant = no_ate ? MF_SCENE_OPAQUE : MF_SCENE_ATE;
                } else if (no_ate) {
                    fast_variant = unlit_draw ? MF_UNLIT_OPAQUE : MF_OPAQUE;
                } else {
                    fast_variant = unlit_draw ? MF_UNLIT_ATE : MF_PBR_ATE;
                }
            }
        }
        const uint32_t material = fast_variant ? lit_material_key(fast_variant, mpc) : 0;
        const uint64_t pipe_id = modern_pipeline_id(key, fast_variant, material);
        if (modern && fast_variant < 10) g_gpu.mf_draws[fast_variant]++;
        if (pipe_id != bound) {
            plume::RenderPipeline *p = fast_variant ? modern_fast_pipeline(key, fast_variant, material) : nullptr;
            if (!p) p = strip.texture ? strip.pipelines[modern] : g_r.scene.pipeline(key);
            cl->setPipeline(p);
            bound = pipe_id;
        }
        plume::RenderDescriptorSet *tex_set = strip.texture
            ? strip.sets[strip_set_idx]
            : (t->sets[samp] ? t->sets[samp].get() : texture_set(t, samp));
        if (tex_set != bound_tex_set) {
            cl->setGraphicsDescriptorSet(tex_set, 0);
            bound_tex_set = tex_set;
        }
        const int32_t x0 = std::max(0, it.sc[0]) * sc, y0 = std::max(0, it.sc[1]) * sc;
        const int32_t x1 = std::max(x0, std::min((int32_t)gw, it.sc[2] + 1) * sc);
        const int32_t y1 = std::max(y0, std::min((int32_t)gh, it.sc[3] + 1) * sc);
        if (x0 != bound_sc[0] || y0 != bound_sc[1] || x1 != bound_sc[2] || y1 != bound_sc[3]) {
            cl->setScissors(plume::RenderRect(x0, y0, x1, y1));
            bound_sc[0] = x0; bound_sc[1] = y0; bound_sc[2] = x1; bound_sc[3] = y1;
        }
        const GpuMesh &m = *it.mesh;
        if (vfx_billboard) {
            cl->setGraphicsPushConstants(0, modern ? &mpc : &pc, 0, sizeof pc);
            const auto count = (uint32_t)m.cpu->billboards.size();
            const plume::RenderVertexBufferView view(m.buf->at(m.billboard_offset), count * sizeof(EffectBillboard));
            const plume::RenderInputSlot slot(0, sizeof(EffectBillboard),
                plume::RenderInputSlotClassification::PER_INSTANCE_DATA);
            cl->setVertexBuffers(0, &view, 1, &slot);
            bound_mesh_buf = nullptr;
            bound_was_billboard = true;
            cl->drawInstanced(6, count, 0, 0);
            g_vfx_billboards += count;
            pass_draws++;
        } else {
            if (bound_was_billboard || bound_mesh_buf != m.buf.get() || bound_mesh_idx_off != m.index_offset) {
                bind_indexed_mesh(*cl, *m.buf, (uint32_t)(m.cpu->vertices.size() * sizeof(Vertex)), m.index_offset,
                                  (uint32_t)(m.cpu->indices.size() * sizeof(uint32_t)), m.vertex_offset);
                bound_mesh_buf = m.buf.get();
                bound_mesh_idx_off = m.index_offset;
                bound_was_billboard = false;
            }
            static const bool no_runs = std::getenv("EOD_R5A2_OFF") && (std::strtoul(std::getenv("EOD_R5A2_OFF"), nullptr, 0) & 8);
            // When pc.mode[2] & 0x80000000u (hardware aniso / car mip0 / replacement), native_shaders.hlsl
            // uses tex.Sample(smp, i.uv) and ignores TEX1.K, so splitting per VU1 run is unnecessary.
            const bool split_runs = !modern && !no_runs && !(pc.mode[2] & 0x80000000u) &&
                                    !it.run_k.empty() && it.run_k.size() == m.cpu->k_runs.size();
            if (split_runs) {
                // Coalesce adjacent contiguous VU1 runs that share the same TEX1.K
                const size_t n_runs = it.run_k.size();
                const size_t n_idx = m.cpu->indices.size();
                for (size_t r = 0; r < n_runs; ) {
                    const Mesh::KRun &kr = m.cpu->k_runs[r];
                    if (kr.first + kr.count > n_idx) break;
                    const int32_t kv = it.run_k[r];
                    uint32_t first = kr.first, count = kr.count;
                    ++r;
                    while (r < n_runs && it.run_k[r] == kv &&
                           m.cpu->k_runs[r].first == first + count &&
                           first + count + m.cpu->k_runs[r].count <= n_idx) {
                        count += m.cpu->k_runs[r].count;
                        ++r;
                    }
                    pc.mode[2] = (pc.mode[2] & ~(0xFFFu << Z_K_SHIFT)) | ((uint32_t)kv & 0xFFF) << Z_K_SHIFT;
                    cl->setGraphicsPushConstants(0, &pc, 0, sizeof pc);
                    cl->drawIndexedInstanced(count, 1, first, 0, first_instance);
                    pass_draws++;
                }
            } else {
                cl->setGraphicsPushConstants(0, modern ? &mpc : &pc, 0, sizeof pc);
                cl->drawIndexedInstanced((uint32_t)m.cpu->indices.size(), 1, 0, 0, first_instance);
                pass_draws++;
            }
        }
        if (strip.texture) ++g_world_strip_recorded_by_view[it.sc[1]];
        if (it.queue_ready && !it.second) {
            if (it.queue_ready->ready.load(std::memory_order_relaxed)) {
                g_queue_draws_omitted += it.queue_omitted;
                g_queue_draws_reference += it.queue_reference;
            } else {
                const bool ready = fb && depth && t && t->tex && !t->pending_upload &&
                                   g_queue_resources.count(it.queue_ready);
                if (!ready && (it.queue_omitted || it.queue_reference))
                    fatal("queue dent draw lost a prepared resource");
                if (ready) {
                    auto *classic = g_r.scene.pipeline(it.pipeline);
                    auto *modern_variant = g_r.scene.pipeline(it.pipeline | K_MODERN);
                    auto *classic_set = texture_set(t, it.sampler);
                    const uint32_t mx = pc.mode[0];
                    auto *modern_set = texture_set(t, 8 | (((mx >> M_WMS_SHIFT) & 3) ? 2u : 0u) |
                                                            (((mx >> M_WMT_SHIFT) & 3) ? 4u : 0u));
                    const bool valid = classic && modern_variant && classic_set && modern_set &&
                        static_cast<plume::VulkanGraphicsPipeline *>(classic)->vk &&
                        static_cast<plume::VulkanGraphicsPipeline *>(modern_variant)->vk &&
                        static_cast<plume::VulkanDescriptorSet *>(classic_set)->vk &&
                        static_cast<plume::VulkanDescriptorSet *>(modern_set)->vk;
                    if (!valid && (it.queue_omitted || it.queue_reference))
                        fatal("prepared queue dent pipeline or sampler became unavailable");
                    if (valid) {
                        if (!it.queue_ready->ready.exchange(true, std::memory_order_acq_rel)) ++g_queue_draws_ready;
                        g_queue_draws_omitted += it.queue_omitted;
                        g_queue_draws_reference += it.queue_reference;
                    }
                }
            }
        }
        if (capture_sun) observe_sun_caster(it);
        if (modern && depth && !it.second && it.p.kind == KIND_WORLD && (it.pipeline & 0x40u) &&
            (it.p.pass == 0 || it.p.pass == 2) &&
            (!last_scene_world || last_scene_world->p.frame != it.p.frame ||
             std::memcmp(last_scene_world->sc, it.sc, sizeof it.sc) != 0 ||
             last_scene_world->ox != it.ox || last_scene_world->oy != it.oy ||
             !same_modern_scene_camera(last_scene_world->p, it.p))) {
            scene_view(it, tg, s, true);
            last_scene_world = &it;
        }
        if (visual_inspector::is_active() || visual_inspector::is_capture_requested()) {
            const bool want_cache = visual_inspector::is_active();
            const bool want_live_pick = visual_inspector::is_capture_requested();
            if (!it.second && !vfx_billboard && m.cpu && m.cpu->indices.size() >= 3u) {
                Renderer::CachedPickDraw cd{};
                cd.cpu = m.cpu;
                cd.pc = pc;
                cd.kind = it.p.kind;
                cd.pipe_key = key;
                cd.bias_tier = 0u;
                cd.has_depth = tg.depth && ((key & (1u << 7)) != 0);
                cd.alpha_test = (pc.mode[0] & M_ATE) != 0;
                cd.tex_name = format_inspect_tex_name(it.tex);
                std::copy_n(it.sc, 4, cd.sc);
                cd.gw = gw;
                cd.gh = gh;
                cd.draw_idx = static_cast<uint32_t>(item_idx);
                cd.source = "modern_flush";
                std::lock_guard<std::mutex> lk(g_r.pick_mtx);
                if (want_live_pick && g_r.pick_frame_last.empty()) {
                    int cap_px = 0, cap_py = 0, cap_w = 1280, cap_h = 720;
                    float ndc_x = 0.0f, ndc_y = 0.0f;
                    visual_inspector::capture_query(cap_px, cap_py, cap_w, cap_h, ndc_x, ndc_y);
                    pick_cached_draw(cd, cap_w, cap_h, ndc_x, ndc_y);
                    visual_inspector::mark_scene_picked();
                }
                if (want_cache) {
                    g_r.pick_frame_cur.draws.push_back(std::move(cd));
                }
            }
        }
        if (it.second) continue;
        const VfxProfile profile = modern ? vfx_payload_profile(mpc) : VFX_LEGACY;
        if (profile != VFX_LEGACY) g_vfx_volume_draws[profile]++;
        fs.recorded++;
        fs.drawn++;
        fs.k_drawn[it.p.kind % KIND_COUNT]++;
        if (it.p.kind == KIND_WATER) water_view_drawn(m.cpu->indices.size() / 3, it.sc, it.ox, it.oy);
        if (it.tex) fs.textured++;
        if (m.cpu->skinned) fs.skinned++;
        if (m.cpu->posed) fs.posed++;
    }
    cl->setFramebuffer(nullptr);  // ends the render pass
    gpu_timer_end((VkCommandBuffer)s.cmd, gpu_q, pass_draws);
    plume::RenderTextureBarrier out[2] = {plume::RenderTextureBarrier(color, plume::RenderTextureLayout::GENERAL),
                                          plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::GENERAL)};
    cl->barriers(plume::RenderBarrierStage::GRAPHICS | plume::RenderBarrierStage::COPY, out, depth ? 2 : 1);
    vl->vk = own;
    gs::hw::native_end();
    g_r.pending.clear();
    g_r.strip_framebuffer = nullptr;
}

struct PreparedWorldStrip;
void finalize(const PreparedWorldStrip *strip = nullptr);

// Drain deferred PASS_PARTICLE & PASS_FLARE queue strictly AFTER Opaque PBR Composite!
uint32_t flush_deferred_fx() {
    if (g_r.deferred_fx.empty()) return 0u;
    const uint32_t total = static_cast<uint32_t>(g_r.deferred_fx.size());
    if (!g_r.pending.empty()) flush();
    g_r.draining_deferred_fx = true;
    size_t i = 0;
    while (i < g_r.deferred_fx.size()) {
        const Target batch_tg = g_r.deferred_fx[i].target;
        g_r.target = batch_tg;
        while (i < g_r.deferred_fx.size() && g_r.deferred_fx[i].target == batch_tg) {
            g_r.pending.push_back(std::move(g_r.deferred_fx[i].item));
            ++i;
        }
        flush();
    }
    g_r.deferred_fx.clear();
    g_r.draining_deferred_fx = false;
    return total;
}

// Deterministic explicit 3D viewport end triggered ONLY by CMD_VIEWPORT_FINISH from ViewportRenderFinish (0x20F2D8).
// Execution order (zero heuristics, zero KIND_SHADOW dependency, zero camera memcmp aborts):
//   1. Flush remaining opaque draws (PASS_TRACK, PASS_VEHICLE, PASS_PROP, PASS_SKY, PASS_WATER)
//   2. Execute GI + Real-Time Shadows + PBR Composite unconditionally on the exact 3D viewport camera
//   3. Drain deferred PASS_PARTICLE + PASS_FLARE queue strictly AFTER Opaque PBR Composite
//   4. Subsequent PASS_HUD draws execute directly on the final buffer with 0.00000 pixel drift!
void on_viewport_finish(const Packet &vp_pkt) {
    if (gs::g_skip_frame) {
        g_r.deferred_fx.clear();
        g_r.sun_view.reset();
        return;
    }
    finalize();
    g_active = false;
    flush();

    const uint32_t caster_cnt = static_cast<uint32_t>(g_r.sun_view.casters.size());
    bool pbr_executed = false;

    if (decoupled_gi_active()) {
        SunView &input = g_r.sun_view;
        input.camera = vp_pkt;
        input.shadow = vp_pkt;
        input.sun = resolve_viewport_sun_dir(vp_pkt);
        input.have_sun = true;

        const DrawSurface &ws = vp_pkt.world_surface;
        Target target{};
        if (ws.color_pitch) {
            target.fbp = ws.color_base;
            target.fbw = ws.color_pitch;
            target.fpsm = ws.color_format;
            target.zbp = ws.depth_base;
            target.zpsm = ws.depth_format;
            target.rows = uint32_t(ws.scissor[3]) + 1u;
            target.depth = true;
            for (int k = 0; k < 4; ++k) input.sc[k] = ws.scissor[k];
            input.xy = static_cast<uint32_t>(ws.origin_x) | (static_cast<uint64_t>(ws.origin_y) << 32);
        } else if (g_r.has_main_target) {
            target = g_r.main_target;
            for (int k = 0; k < 4; ++k) input.sc[k] = g_r.main_sc[k];
            input.xy = g_r.main_xy;
        }
        if (target.fbw != 0 && target.depth) {
            input.target = target;
            gs::Env e{};
            e.fbp = target.fbp;
            e.fbw = target.fbw;
            e.fpsm_mem = target.fpsm;
            e.zbp = target.zbp;
            e.zpsm = target.zpsm;
            e.scy1 = int(target.rows) - 1;
            gs::hw::NativeSurfaces surface{};
            if (gs::hw::native_begin(e, true, surface, true) && surface.depth) {
                input.color_image = surface.color;
                input.depth_image = surface.depth;
                input.color_ownership = surface.color_ownership;
                input.depth_ownership = surface.depth_ownership;
                const auto vk = static_cast<VkCommandBuffer>(surface.cmd);
                auto *bridge_list = static_cast<plume::VulkanCommandList *>(g_r.list.get());
                const auto owned = bridge_list->vk;
                bridge_list->vk = vk;
                auto *list = g_r.list.get();
                auto *color = wrapper(surface.color, surface.width, surface.height, false);
                auto *depth = wrapper(surface.depth, surface.width, surface.height, true);
                list->barriers(plume::RenderBarrierStage::GRAPHICS,
                               plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::SHADER_READ));
                const uint32_t timer = gpu_timer_begin(vk, true, true);
                const uint32_t draws = draw_sun_cascades(*list, surface, input, color, KIND_WORLD);
                gpu_timer_end(vk, timer, draws);
                pbr_executed = (draws > 0);
                const plume::RenderTextureBarrier done[] = {{color, plume::RenderTextureLayout::GENERAL},
                                                            {depth, plume::RenderTextureLayout::GENERAL}};
                list->barriers(plume::RenderBarrierStage::ALL, done, 2);
                bridge_list->vk = owned;
                gs::hw::native_end();
            } else if (surface.cmd) {
                gs::hw::native_end();
            }
        }
        if (pbr_executed) ++g_r.pbr_frames;
        else ++g_r.revert_frames;
    }

    // Step 3: Drain any remaining deferred FX targeting secondary/non-HDR buffers (main-viewport FX
    // already rendered directly into R16G16B16A16_FLOAT hdr_color inside draw_sun_cascades!).
    const uint32_t rem_fx_draws = flush_deferred_fx();

    {
        std::lock_guard<std::mutex> lk(g_shadow_lab_mtx);
        g_shadow_lab_stats.pbr_executed_last = pbr_executed;
        g_shadow_lab_stats.pbr_frames = g_r.pbr_frames;
        g_shadow_lab_stats.revert_frames = g_r.revert_frames;
        g_shadow_lab_stats.deferred_fx_draws = pbr_executed ? (g_shadow_lab_stats.deferred_fx_draws + rem_fx_draws) : rem_fx_draws;
        g_shadow_lab_stats.opaque_casters_last = caster_cnt;
        for (size_t i = 0; i < static_cast<size_t>(RenderPassTag::PASS_COUNT); ++i)
            g_shadow_lab_stats.pass_counts[i] = g_r.pass_counts[i];
    }
    std::fill_n(g_r.pass_counts, static_cast<size_t>(RenderPassTag::PASS_COUNT), 0u);
    g_r.sun_view.reset();
}

// GS ALPHA (A - B) * C + D, A/B/D in {Cs, Cd, 0} and C in {As, Ad, FIX}, as fixed-function blending
// (pipeline key K_GENERIC): each colour's coefficient is k + j*C with k in {0, 1}, j in {-1, 0, 1}.
// Coefficients 1 + C cannot be expressed (counted, drawn as 1); two negative coefficients give 0
// (COLCLAMP = 1 clamps the GS result the same way).
std::atomic<uint64_t> g_blend_approx{0};
uint32_t blend_classes(bool abe, int a, int b, int c, int d) {
    if (!abe) return K_GENERIC | 1u << 16;  // src * 1 + dst * 0
    enum { ZERO, ONE, C, INV_C, NEG_C, ONE_PLUS_C };
    auto cls = [](int k, int j) {
        if (j == 0) return k ? ONE : ZERO;
        if (j > 0) return k ? ONE_PLUS_C : C;
        return k ? INV_C : NEG_C;
    };
    const int src = cls(d == 0, (a == 0) - (b == 0)), dst = cls(d == 1, (a == 1) - (b == 1));
    uint32_t sf, df, op = 0;
    auto f = [&](int x) -> uint32_t {
        if (x == ONE_PLUS_C) {
            g_blend_approx.fetch_add(1);
            return 1;
        }
        return x == ZERO ? 0 : x == ONE ? 1 : x == INV_C ? 3 : 2;
    };
    if (src == NEG_C && dst == NEG_C) sf = 0, df = 0;
    else if (src == NEG_C) sf = 2, df = f(dst), op = 2;  // dst * F - src * C
    else if (dst == NEG_C) sf = f(src), df = 2, op = 1;  // src * F - dst * C
    else sf = f(src), df = f(dst);
    return K_GENERIC | sf << 16 | df << 18 | op << 20 | (c == 1 ? K_CDST : 0u);
}

uint32_t blend_of(const gs::Env &e) {
    if (!e.abe) return B_OPAQUE;
    const int a = e.ba, b = e.bb, d = e.bd;  // 0 Cs, 1 Cd, 2 zero
    if (a == b) return d == 0 ? B_OPAQUE : d == 1 ? B_KEEP : B_OPAQUE;
    if (a == 0 && b == 1 && d == 1) return B_MIX;
    if (a == 0 && b == 2 && d == 1) return B_ADD;
    if (a == 2 && b == 0 && d == 1) return B_REVSUB;
    if (a == 0 && b == 2 && d == 2) return B_SCALE;
    if (a == 1 && b == 2 && d == 0) return B_DST_ADD;
    if (a == 1 && b == 0 && d == 0) return B_INV_MIX;
    return B_OPAQUE;
}

// The GS state RenderStateCommit 0x3620A8 builds from the EE state each packet carries (the
// decompiled setters' values, docs/NATIVE_RENDERER.md "Stage R5" A2 table). Frame and depth buffer
// surfaces and the scissor stay those of the object's first GS draw (stage R1).
struct EeState {
    bool ate = false;
    int atst = 1, afail = 0;
    uint32_t aref = 0;
    int ztst = 1;
    bool zwrite = false;
    bool abe = false;
    int ba = 0, bb = 1, bc = 0, bd = 1;
    uint32_t fix = 0;
    int wms = 0, wmt = 0;
    int32_t k = 0;   // TEX1.K, 1/16 (12-bit signed)
    uint32_t mxl = 0;
    bool mmag = true;
    int mmin = 4;
    bool k_known = true;  // false: the batch does not kick TEX1 and no earlier object set it
};

int32_t sext12(int32_t v) { return (int32_t)((uint32_t)v << 20) >> 20; }

EeState g_last_tex1;  // the TEX1 the last kick left in the GS (a batch with z > 0 does not kick)
bool g_have_tex1 = false;

EeState ee_state(const Packet &p, const Mesh *cpu) {
    EeState r;
    const uint32_t f = p.flags;
    // 0x3620A8 dirty 0x30: CLAMP_1 = !(flags & 0x10) | !(flags & 0x20) << 2 (REPEAT / CLAMP, bounds 0)
    r.wms = ((f >> 4) ^ 1) & 1;
    r.wmt = ((f >> 5) ^ 1) & 1;
    // dirty 0x241: TEST_1 = ztst << 17 | (flags & 0x200 ? (flags & 1 ? 0x1160B : 0x10000) : 0x12001)
    r.ztst = (f & 0x40) ? 2 : 1;
    if (!(f & 0x200)) r.ate = true, r.atst = 0, r.aref = 0, r.afail = 2;   // 0x12001: depth only
    else if (f & 1) r.ate = true, r.atst = 5, r.aref = 0x60, r.afail = 1;  // 0x1160B
    // dirty 0x80: ZBUF_1.ZMSK = !(flags & 0x80)
    r.zwrite = (f & 0x80) != 0;
    // PRIM.ABE = flags & 1 (GIFtag templates, dirty 0x109)
    r.abe = (f & 1) != 0;
    // dirty 0x80000: ALPHA_1 = sel ? 0x44 (Cs, Cd, As, Cd) : 0x48 (Cs, 0, As, Cd), FIX 0
    r.ba = 0, r.bb = p.blend_sel ? 1 : 2, r.bc = 0, r.bd = 1, r.fix = 0;
    // dirty 0x400: TEX1 = (K & 0xFFF) << 32 | 0x120 | (MXL & 7) << 2 -> VU1 qwords 20-22
    // (MMAG 1, MMIN 4 = LINEAR_MIPMAP_NEAREST, L 0, LCM 0); the batch program adds its delta
    r.mmag = true;
    r.mmin = 4;
    const uint32_t kind = p.kind % KIND_COUNT;
    if (kind == KIND_QUEUE || kind == KIND_WORLD) {
        if (cpu && cpu->k_kick) {
            r.k = sext12((p.tex_k & 0xFFF) + cpu->k_delta);
            r.mxl = p.tex_mxl & 7;
        } else if (g_have_tex1) {  // no kick: the GS keeps the last TEX1
            r.k = g_last_tex1.k;
            r.mxl = g_last_tex1.mxl;
        } else {
            r.k_known = false;
        }
        if (r.k_known) {
            g_last_tex1 = r;
            g_have_tex1 = true;
        }
        if (cpu && cpu->k_mixed) {
            g_k_mixed.fetch_add(1);
            // each run kicks its own TEX1 (or keeps the one before): the GS state after the object
            for (const Mesh::KRun &kr : cpu->k_runs)
                if (kr.kick) {
                    g_last_tex1.k = sext12((p.tex_k & 0xFFF) + kr.delta);
                    g_last_tex1.mxl = p.tex_mxl & 7;
                    g_have_tex1 = true;
                }
        }
    } else {
        // the particle / sprite / immediate headers carry *0x4D8BB8 = (int)(bias * 16 - 1000)
        // (0x364068, 0x364328, 0x3645B8, 0x361468, 0x361708, 0x364D18). Immediate geometry and
        // flares: K = template + word + 1000 (the batch programs' encoding, i.e. + bias * 16);
        // particles and sprites: K = template + word (no + 1000, so their level is always 0). Both
        // equal the GS TEX1 in every draw measured (docs/NATIVE_RENDERER.md "Stage R5" A2).
        const int32_t word = (int16_t)(uint16_t)(p.bias_k & 0xFFFF);
        r.k = sext12((p.tex_k & 0xFFF) + word + (kind == KIND_PARTICLE || kind == KIND_SPRITE ? 0 : 1000));
        r.mxl = p.tex_mxl & 7;
    }
    return r;
}

// EE state against the GS registers of the object's first draw (diagnostic only: nothing drawn
// depends on it). Mismatches per kind: test, blend, clamp, z, K, MXL.
uint64_t g_st_n[KIND_COUNT], g_st_mis[KIND_COUNT][6];
std::mutex g_st_mutex;
struct SurfaceCheck { uint64_t matched, mismatched, unobserved; };
std::map<std::array<int32_t, 4>, SurfaceCheck> g_world_surfaces;

DrawSurface reference_surface(const gs::Env &e, uint64_t xy) {
    return {e.fbp, e.fbw, e.fpsm_mem, e.fbmsk, e.zbp, e.zpsm, {e.scx0, e.scy0, e.scx1, e.scy1},
            uint16_t(xy), uint16_t(xy >> 32)};
}

bool same_surface(const DrawSurface &ee, const DrawSurface &reference) {
    return ee.color_base == reference.color_base &&
        ee.color_pitch == reference.color_pitch && ee.color_format == reference.color_format &&
        ee.color_mask == reference.color_mask && ee.depth_base == reference.depth_base &&
        ee.depth_format == reference.depth_format && ee.origin_x == reference.origin_x &&
        ee.origin_y == reference.origin_y &&
        std::equal(std::begin(ee.scissor), std::end(ee.scissor), std::begin(reference.scissor));
}


bool queue_draw_state(const QueueMaterial &material, const gs::Env &e, uint64_t xy) {
    return same_surface(material.surface, reference_surface(e, xy)) &&
           !e.write_none && !e.ate && !e.abe && !e.date && !e.fge && !e.fst && e.iip &&
           !e.fbmsk && !e.zmsk && e.ztst == 2 && !e.lcm && !e.l && e.mmin == 4 && e.bilinear_mag &&
           e.wms == 1 && e.wmt == 1 && e.mxl + 1 == kQueueTextureLevels &&
           std::lround(e.k * 16.0f) == material.bias;
}

bool queue_texture_matches(const QueueMaterial &material, const gs::Env &e) {
    const auto &texture = *material.texture;
    bool matches = e.tme && e.tpsm == gs::PSMT8 && e.cpsm == gs::PSMCT32 &&
                   e.tw == kQueueTextureWidth && e.th == kQueueTextureHeight && e.tcc &&
                   e.tfx == texture.function && e.mxl + 1 == kQueueTextureLevels &&
                   texture.palette_hash == e.pal_hash &&
                   std::equal(texture.colors.begin(), texture.colors.end(), e.pal);
    for (uint32_t l = 0; l < kQueueTextureLevels && matches; ++l)
        matches = e.mip_tbp[l] == material.bases[l] &&
                  e.mip_tbw[l] == ((kQueueTextureWidth >> l) + 63) / 64;
    return matches;
}

const QueueTexture *draw_queue_material(const gs::Env &e) {
    if (!g_queue_material || !g_have_env) return nullptr;
    const auto &material = *g_queue_material;
    const auto &texture = *material.texture;
    if (!queue_texture_matches(material, e)) {
        if (g_queue_mat_bad++ < 5)
            std::fprintf(stderr, "[native] queue material mismatch: GS %u/%u %ux%u %d levels tfx %d "
                         "base %x/%x palette %016llx/%016llx\n",
                         e.tpsm, e.cpsm, e.tw, e.th, e.mxl + 1, e.tfx, e.tbp, material.bases[0],
                         (unsigned long long)e.pal_hash, (unsigned long long)texture.palette_hash);
        return nullptr;
    }
    ++g_queue_mat_good;
    static const bool check = std::getenv("EOD_NATIVE_QUEUE_DENT_CHECK") != nullptr;
    if (check) {
        const auto key = std::make_tuple(texture.content_hash, texture.palette_hash, material.bases[0], e.scy0);
        auto [checked, inserted] = g_queue_verified.emplace(key, true);
        if (inserted) {
            for (uint32_t l = 0; l < kQueueTextureLevels; ++l) {
                gs::Env mip{};
                mip.tpsm = gs::PSMT8;
                mip.tw = kQueueTextureWidth >> l;
                mip.th = kQueueTextureHeight >> l;
                mip.tbp = material.bases[l];
                mip.tbw = e.mip_tbw[l];
                if (!gs::hw::native_texture_region_on_cpu(mip))
                    fatal("queue material oracle cannot read current GS mip");
                for (uint32_t y = 0; y < mip.th; ++y)
                    for (uint32_t x = 0; x < mip.tw; ++x) {
                        const uint8_t source = texture.indices[queue_texture_offset(l) + y * mip.tw + x];
                        const auto reference = gs::read_pixel(gs::PSMT8, x, y, mip.tbp, mip.tbw);
                        ++g_queue_texels;
                        if (source != reference) {
                            if (g_queue_mismatch++ < 5)
                                std::fprintf(stderr, "[native] queue index mismatch: level %u pixel %u,%u EE %u GS %u\n",
                                             l, x, y, source, reference);
                            checked->second = false;
                        }
                    }
            }
        }
        if (!checked->second) return nullptr;
    }
    return &texture;
}

const DrawSurface &draw_surface(const Packet &p, const DrawSurface &reference, bool observed) {
    if (p.kind != KIND_WORLD || p.program != 0x0270 || p.itop != 0x80)
        return reference;
    const DrawSurface &ee = p.world_surface;
    const bool matches = observed && same_surface(ee, reference);
    static const bool check = std::getenv("EOD_NATIVE_WORLD_SURFACE_CHECK") != nullptr;
    if (check) {
        std::lock_guard<std::mutex> lock(g_st_mutex);
        auto &counts = g_world_surfaces[{ee.scissor[0], ee.scissor[1], ee.scissor[2], ee.scissor[3]}];
        if (!observed) ++counts.unobserved;
        else if (matches) ++counts.matched;
        else ++counts.mismatched;
    }
    return matches ? ee : reference;
}

void compare_state(const EeState &r, const gs::Env &e, uint32_t kind) {
    std::lock_guard<std::mutex> lk(g_st_mutex);
    g_st_n[kind]++;
    const bool ate = e.ate && e.atst != 1;
    if (ate != (r.ate && r.atst != 1) || (ate && (e.atst != r.atst || e.aref != r.aref || e.afail != r.afail)))
        g_st_mis[kind][0]++;
    if (e.abe != r.abe || (e.abe && (e.ba != r.ba || e.bb != r.bb || e.bc != r.bc || e.bd != r.bd)))
        g_st_mis[kind][1]++;
    if (e.tme && (e.wms != r.wms || e.wmt != r.wmt)) g_st_mis[kind][2]++;
    if (e.ztst != r.ztst || (!e.zmsk) != r.zwrite) g_st_mis[kind][3]++;
    if (e.tme && e.mmin >= 2 && (int32_t)std::lround(e.k * 16.0f) != r.k) {
        if (g_st_mis[kind][4]++ < 3)
            std::fprintf(stderr, "[native] K mismatch kind %u: GS %d EE %d\n", kind, (int)std::lround(e.k * 16.0f), r.k);
    }
    if (e.tme && (e.mmin != r.mmin || e.bilinear_mag != r.mmag || (uint32_t)e.mxl != r.mxl)) g_st_mis[kind][5]++;
}

void state_report() {
    static constexpr std::array names = {"queue", "world", "water", "shadow", "flare", "particle",
                                         "sprite", "immediate", "cockpit", "hud"};
    static_assert(names.size() == KIND_COUNT, "every native draw kind needs a state report name");
    std::lock_guard<std::mutex> lk(g_st_mutex);
    for (const auto &[rect, result] : g_world_surfaces)
        std::fprintf(stderr, "[native] world EE surface %d,%d-%d,%d: %llu matched, %llu mismatched, %llu unobserved\n",
                     rect[0], rect[1], rect[2], rect[3],
                     (unsigned long long)result.matched, (unsigned long long)result.mismatched,
                     (unsigned long long)result.unobserved);
    for (uint32_t k = 0; k < KIND_COUNT; k++) {
        if (!g_st_n[k]) continue;
        std::fprintf(stderr, "[native] EE state vs GS %s: %llu objects, mismatches test %llu blend %llu clamp %llu z %llu K %llu MXL/filter %llu\n",
                     names[k], (unsigned long long)g_st_n[k], (unsigned long long)g_st_mis[k][0], (unsigned long long)g_st_mis[k][1],
                     (unsigned long long)g_st_mis[k][2], (unsigned long long)g_st_mis[k][3], (unsigned long long)g_st_mis[k][4],
                     (unsigned long long)g_st_mis[k][5]);
    }
    std::fprintf(stderr, "[native] run K check: %llu objects match the GS K sequence, %llu do not\n",
                 (unsigned long long)g_runk_ok, (unsigned long long)g_runk_bad);
    std::fprintf(stderr, "[native] R5 A2: mip textures %llu (MXL clamped %llu, level in rendered pages %llu), alpha-fail second passes %llu, K mixed batches %llu, blend 1+C approximated %llu, Ad blends %llu\n",
                 (unsigned long long)g_mip_textures.load(), (unsigned long long)g_mip_clamped.load(), (unsigned long long)g_mip_rt.load(),
                 (unsigned long long)g_afail_second.load(), (unsigned long long)g_k_mixed.load(),
                 (unsigned long long)g_blend_approx.load(), (unsigned long long)g_blend_ad.load());
}

// EOD_NATIVE_QCHECK=1 (diagnostic): the GS Q of an object's first textured vertex against 1 / w of
// the native vertex nearest to it on screen (the LOD uses log2(1 / Q)); printed at exit.
std::vector<double> g_qratio;
std::vector<int32_t> g_gs_k;  // distinct consecutive GS TEX1.K values of the current object's draws
// the GS K sequence is a subsequence of the per-run K the native object uses
void run_k_check(const std::vector<int32_t> &run_k) {
    size_t j = 0;
    for (size_t i = 0; i < run_k.size() && j < g_gs_k.size(); i++)
        if (run_k[i] == g_gs_k[j]) j++;
    if (j == g_gs_k.size()) {
        g_runk_ok++;
        return;
    }
    if (g_runk_bad++ < 4) {
        std::string a, b;
        for (int32_t k : run_k) a += " " + std::to_string(k);
        for (int32_t k : g_gs_k) b += " " + std::to_string(k);
        std::fprintf(stderr, "[native] run K mismatch: native%s | GS%s\n", a.c_str(), b.c_str());
    }
}
void q_check(const gs::Env &e, const gs::Vertex &v) {
    static const bool on = std::getenv("EOD_NATIVE_QCHECK") != nullptr;
    if (!on || !e.tme || e.fst || g_qratio.size() >= 20000) return;
    if (g_cur.kind != KIND_QUEUE && g_cur.kind != KIND_WORLD) return;
    auto it = g_r.meshes.find(g_cur.mesh);
    if (it == g_r.meshes.end() || !it->second->cpu || !(v.q > 0)) return;
    static const bool hooked = (diff_add_exit_report([] {
        if (g_qratio.empty()) return;
        std::sort(g_qratio.begin(), g_qratio.end());
        const size_t n = g_qratio.size();
        std::fprintf(stderr, "[native] Q check: %zu vertices, (1/Q) / (w w_scale) p5 %.4f median %.4f p95 %.4f\n", n,
                     g_qratio[n / 20], g_qratio[n / 2], g_qratio[n - 1 - n / 20]);
    }), true);
    (void)hooked;
    double a[4][4];
    screen_matrix(g_cur, a);
    const double xo = (double)(g_xyoffset & 0xFFFF), yo = (double)((g_xyoffset >> 32) & 0xFFFF);
    double best = 1e30, bw = 0;
    for (const Vertex &mv : it->second->cpu->vertices) {
        double sc[4];
        for (int r = 0; r < 4; r++) sc[r] = a[r][0] * mv.p[0] + a[r][1] * mv.p[1] + a[r][2] * mv.p[2] + a[r][3];
        if (!(sc[3] > 0)) continue;
        const double dx = sc[0] / sc[3] * 16.0 - xo - v.x, dy = sc[1] / sc[3] * 16.0 - yo - v.y;
        const double d = dx * dx + dy * dy;
        if (d < best) best = d, bw = sc[3];
    }
    if (best < 4.0 && bw > 0) {
        g_qratio.push_back((1.0 / v.q) / (bw * (double)g_cur.w_scale));
        static int shown = 0;
        if (shown++ < 4)
            std::fprintf(stderr, "[native] Q check sample: ratio %.7f near %.5f far %.3f fov %.6f vp %.1f x %.1f aspect %.5f fw %.4f\n",
                         (1.0 / v.q) / bw, g_cur.near_z, g_cur.far_z, g_cur.fov_scale, g_cur.viewport[2], g_cur.viewport[3],
                         g_cur.aspect, g_cur.fov_scale * g_cur.viewport[2] * 0.5);
    }
}

// Synthesize the GS draw environment directly from live VIF1 DIRECT GS registers + EE-captured
// PRIM/TEX1 state when VU1 execution is bypassed for a Plume-owned object.
const gs::Env &synthesize_direct_env(const Packet &p, const EeState &rs, uint64_t &xy_out) {
    // 0x3620A8 (RenderStateCommit): PRIM = (flags & 0x100 ? 2 : 4) | 0x18 (IIP|TME) | FGE | ABE.
    const uint32_t attr = ((p.flags & 0x100u) ? 2u : 4u) | 0x18u |
                          ((p.flags & 0x8u) << 2) | ((p.flags & 0x1u) << 6);
    if (rs.k_known) {
        const uint64_t tex1 = 0x120ull | (uint64_t(rs.mxl & 7u) << 2) |
                              (uint64_t(rs.k & 0xFFFu) << 32);
        const uint64_t prev = gs::st.ctx[0].tex1;
        if (prev != tex1) {
            gs::st.ctx[0].tex1 = tex1;
            // Only bump g_reg_gen if MXL/MMIN/MMAG changed; K-only changes don't affect texture decoding.
            if (((prev ^ tex1) & ~(0xFFFull << 32)) != 0) gs::g_reg_gen++;
        }
    }
    gs::st.prim = attr;
    xy_out = gs::st.ctx[0].xyoffset;
    return gs::world_strip_env(attr);
}

// The current object is complete: queue it with the GS state it had.
void finalize(const PreparedWorldStrip *strip) {
    if (!g_active || g_finalized) return;
    g_finalized = true;
    FrameStats &fs = g_frames[g_cur.frame];
    const uint32_t kind = g_cur.kind % KIND_COUNT;
    // The indoor scene excludes outdoor display objects (flags, birds,
    // particles and far scenery) in addition to the static track pass.
    bool outside=false;
    // Immediate HUD batches can cross a vblank before the world pass.
    // Use the scene captured on submission instead of matching frame IDs.
    if (g_cur.paint_interior) {
        outside=kind!=KIND_QUEUE;
        if (!outside) {
            float distance2=0;
            for (int i=0; i<3; ++i) {
                const float d=g_cur.model[4*i+3]-g_r.interior_view.matrix[12+i];
                distance2+=d*d;
            }
            outside=distance2>9.f;  // car parts sit within 2.6 units; road signs can stand closer than 5
        }
    }
    if (outside || gs::g_skip_frame) {
        fs.skipped++;
        fs.k_skipped[kind]++;
        return;
    }
    if (!init()) {
        fs.lost++;
        fs.k_lost[kind]++;
        return;
    }
    if (modern::g_on && modern::live()) {  // the Modern renderer draws these batches itself
        fs.lost++;
        fs.k_lost[kind]++;
        return;
    }
    if (g_config.remaster_engine &&
        (kind == KIND_WORLD || kind == KIND_QUEUE || kind == KIND_SHADOW || kind == KIND_WATER)) {
        // Halo 2 Anniversary Remaster engine owns 100% of 3D geometry & real 3-cascade CSM shadows.
        // Suppress legacy 3D & PS2 blob shadows; record main_target so finish_remaster_3d() draws
        // into it strictly BEFORE 2D HUD / menus composite on top!
        if (kind == KIND_WORLD || kind == KIND_QUEUE) {
            g_r.remaster_3d_seen = true;
            if (g_have_env && !g_r.has_main_target && g_env.fbw > 0) {
                g_r.main_target = {g_env.fbp, g_env.fbw, g_env.fpsm_mem, g_env.zbp, g_env.zpsm,
                                   static_cast<uint32_t>(std::max(1, g_env.scy1 + 1))};
                g_r.has_main_target = true;
            }
        }
        return;
    }
    const auto ready = g_queue_material ? g_queue_material->readiness : nullptr;
    const auto pinned = ready ? g_queue_resources.find(ready) : g_queue_resources.end();
    GpuMesh *mesh = strip ? strip->mesh : pinned != g_queue_resources.end() ? pinned->second.mesh.get() :
                    g_cur.mesh ? gpu_mesh(g_cur.mesh) : nullptr;
    if ((g_cur.mesh && !mesh) || (mesh && !mesh->buf && !mesh->cpu->indices.empty())) {
        fs.lost++;
        fs.k_lost[kind]++;
        return;
    }
    if (kind == KIND_SHADOW) {
        // Flush any pending opaque world/queue draws so s.depth is populated before shadow volumes
        if (!g_r.pending.empty()) flush();
        if (!g_r.has_main_target) {
            fs.lost++;
            fs.k_lost[KIND_SHADOW]++;
            return;
        }
        Item it{};
        it.p = g_cur;
        it.mesh = mesh;
        screen_matrix(g_cur, it.a);
        it.ox = (float)(g_r.main_xy & 0xFFFF) / 16.0f;
        it.oy = (float)((g_r.main_xy >> 32) & 0xFFFF) / 16.0f;
        it.zscale = (float)(1.0 / depth_range(g_r.main_target.zpsm));
        // pass 1: one 5-bit step added, pass 0: one step subtracted (0x363708). The depth test is
        // the shader's (0x362968 Z copy, GEQUAL on the complement).
        const bool front = (g_cur.itop & 1u) != 0;
        const uint32_t blend = front ? B_ADD : B_REVSUB;
        // the decoder's shadow strips are wound so that culling BACK keeps one side and FRONT the
        // other (EOD_NATIVE_SHADOW_TEST=1, no depth test: the two passes cancel to 55 px of 307,200)
        const uint32_t cull = front ? 1u : 2u;
        // no depth attachment, color mask = 0xF, blend_alpha = 1
        // the GS clips nothing in z (VU1 guard-band clip only): the extruded far side stays (K_NOCLIP)
        it.pipeline = blend | (0xFu << 8) | (cull << 12) | (1u << 14) | K_NOCLIP;
        for (int i = 0; i < 4; i++) it.sc[i] = g_r.main_sc[i];
        g_r.shadow_pending.push_back(it);
        return;
    }
    if (!g_r.shadow_pending.empty()) flush_shadows();
    static const bool state_hooked = (diff_add_exit_report(state_report), true);
    (void)state_hooked;
    const EeState rs = ee_state(g_cur, mesh ? mesh->cpu.get() : nullptr);
    const gs::Env &e = g_have_env ? g_env : synthesize_direct_env(g_cur, rs, g_xyoffset);
    const uint64_t xy = g_xyoffset;
    if (mesh && mesh->cpu->k_mixed && !mesh->cpu->k_runs.empty() && !g_gs_k.empty()) {
        std::vector<int32_t> rk;
        int32_t k = rs.k;
        for (const Mesh::KRun &kr : mesh->cpu->k_runs) {
            if (kr.kick) k = sext12((g_cur.tex_k & 0xFFF) + kr.delta);
            rk.push_back(k);
        }
        run_k_check(rk);
    }
    compare_state(rs, e, kind);
    const bool zwrite = rs.zwrite, ztest = rs.ztst >= 2;
    const DrawSurface reference = reference_surface(e, xy);
    const bool queue_admitted = g_queue_omitted || g_queue_reference;
    const DrawSurface &surface = queue_admitted ? g_queue_material->surface :
                                 draw_surface(g_cur, reference, true);
    const int32_t *scissor = surface.scissor;
    const size_t pt_idx = static_cast<size_t>(g_cur.pass_tag);
    if (pt_idx < static_cast<size_t>(RenderPassTag::PASS_COUNT)) ++g_r.pass_counts[pt_idx];
    const bool defer_this_fx = decoupled_gi_active() && !g_r.draining_deferred_fx &&
        (g_cur.pass_tag == RenderPassTag::PASS_PARTICLE || g_cur.pass_tag == RenderPassTag::PASS_FLARE);
    Target tg{surface.color_base, surface.color_pitch, surface.color_format, surface.depth_base,
              surface.depth_format, uint32_t(scissor[3]) + 1, zwrite || ztest};
    if (!defer_this_fx) {
        if (!g_r.pending.empty() && !(tg == g_r.target)) flush();
        g_r.target = tg;
        if (tg.depth) {
            g_r.main_target = tg;
            g_r.has_main_target = true;
            g_r.main_xy = xy;
            std::copy_n(scissor, 4, g_r.main_sc);
        }
    }
    auto emit_pass_item = [&](const Item &em) {
        if (em.p.pass_tag == RenderPassTag::PASS_SKY && decoupled_gi_active() &&
            !g_classic_sky.load(std::memory_order_relaxed) && !g_r.draining_deferred_fx) {
            // Option 1: suppress ONLY the 32 opaque banded 8-bit PS2 sky-dome tiles (Pass 2B fills depth==0 with 4K HDRI),
            // and defer all horizon landmark cards (ho-1, city3, treew4*, horiz*, ma-trew1, dark-1) to Pass 2C over the 4K HDRI!
            const bool is_sky_tile = (em.tex && em.tex->mat >= 0 &&
                                      g_mats[size_t(em.tex->mat)].surface == "sky" &&
                                      em.tex->alpha_min >= 250);
            if (is_sky_tile) return;
            g_r.deferred_fx.push_back({g_r.has_main_target ? g_r.main_target : tg, em});
            return;
        }
        if (defer_this_fx) {
            observe_dynamic_light(em);
            g_r.deferred_fx.push_back({tg, em});
        } else {
            g_r.pending.push_back(em);
        }
    };
    Item it{};
    it.p = g_cur;
    it.mesh = mesh;
    if (strip) it.world_strip = *strip;
    // Every game frame is drawn once at its own sim tick (presents above 60 Hz re-show the image),
    // so the camera and every object use the tick pose: no blending between ticks.
    screen_matrix(it.p, it.a, kind == KIND_QUEUE && mesh && mesh->cpu->skinned);
    it.ox = float(surface.origin_x) / 16.0f;
    it.oy = float(surface.origin_y) / 16.0f;
    it.zscale = (float)(1.0 / depth_range(surface.depth_format));
    PushConstants &pc = it.pc;
    // model-space light (VU1 vf12): the model axes . light, times light.w
    for (int c = 0; c < 3; c++) {
        double l = 0;
        for (int r = 0; r < 3; r++) l += (double)g_cur.model[r * 4 + c] * g_cur.light[r];
        pc.light[c] = (float)(l * g_cur.light[3]);
    }
    std::memcpy(pc.diffuse, g_cur.colour_a, 16);
    std::memcpy(pc.ambient, g_cur.colour_b, 16);
    // Water and flare immediate packets use ITOP 0x200. VU1 0x04C0 takes
    // their alpha from each vertex's STQ.z, as emitted by 0x361708.
    pc.ambient[3] = (kind == KIND_WATER || kind == KIND_FLARE) ? -1.0f : (float)(g_cur.itop & 0xFF);
    // q17 (setup 0x0000): h = -normalize(M^T (camera forward + light)), the car highlight's half vector
    {
        double h[3], len = 0;
        for (int c = 0; c < 3; c++) {
            h[c] = 0;
            for (int r = 0; r < 3; r++) h[c] += (double)g_cur.model[r * 4 + c] * ((double)g_cur.rotation[6 + r] + g_cur.light[r]);
            len += h[c] * h[c];
        }
        const double k = len > 0 ? -1.0 / std::sqrt(len) : 0.0;
        pc.light[3] = (float)(h[0] * k);
        pc.diffuse[3] = (float)(h[1] * k);
        const float hz = (float)(h[2] * k);
        std::memcpy(&pc.mode[3], &hz, 4);
    }
    static const uint32_t ab = std::getenv("EOD_R5A2_OFF") ? (uint32_t)std::strtoul(std::getenv("EOD_R5A2_OFF"), nullptr, 0) : 0u;
    const QueueTexture *queue_texture = draw_queue_material(e);
    if (g_queue_omitted && (!queue_texture || pinned == g_queue_resources.end()))
        fatal("queue dent omitted before its native inputs were ready");
    Texture *live_livery = (!strip && g_cur.livery_id != 0 && (g_cur.program == 0x2E0 || (g_cur.program == 0x2A8 && is_unglossed_livery(g_cur.livery_id))))
                               ? resolve_live_livery_texture(g_cur.livery_id)
                               : nullptr;
    if (strip) {
        it.tex = strip->texture;
    } else if (live_livery) {
        it.tex = live_livery;
    } else if (queue_texture && pinned != g_queue_resources.end()) {
        it.tex = pinned->second.texture.get();
        it.tex->last_use = g_r.vb;
    } else {
        it.tex = texture(e, fs, rs.mmin >= 2 && !(ab & 1) ? rs.mxl : 0, false, false, queue_texture);
    }
    const bool replacement = it.tex && it.tex->replacement_id;
    uint32_t m = 0;
    if (it.tex) {
        // TEX0 TCC/TFX as the texture manager's TEX0 (0x35F9A0) left them; size from the decoded texture
        m |= M_TME | (e.tcc ? M_TCC : 0) | uint32_t(e.tfx & 3) << M_TFX_SHIFT;
        uint32_t lw = 0, lh = 0;
        while ((1u << lw) < it.tex->w) lw++;
        while ((1u << lh) < it.tex->h) lh++;
        m |= lw << M_TW_SHIFT | lh << M_TH_SHIFT | std::min(it.tex->guest_levels - 1, 7u) << M_MXL_SHIFT | (rs.mmag ? M_MMAG : 0) |
             (uint32_t)rs.mmin << M_MMIN_SHIFT | (uint32_t)rs.wms << M_WMS_SHIFT | (uint32_t)rs.wmt << M_WMT_SHIFT;
        it.sampler = 0;  // the shader addresses and filters the texels itself (GS bilinear, 4-bit weights)
        // Live liveries bind hardware trilinear + anisotropic sampler (8..15) across the full mip chain.
        if (live_livery) it.sampler = 8u | (rs.wms != 0 ? 2u : 0u) | (rs.wmt != 0 ? 4u : 0u);
        // Replacement UVs remain normalized. Use the existing hardware sampler path to
        // preserve detail in the larger image and choose from its entire mip chain.
        else if (replacement) it.sampler = (rs.mmag ? 1u : 0u) | (rs.wms != 0 ? 2u : 0u) | (rs.wmt != 0 ? 4u : 0u);
        else if (ab & 4) it.sampler = (e.bilinear_mag ? 1u : 0u) | (e.wms != 0 ? 2u : 0u) | (e.wmt != 0 ? 4u : 0u);
        if (it.tex->guest_levels > 1) fs.mipmapped++;
    }
    if (rs.ate) m |= M_ATE | (uint32_t)(rs.atst & 7) << M_ATST_SHIFT | M_AFAIL_DISCARD;
    if (rs.bc == 2) m |= M_CFIX;
    if (g_cur.program == 0x2E0) m |= M_SPEC;  // car bodies: vertex alpha is the highlight
    pc.mode[1] = rs.aref & 0xFF;
    pc.mode[2] = (rs.fix & 0xFF) | ((uint32_t)rs.k & 0xFFF) << Z_K_SHIFT |
                 ((replacement || (ab & 4)) ? 0x80000000u : 0u);
    if (it.tex && !replacement && it.tex->guest_levels > 1 && mesh && mesh->cpu->k_mixed && !mesh->cpu->k_runs.empty() &&
        (kind == KIND_QUEUE || kind == KIND_WORLD)) {
        int32_t k = rs.k;
        for (const Mesh::KRun &kr : mesh->cpu->k_runs) {
            if (kr.kick) k = sext12((g_cur.tex_k & 0xFFF) + kr.delta);
            it.run_k.push_back(k);
        }
    }
    if (g_cur.fge) {
        // GS PRIM.FGE from the render flags (0x365540 -> 0x4D8BC8 bit 3). No retail path sets it
        // (docs/NATIVE_RENDERER.md "Stage R5"), and VU1's XYZF2 w word is not a fog coefficient, so
        // there is no F to pass: count the draw and leave it unfogged. FOGCOL (0x365428, state
        // 0x4D8B80) rides in mode.y bits 8..31 for the shader's M_FGE stage.
        pc.mode[1] |= (g_cur.fogcol & 0xFFFFFF) << 8;
        if (g_fge_draws.fetch_add(1) == 0)
            std::fprintf(stderr, "[native] fog: FGE draw (batch %08x program %04x): per-vertex F not decoded\n",
                         g_cur.batch, g_cur.program);
    }
    pc.mode[0] = m;
    // mode.w is the half vector's z only for M_SPEC; otherwise its bit 31 is the shader's shadow
    // flag (S_ON), so a negative z would send an ordinary draw to shadow_ps
    if (!(m & M_SPEC)) pc.mode[3] = 0;
    // pipeline key: blend | z function << 4 | z write << 6 | depth << 7 | colour mask << 8
    const uint32_t zf = !ztest ? (e.ztst == 0 ? 3u : 0u) : e.ztst == 2 ? 1u : 2u;
    const uint32_t full = (surface.color_format & 0xF) == 0x1 ? 0xFFFFFFu : 0xFFFFFFFFu;
    uint32_t mask = 0;
    for (int ch = 0; ch < 4; ch++) {
        const uint32_t bits = 0xFFu << (ch * 8);
        if ((full & bits) && (surface.color_mask & bits) != bits) mask |= 1u << ch;
    }
    const uint32_t blend = blend_classes(rs.abe, rs.ba, rs.bb, rs.bc, rs.bd);
    if (rs.bc == 1) g_blend_ad.fetch_add(1);
    it.pipeline = blend | zf << 4 | (zwrite ? 1u : 0u) << 6 | (tg.depth ? 1u : 0u) << 7 | mask << 8;
    std::copy_n(scissor, 4, it.sc);
    // Alpha test (TEST.ATE/ATST/AREF/AFAIL): the pixels that pass are drawn as the state says; the
    // ones that fail write what AFAIL keeps (FB_ONLY: colour, ZB_ONLY: depth, RGB_ONLY: RGB), drawn
    // as a second pass over the same object with the test inverted.
    if (ab & 2) {  // A/B: R4 alpha test (KEEP / ZB_ONLY discard, FB_ONLY / RGB_ONLY drawn as pass)
        if (rs.afail == 1 || rs.afail == 3) it.pc.mode[0] &= ~M_AFAIL_DISCARD;
        g_r.pending.push_back(it);
        return;
    }
    if (g_world_strip_reference.texture) {
        const auto &reference_draw = g_world_strip_reference;
        if (it.tex != reference_draw.texture || it.mesh != reference_draw.mesh ||
            it.pipeline != reference_draw.pipeline || it.sampler != reference_draw.sampler || rs.ate)
            fatal("world strip reference draw changed before finalization");
        it.world_strip = reference_draw;
        it.world_strip_reference = true;
        g_world_strip_reference = {};
    }
    if (ready && queue_texture && it.tex && mesh && mesh->buf) {
        ++g_queue_objects_eligible;
        const bool state = queue_draw_state(*g_queue_material, e, xy) &&
                           rs.mxl + 1 == kQueueTextureLevels && rs.k_known && rs.k == g_queue_material->bias;
        const bool geometry = mesh->cpu->indices.size() == 3 * size_t(g_queue_material->triangles) &&
                              fs.suppressed - g_queue_first_suppressed == g_queue_material->triangles &&
                              !mesh->cpu->transient &&
                              std::all_of(it.run_k.begin(), it.run_k.end(),
                                          [&](int32_t k) { return k == g_queue_material->bias; });
        g_queue_state_declines += !state;
        g_queue_geometry_declines += !geometry;
        if (state && geometry) {
            if (pinned == g_queue_resources.end()) {
                const auto tex = g_r.textures.find(it.tex->key);
                const auto geo = g_r.meshes.find(g_cur.mesh);
                if (tex != g_r.textures.end() && geo != g_r.meshes.end())
                    g_queue_resources.emplace(ready, QueueResources{geo->second, tex->second});
            }
            it.queue_ready = ready;
            it.queue_omitted = g_queue_omitted;
            it.queue_reference = g_queue_reference;
        }
    }
    if (queue_admitted && !it.queue_ready)
        fatal("prepared queue dent draw did not cover the complete ordered part");
    if (!rs.ate || rs.atst == 1) {
        it.pc.mode[0] &= ~(M_ATE | M_AFAIL_DISCARD);
        g_r.pending.push_back(std::move(it));
        return;
    }
    uint32_t fail_mask = 0;
    bool fail_z = false;
    switch (rs.afail) {
    case 1: fail_mask = mask; break;                    // FB_ONLY
    case 2: fail_z = zwrite; break;                     // ZB_ONLY
    case 3: fail_mask = mask & 7u; break;               // RGB_ONLY
    default: break;                                     // KEEP
    }
    if (rs.afail == 1 && !zwrite) {  // the failing pixels write what the passing ones do: one pass
        it.pc.mode[0] &= ~(M_ATE | M_AFAIL_DISCARD);
        g_r.pending.push_back(it);
        return;
    }
    // Exact alpha-bounds culling (preserves PS2 alpha-test parity on both Classic & Modern):
    // when texel [alpha_min, alpha_max] + constant vertex alpha provably make 100% of fragments
    // pass or fail the alpha test, omit the provably-empty pass and strip M_ATE so the surviving
    // pass runs on the zero-discard Early-Z/HSR pipeline.
    // Note: for TFX=DECAL(1) or HIGHLIGHT2(3) with TCC=1, fragment alpha depends ONLY on texel alpha
    // (vertex alpha / M_SPEC does not enter alpha), so M_SPEC draws with opaque textures also cull cleanly.
    const uint32_t tfx_cull = (m >> M_TFX_SHIFT) & 3u;
    const bool tex_alpha_only = it.tex && (m & M_TCC) && (tfx_cull == 1u || tfx_cull == 3u);
    if (!g_config.remaster_engine && (tex_alpha_only || (!(m & M_SPEC) && pc.ambient[3] >= 0.0f)) &&
        kind != KIND_WATER && kind != KIND_PARTICLE && kind != KIND_SPRITE) {
        const uint32_t va = pc.ambient[3] >= 0.0f ? std::min<uint32_t>((uint32_t)std::floor(pc.ambient[3]), 255u) : 0u;
        uint32_t a_lo = va, a_hi = va;
        if (it.tex && (m & M_TCC)) {
            const uint32_t tfx = (m >> M_TFX_SHIFT) & 3u;
            const uint32_t t_lo = it.tex->alpha_min, t_hi = it.tex->alpha_max;
            // Conservative 1-LSB margin when texture has varying alpha; exact when uniform.
            const uint32_t c_lo = (t_lo == t_hi || t_lo == 0) ? t_lo : (t_lo - 1u);
            const uint32_t c_hi = (t_lo == t_hi || t_hi == 255u) ? t_hi : (t_hi + 1u);
            if (tfx == 0) {
                a_lo = std::min<uint32_t>((c_lo * va) >> 7, 255u);
                a_hi = std::min<uint32_t>((c_hi * va) >> 7, 255u);
            } else if (tfx == 2) {
                a_lo = std::min<uint32_t>(c_lo + va, 255u);
                a_hi = std::min<uint32_t>(c_hi + va, 255u);
            } else {
                a_lo = c_lo;
                a_hi = c_hi;
            }
        }
        bool always_pass = false, always_fail = false;
        switch (rs.atst & 7) {
        case 0: always_fail = true; break;
        case 1: always_pass = true; break;
        case 2: always_pass = a_hi < rs.aref; always_fail = a_lo >= rs.aref; break;   // LESS
        case 3: always_pass = a_hi <= rs.aref; always_fail = a_lo > rs.aref; break;   // LEQUAL
        case 4: always_pass = (a_lo == rs.aref && a_hi == rs.aref); always_fail = (a_hi < rs.aref || a_lo > rs.aref); break;
        case 5: always_pass = a_lo >= rs.aref; always_fail = a_hi < rs.aref; break;   // GEQUAL
        case 6: always_pass = a_lo > rs.aref; always_fail = a_hi <= rs.aref; break;   // GREATER
        default: always_pass = (a_hi < rs.aref || a_lo > rs.aref); always_fail = (a_lo == rs.aref && a_hi == rs.aref); break;
        }
        if (always_pass) {
            it.pc.mode[0] &= ~(M_ATE | M_AFAIL_DISCARD);
            emit_pass_item(it);
            return;
        }
        if (always_fail) {
            if (fail_mask || fail_z) {
                Item f = it;
                f.second = false;  // sole emitted pass for this object (preserves P1 frame accounting)
                f.pc.mode[0] &= ~(M_ATE | M_AFAIL_DISCARD | M_FAILED);
                f.pipeline = (it.pipeline & ~(0x40u | 0xF00u)) | (fail_z ? 0x40u : 0u) | fail_mask << 8;
                emit_pass_item(f);
            } else {
                // Provably draws zero pixels (KEEP): count as drawn empty to preserve P1 parity.
                fs.drawn++;
                fs.k_drawn[kind]++;
                fs.empty++;
            }
            return;
        }
    }
    if (rs.atst != 0) emit_pass_item(it);  // NEVER: no pixel passes
    if (fail_mask || fail_z) {
        Item f = it;
        f.second = true;
        f.pc.mode[0] |= M_FAILED;
        f.pipeline = (it.pipeline & ~(0x40u | 0xF00u)) | (fail_z ? 0x40u : 0u) | fail_mask << 8;
        emit_pass_item(f);
        g_afail_second.fetch_add(1);
        if (m & M_SPEC) {
            if (g_gpu.afail_spec++ < 8 && std::getenv("EOD_GPU_PROF"))
                std::fprintf(stderr, "[afail-spec] kind=%u prog=%x tfx=%u tcc=%d atst=%d aref=%u afail=%d tex_a=%u..%u va=%.0f cls=%d\n",
                             kind, g_cur.program, (m >> M_TFX_SHIFT) & 3u, (m & M_TCC) != 0, rs.atst, rs.aref, rs.afail,
                             it.tex ? it.tex->alpha_min : 0, it.tex ? it.tex->alpha_max : 0, pc.ambient[3],
                             (it.tex && it.tex->mat >= 0) ? (int)g_mats[it.tex->mat].cls : -1);
        } else if (it.tex && it.tex->alpha_min < it.tex->alpha_max) {
            if (g_gpu.afail_mixed++ < 8 && std::getenv("EOD_GPU_PROF"))
                std::fprintf(stderr, "[afail-mix] kind=%u prog=%x tfx=%u tcc=%d atst=%d aref=%u afail=%d tex_a=%u..%u va=%.0f cls=%d\n",
                             kind, g_cur.program, (m >> M_TFX_SHIFT) & 3u, (m & M_TCC) != 0, rs.atst, rs.aref, rs.afail,
                             it.tex->alpha_min, it.tex->alpha_max, pc.ambient[3],
                             (it.tex->mat >= 0) ? (int)g_mats[it.tex->mat].cls : -1);
        } else g_gpu.afail_other++;
    }
}

void finish_remaster_3d() {
    if (!g_config.remaster_engine || !g_r.remaster_3d_seen || g_r.remaster_drawn || !g_r.has_main_target)
        return;
    flush();
    const Target &target = g_r.main_target;
    gs::Env e{};
    e.fbp = target.fbp;
    e.fbw = target.fbw;
    e.fpsm_mem = target.fpsm;
    e.zbp = target.zbp;
    e.zpsm = target.zpsm;
    e.scy1 = target.rows - 1;
    gs::hw::NativeSurfaces surface{};
    // require_no_readback = false because Pass 4 overwrites the color target cleanly.
    if (gs::hw::native_begin(e, false, surface, false)) {
        remaster::OutputTarget out{};
        out.vk_command_buffer = surface.cmd;
        out.vk_color_image = surface.color;
        out.width = surface.width;
        out.height = surface.height;
        if (remaster::render_frame(out)) {
            g_r.remaster_drawn = true;
        }
        gs::hw::native_end();
    }
}

void end_vblank(uint64_t vb) {
    // Only render here if 3D was seen and no 2D/HUD pass already triggered finish_remaster_3d().
    // Pure 2D menus (remaster_3d_seen == false) NEVER run remaster::render_frame()!
    finish_remaster_3d();
    g_r.remaster_3d_seen = false;
    g_r.remaster_drawn = false;
    // Simulation vblanks can outrun render submissions during loading and
    // fast-forward. Associate the work since the last vblank with its real
    // Vulkan fence before freeing any images, framebuffers, or mesh buffers.
    const auto submission = gs::hw::native_submission();
    auto &fences = g_r.submission_vblanks;
    if (!fences.empty() && fences.back().second == submission.recording)
        fences.back().first = g_r.vb;
    else
        fences.emplace_back(g_r.vb, submission.recording);
    while (!fences.empty() && fences.front().second <= submission.completed) {
        g_r.first_uncompleted_vblank = fences.front().first + 1;
        fences.pop_front();
    }
    flush_deferred_fx();
    g_r.sun_view.reset();
    g_r.split_shadow_view = -1;
    g_r.vb = vb;
    if (scene_capture_log()) {
        if (g_r.scene_draws[size_t(SceneStage::Reflection)]) {
            auto *m = g_r.scene_material_draws;
            std::fprintf(stderr, "[scene-input] vb %llu paint %u chrome %u glass %u\n",
                         (unsigned long long)vb, m[C_PAINT], m[C_CHROME], m[C_GLASS]);
        }
        std::fill_n(g_r.scene_material_draws, std::size(g_r.scene_material_draws), 0u);
        for (size_t i = 0; i < size_t(SceneStage::Count); ++i) {
            if (g_r.scene_captures[i] || g_r.scene_draws[i])
                std::fprintf(stderr, "[scene-input] vb %llu stage %zu captures %u draws %u\n",
                             (unsigned long long)vb, i, g_r.scene_captures[i], g_r.scene_draws[i]);
            g_r.scene_captures[i] = g_r.scene_draws[i] = 0;
        }
    }
    gpu_timer_end_vblank(vb);
    {
        static const bool fps_on = std::getenv("EOD_FPS") != nullptr;
        if (fps_on && g_r.ok) {
            ++g_r.r02b_win_frames;
            const uint64_t now_us = platform_time_us();
            if (!g_r.r02b_last_log_us) g_r.r02b_last_log_us = now_us;
            if (now_us - g_r.r02b_last_log_us >= 5000000ull && g_r.r02b_win_frames > 0) {
                const double inv_f = 1.0 / double(g_r.r02b_win_frames);
                uint64_t mega_bytes = 0;
                for (const auto &pg : g_r.mega_vb_pages) mega_bytes += uint64_t(pg.used_verts) * sizeof(Vertex);
                LOG(LOG_CORE,
                    "[R02B_BATCH] items/f=%.1f -> draws/f=%.1f (world %.0f->%.0f, queue %.0f->%.0f, shadow %.0f->%.0f) "
                    "obj_fin=%llu dir_fin=%llu mega_vb=%.1fMB(%zu pg) pso_pre=%u pso_rt=%u | "
                    "GS_ms(obj=%.1f prep=%.1f vk=%.1f nb=%.1f sh=%.1f flushes=%llu)",
                    g_r.r02b_win_items * inv_f, g_r.r02b_win_draws * inv_f,
                    g_r.r02b_win_world_items * inv_f, g_r.r02b_win_world_draws * inv_f,
                    g_r.r02b_win_queue_items * inv_f, g_r.r02b_win_queue_draws * inv_f,
                    g_r.r02b_win_shadow_items * inv_f, g_r.r02b_win_shadow_draws * inv_f,
                    (unsigned long long)g_r.r02b_win_obj_fin, (unsigned long long)g_r.r02b_win_dir_fin,
                    mega_bytes / (1024.0 * 1024.0), g_r.mega_vb_pages.size(),
                    g_r.scene.prewarmed_count(), g_r.scene.runtime_compiles(),
                    g_r.prof_obj_fin_us / 1000.0, g_r.prof_flush_prep_us / 1000.0,
                    g_r.prof_flush_vk_us / 1000.0, g_r.prof_native_begin_us / 1000.0,
                    g_r.prof_shadow_us / 1000.0, (unsigned long long)g_r.prof_flushes);
                g_r.r02b_last_log_us = now_us;
                g_r.r02b_win_items = g_r.r02b_win_draws = 0;
                g_r.r02b_win_world_items = g_r.r02b_win_world_draws = 0;
                g_r.r02b_win_queue_items = g_r.r02b_win_queue_draws = 0;
                g_r.r02b_win_shadow_items = g_r.r02b_win_shadow_draws = 0;
                g_r.r02b_win_frames = 0;
                g_r.r02b_win_obj_fin = g_r.r02b_win_dir_fin = 0;
                g_r.prof_obj_fin_us = g_r.prof_flush_prep_us = g_r.prof_flush_vk_us = 0;
                g_r.prof_native_begin_us = g_r.prof_shadow_us = g_r.prof_flushes = 0;
            }
        }
    }
    for (auto it = g_queue_resources.begin(); it != g_queue_resources.end();) {
        if (it->first.expired()) {
            // The token can outlive cache replacement and then be used by a later item.
            g_r.retired_meshes.emplace_back(vb, std::move(it->second.mesh));
            it = g_queue_resources.erase(it);
        } else {
            ++it;
        }
    }
    while (!g_r.retired_meshes.empty() && g_r.retired_meshes.front().first + 8 <= vb &&
           g_r.retired_meshes.front().first < g_r.first_uncompleted_vblank)
        g_r.retired_meshes.pop_front();
    evict_textures();
    if (log_every() > 1 && vb % log_every() == 0 && g_r.ok)
        std::fprintf(stderr, "[native] vb %llu textures decoded %llu (total), cached %zu (%llu MB), meshes %zu, transient uploads %llu in %llu pages (total)\n",
                     (unsigned long long)vb, (unsigned long long)g_r.decoded, g_r.textures.size(),
                     (unsigned long long)(g_r.texture_bytes >> 20), g_r.meshes.size(),
                     (unsigned long long)g_r.transient_upload_meshes, (unsigned long long)g_r.transient_upload_pages);
    if (g_r.shadow_fb) {
        Trash t{vb};
        t.fb = std::move(g_r.shadow_fb);
        g_r.trash.push_back(std::move(t));
        g_r.shadow_fb_depth = 0;
    }
    for (auto &w : g_r.framebuffers) {
        Trash t{vb};
        t.fb = std::move(w.second);
        g_r.trash.push_back(std::move(t));
    }
    g_r.framebuffers.clear();
    for (auto &w : g_r.wrappers) {
        Trash t{vb};
        t.tex = std::move(w.second);
        g_r.trash.push_back(std::move(t));
    }
    g_r.wrappers.clear();
    while (!g_r.trash.empty() && g_r.trash.front().vb + 8 <= vb &&
           g_r.trash.front().vb < g_r.first_uncompleted_vblank) {
        if (const auto &texture = g_r.trash.front().texture; texture && texture->pending_upload)
            std::erase(g_r.uploads, texture.get());
        g_r.trash.pop_front();
    }
    // A later replay of the DMA tag supplies its own CPU source and can re-upload this mesh.
    while (!g_r.transient.empty() && g_r.transient.front().second + 8 <= vb) {
        const uint32_t id = g_r.transient.front().first;
        g_r.transient.pop_front();
        auto it = g_r.meshes.find(id);
        if (it != g_r.meshes.end()) {
            if (it->second->last_used_vb + 8 <= vb) {
                g_r.retired_meshes.emplace_back(vb, it->second);
                g_r.meshes.erase(it);
            } else {
                g_r.transient.emplace_back(id, it->second->last_used_vb);
            }
        }
    }
}
// ---- P2 vertex check (EOD_NATIVE_SKIN_CHECK=1, stage R3) ----
// Each decoded queue object's GS vertices are compared against the closest projected native
// vertices. The GS receives FTOI4(screen) - XYOFFSET in 1/16 px steps. For a posed mesh we also
// project the bind pose to measure the effect of skinning. Clip-path records (ITOP 0x200) have a
// separate count because the clipper creates vertices on the guard band.
struct VertexCheck {
    uint64_t objects = 0, vertices = 0, within = 0, bind_off = 0;
    uint64_t clip_objects = 0, clip_vertices = 0, clip_within = 0;
    double worst = 0, sum = 0;
    uint64_t hist[4097] = {};  // |error| in 1/1024 px bins (0..4 px), last bin: above 4 px
};
VertexCheck g_vck;
// p-th percentile of the non-clip vertex errors, px (upper edge of the bin it falls in)
double vertex_check_percentile(double p) {
    if (!g_vck.vertices) return 0.0;
    const uint64_t want = (uint64_t)std::ceil(p * (double)g_vck.vertices);
    uint64_t acc = 0;
    for (int i = 0; i < 4097; i++) {
        acc += g_vck.hist[i];
        if (acc >= want) return i == 4096 ? g_vck.worst : (i + 1) / 1024.0;
    }
    return g_vck.worst;
}
struct ProjGrid {
    uint64_t key = ~0ull;           // (frame << 32 | serial) of the object
    bool on = false, clip = false, posed = false;
    uint32_t batch = 0, program = 0;
    std::unordered_map<uint64_t, std::vector<std::pair<double, double>>> mine, bind, gs;
    std::vector<std::pair<double, double>> mine_list;  // the native vertices (window, 1/16 px)
    int sc[4] = {0, 0, 0, 0};       // scissor (px) the GS clips the object's triangles to
    uint64_t gs_n = 0, gs_miss = 0;
    // triangle check (geometric, so duplicated vertices do not matter)
    std::vector<std::array<double, 7>> ntri;  // corners (window, 1/16 px), [6] = counted (in scissor, > 1 px^2)
    std::vector<uint8_t> nmatch;
    std::unordered_map<uint64_t, std::vector<uint32_t>> tgrid;
    uint64_t gs_t = 0, gs_t_miss = 0;
};
ProjGrid g_pg;
uint64_t g_tri = 0, g_tri_miss = 0, g_mtri = 0, g_mtri_miss = 0;
// per batch (EOD_NATIVE_SKIN_CHECK report): GS vertices with no native vertex within 1/16 px, and
// native vertices inside the scissor with no GS vertex within 1/16 px (geometry the GS never drew)
struct BatchCheck {
    uint32_t program = 0;
    bool posed = false;
    uint64_t objects = 0, gs = 0, gs_miss = 0, mine = 0, mine_miss = 0;
    uint64_t tri = 0, tri_miss = 0, mtri = 0, mtri_miss = 0;  // GS triangles not in the mesh / mesh triangles the GS never drew
};
std::unordered_map<uint32_t, BatchCheck> g_bck;
uint64_t g_mine = 0, g_mine_miss = 0;

bool vertex_check_on() {
    static const bool on = [] {
        const char *e = std::getenv("EOD_NATIVE_SKIN_CHECK");
        const char *f = std::getenv("EOD_VERTEX_CHECK");  // the name the R3/R4 suites used
        return (e && *e && *e != '0') || (f && *f && *f != '0');
    }();
    return on;
}

template <typename T>
T project_component(const double row[4], const Vertex &v) {
    return static_cast<T>(row[0]) * v.p[0] + static_cast<T>(row[1]) * v.p[1] +
           static_cast<T>(row[2]) * v.p[2] + static_cast<T>(row[3]);
}

// Project without FTOI4 so the check still measures the distance to the GS subpixel grid.
// The ordered VU1 FMAC path uses the rounded DIV result for both the Classic static and posed checks.
bool vertex_check_project(const Vertex &v, const double a[4][4], bool vu_rounding, double xo, double yo,
                          double &x, double &y) {
    if (vu_rounding) {
        const float w = project_component<float>(a[3], v);
        if (!(w > 0)) return false;
        const float q = 1.0f / w;
        x = (project_component<float>(a[0], v) * q) * 16.0 - xo;
        y = (project_component<float>(a[1], v) * q) * 16.0 - yo;
    } else {
        const double w = project_component<double>(a[3], v);
        if (!(w > 0)) return false;
        x = project_component<double>(a[0], v) / w * 16.0 - xo;
        y = project_component<double>(a[1], v) / w * 16.0 - yo;
    }
    return std::fabs(x) < 1e7 && std::fabs(y) < 1e7;
}

void project_into(const Mesh &m, const double a[4][4], bool vu_rounding, double xo, double yo,
                  std::unordered_map<uint64_t, std::vector<std::pair<double, double>>> &grid,
                  std::vector<std::pair<double, double>> *list = nullptr) {
    grid.clear();
    if (list) list->clear();
    for (const Vertex &v : m.vertices) {
        double x, y;
        if (!vertex_check_project(v, a, vu_rounding, xo, yo, x, y)) continue;
        const uint64_t k = (uint64_t)(uint32_t)(int32_t)std::floor(x / 16.0) << 32 | (uint32_t)(int32_t)std::floor(y / 16.0);
        grid[k].push_back({x, y});
        if (list) list->push_back({x, y});
    }
}

void grid_add(std::unordered_map<uint64_t, std::vector<std::pair<double, double>>> &grid, double x, double y) {
    const uint64_t k = (uint64_t)(uint32_t)(int32_t)std::floor(x / 16.0) << 32 | (uint32_t)(int32_t)std::floor(y / 16.0);
    grid[k].push_back({x, y});
}

double nearest(const std::unordered_map<uint64_t, std::vector<std::pair<double, double>>> &grid, double x, double y) {
    const int32_t cx = (int32_t)std::floor(x / 16.0), cy = (int32_t)std::floor(y / 16.0);
    double best = 1e30;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) {
            const uint64_t k = (uint64_t)(uint32_t)(cx + dx) << 32 | (uint32_t)(cy + dy);
            auto it = grid.find(k);
            if (it == grid.end()) continue;
            // per axis: the GS keeps x and y each in 1/16 px steps (ftoi4)
            for (auto &p : it->second) best = std::fmin(best, std::fmax(std::fabs(p.first - x), std::fabs(p.second - y)));
        }
    return best / 16.0;  // px
}

uint64_t tri_key(uint32_t a, uint32_t b, uint32_t c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return (uint64_t)a << 42 | (uint64_t)b << 21 | c;
}

// The object just finished: which of its native vertices inside the scissor the GS never received.
void vertex_check_close() {
    if (!g_pg.on || g_pg.clip || !g_pg.gs_n) return;
    BatchCheck &bc = g_bck[g_pg.batch];
    bc.program = g_pg.program;
    bc.posed = g_pg.posed;
    bc.objects++;
    bc.gs += g_pg.gs_n;
    bc.gs_miss += g_pg.gs_miss;
    bc.tri += g_pg.gs_t;
    bc.tri_miss += g_pg.gs_t_miss;
    g_tri += g_pg.gs_t;
    g_tri_miss += g_pg.gs_t_miss;
    for (size_t t = 0; t < g_pg.ntri.size(); t++) {
        if (g_pg.ntri[t][6] == 0) continue;
        bc.mtri++;
        g_mtri++;
        if (!g_pg.nmatch[t]) bc.mtri_miss++, g_mtri_miss++;
    }
    for (auto &p : g_pg.mine_list) {
        const double x = p.first / 16.0, y = p.second / 16.0;
        if (x < g_pg.sc[0] + 1 || x > g_pg.sc[2] - 1 || y < g_pg.sc[1] + 1 || y > g_pg.sc[3] - 1) continue;
        const bool miss = nearest(g_pg.gs, p.first, p.second) > 1.0 / 16.0 + 1e-9;
        bc.mine++;
        bc.mine_miss += miss;
        g_mine++;
        g_mine_miss += miss;
    }
}

void vertex_check(const gs::Vertex *const *vs, int n) {
    const uint64_t key = g_cur.frame << 32 | g_cur.serial;
    if (key != g_pg.key) {
        vertex_check_close();
        g_pg.key = key;
        g_pg.on = false;
        g_pg.gs.clear();
        g_pg.gs_n = g_pg.gs_miss = 0;
        if (g_cur.kind != KIND_QUEUE || !g_cur.mesh) return;
        auto it = g_r.meshes.find(g_cur.mesh);
        if (it == g_r.meshes.end() || !it->second->cpu) return;
        const Mesh &m = *it->second->cpu;
        const bool vu_rounding = m.skinned || (g_r.static_queue_projection && !g_config.plume_modern &&
                                              uses_static_queue_projection(g_cur, m));
        double a[4][4];
        screen_matrix(g_cur, a, vu_rounding);
        const double xo = (double)(g_xyoffset & 0xFFFF), yo = (double)((g_xyoffset >> 32) & 0xFFFF);
        project_into(m, a, vu_rounding, xo, yo, g_pg.mine, &g_pg.mine_list);
        {
            // native triangles in GS window coordinates (1/16 px), indexed by the cell of each corner
            g_pg.ntri.clear();
            g_pg.nmatch.clear();
            g_pg.tgrid.clear();
            g_pg.gs_t = g_pg.gs_t_miss = 0;
            std::vector<std::pair<double, double>> scr(m.vertices.size(), {1e30, 1e30});
            for (uint32_t i = 0; i < m.vertices.size(); i++) {
                double x, y;
                if (vertex_check_project(m.vertices[i], a, vu_rounding, xo, yo, x, y)) scr[i] = {x, y};
            }
            const double x0 = (g_env.scx0 + 1) * 16.0, y0 = (g_env.scy0 + 1) * 16.0;
            const double x1 = (g_env.scx1 - 1) * 16.0, y1 = (g_env.scy1 - 1) * 16.0;
            for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
                std::array<double, 7> tr;
                bool in = true, ok = true;
                for (int k = 0; k < 3; k++) {
                    const uint32_t q = m.indices[t + k];
                    if (q >= scr.size() || scr[q].first > 1e29) { ok = false; break; }
                    tr[2 * k] = scr[q].first, tr[2 * k + 1] = scr[q].second;
                    in = in && tr[2 * k] > x0 && tr[2 * k] < x1 && tr[2 * k + 1] > y0 && tr[2 * k + 1] < y1;
                }
                if (!ok) continue;
                const double area = (tr[2] - tr[0]) * (tr[5] - tr[1]) - (tr[4] - tr[0]) * (tr[3] - tr[1]);
                tr[6] = in && std::fabs(area) > 2.0 * 256.0 ? 1.0 : 0.0;  // counted when inside and > 1 px^2
                const uint32_t id = (uint32_t)g_pg.ntri.size();
                g_pg.ntri.push_back(tr);
                g_pg.nmatch.push_back(0);
                for (int k = 0; k < 3; k++) {
                    const uint64_t c = (uint64_t)(uint32_t)(int32_t)std::floor(tr[2 * k] / 16.0) << 32 |
                                       (uint32_t)(int32_t)std::floor(tr[2 * k + 1] / 16.0);
                    auto &cell = g_pg.tgrid[c];
                    if (cell.empty() || cell.back() != id) cell.push_back(id);
                }
            }
        }
        g_pg.bind.clear();
        g_pg.posed = it->second->cpu->posed;
        if (g_pg.posed) {
            auto b = g_r.meshes.find(it->second->cpu->bind);
            if (b != g_r.meshes.end() && b->second->cpu)
                project_into(*b->second->cpu, a, b->second->cpu->skinned, xo, yo, g_pg.bind);
        }
        g_pg.batch = g_cur.batch;
        g_pg.program = g_cur.program;
        g_pg.sc[0] = g_env.scx0, g_pg.sc[1] = g_env.scy0, g_pg.sc[2] = g_env.scx1, g_pg.sc[3] = g_env.scy1;
        g_pg.clip = (g_cur.itop & 0x200) != 0;
        g_pg.on = true;
        (g_pg.clip ? g_vck.clip_objects : g_vck.objects)++;
    }
    if (!g_pg.on) return;
    if (n == 3 && !g_pg.clip) {
        // a GS triangle (> 1 px^2) matches a native triangle when every corner of one is within
        // 1/8 px of a corner of the other (any order)
        const double gx[3] = {(double)vs[0]->x, (double)vs[1]->x, (double)vs[2]->x};
        const double gy[3] = {(double)vs[0]->y, (double)vs[1]->y, (double)vs[2]->y};
        const double area = (gx[1] - gx[0]) * (gy[2] - gy[0]) - (gx[2] - gx[0]) * (gy[1] - gy[0]);
        if (std::fabs(area) > 2.0 * 256.0) {
            g_pg.gs_t++;
            bool found = false;
            const int32_t cx = (int32_t)std::floor(gx[0] / 16.0), cy = (int32_t)std::floor(gy[0] / 16.0);
            for (int dx = -1; dx <= 1 && !found; dx++)
                for (int dy = -1; dy <= 1 && !found; dy++) {
                    auto it = g_pg.tgrid.find((uint64_t)(uint32_t)(cx + dx) << 32 | (uint32_t)(cy + dy));
                    if (it == g_pg.tgrid.end()) continue;
                    for (uint32_t id : it->second) {
                        const auto &tr = g_pg.ntri[id];
                        bool all = true;
                        for (int k = 0; k < 3 && all; k++) {
                            bool any = false;
                            for (int j = 0; j < 3; j++)
                                any = any || (std::fabs(tr[2 * j] - gx[k]) <= 2.0 && std::fabs(tr[2 * j + 1] - gy[k]) <= 2.0);
                            all = any;
                        }
                        if (all) {
                            found = true;
                            g_pg.nmatch[id] = 1;
                            break;
                        }
                    }
                }
            if (!found) g_pg.gs_t_miss++;
        }
    }
    for (int i = 0; i < n; i++) {
        const double x = vs[i]->x, y = vs[i]->y;
        const double d = nearest(g_pg.mine, x, y);
        const bool ok = d < 1.0 / 16.0 + 1e-9;
        if (g_pg.clip) {
            g_vck.clip_vertices++;
            g_vck.clip_within += ok;
            continue;
        }
        grid_add(g_pg.gs, x, y);
        g_pg.gs_n++;
        g_pg.gs_miss += !ok;
        g_vck.vertices++;
        g_vck.within += ok;
        g_vck.sum += std::fmin(d, 1e6);
        g_vck.worst = std::fmax(g_vck.worst, std::fmin(d, 1e6));
        g_vck.hist[d < 4.0 ? (int)(d * 1024.0) : 4096]++;
        if (ok && !g_pg.bind.empty() && nearest(g_pg.bind, x, y) > 1.0 / 16.0) g_vck.bind_off++;
    }
}

void vertex_check_report() {
    if (!vertex_check_on()) return;
    vertex_check_close();
    g_pg.on = false;
    std::fprintf(stderr,
                 "[native] P2 final vertices vs GS (all queue objects): objects %llu GS vertices %llu within 1/16 px %llu (worst %.4f px, p99 %.4f px, mean %.4f px; "
                 "bind pose off by > 1/16 px at %llu of them) | native vertices in scissor %llu with no GS vertex within 1/16 px %llu | "
                 "clip-path objects %llu vertices %llu within %llu | GS triangles %llu not in the native mesh %llu | "
                 "native triangles in scissor %llu never drawn by the GS %llu\n",
                 (unsigned long long)g_vck.objects, (unsigned long long)g_vck.vertices, (unsigned long long)g_vck.within,
                 g_vck.worst, vertex_check_percentile(0.99), g_vck.vertices ? g_vck.sum / (double)g_vck.vertices : 0.0, (unsigned long long)g_vck.bind_off,
                 (unsigned long long)g_mine, (unsigned long long)g_mine_miss,
                 (unsigned long long)g_vck.clip_objects, (unsigned long long)g_vck.clip_vertices, (unsigned long long)g_vck.clip_within,
                 (unsigned long long)g_tri, (unsigned long long)g_tri_miss, (unsigned long long)g_mtri, (unsigned long long)g_mtri_miss);
    std::vector<std::pair<uint32_t, BatchCheck>> v(g_bck.begin(), g_bck.end());
    std::sort(v.begin(), v.end(), [](auto &x, auto &y) { return x.second.tri_miss + x.second.mtri_miss > y.second.tri_miss + y.second.mtri_miss; });
    for (size_t i = 0; i < v.size() && i < 400; i++) {
        const BatchCheck &c = v[i].second;
        if (!c.tri && !c.mtri) continue;
        std::fprintf(stderr, "[native] P2 worst batch %08x program %04x posed %d objects %llu: GS vertices %llu missed %llu | native %llu missed %llu | "
                     "GS triangles %llu not in mesh %llu | mesh triangles %llu not drawn by GS %llu\n",
                     v[i].first, c.program, (int)c.posed, (unsigned long long)c.objects, (unsigned long long)c.gs,
                     (unsigned long long)c.gs_miss, (unsigned long long)c.mine, (unsigned long long)c.mine_miss,
                     (unsigned long long)c.tri, (unsigned long long)c.tri_miss, (unsigned long long)c.mtri, (unsigned long long)c.mtri_miss);
    }
}
#else
void finalize() {
    if (g_active && !g_finalized) {
        g_frames[g_cur.frame].lost++;
        g_frames[g_cur.frame].k_lost[g_cur.kind % KIND_COUNT]++;
    }
    g_finalized = true;
}
void flush() {}
void end_vblank(uint64_t) {}
#endif

// Compile-time non-defaulted RenderPassTag contract: every caller MUST supply an explicit pass tag!
void begin_object(const Packet &p, RenderPassTag pass_tag) {
    finalize();
#ifdef EOD_PLUME
    if (g_config.remaster_engine && g_r.remaster_3d_seen && !g_r.remaster_drawn &&
        pass_tag == RenderPassTag::PASS_HUD)
        finish_remaster_3d();
#endif
    g_cur = p;
    g_cur.pass_tag = pass_tag;
    g_active = true;
    g_finalized = false;
    g_have_env = false;
#ifdef EOD_PLUME
    g_gs_k.clear();
    g_queue_material.reset();
    g_queue_omitted = g_queue_reference = false;
    g_queue_first_suppressed = g_frames[p.frame].suppressed;
#endif
    if (p.kind == KIND_HUD) hud_trace::on_hud_object();
    auto &stats = g_frames[p.frame];
    stats.objects++;
    stats.k_objects[p.kind % KIND_COUNT]++;
    if (p.serial >= stats.received.size()) stats.received.resize(size_t(p.serial) + 1);
    stats.received[p.serial] = true;
    g_newest_frame = std::max(g_newest_frame, p.frame);
}

void report(uint64_t vb, bool final = false) {
    const uint64_t before = final ? UINT64_MAX : g_newest_frame;
    const uint64_t every = log_every();
    // EE frames older than the newest one the GS has seen are complete on both sides
    std::map<uint64_t, Expected> expected;
    take_expected(before, expected);
    std::vector<uint64_t> frames;
    for (auto &e : expected) frames.push_back(e.first);
    for (auto &f : g_frames)
        if (f.first < before && !expected.count(f.first)) frames.push_back(f.first);
    std::sort(frames.begin(), frames.end());
    const bool log_parity = std::getenv("EOD_NATIVE_PARITY_LOG") != nullptr;
    for (const uint64_t frame : frames) {
        auto it = g_frames.find(frame);
        FrameStats none;
        const FrameStats &s = it != g_frames.end() ? it->second : none;
        auto e = expected.find(frame);
        if (final && e != expected.end()) {
            const Expected pending = ee_pending_at_shutdown(frame, s.received);
            Expected &submitted = e->second;
            if (pending.queue || pending.world || pending.water || pending.shadow || pending.flare ||
                pending.particle || pending.sprite || pending.immediate || pending.cockpit || pending.hud) {
                std::fprintf(stderr, "[native] cutoff frame %llu still in EE DMA tags: queue %u world %u water %u "
                             "shadow %u flare %u particle %u sprite %u immediate %u cockpit %u hud %u\n",
                             (unsigned long long)frame, pending.queue, pending.world, pending.water, pending.shadow,
                             pending.flare, pending.particle, pending.sprite, pending.immediate, pending.cockpit, pending.hud);
                // A deficit is explained only by that many individually identified, unissued tags.
                // Any other count remains in P1 as a mismatch, including a missing or duplicate tag.
                auto reconcile = [&](uint32_t &authored, uint32_t staged, uint32_t kind) {
                    if (uint64_t(staged) + s.k_objects[kind] == authored) authored -= staged;
                };
                reconcile(submitted.queue, pending.queue, KIND_QUEUE);
                reconcile(submitted.world, pending.world, KIND_WORLD);
                reconcile(submitted.water, pending.water, KIND_WATER);
                reconcile(submitted.shadow, pending.shadow, KIND_SHADOW);
                reconcile(submitted.flare, pending.flare, KIND_FLARE);
                reconcile(submitted.particle, pending.particle, KIND_PARTICLE);
                reconcile(submitted.sprite, pending.sprite, KIND_SPRITE);
                reconcile(submitted.immediate, pending.immediate, KIND_IMMEDIATE);
                reconcile(submitted.cockpit, pending.cockpit, KIND_COCKPIT);
                reconcile(submitted.hud, pending.hud, KIND_HUD);
            }
        }
        const uint32_t world = e != expected.end() ? e->second.world : 0, water = e != expected.end() ? e->second.water : 0;
        const uint32_t queue = e != expected.end() ? e->second.queue : 0;
        const uint32_t shadow = e != expected.end() ? e->second.shadow : 0, flare = e != expected.end() ? e->second.flare : 0;
        const uint32_t particle = e != expected.end() ? e->second.particle : 0;
        const uint32_t sprite = e != expected.end() ? e->second.sprite : 0;
        const uint32_t imm = e != expected.end() ? e->second.immediate : 0;
        const uint32_t cockpit = e != expected.end() ? e->second.cockpit : 0;
        const uint32_t hud = e != expected.end() ? e->second.hud : 0;
        if (s.skipped) {
            g_parity.skipped_frames++;
        } else {
            g_parity.frames++;
            g_parity.world_submitted += world;
            g_parity.world_drawn += s.k_drawn[KIND_WORLD];
            g_parity.water_submitted += water;
            g_parity.water_drawn += s.k_drawn[KIND_WATER];
            const bool we = s.k_drawn[KIND_WORLD] == world && s.k_objects[KIND_WORLD] == world;
            const bool ae = s.k_drawn[KIND_WATER] == water && s.k_objects[KIND_WATER] == water;
            g_parity.world_equal += we;
            g_parity.water_equal += ae;
            const bool qe = s.k_drawn[KIND_QUEUE] == queue && s.k_objects[KIND_QUEUE] == queue;
            g_parity.queue_equal += qe;
            g_parity.queue_submitted += queue;
            g_parity.queue_drawn += s.k_drawn[KIND_QUEUE];
            const bool se = s.k_drawn[KIND_SHADOW] == shadow && s.k_objects[KIND_SHADOW] == shadow;
            const bool fe = s.k_drawn[KIND_FLARE] == flare && s.k_objects[KIND_FLARE] == flare;
            g_parity.shadow_equal += se;
            g_parity.shadow_submitted += shadow;
            g_parity.shadow_drawn += s.k_drawn[KIND_SHADOW];
            g_parity.flare_equal += fe;
            g_parity.flare_submitted += flare;
            g_parity.flare_drawn += s.k_drawn[KIND_FLARE];
            const bool pe = s.k_drawn[KIND_PARTICLE] == particle && s.k_objects[KIND_PARTICLE] == particle;
            const bool spe = s.k_drawn[KIND_SPRITE] == sprite && s.k_objects[KIND_SPRITE] == sprite;
            const bool ie = s.k_drawn[KIND_IMMEDIATE] == imm && s.k_objects[KIND_IMMEDIATE] == imm;
            const bool ce = s.k_drawn[KIND_COCKPIT] == cockpit && s.k_objects[KIND_COCKPIT] == cockpit;
            g_parity.particle_equal += pe;
            g_parity.particle_submitted += particle;
            g_parity.particle_drawn += s.k_drawn[KIND_PARTICLE];
            g_parity.sprite_equal += spe;
            g_parity.sprite_submitted += sprite;
            g_parity.sprite_drawn += s.k_drawn[KIND_SPRITE];
            g_parity.imm_equal += ie;
            g_parity.imm_submitted += imm;
            g_parity.imm_drawn += s.k_drawn[KIND_IMMEDIATE];
            g_parity.cockpit_equal += ce;
            g_parity.cockpit_submitted += cockpit;
            g_parity.cockpit_drawn += s.k_drawn[KIND_COCKPIT];
            const bool he = s.k_drawn[KIND_HUD] == hud && s.k_objects[KIND_HUD] == hud;
            g_parity.hud_equal += he;
            g_parity.hud_submitted += hud;
            g_parity.hud_drawn += s.k_drawn[KIND_HUD];
            if (log_parity && !he)
                std::fprintf(stderr, "[native] parity frame %llu hud %u/%u/%u\n", (unsigned long long)frame, hud,
                             s.k_objects[KIND_HUD], s.k_drawn[KIND_HUD]);
            if (log_parity && !qe)
                std::fprintf(stderr, "[native] parity frame %llu queue records submitted %u objects %u drawn %u lost %u\n",
                             (unsigned long long)frame, queue, s.k_objects[KIND_QUEUE], s.k_drawn[KIND_QUEUE],
                             s.k_lost[KIND_QUEUE]);
            if (log_parity && (!we || !ae))
                std::fprintf(stderr,
                             "[native] parity frame %llu world submitted %u objects %u drawn %u lost %u | water submitted %u "
                             "objects %u drawn %u lost %u\n",
                             (unsigned long long)frame, world, s.k_objects[KIND_WORLD], s.k_drawn[KIND_WORLD],
                             s.k_lost[KIND_WORLD], water, s.k_objects[KIND_WATER], s.k_drawn[KIND_WATER], s.k_lost[KIND_WATER]);
            if (log_parity && (!se || !fe))
                std::fprintf(stderr,
                             "[native] parity frame %llu shadow submitted %u objects %u drawn %u lost %u | flare submitted %u "
                             "objects %u drawn %u lost %u\n",
                             (unsigned long long)frame, shadow, s.k_objects[KIND_SHADOW], s.k_drawn[KIND_SHADOW],
                             s.k_lost[KIND_SHADOW], flare, s.k_objects[KIND_FLARE], s.k_drawn[KIND_FLARE], s.k_lost[KIND_FLARE]);
            if (log_parity && (!pe || !spe || !ie || !ce))
                std::fprintf(stderr,
                             "[native] parity frame %llu particle %u/%u/%u sprite %u/%u/%u imm %u/%u/%u cockpit %u/%u/%u\n",
                             (unsigned long long)frame, particle, s.k_objects[KIND_PARTICLE], s.k_drawn[KIND_PARTICLE],
                             sprite, s.k_objects[KIND_SPRITE], s.k_drawn[KIND_SPRITE],
                             imm, s.k_objects[KIND_IMMEDIATE], s.k_drawn[KIND_IMMEDIATE],
                             cockpit, s.k_objects[KIND_COCKPIT], s.k_drawn[KIND_COCKPIT]);
        }
        if ((every && (every == 1 || frame % every < 2)) ||
            (final && frame == frames.back() && (every || log_parity))) {
            std::fprintf(stderr,
                         "[native] gs frame %llu objects %u drawn %u (empty %u, textured %u, skinned %u of them posed %u, "
                         "render-target texture untextured %u) skipped %u lost %u suppressed GS prims %llu render passes %u (gs vb %llu) GPU-recorded objects %u frustum-culled %u\n",
                         (unsigned long long)frame, s.objects, s.drawn, s.empty, s.textured, s.skinned, s.posed, s.untextured_rt,
                         s.skipped, s.lost, (unsigned long long)s.suppressed, s.flushes, (unsigned long long)vb, s.recorded, s.culled);
            std::fprintf(stderr, "[native] gs frame %llu fog: FGE draws %llu\n", (unsigned long long)frame,
                         (unsigned long long)g_fge_draws.load());
            std::fprintf(stderr,
                         "[native] gs frame %llu queue records submitted %u drawn %u | P1 frames queue equal %llu/%llu "
                         "(records drawn %llu of %llu)\n",
                         (unsigned long long)frame, queue, s.k_drawn[KIND_QUEUE], (unsigned long long)g_parity.queue_equal,
                         (unsigned long long)g_parity.frames, (unsigned long long)g_parity.queue_drawn,
                         (unsigned long long)g_parity.queue_submitted);
            std::fprintf(stderr,
                         "[native] gs frame %llu world leaves submitted %u drawn %u (lost %u) water submitted %u drawn %u | "
                         "P1 frames world equal %llu/%llu water equal %llu/%llu (leaves drawn %llu of %llu, water %llu of %llu) "
                         "frame-skipped %llu | native-only dropped GS prims %llu\n",
                         (unsigned long long)frame, world, s.k_drawn[KIND_WORLD], s.k_lost[KIND_WORLD], water,
                         s.k_drawn[KIND_WATER], (unsigned long long)g_parity.world_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.water_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.world_drawn, (unsigned long long)g_parity.world_submitted,
                         (unsigned long long)g_parity.water_drawn, (unsigned long long)g_parity.water_submitted,
                         (unsigned long long)g_parity.skipped_frames, (unsigned long long)g_only_dropped);
            if (native_only()) report_drops(frame);
            if (g_scene_clear_count)
                std::fprintf(stderr, "[native] gs frame %llu EE scene clears %llu (20 strips each)\n",
                             (unsigned long long)frame, (unsigned long long)g_scene_clear_count);
            if (g_frontend_depth_clear_count)
                std::fprintf(stderr, "[native] gs frame %llu EE front-end depth clears %llu (20 strips each)\n",
                             (unsigned long long)frame, (unsigned long long)g_frontend_depth_clear_count);
            std::fprintf(stderr,
                         "[native] gs frame %llu shadows submitted %u drawn %u (lost %u) flares submitted %u drawn %u (lost %u) | "
                         "P1 frames shadow equal %llu/%llu flare equal %llu/%llu (shadows %llu of %llu, flares %llu of %llu)\n",
                         (unsigned long long)frame, shadow, s.k_drawn[KIND_SHADOW], s.k_lost[KIND_SHADOW], flare,
                         s.k_drawn[KIND_FLARE], s.k_lost[KIND_FLARE], (unsigned long long)g_parity.shadow_equal,
                         (unsigned long long)g_parity.frames, (unsigned long long)g_parity.flare_equal,
                         (unsigned long long)g_parity.frames, (unsigned long long)g_parity.shadow_drawn,
                         (unsigned long long)g_parity.shadow_submitted, (unsigned long long)g_parity.flare_drawn,
                         (unsigned long long)g_parity.flare_submitted);
            std::fprintf(stderr,
                         "[native] gs frame %llu particles %u/%u sprites %u/%u imm %u/%u cockpit %u/%u | "
                         "P1 equal p=%llu/%llu s=%llu/%llu i=%llu/%llu c=%llu/%llu "
                         "(totals p=%llu/%llu s=%llu/%llu i=%llu/%llu c=%llu/%llu) hud P1 equal %llu/%llu (%llu/%llu)\n",
                         (unsigned long long)frame, s.k_drawn[KIND_PARTICLE], particle, s.k_drawn[KIND_SPRITE], sprite,
                         s.k_drawn[KIND_IMMEDIATE], imm, s.k_drawn[KIND_COCKPIT], cockpit,
                         (unsigned long long)g_parity.particle_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.sprite_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.imm_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.cockpit_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.particle_drawn, (unsigned long long)g_parity.particle_submitted,
                         (unsigned long long)g_parity.sprite_drawn, (unsigned long long)g_parity.sprite_submitted,
                         (unsigned long long)g_parity.imm_drawn, (unsigned long long)g_parity.imm_submitted,
                         (unsigned long long)g_parity.cockpit_drawn, (unsigned long long)g_parity.cockpit_submitted,
                         (unsigned long long)g_parity.hud_equal, (unsigned long long)g_parity.frames,
                         (unsigned long long)g_parity.hud_drawn, (unsigned long long)g_parity.hud_submitted);
        }
        if (it != g_frames.end()) g_frames.erase(it);
    }
}

}  // namespace

bool prepare() {
#ifdef EOD_PLUME
    return enabled() && init();
#else
    return false;
#endif
}

void invalidate_surface_wrappers() {
#ifdef EOD_PLUME
    g_r.framebuffers.clear();
    g_r.wrappers.clear();
    g_r.shadow_zset_pool.clear();
    g_r.strip_color = 0;
    g_r.strip_depth = 0;
    g_r.strip_framebuffer = nullptr;
    g_r.shadow_fb.reset();
    g_r.shadow_fb_depth = 0;
    g_r.shadow_mask.tex.reset();
    for (auto &s : g_r.shadow_mask.sets) s.reset();
    g_r.shadow_mask.w = 0;
    g_r.shadow_mask.h = 0;
    g_r.sun_view.reset();
    g_r.sun_maps.receiver_set.reset();
    g_r.sun_maps.composite_set.reset();
    g_r.sun_maps.scene_framebuffer.reset();
    g_r.sun_maps.scene_color.reset();
    g_r.sun_maps.scene_depth.reset();
    g_r.sun_maps.shadow_mask.reset();
    g_r.sun_maps.ao_mask.reset();
    g_r.sun_maps.gi_mask.reset();
    g_r.sun_maps.albedo_copy.reset();
    g_r.sun_maps.gbuf_normal.reset();
    g_r.sun_maps.gbuf_mat.reset();
    g_r.sun_maps.gbuf_depth.reset();
    g_r.sun_maps.sky_vis_depth.reset();
    g_r.sun_maps.sky_vis_fb.reset();
    g_r.sun_maps.sky_vis_history = {};
    g_r.sun_maps.mask_fb.reset();
    g_r.sun_maps.gbuf_fb.reset();
    g_r.sun_maps.color_image = 0;
    g_r.sun_maps.depth_image = 0;
    g_r.sun_maps.size[0] = g_r.sun_maps.size[1] = 0;
    g_r.sun_maps.mask_size[0] = g_r.sun_maps.mask_size[1] = 0;
    g_r.sun_maps.mask_valid_vb = ~0ull;
    for (auto &view : g_r.scene_views) {
        view.color_source = 0;
        view.depth_source = 0;
        view.world_drawn = false;
        view.blocked = false;
        for (auto &snapshot : view.inputs) snapshot.reset();
    }
    g_r.trash.clear();
#endif
}

bool plume_ready() {
#ifdef EOD_PLUME
    return g_r.ok.load(std::memory_order_acquire);
#else
    return false;
#endif
}

bool gs_shadow_boundary(ShadowPass pass) {
#ifdef EOD_PLUME
    if (!prepare() || (modern::g_on && modern::live())) return false;
    if (g_config.remaster_engine || decoupled_gi_active()) {
        if (g_active) finalize();
        if (!g_r.shadow_pending.empty()) flush_shadows(true);
        return true; // Deterministic Plume GI+PBR runs at ViewportRenderFinish (0x20F2D8); swallow legacy PS2 shadow RT.
    }
    if (g_active) finalize();
    SunView &view = g_r.sun_view;
    const int index = int(shadow_view_index(pass));
    const auto &viewport = kShadowViewports[index];
    if (index) {
        if (shadow_prepares(pass)) {
            // The preceding view's work must be complete before changing its target.
            flush();
            g_r.split_shadow_view = -1;
            if (!g_r.has_main_target || g_r.main_sc[0] != viewport.x || g_r.main_sc[1] != viewport.y ||
                g_r.main_sc[2] != viewport.x + viewport.width - 1 || g_r.main_sc[3] != viewport.y + viewport.height - 1) {
                view.reset();
                return false;
            }
            view.prepared = view.valid;
            view.armed = false;
            g_r.split_shadow_view = index;
        } else {
            const bool prepared = g_r.split_shadow_view == index;
            g_r.split_shadow_view = -1;
            if (!prepared) return false;
            const bool same_view = std::all_of(g_r.shadow_pending.begin(), g_r.shadow_pending.end(),
                                              [&viewport](const Item &item) {
                                                  const auto &rt = item.p.shadow_rt;
                                                  return rt[0] == 320 && rt[1] == 224 &&
                                                         rt[2] == viewport.x && rt[3] == viewport.y &&
                                                         rt[4] == viewport.width && rt[5] == viewport.height;
                                              });
            if (!same_view) return false;
            flush_shadows(true);
            flush();
            if (!view.armed) view.reset();
        }
        return true;
    }
    g_r.split_shadow_view = -1;
    if (pass == ShadowPass::Prepare) {
        flush();
        const bool ordered_scene = view.valid && view.target == g_r.main_target && view.xy == g_r.main_xy;
        g_r.hybrid_shadow_prepared = !native_only() && ordered_scene;
        if (!native_only() && !g_r.hybrid_shadow_prepared) {
            view.reset();
            return false;
        }
        view.prepared = view.valid;
        view.armed = false;
    } else {
        // A hybrid packet may have kept its retail prepare. Preserve its composite in that case.
        if (!native_only() && !g_r.hybrid_shadow_prepared) return false;
        g_r.hybrid_shadow_prepared = false;
        flush_shadows(true);
        flush();
        if (!view.armed) view.reset();
    }
    return true;
#else
    (void)pass;
    return false;
#endif
}

bool gs_clear_scene(const gs::Env &env, const SceneClear &clear, const int *bounds) {
    EOD_TRACE_ZONE("native_renderer.clear_scene");
#ifdef EOD_PLUME
    if (gs::g_skip_frame || !prepare() || (modern::g_on && modern::live())) return false;
    if (g_active) finalize();
    g_active = false;
    flush();

    gs::hw::NativeSurfaces surfaces{};
    const bool depth_only = clear.target == SceneClearTarget::Depth || clear.target == SceneClearTarget::RectDepth ||
        clear.target == SceneClearTarget::ViewDepth;
    const bool bootstrap = clear.target == SceneClearTarget::Bootstrap;
    if (!bounds) g_r.sun_view.reset();
    const uint32_t rows = bounds ? bounds[3] : (bootstrap ? env.scy1 + 1 : 448);
    const uint32_t cols = bounds ? bounds[2] : 640;
    if (depth_only ? !gs::hw::native_begin_depth_clear(env, surfaces, bounds)
                   : !gs::hw::native_begin(env, true, surfaces, bootstrap || bounds, bounds)) return false;
    if (!surfaces.depth || surfaces.gs_width < cols || surfaces.gs_height < rows) {
        gs::hw::native_end();
        return false;
    }

    auto *list = g_r.list.get();
    auto *vk_list = static_cast<plume::VulkanCommandList *>(list);
    const VkCommandBuffer owned_cmd = vk_list->vk;
    vk_list->vk = (VkCommandBuffer)surfaces.cmd;
    auto *color = depth_only ? nullptr : wrapper(surfaces.color, surfaces.width, surfaces.height, false);
    auto *depth = wrapper(surfaces.depth, surfaces.width, surfaces.height, true);
    const uint32_t attachment_count = depth_only ? 1 : 2;
    const plume::RenderTextureBarrier begin[] = {
        {depth, plume::RenderTextureLayout::DEPTH_WRITE}, {color, plume::RenderTextureLayout::COLOR_WRITE}};
    list->barriers(plume::RenderBarrierStage::GRAPHICS, begin, attachment_count);
    auto &framebuffer = g_r.framebuffers[{surfaces.color, surfaces.depth}];
    if (!framebuffer) {
        const plume::RenderTexture *attachments[] = {color};
        framebuffer = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(attachments, depth_only ? 0 : 1, depth));
    }
    list->setFramebuffer(framebuffer.get());
    const plume::RenderRect rect(bounds ? bounds[0] * surfaces.scale : 0, bounds ? bounds[1] * surfaces.scale : 0,
                                (bounds ? bounds[2] : 640) * surfaces.scale, rows * surfaces.scale);
    if (!depth_only) {
        const auto byte = [&clear](unsigned shift) { return ((clear.rgba >> shift) & 0xff) / 255.0f; };
        list->clearColor(0, plume::RenderColor(byte(0), byte(8), byte(16), byte(24)), &rect, 1);
    }
    list->clearDepth(true, 0.0f, &rect, 1);
    invalidate_scene_inputs();
    list->setFramebuffer(nullptr);
    const plume::RenderTextureBarrier end[] = {
        {depth, plume::RenderTextureLayout::GENERAL}, {color, plume::RenderTextureLayout::GENERAL}};
    list->barriers(plume::RenderBarrierStage::ALL, end, attachment_count);
    vk_list->vk = owned_cmd;
    gs::hw::native_end();

    if (bootstrap) gs::hw::native_mark_bootstrap_depth_clear(env);
    if (depth_only) {
        if (const auto it = g_only_clears.find(env.fbp); it != g_only_clears.end()) {
            it->second.depth = false;
            if (!it->second.color) g_only_clears.erase(it);
        }
        ++g_frontend_depth_clear_count;
    } else {
        g_only_clears.erase(env.fbp);
        ++g_scene_clear_count;
    }
    return true;
#else
    (void)env;
    (void)clear;
    return false;
#endif
}

bool gs_draw_bootstrap_quad(const gs::Env &env, const Vertex (&vertices)[4]) {
#ifdef EOD_PLUME
    if (gs::g_skip_frame || !prepare()) return false;
    if (g_active) finalize();
    flush();

    // The fixed UVs and bilinear taps stay within 0..31 on both axes.
    // Decode just that CT32 region, using the packet's original TBW and
    // swizzle. Other pages covered by TEX0 can alias unrelated draw targets.
    gs::Env crop = env;
    crop.tw = crop.th = 32;
    FrameStats texture_stats{};
    Texture *tex = texture(crop, texture_stats, 0, true);
    if (!tex) return false;
    auto *pipeline = g_r.scene.pipeline(K_BOOTSTRAP_QUAD | B_MIX | (0xfu << 8));
    if (!pipeline) return false;

    constexpr uint32_t indices[] = {0, 1, 2, 1, 2, 3};
    auto buffer = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(
        sizeof vertices + sizeof indices, plume::RenderBufferFlag::VERTEX | plume::RenderBufferFlag::INDEX));
    if (!buffer) return false;
    void *mapped = buffer->map();
    if (!mapped) return false;
    memcpy(mapped, vertices, sizeof vertices);
    memcpy(static_cast<uint8_t *>(mapped) + sizeof vertices, indices, sizeof indices);
    buffer->unmap();

    gs::hw::NativeSurfaces surfaces{};
    if (!gs::hw::native_begin(env, false, surfaces, true)) return false;
    auto *vk_list = static_cast<plume::VulkanCommandList *>(g_r.list.get());
    auto *list = g_r.list.get();
    const VkCommandBuffer owned_cmd = vk_list->vk;
    vk_list->vk = (VkCommandBuffer)surfaces.cmd;
    record_uploads(list);
    auto *color = wrapper(surfaces.color, surfaces.width, surfaces.height, false);
    auto &framebuffer = g_r.framebuffers[{surfaces.color, 0}];
    if (!framebuffer) {
        const plume::RenderTexture *attachments[] = {color};
        framebuffer = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(attachments, 1));
    }
    if (framebuffer) {
        list->barriers(plume::RenderBarrierStage::GRAPHICS,
                       plume::RenderTextureBarrier(color, plume::RenderTextureLayout::COLOR_WRITE));
        list->setFramebuffer(framebuffer.get());
        list->setViewports(plume::RenderViewport(0, (float)surfaces.height, (float)surfaces.width, -(float)surfaces.height));
        list->setScissors(plume::RenderRect(0, 0, 640 * surfaces.scale, 448 * surfaces.scale));
        list->setGraphicsPipelineLayout(g_r.scene.layout());
        list->setPipeline(pipeline);
        list->setGraphicsDescriptorSet(texture_set(tex, 7), 0);  // bilinear clamp
        const float scale_offset[] = {2.0f / surfaces.gs_width, -2.0f / surfaces.gs_height, -1.0f, 1.0f};
        list->setGraphicsPushConstants(0, scale_offset, 0, sizeof scale_offset);
        bind_indexed_mesh(*list, *buffer, sizeof vertices, sizeof vertices, sizeof indices);
        list->drawIndexedInstanced(6, 1, 0, 0, 0);
        list->setFramebuffer(nullptr);
        list->barriers(plume::RenderBarrierStage::ALL,
                       plume::RenderTextureBarrier(color, plume::RenderTextureLayout::GENERAL));
        Trash deferred{g_r.vb};
        deferred.buf = std::move(buffer);
        g_r.trash.push_back(std::move(deferred));
    }
    vk_list->vk = owned_cmd;
    gs::hw::native_end();
    return bool(framebuffer);
#else
    (void)env;
    (void)vertices;
    return false;
#endif
}

#ifndef EOD_R7_RELEASE
// Legacy software and non-native hardware backends consume screen-space GS primitives.
static void raster_custom_world(const Packet &p, const Mesh &mesh) {
    if (gs::g_skip_frame || !(p.near_z > 0 && p.far_z > p.near_z && p.aspect > 0)) return;
    auto &ctx = gs::st.ctx[0];
    const auto saved = ctx;
    const auto prim = gs::st.prim, prmodecont = gs::st.prmodecont;
    gs::st.prim = 0x0B;
    gs::st.prmodecont = 1;
    ctx.frame &= UINT32_MAX;                 // enable all colour channels
    ctx.zbuf &= ~(uint64_t(1) << 32);        // depth write
    ctx.test = (1u << 16) | (2u << 17);      // depth test GEQUAL
    ++gs::g_reg_gen;
    const auto &env = gs::world_strip_env(0x0B);
    const custom_world::ClipView view{double(env.scx0), double(env.scx1 + 1),
        double(env.scy0), double(env.scy1 + 1), p.near_z, p.far_z};
    double matrix[4][4];
    screen_matrix(p, matrix);
    const double ox = double(ctx.xyoffset & 0xffff) / 16;
    const double oy = double((ctx.xyoffset >> 32) & 0xffff) / 16;
    std::vector<custom_world::ClipVertex> projected;
    projected.reserve(mesh.vertices.size());
    for (const auto &vertex : mesh.vertices)
        projected.push_back(custom_world::project(vertex, matrix, ox, oy));
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
        custom_world::raster_triangle(projected[mesh.indices[i]], projected[mesh.indices[i + 1]],
                                      projected[mesh.indices[i + 2]], view, gs::draw_triangle);
    ctx = saved;
    gs::st.prim = prim;
    gs::st.prmodecont = prmodecont;
    ++gs::g_reg_gen;
}
#endif

#ifdef EOD_PLUME
bool ensure_cooked_track_gpu(const eod::core::TrackWorld *world, uint64_t gen, const Interior *room) {
    if (!world || !g_r.ok || !g_r.dev) return false;
    auto &ct = room ? g_r.cooked_interior : g_r.cooked_track;
    if (ct.generation == gen && ct.world == world && ct.vb && ct.ib) return true;

    EOD_TRACE_ZONE("cooked_track_gpu_upload");
    const uint64_t t0 = platform_time_us();

    // Retire previous track GPU buffers and textures safely after in-flight vblanks.
    if (ct.vb) {
        Trash tr{g_r.vb};
        tr.buf = std::move(ct.vb);
        g_r.trash.push_back(std::move(tr));
    }
    if (ct.ib) {
        Trash tr{g_r.vb};
        tr.buf = std::move(ct.ib);
        g_r.trash.push_back(std::move(tr));
    }
    for (auto &tp : ct.textures) {
        if (!tp) continue;
        Trash tr{g_r.vb};
        tr.tex = std::move(tp->tex);
        for (int s = 0; s < 16; ++s) tr.sets[s] = std::move(tp->sets[s]);
        for (int s = 0; s < 4; ++s) {
            if (tp->gbuf_pbr_sets[s]) {
                Trash pbr_tr{g_r.vb};
                pbr_tr.sets[0] = std::move(tp->gbuf_pbr_sets[s]);
                g_r.trash.push_back(std::move(pbr_tr));
            }
        }
        if (tp->staging) tr.buf = std::move(tp->staging);
        g_r.trash.push_back(std::move(tr));
    }
    ct.textures.clear();
    ct.tex_additive.clear();
    ct.tex_skyline_cutout.clear();
    ct.tex_sky_wire.clear();
    ct.tex_fake_shadow.clear();
    ct.tex_non_caster.clear();
    ct.tex_emissive_lamp.clear();
    ct.deferred_hdr.draws.clear();
    if (ct.grass_vb) {
        Trash tr{g_r.vb};
        tr.buf = std::move(ct.grass_vb);
        g_r.trash.push_back(std::move(tr));
    }
    ct.grass_count = 0;
    ct.ground_rgb[0] = 0.26f; ct.ground_rgb[1] = 0.21f; ct.ground_rgb[2] = 0.16f;
    ct.sky_top_rgb[0] = 0.22f; ct.sky_top_rgb[1] = 0.42f; ct.sky_top_rgb[2] = 0.80f;
    ct.sky_hor_rgb[0] = 0.58f; ct.sky_hor_rgb[1] = 0.68f; ct.sky_hor_rgb[2] = 0.82f;
    ct.has_cooked_sky = false;
    ct.draws.clear();
    {
        std::lock_guard<std::mutex> lk(g_r.pick_mtx);
        g_r.pick_frame_cur.cooked.clear();
        g_r.pick_frame_last.cooked.clear();
    }
    ct.generation = 0;
    ct.world = nullptr;
    ct.vb_bytes = 0;
    ct.ib_bytes = 0;
    ct.frames_drawn = 0;
    ct.total_objects_tested = 0;
    ct.total_objects_visible = 0;
    ct.total_draws = 0;

    const auto verts = room ? std::span<const eod::assets::Vertex>(room->vertices) : world->file().get<eod::assets::Vertex>(eod::assets::Section::Vertices);
    const auto indices = room ? std::span<const uint32_t>(room->indices) : world->file().get<uint32_t>(eod::assets::Section::Indices);
    if (verts.empty() || indices.empty()) return false;
    static_assert(sizeof(eod::assets::Vertex) == sizeof(Vertex), "Cooked vertex must match Plume vertex stride");

    const uint64_t vb_bytes = uint64_t(verts.size()) * sizeof(eod::assets::Vertex);
    const uint64_t ib_bytes = uint64_t(indices.size()) * sizeof(uint32_t);
    auto vb = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(vb_bytes, plume::RenderBufferFlag::VERTEX));
    auto ib = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(ib_bytes, plume::RenderBufferFlag::INDEX));
    if (!vb || !ib) return false;
    if (void *dst = vb->map()) {
        if (!room) {
            // Compute true area-weighted 3D normals for prelit track vertices (n[3] == 0) into n[0..2]
            // while preserving n[3] == 0 so stock Classic (shadow.debug == 3) remains 100% bit-identical!
            std::vector<eod::assets::Vertex> vcopy(verts.begin(), verts.end());
            std::vector<float> nx(vcopy.size(), 0.0f), ny(vcopy.size(), 0.0f), nz(vcopy.size(), 0.0f);
            for (const auto &part : world->mesh_parts) {
                const uint32_t i_end = std::min<uint32_t>(part.first_index + part.index_count, uint32_t(indices.size()));
                for (uint32_t ii = part.first_index; ii + 2 < i_end; ii += 3) {
                    const uint32_t ia = uint32_t(int64_t(part.base_vertex) + indices[ii + 0]);
                    const uint32_t ib = uint32_t(int64_t(part.base_vertex) + indices[ii + 1]);
                    const uint32_t ic = uint32_t(int64_t(part.base_vertex) + indices[ii + 2]);
                    if (ia >= vcopy.size() || ib >= vcopy.size() || ic >= vcopy.size()) continue;
                    const float *pa = vcopy[ia].p, *pb = vcopy[ib].p, *pc_v = vcopy[ic].p;
                    const float e1x = pb[0] - pa[0], e1y = pb[1] - pa[1], e1z = pb[2] - pa[2];
                    const float e2x = pc_v[0] - pa[0], e2y = pc_v[1] - pa[1], e2z = pc_v[2] - pa[2];
                    const float fnx = e1y * e2z - e1z * e2y;
                    const float fny = e1z * e2x - e1x * e2z;
                    const float fnz = e1x * e2y - e1y * e2x;
                    nx[ia] += fnx; ny[ia] += fny; nz[ia] += fnz;
                    nx[ib] += fnx; ny[ib] += fny; nz[ib] += fnz;
                    nx[ic] += fnx; ny[ic] += fny; nz[ic] += fnz;
                }
            }
            for (size_t vi = 0; vi < vcopy.size(); ++vi) {
                if (vcopy[vi].n[3] != 0) continue;
                const float len = std::sqrt(nx[vi] * nx[vi] + ny[vi] * ny[vi] + nz[vi] * nz[vi]);
                if (len > 1e-6f) {
                    vcopy[vi].n[0] = int8_t(std::clamp(std::lround((nx[vi] / len) * 127.0f), -127L, 127L));
                    vcopy[vi].n[1] = int8_t(std::clamp(std::lround((ny[vi] / len) * 127.0f), -127L, 127L));
                    vcopy[vi].n[2] = int8_t(std::clamp(std::lround((nz[vi] / len) * 127.0f), -127L, 127L));
                }
            }
            std::memcpy(dst, vcopy.data(), vb_bytes);
        } else {
            std::memcpy(dst, verts.data(), vb_bytes);
        }
        vb->unmap();
    } else {
        return false;
    }
    if (void *dst = ib->map()) {
        std::memcpy(dst, indices.data(), ib_bytes);
        ib->unmap();
    } else {
        return false;
    }

    const auto texels = room ? std::span<const std::byte>(room->texels) : world->file().raw(eod::assets::Section::TexelData);
    const auto textures = room ? std::span<const eod::assets::TextureDesc>(room->textures) : world->textures;
    ct.textures.resize(textures.size());
    ct.tex_additive.assign(textures.size(), 0u);
    ct.tex_skyline_cutout.assign(textures.size(), 0u);
    ct.tex_sky_wire.assign(textures.size(), 0u);
    ct.tex_fake_shadow.assign(textures.size(), 0u);
    ct.tex_non_caster.assign(textures.size(), 0u);
    ct.tex_emissive_lamp.assign(textures.size(), 0u);
    double grd_sum[3] = {0.0, 0.0, 0.0};
    uint32_t grd_cnt = 0;
    double sky_sum[3] = {0.0, 0.0, 0.0};
    uint32_t sky_cnt = 0;
    auto srgb8_to_lin = [](uint8_t b) -> double {
        const double c = b / 255.0;
        return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
    };
    // Zero-Guessing Cooked 3D Mesh Geometry Audit per Texture:
    // Computes real triangle count, blend count, avg |Ny|, and y_max directly from cooked vertices/indices
    // so PS2 fake ground light-pools & shadows are suppressed cleanly and ground/concrete meshes can NEVER
    // be misclassified as 12-nit HDR emissive lamp bulbs!
    struct TexGeomStats {
        uint32_t tris = 0;
        uint32_t blend_tris = 0;
        double sum_abs_ny = 0.0;
        float y_max = -1e9f;
    };
    std::vector<TexGeomStats> tgeom(textures.size());
    if (!room) {
        const size_t n_obj_g = world->object_count();
        for (size_t oi = 0; oi < n_obj_g; ++oi) {
            if (oi < world->cold.size() && world->cold[oi].lod_level > 0) continue;
            const uint32_t mid = world->model_ids[oi];
            if (mid >= world->models.size()) continue;
            const auto &mdl = world->models[mid];
            const float *M = world->world_matrices[oi].m;
            const uint32_t p_end = std::min<uint32_t>(mdl.first_part + mdl.part_count, uint32_t(world->mesh_parts.size()));
            for (uint32_t pi = mdl.first_part; pi < p_end; ++pi) {
                const auto &part = world->mesh_parts[pi];
                if (!part.index_count || part.material >= world->materials.size()) continue;
                const auto &mat = world->materials[part.material];
                if (mat.texture >= tgeom.size()) continue;
                auto &gs = tgeom[mat.texture];
                const bool is_bl = (pi >= mdl.first_blend_part) || (mat.alpha == eod::assets::AlphaKind::Blend);
                const uint32_t i_end = std::min<uint32_t>(part.first_index + part.index_count, uint32_t(indices.size()));
                for (uint32_t ii = part.first_index; ii + 2 < i_end; ii += 3) {
                    const uint32_t ia = uint32_t(int64_t(part.base_vertex) + indices[ii + 0]);
                    const uint32_t ib = uint32_t(int64_t(part.base_vertex) + indices[ii + 1]);
                    const uint32_t ic = uint32_t(int64_t(part.base_vertex) + indices[ii + 2]);
                    if (ia >= verts.size() || ib >= verts.size() || ic >= verts.size()) continue;
                    auto xf = [&](const float p[3], float o[3]) {
                        o[0] = M[0] * p[0] + M[4] * p[1] + M[8]  * p[2] + M[12];
                        o[1] = M[1] * p[0] + M[5] * p[1] + M[9]  * p[2] + M[13];
                        o[2] = M[2] * p[0] + M[6] * p[1] + M[10] * p[2] + M[14];
                    };
                    float p0[3], p1[3], p2[3];
                    xf(verts[ia].p, p0); xf(verts[ib].p, p1); xf(verts[ic].p, p2);
                    gs.y_max = std::max({gs.y_max, p0[1], p1[1], p2[1]});
                    const float e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
                    const float e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
                    const float nx = e1y * e2z - e1z * e2y;
                    const float ny = e1z * e2x - e1x * e2z;
                    const float nz = e1x * e2y - e1y * e2x;
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-6f) gs.sum_abs_ny += double(std::fabs(ny) / len);
                    ++gs.tris;
                    if (is_bl) ++gs.blend_tris;
                }
            }
        }
    }

    uint32_t uploaded_tex = 0;
    for (size_t i = 0; i < textures.size(); ++i) {
        const auto &td = textures[i];
        bool strip_skyline_bg = false;
        bool radial_glow_mask = false;
        {
            std::string_view sv = room ? std::string_view{} : world->str(td.name);
            std::string low;
            low.reserve(sv.size());
            for (unsigned char c : sv) low.push_back(char(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
            // Only skylblur.tex has pure-black sky along top rows (y=0..44); skylin2.tex is a solid
            // city horizon wall (0% sky at top, dark building/river base at bottom). Keep skylin2 100% solid
            // and flood-fill ONLY the top sky region of skylblur.tex so zero blue gaps ever appear above walls!
            strip_skyline_bg = (!room && low == "skylblur.tex");
            if (!room && (low == "skylin2.tex" || low == "skylblur.tex" || low == "skyline.tex"))
                ct.tex_skyline_cutout[i] = 1u;
            if (!room && (low == "pline1.tex" || low == "pline1.tm0" || low == "electwir.tex" || low == "electwir.tm0"))
                ct.tex_sky_wire[i] = 1u;
            const auto &gs = tgeom[i];
            const double avg_ny = (gs.tris > 0) ? (gs.sum_abs_ny / double(gs.tris)) : 0.0;
            const bool is_flat_ground_sheet = (!room && gs.tris >= 16u && avg_ny > 0.85 && gs.y_max < 15.0f);
            const bool is_blended_mesh = (gs.blend_tris > 0u);

            const int32_t midx = material_of({td.index_key, td.palette_key, td.width, td.height});
            const std::string_view surf = (midx >= 0) ? std::string_view(g_mats[(size_t)midx].surface) : std::string_view{};
            const bool mat_fake = (surf == "fake_shadow");
            // Suppress BOTH legacy PS2 fake ground shadow quads AND PS2 fake baked ground light-pool sheets
            // (light.tex, light2.tex, light02.tex, trklites.tex, trklite1.tex, gglights.tex) because real-time
            // 4-tower stadium floodlights & CSM shadows replace them cleanly (Rule 0)!
            const bool is_fake_ground_light_pool = is_flat_ground_sheet && (is_blended_mesh || mat_fake || surf == "emissive_light") &&
                                                   (mat_fake || surf == "emissive_light" || low == "light.tex" || low == "light2.tex" ||
                                                    low == "light02.tex" || low == "trklites.tex" || low == "trklite1.tex" || low == "gglights.tex");
            if (mat_fake || is_fake_ground_light_pool ||
                low.find("shad") != std::string_view::npos ||
                low.find("-sh") != std::string_view::npos || low.find("_sh") != std::string_view::npos) {
                ct.tex_fake_shadow[i] = 1u;
            }
            const bool is_add = (!ct.tex_fake_shadow[i]) &&
                                (low.find("flare") != std::string::npos ||
                                 low.find("glow") != std::string::npos ||
                                 // Additive black-background glow billboards (bridge cable stars, lamps, lens spots).
                                 // Deferred to PASS 2C in linear HDR — NEVER written as opaque squares into the G-buffer!
                                 low == "glare.tex" || low == "lt-1.tex" || low == "redlight.tex" ||
                                 low == "ma-blit3.tex" || low == "lensf.tex" || low == "lensf2.tex");
            if (is_add) {
                ct.tex_additive[i] = 1u;
                radial_glow_mask = (low == "glare.tex" || low == "lt-1.tex" || low == "redlight.tex" || low == "ma-blit3.tex");
            }
            // Real 3D bridge towers/cables (bridge2.tex, bridge.tex) must enter PBR lighting at night
            // instead of bypassing the G-buffer as unlit bright daylight backdrops!
            const bool is_bridge_struct = (low.find("bridge") != std::string_view::npos);
            const bool is_sky = (!is_bridge_struct) &&
                                (surf == "sky" || surf == "backdrop" ||
                                 low.find("sky") != std::string_view::npos ||
                                 low.find("cloud") != std::string_view::npos ||
                                 low.find("horizon") != std::string_view::npos ||
                                 low.find("ho-") != std::string_view::npos);
            const bool is_structural_surf = (surf == "concrete" || surf == "metal_bare" || surf == "metal_painted" ||
                                             surf == "wood" || surf == "dirt" || surf == "grass_ground" ||
                                             surf == "asphalt" || surf == "sign_decal" || surf == "rubber" ||
                                             surf == "car_paint" || surf == "brick" || surf == "rock");
            // Geometrically validated solid/cutout HDR stadium floodlight bulb banks ONLY:
            // Strictly excludes additive glow quads (!is_add), electrical boxes (electric.tex),
            // horizontal ground sheets, huge structural meshes, and metal poles!
            const bool is_lamp_fixture = (!is_sky && !is_add && !ct.tex_fake_shadow[i] && !is_structural_surf &&
                                          avg_ny < 0.72 && gs.tris < 900u &&
                                          low != "in-lite.tex" && low != "lit2.tex" && low != "stand3.tex" &&
                                          low != "ride3.tex" && low != "chair2.tex" && low != "fade.tex" &&
                                          low != "electric.tex" &&
                                          low.find("pole") == std::string_view::npos &&
                                          (surf == "emissive_light" || low == "lamp.tex" || low == "twrlite1.tex" ||
                                           low == "litefl2.tex" || low == "an-flt03.tex" ||
                                           low == "clight.tex" || low == "clight2.tex" || low == "neonred.tex"));
            if (is_lamp_fixture) ct.tex_emissive_lamp[i] = 1u;
            // Zero blind "lite"/"light" substring exclusions: solid poles (dd-light, lpole4, in-lite) remain solid casters!
            const bool is_non_caster = is_add || ct.tex_fake_shadow[i] || is_sky || is_lamp_fixture ||
                                       surf == "water" || surf == "glass" || surf == "fx" ||
                                       low.find("water") != std::string_view::npos;
            if (is_non_caster) ct.tex_non_caster[i] = 1u;

            // Accumulate real average ground bounce & sky colors for this track's Phase 1-2 GI!
            const bool is_ground = (surf == "dirt" || surf == "grass_ground" || surf == "mud" ||
                                    surf == "gravel" || surf == "sand" || surf == "asphalt" ||
                                    low.find("dirt") != std::string_view::npos ||
                                    low.find("mud") != std::string_view::npos ||
                                    low.find("grnd") != std::string_view::npos ||
                                    low.find("grass") != std::string_view::npos ||
                                    low.find("track") != std::string_view::npos);
            if (!room && is_ground) {
                grd_sum[0] += srgb8_to_lin(td.average_rgb[0]);
                grd_sum[1] += srgb8_to_lin(td.average_rgb[1]);
                grd_sum[2] += srgb8_to_lin(td.average_rgb[2]);
                ++grd_cnt;
            }
            if (!room && is_sky) {
                sky_sum[0] += srgb8_to_lin(td.average_rgb[0]);
                sky_sum[1] += srgb8_to_lin(td.average_rgb[1]);
                sky_sum[2] += srgb8_to_lin(td.average_rgb[2]);
                ++sky_cnt;
            }
        }
        if (!td.width || !td.height || !td.mip_levels || td.texel_offset + td.texel_bytes > texels.size())
            continue;
        const uint32_t mips = std::min<uint32_t>(td.mip_levels, 10u);
        auto t = std::make_unique<Texture>();
        uint8_t *dst = prepare_upload(*t, td.width, td.height, mips);
        if (!dst) continue;
        size_t src_off = td.texel_offset;
        for (uint32_t l = 0; l < t->levels; ++l) {
            const uint32_t lw = std::max(1u, td.width >> l);
            const uint32_t lh = std::max(1u, td.height >> l);
            const uint32_t src_row = lw * 4u;
            const uint32_t dst_row = (src_row + 255u) & ~255u;
            const size_t mip_bytes = size_t(src_row) * lh;
            if (src_off + mip_bytes > texels.size()) break;
            const uint8_t *src = reinterpret_cast<const uint8_t *>(texels.data()) + src_off;
            uint8_t *out = dst + t->offset[l];
            std::vector<uint8_t> top_sky_mask;
            if (strip_skyline_bg) {
                // Top-row-only BFS flood-fill through dark sky pixels (pk <= 18):
                // Strips ONLY the black sky above the skyscraper rooflines, keeping dark building walls
                // and the dark lower horizon behind stadium walls 100% opaque (ZERO blue sky gaps!).
                top_sky_mask.assign(size_t(lw) * lh, 0u);
                std::vector<uint32_t> q;
                q.reserve(size_t(lw) * lh / 2u + 8u);
                for (uint32_t x = 0; x < lw; ++x) {
                    const uint8_t pk = std::max({src[x * 4u + 0u], src[x * 4u + 1u], src[x * 4u + 2u]});
                    if (pk <= 18u) {
                        top_sky_mask[x] = 1u;
                        q.push_back(x);
                    }
                }
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    const uint32_t idx = q[qi];
                    const uint32_t x = idx % lw;
                    const uint32_t y = idx / lw;
                    const int dx4[4] = {-1, 1, 0, 0};
                    const int dy4[4] = {0, 0, -1, 1};
                    for (int k = 0; k < 4; ++k) {
                        const int nx = int(x) + dx4[k];
                        const int ny = int(y) + dy4[k];
                        if (nx < 0 || nx >= int(lw) || ny < 0 || ny >= int(lh)) continue;
                        const uint32_t ni = uint32_t(ny) * lw + uint32_t(nx);
                        if (top_sky_mask[ni]) continue;
                        const uint8_t pk = std::max({src[ni * 4u + 0u], src[ni * 4u + 1u], src[ni * 4u + 2u]});
                        if (pk <= 18u) {
                            top_sky_mask[ni] = 1u;
                            q.push_back(ni);
                        }
                    }
                }
            }
            for (uint32_t y = 0; y < lh; ++y) {
                uint8_t *drow = out + size_t(y) * dst_row;
                const uint8_t *srow = src + size_t(y) * src_row;
                if (strip_skyline_bg) {
                    for (uint32_t x = 0; x < lw; ++x) {
                        const size_t pi = size_t(y) * lw + x;
                        if (top_sky_mask[pi]) {
                            drow[x * 4 + 0] = 0u;
                            drow[x * 4 + 1] = 0u;
                            drow[x * 4 + 2] = 0u;
                            drow[x * 4 + 3] = 0u;
                        } else {
                            drow[x * 4 + 0] = srow[x * 4 + 0];
                            drow[x * 4 + 1] = srow[x * 4 + 1];
                            drow[x * 4 + 2] = srow[x * 4 + 2];
                            drow[x * 4 + 3] = 255u;
                        }
                    }
                } else if (radial_glow_mask) {
                    // Radial circular falloff + squared-luminance black clamp on additive bulb sprites
                    // (glare.tex, lt-1.tex) so quad edges are strictly 0,0,0 -> crisp round bulbs, zero squares!
                    const float fy = ((float(y) + 0.5f) / float(lh)) * 2.0f - 1.0f;
                    for (uint32_t x = 0; x < lw; ++x) {
                        const float fx = ((float(x) + 0.5f) / float(lw)) * 2.0f - 1.0f;
                        const float r = std::sqrt(fx * fx + fy * fy);
                        const float t = std::clamp((0.92f - r) / 0.62f, 0.0f, 1.0f);
                        const float rmask = t * t * (3.0f - 2.0f * t);
                        const float sr = std::max(0.0f, float(srow[x * 4 + 0]) - 10.0f) / 245.0f;
                        const float sg = std::max(0.0f, float(srow[x * 4 + 1]) - 10.0f) / 245.0f;
                        const float sb = std::max(0.0f, float(srow[x * 4 + 2]) - 10.0f) / 245.0f;
                        const float pk = std::max({sr, sg, sb});
                        const float gain = rmask * rmask * std::clamp(pk * 1.15f, 0.0f, 1.0f);
                        drow[x * 4 + 0] = uint8_t(std::clamp(sr * gain * 255.0f, 0.0f, 255.0f));
                        drow[x * 4 + 1] = uint8_t(std::clamp(sg * gain * 255.0f, 0.0f, 255.0f));
                        drow[x * 4 + 2] = uint8_t(std::clamp(sb * gain * 255.0f, 0.0f, 255.0f));
                        drow[x * 4 + 3] = 255u;
                    }
                } else {
                    std::memcpy(drow, srow, src_row);
                }
            }
            src_off = (src_off + mip_bytes + (eod::assets::kSectionAlign - 1u)) & ~(size_t(eod::assets::kSectionAlign) - 1u);
        }
        t->staging->unmap();
        t->pending_upload = true;
        t->last_use = g_r.vb;
        if (!room) {
            const int32_t midx = material_of({td.index_key, td.palette_key, td.width, td.height});
            t->mat = midx;
            const Material *mrec = (midx >= 0) ? &g_mats[size_t(midx)] : nullptr;
            std::string_view sv = world->str(td.name);
            std::string low_name;
            low_name.reserve(sv.size());
            for (unsigned char c : sv) low_name.push_back(char(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
            t->pbr_packed_orm = pbr_bible_orm_for_material(mrec, false, low_name);
            t->pbr_pack_idx = strip_skyline_bg ? -1 : find_pbr_pack_entry(td.index_key, td.palette_key, td.width, td.height, low_name);
            if (t->pbr_pack_idx >= 0) {
                prewarm_pbr_texture(t.get());
            }
        }
        g_r.uploads.push_back(t.get());
        ct.textures[i] = std::move(t);
        ++uploaded_tex;
    }

    if (grd_cnt > 0) {
        for (int c = 0; c < 3; ++c) ct.ground_rgb[c] = float(grd_sum[c] / grd_cnt);
    }
    if (sky_cnt > 0) {
        for (int c = 0; c < 3; ++c) {
            const float v = float(sky_sum[c] / sky_cnt);
            ct.sky_top_rgb[c] = v * 0.85f;
            ct.sky_hor_rgb[c] = std::min(1.0f, v * 1.15f);
        }
        ct.has_cooked_sky = true;
    }
    ct.vb = std::move(vb);
    ct.ib = std::move(ib);
    ct.vb_bytes = vb_bytes;

    // Phase 2: Build deterministic overlap-safe GPU-instanced 3D infield & trackside grass buffer ONCE at track load!
    if (!room) {
        std::vector<uint8_t> is_grass_tex(textures.size(), 0u);
        for (size_t i = 0; i < textures.size(); ++i) {
            if (i < ct.tex_non_caster.size() && ct.tex_non_caster[i]) continue;
            std::string_view sv = world->str(textures[i].name);
            std::string low;
            low.reserve(sv.size());
            for (unsigned char c : sv) low.push_back(char(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
            if (low.find("fenc") != std::string::npos || low.find("soda") != std::string::npos ||
                low.find("wall") != std::string::npos || low.find("sign") != std::string::npos ||
                low.find("hay") != std::string::npos || low.find("bale") != std::string::npos ||
                low.find("straw") != std::string::npos) continue;
            const int32_t midx = material_of({textures[i].index_key, textures[i].palette_key, textures[i].width, textures[i].height});
            const std::string_view surf = (midx >= 0) ? std::string_view(g_mats[size_t(midx)].surface) : std::string_view{};
            if (surf == "hay" || surf == "straw") continue;
            if (surf == "grass_ground" || low.find("grs") != std::string::npos || low.find("grass") != std::string::npos) {
                is_grass_tex[i] = 1u;
            }
        }
        struct GrassTri { float p0[3], p1[3], p2[3]; float area, vlum; };
        std::vector<GrassTri> gtris;
        double total_area = 0.0;
        const size_t n_obj = world->object_count();
        for (size_t oi = 0; oi < n_obj; ++oi) {
            if (oi < world->cold.size()) {
                const auto &cold = world->cold[oi];
                if (cold.flags & eod::assets::OBJ_EVENT_MEMBER) continue;
                if (cold.lod_level > 0) continue;
            }
            const uint32_t mid = world->model_ids[oi];
            if (mid >= world->models.size()) continue;
            const auto &mdl = world->models[mid];
            if (mdl.subtype != 0 && mdl.subtype != 20) continue;
            const float *M = world->world_matrices[oi].m;
            auto xform = [&](const float p[3], float out[3]) {
                out[0] = M[0] * p[0] + M[4] * p[1] + M[8]  * p[2] + M[12];
                out[1] = M[1] * p[0] + M[5] * p[1] + M[9]  * p[2] + M[13];
                out[2] = M[2] * p[0] + M[6] * p[1] + M[10] * p[2] + M[14];
            };
            const uint32_t p_begin = mdl.first_part, p_end = mdl.first_part + mdl.part_count;
            for (uint32_t pi = p_begin; pi < p_end && pi < world->mesh_parts.size(); ++pi) {
                const auto &part = world->mesh_parts[pi];
                if (!part.index_count || part.material >= world->materials.size()) continue;
                const auto &mat = world->materials[part.material];
                if (mat.texture >= is_grass_tex.size() || !is_grass_tex[mat.texture]) continue;
                const uint32_t i_end = std::min<uint32_t>(part.first_index + part.index_count, uint32_t(indices.size()));
                for (uint32_t ii = part.first_index; ii + 2 < i_end; ii += 3) {
                    const uint32_t ia = uint32_t(int64_t(part.base_vertex) + indices[ii + 0]);
                    const uint32_t ib = uint32_t(int64_t(part.base_vertex) + indices[ii + 1]);
                    const uint32_t ic = uint32_t(int64_t(part.base_vertex) + indices[ii + 2]);
                    if (ia >= verts.size() || ib >= verts.size() || ic >= verts.size()) continue;
                    GrassTri gt{};
                    xform(verts[ia].p, gt.p0);
                    xform(verts[ib].p, gt.p1);
                    xform(verts[ic].p, gt.p2);
                    const float e1x = gt.p1[0] - gt.p0[0], e1y = gt.p1[1] - gt.p0[1], e1z = gt.p1[2] - gt.p0[2];
                    const float e2x = gt.p2[0] - gt.p0[0], e2y = gt.p2[1] - gt.p0[1], e2z = gt.p2[2] - gt.p0[2];
                    const float nx = e1y * e2z - e1z * e2y;
                    const float ny = e1z * e2x - e1x * e2z;
                    const float nz = e1x * e2y - e1y * e2x;
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len < 0.30f) continue; // area < 0.15 m^2
                    if (std::fabs(ny / len) < 0.72f) continue; // skip steep walls/roofs!
                    gt.area = 0.5f * len;
                    auto vl = [&](uint32_t idx) -> float {
                        const auto &c = verts[idx].c;
                        return (0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]) / 128.0f;
                    };
                    gt.vlum = std::clamp((vl(ia) + vl(ib) + vl(ic)) / 3.0f, 0.35f, 1.15f);
                    gtris.push_back(gt);
                    total_area += double(gt.area);
                }
            }
        }
        if (!gtris.empty() && total_area > 1.0) {
            // Prioritize infield & near-track grass (within 150m of arena center) at 2.8x density so large-terrain
            // tracks like Mankato, Dundas, Eagan & Anoka get lush Wreckfest 2 infield turf instead of sparse spikes!
            double weighted_area = 0.0;
            for (const GrassTri &gt : gtris) {
                const float cx = (gt.p0[0] + gt.p1[0] + gt.p2[0]) * (1.0f / 3.0f);
                const float cz = (gt.p0[2] + gt.p1[2] + gt.p2[2]) * (1.0f / 3.0f);
                const float r2 = cx * cx + cz * cz;
                const double w = (r2 < 150.0f * 150.0f) ? 2.8 : 0.65;
                weighted_area += double(gt.area) * w;
            }
            constexpr uint32_t kMaxTufts = 260000u; // Up to 260K 5-blade clumps = 1,300,000 3D grass blades!
            const double base_density = std::min(7.5, double(kMaxTufts) / std::max(weighted_area, 1.0));
            std::vector<GrassInstance> insts;
            insts.reserve(kMaxTufts);
            uint32_t rng = 0x9E3779B9u;
            auto next_f = [&]() -> float {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return float(rng & 0x00FFFFFFu) * (1.0f / 16777216.0f);
            };
            double carry = 0.0;
            for (const GrassTri &gt : gtris) {
                const float cx = (gt.p0[0] + gt.p1[0] + gt.p2[0]) * (1.0f / 3.0f);
                const float cz = (gt.p0[2] + gt.p1[2] + gt.p2[2]) * (1.0f / 3.0f);
                const float r2 = cx * cx + cz * cz;
                const double w = (r2 < 150.0f * 150.0f) ? 2.8 : 0.65;
                carry += double(gt.area) * base_density * w;
                const uint32_t cnt = uint32_t(carry);
                carry -= double(cnt);
                for (uint32_t k = 0; k < cnt && insts.size() < kMaxTufts; ++k) {
                    float r1 = next_f(), r2 = next_f();
                    if (r1 + r2 > 1.0f) { r1 = 1.0f - r1; r2 = 1.0f - r2; }
                    const float r0 = 1.0f - r1 - r2;
                    const float wx = gt.p0[0] * r0 + gt.p1[0] * r1 + gt.p2[0] * r2;
                    const float wy = gt.p0[1] * r0 + gt.p1[1] * r1 + gt.p2[1] * r2;
                    const float wz = gt.p0[2] * r0 + gt.p1[2] * r1 + gt.p2[2] * r2;
                    // Multi-octave organic clumping/bare-spot mask (natural derby turf, NOT uniform astroturf!)
                    const float patch = 0.50f + 0.30f * std::sin(wx * 0.21f + wz * 0.14f) * std::cos(wx * 0.13f - wz * 0.23f)
                                              + 0.20f * std::sin(wx * 0.57f - wz * 0.49f);
                    if (patch < 0.20f && next_f() < 0.60f) continue;
                    GrassInstance gi{};
                    gi.pos_h[0] = wx;
                    gi.pos_h[1] = wy;
                    gi.pos_h[2] = wz;
                    gi.pos_h[3] = std::clamp((0.14f + 0.17f * next_f()) * (0.76f + 0.52f * patch), 0.12f, 0.34f);
                    gi.rot_col[0] = next_f() * 6.2831853f;
                    gi.rot_col[1] = 0.18f + 0.36f * next_f();
                    gi.rot_col[2] = std::clamp(0.65f * next_f() + 0.35f * (1.0f - patch), 0.0f, 1.0f);
                    gi.rot_col[3] = gt.vlum;
                    insts.push_back(gi);
                }
            }
            if (!insts.empty()) {
                const uint64_t gbytes = uint64_t(insts.size()) * sizeof(GrassInstance);
                auto gvb = g_r.dev->createBuffer(plume::RenderBufferDesc::UploadBuffer(gbytes, plume::RenderBufferFlag::VERTEX));
                if (gvb) {
                    if (void *gd = gvb->map()) {
                        std::memcpy(gd, insts.data(), gbytes);
                        gvb->unmap();
                    }
                    ct.grass_vb = std::move(gvb);
                    ct.grass_count = uint32_t(insts.size());
                    std::fprintf(stderr, "[phase2-grass] %s: scattered %u 3D grass tufts across %.0f m^2 (%.2f MB)\n",
                                 std::string(world->name()).c_str(), ct.grass_count, total_area, double(gbytes) / (1024.0 * 1024.0));
                }
            }
        }
    }
    ct.ib_bytes = ib_bytes;
    ct.generation = gen;
    ct.world = world;
    ct.upload_ms = double(platform_time_us() - t0) / 1000.0;
    std::fprintf(stderr,
                 "[native] cooked %s uploaded in %.2f ms: %zu verts (%.1f MB), %zu indices (%.1f MB), %u/%zu textures, %u objects (gen=%llu)\n",
                 room ? "paint.mod" : "track", ct.upload_ms, verts.size(), double(vb_bytes) / (1024.0 * 1024.0),
                 indices.size(), double(ib_bytes) / (1024.0 * 1024.0),
                 uploaded_tex, textures.size(), room ? 1u : world->object_count(), (unsigned long long)gen);
    return true;
}

void draw_cooked_world(const WorldSubmission &cmd) {
    if (!enabled() || !plume_ready()) return;
    const uint64_t gen = eod::engine::active_generation();
    const eod::core::TrackWorld *world = eod::engine::active_track();
    if (!world || !gen) return;

    // Preserve exact draw order against cars/sky/water/effects around Pass 0 and Pass 1.
    finalize();
    g_active = false;
    if (!g_r.pending.empty()) flush();
    ++g_r.pass_counts[static_cast<size_t>(RenderPassTag::PASS_TRACK)];

    // A dropped frame has no matching clear, vehicle or display copy.
    // Drawing either track pass here would overwrite the retained scene.
    if (gs::g_skip_frame) return;
    g_r.interior_view=cmd.interior;
    const auto *room = cmd.interior.model;
    if (!ensure_cooked_track_gpu(world, gen, room)) return;
    auto &ct = room ? g_r.cooked_interior : g_r.cooked_track;

    EOD_TRACE_ZONE("cooked_world_draw");
    const DrawSurface &surf = cmd.packet.world_surface;
    gs::Env e{};
    if (surf.color_pitch) {
        e.fbp = surf.color_base;
        e.fbw = surf.color_pitch;
        e.fpsm_mem = surf.color_format;
        e.zbp = surf.depth_base;
        e.zpsm = surf.depth_format;
        e.scy1 = surf.scissor[3];
    } else {
        e.fbp = (gs::st.ctx[0].frame & 0x1FFu) * 32u;
        e.fbw = (gs::st.ctx[0].frame >> 16) & 0x3Fu;
        e.fpsm_mem = (gs::st.ctx[0].frame >> 24) & 0x3Fu;
        e.zbp = (gs::st.ctx[0].zbuf & 0x1FFu) * 32u;
        e.zpsm = ((gs::st.ctx[0].zbuf >> 24) & 0xFu) | 0x30u;
        e.scy1 = int((gs::st.ctx[0].scissor >> 48) & 0x7FFu);
    }

    gs::hw::NativeSurfaces s{};
    if (!gs::hw::native_begin(e, true, s)) return;

    auto *vl = static_cast<plume::VulkanCommandList *>(g_r.list.get());
    plume::RenderCommandList *cl = vl;
    const VkCommandBuffer own = vl->vk;
    vl->vk = (VkCommandBuffer)s.cmd;

    record_uploads(cl);

    plume::RenderTexture *color = wrapper(s.color, s.width, s.height, false);
    plume::RenderTexture *depth = s.depth ? wrapper(s.depth, s.width, s.height, true) : nullptr;
    plume::RenderTextureBarrier in[2] = {
        plume::RenderTextureBarrier(color, plume::RenderTextureLayout::COLOR_WRITE),
        plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::DEPTH_WRITE)
    };
    cl->barriers(plume::RenderBarrierStage::GRAPHICS, in, depth ? 2 : 1);

    auto &cached_fb = g_r.framebuffers[{s.color, s.depth}];
    if (!cached_fb) {
        const plume::RenderTexture *ca[1] = {color};
        cached_fb = g_r.dev->createFramebuffer(plume::RenderFramebufferDesc(ca, 1, depth));
    }
    cl->setFramebuffer(cached_fb.get());
    cl->setViewports(plume::RenderViewport(0, 0, (float)s.width, (float)s.height));
    const int sc = s.scale;
    const int32_t sx0 = surf.color_pitch ? surf.scissor[0] : 0;
    const int32_t sy0 = surf.color_pitch ? surf.scissor[1] : 0;
    const int32_t sx1 = surf.color_pitch ? surf.scissor[2] : (int32_t)s.gs_width - 1;
    const int32_t sy1 = surf.color_pitch ? surf.scissor[3] : (int32_t)s.gs_height - 1;
    cl->setScissors(plume::RenderRect(sx0 * sc, sy0 * sc, (sx1 + 1) * sc, (sy1 + 1) * sc));

    if (native_only() && native_only_level() == 1) {
        auto cit = g_only_clears.find(e.fbp);
        if (cit != g_only_clears.end()) {
            if (cit->second.color)
                cl->clearColor(0, plume::RenderColor(cit->second.r, cit->second.g, cit->second.b, cit->second.a));
            if (depth && cit->second.depth)
                cl->clearDepth(true, cit->second.z);
            g_only_clears.erase(cit);
        }
    }

    if (room && !cmd.packet.pass) {
        cl->clearColor(0, plume::RenderColor(.045f,.045f,.052f,1.f));
        if (depth) cl->clearDepth(true,0.f);
    }

    // Build world-space -> Vulkan clip-space rows once per pass (model = identity in cmd.packet).
    const Packet &cam_pkt = cmd.packet;
    double a[4][4];
    screen_matrix(cam_pkt, a);
    const double gw = s.gs_width, gh = s.gs_height;
    const double inv_gw2 = 2.0 / gw, inv_gh2 = 2.0 / gh;
    const double ox = (surf.color_pitch ? surf.origin_x : (gs::st.ctx[0].xyoffset & 0xFFFFu)) / 16.0;
    const double oy = (surf.color_pitch ? surf.origin_y : ((gs::st.ctx[0].xyoffset >> 32) & 0xFFFFu)) / 16.0;
    const double zscale = 1.0 / depth_range(e.zpsm);
    const double kx = (0.5 - ox) * inv_gw2 - 1.0;
    const double ky = (0.5 - oy) * inv_gh2 - 1.0;
    const double ws = cmd.packet.w_scale > 0 ? double(cmd.packet.w_scale) : 1.0;
    double vp_cx[4], vp_cy[4], vp_cz[4], vp_cw[4];
    float vp_cx_f[4], vp_cy_f[4], vp_cz_f[4], vp_cw_f[4];
    for (int c = 0; c < 4; ++c) {
        vp_cx[c] = (a[0][c] * inv_gw2 + a[3][c] * kx) * ws;
        vp_cy[c] = (a[1][c] * inv_gh2 + a[3][c] * ky) * ws;
        vp_cz[c] = a[2][c] * zscale * ws;
        vp_cw[c] = a[3][c] * ws;
        vp_cx_f[c] = float(vp_cx[c]);
        vp_cy_f[c] = float(vp_cy[c]);
        vp_cz_f[c] = float(vp_cz[c]);
        vp_cw_f[c] = float(vp_cw[c]);
    }
    const world_visibility::Frustum6 frustum =
        world_visibility::frustum6_from_clip_rows(vp_cx_f, vp_cy_f, vp_cz_f, vp_cw_f);

    // Collect visible (object, MeshPart) draws for this pass (0 = opaque/cutout, 1 = blend).
    const bool blend_pass = (cmd.packet.pass != 0);
    if (!room) ct.last_event_mask = cmd.event_mask;
    const uint32_t color_mask = (e.fpsm_mem & 0xFu) == 1u ? 7u : 15u;
    const uint32_t pipe_opaque = uint32_t(B_OPAQUE) | (1u << 4) | (1u << 6) | (1u << 7) | (color_mask << 8);
    const uint32_t pipe_blend = K_STRAIGHT_ALPHA | (1u << 4) | (0u << 6) | (1u << 7) | (color_mask << 8);
    const uint32_t pipe_add = uint32_t(B_ADD) | (1u << 4) | (0u << 6) | (1u << 7) | (color_mask << 8);

    ct.draws.clear();
    // Replace outdoor geometry in both passes. Everything below uses the
    // same camera, depth target, pipelines and draw loop as the track.
    if (room && !blend_pass) {
        for (uint32_t i=0; i<room->parts.size(); ++i) {
            const auto tex=room->parts[i].material;
            if (room->textures[tex].alpha==eod::assets::AlphaKind::Blend) {
                ct.draws.push_back({uint64_t(0x10000)+i,0,i,pipe_blend,tex,M_TME|M_TCC,0});
                continue;
            }
            const bool cut=room->textures[tex].alpha==eod::assets::AlphaKind::Cutout;
            const uint32_t mode=M_TME | (cut ? M_TCC | M_ATE | (5u<<M_ATST_SHIFT) | M_AFAIL_DISCARD : 0u);
            ct.draws.push_back({i,0,i,pipe_opaque,tex,mode,cut ? 64u : 0u});
        }
    }
    const size_t n_obj = room ? 0 : world->object_count();
    uint64_t tested = 0, visible = 0;
    {
        EOD_TRACE_ZONE("cooked_world_frustum_cull");
        for (size_t i = 0; i < n_obj; ++i) {
            if (!world->object_alive(i)) continue;
            if (i < world->cold.size()) {
                const auto &cold = world->cold[i];
                if (cold.flags & eod::assets::OBJ_EVENT_MEMBER) continue;
                if (cold.lod_level > 0) continue;
            }
            const uint32_t mid = world->model_ids[i];
            if (mid >= world->models.size()) continue;
            const auto &mdl = world->models[mid];
            // Static track geometry only: Simple Model (0) and Optional Terrain (20).
            // Point-Facing (1), Axis-Facing (2), animated drones, rotators, flares, etc.
            // run via display objects (run_mlist_display_objects_pass).
            if (mdl.subtype != 0 && mdl.subtype != 20) continue;
            if (mdl.subtype == 20) {
                if (i >= world->cold.size()) continue;
                const int32_t cm = world->cold[i].cond_mode;
                if (cm <= 0 || (cmd.event_mask & (1u << (uint32_t(cm - 1) & 31u))) == 0) continue;
            }
            const uint32_t p_begin = blend_pass ? mdl.first_blend_part : mdl.first_part;
            const uint32_t p_end = blend_pass ? (mdl.first_part + mdl.part_count) : mdl.first_blend_part;
            if (p_begin >= p_end) continue;
            ++tested;
            static const bool cooked_cull = [] {
                const char *v = std::getenv("EOD_FRUSTUM_CULL");
                return !v || v[0] != '0';
            }();
            if (cooked_cull && frustum.valid) {
                const auto &bb = world->world_aabbs[i];
                if (world_visibility::aabb_outside_frustum_simd(frustum, bb.min, bb.max)) continue;
            }
            ++visible;
            for (uint32_t pi = p_begin; pi < p_end && pi < world->mesh_parts.size(); ++pi) {
                const auto &part = world->mesh_parts[pi];
                if (!part.index_count) continue;
                uint32_t tex_idx = UINT32_MAX;
                uint32_t mode_x = 0;
                uint32_t mode_y = 0;
                uint32_t pipe_key = blend_pass ? pipe_blend : pipe_opaque;
                if (part.material < world->materials.size()) {
                    const auto &mat = world->materials[part.material];
                    tex_idx = mat.texture;
                    if (tex_idx < ct.textures.size() && ct.textures[tex_idx]) {
                        // Suppress legacy PS2 fake ground shadows & fake baked ground light-pool overlays in BOTH
                        // opaque & blend passes when real-time PBR/GI shadows & stadium floodlights are active (Rule 0)!
                        if (!room && !g_config.remaster_engine &&
                            g_shadow_debug_mode.load(std::memory_order_relaxed) != 3 &&
                            tex_idx < ct.tex_fake_shadow.size() && ct.tex_fake_shadow[tex_idx]) {
                            ++g_r.sun_maps.suppressed_fake_shadows;
                            continue;
                        }
                        mode_x |= M_TME;
                        if (tex_idx < ct.tex_additive.size() && ct.tex_additive[tex_idx]) {
                            pipe_key = pipe_add;
                        } else if (tex_idx < ct.tex_skyline_cutout.size() && ct.tex_skyline_cutout[tex_idx]) {
                            // Night skyline cards write depth with alpha-tested cutout so comp_scene_depth > 1e-5
                            // and ps_sun_composite preserves the silhouette above the procedural night sky.
                            pipe_key = pipe_opaque;
                            mode_x |= M_TCC | M_ATE | (5u << M_ATST_SHIFT) | M_AFAIL_DISCARD;
                            mode_y = 64u;
                        } else if (mat.alpha == eod::assets::AlphaKind::Cutout) {
                            mode_x |= M_TCC | M_ATE | (5u << M_ATST_SHIFT) | M_AFAIL_DISCARD;
                            mode_y = 192u;
                        } else if (mat.alpha == eod::assets::AlphaKind::Blend) {
                            mode_x |= M_TCC;
                            pipe_key = pipe_blend;
                        }
                    } else {
                        tex_idx = UINT32_MAX;
                    }
                }
                const uint64_t sort_key = (uint64_t(pipe_key) << 32) | uint64_t(tex_idx);
                ct.draws.push_back({sort_key, uint32_t(i), pi, pipe_key, tex_idx, mode_x, mode_y, pipe_key == pipe_opaque ? std::min(part.reserved, 7u) : 0u});
            }
        }
    }
    if (tested) {
        g_r.frustum_tested_total += tested;
        g_r.frustum_culled_total += (tested - visible);
        ct.total_objects_tested += tested;
        ct.total_objects_visible += visible;
    }

    if (!ct.draws.empty()) {
        // Opaque/cutout pass: sort by (pipe_key, tex_idx) to minimize state switches.
        // Blend/decal/add pass: preserve submission order so coplanar track layers & decals
        // composite in deterministic painter's order under GREATER_EQUAL.
        if (!room && !blend_pass) {
            ct.deferred_hdr.draws.clear();
        }
        // Defer cooked additive lights (glare.tex, lt-1.tex) and sky-crossing translucent powerlines (pline1.tex)
        // into PASS 2C (linear HDR, after Opaque PBR Composite) when decoupled GI is active, so they composite
        // cleanly over the procedural sky instead of being overwritten at depth == 0!
        const bool gi_defer_hdr = (!room && decoupled_gi_active());
        if (gi_defer_hdr) {
            std::vector<Renderer::CookedDraw> kept;
            kept.reserve(ct.draws.size());
            for (const auto &d : ct.draws) {
                const bool defer_add = (d.pipe_key == pipe_add);
                const bool defer_wire = (d.pipe_key == pipe_blend && d.tex_idx < ct.tex_sky_wire.size() && ct.tex_sky_wire[d.tex_idx]);
                if (defer_add || defer_wire) {
                    if (ct.deferred_hdr.draws.empty()) {
                        std::copy_n(vp_cx, 4, ct.deferred_hdr.vp_cx);
                        std::copy_n(vp_cy, 4, ct.deferred_hdr.vp_cy);
                        std::copy_n(vp_cz, 4, ct.deferred_hdr.vp_cz);
                        std::copy_n(vp_cw, 4, ct.deferred_hdr.vp_cw);
                        ct.deferred_hdr.sx0 = sx0; ct.deferred_hdr.sy0 = sy0;
                        ct.deferred_hdr.sx1 = sx1; ct.deferred_hdr.sy1 = sy1;
                        ct.deferred_hdr.pipe_add = pipe_add;
                        ct.deferred_hdr.pipe_blend = pipe_blend;
                    }
                    ct.deferred_hdr.draws.push_back(d);
                } else {
                    kept.push_back(d);
                }
            }
            ct.draws.swap(kept);
        }

        if (!blend_pass) {
            // Added light goes last: it writes no depth, so solid parts behind it would paint over it.
            std::sort(ct.draws.begin(), ct.draws.end(), [pipe_add](const Renderer::CookedDraw &a, const Renderer::CookedDraw &b) {
                if ((a.pipe_key == pipe_add) != (b.pipe_key == pipe_add)) return b.pipe_key == pipe_add;
                return a.sort_key < b.sort_key;
            });
        }

        if (!room && (visual_inspector::is_active() || visual_inspector::is_capture_requested())) {
            const bool want_cache = visual_inspector::is_active();
            const bool want_live_pick = visual_inspector::is_capture_requested();
            Renderer::CachedCookedPass cp{};
            cp.world = world;
            cp.generation = gen;
            std::copy_n(vp_cx, 4, cp.vp_cx);
            std::copy_n(vp_cy, 4, cp.vp_cy);
            std::copy_n(vp_cz, 4, cp.vp_cz);
            std::copy_n(vp_cw, 4, cp.vp_cw);
            cp.sx0 = sx0; cp.sy0 = sy0; cp.sx1 = sx1; cp.sy1 = sy1;
            cp.gw = gw; cp.gh = gh;
            cp.draws.reserve(ct.draws.size());
            for (size_t di = 0; di < ct.draws.size(); ++di) {
                const auto &d = ct.draws[di];
                const uint8_t tier = (d.pipe_key == pipe_blend) ? 2u : (d.pipe_key == pipe_add) ? 1u : 0u;
                cp.draws.push_back({d.obj_idx, d.part_idx, d.tex_idx, d.pipe_key, d.mode_x, tier, static_cast<uint32_t>(di)});
            }
            std::lock_guard<std::mutex> lk(g_r.pick_mtx);
            if (want_live_pick && g_r.pick_frame_last.empty()) {
                int cap_px = 0, cap_py = 0, cap_w = 1280, cap_h = 720;
                float ndc_x = 0.0f, ndc_y = 0.0f;
                visual_inspector::capture_query(cap_px, cap_py, cap_w, cap_h, ndc_x, ndc_y);
                pick_cached_cooked_pass(cp, ndc_x, ndc_y);
                visual_inspector::mark_scene_picked();
            }
            if (want_cache) {
                g_r.pick_frame_cur.cooked.push_back(std::move(cp));
            }
        }

        cl->setGraphicsPipelineLayout(g_r.scene.layout());
        const bool ct_dyn_bias = g_r.scene.dynamic_depth_bias();
        uint8_t ct_bound_bias = 0xFFu;
        const plume::RenderVertexBufferView vbv(ct.vb->at(0), ct.vb_bytes);
        const plume::RenderInputSlot slot(0, sizeof(Vertex));
        cl->setVertexBuffers(0, &vbv, 1, &slot);
        const plume::RenderIndexBufferView ibv(ct.ib->at(0), ct.ib_bytes, plume::RenderFormat::R32_UINT);
        cl->setIndexBuffer(&ibv);

        // Phase 1: Pure un-baked track albedo when decoupled GI + shadows are active; stock overhead lighting otherwise.
        const bool gi_on = !room && decoupled_gi_active();
        const float lw[3] = {0.25f, 0.94f, 0.25f};
        const float amb[3] = {gi_on ? 128.0f : 92.0f, gi_on ? 128.0f : 92.0f, gi_on ? 128.0f : 92.0f};
        const float dif[3] = {gi_on ? 0.0f : 36.0f, gi_on ? 0.0f : 36.0f, gi_on ? 0.0f : 36.0f};

        uint64_t bound_pipe = ~0ull;
        plume::RenderDescriptorSet *bound_set = nullptr;
        plume::RenderDescriptorSet *white_set = texture_set(&g_r.white, 8);

        for (const auto &d : ct.draws) {
            if (d.pipe_key != bound_pipe) {
                auto *pl = g_r.scene.pipeline(d.pipe_key);
                if (!pl) continue;
                cl->setPipeline(pl);
                bound_pipe = d.pipe_key;
            }
            if (ct_dyn_bias) {
                const uint8_t tier = (d.pipe_key == pipe_blend) ? 2u : (d.pipe_key == pipe_add) ? 1u : uint8_t(d.covered << 2);
                if (tier != ct_bound_bias) {
                    ct_bound_bias = tier;
                    // Tyre wear and lines lie up to 1 cm under the road they mark: lifted by 4 pixels of level ground.
                    if (tier == 2u)      cl->setDepthBias(8.0f, 1e-3f, 4.0f);
                    else if (tier == 1u) cl->setDepthBias(4.0f, 2.5e-4f, 1.0f);
                    else if (tier)       cl->setDepthBias(-4.0f * d.covered, -5e-4f * d.covered, -1.0f * d.covered);  // covered: step back.
                    // The limit grows with the layer: level ground reaches it at any distance, and two layers held at one limit flicker.
                    else                 cl->setDepthBias(0.0f, 0.0f, 0.0f);
                }
            }
            Texture *tex = (d.tex_idx < ct.textures.size() && ct.textures[d.tex_idx]) ? ct.textures[d.tex_idx].get() : &g_r.white;
            if (gi_on && tex != &g_r.white && tex->pbr_pack_idx >= 0 && size_t(tex->pbr_pack_idx) < g_pbr_pack.size()) {
                const auto &pe = g_pbr_pack[size_t(tex->pbr_pack_idx)];
                if (pe.alb_tex && pe.alb_tex->tex) {
                    tex = pe.alb_tex.get();
                }
            }
            plume::RenderDescriptorSet *ds = (tex == &g_r.white) ? white_set : texture_set(tex, 8);
            if (ds != bound_set) {
                cl->setGraphicsDescriptorSet(ds, 0);
                bound_set = ds;
            }

            const float *M = room ? cmd.interior.matrix : world->world_matrices[d.obj_idx].m;
            PushConstants pc{};
            for (int c = 0; c < 4; ++c) {
                const float *col = M + c * 4;
                const double c0 = col[0], c1 = col[1], c2 = col[2], c3 = col[3];
                pc.cx[c] = float(vp_cx[0] * c0 + vp_cx[1] * c1 + vp_cx[2] * c2 + vp_cx[3] * c3);
                pc.cy[c] = float(vp_cy[0] * c0 + vp_cy[1] * c1 + vp_cy[2] * c2 + vp_cy[3] * c3);
                pc.cz[c] = float(vp_cz[0] * c0 + vp_cz[1] * c1 + vp_cz[2] * c2 + vp_cz[3] * c3);
                pc.cw[c] = float(vp_cw[0] * c0 + vp_cw[1] * c1 + vp_cw[2] * c2 + vp_cw[3] * c3);
            }
            // Hardware dynamic depth+slope bias replaces the old constant clip-space kDecalZBias.
            // Transform world sun direction into object local space via M^T.
            float ll[3] = {
                M[0] * lw[0] + M[1] * lw[1] + M[2] * lw[2],
                M[4] * lw[0] + M[5] * lw[1] + M[6] * lw[2],
                M[8] * lw[0] + M[9] * lw[1] + M[10] * lw[2]
            };
            const float ll_len = std::sqrt(ll[0] * ll[0] + ll[1] * ll[1] + ll[2] * ll[2]);
            if (ll_len > 1e-4f) {
                pc.light[0] = ll[0] / ll_len;
                pc.light[1] = ll[1] / ll_len;
                pc.light[2] = ll[2] / ll_len;
            } else {
                pc.light[0] = lw[0]; pc.light[1] = lw[1]; pc.light[2] = lw[2];
            }
            pc.diffuse[0] = dif[0]; pc.diffuse[1] = dif[1]; pc.diffuse[2] = dif[2];
            pc.ambient[0] = amb[0]; pc.ambient[1] = amb[1]; pc.ambient[2] = amb[2];
            if (room) {
                for(int i=0;i<3;++i) {pc.ambient[i]*=.66f; pc.diffuse[i]*=.5f;}
            }
            pc.ambient[3] = 128.0f;
            pc.mode[0] = d.mode_x;
            pc.mode[1] = d.mode_y;
            pc.mode[2] = 0x80000000u;  // hardware tex.Sample(smp, uv) with full GPU mipmaps + aniso
            pc.mode[3] = 0;

            cl->setGraphicsPushConstants(0, &pc, 0, sizeof pc);
            const auto &part = room ? room->parts[d.part_idx] : world->mesh_parts[d.part_idx];
            cl->drawIndexedInstanced(part.index_count, 1, part.first_index, int32_t(part.base_vertex), 0);
        }
        ct.total_draws += ct.draws.size();
        EOD_PLOT("CookedWorldDraws", (int64_t)ct.draws.size());
    }
    if (!blend_pass) ++ct.frames_drawn;

    cl->setFramebuffer(nullptr);
    plume::RenderTextureBarrier out[2] = {
        plume::RenderTextureBarrier(color, plume::RenderTextureLayout::GENERAL),
        plume::RenderTextureBarrier(depth, plume::RenderTextureLayout::GENERAL)
    };
    cl->barriers(plume::RenderBarrierStage::ALL, out, depth ? 2 : 1);
    vl->vk = own;
    gs::hw::native_end();
}
#endif

void gs_command(uint32_t kind, const void *data, uint32_t size) {
#ifndef EOD_PLUME
    static std::unique_ptr<Mesh> custom_mesh;
#endif
    switch (kind) {
    case CMD_CUSTOM_WORLD: {
        Packet p;
        if (size != sizeof p) return;
        std::memcpy(&p, data, sizeof p);
#ifndef EOD_R7_RELEASE
#ifdef EOD_PLUME
        if (!enabled() || !plume_ready() || (modern::g_on && modern::live())) {
            finalize();
            g_active = false;
            flush();
            auto found = g_r.meshes.find(p.mesh);
            if (found != g_r.meshes.end()) raster_custom_world(p, *found->second->cpu);
            break;
        }
#else
        if (custom_mesh && custom_mesh->id == p.mesh) raster_custom_world(p, *custom_mesh);
#endif
#endif
#ifdef EOD_PLUME
        begin_object(p, RenderPassTag::PASS_TRACK);
        // Use this view's live colour/depth targets, scissor and origin. The
        // mesh supplies its own colours and has no dependency on retail TEX0.
        g_env = gs::world_strip_env(0x0B); // triangle, Gouraud, untextured
        g_env.ztst = 2;
        g_env.zmsk = g_env.ate = false;
        g_env.fbmsk = 0;
        g_xyoffset = gs::st.ctx[0].xyoffset;
        g_have_env = true;
        finalize();
        g_active = false;
#endif
        break;
    }
    case CMD_OBJ_FINALIZE: {
        Packet p;
        if (size < sizeof p) return;
        std::memcpy(&p, data, sizeof p);
#ifdef EOD_PLUME  // g_r (renderer counters) exists only with the Plume backend
        ++g_r.cmd_obj_finalize_total;
        ++g_r.r02b_win_obj_fin;
        const uint64_t t0 = platform_time_us();
#endif
        begin_object(p, p.pass_tag);
        finalize();
        g_active = false;
#ifdef EOD_PLUME
        g_r.prof_obj_fin_us += platform_time_us() - t0;
#endif
        break;
    }
    case CMD_OBJ: {
        Packet p;
        if (size < sizeof p) return;
        std::memcpy(&p, data, sizeof p);
        begin_object(p, p.pass_tag);
        break;
    }
    case CMD_OFF:
        finalize();
        g_active = false;
        break;
    case CMD_DIRECT_FINALIZE:
#ifdef EOD_PLUME
        ++g_r.cmd_direct_finalize_total;
        ++g_r.r02b_win_dir_fin;
#endif
        finalize();
        g_active = false;
        break;
    case CMD_QUEUE_MATERIAL: {
        QueueMaterial *owner;
        if (size != sizeof owner) return;
        std::memcpy(&owner, data, sizeof owner);
#ifdef EOD_PLUME
        g_queue_material.reset(owner);
#else
        delete owner;
#endif
        break;
    }
    case CMD_COOKED_WORLD: {
#ifdef EOD_PLUME
        WorldSubmission cmd{};
        if (size != sizeof cmd) return;
        std::memcpy(&cmd, data, sizeof cmd);
        draw_cooked_world(cmd);
#endif
        break;
    }
    case CMD_VIEWPORT_FINISH: {
#ifdef EOD_PLUME
        Packet vp_pkt{};
        if (size < sizeof vp_pkt) return;
        std::memcpy(&vp_pkt, data, sizeof vp_pkt);
        on_viewport_finish(vp_pkt);
#endif
        break;
    }
    case CMD_TRANSIENT_MESH: {
        std::shared_ptr<Mesh> *source;
        std::memcpy(&source, data, sizeof source);
        std::unique_ptr<std::shared_ptr<Mesh>> owner(source);
#ifdef EOD_PLUME
        const uint32_t id = (*source)->id;
        auto it = g_r.meshes.find(id);
        if (it == g_r.meshes.end()) {
            auto mesh = std::make_shared<GpuMesh>();
            mesh->cpu = std::move(*source);
            mesh->last_used_vb = g_r.vb;
            g_r.meshes.emplace(id, std::move(mesh));
            g_r.transient.emplace_back(id, g_r.vb);
        } else {
            it->second->last_used_vb = g_r.vb;
        }
#endif
        break;
    }
    case CMD_CUSTOM_WORLD_MESH:
    case CMD_MESH: {
        Mesh *m;
        std::memcpy(&m, data, sizeof m);
#ifdef EOD_PLUME
        if (m->replaces) {
            auto it = g_r.meshes.find(m->replaces);
            if (it != g_r.meshes.end()) {
                for (const Item &pi : g_r.pending)
                    if (pi.mesh == it->second.get()) {
                        flush();  // an object still to be drawn uses the old geometry
                        break;
                    }
                for (const Item &pi : g_r.shadow_pending)
                    if (pi.mesh == it->second.get()) {
                        flush_shadows();
                        break;
                    }
                g_r.retired_meshes.emplace_back(g_r.vb, it->second);
                g_r.meshes.erase(it);
            }
        }
        auto mesh = std::make_shared<GpuMesh>();
        mesh->cpu.reset(m);
        g_r.meshes[m->id] = std::move(mesh);
#else
        if (kind == CMD_CUSTOM_WORLD_MESH) custom_mesh.reset(m);
        else delete m;
#endif
        break;
    }
    default: break;
    }
}

bool gs_queue_dent_accepted(const QueueStripOmission &omission, const gs::Env &env, uint64_t xy) {
#ifdef EOD_PLUME
    if (gs::g_skip_frame) return true;
    if (!g_active || g_finalized || !g_have_env || !g_queue_material ||
        !g_queue_material->readiness || g_cur.frame != omission.frame || g_cur.serial != omission.serial ||
        g_cur.kind != KIND_QUEUE || g_cur.program != 0x02E0 || g_cur.itop != 0x80 ||
        !queue_draw_state(*g_queue_material, env, xy) || !queue_draw_state(*g_queue_material, g_env, g_xyoffset) ||
        !queue_texture_matches(*g_queue_material, env))
        return false;
    g_queue_omitted = !omission.reference;
    g_queue_reference = omission.reference;
    if (g_queue_omitted)
        g_frames[g_cur.frame].suppressed += omission.terminal.triangle_attempts;
    return true;
#else
    (void)omission;
    (void)env;
    (void)xy;
    return false;
#endif
}

bool gs_world_strip_ready() { return false; }

int world_strip_mode() { return 0; }

bool gs_submit_world_strip(const gs::Env &env, uint64_t xy, uint32_t triangles, bool reference) {
    (void)env;
    (void)xy;
    (void)triangles;
    (void)reference;
    return false;
}

bool gs_check_world_strip_draw(uint64_t xy, uint32_t triangles) {
#ifdef EOD_PLUME
    return g_active && g_have_env && !g_finalized && g_xyoffset == xy &&
           gs::g_env_serial == g_world_strip_reference_env &&
           g_frames[g_cur.frame].suppressed == g_world_strip_reference_prims + triangles;
#else
    (void)xy;
    (void)triangles;
    return false;
#endif
}

void gs_report_world_strips(uint64_t expected) {
#ifdef EOD_PLUME
    if (g_queue_mat_good || g_queue_mat_bad)
        std::fprintf(stderr, "[native] queue indexed material: matched=%llu mismatched=%llu checks=%zu texels=%llu texel_mismatch=%llu\n",
                     (unsigned long long)g_queue_mat_good, (unsigned long long)g_queue_mat_bad,
                     g_queue_verified.size(), (unsigned long long)g_queue_texels, (unsigned long long)g_queue_mismatch);
#endif
#ifdef EOD_PLUME
    if (g_queue_objects_eligible)
        std::fprintf(stderr, "[native] queue dent draws: eligible=%llu state_declined=%llu geometry_declined=%llu "
                     "ready=%llu recorded=%llu reference=%llu\n",
                     (unsigned long long)g_queue_objects_eligible, (unsigned long long)g_queue_state_declines,
                     (unsigned long long)g_queue_geometry_declines, (unsigned long long)g_queue_draws_ready,
                     (unsigned long long)g_queue_draws_omitted, (unsigned long long)g_queue_draws_reference);
#endif
    uint64_t total = 0;
    for (const auto &[view_y, count] : g_world_strip_recorded_by_view) {
        std::fprintf(stderr, "[native] world strip native view y=%d: %llu recorded\n",
                     view_y, (unsigned long long)count);
        total += count;
    }
    std::fprintf(stderr, "[native] world strip native recording: %llu recorded\n", (unsigned long long)total);
    if (total != expected) fatal("world strip recording count differs from admissions");
    static constexpr const char *names[] = {"object", "material", "state", "mesh", "target", "framebuffer",
                                             "indices", "texture", "sampler", "pipeline", "queue"};
    static_assert(std::size(names) == std::size(g_world_strip_declines));
    std::fprintf(stderr, "[native] world strip declines");
    for (size_t i = 0; i < std::size(names); ++i)
        std::fprintf(stderr, " %s=%llu", names[i], (unsigned long long)g_world_strip_declines[i]);
    std::fprintf(stderr, "\n");
}

bool gs_draw(const gs::Env &e, const gs::Vertex &v, const gs::Vertex *b, const gs::Vertex *c) {
    if (!g_active) {
#ifdef EOD_PLUME
        const bool retained_gs = !native_only() || (native_only_level() == 2 && b && !c);
        if (g_config.remaster_engine && g_r.remaster_3d_seen && !g_r.remaster_drawn &&
            retained_gs && !e.write_none && g_r.has_main_target && e.fbp == g_r.main_target.fbp)
            finish_remaster_3d();
        if (!g_r.pending.empty() || !g_r.shadow_pending.empty()) flush();  // before the GS draws something of its own
        if (retained_gs && !e.write_none && b && !c && !e.tme && !e.abe && e.ztst == 1 && !e.zmsk) {
            for (const auto &view : g_r.scene_views) {
                if (view.world_drawn && view.target.zbp == e.zbp) {
                    invalidate_scene_inputs();
                    break;
                }
            }
        }
#endif
        // EOD_NATIVE_ONLY=2: the GS still draws sprites (2D, HUD, the frame copy to the display
        // buffer), so the 3D scene on screen is Plume's alone and screenshots can be compared (P3).
        if (native_only() && !(native_only_level() == 2 && b && !c)) {
#ifdef EOD_PLUME
            // EOD_NATIVE_ONLY=1: intercept untextured Z/color clear sprites so Plume clears its
            // own target at the start of the next flush (zero GS primitives drawn, no stale depth).
            if (native_only_level() == 1 && b && !c && !e.tme && e.ztst == 1 && !e.zmsk) {
                OnlyClear &oc = g_only_clears[(uint32_t)e.fbp];
                oc.depth = true;
                oc.z = (float)((double)v.z / depth_range(e.zpsm));
                const bool depth_only = e.ate && e.atst == 0 && e.afail == 2;  // alpha NEVER, ZB_ONLY
                if ((e.fbmsk & 0xFFFFFFu) != 0xFFFFFFu && !depth_only) {
                    oc.color = true;
                    oc.r = v.r / 255.0f;
                    oc.g = v.g / 255.0f;
                    oc.b = v.b / 255.0f;
                    oc.a = v.a / 255.0f;
                }
            }
#endif
            g_only_dropped++;
            r7_audit::add(r7_audit::Counter::GsSuppressed);
            note_drop(e, v, b, c);
            return true;
        }
        return false;
    }
#ifdef EOD_PLUME
    if (!g_r.tried) init();
    if (!g_r.ok || (modern::g_on && modern::live())) {  // no renderer: the GS draws the object
        if (native_only()) {
            g_only_dropped++;
            r7_audit::add(r7_audit::Counter::GsSuppressed);
            note_drop(e, v, b, c);
            return true;
        }
        return false;
    }
#else
    if (native_only()) {
        g_only_dropped++;
        r7_audit::add(r7_audit::Counter::GsSuppressed);
        note_drop(e, v, b, c);
        return true;
    }
    return false;
#endif
    if (!g_have_env && !g_finalized) {
        g_env = e;
        g_xyoffset = context_xyoffset();
        g_have_env = true;
#ifdef EOD_PLUME
        q_check(e, v);
#endif
    }
#ifdef EOD_PLUME
    if (vertex_check_on()) {
        static const bool hooked = (diff_add_exit_report(vertex_check_report), true);
        (void)hooked;
        const gs::Vertex *vs[3] = {&v, b, c};
        vertex_check(vs, b && c ? 3 : 1);
    }
#endif
    static const uint64_t dbg = std::getenv("EOD_NATIVE_PASSES") ? std::strtoull(std::getenv("EOD_NATIVE_PASSES"), nullptr, 10) : 0;
    static uint64_t dbg_frame = 0;
    if (dbg && !dbg_frame && g_cur.frame >= dbg) dbg_frame = g_cur.frame;
    if (dbg && g_cur.frame == dbg_frame) {
        static uint32_t last_serial = ~0u, last_obj = ~0u, prims = 0;
        if (gs::g_env_serial != last_serial || g_cur.serial != last_obj) {
            std::fprintf(stderr, "[native] pass obj %u batch %08x prog %04x mesh %u: tme %d tbp %x tbw %u psm %x %ux%u tfx %d tcc %d abe %d abcd %d%d%d%d fix %u ate %d atst %d ztst %d zmsk %d fbmsk %x fbp %x rgba %u %u %u %u mine %.0f %.0f %.0f itop %x (prev run %u prims)\n",
                         g_cur.serial, g_cur.batch, g_cur.program, g_cur.mesh, e.tme, e.tbp, e.tbw, e.tpsm, e.tw, e.th, e.tfx, e.tcc,
                         e.abe, e.ba, e.bb, e.bc, e.bd, e.bfix, e.ate, e.atst, e.ztst, e.zmsk, e.fbmsk, e.fbp, v.r, v.g, v.b, v.a, g_cur.colour_b[0], g_cur.colour_b[1], g_cur.colour_b[2], g_cur.itop, prims);
            last_serial = gs::g_env_serial;
            last_obj = g_cur.serial;
            prims = 0;
        }
        prims++;
    }
    g_frames[g_cur.frame].suppressed++;
#ifdef EOD_PLUME
    if (e.tme && e.mmin >= 2) {  // the TEX1.K sequence the GS sees within the object (run check)
        const int32_t k = (int32_t)std::lround(e.k * 16.0f);
        if (g_gs_k.empty() || g_gs_k.back() != k) g_gs_k.push_back(k);
    }
#endif
    return true;
}

void gs_before_frame_skip() {
#ifdef EOD_PLUME
    if (g_world_strip_reference.texture) finalize();
    if (g_r.strip_framebuffer) flush();
#endif
}

// A GS memory transfer starts (TRXDIR written; BITBLTBUF/TRXPOS/TRXREG are set). Pending objects
// are drawn first only when it touches their frame or depth buffer: the texture manager's uploads
// between buckets do not (the objects' textures were decoded when they were queued).
void gs_barrier() {
    if (g_active) finalize();
#ifdef EOD_PLUME
    if (!g_r.shadow_pending.empty()) flush_shadows();
    if (g_r.pending.empty()) return;
    const Target &tg = g_r.target;
    uint32_t ff, fc, zf = 0, zc = 0;
    gs::page_range(tg.fbp, tg.fbw, tg.fpsm, 0, 0, (int)tg.fbw * 64, (int)tg.rows, ff, fc);
    if (tg.depth) gs::page_range(tg.zbp, tg.fbw, tg.zpsm, 0, 0, (int)tg.fbw * 64, (int)tg.rows, zf, zc);
    const uint64_t blt = gs::st.bitbltbuf, pos = gs::st.trxpos, reg = gs::st.trxreg;
    const uint32_t dir = (uint32_t)(gs::st.trxdir & 3);
    const int w = (int)(reg & 0xFFF), h = (int)((reg >> 32) & 0xFFF);
    auto overlaps = [&](uint32_t bp, uint32_t bw, uint32_t psm, int x, int y) {
        uint32_t f, c;
        gs::page_range(bp, bw, psm, x, y, w, h, f, c);
        auto hit = [&](uint32_t a0, uint32_t ac) {
            for (uint32_t i = 0; i < c; i++)
                if (((f + i - a0) % gs::kPages) < ac) return true;
            return false;
        };
        return hit(ff, fc) || (zc && hit(zf, zc));
    };
    bool touch = false;
    if (dir != 0)  // local -> host or local -> local: the source is read
        touch |= overlaps((uint32_t)(blt & 0x3FFF), (uint32_t)((blt >> 16) & 0x3F), (uint32_t)((blt >> 24) & 0x3F),
                          (int)(pos & 0x7FF), (int)((pos >> 16) & 0x7FF));
    if (dir != 1)  // host -> local or local -> local: the destination is written
        touch |= overlaps((uint32_t)((blt >> 32) & 0x3FFF), (uint32_t)((blt >> 48) & 0x3F), (uint32_t)((blt >> 56) & 0x3F),
                          (int)((pos >> 32) & 0x7FF), (int)((pos >> 48) & 0x7FF));
    if (touch) flush();
#endif
}

bool gs_movie_clear_ready() {
#ifdef EOD_PLUME
    return !g_active && g_r.pending.empty() && g_r.shadow_pending.empty();
#else
    return false;
#endif
}

// ---- stage R6: look toggle, P5 numbers ------------------------------------------------------
#ifdef EOD_PLUME
namespace {
struct LookTiming {
    std::chrono::steady_clock::time_point last{};
    double sum[2] = {}, max[2] = {};
    uint64_t n[2] = {};
    double after_toggle_max = 0;   // the frame a toggle took effect in
    uint32_t pending_toggle = 0;   // frames left to watch after a toggle
    size_t pipes_at_first = 0, sets_at_first = 0, pipes_now = 0;
    uint64_t sets_created = 0;
    uint64_t tex_bytes_first = 0;
} g_lt;
uint64_t count_sets() {
    uint64_t n = 0;
    for (auto &t : g_r.textures)
        for (auto &s : t.second->sets) n += s ? 1 : 0;
    return n;
}
void r6_report() {
    if (sun_cascades_enabled()) {
        const SunMaps &maps = g_r.sun_maps;
        std::fprintf(stderr, "[sun] summary composites=%llu armed=%llu resolved=%llu target-binds=%llu\n",
                     (unsigned long long)maps.composites, (unsigned long long)maps.armed,
                     (unsigned long long)maps.resolved, (unsigned long long)maps.scene_binds);
    }

    if (!g_r.ok) return;
    if (g_gpu.enabled) {
        for (uint32_t i = 0; i < GpuTimer::kRing; i++)
            if (g_gpu.slots[i].pending) gpu_timer_collect_slot(g_gpu.slots[i], false);
    }
    std::fprintf(stderr,
                 "[r6] materials: %zu records (%zu keyed); textures decoded %llu, indexed %llu, with a record %llu; "
                 "draws %llu, textured %llu, with a record %llu (%.1f%% of draws, %.1f%% of textured); palette fallbacks %llu; "
                 "low-confidence records seen %zu; Modern VFX draws fire %llu smoke %llu spark %llu\n",
                 g_mat_records, g_mat_bound, (unsigned long long)g_r.decoded, (unsigned long long)g_textures_indexed,
                 (unsigned long long)g_textures_material, (unsigned long long)g_draws_all, (unsigned long long)g_draws_textured,
                 (unsigned long long)g_draws_material, g_draws_all ? 100.0 * g_draws_material / g_draws_all : 0.0,
                 g_draws_textured ? 100.0 * g_draws_material / g_draws_textured : 0.0, (unsigned long long)g_pk_fallback,
                 g_low_seen.size(), (unsigned long long)g_draws_vfx[0], (unsigned long long)g_draws_vfx[1],
                 (unsigned long long)g_draws_vfx[2]);
    if (g_r.vram_memo.hits() || g_r.vram_memo.misses() || g_r.tex_evictions) {
        const uint64_t total_memo = g_r.vram_memo.hits() + g_r.vram_memo.misses();
        std::fprintf(stderr,
                     "[plume-s5] vram_memo hits=%llu misses=%llu (%.1f%% hit), tex_cache=%llu MB (%zu entries, evictions=%llu)\n",
                     (unsigned long long)g_r.vram_memo.hits(), (unsigned long long)g_r.vram_memo.misses(),
                     total_memo ? 100.0 * g_r.vram_memo.hits() / total_memo : 0.0,
                     (unsigned long long)(g_r.texture_bytes >> 20), g_r.textures.size(),
                     (unsigned long long)g_r.tex_evictions);
    }
    if (g_r.cooked_track.frames_drawn) {
        const auto &ct = g_r.cooked_track;
        std::fprintf(stderr,
                     "[native] cooked world summary: upload=%.2f ms, frames=%llu, avg_vis=%llu/%llu objects, avg_draws=%llu/f, frustum(%s) culled=%llu/%llu (%.1f%%)\n",
                     ct.upload_ms,
                     (unsigned long long)ct.frames_drawn,
                     (unsigned long long)(ct.total_objects_visible / ct.frames_drawn),
                     (unsigned long long)(ct.total_objects_tested / ct.frames_drawn),
                     (unsigned long long)(ct.total_draws / ct.frames_drawn),
                     world_visibility::simd_backend_name(),
                     (unsigned long long)g_r.frustum_culled_total,
                     (unsigned long long)g_r.frustum_tested_total,
                     g_r.frustum_tested_total ? 100.0 * g_r.frustum_culled_total / g_r.frustum_tested_total : 0.0);
    }
    if (g_vfx_billboards || g_vfx_volume_draws[VFX_FIRE] || g_vfx_volume_draws[VFX_EXHAUST] || g_vfx_volume_draws[VFX_EMBER])
        std::fprintf(stderr, "[r6] volume VFX fire %llu smoke %llu exhaust %llu ember %llu, "
                     "GPU billboard projections %llu, peak/vblank %u, budget fallbacks %llu\n",
                     (unsigned long long)g_vfx_volume_draws[VFX_FIRE], (unsigned long long)g_vfx_volume_draws[VFX_SMOKE],
                     (unsigned long long)g_vfx_volume_draws[VFX_EXHAUST], (unsigned long long)g_vfx_volume_draws[VFX_EMBER],
                     (unsigned long long)g_vfx_billboards, g_vfx_billboard_peak, (unsigned long long)g_vfx_budget_fallbacks);
    if (g_gpu.enabled && (g_gpu.frames[0] || g_gpu.frames[1])) {
        const double cm = g_gpu.frames[0] ? g_gpu.sum_ms[0] / g_gpu.frames[0] : 0.0;
        const double mm = g_gpu.frames[1] ? g_gpu.sum_ms[1] / g_gpu.frames[1] : 0.0;
        const double cs = g_gpu.frames[0] ? g_gpu.shadow_ms[0] / g_gpu.frames[0] : 0.0;
        const double ms = g_gpu.frames[1] ? g_gpu.shadow_ms[1] / g_gpu.frames[1] : 0.0;
        const double cd = g_gpu.frames[0] ? (double)g_gpu.draws[0] / g_gpu.frames[0] : 0.0;
        const double md = g_gpu.frames[1] ? (double)g_gpu.draws[1] / g_gpu.frames[1] : 0.0;
        LOG(LOG_CORE,
            "[R02B_SUMMARY] total_items=%llu -> total_draws=%llu (merged_runs=%llu, shadow %llu->%llu) "
            "obj_fin=%llu dir_fin=%llu mega_pages=%zu pso_pre=%u pso_rt=%u | Classic %.3f ms (%.0f draws/f, %llu f)",
            (unsigned long long)g_r.r02b_items_total, (unsigned long long)g_r.r02b_draws_total,
            (unsigned long long)g_r.r02b_merged_runs,
            (unsigned long long)g_r.r02b_shadow_items_total, (unsigned long long)g_r.r02b_shadow_draws_total,
            (unsigned long long)g_r.cmd_obj_finalize_total, (unsigned long long)g_r.cmd_direct_finalize_total,
            g_r.mega_vb_pages.size(), g_r.scene.prewarmed_count(), g_r.scene.runtime_compiles(),
            cm, cd, (unsigned long long)g_gpu.frames[0]);
        std::fprintf(stderr,
                     "[r6] GPU timing: Classic mean %.3f ms (max %.3f, shadow %.3f, %llu frames, %.0f draws/f) | "
                     "Modern mean %.3f ms (max %.3f, shadow %.3f, %llu frames, %.0f draws/f) | delta %+.3f ms\n",
                     cm, g_gpu.max_ms[0], cs, (unsigned long long)g_gpu.frames[0], cd,
                     mm, g_gpu.max_ms[1], ms, (unsigned long long)g_gpu.frames[1], md,
                     (g_gpu.frames[0] && g_gpu.frames[1]) ? (mm - cm) : 0.0);
        if (std::getenv("EOD_GPU_PROF")) {
            std::fprintf(stderr, "[r6-prof] spans:");
            for (int i = 0; i < 8; i++)
                if (g_gpu.span_cnt[i])
                    std::fprintf(stderr, " s%d=%.3fms(%llu)", i, g_gpu.span_sum_ms[i] / g_gpu.span_cnt[i],
                                 (unsigned long long)g_gpu.span_cnt[i]);
            std::fprintf(stderr, "\n[r6-prof] mf_draws: uber=%llu opaque=%llu scene_op=%llu water_op=%llu unlit_op=%llu pbr_ate=%llu scene_ate=%llu unlit_ate=%llu depth=%llu | afail: spec=%llu mixed=%llu other=%llu\n",
                         (unsigned long long)g_gpu.mf_draws[0], (unsigned long long)g_gpu.mf_draws[1],
                         (unsigned long long)g_gpu.mf_draws[2], (unsigned long long)g_gpu.mf_draws[3],
                         (unsigned long long)g_gpu.mf_draws[4], (unsigned long long)g_gpu.mf_draws[5],
                         (unsigned long long)g_gpu.mf_draws[6], (unsigned long long)g_gpu.mf_draws[7],
                         (unsigned long long)g_gpu.mf_draws[8], (unsigned long long)g_gpu.afail_spec,
                         (unsigned long long)g_gpu.afail_mixed, (unsigned long long)g_gpu.afail_other);
        }
    }
    for (int l = 0; l < 2; l++)
        if (g_lt.n[l])
            std::fprintf(stderr, "[look] %s frames %llu, mean %.2f ms, max %.2f ms\n", l ? "Modern" : "Classic",
                         (unsigned long long)g_lt.n[l], g_lt.sum[l] / g_lt.n[l], g_lt.max[l]);
    std::fprintf(stderr, "[look] sets made for a texture that already had its Classic and Modern sets: %llu\n", (unsigned long long)g_sets_late);
    std::fprintf(stderr, "[look] toggles %u, worst frame after a toggle %.2f ms, pipelines %zu, sun world %.3f %.3f %.3f\n",
                 g_look_toggles.load(), g_lt.after_toggle_max, g_r.scene.size(), g_sun_world[0], g_sun_world[1], g_sun_world[2]);
}
}  // namespace

// v1.1.3: Remaster/Modern look switching disabled; locked to Native Plume Classic.
bool look_available() { return false; }
bool toggle_look() {
    g_config.plume_modern = false;
    g_config.remaster_engine = false;
    return false;
}

void shadow_debug_set(int mode) {
    g_shadow_debug_mode.store(std::clamp(mode, 0, 10), std::memory_order_relaxed);
}
int shadow_debug_get() {
    return g_shadow_debug_mode.load(std::memory_order_relaxed);
}
void shadow_classic_sky_set(bool classic) {
    g_classic_sky.store(classic, std::memory_order_relaxed);
}
bool shadow_classic_sky_get() {
    return g_classic_sky.load(std::memory_order_relaxed);
}
void shadow_sun_set(bool enabled, const float dir[3]) {
    std::lock_guard<std::mutex> lk(g_shadow_lab_mtx);
    g_shadow_sun_ov_enabled = enabled;
    if (enabled && dir) {
        const float len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
        if (len > 1e-4f) {
            g_shadow_sun_ov_dir[0] = dir[0] / len;
            g_shadow_sun_ov_dir[1] = std::max(0.10f, std::fabs(dir[1] / len)); // EoD +Y-UP world: +Y points UP toward sun
            g_shadow_sun_ov_dir[2] = dir[2] / len;
        }
    }
}
ShadowLabStats shadow_lab_stats() {
    std::lock_guard<std::mutex> lk(g_shadow_lab_mtx);
    return g_shadow_lab_stats;
}
namespace {
void toggled(uint32_t n) {  // GS thread
    const bool m = g_config.plume_modern;
    g_lt.pending_toggle = 2;
    if (n == 1) {
        g_lt.pipes_at_first = g_r.scene.size();
        g_lt.sets_at_first = (size_t)count_sets();
        g_lt.tex_bytes_first = g_r.texture_bytes;
    }
    if (n == 1 || n % 10 == 0)
        std::fprintf(stderr, "[look] toggle %u -> %s at vb %llu: pipelines %zu (first toggle %zu), sets %llu (first %zu), textures %.1f MB (first %.1f)\n",
                     n, m ? "Modern" : "Classic", (unsigned long long)g_r.vb, g_r.scene.size(), g_lt.pipes_at_first,
                     (unsigned long long)count_sets(), g_lt.sets_at_first, g_r.texture_bytes / 1048576.0,
                     g_lt.tex_bytes_first / 1048576.0);
}
}  // namespace
bool look_modern() { return g_config.plume_modern; }
#else
bool look_available() { return false; }
bool toggle_look() { return false; }
bool look_modern() { return false; }
#endif

bool last_target(uint32_t &fbp, uint32_t &fbw, uint32_t &psm) {
#ifdef EOD_PLUME
    if (!g_r.has_main_target) return false;
    fbp = g_r.main_target.fbp;
    fbw = g_r.main_target.fbw;
    psm = g_r.main_target.fpsm;
    return true;
#else
    (void)fbp; (void)fbw; (void)psm;
    return false;
#endif
}

void gs_finish_submissions(uint64_t frame) {
    finalize();
    g_active = false;
    flush();
    report(frame, true);
}

void gs_vblank(uint64_t frame) {
    EOD_TRACE_ZONE("native_renderer.frame");
    if (g_active) finalize();
    g_active = false;
    flush();
#ifdef EOD_PLUME
    {
        std::lock_guard<std::mutex> lk(g_r.pick_mtx);
        if (visual_inspector::is_active()) {
            if (!g_r.pick_frame_cur.empty()) {
                g_r.pick_frame_last = std::move(g_r.pick_frame_cur);
                g_r.pick_frame_cur.clear();
            }
        } else if (!g_r.pick_frame_cur.empty() || !g_r.pick_frame_last.empty()) {
            g_r.pick_frame_cur.clear();
            g_r.pick_frame_last.clear();
        }
    }
#ifdef EOD_TRACY
    static const bool stress_trace = std::getenv("EOD_RACE_STRESS_TRACE") != nullptr;
    if (stress_trace) {
        static uint64_t fire, smoke, exhaust, ember;
        const auto df = g_vfx_volume_draws[VFX_FIRE] - fire, ds = g_vfx_volume_draws[VFX_SMOKE] - smoke;
        const auto dx = g_vfx_volume_draws[VFX_EXHAUST] - exhaust, de = g_vfx_volume_draws[VFX_EMBER] - ember;
        std::fprintf(stderr, "[race-vfx] vb=%llu fire=%llu smoke=%llu exhaust=%llu spark=%llu\n",
            (unsigned long long)frame, (unsigned long long)df, (unsigned long long)ds,
            (unsigned long long)dx, (unsigned long long)de);
        fire += df; smoke += ds; exhaust += dx; ember += de;
    }
#endif
#endif
    end_vblank(frame);
    report(frame);
#ifdef EOD_PLUME
    // stage R6: frame time per look (GS thread, vblank to vblank), the test toggle (P5)
    {
        static const bool hooked = (diff_add_exit_report(r6_report), true);
        (void)hooked;
        const auto now = std::chrono::steady_clock::now();
        if (g_lt.last.time_since_epoch().count() && g_r.ok) {
            const double ms = std::chrono::duration<double, std::milli>(now - g_lt.last).count();
            const int l = g_config.plume_modern ? 1 : 0;
            g_lt.sum[l] += ms, g_lt.n[l]++, g_lt.max[l] = std::max(g_lt.max[l], ms);
            static const bool flog = std::getenv("EOD_LOOK_FRAME_LOG") != nullptr;
            if (flog) std::fprintf(stderr, "[lookf] vb %llu %s %.2f ms\n", (unsigned long long)frame, l ? "M" : "C", ms);
            if (g_lt.pending_toggle) {
                g_lt.after_toggle_max = std::max(g_lt.after_toggle_max, ms);
                g_lt.pending_toggle--;
            }
        }
        g_lt.last = now;
        static const long every = std::getenv("EOD_LOOK_TOGGLE_EVERY") ? std::atol(std::getenv("EOD_LOOK_TOGGLE_EVERY")) : 0;
        static const long from = std::getenv("EOD_LOOK_TOGGLE_FROM") ? std::atol(std::getenv("EOD_LOOK_TOGGLE_FROM")) : 600;
        static const long count = std::getenv("EOD_LOOK_TOGGLE_COUNT") ? std::atol(std::getenv("EOD_LOOK_TOGGLE_COUNT")) : 100;
        if (every > 0 && g_r.ok && (long)frame >= from && ((long)frame - from) % every == 0 && (long)g_look_toggles.load() < count)
            toggle_look();
        static uint32_t seen = 0;
        while (seen != g_look_toggles.load()) toggled(++seen);
        if (g_r.ok && frame % 1200 == 0) r6_report();
    }
#endif
}

void ee_point_lights(const float (*xyz)[3], uint32_t count) {
#ifdef EOD_PLUME
    std::lock_guard<std::mutex> lk(g_ee_floodlights_mtx);
    g_ee_floodlights.clear();
    g_ee_floodlights.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
        g_ee_floodlights.push_back({xyz[i][0], xyz[i][1], xyz[i][2]});
#else
    (void)xyz; (void)count;
#endif
}

uint64_t fog_fge_draws() { return g_fge_draws.load(); }

void upload_livery_texture(uint64_t livery_id, uint32_t w, uint32_t h, const uint8_t *rgba, std::span<const LiveryRegion> regions) {
#ifdef EOD_PLUME
    if (livery_id == 0 || !rgba || w == 0 || h == 0 || w > 8192u || h > 8192u) return;
    std::lock_guard<std::mutex> lk(g_live_livery_mutex);
    auto &slot = g_live_liveries[livery_id];
    if (!slot) slot = std::make_unique<LiveLivery>();
    const bool same = !slot->cleared && slot->w == w && slot->h == h && slot->cpu_rgba.size() == static_cast<size_t>(w) * h * 4u;
    take_live_picture(slot->cpu_rgba, same, slot->dirty, slot->regions, w, h, rgba, regions);
    slot->w = w;
    slot->h = h;
    slot->cleared = false;
#else
    (void)livery_id; (void)w; (void)h; (void)rgba; (void)regions;
#endif
}

void upload_livery_material_map(uint64_t livery_id, uint32_t w, uint32_t h, const uint8_t *rgba, std::span<const LiveryRegion> regions) {
#ifdef EOD_PLUME
    std::lock_guard<std::mutex> lock(g_live_livery_mutex);
    const auto it=g_live_liveries.find(livery_id);
    if(it==g_live_liveries.end())return;
    auto& live=*it->second;
    if(!rgba || !w || !h) {
        if(live.map_rgba.empty()&&!live.gpu_map)return;
        live.map_rgba.clear();live.map_w=live.map_h=0;live.map_regions.reset();live.map_dirty=true;
        return;
    }
    if(w>8192||h>8192)return;
    const auto size=static_cast<size_t>(w)*h*4;
    const bool same=live.map_w==w&&live.map_h==h&&live.map_rgba.size()==size;
    if(same&&regions.empty()&&std::memcmp(live.map_rgba.data(),rgba,size)==0)return;
    take_live_picture(live.map_rgba,same,live.map_dirty,live.map_regions,w,h,rgba,regions);
    live.map_w=w;live.map_h=h;
#else
    (void)livery_id;(void)w;(void)h;(void)rgba;(void)regions;
#endif
}

void set_livery_material(uint64_t livery_id, bool enabled, float roughness, float metallic, float clearcoat, uint8_t effect) {
#ifdef EOD_PLUME
    std::lock_guard<std::mutex> lock(g_live_livery_mutex);
    const auto it = g_live_liveries.find(livery_id);
    if (it == g_live_liveries.end()) return;
    auto quantize = [](float v, uint32_t range) {
        if (!std::isfinite(v)) v = 0.f;
        return static_cast<uint32_t>(std::round(std::clamp(v, 0.f, 1.f) * range));
    };
    it->second->paint_material_bits = enabled
        ? 0x40000000u | (quantize(roughness, 31u) << 16) |
          (quantize(metallic, 31u) << 21) | (quantize(clearcoat, 15u) << 26) | (effect <= 3 ? effect : 0u)
        : 0u;
#else
    (void)livery_id; (void)enabled; (void)roughness; (void)metallic; (void)clearcoat; (void)effect;
#endif
}

void clear_livery_texture(uint64_t livery_id) {
#ifdef EOD_PLUME
    if (livery_id == 0) return;
    std::lock_guard<std::mutex> lk(g_live_livery_mutex);
    auto it = g_live_liveries.find(livery_id);
    if (it == g_live_liveries.end()) return;
    LiveLivery &entry = *it->second;
    entry.cpu_rgba.clear();
    entry.cpu_rgba.shrink_to_fit();
    entry.map_rgba.clear();entry.map_rgba.shrink_to_fit();entry.map_w=entry.map_h=0;entry.map_dirty=false;
    entry.w = 0;
    entry.h = 0;
    entry.dirty = false;
    entry.cleared = true;
    if (!entry.gpu_tex && !entry.gpu_map) {
        g_live_liveries.erase(it);
    } else {
        g_live_livery_cleared_pending.store(true, std::memory_order_release);
    }
#else
    (void)livery_id;
#endif
}

void bind_model_livery(uint32_t model_handle, uint64_t livery_id) {
    std::lock_guard<std::mutex> lk(g_model_livery_mutex);
    if (livery_id == 0) g_model_liveries.erase(model_handle);
    else g_model_liveries[model_handle] = livery_id;
    g_model_livery_count.store(static_cast<uint32_t>(g_model_liveries.size()), std::memory_order_release);
}

void clear_all_model_liveries() {
    std::lock_guard<std::mutex> lk(g_model_livery_mutex);
    g_model_liveries.clear();
    g_model_livery_count.store(0u, std::memory_order_release);
}

uint64_t resolve_model_livery(uint32_t model_handle) {
    if (g_model_livery_count.load(std::memory_order_acquire) == 0u) return 0u;
    std::lock_guard<std::mutex> lk(g_model_livery_mutex);
    const auto it = g_model_liveries.find(model_handle);
    return it != g_model_liveries.end() ? it->second : 0u;
}

}  // namespace native
