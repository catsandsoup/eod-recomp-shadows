// Fixed camera-relative directional shadow volumes, multi-tower night stadium atlas,
// and native depth reprojection.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace native::sun_cascades {

using Vec3 = std::array<double, 3>;
using Rows = std::array<std::array<double, 4>, 4>;

constexpr uint32_t kResolution = 2048;
constexpr double kNearRadius = 24.0;
constexpr double kFarRadius = 156.0;
constexpr double kNearBlendStart = 18.0, kNearBlendEnd = 24.0;
constexpr double kFarFadeStart = 122.0, kFarFadeEnd = 152.0;
constexpr uint32_t kMaxNightTowers = 4;
constexpr double kNightTowerRadius = 38.0;
constexpr double kNightTowerHalfDepth = 115.0;
constexpr uint32_t kSkyVisResolution = 512;
constexpr double kSkyVisRadius = 120.0;
constexpr double kSkyVisHeightAbove = 75.0;
constexpr double kSkyVisHeightBelow = 45.0;

inline bool daylight(uint32_t fog) {
    // Bright authored horizon vs dark night skies.
    return 0.2126 * (fog & 255) + 0.7152 * (fog >> 8 & 255) + 0.0722 * (fog >> 16 & 255) >= 24;
}

inline Vec3 add(Vec3 a, Vec3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 scale(Vec3 a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline Vec3 unit(Vec3 a) {
    const double len = std::sqrt(dot(a, a));
    return len > 1e-9 ? scale(a, 1.0 / len) : Vec3{0, 1, 0};
}

struct Box {
    Vec3 center;
    double radius, half_depth;
};

struct View {
    std::array<Vec3, 3> axis;   // X and Y on the map, then depth traveling away from the light
    std::array<Box, 2> box;
};

inline View make_view(Vec3 camera, Vec3 forward, Vec3 toward_sun, uint32_t resolution = kResolution) {
    View view{};
    const Vec3 sun_u = unit(toward_sun);
    const Vec3 z = scale(sun_u, -1.0);
    const Vec3 up = std::abs(z[1]) < 0.96 ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
    const Vec3 x = unit(cross(up, z));
    view.axis = {x, cross(z, x), z};
    // Extend shadow box depth by 1.5x at low grazing sun angles so long sunset shadows never clip.
    const double depth_mul = (std::abs(sun_u[1]) <= 0.35) ? 1.5 : 1.0;
    // Near 24m (2.34 cm/texel at 2048^2) for razor-sharp car/tire contact; Far 156m for grandstands, trees, hills.
    view.box = {Box{{}, kNearRadius, 92.0 * depth_mul}, Box{{}, kFarRadius, 210.0 * depth_mul}};
    const double res = static_cast<double>(std::max(1u, resolution));
    for (size_t i = 0; i < view.box.size(); ++i) {
        Box &box = view.box[i];
        const Vec3 focus = add(camera, scale(unit(forward), i == 0 ? 10.5 : 58.0));
        const double steps[] = {2.0 * box.radius / res, 2.0 * box.radius / res, 1.0};
        for (size_t k = 0; k < 3; ++k)
            box.center[k] = std::round(dot(view.axis[k], focus) / steps[k]) * steps[k];
    }
    return view;
}

// Single night stadium floodlight tower selected from EE FlareSource[24] (0x3DBB48).
struct NightTower {
    Vec3 world_pos{};
    Vec3 toward_light{}; // unit vector pointing UP toward this stadium tower (+Y UP)
    double weight = 0.0; // smooth inverse-square distance weight
    View view{};         // view.box[0] holds this tower's texel-snapped 1024^2 tile box
};

inline View make_tower_view(Vec3 focus, Vec3 toward_light, uint32_t tile_resolution) {
    View view{};
    const Vec3 light_u = unit(toward_light);
    const Vec3 z = scale(light_u, -1.0);
    const Vec3 up = std::abs(z[1]) < 0.96 ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
    const Vec3 x = unit(cross(up, z));
    view.axis = {x, cross(z, x), z};
    view.box[0] = Box{{}, kNightTowerRadius, kNightTowerHalfDepth};
    view.box[1] = view.box[0];
    const double res = static_cast<double>(std::max(1u, tile_resolution));
    const double steps[] = {2.0 * view.box[0].radius / res, 2.0 * view.box[0].radius / res, 1.0};
    for (size_t k = 0; k < 3; ++k)
        view.box[0].center[k] = std::round(dot(view.axis[k], focus) / steps[k]) * steps[k];
    return view;
}

// Pick up to kMaxNightTowers real stadium floodlight towers around the active arena region,
// prioritizing nearby elevated towers with strong angular separation so cars cast realistic
// crossing multi-directional stadium shadows without popping as the player drives around the track.
inline std::vector<NightTower> select_night_towers(Vec3 camera, Vec3 forward,
                                                   const std::vector<Vec3> &raw_towers,
                                                   uint32_t tile_resolution) {
    const Vec3 focus = add(camera, scale(unit(forward), 12.0));
    struct Cand {
        Vec3 pos;
        Vec3 dir_xz;
        Vec3 toward;
        double hdist;
        double weight;
    };
    std::vector<Cand> cands;
    cands.reserve(raw_towers.size());
    for (const Vec3 &tp : raw_towers) {
        if (!std::isfinite(tp[0]) || !std::isfinite(tp[1]) || !std::isfinite(tp[2])) continue;
        const double dx = tp[0] - focus[0];
        const double dy = tp[1] - focus[1];
        const double dz = tp[2] - focus[2];
        const double hdist2 = dx * dx + dz * dz;
        if (dy < 3.0 || hdist2 < 0.5 || hdist2 > 220.0 * 220.0) continue;
        const double hdist = std::sqrt(hdist2);
        const Vec3 dir_xz{dx / hdist, 0.0, dz / hdist};
        // Preserve authentic angled tower direction while keeping readable overhead elevation (25..70 deg)
        const double clamped_h = std::clamp(hdist, dy * 0.35, dy * 1.65);
        const double eff_y = std::clamp(dy, 12.0, 48.0);
        const Vec3 toward = unit({dir_xz[0] * clamped_h, eff_y, dir_xz[2] * clamped_h});
        const double r = hdist / 62.0;
        const double weight = std::clamp(1.0 / (1.0 + r * r), 0.16, 1.0);
        cands.push_back({tp, dir_xz, toward, hdist, weight});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.hdist < b.hdist; });

    std::vector<Cand> picked;
    picked.reserve(kMaxNightTowers);
    // Pass 1: select closest angularly distinct towers (spread across opposite sides of the stadium!)
    for (const Cand &c : cands) {
        if (picked.size() >= kMaxNightTowers) break;
        bool too_close_angle = false;
        for (const Cand &p : picked) {
            if (dot(c.dir_xz, p.dir_xz) > 0.55) { too_close_angle = true; break; }
        }
        if (!too_close_angle) picked.push_back(c);
    }
    // Pass 2: if fewer than kMaxNightTowers distinct angles found, allow tighter separation (down to ~25 deg)
    if (picked.size() < kMaxNightTowers) {
        for (const Cand &c : cands) {
            if (picked.size() >= kMaxNightTowers) break;
            bool dup = false;
            for (const Cand &p : picked) {
                if (dot(c.dir_xz, p.dir_xz) > 0.90) { dup = true; break; }
            }
            if (!dup) picked.push_back(c);
        }
    }

    std::vector<NightTower> out;
    out.reserve(picked.size());
    for (const Cand &c : picked) {
        NightTower nt{};
        nt.world_pos = c.pos;
        nt.toward_light = c.toward;
        nt.weight = c.weight;
        nt.view = make_tower_view(focus, c.toward, tile_resolution);
        out.push_back(nt);
    }
    return out;
}

struct CascadeHistory {
    bool valid = false;
    Vec3 cam_pos{}, cam_fwd{0, 0, 1}, sun_dir{0, 1, 0};
    int32_t sc[4] = {};
    View far_view{};
};

inline bool should_update_far_cascade(uint64_t pass_index, Vec3 cam_pos, Vec3 cam_fwd, Vec3 sun_dir,
                                      CascadeHistory &hist, bool &out_cut_invalidated,
                                      const int32_t *view_sc = nullptr) {
    const Vec3 fwd_u = unit(cam_fwd);
    const Vec3 sun_u = unit(sun_dir);
    bool force = !hist.valid;
    if (!force) {
        const Vec3 dp = sub(cam_pos, hist.cam_pos);
        const double dist2 = dot(dp, dp);
        const double fdot = dot(fwd_u, hist.cam_fwd);
        const double sdot = dot(sun_u, hist.sun_dir);
        // Ignore collision camera shake (<12m delta, <60 deg yaw); only force rebuild on true camera cuts/teleports.
        if (dist2 > 144.0 || fdot < 0.50 || sdot < 0.998) force = true;
        if (view_sc && (view_sc[0] != hist.sc[0] || view_sc[1] != hist.sc[1] ||
                        view_sc[2] != hist.sc[2] || view_sc[3] != hist.sc[3]))
            force = true;
    }
    out_cut_invalidated = force;
    const bool update = force || ((pass_index & 1ull) == 0ull);
    hist.valid = true;
    hist.cam_pos = cam_pos;
    hist.cam_fwd = fwd_u;
    hist.sun_dir = sun_u;
    if (view_sc) {
        for (int i = 0; i < 4; ++i) hist.sc[i] = view_sc[i];
    }
    return update;
}

struct Reprojection {
    float rows[3][4]{};
    bool valid = false;
};

inline Reprojection make_reprojection(const Rows &clip, const std::array<Vec3, 3> &light_axis) {
    Reprojection out{};
    const Vec3 x{clip[0][0], clip[0][1], clip[0][2]};
    const Vec3 y{clip[1][0], clip[1][1], clip[1][2]};
    const Vec3 w{clip[3][0], clip[3][1], clip[3][2]};
    const Vec3 z{clip[2][0], clip[2][1], clip[2][2]};
    const double det = dot(x, cross(y, w));
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return out;
    const Vec3 dx = scale(cross(y, w), 1 / det);
    const Vec3 dy = scale(cross(w, x), 1 / det);
    const Vec3 dw = scale(cross(x, y), 1 / det);
    const double depth_offset = dot(z, w) / dot(w, w);
    const double depth_numerator = clip[2][3] - depth_offset * clip[3][3];
    if (!std::isfinite(depth_numerator) || depth_numerator <= 0 || !std::isfinite(depth_offset)) return out;
    for (size_t i = 0; i < 3; ++i) {
        out.rows[i][0] = static_cast<float>(dot(light_axis[i], dx));
        out.rows[i][1] = static_cast<float>(dot(light_axis[i], dy));
        out.rows[i][2] = static_cast<float>(dot(light_axis[i], dw));
    }
    out.rows[0][3] = static_cast<float>(depth_numerator);
    out.rows[1][3] = static_cast<float>(depth_offset);
    out.valid = true;
    return out;
}

struct Bounds {
    Vec3 center{}, extent{};
};

inline Vec3 project(const View &view, const Box &box, Vec3 point) {
    return {(dot(view.axis[0], point) - box.center[0]) / box.radius,
            (dot(view.axis[1], point) - box.center[1]) / box.radius,
            0.5 + (dot(view.axis[2], point) - box.center[2]) / (2 * box.half_depth)};
}

// Project the native model transform and reject only when its source vertices' bound misses the box.
inline bool caster_rows(const View &view, const Box &box, const float (&model)[12],
                        const Bounds &bounds, float (&rows)[3][4]) {
    const double half[] = {box.radius, box.radius, box.half_depth};
    for (size_t i = 0; i < 3; ++i) {
        const Vec3 a = view.axis[i];
        const Vec3 local{a[0] * model[0] + a[1] * model[4] + a[2] * model[8],
                         a[0] * model[1] + a[1] * model[5] + a[2] * model[9],
                         a[0] * model[2] + a[1] * model[6] + a[2] * model[10]};
        const double t = a[0] * model[3] + a[1] * model[7] + a[2] * model[11] - box.center[i];
        const double extent = dot({std::abs(local[0]), std::abs(local[1]), std::abs(local[2])}, bounds.extent);
        if (std::abs(dot(local, bounds.center) + t) > half[i] + extent) return false;
        const double inv_extent = 1.0 / (half[i] * (i == 2 ? 2.0 : 1.0));
        for (size_t k = 0; k < 3; ++k) rows[i][k] = static_cast<float>(local[k] * inv_extent);
        rows[i][3] = static_cast<float>(t * inv_extent + (i == 2 ? 0.5 : 0));
    }
    return true;
}

// ============================================================================
// TOP-DOWN ORTHOGRAPHIC SKY-VISIBILITY ROOF OCCLUSION (GAP 2)
// Looks straight down -Y so static roofs, barns, grandstands, bridges, and tunnels
// record their top elevation into a 512x512 D32_FLOAT map (0.0 = top_y, 1.0 = bot_y).
// ============================================================================
struct SkyVisBox {
    double cx = 0.0, cz = 0.0;
    double top_y = kSkyVisHeightAbove;
    double span_y = kSkyVisHeightAbove + kSkyVisHeightBelow;
    double radius = kSkyVisRadius;
    uint32_t resolution = kSkyVisResolution;
};

struct SkyVisHistory {
    bool valid = false;
    Vec3 cam_pos{};
    uint64_t track_gen = 0;
    uint32_t event_mask = 0;
};

inline SkyVisBox make_sky_vis_box(Vec3 camera, uint32_t resolution = kSkyVisResolution,
                                  double radius = kSkyVisRadius) {
    SkyVisBox box{};
    box.resolution = std::max(16u, resolution);
    box.radius = radius;
    const double step = 2.0 * radius / static_cast<double>(box.resolution);
    box.cx = std::round(camera[0] / step) * step;
    box.cz = std::round(camera[2] / step) * step;
    box.top_y = std::round(camera[1]) + kSkyVisHeightAbove;
    box.span_y = kSkyVisHeightAbove + kSkyVisHeightBelow;
    return box;
}

inline bool should_update_sky_vis(uint64_t pass_index, Vec3 cam_pos, uint64_t track_gen,
                                  uint32_t event_mask, SkyVisHistory &hist, bool &out_invalidated) {
    bool force = !hist.valid || hist.track_gen != track_gen || hist.event_mask != event_mask;
    if (!force) {
        const double dx = cam_pos[0] - hist.cam_pos[0];
        const double dy = cam_pos[1] - hist.cam_pos[1];
        const double dz = cam_pos[2] - hist.cam_pos[2];
        if (dx * dx + dy * dy + dz * dz > 144.0) force = true; // >12m teleport/cut
    }
    out_invalidated = force;
    const bool update = force || ((pass_index & 7ull) == 0ull);
    if (update) {
        hist.valid = true;
        hist.cam_pos = cam_pos;
        hist.track_gen = track_gen;
        hist.event_mask = event_mask;
    }
    return update;
}

inline bool sky_vis_caster_rows(const SkyVisBox &box, const float (&model)[12],
                                const Vec3 &world_min, const Vec3 &world_max, float (&rows)[3][4]) {
    const double bot_y = box.top_y - box.span_y;
    if (world_max[0] < box.cx - box.radius || world_min[0] > box.cx + box.radius ||
        world_max[2] < box.cz - box.radius || world_min[2] > box.cz + box.radius ||
        world_max[1] < bot_y || world_min[1] > box.top_y)
        return false;
    const double inv_r = 1.0 / box.radius;
    const double inv_sy = 1.0 / box.span_y;
    // X -> (wx - cx) / radius
    rows[0][0] = static_cast<float>(model[0] * inv_r);
    rows[0][1] = static_cast<float>(model[1] * inv_r);
    rows[0][2] = static_cast<float>(model[2] * inv_r);
    rows[0][3] = static_cast<float>((model[3] - box.cx) * inv_r);
    // Y -> (wz - cz) / radius
    rows[1][0] = static_cast<float>(model[8] * inv_r);
    rows[1][1] = static_cast<float>(model[9] * inv_r);
    rows[1][2] = static_cast<float>(model[10] * inv_r);
    rows[1][3] = static_cast<float>((model[11] - box.cz) * inv_r);
    // Z -> (top_y - wy) / span_y  (0 at top_y, 1 at bot_y, LESS_EQUAL keeps highest roof)
    rows[2][0] = static_cast<float>(-model[4] * inv_sy);
    rows[2][1] = static_cast<float>(-model[5] * inv_sy);
    rows[2][2] = static_cast<float>(-model[6] * inv_sy);
    rows[2][3] = static_cast<float>((box.top_y - model[7]) * inv_sy);
    return true;
}

// Reference CPU evaluator matching ps_sun_composite roof sky-visibility attenuation.
inline double eval_roof_sky_visibility(double world_y, double roof_y) {
    const double dh = roof_y - world_y;
    if (dh <= 0.65 || dh >= 30.0) return 1.0;
    auto smooth = [](double e0, double e1, double x) {
        const double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };
    const double occ = smooth(0.65, 1.85, dh) * (1.0 - smooth(24.0, 30.0, dh));
    return 1.0 - occ * 0.86;
}

}  // namespace native::sun_cascades
