// Native EE runtime bridge for MutatorEngine (Milestone 2).
// Linked only into the full `eod` executable (picked up by src/*.cpp glob);
// standalone unit tests inject mock callbacks into mutator_hooks directly.
#include "mutator_hooks.h"
#include "mutator_engine.h"
#include "mutator_presets.h"
#include "live_link.h"
#include "battle_driver.h"
#include "netplay_names.h"
#include "netplay_damage_detail.h"
#include "battle_layout.h"
#include "race_results.h"
#include "session_start.h"
#include "visual_car_list.h"
#include "core/config.h"
#include "core/cpu.h"
#include "core/memory.h"
#include "platform/platform.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" {
void f_001D8F58(void); // Terrain ground-snap pose builder(out_pose, pt_xz, dir_xz)
void f_00189F50(void); // CarRepair(car)
void f_0017AF80(void); // SceneObjectSetPose(obj, pose_4x3)
void f_00201848(void); // Reset participant HUD/camera wreck latch(slot)
void f_002149E8(void); // DetachTrailer(trailer)
void f_001675C0(void); // BattleRespawnCar(master, slot)
void f_00176710(void); // RequestPhysicsPause()
void f_001766F8(void); // RequestPhysicsUnpause()
void f_002393B8(void); // AudioPause()
void f_002393A8(void); // AudioResume()
void f_0018CA98(void); // CarApplyCollisionDamage(car, impulse, point, negate, other_idx, surface)
void eod_camera_set_free_pose(const float pos[3], const float *yaw, const float *pitch);
}

bool overlay_menu_open();
void overlay_toggle();

namespace {

constexpr uint32_t kBridgeScratch = battle_layout::kScratch + 0x180u;

float rf(uint32_t a) {
    const uint32_t u = ee_r32(a);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void wf(uint32_t a, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    ee_w32(a, u);
}

bool ee_ground_snap_y(float x, float z, float &out_y) {
    if (!g_ram || !std::isfinite(x) || !std::isfinite(z)) return false;
    // Guard against uninitialized SCOL collision world during early world construct / failed load.
    if (ee_r32(0x003D2098u) == 0u) return false;
    const uint32_t out_pose = kBridgeScratch;
    const uint32_t pt_xz = kBridgeScratch + 0x60u;
    const uint32_t dir_xz = kBridgeScratch + 0x70u;
    const EEState saved = g_ee;
    wf(pt_xz, x); wf(pt_xz + 4u, z);
    wf(dir_xz, 0.0f); wf(dir_xz + 4u, 1.0f);
    g_ee.r[4].ud[0] = out_pose;
    g_ee.r[5].ud[0] = pt_xz;
    g_ee.r[6].ud[0] = dir_xz;
    f_001D8F58();
    const float y = rf(out_pose + 0x28u);
    g_ee = saved;
    if (!std::isfinite(y) || std::fabs(y) > 10000.0f) return false;
    out_y = y;
    return true;
}

void ee_repair_car(uint32_t car) {
    if (!g_ram || !car || (car & 3u) || car > EE_RAM_SIZE - 0x1C34u) return;
    // Guard against f_00189F50 writing through null wheel_ptr before f_00175470 finishes physics init.
    if (ee_r32(0x00494D28u) == 0u || ee_r32(0x00494D34u) == 0u) return;
    const EEState saved = g_ee;
    g_ee.r[4].ud[0] = car;
    f_00189F50();
    g_ee = saved;
}

void ee_set_car_pose(uint32_t car, const float pose_4x3[12]) {
    if (!g_ram || !car || (car & 3u) || car > EE_RAM_SIZE - 0x1C34u || !pose_4x3) return;
    const uint32_t scratch_pose = kBridgeScratch + 0x80u;
    for (int i = 0; i < 12; ++i) wf(scratch_pose + static_cast<uint32_t>(i) * 4u, pose_4x3[i]);
    const EEState saved = g_ee;
    g_ee.r[4].ud[0] = car;
    g_ee.r[5].ud[0] = scratch_pose;
    f_0017AF80();
    g_ee = saved;

    // Sync VisualCar snapshot and all 4 attached visual wheel world transforms immediately
    // so wheels never hover at the old chassis position when teleporting (including while paused).
    uint32_t slot = battle_layout::kMaxCars;
    for (uint32_t i = 0; i < battle_layout::kMaxCars; ++i) {
        if (ee_r32(battle_layout::kParticipantTable + i * 4u) == car) {
            slot = i;
            break;
        }
    }
    if (slot >= battle_layout::kMaxCars) {
        const uint32_t idx = ee_r32(car + 0x1DCu);
        if (idx < battle_layout::kMaxCars) slot = idx;
    }
    if (slot < battle_layout::kMaxCars) {
        const uint32_t vis_car = eod_visual_car_slot_read(kVisualCarSlots + slot * 4u);
        if (vis_car && !(vis_car & 3u) && vis_car <= EE_RAM_SIZE - 0x654u) {
            const uint32_t vis_snap = ee_r32(vis_car + 0x3Cu);
            if (vis_snap && !(vis_snap & 3u) && vis_snap <= EE_RAM_SIZE - 0x200u) {
                float old_vis[12] = {};
                bool old_valid = true;
                for (int i = 0; i < 12; ++i) {
                    old_vis[i] = rf(vis_snap + static_cast<uint32_t>(i) * 4u);
                    if (!std::isfinite(old_vis[i])) old_valid = false;
                }
                const float old_r_len = std::hypot(old_vis[0], old_vis[1], old_vis[2]);
                if (old_valid && old_r_len > 0.5f && old_r_len < 1.5f) {
                    auto to_new_vec = [&](const float v[3], float out[3]) {
                        const float lx = v[0] * old_vis[0] + v[1] * old_vis[1] + v[2] * old_vis[2];
                        const float ly = v[0] * old_vis[3] + v[1] * old_vis[4] + v[2] * old_vis[5];
                        const float lz = v[0] * old_vis[6] + v[1] * old_vis[7] + v[2] * old_vis[8];
                        out[0] = lx * pose_4x3[0] + ly * pose_4x3[3] + lz * pose_4x3[6];
                        out[1] = lx * pose_4x3[1] + ly * pose_4x3[4] + lz * pose_4x3[7];
                        out[2] = lx * pose_4x3[2] + ly * pose_4x3[5] + lz * pose_4x3[8];
                    };
                    for (uint32_t wi = 0; wi < 4u; ++wi) {
                        if ((ee_r32(car + 0x1A00u + wi * 0x54u + 0x50u) & 0x80u) != 0u) continue;
                        const uint32_t wobj = ee_r32(vis_car + 0x5E8u + wi * 4u);
                        if (!wobj || (wobj & 3u) || wobj > EE_RAM_SIZE - 0x48u) continue;
                        float wm[12] = {};
                        bool wm_ok = true;
                        for (int k = 0; k < 12; ++k) {
                            wm[k] = rf(wobj + 0x14u + static_cast<uint32_t>(k) * 4u);
                            if (!std::isfinite(wm[k])) wm_ok = false;
                        }
                        if (!wm_ok) continue;
                        const float rel[3] = {wm[9] - old_vis[9], wm[10] - old_vis[10], wm[11] - old_vis[11]};
                        if (std::hypot(rel[0], rel[1], rel[2]) > 8.0f) continue;
                        float new_wm[12] = {};
                        to_new_vec(&wm[0], &new_wm[0]);
                        to_new_vec(&wm[3], &new_wm[3]);
                        to_new_vec(&wm[6], &new_wm[6]);
                        float new_rel[3] = {};
                        to_new_vec(rel, new_rel);
                        new_wm[9]  = pose_4x3[9]  + new_rel[0];
                        new_wm[10] = pose_4x3[10] + new_rel[1];
                        new_wm[11] = pose_4x3[11] + new_rel[2];
                        for (int k = 0; k < 12; ++k) wf(wobj + 0x14u + static_cast<uint32_t>(k) * 4u, new_wm[k]);
                    }
                }
                for (int i = 0; i < 12; ++i) wf(vis_snap + static_cast<uint32_t>(i) * 4u, pose_4x3[i]);
            }
            for (int i = 0; i < 3; ++i) wf(vis_car + 0x28u + static_cast<uint32_t>(i) * 4u, pose_4x3[9 + i]);
        }
    }
}

bool ee_launch_freeroam(const std::string &track, const std::string &car, int ai,
                        const std::vector<std::string> &ai_cars, const std::string &event) {
    if (!g_ram || track.empty()) return false;
    if (!session_catalog::ready()) session_catalog::refresh();
    SessionTransition tr{};
    tr.target = TransitionTarget::Solo;
    tr.offline.active = true;
    tr.offline.track = track;
    tr.offline.event = event.empty() ? "Battle" : event;
    tr.offline.humans = 1;
    tr.offline.ai_bots = std::clamp(ai, 0, static_cast<int>(battle_layout::kMaxCars) - 1);
    tr.offline.ai_cars = ai_cars;
    tr.offline.seat_cars[0] = car.empty() ? "Hurricane" : car;
    tr.offline.seat_paints[0] = 0;
    tr.offline.seat_vehicles[0] = 0;
    tr.offline.local_human_mask = 1u;
    if (unified_results::active()) unified_results::hide();
    if (overlay_menu_open()) overlay_toggle();
    session_request_transition(tr);
    return true;
}

bool ee_dent_car(uint32_t car, const float local_point[3], const float local_impulse[3], uint32_t surface) {
    if (!g_ram || !car || (car & 3u) || car > EE_RAM_SIZE - 0x1C34u || !local_point || !local_impulse) return false;
    if (ee_r32(car + 0x25Cu) == 0u || ee_r32(car + 0x4B4u) == 0u) return false;
    const uint32_t pt_addr = kBridgeScratch + 0xB0u;
    const uint32_t imp_addr = kBridgeScratch + 0xC0u;
    for (int i = 0; i < 3; ++i) {
        wf(pt_addr + static_cast<uint32_t>(i) * 4u, local_point[i]);
        wf(imp_addr + static_cast<uint32_t>(i) * 4u, local_impulse[i]);
    }
    const float saved_mult = rf(car + 0x4B0u);
    const bool restore_mult = (saved_mult <= 0.0f);
    if (restore_mult) wf(car + 0x4B0u, 1.0f);
    const EEState saved = g_ee;
    g_ee.r[4].ud[0] = car;
    g_ee.r[5].ud[0] = imp_addr;
    g_ee.r[6].ud[0] = pt_addr;
    g_ee.r[7].ud[0] = 0u;
    g_ee.r[8].sd[0] = -1;
    g_ee.r[9].ud[0] = surface;
    f_0018CA98();
    g_ee = saved;
    if (restore_mult) wf(car + 0x4B0u, saved_mult);
    return true;
}

void ee_set_car_parts(uint32_t car, uint16_t panels, uint8_t wheels, int side) {
    if (!g_ram || !car || (car & 3u) || car > EE_RAM_SIZE - 0x1C34u) return;
    netplay_damage::apply_parts(car, panels, wheels, side);
}

void ee_catalog_snapshot(std::vector<std::string> &tracks, std::vector<std::string> &vehicles) {
    tracks.clear();
    vehicles.clear();
    if (g_ram && !session_catalog::ready()) session_catalog::refresh();
    for (const auto &t : session_catalog::tracks()) tracks.push_back(t.name);
    vehicles = session_catalog::models();
}

void ee_reset_slot_hud(uint32_t slot) {
    if (!g_ram || slot >= mutator::kMaxSlots) return;
    const EEState saved = g_ee;
    g_ee.r[4].ud[0] = slot;
    f_00201848();
    g_ee = saved;
}

void ee_detach_trailer(uint32_t trailer) {
    if (!g_ram || !trailer || (trailer & 3u) || trailer > EE_RAM_SIZE - 0x1C34u) return;
    const EEState saved = g_ee;
    g_ee.r[4].ud[0] = trailer;
    f_002149E8();
    g_ee = saved;
}

bool ee_battle_respawn(uint32_t master, uint32_t slot) {
    if (!g_ram || !master || (master & 3u) || master > EE_RAM_SIZE - battle_layout::kMasterSize) return false;
    const EEState saved = g_ee;
    g_ee.r[4].ud[0] = master;
    g_ee.r[5].ud[0] = slot;
    f_001675C0();
    g_ee = saved;
    return true;
}

void ee_pause_sim() {
    if (!g_ram) return;
    const EEState saved = g_ee;
    f_00176710();
    g_ee = saved;
}

void ee_unpause_sim() {
    if (!g_ram) return;
    const EEState saved = g_ee;
    f_001766F8();
    g_ee = saved;
}

void ee_pause_audio() {
    if (!g_ram) return;
    const uint32_t aud = ee_r32(0x003D21B8u);
    if (!aud || (aud & 3u) || aud > EE_RAM_SIZE - 16u) return;
    const EEState saved = g_ee;
    f_002393B8();
    g_ee = saved;
}

void ee_resume_audio() {
    if (!g_ram) return;
    const uint32_t aud = ee_r32(0x003D21B8u);
    if (!aud || (aud & 3u) || aud > EE_RAM_SIZE - 16u) return;
    const EEState saved = g_ee;
    f_002393A8();
    g_ee = saved;
}

void host_play_sfx_cue(const char *sfx_name) {
    (void)sfx_name;
    platform_audio_feedback(true);
}

void host_show_hud_banner(const char *text, int duration_ms) {
    // Queue for main/UI thread instead of calling Win32 SetWindowTextA from the EE thread.
    mutator_hooks::queue_banner(text, duration_ms);
}

void host_offline_world_construct(uint32_t description) {
    if (!g_ram || !description || (description & 3u) || description > EE_RAM_SIZE - battle_layout::setup_off(0x9A8u)) return;
    // Arena custom modes (Tips, Infection, DestructionWare, Fiesta)
    // require the Battle event template (0x18000224) for open-field respawns, AI, and weapons.
    // Never apply them onto retail Races, Derbies, or Career events.
    if (ee_r32(description + battle_layout::setup_off(0x9A4u)) != 0x18000224u) {
        mutator::engine().clear_config();
        return;
    }
    mutator::GametypeConfig preset_cfg;
    bool have_cfg = false;
    const PendingOfflineMatch &pending = session_pending_offline();
    if (pending.active) {
        if (pending.has_custom_mutator && !pending.mutator_json.empty()) {
            std::string err;
            have_cfg = mutator::parse_gametype_json(pending.mutator_json, preset_cfg, err);
        } else if (pending.gametype_preset > 0) {
            have_cfg = mutator::build_preset(pending.gametype_preset, preset_cfg);
        }
    } else if (g_config.offline_gametype > 0) {
        const uint8_t preset_id = static_cast<uint8_t>(
            std::clamp(g_config.offline_gametype, 0, static_cast<int>(mutator::preset_count()) - 1));
        have_cfg = mutator::build_preset(preset_id, preset_cfg);
    }
    if (have_cfg) {
        mutator::engine().set_config(preset_cfg);
        mutator_hooks::suppress_weapons = !mutator::config_uses_weapons(preset_cfg);
        const uint32_t count = std::min<uint32_t>(ee_r32(description + battle_layout::setup_off(0x98Cu)), mutator::kMaxSlots);
        int local_slot = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (ee_r32(description + 0x2Cu + i * 0x78u) == 0x50u) {
                local_slot = static_cast<int>(i);
                break;
            }
        }
        static uint32_t offline_event_seq = 1000u;
        ++offline_event_seq;
        const uint32_t seed = static_cast<uint32_t>(platform_time_us()) ^ (offline_event_seq * 0x9E3779B9u);
        mutator::engine().on_world_bound(offline_event_seq, seed, true, local_slot);
    } else {
        mutator::engine().clear_config();
    }
}

void host_mutator_world_view() {
    if (!mutator_hooks::active) return;
    const auto cam = netplay::names::read_world_camera();
    std::lock_guard<std::mutex> lock(mutator_hooks::hud_mutex);
    auto &wc = mutator_hooks::world_camera;
    for (int i = 0; i < 3; ++i) {
        wc.position[i] = cam.position[i];
        for (int j = 0; j < 3; ++j) wc.axes[i][j] = cam.axes[i][j];
    }
    wc.horizontal_scale = cam.horizontal_scale;
    wc.vertical_scale = cam.vertical_scale;
    wc.width = cam.width;
    wc.height = cam.height;
    wc.valid = (cam.width > 0.0f && cam.height > 0.0f);
}

struct MutatorNativeBridgeInstaller {
    MutatorNativeBridgeInstaller() {
        mutator_hooks::on_world_view = host_mutator_world_view;
        mutator_hooks::on_offline_world_construct = host_offline_world_construct;
        mutator_hooks::ground_snap_y = ee_ground_snap_y;
        mutator_hooks::native_repair_car = ee_repair_car;
        mutator_hooks::native_set_car_pose = ee_set_car_pose;
        mutator_hooks::native_reset_slot_hud = ee_reset_slot_hud;
        mutator_hooks::native_detach_trailer = ee_detach_trailer;
        mutator_hooks::play_sfx_cue = host_play_sfx_cue;
        mutator_hooks::show_hud_banner = host_show_hud_banner;
    }
};

static MutatorNativeBridgeInstaller g_mutator_native_bridge{};

} // namespace

extern "C" void eod_live_link_bind_guest() {
    eod::live_link::GuestOps ops{};
    ops.repair_car = ee_repair_car;
    ops.set_car_pose = ee_set_car_pose;
    ops.reset_slot_hud = ee_reset_slot_hud;
    ops.battle_respawn = ee_battle_respawn;
    ops.ground_snap_y = ee_ground_snap_y;
    ops.pause_sim = ee_pause_sim;
    ops.unpause_sim = ee_unpause_sim;
    ops.pause_audio = ee_pause_audio;
    ops.resume_audio = ee_resume_audio;
    ops.set_live_ctrl = battle_driver_set_live_control;
    ops.get_live_ctrl = battle_driver_get_live_control;
    ops.set_free_cam_pose = eod_camera_set_free_pose;
    ops.launch_freeroam = ee_launch_freeroam;
    ops.dent_car = ee_dent_car;
    ops.set_car_parts = ee_set_car_parts;
    ops.catalog_snapshot = ee_catalog_snapshot;
    eod::live_link::set_guest_ops(ops);
}
