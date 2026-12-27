#!/usr/bin/env python3
"""Phase 1 PBR Vertical-Slice Audit Tool (Layer 2A).

Audits the 4 mandatory pre-generation research buckets across the Hero Car
(Hurricane #296 + Gladiator #13 + shared wheels/props) and Vertical-Slice
Tracks (Woodly = AFTON.TRK, Hastings = HASTINGS.TRK, plus Welch = WELCH.TRK
for Gate P04 roof occlusion verification):

  Bucket 1: Texture role, UV behavior (tile vs. atlas), alpha mode, and
            real-world texel density (meters_per_tile = sqrt(world_area/uv_area)).
  Bucket 2: Physical Material Bible classification (Filament / Frostbite
            calibrated metallic, roughness, clearcoat & sRGB luminance clamps)
            cross-referenced against runtime/render/material_table.inc.
  Bucket 3: Delighting & baked-shadow audit (flags textures with heavy baked
            shadows/highlights or out-of-clamp sRGB luminance).
  Bucket 4: Plume Classic shader conventions lock (OpenGL +Y normal handedness,
            ORM linear channel packing, single sRGB decode, Kaplanyan/Hill
            Specular AA + Toksvig mip lengthening, zero embossed decals).

Outputs tools/pbr_vertical_slice_manifest.json.
"""
import argparse
import collections
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import modding_backend as mb
import vehicle_export as ve
import world_export as we
import world_graf as wg
from texture_identity import texture_identity
from texture_preview import decode_preview

DEFAULT_DISC = Path("/Users/monty/Library/Application Support/TDEODRecomp/disc")
MATERIAL_TABLE_INC = ROOT / "runtime" / "render" / "material_table.inc"
DEFAULT_OUT = ROOT / "tools" / "pbr_vertical_slice_manifest.json"

# ============================================================================
# Bucket 2: Physical Material Bible (Filament / Frostbite Calibrated)
# Strictly locked to pbr_layer2a_spec.md Section 1 Bucket 2.
# ============================================================================
MATERIAL_BIBLE = {
    "car_paint": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.45, 0.72],
        "default_roughness": 0.58,
        "albedo_srgb_lum_clamp": [40, 235],
        "clearcoat_range": [0.00, 0.12],
        "default_clearcoat": 0.04,
        "micro_ao_min": 0.45,
        "allow_normal_from_albedo": False,
        "target_resolution": 2048,
    },
    "metal_chrome": {
        "metallic_range": [1.00, 1.00],
        "default_metallic": 1.00,
        "roughness_range": [0.18, 0.32],
        "default_roughness": 0.24,
        "albedo_srgb_lum_clamp": [175, 240],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.50,
        "allow_normal_from_albedo": False,
        "target_resolution": 1024,
    },
    "metal_rust": {
        "metallic_range": [0.00, 1.00],
        "default_metallic": 0.00,
        "roughness_range": [0.75, 0.92],
        "default_roughness": 0.84,
        "albedo_srgb_lum_clamp": [45, 170],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.40,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "rubber": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.78, 0.92],
        "default_roughness": 0.86,
        "albedo_srgb_lum_clamp": [34, 78],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.45,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "dirt": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.90, 0.97],
        "default_roughness": 0.93,
        "albedo_srgb_lum_clamp": [55, 185],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.45,
        "allow_normal_from_albedo": True,
        "target_resolution": 2048,
    },
    "grass": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.86, 0.96],
        "default_roughness": 0.91,
        "albedo_srgb_lum_clamp": [48, 175],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.45,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "asphalt": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.80, 0.92],
        "default_roughness": 0.86,
        "albedo_srgb_lum_clamp": [45, 175],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.45,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "hay": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.88, 0.97],
        "default_roughness": 0.93,
        "albedo_srgb_lum_clamp": [75, 205],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.45,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "concrete": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.82, 0.94],
        "default_roughness": 0.88,
        "albedo_srgb_lum_clamp": [55, 225],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.40,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "wood": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.82, 0.94],
        "default_roughness": 0.88,
        "albedo_srgb_lum_clamp": [55, 225],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.40,
        "allow_normal_from_albedo": True,
        "target_resolution": 1024,
    },
    "glass": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [0.08, 0.18],
        "default_roughness": 0.12,
        "albedo_srgb_lum_clamp": [30, 240],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 0.80,
        "allow_normal_from_albedo": False,
        "target_resolution": 512,
    },
    "excluded_ui_sky_emissive": {
        "metallic_range": [0.00, 0.00],
        "default_metallic": 0.00,
        "roughness_range": [1.00, 1.00],
        "default_roughness": 1.00,
        "albedo_srgb_lum_clamp": [0, 255],
        "clearcoat_range": [0.00, 0.00],
        "default_clearcoat": 0.00,
        "micro_ao_min": 1.00,
        "allow_normal_from_albedo": False,
        "target_resolution": 0,
    },
}

PLUME_CONVENTIONS = {
    "normal_handedness": "opengl_plus_y",
    "normal_axes": {"+X": "right", "+Y": "up", "+Z": "out"},
    "orm_packing": {
        "format": "R8G8B8A8_UNORM_LINEAR",
        "R": "micro_ao (0.35..1.0, never crushed black)",
        "G": "roughness (clamped to Material Bible band)",
        "B": "metallic (binary 0.0 or 1.0, dusty transition only)",
        "A": "clearcoat_or_wear (0.0 for matte, 0.35..0.65 for intact car_paint)",
    },
    "color_space": {
        "albedo": "sRGB_single_linearize_in_composite",
        "normal": "strictly_linear_non_color",
        "orm": "strictly_linear_non_color",
        "hud_bypass": "bit_exact_0.00000_drift",
    },
    "specular_aa": {
        "shader": "kaplanyan_hill_ddx_ddy_normal_variance",
        "mip_generation": "toksvig_roughness_lengthening",
    },
    "zero_embossed_decals_classes": ["car_paint", "sign_decal", "ui", "excluded_ui_sky_emissive"],
    "resolution_ladder": {
        "hero_car_and_main_track_dirt": 2048,
        "secondary_props_barriers_tires_hay": 1024,
        "distant_minor_assets": 512,
    },
}

EXCLUDED_TABLE_SURFACES = {
    "ui", "sky", "backdrop", "emissive_light", "fake_shadow", "fx",
    "vfx_fire", "vfx_smoke", "vfx_spark", "water", "crowd_sprite",
    "foliage_cutout",
}


def load_material_table(path: Path):
    """Parse runtime/render/material_table.inc into lookup dicts matching native_renderer.cpp."""
    by_exact = {}
    by_ik = collections.defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("/") or line.startswith("static") or line.startswith(")TSV"):
                continue
            parts = line.split("\t")
            if len(parts) < 13:
                continue
            rec = {
                "id": parts[0],
                "indexKey": parts[1],
                "paletteKey": parts[2],
                "w": int(parts[3]),
                "h": int(parts[4]),
                "surface": parts[5],
                "metalness": float(parts[6]),
                "roughness": float(parts[7]),
                "detail": parts[8],
                "emissive": parts[9] == "1",
                "alpha": parts[10],
                "confidence": float(parts[11]),
                "needs_human": parts[12] == "1",
            }
            if rec["indexKey"] != "-":
                by_exact[(rec["indexKey"], rec["paletteKey"], rec["w"], rec["h"])] = rec
                by_ik[rec["indexKey"]].append(rec)
    return by_exact, by_ik


def lookup_material(by_exact, by_ik, ident):
    if not ident:
        return None
    ik = ident["indexKey"]
    pk = ident["paletteKey"]
    w = ident["width"]
    h = ident["height"]
    exact = by_exact.get((ik, pk, w, h))
    if exact:
        return exact
    for rec in by_ik.get(ik, []):
        if rec["w"] == w and rec["h"] == h:
            return rec
    return None


def classify_material_bible(tex_name: str, mat_rec, scope: str, rgb_stats: dict, alpha_mode: str = "opaque"):
    """Map material_table.inc surface + filename + RGB stats into strict Material Bible class."""
    low = tex_name.lower()
    table_surf = mat_rec["surface"] if mat_rec else ""
    is_sign_decal = (table_surf == "sign_decal") or any(
        k in low for k in ("sign", "logo", "billb", "banner", "spons", "flag", "score", "poster")
    )

    # 1. Excluded surfaces (UI, sky, emissive, fake shadows, water, fx, foliage_cutout, fire cards, placeholders)
    if table_surf in EXCLUDED_TABLE_SURFACES:
        return "excluded_ui_sky_emissive", is_sign_decal, f"material_table:{table_surf}"
    if any(k in low for k in (
        "shad", "-sh", "_sh", "sky", "cloud", "horizon", "ho-", "flare", "glow",
        "glare", "lensf", "light.tex", "light2.tex", "lt-1", "redlight",
        "lcone", "lightcone", "beam", "spark", "smoke", "fire", "flame", "flam",
        "sween", "clear.tex", "clear.tm0", "empty", "grey.tex", "grey.tm0",
        "invisible", "ugly_x", "badtex",
    )) or ("water" in low and "waterb" not in low) or ("h2o" in low and "h2o-" not in low):
        return "excluded_ui_sky_emissive", is_sign_decal, "filename:excluded"
    if alpha_mode == "cutout" and any(k in low for k in ("tree", "bush", "leaf", "shrub", "foliag")):
        return "excluded_ui_sky_emissive", is_sign_decal, "filename:foliage_cutout"

    # 2. Car paint, liveries & painted racing helmets (never matte concrete!)
    if any(k in low for k in ("helmet", "drvr_hlm", "_hlm")):
        return "car_paint", True, f"helmet:{table_surf or 'name'}"
    if scope == "car_livery" or table_surf == "car_paint" or re.fullmatch(r"\d+[a-z]?\.tm0", low):
        return "car_paint", True, f"car_livery:{table_surf or 'tm0'}"

    # 3. Glass
    if table_surf == "glass" or any(k in low for k in ("glass", "windsh", "window", "cockpit2")):
        return "glass", False, f"glass:{table_surf or 'name'}"

    # 4. Rubber / Tires (check BEFORE hay so w_hay-ti.tex classifies as rubber, not hay!)
    if table_surf == "rubber" or any(k in low for k in ("tire", "tyre", "tread", "rubber", "ti-1", "w_tire", "hay-ti")):
        return "rubber", False, f"rubber:{table_surf or 'name'}"

    # 5. Hay bales (check BEFORE grass/dirt!)
    if any(k in low for k in ("bale", "hay", "straw")):
        return "hay", False, f"hay:{table_surf or 'name'}"

    # 6. Chrome vs Rust/Bare Metal
    if table_surf == "chrome" or any(k in low for k in ("chrome", "bumper", "exhaust", "rim")):
        if rgb_stats["mean_lum"] >= 145:
            return "metal_chrome", False, f"chrome:{table_surf or 'name'}"
        return "metal_rust", False, f"metal_dark_chrome_fallback:{table_surf or 'name'}"
    if table_surf == "metal_bare":
        if mat_rec and mat_rec["metalness"] >= 0.75 and mat_rec["roughness"] <= 0.40 and rgb_stats["mean_lum"] >= 150:
            return "metal_chrome", False, "material_table:metal_bare_bright"
        return "metal_rust", False, "material_table:metal_bare_weathered"
    if table_surf in ("metal_rusty", "metal_painted") or any(k in low for k in ("rust", "metal", "steel", "tin", "corrug", "fence", "chain", "bleach", "pole", "guard", "rail", "dash")):
        return "metal_rust", is_sign_decal, f"metal:{table_surf or 'name'}"

    # 7. Grass (check BEFORE dirt!)
    if table_surf in ("grass", "grass_ground") or any(
        k in low for k in ("an-grs", "grass", "infield", "turf")
    ):
        return "grass", False, f"grass:{table_surf or 'name'}"

    # 7b. Asphalt / Highway / Tar
    if table_surf == "asphalt" or any(k in low for k in ("highway", "asph", "tar2")):
        return "asphalt", False, f"asphalt:{table_surf or 'name'}"

    # 7c. Dirt / Track Soil / Mud / Gravel / Speedway Roads
    if table_surf in ("dirt", "mud", "gravel", "sand") or any(
        k in low for k in ("dirt", "mud", "grnd", "ground", "track", "soil", "sand", "gravel", "berm", "fig-8",
                           "an-road", "tx-croad", "ko-drt", "dd-road", "dd-path", "trkwear", "rd-1", "rd-4", "rd-5", "rd-side", "road-o", "ramp-in", "mound", "hills", "side")
    ):
        return "dirt", False, f"dirt:{table_surf or 'name'}"

    # 8. Wood / Timber (exclude foliage_cutout trees/bushes so planks are never applied to foliage!)
    if table_surf in ("wood", "bark") or any(
        k in low for k in ("wood", "barn", "plank", "board", "post", "bridge", "roof", "shingl", "siding")
    ):
        return "wood", is_sign_decal, f"wood:{table_surf or 'name'}"

    # 9. Concrete / Masonry / Asphalt / Barriers / Signs
    if table_surf in ("concrete", "brick", "rock", "asphalt", "sign_decal", "fabric", "plastic", "car_interior", "mixed_atlas"):
        return "concrete", is_sign_decal, f"concrete:{table_surf}"

    # Fallback by scope
    if scope == "car_part":
        return "metal_rust", False, "fallback:car_part"
    return "concrete", is_sign_decal, f"fallback:{table_surf or 'unknown'}"


def analyze_pixels(width: int, height: int, rgba: bytes, bible_cls: str):
    """Compute Bucket 1 alpha classification & Bucket 3 delighting / baked-shadow metrics."""
    n = width * height
    if n <= 0:
        return {}, {}

    lums = []
    alphas = []
    zero_alpha = 0
    partial_alpha = 0
    dark_cnt = 0
    bright_cnt = 0
    lum_grid = [0.0] * n

    for idx in range(n):
        off = idx * 4
        r = rgba[off]
        g = rgba[off + 1]
        b = rgba[off + 2]
        a = rgba[off + 3]
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        lum_grid[idx] = lum
        lums.append(lum)
        alphas.append(a)
        if a == 0:
            zero_alpha += 1
        elif a < 245:
            partial_alpha += 1
        if lum < 38.0:
            dark_cnt += 1
        if lum > 220.0:
            bright_cnt += 1

    zero_frac = zero_alpha / n
    partial_frac = partial_alpha / n
    a_min = min(alphas)
    a_max = max(alphas)
    if zero_frac >= 0.01 and partial_frac < 0.15:
        alpha_mode = "cutout"
    elif partial_frac >= 0.02 or (a_min < 240 and zero_frac < 0.01):
        alpha_mode = "translucent"
    else:
        alpha_mode = "opaque"

    lums_sorted = sorted(lums)
    p05 = lums_sorted[max(0, int(0.05 * (n - 1)))]
    p50 = lums_sorted[n // 2]
    p95 = lums_sorted[min(n - 1, int(0.95 * (n - 1)))]
    mean_lum = sum(lums) / n
    var = sum((x - mean_lum) ** 2 for x in lums) / n
    std_lum = math.sqrt(var)

    # Measure low-frequency 4x4 block luminance contrast (detects baked directional shadows/gradients!)
    bx = min(4, width)
    by = min(4, height)
    block_means = []
    for gy in range(by):
        y0 = (gy * height) // by
        y1 = ((gy + 1) * height) // by
        for gx in range(bx):
            x0 = (gx * width) // bx
            x1 = ((gx + 1) * width) // bx
            s = 0.0
            c = 0
            for y in range(y0, y1):
                row = y * width
                for x in range(x0, x1):
                    s += lum_grid[row + x]
                    c += 1
            if c:
                block_means.append(s / c)
    lowfreq_contrast = (max(block_means) - min(block_means)) if len(block_means) >= 2 else 0.0

    # Measure tiling border seam delta (L1 luminance mismatch across left/right and top/bottom edges)
    lr_diff = 0.0
    for y in range(height):
        lr_diff += abs(lum_grid[y * width] - lum_grid[y * width + (width - 1)])
    lr_diff /= max(1, height)
    tb_diff = 0.0
    for x in range(width):
        tb_diff += abs(lum_grid[x] - lum_grid[(height - 1) * width + x])
    tb_diff /= max(1, width)
    seam_delta = max(lr_diff, tb_diff)

    clamp_lo, clamp_hi = MATERIAL_BIBLE[bible_cls]["albedo_srgb_lum_clamp"]
    reasons = []
    if bible_cls != "excluded_ui_sky_emissive":
        if dark_cnt / n >= 0.08 and p05 < max(28.0, clamp_lo - 6):
            reasons.append("crushed_baked_shadow_pixels")
        if lowfreq_contrast >= 48.0 and bible_cls not in ("car_paint",):
            reasons.append("high_lowfreq_baked_shading")
        if p95 > clamp_hi + 8 or p05 < clamp_lo - 8:
            reasons.append("out_of_material_bible_albedo_clamp")
        if bright_cnt / n >= 0.08 and bible_cls in ("dirt", "hay", "rubber", "metal_rust"):
            reasons.append("baked_specular_highlights")

    alpha_info = {
        "alpha_mode": alpha_mode,
        "alpha_min": a_min,
        "alpha_max": a_max,
        "zero_alpha_frac": round(zero_frac, 4),
        "partial_alpha_frac": round(partial_frac, 4),
    }
    delight_info = {
        "mean_lum": round(mean_lum, 2),
        "p05_lum": round(p05, 2),
        "p50_lum": round(p50, 2),
        "p95_lum": round(p95, 2),
        "std_lum": round(std_lum, 2),
        "dark_texel_frac": round(dark_cnt / n, 4),
        "bright_texel_frac": round(bright_cnt / n, 4),
        "lowfreq_contrast": round(lowfreq_contrast, 2),
        "border_seam_delta": round(seam_delta, 2),
        "needs_delighting": len(reasons) > 0,
        "delighting_reasons": reasons,
    }
    return alpha_info, delight_info


def tri_area_3d(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def tri_area_2d(a, b, c):
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def accumulate_uv_stats(stats_map, key, verts, tris):
    st = stats_map.setdefault(key, {
        "u_min": 1e9, "u_max": -1e9, "v_min": 1e9, "v_max": -1e9,
        "tri_count": 0, "mpt_samples": [],
    })
    for a, b, c in tris:
        va, vb, vc = verts[a], verts[b], verts[c]
        ua, ub, uc = va["uv"], vb["uv"], vc["uv"]
        for u, v in (ua, ub, uc):
            if u < st["u_min"]: st["u_min"] = u
            if u > st["u_max"]: st["u_max"] = u
            if v < st["v_min"]: st["v_min"] = v
            if v > st["v_max"]: st["v_max"] = v
        st["tri_count"] += 1
        wa = tri_area_3d(va["p"], vb["p"], vc["p"])
        ta = tri_area_2d(ua, ub, uc)
        if wa > 1e-6 and ta > 1e-8:
            mpt = math.sqrt(wa / ta)
            if 0.01 <= mpt <= 200.0:
                st["mpt_samples"].append(mpt)


def finalize_uv_stats(st):
    if not st or st["tri_count"] == 0:
        return {
            "uv_mode": "atlas",
            "tri_count": 0,
            "uv_bounds": [0.0, 0.0, 1.0, 1.0],
            "meters_per_tile": None,
            "meters_per_tile_p25": None,
            "meters_per_tile_p75": None,
        }
    u0, u1, v0, v1 = st["u_min"], st["u_max"], st["v_min"], st["v_max"]
    uv_mode = "tile" if (u0 < -0.02 or u1 > 1.02 or v0 < -0.02 or v1 > 1.02) else "atlas"
    samples = sorted(st["mpt_samples"])
    if samples:
        med = statistics.median(samples)
        p25 = samples[len(samples) // 4]
        p75 = samples[(3 * len(samples)) // 4]
    else:
        med = p25 = p75 = None
    return {
        "uv_mode": uv_mode,
        "tri_count": st["tri_count"],
        "uv_bounds": [round(u0, 3), round(v0, 3), round(u1, 3), round(v1, 3)],
        "meters_per_tile": round(med, 3) if med is not None else None,
        "meters_per_tile_p25": round(p25, 3) if p25 is not None else None,
        "meters_per_tile_p75": round(p75, 3) if p75 is not None else None,
    }


def audit_track(disc: Path, track_rel: str, track_label: str, by_exact, by_ik):
    track = we.load_track(disc, track_rel)
    graf = track["graf"]
    scene = wg.parse_graf(graf)
    uv_stats = {}
    tex_cache = {}
    tex_bytes_map = {}
    model_cache = {}

    for leaf in scene["leaves"]:
        moff = leaf.get("model_offset")
        if not moff:
            continue
        if moff not in model_cache:
            mdl = wg.parse_model(graf, moff)
            parts = wg.decode_model(graf, mdl)
            model_cache[moff] = (mdl, parts)
        mdl, parts = model_cache[moff]
        kind = we.classify(leaf, parts)
        if kind in ("empty", "sky", "dyno-unspawned"):
            continue
        if not we.leaf_selected(leaf, 0):
            continue
        if kind == "billboard":
            parts = we.rebuild_billboard(graf, mdl)
        M = we.native_rows_to_matrix(leaf["dyno"]["matrix"]) if kind == "dyno" else we.IDENTITY
        for pt in parts:
            tname = pt["texture"]
            if not tname or tname.lower() in ("-", ".tex"):
                continue
            key = tname.lower()
            if M is we.IDENTITY:
                accumulate_uv_stats(uv_stats, key, pt["verts"], pt["tris"])
            else:
                xformed = [{"p": we.apply(M, v["p"]), "uv": v["uv"]} for v in pt["verts"]]
                accumulate_uv_stats(uv_stats, key, xformed, pt["tris"])
            if key not in tex_bytes_map:
                aid, raw = we.resolve_texture(track, tname, tex_cache)
                tex_bytes_map[key] = (tname, aid, raw)

    entries = []
    trk_entries_by_low = {e["name"].lower(): e["name"] for e in track["entries"]}
    shared_dir_cache = {}
    seen_assets = set()

    def build_track_entry(tname, aid, raw, uv_key, fallback_mat_rec=None):
        if not raw or not aid or aid in seen_assets:
            return None
        seen_assets.add(aid)
        try:
            w, h, rgba, meta = decode_preview(raw)
        except Exception:
            return None
        ident = None
        try:
            ident = texture_identity(raw)
        except Exception:
            pass
        mat_rec = lookup_material(by_exact, by_ik, ident) or fallback_mat_rec
        # Preliminary lum/alpha stats for chrome vs rust & foliage_cutout disambiguation
        prelim_alpha, prelim_delight = analyze_pixels(w, h, rgba, "concrete")
        bible_cls, is_sign_decal, cls_reason = classify_material_bible(
            tname, mat_rec, "track", prelim_delight, alpha_mode=prelim_alpha.get("alpha_mode", "opaque")
        )
        alpha_info, delight_info = analyze_pixels(w, h, rgba, bible_cls)
        uv_info = finalize_uv_stats(uv_stats.get(uv_key))
        bible = MATERIAL_BIBLE[bible_cls]
        allow_nrm_alb = bible["allow_normal_from_albedo"] and (not is_sign_decal)
        # Resolution ladder: main track dirt gets 2048, secondary props/hay/tires/barriers 1024, distant/small 512
        target_res = bible["target_resolution"]
        if bible_cls == "dirt" and uv_info["tri_count"] < 20:
            target_res = 1024
        elif bible_cls in ("concrete", "wood", "metal_rust") and uv_info["tri_count"] < 12:
            target_res = 512

        return ({
            "source_group": track_label,
            "texture_name": tname,
            "asset_id": aid,
            "identity": ident,
            "native_size": [w, h],
            "material_table_match": mat_rec["id"] if mat_rec else None,
            "material_table_surface": mat_rec["surface"] if mat_rec else None,
            "bucket1_uv": uv_info,
            "bucket1_alpha": alpha_info,
            "bucket2_material_bible": {
                "class": bible_cls,
                "classification_reason": cls_reason,
                "is_sign_or_decal": is_sign_decal,
                "metallic_range": bible["metallic_range"],
                "roughness_range": bible["roughness_range"],
                "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                "clearcoat_range": bible["clearcoat_range"],
                "allow_normal_from_albedo": allow_nrm_alb,
                "target_resolution": target_res,
            },
            "bucket3_delighting": delight_info,
        }, mat_rec)

    for key, (tname, aid, raw) in sorted(tex_bytes_map.items()):
        if not raw or not aid:
            continue
        res = build_track_entry(tname, aid, raw, key)
        if not res:
            continue
        ent, base_mat_rec = res
        entries.append(ent)
        # Unlock high-res .tm0 sibling in the same .TRK (or shared .RES) archive so Detail=Maximum hits BC7!
        rel_arch, member_name = aid.split("#", 1)
        stem, ext = os.path.splitext(member_name)
        if ext.lower() != ".tm0":
            tm0_low = (stem + ".tm0").lower()
            if rel_arch == track["rel"] and tm0_low in trk_entries_by_low:
                tm0_name = trk_entries_by_low[tm0_low]
                try:
                    tm0_raw, _ = mb.payload(track["path"], tm0_name, track["entries"], False)
                except Exception:
                    tm0_raw = None
                if tm0_raw:
                    tm0_res = build_track_entry(
                        tm0_name, f"{track['rel']}#{tm0_name}", tm0_raw, key, fallback_mat_rec=base_mat_rec
                    )
                    if tm0_res:
                        entries.append(tm0_res[0])
            elif rel_arch != track["rel"]:
                arch_path = disc / rel_arch
                if arch_path.is_file():
                    if rel_arch not in shared_dir_cache:
                        s_ents = mb.directory(arch_path)
                        shared_dir_cache[rel_arch] = (s_ents, {e["name"].lower(): e["name"] for e in s_ents})
                    s_ents, s_by_low = shared_dir_cache[rel_arch]
                    if tm0_low in s_by_low:
                        tm0_name = s_by_low[tm0_low]
                        try:
                            tm0_raw, _ = mb.payload(arch_path, tm0_name, s_ents, False)
                        except Exception:
                            tm0_raw = None
                        if tm0_raw:
                            tm0_res = build_track_entry(
                                tm0_name, f"{rel_arch}#{tm0_name}", tm0_raw, key, fallback_mat_rec=base_mat_rec
                            )
                            if tm0_res:
                                entries.append(tm0_res[0])
    return entries


def audit_hero_car(disc: Path, car_file: str, label: str, extra_ct_numbers, by_exact, by_ik):
    car_path = disc / "DATA" / "CAR" / car_file
    entries_dir = mb.directory(car_path)
    paint = mb.vehicle_paint(disc, car_path, include_embedded=True)
    raw_mod, _ = mb.payload(car_path, "Low0.mod", entries_dir, False)
    mdl = ve.decode_model(raw_mod)

    uv_stats = {}
    part_textures = {}
    for pt in mdl["parts"]:
        tname = pt["texture"]
        if not tname or tname.lower() in ("-", ".tex"):
            continue
        accumulate_uv_stats(uv_stats, tname.lower(), pt["verts"], pt["tris"])
        part_textures[tname.lower()] = tname

    results = []
    shared_archives = [disc / "DATA" / "RES" / f for f in ("HOBBYSET.RES", "RACE.RES", "PART.RES", "COMMON.RES", "GENESIS.RES")]

    def resolve_car_tex(name, override_paint=None):
        cands = [(car_path, f"DATA/CAR/{car_file}")]
        p_use = override_paint if override_paint is not None else paint
        if p_use and name.lower() in ("dpanel.tex", "panel.tex", "body.tex"):
            cands.insert(0, (Path(p_use["archive"]), "DATA/RES/CT.RES"))
        cands += [(a, f"DATA/RES/{a.name}") for a in shared_archives]
        stem = os.path.splitext(name)[0]
        for path, rel in cands:
            if not path.is_file():
                continue
            d = mb.directory(path)
            names = [p_use["asset"]] if (p_use and path == Path(p_use["archive"])) else [name, stem + ".tm0"]
            match = next((e for cand in names for e in d if e["name"].lower() == cand.lower()), None)
            if match:
                raw, _ = mb.payload(path, match["name"], d, False)
                return f"{rel}#{match['name']}", match["name"], raw
        return None, name, None

    # 1. Inspect car parts + default livery
    for key, tname in sorted(part_textures.items()):
        aid, resolved_name, raw = resolve_car_tex(tname)
        if not raw:
            continue
        w, h, rgba, _ = decode_preview(raw)
        ident = None
        try:
            ident = texture_identity(raw)
        except Exception:
            pass
        mat_rec = lookup_material(by_exact, by_ik, ident)
        scope = "car_livery" if key in ("dpanel.tex", "panel.tex", "body.tex") else "car_part"
        prelim_alpha, prelim_delight = analyze_pixels(w, h, rgba, "concrete")
        bible_cls, is_sign_decal, cls_reason = classify_material_bible(
            resolved_name, mat_rec, scope, prelim_delight, alpha_mode=prelim_alpha.get("alpha_mode", "opaque")
        )
        alpha_info, delight_info = analyze_pixels(w, h, rgba, bible_cls)
        uv_info = finalize_uv_stats(uv_stats.get(key))
        # Car body liveries are strictly UV atlas (0..1 decals/numbers!)
        if scope == "car_livery":
            uv_info["uv_mode"] = "atlas"
        bible = MATERIAL_BIBLE[bible_cls]
        results.append({
            "source_group": label,
            "texture_name": f"{tname}->{resolved_name}" if resolved_name.lower() != tname.lower() else resolved_name,
            "asset_id": aid,
            "identity": ident,
            "native_size": [w, h],
            "material_table_match": mat_rec["id"] if mat_rec else None,
            "material_table_surface": mat_rec["surface"] if mat_rec else None,
            "bucket1_uv": uv_info,
            "bucket1_alpha": alpha_info,
            "bucket2_material_bible": {
                "class": bible_cls,
                "classification_reason": cls_reason,
                "is_sign_or_decal": is_sign_decal,
                "metallic_range": bible["metallic_range"],
                "roughness_range": bible["roughness_range"],
                "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                "clearcoat_range": bible["clearcoat_range"],
                "allow_normal_from_albedo": bible["allow_normal_from_albedo"] and (not is_sign_decal),
                "target_resolution": bible["target_resolution"],
            },
            "bucket3_delighting": delight_info,
        })

    # 2. Extra CT.RES liveries (e.g. player default #13, #79a, #296)
    ct_path = disc / "DATA" / "RES" / "CT.RES"
    ct_dir = mb.directory(ct_path)
    seen_ct = {r["asset_id"] for r in results}
    dpanel_uv = finalize_uv_stats(uv_stats.get("dpanel.tex"))
    dpanel_uv["uv_mode"] = "atlas"
    for num in extra_ct_numbers:
        matches = [e for e in ct_dir if e["name"].lower() in (f"{num}.tm0", f"{num}.tex")]
        for match in matches:
            aid = f"DATA/RES/CT.RES#{match['name']}"
            if aid in seen_ct:
                continue
            seen_ct.add(aid)
            raw, _ = mb.payload(ct_path, match["name"], ct_dir, False)
            w, h, rgba, _ = decode_preview(raw)
            ident = texture_identity(raw)
            mat_rec = lookup_material(by_exact, by_ik, ident)
            alpha_info, delight_info = analyze_pixels(w, h, rgba, "car_paint")
            bible = MATERIAL_BIBLE["car_paint"]
            results.append({
                "source_group": f"{label}_livery_{num}",
                "texture_name": match["name"],
                "asset_id": aid,
                "identity": ident,
                "native_size": [w, h],
                "material_table_match": mat_rec["id"] if mat_rec else None,
                "material_table_surface": mat_rec["surface"] if mat_rec else None,
                "bucket1_uv": dpanel_uv,
                "bucket1_alpha": alpha_info,
                "bucket2_material_bible": {
                    "class": "car_paint",
                    "classification_reason": f"car_livery_ct:{num}",
                    "is_sign_or_decal": True,
                    "metallic_range": bible["metallic_range"],
                    "roughness_range": bible["roughness_range"],
                    "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                    "clearcoat_range": bible["clearcoat_range"],
                    "allow_normal_from_albedo": False,
                    "target_resolution": 2048,
                },
                "bucket3_delighting": delight_info,
            })

    return results


def audit_wheels(disc: Path, by_exact, by_ik):
    race_path = disc / "DATA" / "RES" / "RACE.RES"
    rent = mb.directory(race_path)
    uv_stats = {}
    wheel_tex_names = set()
    for mod_name in ("w_smtire.mod", "W_tire.mod"):
        m = next((e for e in rent if e["name"].lower() == mod_name.lower()), None)
        if not m:
            continue
        raw, _ = mb.payload(race_path, m["name"], rent, False)
        mdl = ve.decode_model(raw)
        for pt in mdl["parts"]:
            tn = pt["texture"]
            if tn and tn.lower() not in ("-", ".tex"):
                accumulate_uv_stats(uv_stats, tn.lower(), pt["verts"], pt["tris"])
                wheel_tex_names.add(tn)
    # Also include common tire textures from RACE.RES / HOBBYSET.RES
    for extra in ("Tire.tex", "Tread.tex", "MusTire.tex", "ComTire.tex", "BusTire.tex"):
        wheel_tex_names.add(extra)

    results = []
    shared = [race_path, disc / "DATA" / "RES" / "HOBBYSET.RES", disc / "DATA" / "RES" / "PART.RES", disc / "DATA" / "RES" / "COMMON.RES"]
    for tname in sorted(wheel_tex_names):
        raw = None
        aid = None
        for arch in shared:
            if not arch.is_file():
                continue
            d = mb.directory(arch)
            m = next((e for e in d if e["name"].lower() == tname.lower()), None)
            if m:
                raw, _ = mb.payload(arch, m["name"], d, False)
                aid = f"DATA/RES/{arch.name}#{m['name']}"
                break
        if not raw:
            continue
        w, h, rgba, _ = decode_preview(raw)
        ident = None
        try:
            ident = texture_identity(raw)
        except Exception:
            pass
        mat_rec = lookup_material(by_exact, by_ik, ident)
        alpha_info, delight_info = analyze_pixels(w, h, rgba, "rubber")
        uv_info = finalize_uv_stats(uv_stats.get(tname.lower()))
        bible = MATERIAL_BIBLE["rubber"]
        results.append({
            "source_group": "shared_wheels",
            "texture_name": tname,
            "asset_id": aid,
            "identity": ident,
            "native_size": [w, h],
            "material_table_match": mat_rec["id"] if mat_rec else None,
            "material_table_surface": mat_rec["surface"] if mat_rec else None,
            "bucket1_uv": uv_info,
            "bucket1_alpha": alpha_info,
            "bucket2_material_bible": {
                "class": "rubber",
                "classification_reason": "wheel_tire_rubber",
                "is_sign_or_decal": False,
                "metallic_range": bible["metallic_range"],
                "roughness_range": bible["roughness_range"],
                "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                "clearcoat_range": bible["clearcoat_range"],
                "allow_normal_from_albedo": True,
                "target_resolution": 1024,
            },
            "bucket3_delighting": delight_info,
        })
    return results


def audit_race_props(disc: Path, by_exact, by_ik):
    """Audit shared dynamic race props in RACE.RES: hay bales, tire stacks, barrels, cones."""
    race_path = disc / "DATA" / "RES" / "RACE.RES"
    rent = mb.directory(race_path)
    uv_stats = {}
    prop_models = ("W_haybl.mod", "W_haybl2.mod", "W_haybl3.mod", "W_haybl4.mod", "hay-wag.mod", "ew_barrel.mod", "W_Cone.mod", "cone.mod")
    prop_tex_names = {
        "bale01.tex", "bale01.tm0", "bale02.tex", "W_haytx.tex", "W_haytx.tm0",
        "w_haywag.tex", "w_haywag.tm0", "w_hay-ti.tex", "ew_barrel.tex", "W_Cone2.tex",
        "BlurTire.tex", "BlurTire.tm0", "Tire.tm0", "MusTire.tm0", "ComTire.tm0",
    }
    for mod_name in prop_models:
        m = next((e for e in rent if e["name"].lower() == mod_name.lower()), None)
        if not m:
            continue
        raw, _ = mb.payload(race_path, m["name"], rent, False)
        mdl = ve.decode_model(raw)
        for pt in mdl["parts"]:
            tn = pt["texture"]
            if tn and tn.lower() not in ("-", ".tex"):
                accumulate_uv_stats(uv_stats, tn.lower(), pt["verts"], pt["tris"])
                prop_tex_names.add(tn)

    results = []
    for tname in sorted(prop_tex_names):
        m = next((e for e in rent if e["name"].lower() == tname.lower()), None)
        if not m:
            continue
        raw, _ = mb.payload(race_path, m["name"], rent, False)
        try:
            w, h, rgba, _ = decode_preview(raw)
        except Exception:
            continue
        ident = None
        try:
            ident = texture_identity(raw)
        except Exception:
            pass
        mat_rec = lookup_material(by_exact, by_ik, ident)
        prelim_alpha, prelim_delight = analyze_pixels(w, h, rgba, "concrete")
        bible_cls, is_sign_decal, cls_reason = classify_material_bible(
            m["name"], mat_rec, "race_prop", prelim_delight, alpha_mode=prelim_alpha.get("alpha_mode", "opaque")
        )
        alpha_info, delight_info = analyze_pixels(w, h, rgba, bible_cls)
        uv_key = tname.lower().replace(".tm0", ".tex")
        uv_info = finalize_uv_stats(uv_stats.get(tname.lower()) or uv_stats.get(uv_key))
        bible = MATERIAL_BIBLE[bible_cls]
        results.append({
            "source_group": "shared_race_props",
            "texture_name": m["name"],
            "asset_id": f"DATA/RES/RACE.RES#{m['name']}",
            "identity": ident,
            "native_size": [w, h],
            "material_table_match": mat_rec["id"] if mat_rec else None,
            "material_table_surface": mat_rec["surface"] if mat_rec else None,
            "bucket1_uv": uv_info,
            "bucket1_alpha": alpha_info,
            "bucket2_material_bible": {
                "class": bible_cls,
                "classification_reason": cls_reason,
                "is_sign_or_decal": is_sign_decal,
                "metallic_range": bible["metallic_range"],
                "roughness_range": bible["roughness_range"],
                "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                "clearcoat_range": bible["clearcoat_range"],
                "allow_normal_from_albedo": bible["allow_normal_from_albedo"] and (not is_sign_decal),
                "target_resolution": bible["target_resolution"],
            },
            "bucket3_delighting": delight_info,
        })
    return results


def audit_shared_vehicle_parts(disc: Path, by_exact, by_ik):
    """Audit shared vehicle interiors, chassis, engine blocks, steering & driver helmet."""
    targets = [
        ("DATA/RES/HOBBYSET.RES", "all_intr.tex", "metal_rust", True),
        ("DATA/RES/HOBBYSET.RES", "C_Detail.tex", "metal_rust", True),
        ("DATA/RES/HOBBYSET.RES", "Chassis.tex",  "metal_rust", False),
        ("DATA/RES/HOBBYSET.RES", "Engine.tex",   "metal_rust", True),
        ("DATA/RES/PART.RES",     "steer1.tex",   "rubber",     True),
        ("DATA/RES/RACE.RES",     "Drvr_hlm.tex", "car_paint",  True),
        ("DATA/RES/RACE.RES",     "Helmet1.tex",  "car_paint",  True),
        ("DATA/CAR/BUS.CAR",      "BIntr.tex",    "metal_rust", True),
        ("DATA/TRACKS/AFTON.TRK", "obswall.tex",  "concrete",   False),
    ]
    results = []
    for rel_arch, fname, forced_cls, is_decal in targets:
        arch = disc / rel_arch
        if not arch.is_file():
            continue
        ents = mb.directory(arch)
        stem, ext = os.path.splitext(fname)
        cand_names = [fname] + ([stem + ".tm0"] if ext.lower() != ".tm0" else [])
        for cand in cand_names:
            m = next((e for e in ents if e["name"].lower() == cand.lower()), None)
            if not m:
                continue
            raw, _ = mb.payload(arch, m["name"], ents, False)
            try:
                w, h, rgba, _ = decode_preview(raw)
                ident = texture_identity(raw)
            except Exception:
                continue
            mat_rec = lookup_material(by_exact, by_ik, ident)
            alpha_info, delight_info = analyze_pixels(w, h, rgba, forced_cls)
            bible = MATERIAL_BIBLE[forced_cls]
            results.append({
                "source_group": "shared_vehicle_parts",
                "texture_name": m["name"],
                "asset_id": f"{rel_arch}#{m['name']}",
                "identity": ident,
                "native_size": [w, h],
                "material_table_match": mat_rec["id"] if mat_rec else None,
                "material_table_surface": mat_rec["surface"] if mat_rec else None,
                "bucket1_uv": {"uv_mode": "atlas", "tri_count": 500, "uv_bounds": [0, 0, 1, 1], "meters_per_tile": 1.5},
                "bucket1_alpha": alpha_info,
                "bucket2_material_bible": {
                    "class": forced_cls,
                    "classification_reason": "shared_vehicle_part",
                    "is_sign_or_decal": is_decal,
                    "metallic_range": bible["metallic_range"],
                    "roughness_range": bible["roughness_range"],
                    "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                    "clearcoat_range": bible["clearcoat_range"],
                    "allow_normal_from_albedo": not is_decal,
                    "target_resolution": 512,
                },
                "bucket3_delighting": delight_info,
            })
    return results


def audit_all_vehicles(disc: Path, by_exact, by_ik):
    """Audit ALL 37 retail .CAR archives + ALL CT.RES vehicle liveries (Phase 4B full-game coverage)."""
    car_dir = disc / "DATA" / "CAR"
    ct_path = disc / "DATA" / "RES" / "CT.RES"
    shared_archives = [disc / "DATA" / "RES" / f for f in ("HOBBYSET.RES", "RACE.RES", "PART.RES", "COMMON.RES", "GENESIS.RES")]
    shared_dirs = {a: mb.directory(a) for a in shared_archives if a.is_file()}

    results = []
    seen_ids = set()

    # 1. All 37 .CAR archives (unique chassis/interior/special vehicle textures: bus, hearse, limo, trailers, etc.)
    for car_path in sorted(car_dir.glob("*.CAR")):
        car_file = car_path.name
        label = f"car_{car_path.stem.lower()}"
        entries_dir = mb.directory(car_path)
        paint = mb.vehicle_paint(disc, car_path, include_embedded=True)
        mod_entry = next((e for e in entries_dir if e["name"].lower() == "low0.mod"), None)
        if not mod_entry:
            mod_entry = next((e for e in entries_dir if e["name"].lower().endswith(".mod")), None)
        uv_stats = {}
        part_textures = {}
        if mod_entry:
            try:
                raw_mod, _ = mb.payload(car_path, mod_entry["name"], entries_dir, False)
                mdl = ve.decode_model(raw_mod)
                for pt in mdl["parts"]:
                    tname = pt["texture"]
                    if not tname or tname.lower() in ("-", ".tex"):
                        continue
                    accumulate_uv_stats(uv_stats, tname.lower(), pt["verts"], pt["tris"])
                    part_textures[tname.lower()] = tname
            except Exception:
                pass
        # Also catch any embedded .tex/.tm0 directly in the .CAR archive (e.g. BUS, TRAILER, HEARSE liveries!)
        for e in entries_dir:
            el = e["name"].lower()
            if el.endswith((".tex", ".tm0")) and el not in part_textures:
                part_textures[el] = e["name"]

        for key, tname in sorted(part_textures.items()):
            stem = os.path.splitext(tname)[0]
            aid, resolved_name, raw = None, tname, None
            cands = [(car_path, f"DATA/CAR/{car_file}", entries_dir)]
            if paint and key in ("dpanel.tex", "panel.tex", "body.tex"):
                pa = Path(paint["archive"])
                cands.insert(0, (pa, "DATA/RES/CT.RES", mb.directory(pa)))
            for sa, sd in shared_dirs.items():
                cands.append((sa, f"DATA/RES/{sa.name}", sd))
            for path, rel, d in cands:
                names = [paint["asset"]] if (paint and path == Path(paint["archive"])) else [tname, stem + ".tm0"]
                match = next((e for cand in names for e in d if e["name"].lower() == cand.lower()), None)
                if match:
                    aid = f"{rel}#{match['name']}"
                    if aid in seen_ids:
                        raw = None
                        break
                    raw, _ = mb.payload(path, match["name"], d, False)
                    resolved_name = match["name"]
                    break
            if not raw or not aid or aid in seen_ids:
                continue
            seen_ids.add(aid)
            try:
                w, h, rgba, _ = decode_preview(raw)
                ident = texture_identity(raw)
            except Exception:
                continue
            mat_rec = lookup_material(by_exact, by_ik, ident)
            scope = "car_livery" if (key in ("dpanel.tex", "panel.tex", "body.tex") or "DATA/RES/CT.RES" in aid) else "car_part"
            prelim_alpha, prelim_delight = analyze_pixels(w, h, rgba, "concrete")
            bible_cls, is_sign_decal, cls_reason = classify_material_bible(
                resolved_name, mat_rec, scope, prelim_delight, alpha_mode=prelim_alpha.get("alpha_mode", "opaque")
            )
            alpha_info, delight_info = analyze_pixels(w, h, rgba, bible_cls)
            uv_info = finalize_uv_stats(uv_stats.get(key))
            if scope == "car_livery":
                uv_info["uv_mode"] = "atlas"
            bible = MATERIAL_BIBLE[bible_cls]
            results.append({
                "source_group": label,
                "texture_name": f"{tname}->{resolved_name}" if resolved_name.lower() != tname.lower() else resolved_name,
                "asset_id": aid,
                "identity": ident,
                "native_size": [w, h],
                "material_table_match": mat_rec["id"] if mat_rec else None,
                "material_table_surface": mat_rec["surface"] if mat_rec else None,
                "bucket1_uv": uv_info,
                "bucket1_alpha": alpha_info,
                "bucket2_material_bible": {
                    "class": bible_cls,
                    "classification_reason": cls_reason,
                    "is_sign_or_decal": is_sign_decal,
                    "metallic_range": bible["metallic_range"],
                    "roughness_range": bible["roughness_range"],
                    "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                    "clearcoat_range": bible["clearcoat_range"],
                    "allow_normal_from_albedo": bible["allow_normal_from_albedo"] and (not is_sign_decal),
                    "target_resolution": bible["target_resolution"],
                },
                "bucket3_delighting": delight_info,
            })

    # 2. ALL CT.RES car paint liveries (every player + AI derby paint scheme in the retail game!)
    if ct_path.is_file():
        ct_dir = mb.directory(ct_path)
        dpanel_uv = {"uv_mode": "atlas", "tri_count": 800, "uv_bounds": [0.0, 0.0, 1.0, 1.0], "meters_per_tile": 2.0}
        for match in ct_dir:
            ml = match["name"].lower()
            if not ml.endswith((".tm0", ".tex")):
                continue
            aid = f"DATA/RES/CT.RES#{match['name']}"
            if aid in seen_ids:
                continue
            seen_ids.add(aid)
            try:
                raw, _ = mb.payload(ct_path, match["name"], ct_dir, False)
                w, h, rgba, _ = decode_preview(raw)
                ident = texture_identity(raw)
            except Exception:
                continue
            mat_rec = lookup_material(by_exact, by_ik, ident)
            alpha_info, delight_info = analyze_pixels(w, h, rgba, "car_paint")
            bible = MATERIAL_BIBLE["car_paint"]
            results.append({
                "source_group": "all_ct_liveries",
                "texture_name": match["name"],
                "asset_id": aid,
                "identity": ident,
                "native_size": [w, h],
                "material_table_match": mat_rec["id"] if mat_rec else None,
                "material_table_surface": mat_rec["surface"] if mat_rec else None,
                "bucket1_uv": dpanel_uv,
                "bucket1_alpha": alpha_info,
                "bucket2_material_bible": {
                    "class": "car_paint",
                    "classification_reason": "car_livery_ct_all",
                    "is_sign_or_decal": True,
                    "metallic_range": bible["metallic_range"],
                    "roughness_range": bible["roughness_range"],
                    "albedo_srgb_lum_clamp": bible["albedo_srgb_lum_clamp"],
                    "clearcoat_range": bible["clearcoat_range"],
                    "allow_normal_from_albedo": False,
                    "target_resolution": 1024,
                },
                "bucket3_delighting": delight_info,
            })
    return results


ALL_RETAIL_TRACKS = [
    ("DATA/TRACKS/AFTON.TRK",    "woodly"),
    ("DATA/TRACKS/ANOKA.TRK",    "anoka"),
    ("DATA/TRACKS/BAXTER.TRK",   "baxter"),
    ("DATA/TRACKS/BEMIDJI.TRK",  "bemidji"),
    ("DATA/TRACKS/DENNISON.TRK", "dennison"),
    ("DATA/TRACKS/DUNDAS.TRK",   "dundas"),
    ("DATA/TRACKS/EAGAN.TRK",    "eagan"),
    ("DATA/TRACKS/GILROY.TRK",   "gilroy"),
    ("DATA/TRACKS/HASTINGS.TRK", "hastings"),
    ("DATA/TRACKS/HOMEBASE.TRK", "homebase"),
    ("DATA/TRACKS/KENYON.TRK",   "kenyon"),
    ("DATA/TRACKS/MANKATO.TRK",  "mankato"),
    ("DATA/TRACKS/SPRING_1.TRK", "spring1"),
    ("DATA/TRACKS/WELCH.TRK",    "welch"),
]


def main():
    ap = argparse.ArgumentParser(description="Audit Layer 2A / Phase 4B PBR Assets (4 research buckets)")
    ap.add_argument("--disc", type=Path, default=DEFAULT_DISC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--all-tracks", action="store_true", help="Audit ALL 14 playable retail tracks + ALL 37 .CAR archives + ALL CT.RES liveries")
    args = ap.parse_args()

    by_exact, by_ik = load_material_table(MATERIAL_TABLE_INC)
    print(f"[pbr_audit] Loaded {len(by_exact)} exact keys from {MATERIAL_TABLE_INC.name}")

    entries = []
    if args.all_tracks:
        entries.extend(audit_all_vehicles(args.disc, by_exact, by_ik))
        entries.extend(audit_shared_vehicle_parts(args.disc, by_exact, by_ik))
        entries.extend(audit_wheels(args.disc, by_exact, by_ik))
        entries.extend(audit_race_props(args.disc, by_exact, by_ik))
        for rel_trk, lbl in ALL_RETAIL_TRACKS:
            t_ents = audit_track(args.disc, rel_trk, lbl, by_exact, by_ik)
            print(f"[pbr_audit]   track {lbl:10s}: {len(t_ents)} textures")
            entries.extend(t_ents)
    else:
        entries.extend(audit_hero_car(
            args.disc, "HURRIC_1.CAR", "hero_car_hurricane",
            ["296", "13", "79a", "143", "338", "234", "99", "8", "41", "232", "602", "790", "54a", "60c", "540"],
            by_exact, by_ik,
        ))
        entries.extend(audit_shared_vehicle_parts(args.disc, by_exact, by_ik))
        entries.extend(audit_wheels(args.disc, by_exact, by_ik))
        entries.extend(audit_race_props(args.disc, by_exact, by_ik))
        entries.extend(audit_track(args.disc, "DATA/TRACKS/AFTON.TRK", "woodly", by_exact, by_ik))
        entries.extend(audit_track(args.disc, "DATA/TRACKS/HASTINGS.TRK", "hastings", by_exact, by_ik))
        entries.extend(audit_track(args.disc, "DATA/TRACKS/WELCH.TRK", "welch", by_exact, by_ik))
        entries.extend(audit_track(args.disc, "DATA/TRACKS/ANOKA.TRK", "anoka", by_exact, by_ik))

    # Build summary stats
    class_counts = collections.Counter()
    uv_counts = collections.Counter()
    alpha_counts = collections.Counter()
    delight_flagged = 0
    matched_table = 0
    unique_keys = set()

    for e in entries:
        cls = e["bucket2_material_bible"]["class"]
        class_counts[cls] += 1
        uv_counts[e["bucket1_uv"]["uv_mode"]] += 1
        alpha_counts[e["bucket1_alpha"]["alpha_mode"]] += 1
        if e["bucket3_delighting"]["needs_delighting"]:
            delight_flagged += 1
        if e["material_table_match"]:
            matched_table += 1
        if e["identity"]:
            unique_keys.add((e["identity"]["indexKey"], e["identity"]["paletteKey"]))

    manifest = {
        "schema_version": 1,
        "milestone": "Layer 2A — Engine PBR + Vertical Slice",
        "disc_path": str(args.disc),
        "conventions": PLUME_CONVENTIONS,
        "material_bible": MATERIAL_BIBLE,
        "summary": {
            "total_entries": len(entries),
            "unique_identity_keys": len(unique_keys),
            "material_table_matched": matched_table,
            "delighting_flagged": delight_flagged,
            "by_class": dict(class_counts.most_common()),
            "by_uv_mode": dict(uv_counts.most_common()),
            "by_alpha_mode": dict(alpha_counts.most_common()),
        },
        "entries": entries,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[pbr_audit] Wrote {args.out}")
    print(f"[pbr_audit] Summary: {json.dumps(manifest['summary'], indent=2)}")


if __name__ == "__main__":
    main()
