#!/usr/bin/env python3
"""Deterministic full-game texture classification manifest generator for EOD Recomp.

Classifies 100.0% of the 3,961 rows in runtime/render/material_table.inc (and cross-checks
against the retail disc inventory, assets/pbr_pack/manifest.tsv, and tools/pbr_all_tracks_manifest.json)
into four authoritative Wreckfest 2 remaster pipelines:
  1. CC0_PBR_TILING        - Tiling physical surfaces (Free CC0 / ArchViz PBR scans + BC7/BC5)
  2. NANO_BANANA_BESPOKE   - Non-tiling bespoke art (UV-locked 2K/4K upscale + offline emissive/ORM masks)
  3. GEOM_3D_REPLACEMENT   - Flat PS2 cards swapped for real 3D PBR meshes/emitters during cook/load
  4. EXCLUDED_SPECIAL      - Bit-exact HUD/UI bypass, HDRI-replaced sky domes, suppressed fake shadows,
                             native C++ GPU VFX replacements, and unbound census rows.

Usage:
  python3 tools/classify_asset_remaster_manifest.py \
      --out docs/asset_remaster_manifest.csv \
      --disc "/Users/monty/Library/Application Support/TDEODRecomp/disc"
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

MATERIAL_TABLE_INC = ROOT / "runtime" / "render" / "material_table.inc"
PBR_PACK_TSV = ROOT / "assets" / "pbr_pack" / "manifest.tsv"
PBR_ALL_MANIFEST = ROOT / "tools" / "pbr_all_tracks_manifest.json"
DEFAULT_DISC = Path("/Users/monty/Library/Application Support/TDEODRecomp/disc")

FRONTEND_ARCHIVES = {
    "UIMEM.RES", "UIBIG.RES", "UIACTION.RES", "UIEDIT.RES", "UI3D.RES", "UICAR.RES",
    "OVERLAYS.RES", "LOCALE.RES", "VICTORY.RES", "RACEDAY.RES", "PAINTKIT.RES", "TRKEDIT.RES",
}
NIGHT_TRACKS = {
    "ANOKA.TRK", "BAXTER.TRK", "BEMIDJI.TRK", "GILROY.TRK",
    "HASTINGS.TRK", "KENYON.TRK", "MANKATO.TRK",
}

RE_FAKE_GROUND_LIGHTPOOL = re.compile(
    r"^(light|light2|light02|trklites|trklite1|gglights|lt-grnd|fade|lit2|in-lite)$"
)
RE_SKIDMARK = re.compile(r"(skid|tiremark|trkbsm)")
RE_DEBUG_PLACEHOLDER = re.compile(r"^(invisible|ugly_x|grey|badtex|gclmap|empty|clear)$")
RE_HAY_BALE = re.compile(r"(hay|bale|straw)")
RE_HAY_NON_BALE = re.compile(r"(haydust|shdwhay|w_hay-ti|w_haywag)")
RE_DRIVER_CHARACTER = re.compile(r"^(driver\d*|g_driver)$")
RE_STATIC_VEHICLE = re.compile(
    r"(dem-car|vh[-_]|veh\d|5-cab|b-cab|5-scoop|b-scoop|ftruck|tramcar|airstrem|"
    r"4-trail|ptrail|tr-frnt|tr-side|tnfrnt|tnside|w_haywag|trailer|^f-1$|^back$|^front$)"
)
RE_BESPOKE_SIGN_DEC = re.compile(
    r"(sign|billb|bann|logo|spons|score|scorb|poster|stfinlin|st-fnln|stfn\d|"
    r"target\d|^stop$|arow|arrow|numbers|neon|rclosed|warn\d|flag|balon)"
)
RE_NIGHT_SKYLINE = re.compile(r"(skylin|skylblur)")
RE_FIRE_FLAME_CARD = re.compile(r"^flam\d*$")
RE_TREE_CUTOUT = re.compile(r"(tree|pine|oak|everg|evrgren|tr-|tr\d|trew|single|frst|trlin|canop|^t-\d)")
RE_EMISSIVE_WINDOW_SIGN = re.compile(
    r"(neon|score|scorb|numbers|arosign|rclosed|warn\d|ride\d|stand3|nt-tile|ma-nsuit|"
    r"briknite|suite0|win-|windo|bldg|pbldg|power2|m-glas|skylin|skylblur|lite|light|"
    r"lamp|clight|serch|siren|ltube|dash|indetail|slight)"
)
RE_NIGHT_BACKDROP_BLDG = re.compile(r"(city|build|bldg|tower|stand|silo|bridge|warhos|warhous|farm)")

CC0_TERMINAL_SLOTS = {
    "dirt": ("CC0_DIRT", "cc0_dirt_gravel"),
    "mud": ("CC0_MUD", "cc0_mud_wet"),
    "sand": ("CC0_SAND", "cc0_sand_dry"),
    "gravel": ("CC0_GRAVEL", "cc0_gravel_loose"),
    "asphalt": ("CC0_ASPHALT", "cc0_asphalt_worn"),
    "concrete": ("CC0_CONCRETE", "cc0_concrete_weathered"),
    "brick": ("CC0_BRICK", "cc0_brick_aged"),
    "rock": ("CC0_ROCK", "cc0_rock_cliff"),
    "wood": ("CC0_WOOD_BARK", "cc0_wood_weathered"),
    "bark": ("CC0_WOOD_BARK", "cc0_bark_wood"),
    "metal_painted": ("CC0_METAL_PAINTED", "cc0_metal_painted"),
    "metal_bare": ("CC0_METAL_BARE", "cc0_metal_bare"),
    "metal_rusty": ("CC0_METAL_RUSTY", "cc0_metal_rust"),
    "rubber": ("CC0_RUBBER_TIRE", "cc0_rubber_tire"),
    "water": ("CC0_WATER", "cc0_water_ripple_animated"),
    "glass": ("CC0_GLASS_WINDOW", "cc0_glass_pbr"),
}


def stem_of(name: str) -> str:
    base = name.lower().rsplit("/", 1)[-1]
    return os.path.splitext(base)[0]


def parse_material_table(path: Path):
    rows = []
    in_tsv = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if 'R"TSV(' in raw:
            in_tsv = True
            continue
        if in_tsv:
            if raw.startswith(')TSV";'):
                break
            if not raw.strip():
                continue
            cols = raw.split("\t")
            assert len(cols) == 13, f"Expected 13 TSV columns, got {len(cols)}: {raw}"
            rows.append({
                "material_id": cols[0],
                "index_key": cols[1],
                "palette_key": cols[2],
                "width": int(cols[3]),
                "height": int(cols[4]),
                "mt_surface": cols[5],
                "mt_metalness": cols[6],
                "mt_roughness": cols[7],
                "mt_detail": cols[8],
                "mt_emissive": int(cols[9]),
                "mt_alpha": cols[10],
                "mt_confidence": cols[11],
                "mt_needs_human": int(cols[12]),
            })
    return rows


def load_disc_index(disc_root: Path):
    """Map (indexKey, paletteKey, w, h) -> list of (archive_basename, member_name)."""
    from asset_registry import analyze_tex, inventory  # noqa: E402

    idx = defaultdict(list)
    by_arch_stem_exts = defaultdict(set)
    _, members = inventory(str(disc_root))
    info_cache = {}
    for m in members:
        if m.get("type") != "TEX":
            continue
        cache_k = (m["path"], m["offset"])
        if cache_k not in info_cache:
            with open(m["path"], "rb") as f:
                f.seek(m["offset"])
                data = f.read(m["size"])
            info, _ = analyze_tex(data)
            info_cache[cache_k] = info
        info = info_cache[cache_k]
        if not info or "indexKey" not in info or "paletteKey" not in info:
            continue
        ik = info["indexKey"]
        pk = info["paletteKey"]
        w = int(info["width"])
        h = int(info["height"])
        arch_base = os.path.basename(m["archive"]).upper()
        member = m["name"]
        idx[(ik, pk, w, h)].append((arch_base, member))
        st = stem_of(member)
        ext = os.path.splitext(member.lower())[1]
        by_arch_stem_exts[(arch_base, st)].add(ext)
    return idx, by_arch_stem_exts


def load_pbr_pack_tsv(path: Path):
    packed = {}
    if not path.exists():
        return packed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        c = line.split("\t")
        if len(c) < 13:
            continue
        ik, pk, w, h = c[0], c[1], int(c[2]), int(c[3])
        cls_name = c[5]
        nrm_f = c[10]
        orm_f = c[11]
        alb_f = c[12]
        packed[(ik, pk, w, h)] = {
            "class": cls_name,
            "nrm": nrm_f,
            "orm": orm_f,
            "alb": alb_f,
        }
    return packed


def primary_archive_of(archs: set[str]) -> str:
    if not archs:
        return "UNBOUND"
    if "CT.RES" in archs:
        return "CT.RES"
    cars = sorted(a for a in archs if a.endswith(".CAR"))
    if cars:
        return cars[0]
    trks = sorted(a for a in archs if a.endswith(".TRK"))
    if trks:
        return trks[0]
    for pref in ("RACE.RES", "HOBBYSET.RES", "PART.RES", "COMMON.RES", "GENESIS.RES"):
        if pref in archs:
            return pref
    return sorted(archs)[0]


def target_resolution_for(pipeline: str, subcat: str, w: int, h: int) -> str:
    if pipeline == "EXCLUDED_SPECIAL":
        return "native"
    if pipeline == "GEOM_3D_REPLACEMENT":
        if subcat == "GEOM_3D_FIRE_FLAME_CARD":
            return "native_gpu_vfx"
        return "3d_mesh_1k_bc7"
    if subcat in ("NB_CAR_LIVERY_PLAYABLE", "NB_HORIZON_SKYLINE_NIGHT"):
        return "2048x1024_or_4k_bc7" if w > h else "4096x2048_bc7"
    if subcat in ("NB_SPONSOR_BILLBOARD_SIGN", "NB_HORIZON_BACKDROP", "NB_STATIC_PROP_VEHICLE"):
        return "2048x2048_bc7" if max(w, h) >= 256 else "1024x1024_bc7"
    if subcat in ("CC0_DIRT", "CC0_GRASS_TURF", "CC0_ASPHALT", "CC0_CONCRETE", "CC0_MUD", "CC0_GRAVEL", "CC0_WATER"):
        return "2048x2048_bc7_bc5"
    return "1024x1024_bc7_bc5"


def classify_row(row: dict, disc_refs: list[tuple[str, str]]):
    ik = row["index_key"]
    surf = row["mt_surface"]
    alpha = row["mt_alpha"]
    em = bool(row["mt_emissive"])
    archs = {a for a, _ in disc_refs}
    stems = {stem_of(m) for _, m in disc_refs}
    in_night = bool(archs & NIGHT_TRACKS)
    any_car = any(a.endswith(".CAR") for a in archs)
    cutout_flag = 1 if alpha == "cutout" else 0

    def ret(pipeline, subcat, workflow, rule_id, em_mask=0, rm_mask=0, overlay="", alpha_cut=None):
        return {
            "target_pipeline": pipeline,
            "asset_subcategory": subcat,
            "pbr_slot_or_workflow": workflow,
            "geom_3d_overlay": overlay,
            "needs_emissive_mask": int(bool(em_mask)),
            "needs_roughness_metalness_mask": int(bool(rm_mask)),
            "needs_alpha_cutout": cutout_flag if alpha_cut is None else int(bool(alpha_cut)),
            "rule_id": rule_id,
        }

    # R1: Unbound, UI/HUD/Frontend, Sky, Native VFX, Fake Shadows & Light Pools
    if ik == "-":
        return ret("EXCLUDED_SPECIAL", "EXCL_UNBOUND_NO_RUNTIME_KEY", "unbound_no_contract_v1_key", "R1.1")
    if surf == "ui" or (archs and archs <= FRONTEND_ARCHIVES) or (stems and all(RE_DEBUG_PLACEHOLDER.match(s) for s in stems)):
        return ret("EXCLUDED_SPECIAL", "EXCL_HUD_UI_FRONTEND", "bit_exact_hud_ui_bypass", "R1.2")
    if surf == "sky":
        return ret("EXCLUDED_SPECIAL", "EXCL_SKY_DOME_HDRI", "replaced_by_4k_hdri_sky_dome", "R1.3")
    if surf in ("vfx_fire", "vfx_smoke", "vfx_spark"):
        return ret("EXCLUDED_SPECIAL", f"EXCL_NATIVE_{surf.upper()}", "replaced_by_native_cpp_gpu_vfx", "R1.4a", em_mask=(surf != "vfx_smoke"))
    if surf == "fx" and "damage" in stems and bool(archs & {"HOBBYSET.RES", "PART.RES"}):
        return ret("NANO_BANANA_BESPOKE", "NB_CAR_DAMAGE_DECAL", "nano_banana_uv_locked_damage_overlay", "R1.4b", rm_mask=1)
    if surf == "fx":
        return ret("EXCLUDED_SPECIAL", "EXCL_NATIVE_FX_UTILITY", "replaced_by_native_fx_or_ibl", "R1.4c", em_mask=em)
    if surf == "fake_shadow" and any(RE_SKIDMARK.search(s) for s in stems):
        return ret("NANO_BANANA_BESPOKE", "NB_ROAD_SKIDMARK_DECAL", "nano_banana_decal_roughness_overlay", "R1.5a")
    if surf == "fake_shadow":
        return ret("EXCLUDED_SPECIAL", "EXCL_FAKE_SHADOW_LIGHTPOOL", "suppressed_by_realtime_csm_gtao", "R1.5b")
    if surf == "emissive_light" and any(RE_FAKE_GROUND_LIGHTPOOL.match(s) for s in stems):
        return ret("EXCLUDED_SPECIAL", "EXCL_FAKE_GROUND_LIGHTPOOL", "suppressed_by_volumetric_spotlights", "R1.5c")

    # R2: Misclassification Rescues & Static Fire Cards
    if surf == "water" and any(RE_DRIVER_CHARACTER.match(s) for s in stems):
        return ret("NANO_BANANA_BESPOKE", "NB_DRIVER_CHARACTER", "nano_banana_uv_locked_character", "R2.1", rm_mask=1)
    if "w_hay-ti" in stems:
        return ret("CC0_PBR_TILING", "CC0_RUBBER_TIRE", "cc0_rubber_tire", "R2.2")
    if any(RE_HAY_BALE.search(s) for s in stems) and not any(RE_HAY_NON_BALE.search(s) for s in stems):
        return ret("CC0_PBR_TILING", "CC0_HAY_BALE", "cc0_hay_straw_sss", "R2.3")
    if any(RE_FIRE_FLAME_CARD.match(s) for s in stems):
        return ret("GEOM_3D_REPLACEMENT", "GEOM_3D_FIRE_FLAME_CARD", "replace_with_3d_volumetric_fire_emitter", "R2.4", em_mask=1)

    # R3: 3D Geometry Replacement (Trees, Shrubs, Crowd Cards, Grass Cutouts) + Grass Turf Dual-Role
    if surf == "foliage_cutout" and any(RE_TREE_CUTOUT.search(s) for s in stems):
        return ret("GEOM_3D_REPLACEMENT", "GEOM_3D_FOLIAGE_TREE", "replace_with_3d_pbr_tree_mesh_sss", "R3.1a")
    if surf == "foliage_cutout":
        return ret("GEOM_3D_REPLACEMENT", "GEOM_3D_FOLIAGE_SHRUB_REED", "replace_with_3d_pbr_shrub_reed_sss", "R3.1b")
    if surf == "crowd_sprite":
        return ret("GEOM_3D_REPLACEMENT", "GEOM_3D_CROWD_CARD", "replace_with_3d_spectator_or_2k_card", "R3.2")
    if surf == "grass_ground" and alpha == "cutout":
        return ret("GEOM_3D_REPLACEMENT", "GEOM_3D_GRASS_PATCH_CUTOUT", "replace_with_3d_grass_edge_clumps", "R3.3a")
    if surf == "grass_ground":
        return ret("CC0_PBR_TILING", "CC0_GRASS_TURF", "cc0_grass_turf", "R3.3b", overlay="3d_infield_grass_clumps")

    # R4: Bespoke Non-Tiling Art -> Nano Banana 2K/4K Upscale/Remake (UV-Locked + Offline Masks)
    if "CT.RES" in archs or (any_car and surf in ("car_paint", "metal_bare", "metal_painted", "metal_rusty", "mixed_atlas")):
        return ret("NANO_BANANA_BESPOKE", "NB_CAR_LIVERY_PLAYABLE", "nano_banana_uv_locked_livery_plus_masks", "R4.1", em_mask=1, rm_mask=1)
    if surf == "car_interior" or bool(archs & {"HOBBYSET.RES", "PART.RES"}) or (any_car and surf in ("wood", "plastic")):
        em_m = em or any(s in ("dash", "indetail", "slight") for s in stems)
        return ret("NANO_BANANA_BESPOKE", "NB_CAR_INTERIOR_AND_PARTS", "nano_banana_uv_locked_interior_parts", "R4.2", em_mask=em_m, rm_mask=1)
    if surf == "emissive_light":
        return ret("NANO_BANANA_BESPOKE", "NB_EMISSIVE_LAMP_BEACON", "nano_banana_fixture_plus_hdr_emissive_mask", "R4.3", em_mask=1, rm_mask=1)
    if surf == "car_paint" or (surf in ("mixed_atlas", "metal_painted", "metal_rusty", "metal_bare", "wood") and any(RE_STATIC_VEHICLE.search(s) for s in stems)):
        return ret("NANO_BANANA_BESPOKE", "NB_STATIC_PROP_VEHICLE", "nano_banana_uv_locked_prop_vehicle", "R4.4", em_mask=(in_night or em), rm_mask=1)
    if surf == "backdrop" and any(RE_BESPOKE_SIGN_DEC.search(s) for s in stems):
        return ret("NANO_BANANA_BESPOKE", "NB_SPONSOR_BILLBOARD_SIGN", "nano_banana_2k_sign_billboard", "R4.5a", em_mask=(in_night or em))
    if surf == "backdrop" and any(RE_NIGHT_SKYLINE.search(s) for s in stems):
        return ret("NANO_BANANA_BESPOKE", "NB_HORIZON_SKYLINE_NIGHT", "nano_banana_4k_skyline_plus_window_emissive", "R4.5b", em_mask=1, alpha_cut=1)
    if surf == "backdrop":
        em_m = em or (in_night and any(RE_NIGHT_BACKDROP_BLDG.search(s) for s in stems))
        return ret("NANO_BANANA_BESPOKE", "NB_HORIZON_BACKDROP", "nano_banana_2k_horizon_card", "R4.5c", em_mask=em_m)
    if surf == "sign_decal" or (surf in ("asphalt", "concrete", "wood", "metal_painted", "fabric") and any(RE_BESPOKE_SIGN_DEC.search(s) for s in stems)):
        em_m = em or (in_night and (surf == "sign_decal" or any(RE_EMISSIVE_WINDOW_SIGN.search(s) for s in stems)))
        rm_m = (surf == "metal_painted") or any("score" in s or "scorb" in s or "warn" in s for s in stems)
        return ret("NANO_BANANA_BESPOKE", "NB_SPONSOR_BILLBOARD_SIGN", "nano_banana_2k_sign_billboard", "R4.6", em_mask=em_m, rm_mask=rm_m)
    if surf == "mixed_atlas":
        em_m = em or (in_night and any(RE_EMISSIVE_WINDOW_SIGN.search(s) for s in stems))
        return ret("NANO_BANANA_BESPOKE", "NB_BESPOKE_PROP_ATLAS", "nano_banana_uv_locked_prop_atlas", "R4.7a", em_mask=em_m, rm_mask=1)
    if surf in ("plastic", "fabric", "other"):
        em_m = em or (in_night and any(RE_EMISSIVE_WINDOW_SIGN.search(s) for s in stems))
        return ret("NANO_BANANA_BESPOKE", f"NB_BESPOKE_{surf.upper()}_PROP", f"nano_banana_2k_{surf}_prop", "R4.7b", em_mask=em_m, rm_mask=(surf == "plastic"))

    # R5: Exhaustive Terminal Tiling CC0 PBR Surface Map
    if surf in CC0_TERMINAL_SLOTS:
        subcat, slot = CC0_TERMINAL_SLOTS[surf]
        em_m = em or (in_night and (surf == "glass" or any(RE_EMISSIVE_WINDOW_SIGN.search(s) for s in stems)))
        rm_m = surf in ("metal_painted", "metal_bare", "metal_rusty", "glass")
        return ret("CC0_PBR_TILING", subcat, slot, f"R5.{surf}", em_mask=em_m, rm_mask=rm_m)

    raise ValueError(f"Unclassified surface tag '{surf}' on {row['material_id']} ({disc_refs})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "asset_remaster_manifest.csv"))
    ap.add_argument("--disc", default=str(DEFAULT_DISC))
    ap.add_argument("--summary-json", default="")
    args = ap.parse_args()

    rows = parse_material_table(MATERIAL_TABLE_INC)
    disc_idx, by_arch_stem_exts = load_disc_index(Path(args.disc))
    pbr_packed = load_pbr_pack_tsv(PBR_PACK_TSV)

    # Identify duplicate (ik, pk, w, h) runtime keys in material_table.inc
    key_counts = Counter()
    last_winner = {}
    for r in rows:
        if r["index_key"] != "-":
            k = (r["index_key"], r["palette_key"], r["width"], r["height"])
            key_counts[k] += 1
            last_winner[k] = r["material_id"]

    # Check if any indexed disc key is missing from material_table.inc
    mt_keys = set(key_counts.keys())
    missing_from_mt = sorted(set(disc_idx.keys()) - mt_keys)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_idx", "material_id", "index_key", "palette_key", "width", "height",
        "mt_surface", "mt_alpha", "mt_emissive", "mt_metalness", "mt_roughness", "mt_detail",
        "primary_archive", "all_archives", "sample_filenames", "has_tm0_counterpart",
        "is_duplicate_runtime_key", "runtime_winner_id",
        "target_pipeline", "asset_subcategory", "pbr_slot_or_workflow", "geom_3d_overlay",
        "needs_emissive_mask", "needs_roughness_metalness_mask", "needs_alpha_cutout",
        "target_resolution", "already_bc7_packed_99e34e8", "current_pack_class_99e34e8", "rule_id",
    ]

    pipe_counts = Counter()
    subcat_counts = Counter()
    packed_by_pipe = Counter()
    em_by_pipe = Counter()
    rm_by_pipe = Counter()
    cut_by_pipe = Counter()

    with out_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        for idx_i, r in enumerate(rows, 1):
            k = (r["index_key"], r["palette_key"], r["width"], r["height"])
            refs = disc_idx.get(k, []) if r["index_key"] != "-" else []
            archs = sorted({a for a, _ in refs})
            fnames = sorted({m for _, m in refs})
            has_tm0 = any(
                ".tm0" in by_arch_stem_exts.get((a, stem_of(m)), set())
                for a, m in refs
            )
            cls = classify_row(r, refs)
            pk_info = pbr_packed.get(k) if r["index_key"] != "-" else None
            is_dup = 1 if (r["index_key"] != "-" and key_counts[k] > 1) else 0
            winner = last_winner.get(k, "") if is_dup else r["material_id"]

            pipe = cls["target_pipeline"]
            sub = cls["asset_subcategory"]
            pipe_counts[pipe] += 1
            subcat_counts[(pipe, sub)] += 1
            if pk_info:
                packed_by_pipe[pipe] += 1
            if cls["needs_emissive_mask"]:
                em_by_pipe[pipe] += 1
            if cls["needs_roughness_metalness_mask"]:
                rm_by_pipe[pipe] += 1
            if cls["needs_alpha_cutout"]:
                cut_by_pipe[pipe] += 1

            w.writerow({
                "row_idx": idx_i,
                "material_id": r["material_id"],
                "index_key": r["index_key"],
                "palette_key": r["palette_key"],
                "width": r["width"],
                "height": r["height"],
                "mt_surface": r["mt_surface"],
                "mt_alpha": r["mt_alpha"],
                "mt_emissive": r["mt_emissive"],
                "mt_metalness": r["mt_metalness"],
                "mt_roughness": r["mt_roughness"],
                "mt_detail": r["mt_detail"],
                "primary_archive": primary_archive_of(set(archs)),
                "all_archives": ";".join(archs),
                "sample_filenames": ";".join(fnames[:6]),
                "has_tm0_counterpart": int(has_tm0),
                "is_duplicate_runtime_key": is_dup,
                "runtime_winner_id": winner,
                "target_pipeline": pipe,
                "asset_subcategory": sub,
                "pbr_slot_or_workflow": cls["pbr_slot_or_workflow"],
                "geom_3d_overlay": cls["geom_3d_overlay"],
                "needs_emissive_mask": cls["needs_emissive_mask"],
                "needs_roughness_metalness_mask": cls["needs_roughness_metalness_mask"],
                "needs_alpha_cutout": cls["needs_alpha_cutout"],
                "target_resolution": target_resolution_for(pipe, sub, r["width"], r["height"]),
                "already_bc7_packed_99e34e8": 1 if pk_info else 0,
                "current_pack_class_99e34e8": pk_info["class"] if pk_info else "",
                "rule_id": cls["rule_id"],
            })

    assert sum(pipe_counts.values()) == len(rows) == 3961, f"Coverage mismatch: {sum(pipe_counts.values())} vs {len(rows)}"

    summary = {
        "total_material_table_rows": len(rows),
        "unique_disc_indexed_keys": len(disc_idx),
        "disc_keys_missing_from_material_table": [
            {"key": list(k), "refs": disc_idx[k]} for k in missing_from_mt
        ],
        "by_pipeline": {
            p: {
                "rows": pipe_counts[p],
                "pct": round(100.0 * pipe_counts[p] / len(rows), 2),
                "already_bc7_packed_99e34e8": packed_by_pipe[p],
                "needs_emissive_mask": em_by_pipe[p],
                "needs_rm_mask": rm_by_pipe[p],
                "needs_alpha_cutout": cut_by_pipe[p],
            }
            for p in ("CC0_PBR_TILING", "NANO_BANANA_BESPOKE", "GEOM_3D_REPLACEMENT", "EXCLUDED_SPECIAL")
        },
        "by_subcategory": {f"{p}/{s}": c for (p, s), c in sorted(subcat_counts.items())},
    }
    print(json.dumps(summary, indent=2))
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
