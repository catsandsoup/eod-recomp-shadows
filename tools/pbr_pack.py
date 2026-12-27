#!/usr/bin/env python3
"""Phase 2 PBR Vertical-Slice & Anoka Pilot Packer using Real CC0 Photogrammetry Scans + Toksvig HTX.

Sources:
  - Real 2K CC0 photogrammetry scans in assets/pbr_cc0/<slot>/ (fetched via tools/fetch_pbr.py):
      dirt           -> ambientCG Gravel043 (normal_gl, roughness, ao, color)
      grass          -> Poly Haven grass_ground (normal_gl, roughness, ao, color)
      concrete       -> Poly Haven concrete_wall_007 (normal_gl, roughness, ao, color)
      wood           -> Poly Haven weathered_brown_planks (normal_gl, roughness, ao, color)
      asphalt        -> ambientCG Asphalt031 (normal_gl, roughness, ao, color)
      rubber         -> ambientCG Rubber001 (normal_gl, roughness, color)
      painted_metal  -> ambientCG PaintedMetal004 / PaintedMetal006 (roughness, ao breakup for vehicles!)
      rust           -> ambientCG Rust009 (roughness, ao oxidation breakup for vehicles & rusty metal!)
  - Hay bales: assets/pbr_sources/nb_hay_bale.jpg (already verified seamless)

Enforces Rough Demolition Derby Metal Clamps & 100% UV-Locked Vehicle Albedos:
  - car_paint: roughness 0.45-0.72 (oxidized/dusty up to 0.80-0.88), clearcoat 0.00-0.12 (0.0 on bus/rust/soot),
    flat normal (zero embossed decals/numbers), alb_file="-" (zero UV drift!)
  - Exposed bare steel: metallic=1.0, roughness 0.35-0.50; Heavy rust/soot: metallic=0.0, roughness 0.75-0.92
  - Chrome bumpers: metallic=1.0, gritty roughness 0.18-0.32 (not mirror-clean)
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import modding_backend as mb
from texture_preview import decode_preview

DEFAULT_MANIFEST = ROOT / "tools" / "pbr_vertical_slice_manifest.json"
DEFAULT_CC0 = ROOT / "assets" / "pbr_cc0"
DEFAULT_SOURCES = ROOT / "assets" / "pbr_sources"
DEFAULT_OUT_DIR = ROOT / "assets" / "pbr_pack"
FAST_CPP = ROOT / "tools" / "pbr_pack_fast.cpp"
FAST_BIN = ROOT / "build" / "pbr_pack_fast"

CC0_SLOT_FOR_CLASS = {
    "dirt": "dirt",
    "grass": "grass",
    "concrete": "concrete",
    "wood": "wood",
    "asphalt": "asphalt",
    "rubber": "rubber",
    "metal_rust": "rust",
    "car_paint": "painted_metal",
}

NB_FALLBACK_MAP = {
    "hay": "nb_hay_bale.jpg",
}


def ensure_fast_binary():
    FAST_BIN.parent.mkdir(parents=True, exist_ok=True)
    bc7_cpp = ROOT / "tools" / "third_party" / "bc7enc.cpp"
    need_build = (
        (not FAST_BIN.exists())
        or (FAST_CPP.stat().st_mtime > FAST_BIN.stat().st_mtime)
        or (bc7_cpp.exists() and bc7_cpp.stat().st_mtime > FAST_BIN.stat().st_mtime)
    )
    if need_build:
        cmd = ["clang++", "-O3", "-std=c++20", "-pthread", str(FAST_CPP), str(bc7_cpp), "-o", str(FAST_BIN)]
        print("[pbr_pack] Compiling C++20 CC0/Toksvig/BC7 packer:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return FAST_BIN


def load_disc_texture(disc: Path, asset_id: str):
    rel_arch, member = asset_id.split("#", 1)
    arch_path = disc / rel_arch
    entries = mb.directory(arch_path)
    raw, _ = mb.payload(arch_path, member, entries, False)
    w, h, rgba, _ = decode_preview(raw)
    return w, h, bytes(rgba)


def dilate_zero_alpha_rgb(im: Image.Image, passes: int = 8) -> Image.Image:
    """Spread opaque (a > 0) neighbor RGB into alpha == 0 pixels without modifying alpha.
    Prevents PS2 CLUT magenta chroma-key pixels from ringing across cutout edges during resize."""
    w, h = im.size
    raw = bytearray(im.tobytes())
    alphas = raw[3::4]
    if 0 not in alphas or not any(alphas):
        return im
    n = w * h
    valid = bytearray(1 if alphas[i] > 0 else 0 for i in range(n))
    missing = n - sum(valid)
    if missing == 0 or missing == n:
        return im
    neighbors = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    for _ in range(passes):
        if missing <= 0:
            break
        src_raw = bytes(raw)
        src_valid = bytes(valid)
        filled = 0
        for y in range(h):
            row = y * w
            for x in range(w):
                idx = row + x
                if src_valid[idx]:
                    continue
                sr = sg = sb = cnt = 0
                for dx, dy in neighbors:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        ni = ny * w + nx
                        if src_valid[ni]:
                            o = ni * 4
                            sr += src_raw[o]
                            sg += src_raw[o + 1]
                            sb += src_raw[o + 2]
                            cnt += 1
                if cnt > 0:
                    o = idx * 4
                    raw[o] = (sr + cnt // 2) // cnt
                    raw[o + 1] = (sg + cnt // 2) // cnt
                    raw[o + 2] = (sb + cnt // 2) // cnt
                    valid[idx] = 1
                    filled += 1
        if filled == 0:
            break
        missing -= filled
    return Image.frombytes("RGBA", (w, h), bytes(raw))


EXCLUDED_PACK_TOKENS = (
    "flam", "clear.tex", "clear.tm0", "empty", "grey.tex", "grey.tm0",
    "invisible", "ugly_x", "badtex",
)


def select_vertical_slice_entries(manifest: dict, all_tracks: bool = False):
    selected = {}
    for e in manifest["entries"]:
        cls = e["bucket2_material_bible"]["class"]
        if cls in ("excluded_ui_sky_emissive", "glass"):
            continue
        if e.get("material_table_surface") == "foliage_cutout":
            continue
        if (e.get("bucket1_alpha") or {}).get("alpha_max", 255) == 0:
            continue
        ident = e.get("identity")
        if not ident:
            continue
        key = (ident["indexKey"], ident["paletteKey"], ident["width"], ident["height"])
        grp = e["source_group"]
        tris = e["bucket1_uv"]["tri_count"] or 0
        tlow = e["texture_name"].lower()
        tbase = tlow.split("->")[-1]
        if any(tok in tbase for tok in EXCLUDED_PACK_TOKENS):
            continue

        keep = all_tracks
        if not keep:
            if grp.startswith("hero_car") or grp in ("shared_wheels", "shared_race_props", "shared_vehicle_parts"):
                keep = True
            elif grp == "anoka":
                keep = True
            elif grp in ("woodly", "hastings"):
                if (cls in ("dirt", "grass") and tris >= 500) or (cls in ("hay", "rubber") and tris >= 200) or tris >= 650:
                    keep = True
                elif any(k in tlow for k in (
                    "wall3", "dirt01", "rd-1", "rd-4", "fig-8", "mud3", "hills",
                    "b-tire", "f-tire", "dd-wood", "p-wood", "grail", "m-fence", "road2", "ramp3", "ramp-in",
                )):
                    keep = True
            elif grp == "welch":
                if tris >= 1500 or any(k in tlow for k in ("bridge", "roof", "dirt01")):
                    keep = True

        if keep:
            prev = selected.get(key)
            if prev is None or tris > (prev["bucket1_uv"]["tri_count"] or 0):
                selected[key] = e
    return list(selected.values())


def resolution_for_entry(e: dict, all_tracks: bool = False):
    cls = e["bucket2_material_bible"]["class"]
    tris = e["bucket1_uv"]["tri_count"] or 0
    grp = e["source_group"]
    tlow = e["texture_name"].split("->")[-1].lower()

    if cls == "car_paint":
        if any(k in tlow for k in ("helmet", "drvr_hlm", "_hlm")):
            return 512, 512  # Square 1:1 painted racing helmet shell
        if any(k in tlow for k in ("296.", "540.")):
            return 2048, 1024
        if (not all_tracks) or any(k in tlow for k in (
            "13.", "79a.", "143.", "338.", "234.", "199.", "271.", "74a.", "43x.",
            "24.", "126.", "29.", "239.", "379.", "bus", "hearse", "ambula", "copcar", "limo", "taxi",
        )):
            return 1024, 512
        return 512, 256  # All ~600 AI CT.RES liveries: 4x PS2 res in crisp BC7 (~0.33 MB each!)
    if cls in ("dirt", "asphalt") and (
        tris >= (1200 if all_tracks else 800)
        or (tris >= 600 and any(k in tlow for k in (
            "an-road", "tx-croad", "dirt01", "dirt02", "dirt04", "rd-1", "rd-4",
            "fig-8", "mud3", "hills", "m-grnd", "side-3", "mc-rd", "gl-dirt", "ko-drt1", "road1", "road2", "road5",
        )))
    ):
        return 2048, 2048  # 2K Primary Track Driving Surfaces!
    if cls in ("grass", "asphalt", "concrete", "wood", "hay", "rubber", "dirt") and (
        tris >= (400 if all_tracks else 150) or grp in ("shared_wheels", "shared_race_props")
    ):
        return 1024, 1024  # 1K Secondary Track Surfaces, Walls, Grass & Props
    if all_tracks and tris < 80 and grp not in ("shared_wheels", "shared_race_props", "shared_vehicle_parts"):
        return 256, 256  # 256 BC7 for tiny distant props (<80 tris) -> keeps entire 14-track game <= 1.6 GB!
    return 512, 512  # 512 Medium Props & Shared Chassis


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Validate & pack CC0 BC7 PBR Assets (Pilot or All-14-Tracks)")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--all-tracks", action="store_true", help="Pack ALL 14 retail tracks + ALL 37 vehicles in hardware BC7")
    ap.add_argument("--cc0", type=Path, default=DEFAULT_CC0)
    ap.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    if args.all_tracks and args.manifest == DEFAULT_MANIFEST:
        args.manifest = ROOT / "tools" / "pbr_all_tracks_manifest.json"

    bin_path = ensure_fast_binary()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    disc = Path(manifest["disc_path"])
    bible_map = manifest["material_bible"]
    args.out.mkdir(parents=True, exist_ok=True)

    for old in args.out.glob("*.htx"):
        old.unlink()

    # Pre-load CC0 photogrammetry scans
    cc0_maps = {}
    for slot in ("dirt", "dirt_disp", "grass", "concrete", "wood", "asphalt", "rubber", "painted_metal", "painted_metal2", "rust"):
        sdir = args.cc0 / slot
        if not sdir.is_dir():
            continue
        entry = {}
        for k, mode in (("color", "RGBA"), ("normal_gl", "RGBA"), ("roughness", "L"), ("ao", "L"), ("displacement", "L")):
            p = sdir / f"{k}.png"
            if p.is_file():
                entry[k] = Image.open(p).convert(mode)
        if entry:
            cc0_maps[slot] = entry
            print(f"[pbr_pack] Loaded CC0 scan [{slot:14s}]: {list(entry.keys())}")

    nb_images = {}
    for cls, fname in NB_FALLBACK_MAP.items():
        p = args.sources / fname
        if p.is_file():
            nb_images[cls] = Image.open(p).convert("RGBA")
            print(f"[pbr_pack] Loaded fallback source [{cls}]: {p.name}")

    with tempfile.TemporaryDirectory(prefix="eod_pbr_cc0_") as tmpdir:
        tmp = Path(tmpdir)
        raw_cache = {}

        def get_cc0_raw(slot, map_key, w, h, tile_repeat=1):
            if slot not in cc0_maps or map_key not in cc0_maps[slot]:
                return "-"
            key = (slot, map_key, w, h, tile_repeat)
            if key not in raw_cache:
                im = cc0_maps[slot][map_key]
                if tile_repeat > 1:
                    tw = max(1, w // tile_repeat)
                    th = max(1, h // tile_repeat)
                    sub = im.resize((tw, th), Image.Resampling.LANCZOS)
                    tiled = Image.new(im.mode, (w, h))
                    for ty in range(tile_repeat + 1):
                        for tx in range(tile_repeat + 1):
                            tiled.paste(sub, (tx * tw, ty * th))
                    im_out = tiled
                else:
                    im_out = im.resize((w, h), Image.Resampling.LANCZOS) if im.size != (w, h) else im
                p = tmp / f"cc0_{slot}_{map_key}_{w}x{h}_r{tile_repeat}.raw"
                p.write_bytes(im_out.tobytes())
                raw_cache[key] = str(p)
            return raw_cache[key]

        def get_nb_raw(cls, w, h):
            if cls not in nb_images:
                return "-"
            key = ("nb", cls, w, h)
            if key not in raw_cache:
                im = nb_images[cls]
                im_out = im.resize((w, h), Image.Resampling.LANCZOS) if im.size != (w, h) else im
                p = tmp / f"nb_{cls}_{w}x{h}.raw"
                p.write_bytes(im_out.tobytes())
                raw_cache[key] = str(p)
            return raw_cache[key]

        # 1. Build 1024x1024 World-Space Micro-Detail Overlay with REAL CC0 Displacement Height (rocky_trail_02)!
        micro_out = args.out / "world_micro_detail.htx"
        disp_slot = "dirt_disp" if ("dirt_disp" in cc0_maps and "displacement" in cc0_maps["dirt_disp"]) else "dirt"
        dnrm = get_cc0_raw(disp_slot, "normal_gl", 1024, 1024)
        drgh = get_cc0_raw(disp_slot, "roughness", 1024, 1024)
        ddisp = get_cc0_raw(disp_slot, "displacement", 1024, 1024)
        if ddisp == "-":
            ddisp = get_cc0_raw(disp_slot, "ao", 1024, 1024)
        if dnrm != "-":
            subprocess.run([str(bin_path), "micro_cc0", dnrm, drgh, ddisp, "1024", "1024", str(micro_out)], check=True)
            print(f"[pbr_pack] Built 1K CC0 world micro-detail + REAL displacement overlay ({disp_slot}) -> {micro_out.name} ({micro_out.stat().st_size / (1024*1024):.1f} MB)")

        # 2. Pack all selected CC0 targets in hardware BC7 (EODHTX2)
        targets = select_vertical_slice_entries(manifest, all_tracks=args.all_tracks)
        mode_lbl = "All-14-Tracks + All-37-Vehicles" if args.all_tracks else "Vertical-Slice + Anoka Pilot"
        print(f"[pbr_pack] Validating & packing {len(targets)} CC0 BC7 {mode_lbl} assets...", flush=True)

        rows = ["# indexKey\tpaletteKey\tw\th\ttex_name\tbible_class\trough\tmetal\tcoat\tnormal_str\tnrm_file\torm_file\talb_file\tuv_clamp"]
        total_bytes = micro_out.stat().st_size if micro_out.exists() else 0
        counts_by_res = {}

        for idx, e in enumerate(targets):
            ident = e["identity"]
            b1 = e["bucket1_uv"]
            b1a = e.get("bucket1_alpha") or {}
            b2 = e["bucket2_material_bible"]
            b3 = e["bucket3_delighting"]
            cls = b2["class"]
            bible = bible_map[cls]
            tile = (b1["uv_mode"] == "tile")
            alpha_mode = b1a.get("alpha_mode", "opaque")
            alpha_min = int(b1a.get("alpha_min", 255))
            alpha_max = int(b1a.get("alpha_max", 255))
            is_decal = bool(b2["is_sign_or_decal"])
            mpt = b1["meters_per_tile"] or 2.0
            tlow = e["texture_name"].split("->")[-1].lower()
            is_translucent_overlay = (cls != "car_paint") and (
                alpha_mode == "translucent" or alpha_max < 245 or
                any(k in tlow for k in ("trkwear", "trkwea", "skid"))
            )
            is_wheel_hub = (cls == "rubber") and any(
                k in tlow for k in ("tire.t", "mustire", "comtire", "bustire", "wheel", "rim")
            )
            # Strictly 0.0 clearcoat + extra matte wear on school bus & heavy beaters!
            is_bus_or_beater = (cls == "car_paint") and any(
                k in tlow for k in ("540.", "bus", "bintr", "54a.", "60c.", "790.", "vh-")
            )

            out_w, out_h = resolution_for_entry(e, all_tracks=args.all_tracks)
            counts_by_res[f"{out_w}x{out_h}"] = counts_by_res.get(f"{out_w}x{out_h}", 0) + 1

            w, h, rgba = load_disc_texture(disc, e["asset_id"])
            ret_im = dilate_zero_alpha_rgb(Image.frombytes("RGBA", (w, h), rgba), passes=8)
            if (w, h) != (out_w, out_h):
                rgb_up = ret_im.convert("RGB").resize((out_w, out_h), Image.Resampling.BICUBIC)
                a_up = ret_im.getchannel("A").resize((out_w, out_h), Image.Resampling.BICUBIC)
                ret_up = Image.merge("RGBA", (*rgb_up.split(), a_up))
            else:
                ret_up = ret_im
            ret_raw = tmp / "ret.rgba"
            ret_raw.write_bytes(ret_up.tobytes())

            # Select CC0 scan maps by class!
            cc0_slot = CC0_SLOT_FOR_CLASS.get(cls)
            if cls == "car_paint":
                # Alternate PaintedMetal004 / PaintedMetal006 across cars + Rust009 macro oxidation breakup!
                pm_slot = "painted_metal2" if (is_bus_or_beater or (idx % 2 == 1)) else "painted_metal"
                col_arg = "-"  # Strictly 100% UV-locked original retail car/bus albedo!
                nrm_arg = "-"  # Strictly flat normal on car/bus paint (zero embossed decals)!
                rgh_arg = get_cc0_raw(pm_slot, "roughness", out_w, out_h, tile_repeat=2)
                ao_arg  = get_cc0_raw(pm_slot, "ao", out_w, out_h, tile_repeat=2)
                rst_arg = get_cc0_raw("rust", "roughness", out_w, out_h, tile_repeat=2)
            elif cc0_slot and cc0_slot in cc0_maps and not is_decal:
                col_arg = get_cc0_raw(cc0_slot, "color", out_w, out_h)
                nrm_arg = get_cc0_raw(cc0_slot, "normal_gl", out_w, out_h)
                rgh_arg = get_cc0_raw(cc0_slot, "roughness", out_w, out_h)
                ao_arg  = get_cc0_raw(cc0_slot, "ao", out_w, out_h)
                rst_arg = "-"
            elif cls in nb_images and not is_decal:
                col_arg = get_nb_raw(cls, out_w, out_h)
                nrm_arg = rgh_arg = ao_arg = rst_arg = "-"
            else:
                col_arg = nrm_arg = rgh_arg = ao_arg = rst_arg = "-"

            # Scale-aware slope & normal strength
            if cls == "car_paint" or cls == "metal_chrome" or is_decal or is_translucent_overlay:
                slope_scale, nrm_str = 0.0, 0.0
            elif cls == "dirt":
                slope_scale = 2.0 if mpt <= 4.5 else 1.7
                nrm_str = 0.66 if mpt <= 4.5 else 0.60
            elif cls == "grass":
                slope_scale, nrm_str = 2.2, 0.72
            elif cls == "asphalt":
                slope_scale, nrm_str = 2.0, 0.72
            elif cls == "hay":
                slope_scale, nrm_str = 2.8, 0.82
            elif cls == "rubber":
                slope_scale, nrm_str = 2.5, 0.72
            elif cls == "wood":
                slope_scale, nrm_str = 2.4, 0.76
            elif cls == "concrete":
                slope_scale, nrm_str = 2.2, 0.74
            else:
                slope_scale, nrm_str = 2.0, 0.65

            # High-res delighted/color-matched albedo for OPAQUE tiling CC0 track surfaces & props,
            # PLUS 100% UV-locked physical sRGB luminance clamping (35-235 sRGB) on car_paint (Task 1.5)!
            # NEVER overwrite translucent road-wear/skidmark decals (trkwear.tex, alpha_max<245) — keeps alpha clean!
            need_alb = False
            if cls == "car_paint":
                need_alb = True
            elif e["source_group"] != "shared_vehicle_parts" and not is_decal and not is_translucent_overlay:
                if cls == "rubber" and not is_wheel_hub:
                    need_alb = True
                elif col_arg != "-" and tile and cls in ("dirt", "grass", "asphalt", "hay", "concrete", "wood", "rubber"):
                    need_alb = True
                elif b3["needs_delighting"] and cls in ("hay", "rubber", "dirt", "grass", "concrete", "wood"):
                    need_alb = True

            need_nrm = (nrm_str > 0.001)
            stem = f"pbr_{idx:04d}_{ident['indexKey'][:8]}"
            nrm_file = f"{stem}_nrm.htx" if need_nrm else "-"
            orm_file = f"{stem}_orm.htx"
            alb_file = f"{stem}_alb.htx" if need_alb else "-"

            r_lo, r_hi = bible["roughness_range"]
            c_lo, c_hi = bible["clearcoat_range"]
            alb_lo, alb_hi = bible["albedo_srgb_lum_clamp"]

            cmd = [
                str(bin_path), "pack", cls,
                "1" if tile else "0",
                "1" if is_decal else "0",
                "1" if is_wheel_hub else "0",
                "1" if need_alb else "0",
                str(out_w), str(out_h),
                f"{r_lo:.4f}", f"{r_hi:.4f}",
                f"{c_lo:.4f}", f"{c_hi:.4f}",
                f"{alb_lo:.1f}", f"{alb_hi:.1f}",
                f"{slope_scale:.3f}",
                str(ret_raw), col_arg,
                str(args.out / nrm_file) if need_nrm else "-",
                str(args.out / orm_file),
                str(args.out / alb_file) if need_alb else "-",
                nrm_arg, rgh_arg, ao_arg, rst_arg,
                "1" if is_bus_or_beater else "0",
            ]
            subprocess.run(cmd, check=True)

            total_bytes += (args.out / orm_file).stat().st_size
            if need_nrm:
                total_bytes += (args.out / nrm_file).stat().st_size
            if need_alb:
                total_bytes += (args.out / alb_file).stat().st_size
            if (idx + 1) % 200 == 0 or (idx + 1) == len(targets):
                print(f"[pbr_pack]   packed {idx + 1}/{len(targets)} ({total_bytes / (1024*1024):.1f} MB, {time.time() - t0:.1f}s)", flush=True)

            uv_clamp = 0 if tile else 3
            rows.append("\t".join([
                ident["indexKey"],
                ident["paletteKey"],
                str(ident["width"]),
                str(ident["height"]),
                tlow,
                cls,
                f"{bible['default_roughness']:.2f}",
                f"{bible['default_metallic']:.2f}",
                f"{(0.0 if is_bus_or_beater else bible['default_clearcoat']):.2f}",
                f"{nrm_str:.2f}",
                nrm_file,
                orm_file,
                alb_file,
                str(uv_clamp),
            ]))

    manifest_tsv = args.out / "manifest.tsv"
    manifest_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    dt = time.time() - t0
    print(f"[pbr_pack] SUCCESS in {dt:.1f}s: {len(targets)} validated CC0 assets ({total_bytes / (1024*1024):.1f} MB) | ladder={counts_by_res}")


if __name__ == "__main__":
    main()
