#!/usr/bin/env python3
"""Phase 2 PBR Vertical-Slice Validator, Nano Banana Hybrid Generator & Toksvig HTX Packer.

Enforces the 5K-Crisp Resolution Ladder & Material Bible:
  - 2048x2048 (2K) main track dirt/ground tiles + 2048x1024 (2K) Hero Car ORM (ZERO Nano Banana on car decals!)
  - 1024x1024 (1K) world-space micro-detail Normal/Roughness overlay (world_micro_detail.htx)
  - 1024x1024 (1K) secondary props (hay bales, tire stacks, wheels, concrete walls, wood barns/fences)
  - 512x512 minor / distant assets

Uses C++20 accelerated tools/pbr_pack_fast.cpp for toroidal seamless enforcement,
OpenGL +Y normal derivation, Filament Material-Bible clamping, strict automated
validation, and full Toksvig roughness mip lengthening into EODHTX1 (.htx) files.
"""
import argparse
import json
import os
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
DEFAULT_SOURCES = ROOT / "assets" / "pbr_sources"
DEFAULT_OUT_DIR = ROOT / "assets" / "pbr_pack"
FAST_CPP = ROOT / "tools" / "pbr_pack_fast.cpp"
FAST_BIN = ROOT / "build" / "pbr_pack_fast"

NB_CLASS_MAP = {
    "dirt": "nb_track_dirt.jpg",
    "hay": "nb_hay_bale.jpg",
    "concrete": "nb_concrete_barrier.jpg",
    "wood": "nb_wood_barn.jpg",
    "rubber": "nb_rubber_tire.jpg",
}


def ensure_fast_binary():
    FAST_BIN.parent.mkdir(parents=True, exist_ok=True)
    need_build = (not FAST_BIN.exists()) or (FAST_CPP.stat().st_mtime > FAST_BIN.stat().st_mtime)
    if need_build:
        cmd = ["clang++", "-O3", "-std=c++20", str(FAST_CPP), "-o", str(FAST_BIN)]
        print("[pbr_pack] Compiling C++20 Toksvig packer:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return FAST_BIN


def load_disc_texture(disc: Path, asset_id: str):
    rel_arch, member = asset_id.split("#", 1)
    arch_path = disc / rel_arch
    entries = mb.directory(arch_path)
    raw, _ = mb.payload(arch_path, member, entries, False)
    w, h, rgba, _ = decode_preview(raw)
    return w, h, bytes(rgba)


def select_vertical_slice_entries(manifest: dict):
    selected = {}
    for e in manifest["entries"]:
        cls = e["bucket2_material_bible"]["class"]
        if cls in ("excluded_ui_sky_emissive", "glass"):
            continue
        ident = e.get("identity")
        if not ident:
            continue
        key = (ident["indexKey"], ident["paletteKey"], ident["width"], ident["height"])
        grp = e["source_group"]
        tris = e["bucket1_uv"]["tri_count"] or 0
        tlow = e["texture_name"].lower()

        keep = False
        if grp.startswith("hero_car") or grp in ("shared_wheels", "shared_race_props"):
            keep = True
        elif grp in ("woodly", "hastings"):
            if (cls == "dirt" and tris >= 500) or (cls in ("hay", "rubber") and tris >= 200) or tris >= 650:
                keep = True
            elif any(k in tlow for k in (
                "wall3", "dirt01", "rd-1", "rd-4", "fig-8", "mud3", "hills",
                "b-tire", "f-tire", "dd-wood", "p-wood", "grail", "m-fence", "road2", "ramp3", "ramp-in"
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


def resolution_for_entry(e: dict):
    cls = e["bucket2_material_bible"]["class"]
    tris = e["bucket1_uv"]["tri_count"] or 0
    grp = e["source_group"]
    tlow = e["texture_name"].lower()

    if cls == "car_paint" and grp.startswith("hero_car"):
        return 2048, 1024  # 2K Hero Car ORM (2:1 aspect matching 256x128 / 512x256!)
    if cls == "dirt" and (tris >= 800 or any(k in tlow for k in ("dirt01", "rd-1", "rd-4", "fig-8", "mud3", "hills", "m-grnd", "side-3"))):
        return 2048, 2048  # 2K Main Track Dirt / Ground Tiles!
    if cls in ("hay", "rubber", "concrete", "wood", "dirt") and (
        tris >= 80 or grp in ("shared_wheels", "shared_race_props")
    ):
        return 1024, 1024  # 1K Secondary Props (hay bales, tires, concrete barriers, wood barns)
    return 512, 512  # 512 Minor / Distant Props


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Validate & pack Layer 2A Vertical Slice PBR assets (5K-Crisp Ladder)")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    bin_path = ensure_fast_binary()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    disc = Path(manifest["disc_path"])
    bible_map = manifest["material_bible"]
    args.out.mkdir(parents=True, exist_ok=True)

    for old in args.out.glob("*.htx"):
        old.unlink()

    # Pre-load Nano Banana source images once
    nb_images = {}
    for cls, fname in NB_CLASS_MAP.items():
        p = args.sources / fname
        if p.is_file():
            nb_images[cls] = Image.open(p).convert("RGBA")
            print(f"[pbr_pack] Loaded Nano Banana source [{cls}]: {p.name} ({nb_images[cls].size[0]}x{nb_images[cls].size[1]})")

    with tempfile.TemporaryDirectory(prefix="eod_pbr_pack_") as tmpdir:
        tmp = Path(tmpdir)
        nb_raw_cache = {}

        def get_nb_raw(cls, w, h):
            if cls not in nb_images:
                return "-"
            key = (cls, w, h)
            if key not in nb_raw_cache:
                p = tmp / f"nb_{cls}_{w}x{h}.rgba"
                im = nb_images[cls]
                if im.size != (w, h):
                    im = im.resize((w, h), Image.Resampling.LANCZOS)
                p.write_bytes(im.tobytes())
                nb_raw_cache[key] = str(p)
            return nb_raw_cache[key]

        # 1. Generate 1024x1024 World-Space Micro-Detail Normal/Roughness Overlay!
        micro_nb = get_nb_raw("dirt", 1024, 1024)
        if micro_nb != "-":
            micro_out = args.out / "world_micro_detail.htx"
            subprocess.run([str(bin_path), "micro", micro_nb, "1024", "1024", str(micro_out)], check=True)
            print(f"[pbr_pack] Built 1K world micro-detail overlay -> {micro_out.name} ({micro_out.stat().st_size / (1024*1024):.1f} MB)")

        # 2. Pack all selected Vertical-Slice textures
        targets = select_vertical_slice_entries(manifest)
        print(f"[pbr_pack] Validating & packing {len(targets)} Vertical-Slice assets...")

        rows = ["# indexKey\tpaletteKey\tw\th\ttex_name\tbible_class\trough\tmetal\tcoat\tnormal_str\tnrm_file\torm_file\talb_file"]
        total_bytes = (args.out / "world_micro_detail.htx").stat().st_size if (args.out / "world_micro_detail.htx").exists() else 0
        counts_by_res = {}

        for idx, e in enumerate(targets):
            ident = e["identity"]
            b1 = e["bucket1_uv"]
            b2 = e["bucket2_material_bible"]
            b3 = e["bucket3_delighting"]
            cls = b2["class"]
            bible = bible_map[cls]
            tile = (b1["uv_mode"] == "tile")
            is_decal = bool(b2["is_sign_or_decal"])
            mpt = b1["meters_per_tile"] or 2.0
            tlow = e["texture_name"].split("->")[-1].lower()
            # Strictly real vehicle wheel rims only (NEVER track tire stacks like w_tire2 / ti-1!)
            is_wheel_hub = (cls == "rubber") and any(
                k in tlow for k in ("tire.t", "mustire", "comtire", "bustire", "wheel", "rim")
            )

            out_w, out_h = resolution_for_entry(e)
            counts_by_res[f"{out_w}x{out_h}"] = counts_by_res.get(f"{out_w}x{out_h}", 0) + 1

            w, h, rgba = load_disc_texture(disc, e["asset_id"])
            ret_im = Image.frombytes("RGBA", (w, h), rgba)
            if (w, h) != (out_w, out_h):
                ret_up = ret_im.resize((out_w, out_h), Image.Resampling.BICUBIC)
            else:
                ret_up = ret_im
            ret_raw = tmp / "ret.rgba"
            ret_raw.write_bytes(ret_up.tobytes())

            # Strictly NEVER run Nano Banana on car_paint or sign decals!
            use_nb = (cls in nb_images) and (cls != "car_paint") and (not is_decal)
            nb_arg = get_nb_raw(cls, out_w, out_h) if use_nb else "-"

            # Scale-aware slope & normal strength
            if cls == "car_paint" or cls == "metal_chrome" or is_decal:
                slope_scale, nrm_str = 0.0, 0.0
            elif cls == "dirt":
                slope_scale = 2.6 if mpt <= 4.5 else 1.85
                nrm_str = 0.78 if mpt <= 4.5 else 0.68
            elif cls == "hay":
                slope_scale, nrm_str = 2.8, 0.82
            elif cls == "rubber":
                slope_scale, nrm_str = 2.5, 0.72
            elif cls == "wood":
                slope_scale, nrm_str = 2.4, 0.72
            else:
                slope_scale, nrm_str = 2.1, 0.65

            # High-res delighted/color-matched albedo for Nano Banana tiling surfaces & flagged hay/tires;
            # Keep pixel-locked car_paint retail albedo untouched (zero UV shift on numbers/decals)!
            need_alb = False
            if cls != "car_paint" and not is_decal:
                if use_nb and tile and cls in ("dirt", "hay", "concrete", "wood", "rubber"):
                    need_alb = True
                elif b3["needs_delighting"] and cls in ("hay", "rubber", "dirt", "concrete", "wood"):
                    need_alb = True

            stem = f"pbr_{idx:03d}_{ident['indexKey'][:8]}"
            nrm_file = f"{stem}_nrm.htx"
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
                str(ret_raw), nb_arg,
                str(args.out / nrm_file),
                str(args.out / orm_file),
                str(args.out / alb_file) if need_alb else "-",
            ]
            subprocess.run(cmd, check=True)

            total_bytes += (args.out / nrm_file).stat().st_size + (args.out / orm_file).stat().st_size
            if need_alb:
                total_bytes += (args.out / alb_file).stat().st_size

            rows.append("\t".join([
                ident["indexKey"],
                ident["paletteKey"],
                str(ident["width"]),
                str(ident["height"]),
                tlow,
                cls,
                f"{bible['default_roughness']:.2f}",
                f"{bible['default_metallic']:.2f}",
                f"{bible['default_clearcoat']:.2f}",
                f"{nrm_str:.2f}",
                nrm_file,
                orm_file,
                alb_file,
            ]))

    manifest_tsv = args.out / "manifest.tsv"
    manifest_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    dt = time.time() - t0
    print(f"[pbr_pack] SUCCESS in {dt:.1f}s: {len(targets)} validated assets ({total_bytes / (1024*1024):.1f} MB) | ladder={counts_by_res}")


if __name__ == "__main__":
    main()
