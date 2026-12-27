#!/usr/bin/env python3
"""Compile tools/hdri_prefilter.cpp and bake all visually matched per-track .hibl HDRI packs."""
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_CPP = ROOT / "tools" / "hdri_prefilter.cpp"
BIN = ROOT / "build" / "hdri_prefilter"
HDRI_IN = ROOT / "assets" / "hdri_cc0"
HDRI_OUT = ROOT / "assets" / "hdri_pack"

# Exact locked per-track HDRI grading table (from visually audited 14-track skybox sheets!)
PRESETS = [
    # 1. Afton (Woodly), Homebase, Welch — crisp blue midday cumulus
    ("afton_day", "kloofendal_48d_partly_cloudy_puresky_4k.hdr", [
        "--exposure", "1.00", "--tint", "1.00", "1.00", "1.02", "--max-luma", "26.0",
    ]),
    # 2. Spring 1 — reused crisp cumulus at slight exposure lift (replaces warm sunflowers)
    ("spring1_day", "kloofendal_48d_partly_cloudy_puresky_4k.hdr", [
        "--exposure", "1.08", "--tint", "0.98", "1.01", "1.05", "--max-luma", "28.0",
    ]),
    # 3. Mankato — bright hazy blue-white summer sky (not dark grey overcast!)
    ("mankato_day", "kloofendal_43d_clear_puresky_4k.hdr", [
        "--exposure", "1.12", "--tint", "0.98", "1.00", "1.04", "--max-luma", "24.0",
    ]),
    # 4. Dennison — soft cool blue-periwinkle with sparse clouds (keeps cool blue vs pink sunset)
    ("dennison_day", "qwantani_puresky_4k.hdr", [
        "--exposure", "1.45", "--tint", "0.94", "0.98", "1.08", "--max-luma", "24.0",
    ]),
    # 5. Dundas — moody steel-blue heavy broken clouds & sun break (farm_field raw EV is +1.4 stops hotter!)
    ("dundas_day", "farm_field_puresky_4k.hdr", [
        "--exposure", "0.42", "--tint", "0.88", "0.96", "1.12", "--max-luma", "22.0",
    ]),
    # 6. Eagan — cloudless hazy silver-blue with very low pale sun
    ("eagan_day", "lonely_road_afternoon_puresky_4k.hdr", [
        "--exposure", "1.02", "--tint", "0.95", "0.99", "1.06", "--max-luma", "24.0",
    ]),
    # 7. Hastings — dramatic wispy deep-navy midnight clouds + subtle moonlit rim (exposure normalized!)
    ("hastings_night", "kloppenheim_07_puresky_4k.hdr", [
        "--night", "--exposure", "0.085", "--tint", "0.78", "0.88", "1.22", "--sat", "0.88", "--max-luma", "1.6",
    ]),
    # 8. Kenyon — separate darker, desaturated stormy charcoal night clouds (readable tunnel silhouette)
    ("kenyon_night", "kloppenheim_07_puresky_4k.hdr", [
        "--night", "--exposure", "0.085", "--tint", "0.86", "0.90", "0.96", "--sat", "0.38", "--max-luma", "1.3",
    ]),
    # 9. Anoka & Gilroy — warm-horizon clamped, cool dark teal midnight IBL + procedural starfield PASS_SKY
    ("anoka_night", "moonless_golf_4k.hdr", [
        "--exposure", "0.18", "--clamp-horizon", "0.88", "--tint", "0.52", "0.94", "1.18", "--sat", "0.75",
        "--max-luma", "1.2", "--proc-night", "0.022", "0.052", "0.068", "0.90",
    ]),
    # 10. Baxter & Bemidji — warm-horizon clamped, deep indigo starry midnight IBL + procedural starfield PASS_SKY
    ("baxter_night", "moonless_golf_4k.hdr", [
        "--exposure", "0.16", "--clamp-horizon", "0.90", "--tint", "0.62", "0.72", "1.28", "--sat", "0.72",
        "--max-luma", "1.2", "--proc-night", "0.025", "0.028", "0.062", "1.35",
    ]),
]


def main():
    t0 = time.time()
    BIN.parent.mkdir(parents=True, exist_ok=True)
    HDRI_OUT.mkdir(parents=True, exist_ok=True)
    if (not BIN.exists()) or (SRC_CPP.stat().st_mtime > BIN.stat().st_mtime):
        cmd = ["clang++", "-O3", "-std=c++20", "-pthread", str(SRC_CPP), "-o", str(BIN)]
        print("[hdri_pack] Compiling:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    total_bytes = 0
    for name, hdr_file, extra in PRESETS:
        inp = HDRI_IN / hdr_file
        out = HDRI_OUT / f"{name}.hibl"
        cmd = [str(BIN), "--in", str(inp), "--out", str(out)] + extra
        subprocess.run(cmd, check=True)
        total_bytes += out.stat().st_size

    print(f"[hdri_pack] Built {len(PRESETS)} prefiltered .hibl packs ({total_bytes / (1024*1024):.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
