#!/usr/bin/env python3
"""Fetch CC0 Photogrammetry PBR Material Scans from Poly Haven & ambientCG via curl.

Uses `curl` (macOS Keychain TLS) so it works reliably on macOS Python 3.13 without
OpenSSL cert-bundle errors.

Subcommands:
  search   --out assets/pbr_cc0/previews   Query both APIs and save preview thumbnails
  download --out assets/pbr_cc0            Download selected 2K CC0 scans and normalize
                                           into {color,normal_gl,roughness,ao,metallic}.png
"""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "assets" / "pbr_cc0"

POLYHAVEN_ASSETS_URL = "https://api.polyhaven.com/assets?type=textures"
POLYHAVEN_FILES_URL = "https://api.polyhaven.com/files/{asset_id}"
AMBIENTCG_SEARCH_URL = (
    "https://ambientcg.com/api/v2/full_json?type=Material&q={kw}"
    "&include=downloadData,previewData&limit={limit}"
)


def curl_bytes(url: str, timeout: int = 60) -> bytes:
    r = subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", str(timeout), "-A", "eod-recomp-pbr/1.0", url],
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"curl failed ({r.returncode}) for {url}: {r.stderr.decode('utf-8', 'ignore')}")
    return r.stdout


def curl_json(url: str, timeout: int = 60):
    return json.loads(curl_bytes(url, timeout=timeout).decode("utf-8"))


def curl_download(url: str, dest: Path, timeout: int = 120):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", str(timeout), "-A", "eod-recomp-pbr/1.0", "-o", str(tmp), url],
        capture_output=True,
    )
    if r.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"curl download failed ({r.returncode}) for {url}: {r.stderr.decode('utf-8', 'ignore')}")
    tmp.replace(dest)


def search_previews(out_dir: Path):
    prev_dir = out_dir / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    catalog = {"polyhaven": {}, "ambientcg": {}}

    print("[fetch_pbr] Querying Poly Haven textures catalog...", flush=True)
    ph_all = curl_json(POLYHAVEN_ASSETS_URL)
    ph_queries = {
        "dirt": ["dirt", "mud", "soil", "gravel", "ground"],
        "grass": ["grass", "meadow", "turf"],
        "concrete": ["concrete", "plaster", "cement", "asphalt"],
        "wood": ["wood", "planks", "bark", "fence"],
        "metal_rust": ["rust", "metal", "corrugated", "painted"],
    }
    for slot, kws in ph_queries.items():
        hits = []
        for aid, meta in ph_all.items():
            hay = (aid + " " + meta.get("name", "") + " " + " ".join(meta.get("tags", [])) + " " + " ".join(meta.get("categories", []))).lower()
            score = sum(1 for k in kws if k in hay)
            if score > 0 and "snow" not in hay and "ice" not in hay and "marble" not in hay and "tile" not in hay:
                hits.append((score, meta.get("download_count", 0), aid, meta.get("name", aid), meta.get("thumbnail_url")))
        hits.sort(key=lambda x: (-x[0], -x[1]))
        top = hits[:5]
        catalog["polyhaven"][slot] = []
        for _, dl, aid, name, thumb in top:
            tpath = prev_dir / f"ph_{slot}_{aid}.png"
            if thumb and not tpath.exists():
                try:
                    curl_download(thumb, tpath, timeout=30)
                except Exception as ex:
                    print(f"  [warn] thumb failed {aid}: {ex}", flush=True)
            catalog["polyhaven"][slot].append({"id": aid, "name": name, "downloads": dl, "thumb": str(tpath)})
            print(f"  [PH:{slot:10s}] {aid:28s} ({name})", flush=True)

    print("\n[fetch_pbr] Querying ambientCG v2 catalog...", flush=True)
    acg_queries = {
        "dirt": "Dirt",
        "gravel": "Gravel",
        "grass": "Grass",
        "concrete": "Concrete",
        "asphalt": "Asphalt",
        "wood": "Wood",
        "rubber": "Rubber",
        "painted_metal": "PaintedMetal",
        "rust": "Rust",
    }
    for slot, kw in acg_queries.items():
        data = curl_json(AMBIENTCG_SEARCH_URL.format(kw=kw, limit=8))
        assets = data.get("foundAssets", [])
        catalog["ambientcg"][slot] = []
        for a in assets[:5]:
            aid = a.get("assetId")
            prevs = a.get("previewImage", {})
            thumb = prevs.get("256-PNG") or prevs.get("256-JPG-242424") or next(iter(prevs.values()), None)
            tpath = prev_dir / f"acg_{slot}_{aid}.png"
            if thumb and not tpath.exists():
                try:
                    curl_download(thumb, tpath, timeout=30)
                except Exception as ex:
                    print(f"  [warn] acg thumb failed {aid}: {ex}", flush=True)
            catalog["ambientcg"][slot].append({"id": aid, "tags": a.get("tags", []), "thumb": str(tpath)})
            print(f"  [ACG:{slot:13s}] {aid:20s} tags={a.get('tags', [])[:6]}", flush=True)

    (out_dir / "search_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"\n[fetch_pbr] Wrote {out_dir / 'search_catalog.json'} and previews to {prev_dir}", flush=True)


def download_polyhaven(asset_id: str, slot_dir: Path, res: str = "2k"):
    slot_dir.mkdir(parents=True, exist_ok=True)
    files = curl_json(POLYHAVEN_FILES_URL.format(asset_id=asset_id))
    meta = {"source": "polyhaven", "asset_id": asset_id, "res": res, "maps": {}}

    def pick_url(key_names):
        for k in key_names:
            if k in files and res in files[k]:
                entry = files[k][res]
                for fmt in ("png", "jpg"):
                    if fmt in entry and "url" in entry[fmt]:
                        return k, fmt, entry[fmt]["url"]
        return None, None, None

    # Diffuse / Albedo
    k, fmt, url = pick_url(["Diffuse", "col", "Albedo"])
    if url:
        raw_p = slot_dir / f"raw_color.{fmt}"
        curl_download(url, raw_p)
        Image.open(raw_p).convert("RGB").save(slot_dir / "color.png")
        meta["maps"]["color"] = str(slot_dir / "color.png")

    # OpenGL +Y Normal map (nor_gl!)
    k, fmt, url = pick_url(["nor_gl"])
    if url:
        raw_p = slot_dir / f"raw_nor_gl.{fmt}"
        curl_download(url, raw_p)
        Image.open(raw_p).convert("RGB").save(slot_dir / "normal_gl.png")
        meta["maps"]["normal_gl"] = str(slot_dir / "normal_gl.png")

    def save_gray8(raw_p: Path, dst_p: Path):
        im = Image.open(raw_p)
        if im.mode.startswith("I"):
            lo, hi = im.getextrema()
            scale = 255.0 / max(1, hi - lo)
            im = im.point(lambda x: (x - lo) * scale).convert("L")
        else:
            im = im.convert("L")
        im.save(dst_p)

    # Pre-packed ARM (R=AO, G=Roughness, B=Metallic) — split cleanly into ao/roughness/metallic PNGs!
    k, fmt, url = pick_url(["arm"])
    if url:
        raw_p = slot_dir / f"raw_arm.{fmt}"
        curl_download(url, raw_p)
        arm = Image.open(raw_p).convert("RGB")
        r_ao, g_rough, b_metal = arm.split()
        r_ao.save(slot_dir / "ao.png")
        g_rough.save(slot_dir / "roughness.png")
        b_metal.save(slot_dir / "metallic.png")
        meta["maps"]["ao"] = str(slot_dir / "ao.png")
        meta["maps"]["roughness"] = str(slot_dir / "roughness.png")
        meta["maps"]["metallic"] = str(slot_dir / "metallic.png")
    else:
        for map_name, keys in [("roughness", ["Rough", "roughness"]), ("ao", ["AO", "ao"])]:
            k, fmt, url = pick_url(keys)
            if url:
                raw_p = slot_dir / f"raw_{map_name}.{fmt}"
                curl_download(url, raw_p)
                save_gray8(raw_p, slot_dir / f"{map_name}.png")
                meta["maps"][map_name] = str(slot_dir / f"{map_name}.png")

    # Displacement / Height map (for true POM — normalize 16-bit PNGs cleanly to [0..255]!)
    k, fmt, url = pick_url(["Displacement", "disp", "Height"])
    if url:
        raw_p = slot_dir / f"raw_displacement.{fmt}"
        curl_download(url, raw_p)
        save_gray8(raw_p, slot_dir / "displacement.png")
        meta["maps"]["displacement"] = str(slot_dir / "displacement.png")

    (slot_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"  [PH downloaded] {asset_id} -> {slot_dir} ({list(meta['maps'].keys())})", flush=True)


def download_ambientcg(asset_id: str, slot_dir: Path, res: str = "2K"):
    slot_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://ambientcg.com/api/v2/full_json?id={asset_id}&include=downloadData,previewData"
    data = curl_json(url)
    asset = next((a for a in data.get("foundAssets", []) if a.get("assetId", "").lower() == asset_id.lower()), None)
    if not asset:
        raise RuntimeError(f"ambientCG asset not found: {asset_id}")
    downloads = asset.get("downloadFolders", {}).get("default", {}).get("downloadFiletypeCategories", {}).get("zip", {}).get("downloads", [])
    dl = None
    for pref in (f"{res}-JPG", f"{res}-PNG", "2K-JPG", "2K-PNG", "1K-JPG"):
        dl = next((d for d in downloads if d.get("attribute") == pref), None)
        if dl:
            break
    if not dl or "downloadLink" not in dl:
        raise RuntimeError(f"No zip download found for {asset_id}")

    zpath = slot_dir / f"{asset_id}_{dl['attribute']}.zip"
    curl_download(dl["downloadLink"], zpath, timeout=180)
    meta = {"source": "ambientcg", "asset_id": asset_id, "attribute": dl["attribute"], "maps": {}}

    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.namelist():
            low = member.lower()
            if not (low.endswith(".jpg") or low.endswith(".png")):
                continue
            target = None
            mode = "RGB"
            if "_color." in low:
                target, mode = "color.png", "RGB"
            elif "_normalgl." in low:
                target, mode = "normal_gl.png", "RGB"
            elif "_roughness." in low:
                target, mode = "roughness.png", "L"
            elif "_ambientocclusion." in low:
                target, mode = "ao.png", "L"
            elif "_metalness." in low:
                target, mode = "metallic.png", "L"
            elif "_displacement." in low:
                target, mode = "displacement.png", "L"
            if target:
                tmp_ext = Path(member).suffix
                raw_p = slot_dir / f"raw_{target[:-4]}{tmp_ext}"
                with zf.open(member) as src, open(raw_p, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                Image.open(raw_p).convert(mode).save(slot_dir / target)
                meta["maps"][target[:-4]] = str(slot_dir / target)
    zpath.unlink(missing_ok=True)
    # Displacement / Height map (for true POM!)
    k, fmt, url = pick_url(["Displacement", "disp", "Height"])
    if url:
        raw_p = slot_dir / f"raw_displacement.{fmt}"
        curl_download(url, raw_p)
        Image.open(raw_p).convert("L").save(slot_dir / "displacement.png")
        meta["maps"]["displacement"] = str(slot_dir / "displacement.png")

    (slot_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"  [ACG downloaded] {asset_id} ({dl['attribute']}) -> {slot_dir} ({list(meta['maps'].keys())})", flush=True)


def download_polyhaven_hdri(asset_id: str, out_dir: Path, res: str = "4k"):
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{asset_id}_{res}.hdr"
    if dest.exists() and dest.stat().st_size > 100000:
        print(f"  [HDRI cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    files = curl_json(POLYHAVEN_FILES_URL.format(asset_id=asset_id))
    hdri = files.get("hdri", {})
    url = hdri.get(res, {}).get("hdr", {}).get("url")
    if not url:
        raise RuntimeError(f"No {res} .hdr download found for Poly Haven HDRI {asset_id}")
    curl_download(url, dest, timeout=240)
    print(f"  [HDRI downloaded] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser(description="Fetch CC0 PBR scans & HDRIs from Poly Haven & ambientCG via curl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_s = sub.add_parser("search", help="Query APIs and save preview thumbnails")
    p_s.add_argument("--out", type=Path, default=DEFAULT_OUT)

    p_d = sub.add_parser("download", help="Download selected 2K CC0 PBR maps")
    p_d.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p_d.add_argument("--spec", action="append", required=True,
                     help="slot=provider:asset_id (e.g. dirt=polyhaven:brown_mud_leaves_01 or painted_metal=ambientcg:PaintedMetal004)")

    p_h = sub.add_parser("download-hdri", help="Download locked 4K CC0 Poly Haven HDRIs")
    p_h.add_argument("--out", type=Path, default=ROOT / "assets" / "hdri_cc0")
    p_h.add_argument("--res", default="4k")
    p_h.add_argument("--id", dest="ids", action="append", required=True, help="Poly Haven HDRI asset ID")
    args = ap.parse_args()

    if args.cmd == "search":
        search_previews(args.out)
    elif args.cmd == "download":
        for item in args.spec:
            slot, rhs = item.split("=", 1)
            provider, aid = rhs.split(":", 1)
            slot_dir = args.out / slot
            if provider == "polyhaven":
                download_polyhaven(aid, slot_dir)
            elif provider == "ambientcg":
                download_ambientcg(aid, slot_dir)
            else:
                raise ValueError(f"Unknown provider: {provider}")
    elif args.cmd == "download-hdri":
        for aid in args.ids:
            download_polyhaven_hdri(aid, args.out, res=args.res)


if __name__ == "__main__":
    main()
