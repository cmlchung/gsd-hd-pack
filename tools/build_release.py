import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "manifest.json"
TEXTURES_DIR = ROOT / "textures"
DIST_DIR = ROOT / "dist"


def is_material_file(p: Path) -> bool:
    s = p.stem.lower()
    return s.endswith("_nrm") or s.endswith("_mat") or s.endswith("-nrm") or s.endswith("-mat")


def main():
    parser = argparse.ArgumentParser(description="Package textures/ into a release zip for gsd-hd-pack.")
    parser.add_argument("--half-res-nrm", action="store_true", default=True, help="Downscale >=1024px _nrm maps by 2x")
    parser.add_argument("--full-res-nrm", action="store_false", dest="half_res_nrm")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    version = str(manifest["version"]).strip()
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_zip = DIST_DIR / f"gsd-hd-pack-v{version}.zip"

    tex_files = sorted(
        p for p in TEXTURES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not tex_files:
        raise SystemExit(f"No texture files found under {TEXTURES_DIR}")

    total_uncompressed = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in tex_files:
            rel = p.relative_to(TEXTURES_DIR).as_posix()
            if args.half_res_nrm and is_material_file(p) and p.suffix.lower() == ".png":
                im = Image.open(p)
                if im.width >= 1024 or im.height >= 1024:
                    im = im.resize((max(256, im.width // 2), max(256, im.height // 2)), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="PNG", optimize=True)
                data = buf.getvalue()
            else:
                data = p.read_bytes()
            total_uncompressed += len(data)
            zf.writestr(rel, data)
            print(f"  + {rel} ({len(data) / 1024:.1f} KB)")

        pack_info = {
            "version": version,
            "name": manifest.get("name", "GSD HD Texture Pack"),
            "fileCount": len(tex_files),
            "coverage": manifest.get("coverage", []),
        }
        zf.writestr("pack_info.json", json.dumps(pack_info, indent=2).encode("utf-8"))

    sha256 = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"\nBuilt {out_zip} ({size_mb:.2f} MB, {len(tex_files)} textures)")
    print(f"SHA-256: {sha256}")


if __name__ == "__main__":
    main()
