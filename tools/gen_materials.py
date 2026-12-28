import argparse
import os
import numpy as np
from PIL import Image, ImageFilter


def blur_np(arr: np.ndarray, radius: float) -> np.ndarray:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(img, dtype=np.float32) / 255.0


def sobel_grad(h: np.ndarray):
    p = np.pad(h, 1, mode="edge")
    gx = (
        (p[0:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[0:-2, 0:-2] + 2.0 * p[1:-1, 0:-2] + p[2:, 0:-2])
    ) * 0.25
    gy = (
        (p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:])
    ) * 0.25
    return gx, gy


def generate_material_map(src_path: str, mode: str, half_res: bool = False) -> str:
    img = Image.open(src_path).convert("RGB")
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    l_fine = blur_np(luma, 0.9)
    l_med = blur_np(luma, 2.8)
    l_broad = blur_np(luma, 7.0)

    gx1, gy1 = sobel_grad(l_fine)
    gx2, gy2 = sobel_grad(l_med)
    gx3, gy3 = sobel_grad(l_broad)

    green_excess = g - np.maximum(r, b)
    is_grass = blur_np(np.clip((green_excess - 0.025) / 0.07, 0.0, 1.0), 2.0)

    local_var = np.abs(luma - l_med)
    smoothness = np.clip(1.0 - blur_np(local_var, 2.5) * 7.5, 0.0, 1.0)

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c
    cool_bias = np.clip((b - r + 0.03) / 0.12, 0.0, 1.0)
    # Exclude vivid blue sky/water panels packed inside architectural atlases from glass reflections
    is_vivid_blue = blur_np(np.clip((b - np.maximum(r, g) - 0.14) / 0.14, 0.0, 1.0), 2.0)

    if mode == "building":
        strength_fine, strength_med, strength_broad = 3.8, 5.4, 3.0
        dark_pane = np.clip((0.52 - luma) / 0.22, 0.0, 1.0)
        not_pitch_black = np.clip((luma - 0.03) / 0.07, 0.0, 1.0)
        neutral_or_cool = np.clip(1.0 - np.maximum(0.0, r - b - 0.04) * 5.0, 0.35, 1.0)
        glass_raw = dark_pane * not_pitch_black * neutral_or_cool * (0.45 + 0.55 * smoothness)
        glass_mask = np.clip(blur_np(glass_raw, 1.0) * 1.25, 0.0, 1.0) * (1.0 - is_grass) * (1.0 - is_vivid_blue)
        spec = np.clip(0.05 + glass_mask * 0.93, 0.0, 0.98) * (1.0 - is_grass) * (1.0 - is_vivid_blue)
        norm_damp = (1.0 - 0.45 * glass_mask) * (1.0 - is_vivid_blue)
    elif mode == "tower":
        strength_fine, strength_med, strength_broad = 3.0, 4.2, 2.4
        dark_pane = np.clip((0.52 - luma) / 0.24, 0.0, 1.0)
        glass_mask = np.clip(blur_np(dark_pane * (0.45 + 0.55 * cool_bias) * (0.45 + 0.55 * smoothness), 1.2) * 1.15, 0.0, 1.0) * (1.0 - is_vivid_blue)
        metal_sheen = np.clip((1.0 - sat * 3.0) * 0.34, 0.0, 0.34)
        spec = np.clip(np.maximum(metal_sheen, glass_mask * 0.95), 0.0, 0.98) * (1.0 - is_grass) * (1.0 - is_vivid_blue)
        norm_damp = (1.0 - 0.45 * glass_mask) * (1.0 - is_vivid_blue)
    elif mode == "metal":
        strength_fine, strength_med, strength_broad = 3.2, 4.4, 2.4
        spec = np.clip((0.35 + 0.35 * smoothness) * (1.0 - sat * 2.5), 0.12, 0.72)
        norm_damp = np.ones_like(luma)
    elif mode == "tarmac":
        strength_fine, strength_med, strength_broad = 3.6, 4.2, 2.2
        open_slab = np.clip((luma - 0.22) / 0.35, 0.0, 1.0)
        spec = np.clip(open_slab * 0.22 * (0.5 + 0.5 * smoothness), 0.0, 0.26)
        norm_damp = np.ones_like(luma)
    else:  # road_grass / terrain
        strength_fine, strength_med, strength_broad = 3.0, 3.8, 2.0
        asphalt = np.clip((0.52 - luma) / 0.22, 0.0, 1.0) * np.clip(1.0 - sat * 4.5, 0.0, 1.0)
        paint_mark = np.clip((luma - 0.72) / 0.20, 0.0, 1.0)
        spec = np.clip((asphalt * 0.24 + paint_mark * 0.20) * (1.0 - is_grass), 0.0, 0.30)
        norm_damp = 1.0 - 0.35 * is_grass

    nx = -(gx1 * strength_fine + gx2 * strength_med + gx3 * strength_broad) * norm_damp
    ny = -(gy1 * strength_fine + gy2 * strength_med + gy3 * strength_broad) * norm_damp
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    nx *= inv_len
    ny *= inv_len

    crevice_fine = np.clip((l_med - luma) * 3.8, 0.0, 1.0)
    crevice_broad = np.clip((l_broad - l_med) * 2.6, 0.0, 1.0)
    cavity = np.clip(1.0 - (0.36 * crevice_fine + 0.28 * crevice_broad), 0.48, 1.0)

    out = np.empty((luma.shape[0], luma.shape[1], 4), dtype=np.uint8)
    out[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(spec * 255.0, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(cavity * 255.0, 0, 255).astype(np.uint8)

    out_im = Image.fromarray(out, mode="RGBA")
    if half_res and out_im.width >= 512 and out_im.height >= 512:
        out_im = out_im.resize((out_im.width // 2, out_im.height // 2), Image.Resampling.LANCZOS)

    stem, _ = os.path.splitext(src_path)
    dst_path = f"{stem}_nrm.png"
    out_im.save(dst_path, optimize=True)
    return dst_path


def main():
    parser = argparse.ArgumentParser(description="Generate companion _nrm.png material maps.")
    parser.add_argument("files", nargs="+", help="Input HD albedo texture file(s)")
    parser.add_argument("--mode", default="building", choices=["building", "tower", "metal", "tarmac", "road_grass"])
    parser.add_argument("--half-res", action="store_true", help="Downscale _nrm.png by 2x for compact downloads")
    args = parser.parse_args()
    for f in args.files:
        dst = generate_material_map(f, args.mode, half_res=args.half_res)
        print(f"Wrote {dst}")


if __name__ == "__main__":
    main()
