import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def load_model(model_name: str, device: torch.device) -> RRDBNet:
    if model_name == "anime":
        pth = WEIGHTS_DIR / "RealESRGAN_x4plus_anime_6B.pth"
        net = RRDBNet(num_block=6)
    else:
        pth = WEIGHTS_DIR / "RealESRGAN_x4plus.pth"
        net = RRDBNet(num_block=23)
    state = torch.load(str(pth), map_location="cpu", weights_only=True)
    if "params_ema" in state:
        state = state["params_ema"]
    elif "params" in state:
        state = state["params"]
    net.load_state_dict(state, strict=True)
    net.eval().to(device)
    if device.type == "cuda":
        net.half()
    return net


def dilate_rgb_under_alpha(rgb: np.ndarray, alpha: np.ndarray, iters: int = 8) -> np.ndarray:
    """Bleed opaque edge colors into transparent pixels so 4x upscaling has zero dark halos."""
    out = rgb.copy()
    valid = alpha > 8
    if valid.all() or not valid.any():
        return out
    for _ in range(iters):
        if valid.all():
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            # Zero wrapped border
            if dy == 1:
                sv[0, :] = False
            elif dy == -1:
                sv[-1, :] = False
            if dx == 1:
                sv[:, 0] = False
            elif dx == -1:
                sv[:, -1] = False
            acc += sr * sv[..., None]
            cnt += sv
        fill = (~valid) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = (acc[fill] / cnt[fill, None]).astype(np.float32)
        valid[fill] = True
    return out


@torch.no_grad()
def run_net_tiled(net: RRDBNet, arr_hwc: np.ndarray, device: torch.device, tile: int = 384, pad: int = 16) -> np.ndarray:
    h, w, _ = arr_hwc.shape
    scale = 4
    if h <= tile and w <= tile:
        t = torch.from_numpy(arr_hwc).permute(2, 0, 1).unsqueeze(0).to(device)
        if device.type == "cuda":
            t = t.half()
        out = net(t).float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
        return out

    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0 = max(0, y - pad)
            x0 = max(0, x - pad)
            y1 = min(h, y + tile + pad)
            x1 = min(w, x + tile + pad)
            patch = arr_hwc[y0:y1, x0:x1]
            t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
            if device.type == "cuda":
                t = t.half()
            res = net(t).float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
            oy0, ox0 = (y - y0) * scale, (x - x0) * scale
            oy1 = oy0 + min(tile, h - y) * scale
            ox1 = ox0 + min(tile, w - x) * scale
            out[y * scale : (y + min(tile, h - y)) * scale, x * scale : (x + min(tile, w - x)) * scale] = res[oy0:oy1, ox0:ox1]
    return out


def upscale_image(net: RRDBNet, src_path: Path, dst_path: Path, device: torch.device, max_dim: int = 2048):
    im = Image.open(src_path).convert("RGBA")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    rgb = arr[..., :3]
    alpha_u8 = np.asarray(im)[..., 3]
    has_alpha = bool((alpha_u8 < 252).any())

    if has_alpha:
        rgb_in = dilate_rgb_under_alpha(rgb, alpha_u8)
    else:
        rgb_in = rgb

    up_rgb = run_net_tiled(net, rgb_in, device)
    if has_alpha:
        alpha_f = (alpha_u8.astype(np.float32) / 255.0)[..., None]
        alpha_3 = np.repeat(alpha_f, 3, axis=2)
        up_a = run_net_tiled(net, alpha_3, device)[..., 0]
        # Keep exact hard-transparent regions crisp
        up_rgba = np.empty((up_rgb.shape[0], up_rgb.shape[1], 4), dtype=np.uint8)
        up_rgba[..., :3] = np.clip(up_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        up_rgba[..., 3] = np.clip(up_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out_im = Image.fromarray(up_rgba, mode="RGBA")
    else:
        out_im = Image.fromarray(np.clip(up_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")

    if out_im.width > max_dim or out_im.height > max_dim:
        scale = min(max_dim / out_im.width, max_dim / out_im.height)
        nw = max(8, int(round(out_im.width * scale)))
        nh = max(8, int(round(out_im.height * scale)))
        out_im = out_im.resize((nw, nh), Image.Resampling.LANCZOS)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(dst_path, optimize=True)
    return out_im.size, has_alpha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="anime", choices=["anime", "photo"])
    parser.add_argument("--max-dim", type=int, default=2048)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_model(args.model, device)
    out_dir = Path(args.out_dir)
    t0 = time.time()
    for f in args.files:
        p = Path(f)
        dst = out_dir / p.name
        sz, alpha = upscale_image(net, p, dst, device, max_dim=args.max_dim)
        print(f"  [{args.model}] {p.name} -> {sz[0]}x{sz[1]} (alpha={alpha})")
    print(f"Done {len(args.files)} file(s) on {device} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
