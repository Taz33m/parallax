"""Score the actual WGSL readbacks; all baselines see identical jitter and noise."""

import argparse
import json
import math
from pathlib import Path

import lpips
import numpy as np
import torch
from model import ssim
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Bilinear", "Lanczos-3", "Spatial U-Net", "Fixed temporal", "Temporal U-Net"]


def resize_axis(img, pos, axis, kernel):
    # pos uses sample centers at integer indices. Extend boundary samples.
    base = pos.floor().long()
    result = 0
    total = 0
    taps = range(0, 2) if kernel == "bilinear" else range(-2, 4)
    for tap in taps:
        delta = pos - (base + tap)
        wt = (
            (1 - delta.abs()).clamp_min(0)
            if kernel == "bilinear"
            else torch.sinc(delta) * torch.sinc(delta / 3) * (delta.abs() < 3)
        )
        shape = [1] * img.ndim
        shape[axis] = -1
        wt = wt.reshape(shape)
        result = (
            result
            + img.index_select(axis, (base + tap).clamp(0, img.size(axis) - 1)) * wt
        )
        total = total + wt
    return result / total


def baseline(img, phase, kernel):
    _, _, h, w = img.shape
    pos = lambda n, j: (torch.arange(2 * n, device=img.device) + 0.5) * 0.5 + j - 0.5
    return resize_axis(
        resize_axis(img, pos(w, phase[0]), 3, kernel), pos(h, phase[1]), 2, kernel
    ).clamp(0, 1)


def read(path, w, h, device):
    blob = np.memmap(path, "u1", "r")
    offset = 0

    def take(nh, nw, dtype):
        nonlocal offset
        size = nh * nw * 4 * np.dtype(dtype).itemsize
        arr = blob[offset : offset + size].view(dtype).reshape(nh, nw, 4).astype("f4")
        offset += size
        if dtype == "u1":
            arr /= 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    buffers = [
        take(h // 2, w // 2, "<f2"),
        take(h, w, "u1"),
        take(h, w, "<f2"),
        take(h, w, "<f2"),
        take(h, w, "u1"),
        take(h, w, "<f2"),
    ]
    if offset != len(blob):
        raise ValueError("Invalid frame byte count")
    return buffers


def score(device):
    perceptual = lpips.LPIPS(net="squeeze", version="0.1").eval().to(device)
    data = []
    paths = []
    regions = {
        k: {"pixels": 0, "absoluteSum": 0.0}
        for k in ("depthAccepted", "depthRejected", "belowHalfPixel", "overEightPixels")
    }
    for path in ["static", "orbit", "pan"]:
        folder = ROOT / ".work/eval" / path
        info = json.loads((folder / "meta.json").read_text())
        paths.append({k: v for k, v in info.items() if k != "meta"})
        prev = None
        for j, meta in enumerate(info["meta"]):
            w, h = info["w"], info["h"]
            t = info["first"] + j
            lo, ref, tmp, sp, debug, fixed = read(folder / f"{t}.bin", w, h, device)
            gt = ref[:, :3]
            pred = [
                baseline(lo[:, :3], meta["phase"], k) for k in ("bilinear", "lanczos")
            ] + [sp[:, :3], fixed[:, :3], tmp[:, :3]]
            foreground = tmp[:, 3:] < 119
            error = (tmp[:, :3] - gt).abs().mean(1, keepdim=True)
            for label, region in zip(
                regions,
                (
                    debug[:, :1] < 0.5,
                    debug[:, :1] > 0.5,
                    debug[:, 2:3] <= 5 / 255,
                    debug[:, 2:3] > 8 / 24,
                ),
            ):
                mask_region = region & foreground
                regions[label]["pixels"] += int(mask_region.sum().item())
                regions[label]["absoluteSum"] += float(
                    (error * mask_region).sum().item()
                )
            count = 0
            if prev:
                # B stores |flow| / 24 in UNORM8. Values 0..5 correspond to <0.518 px.
                mask = (
                    (debug[:, 2:3] <= 5 / 255)
                    & (debug[:, 0:1] < 0.5)
                    & (tmp[:, 3:] < 119)
                    & ((gt - prev[0]).abs().amax(1, keepdim=True) <= 2.01 / 255)
                )
                count = int(mask.sum().item())
            rejected = foreground & (debug[:, :1] > 0.5)
            rejected_count = int(rejected.sum().item())
            for i, (name, img) in enumerate(zip(NAMES, pred)):
                mse = (gt - img).square().mean().item()
                row = dict(
                    path=path,
                    frame=t,
                    method=name,
                    psnr=-10 * math.log10(max(mse, 1e-12)),
                    ssim=ssim(img, gt).item(),
                    lpips=perceptual(
                        img.contiguous(), gt.contiguous(), normalize=True
                    ).item(),
                    rejectedPixels=rejected_count,
                    rejectedSum=((img - gt).abs().mean(1, keepdim=True) * rejected)
                    .sum()
                    .item(),
                    staticPixels=count,
                    absoluteSum=((img - prev[1][i]).abs().mean(1, keepdim=True) * mask)
                    .sum()
                    .item()
                    if count
                    else 0,
                )
                if not all(
                    np.isfinite(v)
                    for v in [
                        row["psnr"],
                        row["ssim"],
                        row["lpips"],
                        row["absoluteSum"],
                    ]
                ):
                    raise ValueError(f"Non-finite metric: {path} frame {t} {name}")
                data.append(row)
            prev = (gt, pred)
            if path == "pan" and j == 12:
                comparison = pred[-1].clone()
                comparison[:, :, :, : w // 2] = fixed[:, :3, :, : w // 2]
                pixels = (
                    (comparison[0].permute(1, 2, 0) * 255)
                    .round()
                    .clamp(0, 255)
                    .byte()
                    .cpu()
                    .numpy()
                )
                Image.fromarray(pixels).save(
                    ROOT / "media/meridian.webp", quality=89, method=6
                )
            if j % 8 == 0:
                print(path, t, flush=True)

    def aggregate(rows):
        out = {}
        for name in NAMES:
            seq = [r for r in rows if r["method"] == name]
            count = sum(r["staticPixels"] for r in seq)
            out[name] = {
                k: sum(r[k] for r in seq) / len(seq) for k in ["psnr", "ssim", "lpips"]
            }
            rejected_count = sum(r["rejectedPixels"] for r in seq)
            out[name].update(
                rejectedL1=sum(r["rejectedSum"] for r in seq) / rejected_count
                if rejected_count
                else None,
                instability=sum(r["absoluteSum"] for r in seq) / count
                if count
                else None,
                staticPixels=count,
            )
        return out

    result = dict(
        protocol=dict(
            geometry="Meridian Court",
            scene=3,
            clips=paths,
            lpips="SqueezeNet v0.1, native RGB",
        ),
        overall=aggregate(data),
        regions={
            k: dict(pixels=v["pixels"], l1=v["absoluteSum"] / v["pixels"])
            for k, v in regions.items()
        },
        byPath={
            p: aggregate([r for r in data if r["path"] == p])
            for p in ["static", "orbit", "pan"]
        },
    )
    (ROOT / "results/quality.json").write_text(json.dumps(result, indent=2) + "\n")
    (ROOT / "results/per-frame-quality.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    with torch.inference_mode():
        score(ap.parse_args().device)
