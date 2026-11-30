"""Compare paired fast-pan readbacks by motion and visibility, and export ranked crops."""

import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from metrics import read
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CROP = 96
BANDS = ["<2", "2–<8", "8–<24", "≥24"]
HISTORY = ["Accepted", "Rejected in view", "Entered view"]


def projection(depth, matrix):
    """Reproject the captured output depth as in inputs() in reconstruction.wgsl."""
    h, w = depth.shape
    u = (np.arange(w, dtype="f4") + 0.5) / w
    v = (np.arange(h, dtype="f4")[:, None] + 0.5) / h
    x = (2 * u - 1) * depth
    y = (1 - 2 * v) * depth
    z = (120 / 119.9 - np.where(depth >= 119.99, 0, (12 / 119.9) / depth)) * depth
    m = np.array(matrix, dtype="f4").reshape(4, 4).T

    def component(i):
        a, b, c, d = m[i]
        return a * x + b * y + c * z + d * depth

    old_w = component(3)
    inv = 0.5 / np.maximum(old_w, 0.001)
    old_u, old_v = 0.5 + component(0) * inv, 0.5 - component(1) * inv
    outside = (old_w <= 0) | (old_u < 0) | (old_u >= 1) | (old_v < 0) | (old_v >= 1)
    return np.hypot((old_u - u) * w, (old_v - v) * h), outside


def anchors(length):
    return np.unique(np.r_[np.arange(0, length - CROP + 1, CROP // 2), length - CROP])


def crop_means(values, xs, ys):
    # A summed-area table scores every candidate on the same RGB pixels.
    sums = np.pad(values.cumsum(0, dtype="f8").cumsum(1), ((1, 0), (1, 0)))
    x, y = np.meshgrid(xs, ys)
    return (
        sums[y + CROP, x + CROP] - sums[y, x + CROP] - sums[y + CROP, x] + sums[y, x]
    ) / CROP**2


@torch.inference_mode()
def run(device):
    metric = lpips.LPIPS(net="squeeze", version="0.1", spatial=True).eval().to(device)

    def spatial_map(rgb, target):
        image = (
            torch.from_numpy(rgb[:, :, :3])
            .permute(2, 0, 1)[None]
            .contiguous()
            .to(device)
        )
        return metric(image, target, normalize=True)[0, 0].cpu().numpy()

    folder = ROOT / ".work/eval/pan"
    meta = json.loads((folder / "meta.json").read_text())
    w, h = meta["w"], meta["h"]
    xs, ys = anchors(w), anchors(h)
    totals = np.zeros((len(BANDS) * len(HISTORY), 7), dtype="f8")
    records, best = [], {}
    for i, sample in enumerate(meta["meta"], meta["first"]):
        _, gt, unet, _, debug, fixed = [
            a[0].permute(1, 2, 0).numpy()
            for a in read(folder / f"{i}.bin", w, h, "cpu")
        ]
        depth = unet[:, :, 3]
        assert np.array_equal(depth, fixed[:, :, 3])
        fg = depth < 119
        motion, outside = projection(depth, sample["m"])
        # The stored GPU magnitude is quantized to UNORM8 and saturates at 24 px.
        codes = np.rint(np.minimum(motion / 24, 1) * 255)
        assert np.max(np.abs(codes - np.rint(debug[:, :, 2] * 255))) <= 1
        rejected = debug[:, :, 0] > 0.5
        history = np.where(rejected, np.where(outside, 2, 1), 0)
        band = np.searchsorted([2, 8, 24], motion, side="right")
        group = (band * len(HISTORY) + history)[fg]
        fixed_err, net_err = [
            np.abs(img[:, :, :3] - gt[:, :, :3]).mean(2) for img in (fixed, unet)
        ]
        target = (
            torch.from_numpy(gt[:, :, :3])
            .permute(2, 0, 1)[None]
            .contiguous()
            .to(device)
        )
        fixed_map, net_map = (spatial_map(img, target) for img in (fixed, unet))
        delta = fixed_err - net_err
        frame = np.stack(
            [
                np.bincount(
                    group, weights=None if z is None else z[fg], minlength=len(totals)
                )
                for z in (
                    None,
                    fixed_err,
                    net_err,
                    delta > 0,
                    delta == 0,
                    fixed_map,
                    net_map,
                )
            ],
            axis=1,
        )
        assert int(frame[:, 0].sum()) == int(fg.sum())
        totals += frame
        records.append(frame)
        gain = crop_means(delta, xs, ys)
        foreground = crop_means(fg, xs, ys) >= 0.90
        accepted = crop_means(fg & ~rejected, xs, ys)
        in_view_rejected = crop_means(fg & (history == 1), xs, ys)
        slow = crop_means(fg & ~rejected & (motion < 2), xs, ys)
        for key, eligible, ranking in (
            ("accepted", foreground & (accepted >= 0.95), gain),
            ("slow", slow >= 0.95, gain),
            ("perceptual", foreground, crop_means(fixed_map - net_map, xs, ys)),
            ("rejected", foreground & (in_view_rejected >= 0.25), gain),
            ("fixed", foreground, -gain),
        ):
            if not eligible.any():
                continue
            row, col = np.unravel_index(
                np.argmax(np.where(eligible, ranking, -np.inf)), gain.shape
            )
            score = ranking[row, col]
            if key in best and score <= best[key][0]:
                continue
            x, y = int(xs[col]), int(ys[row])
            cut = np.s_[y : y + CROP, x : x + CROP]
            info = dict(
                id=key,
                frame=i,
                x=x,
                y=y,
                size=CROP,
                fixedL1=float(fixed_err[cut].mean(dtype="f8")),
                unetL1=float(net_err[cut].mean(dtype="f8")),
                fixedSpatialLPIPS=float(fixed_map[cut].mean(dtype="f8")),
                unetSpatialLPIPS=float(net_map[cut].mean(dtype="f8")),
                rejectedFixedL1=float(
                    fixed_err[cut][(history[cut] == 1) & fg[cut]].mean()
                )
                if in_view_rejected[row, col]
                else None,
                rejectedUnetL1=float(net_err[cut][(history[cut] == 1) & fg[cut]].mean())
                if in_view_rejected[row, col]
                else None,
                foreground=float(fg[cut].mean()),
                rejectedInView=float(in_view_rejected[row, col]),
                enteredView=float(((history[cut] == 2) & fg[cut]).mean()),
                medianMotion=float(np.median(motion[cut][fg[cut]])),
            )
            rgb = [
                np.rint(img[cut][:, :, :3].clip(0, 1) * 255).astype("u1")
                for img in (gt, fixed, unet)
            ]
            # Signed error difference, with equal scaling for either winner.
            strength = np.minimum(np.abs(delta[cut]) / 0.025, 1)[:, :, None]
            color = np.where(delta[cut][:, :, None] > 0, [134, 207, 0], [198, 143, 255])
            rgb.append(np.rint(strength * color).astype("u1"))
            best[key] = (score, info, rgb)

    rows = []
    for j, (count, fixed_sum, net_sum, wins, ties, fixed_lpips, net_lpips) in enumerate(
        totals
    ):
        present = [f[j] for f in records if f[j, 0]]
        rows.append(
            dict(
                motion=BANDS[j // 3],
                history=HISTORY[j % 3],
                pixels=int(count),
                fixedL1=fixed_sum / count if count else None,
                unetL1=net_sum / count if count else None,
                fixedSpatialLPIPS=fixed_lpips / count if count else None,
                unetSpatialLPIPS=net_lpips / count if count else None,
                unetWinPixels=int(wins),
                tiedPixels=int(ties),
                unetWinFrames=sum(int(f[2] < f[1]) for f in present),
                frames=len(present),
            )
        )
    examples = []
    for key, (_, info, rgb) in best.items():
        Image.fromarray(np.concatenate(rgb, axis=1)).save(
            ROOT / f"media/pan-{key}.webp", lossless=True, method=6
        )
        examples.append(info)
    result = dict(
        scene="Meridian Court",
        path="pan",
        seed=meta["seed"],
        width=w,
        height=h,
        firstFrame=meta["first"],
        frames=len(records),
        motionUnit="output pixels/frame",
        foregroundPixels=int(totals[:, 0].sum()),
        rows=rows,
        examples=examples,
    )
    (ROOT / "results/fast-pan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    run(parser.parse_args().device)
