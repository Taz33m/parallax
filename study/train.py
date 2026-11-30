import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from model import Reconstruction, ssim

ROOT = Path(__file__).resolve().parents[1]


def clips():
    seqs = []
    for path in sorted((ROOT / ".work/train").glob("*.json")):
        info = json.loads(path.read_text())
        if info["scene"] not in (0, 1, 2):
            raise ValueError("Unexpected scene in training split")
        h, w = info["h"], info["w"]
        n = w * h * 2
        data = np.memmap(path.with_suffix(".bin"), np.uint8, "r").reshape(
            -1, n + w * h * 4
        )
        low = data[:, :n].copy().view("<f2").reshape(-1, h // 2, w // 2, 4).astype("f4")
        gt = data[:, n:].reshape(-1, h, w, 4)[:, :, :, :3].astype("f4") / 255
        seqs.append(
            tuple(
                torch.from_numpy(a)
                for a in (
                    low.transpose(0, 3, 1, 2),
                    gt.transpose(0, 3, 1, 2),
                    np.asarray([f["phase"] for f in info["meta"]], np.float32),
                    np.asarray([f["m"] for f in info["meta"]], np.float32),
                )
            )
        )
    if len(seqs) != 15:
        raise ValueError("Run browser.py capture for all 15 training sequences first")
    return seqs


def train(seqs, name, steps, device):
    random.seed(319)
    torch.manual_seed(319)
    model = Reconstruction(name != "spatial", fixed=name == "fixed").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    start = time.time()
    log = []
    for i in range(steps):
        # Sample consecutive frames jointly and retain recurrent gradients across the clip.
        pairs = [
            (s := random.choice(seqs), random.randrange(s[0].size(0) - 4 + 1))
            for _ in range(2)
        ]
        low, target, phase, mat = [
            torch.stack([s[k][j : j + 4] for s, j in pairs]).to(device)
            for k in range(4)
        ]
        prev = None
        loss = 0
        for j in range(4):
            out, uv, valid = model(low[:, j], phase[:, j], mat[:, j], prev)
            rgb = out[:, :3]
            gt = target[:, j]
            loss = loss + F.l1_loss(rgb, gt) + 0.18 * (1 - ssim(rgb, gt))
            if j:
                warp = lambda x: F.grid_sample(
                    x, uv * 2 - 1, padding_mode="border", align_corners=False
                )
                # Match reference deltas even for the independently trained spatial ablation.
                mask = ((uv >= 0) & (uv < 1)).all(-1)[:, None]
                loss = (
                    loss
                    + 0.65
                    * (
                        (rgb - warp(prev[:, :3]) - gt + warp(target[:, j - 1])).abs()
                        * mask
                    ).mean()
                )
            prev = out
        opt.zero_grad()
        (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 0.00012 + 0.00088 * (
            0.5 + 0.5 * math.cos(math.pi * i / steps)
        )
        if name == "fixed":
            opt.param_groups[0]["lr"] *= 75
        opt.step()
        if i % 20 == 0 or i == steps - 1:
            row = dict(step=i + 1, loss=float(loss.detach().cpu()) / 4)
            log.append(row)
            print(
                name,
                row,
                round(time.time() - start, 1),
                flush=True,
            )
    model.export(ROOT / "models")
    return dict(
        steps=steps, device=str(device), seconds=time.time() - start, checkpoints=log
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fixed-only", action="store_true")
    args = ap.parse_args()
    seqs = clips()
    reports = {
        name: train(seqs, name, args.steps, args.device)
        for name in (["fixed"] if args.fixed_only else ["temporal", "spatial", "fixed"])
    }
    if args.fixed_only and (ROOT / "results/training.json").exists():
        reports = json.loads((ROOT / "results/training.json").read_text()) | reports
    (ROOT / "results/training.json").write_text(json.dumps(reports, indent=2) + "\n")
