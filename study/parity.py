"""Compare a real browser readback with FP32 PyTorch using the exported half weights."""

import json
from pathlib import Path

import numpy as np
import torch
from model import Reconstruction

ROOT = Path(__file__).resolve().parents[1]


def load_export(name):
    model = Reconstruction(name != "spatial", fixed=name == "fixed")
    spec = json.loads((ROOT / f"models/{name}.json").read_text())
    flat = np.fromfile(ROOT / f"models/{name}.f16", "<f2").astype("f4")
    if model.fixed:
        model.logits.data.copy_(torch.from_numpy(flat))
        return model.eval()
    for layer, p in zip(model.layers, spec["layers"]):
        o, i = p["output"], p["input"]
        packed = flat[4 * p["weight"] : 4 * p["bias"]].reshape(
            o // 4, 3, 3, i // 4, 4, 4
        )
        layer.weight.data.copy_(
            torch.from_numpy(packed.transpose(0, 5, 3, 4, 1, 2).reshape(o, i, 3, 3))
        )
        layer.bias.data.copy_(torch.from_numpy(flat[4 * p["bias"] : 4 * p["bias"] + o]))
    return model.eval()


def check(scene, seed, name):
    model = load_export(name)
    prefix = f"{scene}-{seed}"
    meta = json.loads((ROOT / f".work/train/{prefix}.json").read_text())
    h, w = meta["h"], meta["w"]
    src = (
        np.memmap(ROOT / f".work/train/{prefix}.bin", np.uint8, "r")
        .reshape(-1, w * h * 6)[:, : w * h * 2]
        .copy()
    )
    low = torch.from_numpy(
        src.view("<f2").reshape(-1, h // 2, w // 2, 4).astype("f4")
    ).permute(0, 3, 1, 2)
    gpu = torch.from_numpy(
        np.fromfile(ROOT / f".work/parity/{prefix}-{name}.bin", "<f2")
        .reshape(-1, h, w, 4)
        .astype("f4")
    ).permute(0, 3, 1, 2)
    rows = []
    prev = None
    for t, frame in enumerate(gpu):
        m = meta["meta"][t]
        prev, _, _ = model(
            low[t : t + 1], torch.tensor([m["phase"]]), torch.tensor([m["m"]]), prev
        )
        delta = (prev[0, :3] - frame[:3]).abs()
        rows.append(
            {
                "model": name,
                "path": meta["path"],
                "frame": t,
                "mean_abs": delta.mean().item(),
                "p99_abs": torch.quantile(delta, 0.99).item(),
                "max_abs": delta.max().item(),
            }
        )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.no_grad():
        rows = [
            row
            for scene, seed in [(0, 11), (2, 93)]
            for name in ["temporal", "spatial", "fixed"]
            for row in check(scene, seed, name)
        ]
    print(
        "Worst frame mean and p99 absolute differences:",
        max(r["mean_abs"] for r in rows),
        max(r["p99_abs"] for r in rows),
    )
    assert (
        max(r["mean_abs"] for r in rows) < 0.0015
        and max(r["p99_abs"] for r in rows) < 0.008
    )
    (ROOT / "results/parity.json").write_text(json.dumps(rows, indent=2) + "\n")
