"""The trainable coefficient field and its differentiable full-resolution resolve."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

STRIDE = 16


class Reconstruction(nn.Module):
    def __init__(self, temporal=True, fixed=False):
        super().__init__()
        self.temporal = temporal
        self.fixed = fixed
        if fixed:
            self.logits = nn.Parameter(torch.tensor([0.1, 0.0, 1.35, 0.0]))
            return
        # (in, out, stride). The decoder concatenates the matching encoder skip.
        specs = [
            (12, 16, 2),
            (16, 32, 2),
            (32, 64, 2),
            (64, 128, 2),
            (128, 192, 1),
            (192, 128, 1),
            (192, 64, 1),
            (96, 32, 1),
            (48, 16, 1),
            (28, 4, 1),
        ]
        self.layers = nn.ModuleList(nn.Conv2d(i, o, 3, s, 1) for i, o, s in specs)
        nn.init.normal_(self.layers[-1].weight, std=0.006)
        self.layers[-1].bias.data.copy_(torch.tensor([0.1, 0.0, 1.35, 0.0]))

    def field(self, x):
        if self.fixed:
            return self.logits.view(1, 4, 1, 1).expand(
                x.size(0), 4, x.size(2), x.size(3)
            )
        skips = [x]
        for i, layer in enumerate(self.layers):
            if i >= 6:
                skip = skips[9 - i]
                x = torch.cat(
                    [
                        x.repeat_interleave(2, 2).repeat_interleave(2, 3)[
                            :, :, : skip.size(2), : skip.size(3)
                        ],
                        skip,
                    ],
                    1,
                )
            x = layer(x)
            if i != 9:
                x = F.relu(x)
            if i < 4:
                skips.append(x)
        return x

    def forward(self, low, phase, matrix, previous=None):
        b, _, lh, lw = low.shape
        h, w = lh * 2, lw * 2
        y, x = torch.meshgrid(
            torch.arange(h, device=low.device),
            torch.arange(w, device=low.device),
            indexing="ij",
        )
        uv = torch.stack([(x + 0.5) / w, (y + 0.5) / h], -1)[None].expand(b, -1, -1, -1)
        sample_pixel = (torch.stack([x, y], -1) + 0.5)[None] * 0.5 + phase[
            :, None, None, :
        ]
        sample_uv = sample_pixel / low.new_tensor([lw, lh])

        def sample(tex, coords, mode="bilinear"):
            return F.grid_sample(
                tex,
                2 * coords - 1,
                mode=mode,
                padding_mode="border",
                align_corners=False,
            )

        # Both GPU and training use floor(uv*size) for the point depth and neighborhood center.
        ix = sample_pixel[..., 0].floor().long().clamp(0, lw - 1)
        iy = sample_pixel[..., 1].floor().long().clamp(0, lh - 1)

        def point(tex):
            return torch.gather(
                tex.flatten(2),
                2,
                (iy * lw + ix).flatten(1)[:, None].expand(-1, tex.size(1), -1),
            ).view(b, -1, h, w)

        cur = sample(low[:, :3], sample_uv)
        z = point(low[:, 3:])
        sky = z >= 119.99
        # A direction at infinity has no camera translation and approaches A in NDC.
        ndc_z = 120 / 119.9 - torch.where(sky[:, 0], 0.0, (12 / 119.9) / z[:, 0])
        clip = torch.stack(
            [2 * uv[..., 0] - 1, 1 - 2 * uv[..., 1], ndc_z, torch.ones_like(ndc_z)], -1
        ) * z.permute(0, 2, 3, 1)
        prev_clip = torch.bmm(clip.reshape(b, -1, 4), matrix.reshape(b, 4, 4)).view(
            b, h, w, 4
        )
        prev_w = prev_clip[..., 3:4]
        prev_uv = (
            prev_clip[..., :2] / prev_w.clamp_min(0.001) * low.new_tensor([0.5, -0.5])
            + 0.5
        )
        motion = (prev_uv - uv).permute(0, 3, 1, 2)
        if previous is None or not self.temporal:
            raw = torch.zeros_like(cur)
            valid = torch.zeros_like(z)
        else:
            raw = sample(previous[:, :3], prev_uv)
            prev_depth = sample(previous[:, 3:], prev_uv, "nearest")
            expected = prev_w.permute(0, 3, 1, 2)
            same_surface = torch.where(
                sky,
                prev_depth >= 119.99,
                (prev_depth - expected).abs() < (0.035 + 0.012 * expected),
            )
            valid = same_surface & (expected > 0)
            valid = (valid & ((prev_uv >= 0) & (prev_uv < 1)).all(-1)[:, None]).to(
                z.dtype
            )
        features = torch.cat(
            [
                cur,
                z / 120,
                (motion * 40).clamp(-1, 1),
                valid,
                phase[:, 0, None, None, None].expand_as(z),
                raw * valid,
                phase[:, 1, None, None, None].expand_as(z),
            ],
            1,
        )
        cy = (
            torch.arange((h + STRIDE - 1) // STRIDE, device=low.device) * STRIDE
            + STRIDE // 2
        )
        cx = (
            torch.arange((w + STRIDE - 1) // STRIDE, device=low.device) * STRIDE
            + STRIDE // 2
        )
        field = self.field(
            features.index_select(2, cy.clamp(max=h - 1)).index_select(
                3, cx.clamp(max=w - 1)
            )
        )
        field_uv = uv * low.new_tensor(
            [w / (STRIDE * field.size(3)), h / (STRIDE * field.size(2))]
        )
        s, sharp, hist, k = sample(field, field_uv).split(1, 1)
        rgb = F.pad(low[:, :3], (1, 1, 1, 1), mode="replicate")
        mean = F.avg_pool2d(rgb, 3, 1)
        var = (F.avg_pool2d(rgb.square(), 3, 1) - mean.square()).clamp_min(1e-6)
        mean, std = point(mean), point(var.sqrt())
        lower = torch.maximum(
            point(-F.max_pool2d(-rgb, 3, 1)), mean - (1 + 1.5 * k.sigmoid()) * std
        )
        upper = torch.minimum(
            point(F.max_pool2d(rgb, 3, 1)), mean + (1 + 1.5 * k.sigmoid()) * std
        )
        clipped = torch.minimum(torch.maximum(raw, lower), upper)
        flat = torch.exp(-12 * std.mean(1, keepdim=True))
        spatial = cur + (mean - cur) * (
            s.sigmoid() * flat - 0.55 * sharp.tanh() * (1 - flat)
        )
        out = torch.lerp(spatial, clipped, 0.96 * hist.sigmoid() * valid).clamp(0, 1)
        return torch.cat([out, z], 1), prev_uv, valid

    def export(self, folder):
        if self.fixed:
            logits = self.logits.detach().cpu().numpy().astype("<f2")
            logits.tofile(Path(folder) / "fixed.f16")
            (Path(folder) / "fixed.json").write_text(
                json.dumps(
                    dict(name="fixed", params=4, logits=logits.tolist()), indent=2
                )
                + "\n"
            )
            return
        name = "temporal" if self.temporal else "spatial"
        blob = []
        layers = []
        offset = 0
        for conv in self.layers:
            # GPU layout [outPack,ky,kx,inPack,inLane,outLane].
            weight = conv.weight.detach().cpu().numpy()
            o, i, _, _ = weight.shape
            packed = (
                weight.reshape(o // 4, 4, i // 4, 4, 3, 3)
                .transpose(0, 4, 5, 2, 3, 1)
                .flatten()
            )
            bias = conv.bias.detach().cpu().numpy()
            layers.append(
                dict(
                    input=i,
                    output=o,
                    stride=conv.stride[0],
                    weight=offset // 4,
                    bias=(offset + packed.size) // 4,
                )
            )
            blob.extend([packed, bias])
            offset += packed.size + bias.size
        Path(folder).mkdir(exist_ok=True)
        np.concatenate(blob).astype("<f2").tofile(Path(folder) / (name + ".f16"))
        (Path(folder) / (name + ".json")).write_text(
            json.dumps(
                dict(name=name, stride=STRIDE, params=offset, layers=layers), indent=2
            )
            + "\n"
        )


def ssim(x, y, window=11):
    # Valid Gaussian window, sigma 1.5, per-channel unit-range RGB.
    t = torch.arange(window, device=x.device, dtype=x.dtype) - (window - 1) / 2
    g = torch.exp(-0.5 * (t / 1.5) ** 2)
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(3, 1, window, window).contiguous()
    moments = F.conv2d(torch.cat([x, y, x * x, y * y, x * y]), k, groups=3)
    a, b, aa, bb, ab = moments.chunk(5)
    return (
        ((2 * a * b + 0.01**2) * (2 * (ab - a * b) + 0.03**2))
        / ((a * a + b * b + 0.01**2) * (aa + bb - a * a - b * b + 0.03**2))
    ).mean()
