# Modified for GenFusion360. See licenses/.
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def quat_mul(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """wxyz Hamilton product q * r (broadcast)."""
    w1, x1, y1, z1 = q.unbind(-1)
    w2, x2, y2, z2 = r.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        -1,
    )


def rot_to_quat(R: torch.Tensor) -> torch.Tensor:
    m = R
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = torch.sqrt(t + 1.0) * 2
        return torch.stack(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    i = int(torch.argmax(torch.stack([m[0, 0], m[1, 1], m[2, 2]])))
    if i == 0:
        s = torch.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return torch.stack(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    if i == 1:
        s = torch.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return torch.stack(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    s = torch.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return torch.stack([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def unbatch(splats: dict) -> dict:
    out = {}
    for k, v in splats.items():
        if isinstance(v, (list, tuple)):
            v = v[0]
        if not isinstance(v, torch.Tensor):
            continue
        nd = {"means": 2, "quats": 2, "scales": 2, "opacities": 1, "sh": 3, "sigma": 2}.get(k)
        if nd is not None and v.ndim == nd + 1 and v.shape[0] == 1:
            v = v[0]
        out[k] = v.float()
    return out


def similarity(splats: dict, R: torch.Tensor, t: torch.Tensor, s: float) -> dict:
    """x -> s R x + t on Gaussians: means, scales (x s), quats (R *), degree-1 SH (rotated like a vector)."""
    out = dict(splats)
    out["means"] = splats["means"] @ R.T * s + t
    out["scales"] = splats["scales"] * s
    qR = rot_to_quat(R).to(splats["quats"])
    out["quats"] = F.normalize(quat_mul(qR[None], F.normalize(splats["quats"], dim=-1)), dim=-1)
    sh = splats["sh"].clone()
    if (
        sh.shape[1] >= 4
    ):  # l=1 basis: Y1,-1 ~ -y, Y1,0 ~ z, Y1,1 ~ -x  ->  v = (-c3, -c1, c2) is a world vector
        c1, c2, c3 = sh[:, 1], sh[:, 2], sh[:, 3]
        v = torch.stack([-c3, -c1, c2], -1)  # [N, 3(ch), 3(xyz)] after stacking on the last dim per channel
        v = v @ R.T
        sh[:, 1], sh[:, 2], sh[:, 3] = -v[..., 1], v[..., 2], -v[..., 0]
    if sh.shape[1] > 4:
        raise ValueError("Expected degree-one SH coefficients")
    out["sh"] = sh
    return out


def write_gaussians_ply(path: Path, means, scales, quats_wxyz, opacities, sh) -> int:
    """INRIA 3DGS / SuperSplat PLY. ``sh`` [N, K, 3] (DC first), ``opacities`` in (0, 1), ``scales`` linear."""
    means, scales, quats = (np.asarray(a, np.float32) for a in (means, scales, quats_wxyz))
    opac = np.asarray(opacities, np.float32).reshape(-1)
    sh = np.asarray(sh, np.float32)
    keep = (
        np.isfinite(means).all(1)
        & np.isfinite(scales).all(1)
        & np.isfinite(quats).all(1)
        & np.isfinite(sh).all((1, 2))
        & np.isfinite(opac)
        & (scales > 0).all(1)
        & (opac > 1e-4)
    )
    opac = np.clip(opac, 1e-6, 1 - 1e-6)
    n = int(keep.sum())
    rest_count = (sh.shape[1] - 1) * 3
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [
        f"f_rest_{i}" for i in range(rest_count)
    ]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = (
        [
            "ply",
            "format binary_little_endian 1.0",
            "comment GenFusion360 world-space Gaussians",
            f"element vertex {n}",
        ]
        + [f"property float {c}" for c in names]
        + ["end_header", ""]
    )
    with path.open("wb") as f:
        f.write("\n".join(header).encode("ascii"))
        # Bound export scratch memory for multi-million-Gaussian scenes.
        for start in range(0, len(means), 65536):
            sl = slice(start, start + 65536)
            mask = keep[sl]
            m, s, q, o, h = means[sl][mask], scales[sl][mask], quats[sl][mask], opac[sl][mask], sh[sl][mask]
            count = len(m)
            if not count:
                continue
            rest = h[:, 1:].transpose(0, 2, 1).reshape(count, rest_count)
            cols = [
                m,
                np.zeros((count, 3), np.float32),
                h[:, 0],
                rest,
                np.log(o / (1 - o))[:, None],
                np.log(np.maximum(s, 1e-9)),
                q,
            ]
            mat = np.concatenate(cols, 1).astype("<f4")
            f.write(mat.tobytes())
    return n
