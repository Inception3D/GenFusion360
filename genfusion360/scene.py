"""Portable scene records shared by training, inference and memory updates."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def matrix(value, size):
    x = np.asarray(value, dtype=np.float64)
    if x.shape != (size, size) or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite {size} x {size} matrix")
    if size == 4:
        r = x[:3, :3]
        if not (
            np.allclose(x[3], [0, 0, 0, 1], atol=1e-5)
            and np.allclose(r.T @ r, np.eye(3), atol=0.005)
            and np.linalg.det(r) > 0
        ):
            raise ValueError("Expected a rigid camera-to-world transform with a right-handed rotation")
    elif x[0, 0] <= 0 or x[1, 1] <= 0 or not np.allclose(x[2], [0, 0, 1]):
        raise ValueError("Expected pinhole intrinsics in pixels with positive focal lengths")
    return x


@dataclass
class View:
    image: Path | None
    pose: np.ndarray | None
    k: np.ndarray | None
    erp: bool
    depth: Path | None = None
    z_depth: bool = False
    caption: str = ""

    @classmethod
    def parse(cls, data, root, *, target=False):
        if isinstance(data, list):
            data = {"c2w": data}
        if isinstance(data, str):
            data = {"image": data}
        if not isinstance(data, dict):
            raise ValueError("Expected a view object, image path or 4 x 4 target pose")
        projection = data.get("projection", "erp" if target and "K" not in data else "pinhole")
        if projection not in {"erp", "pinhole"}:
            raise ValueError("projection must be 'pinhole' or 'erp'")
        erp = projection == "erp"
        pose = matrix(data["c2w"], 4) if "c2w" in data else None
        k = matrix(data["K"], 3) if "K" in data else None
        if erp and k is not None:
            raise ValueError("Omit K on equirectangular views")
        if not erp and (k is None) != (pose is None):
            raise ValueError("Pinhole calibration requires both c2w and K")
        if target and pose is None:
            raise ValueError("Every target needs a c2w matrix")
        image = (root / data["image"]).resolve() if data.get("image") else None
        if image is None and not target:
            raise ValueError("Every observation needs an image")
        depth = (root / data["depth"]).resolve() if data.get("depth") else None
        kind = data.get("depth_type", "range")
        if kind not in {"range", "z"} or (kind == "z" and erp):
            raise ValueError("Use radial 'range' for all views or optical-axis 'z' for pinhole cameras")
        if not isinstance(data.get("caption", ""), str):
            raise ValueError("A per-view caption must be a string")
        return cls(image, pose, k, erp, depth, kind == "z", data.get("caption", ""))

    def read(self):
        if self.image is None:
            raise ValueError("Training targets need RGB images")
        with Image.open(self.image) as src:
            rgb = np.array(ImageOps.exif_transpose(src).convert("RGB"))
        if self.erp and rgb.shape[1] != 2 * rgb.shape[0]:
            raise ValueError(f"Expected a complete 2:1 panorama at {self.image}")
        return rgb

    def record(self, root):
        entry = {"projection": "erp" if self.erp else "pinhole"}
        if self.image is not None:
            entry["image"] = os.path.relpath(self.image, root)
        if self.pose is not None:
            entry["c2w"] = self.pose.tolist()
        if self.k is not None:
            entry["K"] = self.k.tolist()
        if self.depth is not None:
            entry["depth"] = os.path.relpath(self.depth, root)
            entry["depth_type"] = "z" if self.z_depth else "range"
        if self.caption:
            entry["caption"] = self.caption
        return entry

    def landscape(self, image):
        """Rotate a portrait pinhole view with its calibration."""
        if self.erp or image.shape[0] <= image.shape[1]:
            return self, image
        h = image.shape[0]
        pose = self.pose.copy()
        pose[:3, :3] = pose[:3, :3] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        k = np.array([[self.k[1, 1], 0, h - self.k[1, 2]], [0, self.k[0, 0], self.k[0, 2]], [0, 0, 1.0]])
        return replace(self, pose=pose, k=k), np.ascontiguousarray(np.rot90(image, -1))


@dataclass
class Scene:
    observations: list[View]
    targets: list[View]
    caption: str = ""
    dataset: str = "custom"
    synthetic: bool = True

    @classmethod
    def parse(cls, data, root):
        if "observations" not in data:
            raise ValueError("Expected 'observations' in the scene record")
        if not isinstance(data.get("caption", ""), str) or not isinstance(data.get("synthetic", True), bool):
            raise ValueError("caption must be a string and synthetic must be a boolean")
        obs = [View.parse(x, root) for x in data["observations"]]
        goals = [View.parse(x, root, target=True) for x in data.get("targets", [])]
        return cls(
            obs, goals, data.get("caption", ""), data.get("dataset", "custom"), data.get("synthetic", True)
        )

    @classmethod
    def load(cls, path, *, erp=False):
        path = Path(path).resolve()
        if path.is_dir():
            photos = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
            if not photos:
                raise ValueError(f"No images found in {path}")
            return cls([View(p, None, None, erp) for p in photos], [])
        if path.suffix.lower() in _IMAGE_SUFFIXES:
            return cls([View(path, None, None, erp)], [])
        return cls.parse(json.loads(path.read_text()), path.parent)

    def save(self, path, *, retained=None):
        data = {
            "observations": [v.record(path.parent) for v in self.observations],
            "targets": [v.record(path.parent) for v in self.targets],
            "caption": self.caption,
        }
        if self.dataset != "custom":
            data["dataset"] = self.dataset
        if not self.synthetic:
            data["synthetic"] = False
        if retained:
            data["retained"] = {i: v.record(path.parent) for i, v in retained.items()}
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def default_targets(photos, count):
    """Use actual source poses with a greedy spread of camera centers."""
    if not photos or count < 1:
        raise ValueError("Choose a positive number of target cameras")
    centers = np.stack([v.pose[:3, 3] for v in photos])
    ids = [0]
    while len(ids) < min(len(photos), count):
        d = np.linalg.norm(centers[:, None] - centers[ids], axis=-1).min(axis=1)
        if d.max() < 1e-6:
            break
        ids.append(int(d.argmax()))
    return [View(None, photos[i].pose.copy(), None, True) for i in ids]
