"""Global 3DGS weights and standalone training snapshots."""

from safetensors import safe_open

GLOBAL3DGS = "global3dgs.safetensors"


def load_component(path, component):
    """Read just one component from Global 3DGS, or a standalone stage export."""
    prefix = component + "."
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = f.keys()
        if any(k.startswith(("geometry.", "gaussians.")) for k in keys):
            keys = [k for k in keys if k.startswith(prefix)]
            if not keys:
                raise ValueError(f"{path} has no {component} weights")
        return {k.removeprefix(prefix): f.get_tensor(k) for k in keys}


def save_global3dgs(path, geometry, head, step):
    """Keep the full geometry checkpoint, including priors disabled during head training."""
    from safetensors.torch import save_file

    state = {"geometry." + k: v for k, v in load_component(geometry, "geometry").items()}
    state.update({"gaussians." + k: v for k, v in head.items()})
    tmp = path.with_suffix(".tmp")
    save_file(state, tmp, metadata={"format": "pt", "gaussians_step": str(step)})
    tmp.replace(path)
