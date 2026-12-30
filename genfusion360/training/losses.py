# Modified for GenFusion360. See licenses/.
"""Losses enabled in the released reconstruction and generation runs."""

import torch
from torch import nn


def depth_loss(pred, gt, valid):
    """Trim the largest 2% of range residuals and penalize gradients at four scales."""
    valid = valid & (gt > 0)
    if valid.sum() < 100:
        return pred.sum() * 0.0
    pred, gt = pred.clamp(-100, 100), gt.clamp(-100, 100)
    values = (gt[valid] - pred[valid]).abs().clamp_max(100)
    if len(values) > 1000:
        threshold = torch.kthvalue(values.detach(), round(0.98 * (len(values) - 1)) + 1).values
        keep = values < threshold
        if keep.sum() > 1000:
            values = values[keep]
    spatial = 0.0
    for stride in (1, 2, 4, 8):
        x = pred[..., ::stride, ::stride] - gt[..., ::stride, ::stride]
        mask = valid[..., ::stride, ::stride]
        dx = (x[..., 1:] - x[..., :-1]).abs().clamp_max(100) * (mask[..., 1:] & mask[..., :-1])
        dy = (x[..., 1:, :] - x[..., :-1, :]).abs().clamp_max(100) * (mask[..., 1:, :] & mask[..., :-1, :])
        per_view = dx.sum((-2, -1)) + dy.sum((-2, -1))
        spatial = spatial + per_view.sum() / mask.sum().clamp_min(1)
    return values.mean() + spatial / 4


def confidence_loss(pred):
    if "rendered_sigmas" not in pred or pred["conf_masks"].sum() < 100:
        return pred["rendered_colors"].sum() * 0.0
    first = pred["render_context_views"]
    alpha = pred["rendered_alphas"][:, first:, ..., 0].detach().float()
    sigma = (pred["rendered_sigmas"][..., 0].float() / alpha.clamp_min(1e-3)).clamp_min(1e-4)
    residual = pred["conf_residual"].detach().float()
    return (residual / sigma + sigma.log())[pred["conf_masks"]].mean()


class GaussianLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        from lpips import LPIPS

        self.perceptual = LPIPS(net="vgg", spatial=True, verbose=False).eval().requires_grad_(False)
        self.weights = config["loss"]
        self.skip_depth = config["skip_depth"]

    def forward(self, pred, batch):
        mask = pred["valid_masks"].bool()
        if "render_view_valid" in pred:
            mask = mask & pred["render_view_valid"][..., None, None]
        rgb = pred["rendered_colors"].float() * mask[..., None]
        gt = pred["gt_colors"].float() * mask[..., None]
        denom = mask.sum().clamp_min(1)
        # The original L1 sums RGB channels before normalizing by valid pixels.
        l1 = (rgb - gt).abs().sum(-1).sum() / denom
        x, y = [t.flatten(0, 1).permute(0, 3, 1, 2) for t in (rgb, gt)]
        scores = self.perceptual(x, y, normalize=True)[:, 0]
        lpips = (scores * mask.flatten(0, 1)).sum() / denom
        depth = pred["rendered_depths"].sum() * 0.0
        if batch["dataset"] not in self.skip_depth:
            depth = depth_loss(pred["rendered_depths"][..., 0], pred["gt_depths"], mask)
        terms = dict(
            l1=l1,
            lpips=lpips,
            depth=depth,
            anisotropy=pred["query_scale_reg"],
            confidence=confidence_loss(pred),
        )
        total = sum(terms[k] * w for k, w in self.weights.items())
        if not batch["is_synthetic"].all():
            total = total * 0.3
        return total, terms


def flow_loss(velocity, target, batch, timestep_weight):
    """Flow matching only on valid pixels of the supervised views."""
    mask = (batch["target"].float()[:, :, None, None] * batch["loss_mask"])[:, None]
    if mask.sum() == 0:
        raise ValueError("The target images have no valid patches")
    error = ((velocity.float() - target.float()).square() * mask).flatten(1).sum(1)
    mse = error / (mask.flatten(1).sum(1) * target.shape[1]).clamp_min(1)
    return (mse * timestep_weight.to(mse)).mean(), {"flow_mse": mse.mean()}
