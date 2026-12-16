"""Bounded PTD/map-linked OPD, not a reproduction of the full PTD paper.

The native eight Euler maps are the deployment means. A training-only linear
curvature head describes X(q)=X0+d*(q*m+(q*q-q)*c). Its endpoints do not depend
on c. Three symmetric derivative queries AND an independent guided interval
endpoint anchor identify m: a two-query curvature-only fit is not sufficient.

Prefixes and teacher labels are stop-gradient. This is LOCAL interval OPD,
not full-path endpoint backpropagation, DMD, EMA consistency, or deterministic
KL. Both modalities are live in the local student graph. No sampler change.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from echo_rw.h3_dmd import AUDIO_SHIFT, FollowDistiller, euler_grid
from echo_rw.h3_entity_pair import rng_state, restore_rng


QUERIES = (0., .5, 1.)
QUADRATURE = (1/6, 4/6, 1/6)


def curve(origin, mean, curvature, span, q):
    if not 0 <= q <= 1 or not math.isfinite(float(span)) or span <= 0:
        raise ValueError("PTD needs a positive interval and q in [0,1]")
    return origin.float() + float(span)*(q*mean.float()+(q*q-q)*curvature.float())


def derivative(mean, curvature, q):
    return mean.float()+(2*q-1)*curvature.float()


def joint_mse(prediction, target, scales):
    # Fixed per-label scales, no trainable/student-dependent normalizer or gate.
    return sum(((p.float()-t.detach().float())/s).square().mean()
               for p, t, s in zip(prediction, target, scales))/2


def ptd_loss(means, curvatures, endpoint_means, teacher_derivatives):
    scales = tuple(t.detach().float().square().mean().sqrt().clamp_min(.1)
                   for t in endpoint_means)
    anchor = joint_mse(means, endpoint_means, scales)
    path = sum(w*joint_mse(tuple(derivative(m, c, q) for m, c in zip(means, curvatures)),
                          targets, scales)
               for q, w, targets in zip(QUERIES, QUADRATURE, teacher_derivatives))
    return .5*(anchor+path), anchor, path


class CurvatureHead(nn.Module):
    """Training-only channel mixing; no extra DiT evaluation at deployment."""
    def __init__(self, video_channels=24, audio_channels=32):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(n, n) for n in (video_channels, audio_channels)])
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, means):
        return tuple(head(m.float().movedim(1, -1)).movedim(-1, 1)
                     for head, m in zip(self.heads, means))


class PTDDistiller(FollowDistiller):
    def __init__(self, backend, layers, *, video_channels=24, audio_channels=32):
        super().__init__(backend, layers)
        device = next(iter(super().parameters("student"))).device
        self.curvature = CurvatureHead(video_channels, audio_channels).to(device)

    def parameters(self, role):
        result = super().parameters(role)
        if role == "student":
            result += list(self.curvature.parameters())
        return result

    @torch.no_grad()
    def labels(self, x, audio, batch, maps, index, state):
        """Independent fp32 two-subinterval teacher endpoint, plus curve labels.

        All derivative branches start with the SAME prefix alignment snapshot.
        Only the independent endpoint teacher march advances its own alignment.
        Teacher queries are bf16, as native H3; internal label carry is fp32.
        This precision distinction never changes the native deployment sampler.
        """
        gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
        sv, sa = float(gv[index]), float(ga[index])
        dv, da = sv-float(gv[index+1]), sa-float(ga[index+1])
        self.restore_alignment_state(state)
        means = self.forward("student", x, audio, batch, maps, sv, sa)
        curves = self.curvature(means)
        self.restore_alignment_state(state)
        tx, ta = x.float().clone(), audio.float().clone()
        for q in (0., .5):
            tv, tav = self.teacher_outputs(tx.to(x.dtype), ta.to(audio.dtype), batch, maps,
                                          sv-q*dv, sa-q*da)
            tx, ta = tx+.5*dv*tv.float(), ta+.5*da*tav.float()
        endpoint = ((tx-x.float())/dv, (ta-audio.float())/da)
        targets = []
        for q in QUERIES:
            self.restore_alignment_state(state)
            cx = curve(x, means[0], curves[0], dv, q).to(x.dtype)
            ca = curve(audio, means[1], curves[1], da, q).to(audio.dtype)
            targets.append(tuple(t.detach() for t in self.teacher_outputs(
                cx, ca, batch, maps, sv-q*dv, sa-q*da)))
        return means, curves, endpoint, targets

    def interval_objective(self, x, audio, batch, maps, index, *, backward=False):
        if not 0 <= index < 8:
            raise ValueError("PTD has exactly eight deployment intervals")
        state, rng = self.alignment_state(), rng_state(x.device)
        try:
            reference, _, endpoint, targets = self.labels(x, audio, batch, maps, index, state)
            self.restore_alignment_state(state)
            restore_rng(rng, x.device)
            gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
            # This student forward is LAST: checkpoint recomputation must see
            # student role/payload, never the preceding teacher/null branch.
            means = self.forward("student", x, audio, batch, maps, gv[index], ga[index])
            if not all(torch.equal(m.detach(), r) for m, r in zip(means, reference)):
                raise RuntimeError("PTD grad/no-grad replay mismatch")
            curvatures = self.curvature(means)
            loss, anchor, path = ptd_loss(means, curvatures, endpoint, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PTD loss")
            metrics = dict(index=index, loss=float(loss.detach()), mean_error=float(anchor.detach()),
                           curve_error=float(path.detach()), replay_exact=True,
                           gradient="local_AV_interval_stopgrad_prefix", sample_weights="raw")
            if backward:
                loss.backward()
            return loss, metrics
        finally:
            self.restore_alignment_state(state)
            self.select("student")

    def ptd_backward(self, noise, audio, batch, maps, index):
        x, at = self.student_prefix(noise, audio, batch, maps, 8, index)
        return self.interval_objective(x, at, batch, maps, index, backward=True)

    @torch.no_grad()
    def measure_all_intervals(self, noise, audio, batch, maps):
        self.reset_alignment_stats()
        gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
        x, at, metrics = noise.detach().clone(), torch.zeros_like(audio), []
        for i in range(8):
            _, row = self.interval_objective(x, at, batch, maps, i)
            metrics.append(row)
            v, av = self.forward("student", x, at, batch, maps, gv[i], ga[i])
            x, at = x+float(gv[i]-gv[i+1])*v, at+float(ga[i]-ga[i+1])*av
            if not torch.isfinite(x).all() or not torch.isfinite(at).all():
                raise FloatingPointError("nonfinite PTD deployment state")
        return metrics, (x, at)

    def generate(self, x, audio, batch, maps, steps=8, grad_last=False):
        if steps != 8 or grad_last:
            raise ValueError("PTD deploys raw eight-step single-branch native Euler only")
        return super().generate(x, audio, batch, maps, 8)
