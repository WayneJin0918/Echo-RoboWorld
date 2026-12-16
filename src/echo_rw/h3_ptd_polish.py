"""D1.1: native eight-map boundary supervision and zero-integral PTD shape.

This is the registered D1.1 variant of map-linked PTD; naming is not a claim
of a fundamentally new algorithm or authorization to retry failed jobs.
Frozen labels are sampled before any live student graph. All eight native AV
state Jacobians are replayed with suffix cotangents; curvature never deploys.
Alignment updates are stop-gradient; fresh v2 post-training uses fp32 buffers.
"""
from __future__ import annotations

import torch

from echo_rw.h3_dmd import AUDIO_SHIFT, euler_grid
from echo_rw.h3_entity_pair import rollout, rng_state, restore_rng
from echo_rw.h3_ptd import PTDDistiller, QUERIES, QUADRATURE, curve, joint_mse


IDENTITY = "D1.1_native_map_linked_PTD_full_AV_v1"


def center_derivatives(targets):
    """Project out the competing mean label, without discarding shape signal."""
    average = tuple(sum(w*targets[j][modality].float() for j, w in enumerate(QUADRATURE))
                    for modality in range(2))
    return [tuple(t.float()-average[m] for m, t in enumerate(pair)) for pair in targets]


def boundary_shape_loss(next_state, curvatures, label):
    device = next_state[0].device
    boundary = tuple(t.to(device) for t in label["boundary"])
    endpoint_scales = tuple(t.to(device) for t in label["endpoint_scales"])
    shape_scales = tuple(t.to(device) for t in label["shape_scales"])
    anchor = joint_mse(next_state, boundary, endpoint_scales)
    shape = sum(w*joint_mse(tuple((2*q-1)*c.float() for c in curvatures),
                           tuple(t.to(device) for t in target), shape_scales)
                for q, w, target in zip(QUERIES, QUADRATURE, label["shape_targets"]))
    return .5*(anchor+shape), anchor, shape


class PTDPolishDistiller(PTDDistiller):
    """One shared student, one live interval graph, complete AV loss adjoint."""

    @torch.no_grad()
    def prepare(self, noise, audio, batch, maps):
        initial_rng = rng_state(noise.device)
        final, tape = rollout(self, "student", noise, audio, batch, maps, 8, tape=True)
        restore_rng(initial_rng, noise.device)
        teacher_final, teacher_tape = rollout(self, "teacher", noise, audio, batch, maps, 8, tape=True)
        gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
        labels, rows = [], []
        origins = (noise.float(), torch.zeros_like(audio).float())
        for i, record in enumerate(tape):
            x, at = record["x"].to(noise.device), record["audio"].to(noise.device)
            self.restore_alignment_state(record["alignment"])
            restore_rng(record["rng"], noise.device)
            means = self.forward("student", x, at, batch, maps, gv[i], ga[i])
            curvatures = self.curvature(means)
            dv, da = float(gv[i]-gv[i+1]), float(ga[i]-ga[i+1])
            nxt = (x+dv*means[0], at+da*means[1])
            expected = final if i == 7 else (tape[i+1]["x"].to(noise.device), tape[i+1]["audio"].to(noise.device))
            if not all(torch.equal(a, b) for a, b in zip(nxt, expected)):
                raise RuntimeError(f"D1.1 label student replay mismatch at interval {i}")
            targets = []
            for q in QUERIES:
                self.restore_alignment_state(record["alignment"])
                restore_rng(record["rng"], noise.device)
                cx = curve(x, means[0], curvatures[0], dv, q).to(x.dtype)
                ca = curve(at, means[1], curvatures[1], da, q).to(at.dtype)
                targets.append(self.teacher_outputs(cx, ca, batch, maps,
                                                   float(gv[i])-q*dv, float(ga[i])-q*da))
            boundary = teacher_final if i == 7 else (teacher_tape[i+1]["x"].to(noise.device),
                                                    teacher_tape[i+1]["audio"].to(noise.device))
            teacher_origin = (teacher_tape[i]["x"].to(noise.device), teacher_tape[i]["audio"].to(noise.device))
            label = dict(boundary=tuple(t.detach().cpu() for t in boundary),
                endpoint_scales=tuple((t.float()-o).square().mean().sqrt().clamp_min(.1).cpu()
                                      for t, o in zip(boundary, origins)),
                shape_scales=tuple(((t.float()-o.float())/d).square().mean().sqrt().clamp_min(.1).cpu()
                                   for t, o, d in zip(boundary, teacher_origin, (dv, da))),
                shape_targets=[tuple(t.detach().cpu() for t in pair) for pair in center_derivatives(targets)])
            loss, anchor, shape = boundary_shape_loss(nxt, curvatures, label)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"D1.1 nonfinite target/objective at interval {i}")
            labels.append(label)
            rows.append(dict(index=i, loss=float(loss), mean_error=float(anchor), curve_error=float(shape),
                             replay_exact=True, gradient="full_native_AV_multi_boundary_adjoint",
                             sample_weights="raw", metric_identity=IDENTITY))
        self.select("student")
        return dict(final=final, tape=tape, labels=labels, rows=rows, teacher_final=teacher_final)

    def backward_prepared(self, prepared, batch, maps):
        """Adjoint of sum_i L_i(S_i, mean_i, curvature_i, S_(i+1))/8.

        The local loss seed and incoming complete-suffix AV seeds are combined
        in ONE backward. Leaf states are checkpoint boundaries, not truncation.
        """
        final, tape, labels = prepared["final"], prepared["tape"], prepared["labels"]
        if len(tape) != 8 or len(labels) != 8:
            raise ValueError("D1.1 requires all eight native intervals")
        device = final[0].device
        gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
        cv, ca = tuple(torch.zeros_like(t) for t in final)
        diagnostics = []
        for i in reversed(range(8)):
            record = tape[i]
            self.restore_alignment_state(record["alignment"])
            restore_rng(record["rng"], device)
            x = record["x"].to(device).detach().requires_grad_()
            audio = record["audio"].to(device).detach().requires_grad_()
            # LAST role/payload bind before this graph's immediate backward.
            means = self.forward("student", x, audio, batch, maps, gv[i], ga[i])
            curvatures = self.curvature(means)
            nxt = (x+float(gv[i]-gv[i+1])*means[0], audio+float(ga[i]-ga[i+1])*means[1])
            expected = final if i == 7 else (tape[i+1]["x"].to(device), tape[i+1]["audio"].to(device))
            if not all(torch.equal(t.detach(), e) for t, e in zip(nxt, expected)):
                raise RuntimeError(f"D1.1 native AV replay mismatch at interval {i}")
            local, _, _ = boundary_shape_loss(nxt, curvatures, labels[i])
            local = local/8
            torch.autograd.backward((*nxt, local), (cv.to(nxt[0].dtype), ca.to(nxt[1].dtype),
                                                    torch.ones_like(local)))
            if x.grad is None or audio.grad is None:
                raise RuntimeError(f"D1.1 lost AV cotangent at interval {i}")
            cv, ca = x.grad.detach(), audio.grad.detach()
            if not all(torch.isfinite(t).all() for t in (cv, ca)):
                raise FloatingPointError(f"D1.1 nonfinite AV cotangent at interval {i}")
            diagnostics.append(dict(interval=i, video_norm=float(cv.float().norm()),
                                    audio_norm=float(ca.float().norm()), replay_exact=True))
            del local, nxt, means, curvatures, x, audio, expected
        return (cv, ca), diagnostics

    def ptd_backward(self, noise, audio, batch, maps, index=None):
        if index is not None:
            raise ValueError("D1.1 supervises all eight intervals; no local interval selector")
        state, rng = self.alignment_state(), rng_state(noise.device)
        try:
            prepared = self.prepare(noise, audio, batch, maps)
            _, diagnostics = self.backward_prepared(prepared, batch, maps)
            rows = prepared["rows"]
            loss = torch.tensor(sum(r["loss"] for r in rows)/8, device=noise.device)
            return loss, dict(loss=float(loss), mean_error=sum(r["mean_error"] for r in rows)/8,
                curve_error=sum(r["curve_error"] for r in rows)/8, replay_exact=True,
                gradient="full_native_AV_multi_boundary_adjoint", sample_weights="raw",
                metric_identity=IDENTITY, intervals=rows, vjp=diagnostics)
        finally:
            self.restore_alignment_state(state)
            restore_rng(rng, noise.device)
            self.select("student")

    @torch.no_grad()
    def measure_all_intervals(self, noise, audio, batch, maps):
        state, rng = self.alignment_state(), rng_state(noise.device)
        try:
            prepared = self.prepare(noise, audio, batch, maps)
            restore_rng(rng, noise.device)
            deployed = self.generate(noise, audio, batch, maps, 8)
            if not all(torch.equal(t, d) for t, d in zip(prepared["final"], deployed)):
                raise RuntimeError("D1.1 measured trajectory differs from raw deployment")
            return prepared["rows"], prepared["final"]
        finally:
            self.restore_alignment_state(state)
            restore_rng(rng, noise.device)
            self.select("student")
