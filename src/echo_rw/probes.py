"""Fixed RT-1 probes: same 6 clips, same seed, I2V (and optional T2V) sheets.

In-loop: rank0 calls dump_probes() at sample_at steps.
Offline: python -m echo_rw.sample_probes --ckpt lora_stepXXXXXX.pt
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def load_probe_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise FileNotFoundError(f"empty probe index {path}")
    return rows


def align_probe_captions(rows: list[dict[str, Any]], cfg: dict) -> list[dict[str, Any]]:
    """Use the cached caption for the same clip when the probe caption has no PE.

    Probe and train indexes can come from different PE runs. The cache only
    holds prompt_embeds for the caption it was encoded with, so sampling the
    probe text would fail the lookup. The clip, window and trajectory are the
    same; only the caption string is swapped, and ``meta.json`` records it.

    Lookup order: ``prompt_index``, then ``cache_dir/index.jsonl``, then the
    probe row's own ``cache`` ``.pt`` caption (holdout clips missing from a
    train-only ``prompt_index``).
    """
    spec = cfg.get("backend_h3") or {}
    cache_dir = spec.get("cache_dir")
    index = spec.get("prompt_index") or (Path(cache_dir) / "index.jsonl" if cache_dir else None)
    index = Path(index) if index else None
    cached: dict[tuple[str, str], list[str]] = {}
    from echo_rw.h3_cache import read_index

    sources: list[Path] = []
    if index is not None and index.is_file():
        sources.append(index)
    full = Path(cache_dir) / "index.jsonl" if cache_dir else None
    if full is not None and full.is_file():
        if index is None or full.resolve() != index.resolve():
            sources.append(full)
    for src in sources:
        for r in read_index(src):
            key = (str(r.get("video") or ""), str(r.get("start_frame")))
            cached.setdefault(key, []).append(str(r.get("caption") or ""))
    out = []
    for rec in rows:
        key = (str(rec.get("video") or ""), str(rec.get("start_frame")))
        caps = [c for c in (cached.get(key) or []) if c]
        if not caps and rec.get("cache"):
            try:
                from echo_rw.h3_cache import load_cache_item

                cap = str(load_cache_item(rec["cache"]).get("caption") or "")
                if cap:
                    caps = [cap]
            except Exception:
                caps = []
        if caps and str(rec.get("caption") or "") not in caps:
            rec = dict(rec, caption=caps[0], caption_probe=rec.get("caption"))
            print(f"[probes] caption swapped to cached PE for {Path(key[0]).name}", flush=True)
        out.append(rec)
    return out


def load_probe_video(
    rec: dict, num_frames: int, height: int, width: int, window: str = "contiguous"
) -> torch.Tensor:
    from echo_rw.data_mix import IndexClipDataset

    reader = IndexClipDataset.__new__(IndexClipDataset)
    reader.num_frames = num_frames
    reader.action_dim = 7
    reader.height = height
    reader.width = width
    reader.window = window
    reader.window_align = "mid"
    video, _ = reader._video(rec)
    return video


def tensor_to_pils(video: torch.Tensor):
    from PIL import Image

    x = video.detach().float().cpu()
    if x.ndim != 4:
        raise ValueError(f"video must be [T,3,H,W], got {tuple(x.shape)}")
    x = ((x.clamp(-1, 1) + 1.0) * 127.5).byte()
    out = []
    for t in range(x.shape[0]):
        out.append(Image.fromarray(x[t].permute(1, 2, 0).numpy(), mode="RGB"))
    return out


def pils_to_uint8(frames) -> torch.Tensor:
    arrs = [np.asarray(im.convert("RGB"), dtype=np.uint8) for im in frames]
    return torch.from_numpy(np.stack(arrs, axis=0))


def future_psnr(gen_frames, gt: torch.Tensor) -> float:
    gen = pils_to_uint8(gen_frames).float() / 255.0
    ref = ((gt.detach().float().cpu().clamp(-1, 1) + 1.0) * 0.5)
    t = min(gen.shape[0], ref.shape[0])
    if t <= 1:
        return 0.0
    g = gen[1:t].permute(0, 3, 1, 2)
    r = ref[1:t]
    if g.shape[-2:] != r.shape[-2:]:
        g = F.interpolate(g, size=r.shape[-2:], mode="bilinear", align_corners=False)
    mse = (g - r).pow(2).mean().clamp_min(1e-8)
    return float(10.0 * torch.log10(1.0 / mse))


def laplacian_var(im) -> float:
    """Variance of the 4-neighbour Laplacian on grayscale (sharpness proxy)."""
    g = np.asarray(im.convert("L"), dtype=np.float64)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def sharpness_stats(gt_frames, gen_frames) -> dict[str, float]:
    t = min(len(gt_frames), len(gen_frames))
    out = {}
    for name, idx in (("mid", t // 2), ("last", t - 1)):
        gt = laplacian_var(gt_frames[idx])
        gen = laplacian_var(gen_frames[idx].resize(gt_frames[idx].size))
        out[f"sharp_gen_{name}"] = round(gen, 2)
        out[f"sharp_gt_{name}"] = round(gt, 2)
        out[f"sharp_ratio_{name}"] = round(gen / max(gt, 1e-6), 4)
    return out


def _resolve_probe_eef(rec: dict, *, prefer_ctrl: bool = False) -> dict | None:
    """Load ``eef_v2`` from scene ``cache``, or ``ctrl_cache`` when prefer_ctrl."""
    keys = ("ctrl_cache", "cache") if prefer_ctrl else ("cache", "ctrl_cache")
    for key in keys:
        path = rec.get(key)
        if path and Path(path).is_file():
            blob = torch.load(path, map_location="cpu", weights_only=False)
            if blob.get("eef_v2") is not None:
                return blob.get("eef_v2")
    return None


def _split_seed_variant(variant: str) -> tuple[str, int]:
    """``gt_seed1`` → (``gt``, 1): same conditioning, shifted noise seed."""
    name = str(variant)
    if "_seed" in name:
        base, _, off = name.rpartition("_seed")
        return base, int(off or 1)
    return name, 0


def _slug(i: int, rec: dict) -> str:
    if rec.get("case_id"):
        return f"{i:03d}_{rec['case_id']}"
    role = str(rec.get("role") or "probe")
    ep = rec.get("episode_id", rec.get("episode_index", i))
    return f"{i:02d}_{role}_ep{ep}"


def _ep_seed(rec: dict, fallback: int = 0) -> int:
    """Numeric seed offset from episode_id; string case ids (batch eval) → fallback."""
    raw = rec.get("episode_id", rec.get("episode_index", None))
    if raw is None:
        return int(fallback)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return int(fallback)


def _resize(im, size: tuple[int, int]):
    from PIL import Image

    return im.resize(size, Image.BICUBIC)


def write_probe_visuals(
    probe_dir: Path,
    gt_frames,
    gen_frames,
    rec: dict,
    psnr: float,
    task: str,
    fps: int = 16,
    traj: str | None = None,
    traj_variant: str = "gt",
    text_variant: str = "gt",
    prompt: str | None = None,
) -> None:
    from PIL import Image, ImageDraw

    probe_dir.mkdir(parents=True, exist_ok=True)
    t = min(len(gt_frames), len(gen_frames))
    mid, last = t // 2, t - 1
    picks = [("t0", 0), ("mid", mid), ("last", last)]
    cells = []
    for name, idx in picks:
        gt_frames[idx].save(probe_dir / f"gt_{name}.jpg", quality=88)
        gen_frames[idx].save(probe_dir / f"gen_{name}.jpg", quality=88)
        cells.append((_resize(gt_frames[idx], (320, 185)), _resize(gen_frames[idx], (320, 185))))
    sheet = Image.new("RGB", (320 * 3, 185 * 2 + 28), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 4), f"{task}  psnr={psnr:.2f}  {rec.get('caption', '')}", fill=(230, 230, 230))
    for col, (gt, gen) in enumerate(cells):
        sheet.paste(gt, (col * 320, 28))
        sheet.paste(gen, (col * 320, 28 + 185))
    sheet.save(probe_dir / "sheet.jpg", quality=90)
    try:
        from torchvision.io import write_video

        write_video(str(probe_dir / "gen.mp4"), pils_to_uint8(gen_frames), fps=fps)
        write_video(str(probe_dir / "gt.mp4"), pils_to_uint8(gt_frames), fps=fps)
    except Exception as exc:
        (probe_dir / "video_skip.txt").write_text(str(exc), encoding="utf-8")
    (probe_dir / "meta.json").write_text(
        json.dumps(
            {
                "caption": rec.get("caption"),
                "prompt": prompt if prompt is not None else rec.get("caption"),
                "role": rec.get("role"),
                "episode_id": rec.get("episode_id", rec.get("episode_index")),
                "task": task,
                "psnr_future": psnr,
                "video": rec.get("video"),
                "traj": traj if isinstance(traj, str) else None,
                "traj_variant": traj_variant,
                "text_variant": text_variant,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def write_overview(step_dir: Path, tiles: list[dict]) -> Path:
    from PIL import Image, ImageDraw

    cell = (320, 185)
    label_w = 260
    cols = ["first", "GT mid", "GT last", "GEN mid", "GEN last"]
    width = label_w + cell[0] * len(cols)
    height = 22 + (cell[1] + 8) * max(len(tiles), 1)
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for c, name in enumerate(cols):
        draw.text((label_w + c * cell[0] + 8, 4), name, fill=(200, 200, 200))
    for r, tile in enumerate(tiles):
        y = 22 + r * (cell[1] + 8)
        caption = str(tile.get("caption") or "")[:42]
        draw.text((8, y + 8), f"{tile.get('slug', '')}", fill=(240, 240, 240))
        draw.text((8, y + 28), caption, fill=(180, 180, 180))
        draw.text((8, y + 48), f"{tile.get('task')}  psnr {tile.get('psnr', 0):.2f}", fill=(160, 200, 160))
        for c, key in enumerate(("first", "gt_mid", "gt_last", "gen_mid", "gen_last")):
            im = tile[key]
            canvas.paste(_resize(im, cell), (label_w + c * cell[0], y))
    dest = step_dir / "overview.jpg"
    canvas.save(dest, quality=90)
    return dest


def _resolve_probe_traj(cfg: dict, rec: dict, num_frames: int) -> str | dict | None:
    if rec.get("traj") and Path(rec["traj"]).is_file():
        return str(rec["traj"])
    if rec.get("cache") and Path(rec["cache"]).is_file():
        blob = torch.load(rec["cache"], map_location="cpu", weights_only=False)
        if blob.get("eef_v2") is not None:
            from echo_rw.h3_traj import eef_v2_to_traj

            traj = eef_v2_to_traj(blob["eef_v2"])
            return traj if traj["traj_valid"] else None
    from echo_rw.h3_traj import traj_sidecar_path

    spec = cfg.get("backend_h3") or {}
    caches = []
    if spec.get("cache_dir"):
        caches.append(Path(spec["cache_dir"]))
    # PE cache may symlink this; always also search the original VAE cache.
    caches.append(Path("cache/h3_agibot_f243"))
    seen = set()
    for cache in caches:
        cache = Path(cache)
        if str(cache) in seen:
            continue
        seen.add(str(cache))
        candidates = [
            traj_sidecar_path(cache, rec, num_frames),
            cache / "traj" / f"{Path(str(rec.get('video') or rec.get('name') or 'clip')).stem}_traj.pt",
        ]
        for side in candidates:
            if Path(side).is_file():
                return str(side)
    return None


def dump_probes(
    module,
    cfg: dict,
    out_dir: Path,
    step: int,
    loss_stats: dict | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> Path | None:
    ev = cfg.get("eval") or {}
    probe_path = ev.get("probes")
    if not probe_path:
        return None
    rows = align_probe_captions(load_probe_rows(probe_path), cfg)
    roles = ev.get("probe_roles")
    if roles:
        from echo_rw.h3_z_text import select_probe_rows

        rows = select_probe_rows(rows, [str(x) for x in roles])
    # Batch eval packs set probe_limit high; training probes keep a small default.
    cap = int(ev.get("probe_limit") or 8)
    if cap > 0:
        rows = rows[:cap]
    height = int(cfg["model"].get("height", cfg["model"]["image_size"]))
    width = int(cfg["model"].get("width", cfg["model"]["image_size"]))
    num_frames = int(ev.get("probe_frames") or cfg["model"]["num_frames"])
    steps = int(ev.get("sample_steps", 50))
    if int(step) in {int(x) for x in (ev.get("sample_steps_final_at") or [])}:
        steps = int(ev.get("sample_steps_final") or steps)
    seed0 = int(ev.get("sample_seed", 1234))
    cfg_scale = float(ev.get("sample_cfg", 1.0))
    sample_fps = int(ev.get("sample_fps", 16))
    window = str(((cfg.get("data") or {}).get("robot") or {}).get("window") or "contiguous")
    t2v_at = {int(x) for x in ev.get("sample_t2v_at") or []}
    t2v_roles = set(ev.get("t2v_probe_roles") or ["high_open", "hard_fridge"])
    default_task = str(ev.get("default_task") or "i2v")
    also_i2v_roles = set(ev.get("also_i2v_roles") or [])

    step_dir = Path(out_dir) / "probes" / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0 and loss_stats:
        (step_dir / "loss.json").write_text(json.dumps(loss_stats, indent=2), encoding="utf-8")

    variants = [str(x) for x in (ev.get("traj_variants") or ["gt"])]
    if not variants:
        variants = ["gt"]
    text_variants = [str(x) for x in (ev.get("text_variants") or ["gt"])]
    if not text_variants:
        text_variants = ["gt"]
    # Pack rows may already encode the CF / synth / cross-body choice.
    row_variants = bool(ev.get("traj_variants_from_rows"))
    jobs = []
    for text_variant in text_variants:
        if row_variants:
            jobs.extend(
                (default_task, rec, str(rec.get("traj_variant") or "gt"), text_variant) for rec in rows
            )
        else:
            for variant in variants:
                jobs.extend((default_task, rec, variant, text_variant) for rec in rows)
                if default_task == "t2v" and also_i2v_roles:
                    jobs.extend(
                        ("i2v", rec, variant, text_variant)
                        for rec in rows
                        if rec.get("role") in also_i2v_roles
                    )
                elif default_task != "t2v" and step in t2v_at:
                    jobs.extend(
                        ("t2v", rec, variant, text_variant)
                        for rec in rows
                        if rec.get("role") in t2v_roles
                    )
    collective = bool(getattr(module, "collective_sample", False) or ev.get("collective_sample"))
    world = max(int(world_size), 1)
    mine = []
    for i, (task, rec, variant, text_variant) in enumerate(jobs):
        owner = i % world
        if collective or owner == int(rank):
            mine.append((i, task, rec, variant, text_variant, owner))

    t_all = time.time()
    for i, task, rec, variant, text_variant, owner in mine:
        slug = _slug(i, rec)
        if task == "t2v":
            slug = f"{slug}_t2v"
        if variant != "gt" or len(variants) > 1:
            slug = f"{slug}_{variant}"
        if text_variant != "gt" or len(text_variants) > 1:
            slug = f"{slug}_txt{text_variant}"
        from echo_rw.h3_z_text import apply_text_variant

        prompt = apply_text_variant(rec, text_variant)
        gt = load_probe_video(rec, num_frames, height, width, window=window)
        gt_frames = tensor_to_pils(gt)
        first = gt_frames[0] if task == "i2v" else None
        ep = _ep_seed(rec, fallback=i)
        seed = seed0 + ep + (17 if task == "t2v" else 0)
        if int(rank) == 0:
            print(f"[probes] rank{rank} step {step} {task} {slug}  {prompt[:80]}", flush=True)
        t0 = time.time()
        sample_kwargs = {
            "prompt": prompt,
            "input_image": first,
            "num_frames": num_frames,
            "steps": steps,
            "seed": seed,
            "cfg_scale": cfg_scale,
            "video": rec.get("video"),
            "start_frame": rec.get("start_frame"),
        }
        want_action = bool((cfg.get("backend_h3") or {}).get("action_embed")) or bool(
            getattr(module, "action_embedder", None)
        )
        inject = str((cfg.get("recipe") or {}).get("traj_inject") or "").lower()
        eef_mode = inject in {"eef_xa", "eef_spatial"}
        base_variant, seed_off = _split_seed_variant(variant)
        sample_kwargs["seed"] = seed + int(rec.get("seed_offset") or 0) + seed_off
        traj = None
        if want_action and eef_mode:
            from echo_rw.h3_eef_xa import apply_eef_variant

            # Cross-body / synth: control EEF from ctrl_cache; scene first-frame stays on rec.
            eef = _resolve_probe_eef(rec, prefer_ctrl=bool(rec.get("ctrl_cache") or rec.get("maps_path")))
            if eef is None and not rec.get("maps_path"):
                raise RuntimeError(
                    f"[probes] {slug}: {inject} needs eef_v2 in the probe cache ({rec.get('cache')})"
                )
            eef_use = None if eef is None else apply_eef_variant(eef, base_variant)
            # Baked synth maps already encode the CF; keep map_variant=gt.
            map_variant = "gt" if rec.get("maps_path") else base_variant
            sample_kwargs["traj"] = {
                "convention": "eef_v2",
                "eef_v2": eef_use,
                "video": rec.get("video"),
                "cache": rec.get("cache"),
                "ctrl_cache": rec.get("ctrl_cache"),
                "maps_path": rec.get("maps_path"),
                "map_variant": map_variant,
            }
            traj = str(
                rec.get("maps_path")
                or rec.get("ctrl_cache")
                or rec.get("cache")
                or f"eef_v2:{rec.get('cache')}"
            )
        elif want_action:
            traj = _resolve_probe_traj(cfg, rec, num_frames)
            if traj is None:
                raise RuntimeError(
                    f"[probes] {slug}: action_embed is on but no traj sidecar "
                    f"(video={rec.get('video')} start={rec.get('start_frame')})"
                )
            from echo_rw.h3_traj import apply_traj_variant

            sample_kwargs["traj"] = apply_traj_variant(traj, num_frames, base_variant)
        if want_action and rec.get("embodiment_id") is not None:
            sample_kwargs["embodiment_id"] = int(rec["embodiment_id"])
        gen_frames = module.sample_video(**sample_kwargs)
        if owner != int(rank):
            continue
        print(f"[probes]   {slug} {time.time() - t0:.1f}s  steps={steps} cfg={cfg_scale} traj={variant}", flush=True)
        psnr = future_psnr(gen_frames, gt)
        write_probe_visuals(
            step_dir / slug,
            gt_frames,
            gen_frames,
            rec,
            psnr,
            task,
            fps=sample_fps,
            traj=traj if want_action else None,
            traj_variant=variant,
            text_variant=text_variant,
            prompt=prompt,
        )
        meta_path = step_dir / slug / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.update(sharpness_stats(gt_frames, gen_frames))
        meta["seed"] = int(sample_kwargs["seed"])
        for k in (
            "case_id",
            "suite",
            "maps_path",
            "ctrl_cache",
            "ctrl_family",
            "ctrl_embodiment_id",
            "synth_kind",
            "fail_mode",
            "family",
            "embodiment_id",
            "note",
        ):
            if rec.get(k) is not None:
                meta[k] = rec.get(k)
        meta["cache"] = rec.get("cache")
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        latents = getattr(module, "last_sample_latents", None)
        if latents is not None:
            torch.save(latents, step_dir / slug / "gen_latents.pt")
            module.last_sample_latents = None

    if world_size <= 1 and rank == 0:
        return finalize_probe_overview(out_dir, step)
    print(f"[probes] rank{rank} local {len(mine)}/{len(jobs)}  {time.time() - t_all:.1f}s", flush=True)
    return None


def finalize_probe_overview(out_dir: Path, step: int) -> Path | None:
    from PIL import Image

    step_dir = Path(out_dir) / "probes" / f"step_{step:06d}"
    if not step_dir.is_dir():
        return None
    tiles = []
    manifest = []
    for meta_path in sorted(step_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        d = meta_path.parent
        task = str(meta.get("task") or "i2v")
        first_path = d / ("gen_t0.jpg" if task == "t2v" else "gt_t0.jpg")
        if not first_path.is_file():
            first_path = d / "gt_t0.jpg"
        tiles.append(
            {
                "slug": d.name,
                "caption": meta.get("caption"),
                "task": task,
                "psnr": float(meta.get("psnr_future") or 0),
                "first": Image.open(first_path),
                "gt_mid": Image.open(d / "gt_mid.jpg"),
                "gt_last": Image.open(d / "gt_last.jpg"),
                "gen_mid": Image.open(d / "gen_mid.jpg"),
                "gen_last": Image.open(d / "gen_last.jpg"),
            }
        )
        manifest.append(
            {
                "slug": d.name,
                "task": task,
                "psnr_future": meta.get("psnr_future"),
                "caption": meta.get("caption"),
                "role": meta.get("role"),
            }
        )
    if not tiles:
        return None
    overview = write_overview(step_dir, tiles)
    (step_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    latest = Path(out_dir) / "probes" / "latest_overview.jpg"
    shutil.copy2(overview, latest)
    (Path(out_dir) / "probes" / "latest_step.txt").write_text(str(step), encoding="utf-8")
    print(f"[probes] wrote {overview}  n={len(tiles)}", flush=True)
    return overview


def should_dump(step: int, cfg: dict) -> bool:
    ev = cfg.get("eval") or {}
    step = int(step)
    at = {int(x) for x in (ev.get("sample_at") or [])}
    if step in at:
        return True
    every = int(ev.get("sample_every") or 0)
    return every > 0 and step > 0 and step % every == 0
