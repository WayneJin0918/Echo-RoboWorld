"""CPU-only, fail-closed views of completed WAM generation runs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "wam_postgen_strict_v1"
AUDIT_PROGRESS_ROWS = 250
PACK_FIELDS = ("video", "frames", "first_frame", "action_pack", "maps", "gt_frames")
OLD_ROUND = {
    "pe": "short caption / no PE allowed",
    "skip_empty_maps": "not evidenced",
    "taeh3": "not evidenced",
    "bad_mp4": "one corrupt MP4 could abort generation/merge",
    "merge_complete": "not a strict-view admission gate",
}


def reject_json_constant(value: str):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def postgen_dir(run: Path, campaign: str, postgen_root: Path | None = None) -> Path:
    root = (postgen_root or ROOT / "outputs/wam_postgen").resolve()
    if root.name != "wam_postgen" or root.parent.name != "outputs":
        raise ValueError("Postprocessing root must be an outputs/wam_postgen directory")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", campaign) or campaign in (".", ".."):
        raise ValueError(f"Unsafe campaign: {campaign!r}")
    destination = (root / campaign / run.name).resolve()
    if not destination.is_relative_to(root) or destination.is_relative_to(run) or run.is_relative_to(destination):
        raise ValueError("Postprocessing must not write into/over a generation run")
    return destination


def complete_manifest(run: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != "complete" or manifest.get("errors"):
        status = manifest.get("status") if isinstance(manifest, dict) else "invalid"
        raise ValueError(f"Merged manifest.status={status}, not clean complete: {run}. "
                         "Use RESUME=1 with the original OUT / repair missing or failed shards and re-merge; "
                         "do not continue preprocessing.")
    shards = manifest.get("shards", [])
    if not isinstance(shards, list) or (manifest.get("world", 1) > 1 and len(shards) != manifest["world"]):
        raise ValueError("Incomplete merged shard list; RESUME=1 / repair shards and re-merge")
    if any(not isinstance(shard, dict) or shard.get("status") != "complete" or shard.get("errors") for shard in shards):
        raise ValueError("Failed shard in merged manifest; RESUME=1 / repair shards and re-merge")
    return manifest


def policy_reasons(manifest: dict) -> list[str]:
    reasons = []
    contracts = [manifest, *manifest.get("shards", [])]
    if any(contract.get("dry_run") or contract.get("filter_only") for contract in contracts):
        reasons.append("NON_GENERATED_RUN")
    if any(not isinstance(contract.get("skipped_empty_maps_count"), int) or
           isinstance(contract.get("skipped_empty_maps_count"), bool) or
           contract["skipped_empty_maps_count"] < 0 or
           not isinstance(contract.get("maps_skip_reason_counts"), dict) for contract in contracts):
        reasons.append("SKIP_EMPTY_MAPS_POLICY_UNPROVEN")
    return reasons


def pack_path(value, run: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing path")
    path = (run / value).resolve()
    if not path.is_relative_to(run):
        raise ValueError("pack path escapes generation run")
    return path


def decoded_frames(path: Path, timeout: float) -> int:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("CPU audit requires ffmpeg on PATH")
    result = subprocess.run(
        [executable, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode", "-threads", "1",
         "-i", str(path), "-map", "0:v:0", "-an", "-threads", "1", "-vsync", "0", "-f", "framehash", "-"],
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(result.stderr.strip()[:1200] or f"ffmpeg exit {result.returncode}")
    return sum(bool(line.strip()) and not line.startswith("#") for line in result.stdout.splitlines())


def audit_record(record: dict, run: Path, timeout: float) -> tuple[dict, list[str]]:
    import numpy as np
    import torch
    from PIL import Image

    row = dict(record)
    reasons = []
    details = {}
    if row.get("accepted") is not True or row.get("data_class") != "H" or row.get("status") != "generated":
        reasons.append("NOT_GENERATED_ACCEPTED_H")
    if not isinstance(row.get("family"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", row["family"]):
        reasons.append("FAMILY_MISSING_OR_INVALID")
    destination = row.get("destination")
    if not isinstance(destination, str) or not destination or destination == "quarantine" or destination.startswith("audit_only"):
        reasons.append("DESTINATION_NOT_ACCEPTED")
    caption = row.get("caption_v3")
    if caption is None:
        caption = row.get("source_caption")
    if row.get("caption_pe_version") != "v3" or not isinstance(caption, str) or not caption.strip():
        reasons.append("PE_CAPTION_MISSING")
    elif any(row.get(key) is not None and row[key] != caption for key in ("caption", "source_caption")):
        reasons.append("PE_CAPTION_CONFLICT")
    else:
        row.update(caption=caption, caption_v3=caption, pe_version="v3")
    backend = row.get("video_decode_backend")
    if backend not in ("taeh3", "h3-vae"):
        reasons.append("DECODE_BACKEND_UNPROVEN")
    elif row.get("video_decode_approximate") is not (backend == "taeh3"):
        reasons.append("DECODE_APPROXIMATE_FLAG_MISMATCH")
    for field in PACK_FIELDS:
        if row.get(field) is not None:
            try:
                row[field] = str(pack_path(row[field], run))
            except ValueError as exc:
                reasons.append(f"{field.upper()}_PATH_INVALID")
                details[field] = str(exc)
                row.pop(field, None)
    for field in ("video", "first_frame", "action_pack", "maps"):
        value = row.get(field)
        if not value or not Path(value).is_file():
            reasons.append(f"{field.upper()}_MISSING")
            continue
        try:
            if field == "video":
                count = decoded_frames(Path(value), timeout)
                row["audited_video_frames"] = count
                if count != 9:
                    reasons.append("VIDEO_FRAME_COUNT_NOT_9")
            elif field == "first_frame":
                with Image.open(value) as image:
                    image.load()
            elif field == "action_pack":
                with np.load(value, allow_pickle=False) as pack:
                    if pack["action"].shape != (32, 20) or pack["proprio"].shape != (1, 20):
                        reasons.append("ACTION_PACK_SHAPE_INVALID")
                    if not np.isfinite(pack["action"]).all() or not np.isfinite(pack["proprio"]).all():
                        reasons.append("ACTION_PACK_NONFINITE")
            elif field == "maps":
                maps = torch.load(value, map_location="cpu", weights_only=True)["maps"]
                if not isinstance(maps, torch.Tensor) or maps.ndim != 4 or maps.shape[-1] != 6 or not torch.isfinite(maps).all():
                    reasons.append("MAPS_INVALID")
                else:
                    row["audited_visible_arms"] = [bool((maps[..., channel] > 0).any()) for channel in (0, 3)]
                    if not any(row["audited_visible_arms"]):
                        reasons.append("MAPS_NO_ARM_HEAT")
        except Exception as exc:
            reasons.append(f"{field.upper()}_UNREADABLE")
            details[field] = f"{type(exc).__name__}: {exc}"[:1500]
    row.update(production_approved=False, native_ready=False, strict_audit_details=details)
    return row, reasons


def audit_line(item: tuple[int, str, Path, float]) -> tuple[int, dict, list[str]]:
    line_number, line, run, timeout = item
    try:
        record = json.loads(line, parse_constant=reject_json_constant)
        if not isinstance(record, dict):
            raise ValueError("row must be an object")
    except ValueError as exc:
        return line_number, {"raw_line": line.rstrip(), "parse_error": str(exc)}, ["ACCEPTED_JSON_INVALID"]
    row, reasons = audit_record(record, run, timeout)
    return line_number, row, reasons


def audit_worker_init() -> None:
    import torch

    torch.set_num_threads(1)


def audit_lines(handle, run: Path, timeout: float, executor: ProcessPoolExecutor | None, jobs: int):
    inputs = ((line_number, line, run, timeout) for line_number, line in enumerate(handle, 1) if line.strip())
    if executor is None:
        yield from map(audit_line, inputs)
    else:
        while batch := list(islice(inputs, 4 * jobs)):
            yield from executor.map(audit_line, batch)


def baseline_summary(run: Path) -> dict:
    summary = {"run": str(run.resolve()), "accepted_rows": 0, "pe_v3_rows": 0, "decode_backend_counts": {}}
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    summary.update(merge_status=manifest.get("status", "missing"), policy_failures=policy_reasons(manifest))
    backends = Counter()
    with (run / "accepted.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            summary["accepted_rows"] += 1
            summary["pe_v3_rows"] += int(row.get("caption_pe_version") == "v3" and
                                           bool(row.get("caption_v3") or row.get("source_caption")))
            backends[row.get("video_decode_backend", "unknown")] += 1
    summary["decode_backend_counts"] = dict(backends)
    return summary


def audit_run(run: Path, campaign: str, *, postgen_root: Path | None = None,
              video_timeout: float = 120, baseline_run: Path | None = None, jobs: int = 1) -> dict:
    run = run.resolve(strict=True)
    manifest_hash = file_digest(run / "manifest.json")
    manifest = complete_manifest(run)
    source = run / "accepted.jsonl"
    if not source.is_file():
        raise ValueError(f"Missing merged accepted.jsonl: {source}; repair shards and re-merge")
    if video_timeout <= 0:
        raise ValueError("video_timeout must be positive")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    source_hash = file_digest(source)
    destination = postgen_dir(run, campaign, postgen_root)
    failures = policy_reasons(manifest)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("CPU audit requires ffmpeg on PATH")
    baseline = baseline_summary(baseline_run.resolve()) if baseline_run else None
    destination.mkdir(parents=True, exist_ok=True)
    counts, backends, families = Counter(), Counter(), Counter()
    seen = set()
    outputs = [destination / "strict_accepted.jsonl", destination / "strict_rejected.jsonl"]
    report_path = destination / "audit_report.json"
    def write_progress() -> None:
        atomic_json(report_path, {"strict_schema": SCHEMA, "status": "running", "production_approved": False,
                                  "gen_run": str(run), "campaign": campaign, "jobs": jobs,
                                  "expected_accepted_count": manifest.get("accepted_count"),
                                  "processed_count": counts["input_accepted"],
                                  "strict_accepted_count": counts["strict_accepted"],
                                  "strict_rejected_count": counts["strict_rejected"],
                                  "failure_reason_histogram": {key[7:]: value for key, value in counts.items()
                                                               if key.startswith("reason:")}})

    write_progress()
    for filename in ("index_train.jsonl", "index_train.meta.json"):
        (destination / filename).unlink(missing_ok=True)
    temporaries = []
    try:
        workers = (ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), initializer=audit_worker_init)
                   if jobs > 1 else nullcontext())
        with workers as executor, \
             tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination, delete=False) as accepted, \
             tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination, delete=False) as rejected:
            temporaries = [Path(accepted.name), Path(rejected.name)]
            with source.open(encoding="utf-8") as handle:
                for line_number, row, reasons in audit_lines(handle, run, video_timeout, executor, jobs):
                    counts["input_accepted"] += 1
                    reasons.extend(failures)
                    sample_id = row.get("sample_id")
                    if not isinstance(sample_id, str) or not sample_id:
                        reasons.append("SAMPLE_ID_MISSING")
                    elif sample_id in seen:
                        reasons.append("DUPLICATE_SAMPLE_ID")
                    else:
                        seen.add(sample_id)
                    reasons = sorted(set(reasons))
                    row.update(strict_schema=SCHEMA, strict_audit="rejected" if reasons else "passed",
                               strict_audit_report=str(report_path), strict_rejection_reasons=reasons,
                               gen_run=str(run), gen_accepted_line=line_number, campaign=campaign,
                               production_approved=False, native_ready=False)
                    target = rejected if reasons else accepted
                    target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    counts["strict_rejected" if reasons else "strict_accepted"] += 1
                    counts.update({f"reason:{reason}": 1 for reason in reasons})
                    backends[str(row.get("video_decode_backend", "unknown"))] += 1
                    if not reasons:
                        families[row["family"]] += 1
                    if counts["input_accepted"] % AUDIT_PROGRESS_ROWS == 0:
                        write_progress()
            if manifest.get("accepted_count") != counts["input_accepted"]:
                raise ValueError("Merged accepted_count mismatch; repair shards / re-merge, no strict view published")
            if source_hash != file_digest(source) or manifest_hash != file_digest(run / "manifest.json"):
                raise ValueError("Generation changed during strict audit; stop and re-audit the completed immutable merge")
        for temporary, output in zip(temporaries, outputs):
            temporary.replace(output)
    except Exception as exc:
        atomic_json(report_path, {"strict_schema": SCHEMA, "status": "failed", "production_approved": False,
                                  "gen_run": str(run), "campaign": campaign, "error": str(exc)[:2000]})
        raise
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
    report = {
        "strict_schema": SCHEMA, "status": "complete", "production_approved": False, "native_ready": False,
        "campaign": campaign, "run_id": run.name, "gen_run": str(run), "merged_manifest_status": "complete",
        "source_accepted": str(source), "strict_accepted": str(outputs[0]), "strict_rejected": str(outputs[1]),
        "input_accepted_count": counts["input_accepted"], "strict_accepted_count": counts["strict_accepted"],
        "strict_rejected_count": counts["strict_rejected"],
        "failure_reason_histogram": {key[7:]: value for key, value in counts.items() if key.startswith("reason:")},
        "decode_backend_counts": dict(backends), "strict_family_counts": dict(families),
        "strict_accepted_sha256": file_digest(outputs[0]), "strict_rejected_sha256": file_digest(outputs[1]),
        "source_accepted_sha256": source_hash, "merged_manifest_sha256": manifest_hash,
        "run_policy_failures": failures,
        "old_round_comparison": {"old_contract": OLD_ROUND, "baseline": baseline,
                                 "pe_required": "caption_pe_version=v3 and nonempty actual caption_v3/source_caption",
                                 "skip_empty_maps_evidence": "counters present in merged AND every shard manifest (zero allowed)",
                                 "taeh3_policy": "record actual backend; h3-vae allowed only with honest false approximate flag",
                                 "bad_mp4_policy": "full CPU decode; reject individual pack without aborting audit",
                                 "merge_complete_required": True},
        "generated_video_cache": "not built; source clip PE is not generated-window PE or a VAE cache",
    }
    atomic_json(report_path, report)
    return report


def build_train_index(strict: Path, out: Path | None = None) -> dict:
    strict = strict.resolve(strict=True)
    if strict.name != "strict_accepted.jsonl":
        raise ValueError("Only strict_accepted.jsonl can be used as training input")
    report_path = strict.parent / "audit_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("status") != "complete" or report.get("strict_schema") != SCHEMA or
            report.get("merged_manifest_status") != "complete" or report.get("production_approved") is not False or
            report.get("strict_accepted") != str(strict) or report.get("strict_accepted_sha256") != file_digest(strict)):
        raise ValueError("Invalid/stale strict audit report or modified accepted view; re-run STRICT_AUDIT")
    run = Path(report["gen_run"]).resolve(strict=True)
    complete_manifest(run)
    if (report.get("source_accepted_sha256") != file_digest(run / "accepted.jsonl") or
            report.get("merged_manifest_sha256") != file_digest(run / "manifest.json")):
        raise ValueError("Generation merge changed after audit; re-run STRICT_AUDIT")
    if not report.get("strict_accepted_count"):
        raise ValueError("Strict accepted view is empty; refusing an empty training index")
    destination = postgen_dir(run, report["campaign"], strict.parents[2])
    if destination != strict.parent:
        raise ValueError("Strict view must live under outputs/wam_postgen/<campaign>/<run_id>")
    out = (out or strict.parent / "index_train.jsonl").resolve()
    if out.parent != strict.parent or out in (strict, report_path, strict.parent / "strict_rejected.jsonl"):
        raise ValueError("Training index must be a separate file in the strict postgen run directory")
    count = 0
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with strict.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if (row.get("strict_audit") != "passed" or row.get("strict_schema") != SCHEMA or
                            row.get("strict_rejection_reasons") != [] or row.get("strict_audit_report") != str(report_path) or
                            row.get("gen_run") != str(run) or row.get("caption_pe_version") != "v3" or
                            not isinstance(row.get("caption_v3"), str) or not row["caption_v3"].strip()):
                        raise ValueError("Non-strict row in accepted view")
                    for field in ("video", "first_frame", "action_pack", "maps"):
                        row[field] = str(pack_path(row.get(field), run))
                        if not Path(row[field]).is_file():
                            raise ValueError(f"Audited pack disappeared: {row[field]}; re-run STRICT_AUDIT")
                    row.update(source_start_frame=row.get("start_frame"), source_end_frame=row.get("end_frame"),
                               start_frame=0, end_frame=9, length=9, num_frames=9,
                               fps=row.get("generated_fps", row.get("fps")), split="train", caption=row["caption_v3"],
                               pe_version="v3", decode_backend=row["video_decode_backend"],
                               name=f"{report['campaign']}_{run.name}_{row['sample_id']}",
                               index_contract="raw_generated_h_pack_v1", production_approved=False, native_ready=False,
                               text_pe_role="source_clip_only_not_generated_window", vae_cache_available=False,
                               trajectory_contract="actions.npz raw33/action32 tplus1; not an H3 traj sidecar")
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    count += 1
            if count != report["strict_accepted_count"]:
                raise ValueError("Strict count mismatch")
            handle.close()
            temporary.replace(out)
        finally:
            temporary.unlink(missing_ok=True)
    metadata = {"strict_schema": SCHEMA, "source_strict_accepted": str(strict), "audit_report": str(report_path),
                "index_train": str(out), "train_rows": count, "index_sha256": file_digest(out),
                "index_contract": "raw_generated_h_pack_v1", "production_approved": False, "native_ready": False,
                "reader": "IndexClipDataset can read video/caption; actions/maps require an explicit H-pack adapter",
                "h3_cache_dataset_ready": False, "generated_vae_or_text_cache_built": False}
    atomic_json(out.with_suffix(".meta.json"), metadata)
    return metadata
