"""Four-tier storage lifecycle, shared target store, L1 immediate purge, ring logs, and disk quotas."""
from __future__ import annotations

import hashlib
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import numpy as np

from src.science.scoring.diagnostics import quantize_pae_u8
from .store import FlywheelStore


def ensure_shared_target(target_id: str, source_dossier: Path, shared_root: Path) -> Path:
    """Copy target dossier once into content-addressed runs/_shared_targets/<target>_<sha12>/."""
    source_dossier = Path(source_dossier)
    files = sorted(p for p in source_dossier.iterdir() if p.is_file())
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    dest = Path(shared_root) / f"{target_id}_{h.hexdigest()[:12]}"
    if dest.exists() and (dest / ".complete").is_file():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        target_file = dest / f.name
        if not target_file.exists():
            shutil.copy2(f, target_file)
    (dest / ".complete").write_text(h.hexdigest())
    return dest


def evaluate_l0_promotion(
    store: FlywheelStore,
    candidate_id: str,
    target_id: str,
    ipsae_min: float | None,
    *,
    min_ipsae: float = 0.45,
    top_k: int = 50,
    is_cluster_rep: bool = False,
) -> bool:
    """Keep full CIF + quantized PAE only for high-scoring, Top-K, or cluster-representative designs."""
    if ipsae_min is None:
        return False
    if ipsae_min >= min_ipsae:
        return True
    if is_cluster_rep and ipsae_min >= 0.30:
        return True
    current_top = store.top_candidates(target_id, limit=top_k)
    if len(current_top) < top_k:
        return ipsae_min > 0.0
    floor_top = float(current_top[-1]["ipsae_worst"] or 0.0)
    return ipsae_min >= floor_top


def settle_batch_artifacts(
    store: FlywheelStore,
    job_id: str,
    target_id: str,
    scored_records: list[dict[str, Any]],
    scratch_dir: Path,
    assets_root: Path,
    *,
    tar_path: Path | None = None,
    remote_cleanup_fn: Callable[[], None] | None = None,
    min_ipsae_keep: float = 0.45,
    top_k_keep: int = 50,
) -> dict[str, Any]:
    """Promote qualifying artifacts to L0 (with uint8 PAE compression) and immediately purge L1 scratch."""
    scratch_dir = Path(scratch_dir)
    assets_root = Path(assets_root)
    kept, purged_bytes = 0, 0

    for rec in scored_records:
        cid = rec["candidate_id"]
        score = rec.get("ipsae_min")
        promote = evaluate_l0_promotion(
            store,
            cid,
            target_id,
            score,
            min_ipsae=min_ipsae_keep,
            top_k=top_k_keep,
            is_cluster_rep=bool(rec.get("is_cluster_rep", False)),
        )
        src_cif = Path(rec["structure_path"]) if rec.get("structure_path") else None
        src_npz = Path(rec["confidence_path"]) if rec.get("confidence_path") else None

        cif_rel, pae_rel = None, None
        if promote and src_cif and src_cif.is_file():
            c_dir = assets_root / target_id / cid
            c_dir.mkdir(parents=True, exist_ok=True)
            dst_cif = c_dir / f"s{rec['seed']}.cif"
            shutil.copy2(src_cif, dst_cif)
            cif_rel = str(dst_cif)
            if rec.get("pae") is not None and rec.get("plddt_vec") is not None:
                pae_out = c_dir / f"s{rec['seed']}_pae_u8.npz"
                quantize_pae_u8(rec["pae"], rec["plddt_vec"], pae_out)
                pae_rel = str(pae_out)
            elif src_npz and src_npz.is_file():
                with np.load(src_npz, allow_pickle=False) as d:
                    pae_out = c_dir / f"s{rec['seed']}_pae_u8.npz"
                    quantize_pae_u8(d["pae"], d["plddt"], pae_out)
                    pae_rel = str(pae_out)
            kept += 1

        store.record_candidate(
            cid,
            target_id=target_id,
            arm_id=rec["arm_id"],
            parent_backbone_id=rec.get("parent_backbone_id") or cid,
            parent_cid=rec.get("parent_cid"),
            cluster_id=rec.get("cluster_id"),
            sequence=rec["sequence"],
            t0_pass=bool(rec.get("t0_pass", True)),
            rejection_reasons=rec.get("rejection_reasons") or [],
            diagnostic_sig=rec.get("diagnostic_sig"),
            retention_tier="L0_KEEP" if promote else "AUDIT_ONLY",
            cif_relpath=cif_rel,
            pae_u8_relpath=pae_rel,
        )
        store.record_prediction(
            rec["prediction_id"],
            candidate_id=cid,
            protocol_digest=rec["protocol_digest"],
            seed=int(rec["seed"]),
            tier=rec.get("tier", "T2"),
            ipsae_min=score,
            ipsae_t_to_b=rec.get("ipsae_t_to_b"),
            ipsae_b_to_t=rec.get("ipsae_b_to_t"),
            ipsae_max=rec.get("ipsae_max"),
            plddt_binder=rec.get("plddt_binder"),
            plddt_complex=rec.get("plddt_complex"),
            assembly_status=rec.get("assembly_status"),
            glycan_min_dist_a=rec.get("glycan_min_dist_a"),
            clash_pairs=rec.get("clash_pairs"),
            independent_delta=rec.get("independent_delta"),
            peak_vram_mb=rec.get("peak_vram_mb"),
            inference_sec=rec.get("inference_sec"),
        )

    # Immediately unlink tar archive & hot scratch artifacts after DB commit
    if tar_path and Path(tar_path).is_file():
        purged_bytes += Path(tar_path).stat().st_size
        Path(tar_path).unlink()
    if scratch_dir.exists():
        for p in scratch_dir.rglob("*"):
            if p.is_file():
                purged_bytes += p.stat().st_size
        shutil.rmtree(scratch_dir, ignore_errors=True)
    if remote_cleanup_fn is not None:
        remote_cleanup_fn()

    return {"job_id": job_id, "l0_kept": kept, "total": len(scored_records), "purged_bytes": purged_bytes}


def configure_ring_logger(
    log_dir: Path,
    name: str = "flywheel",
    *,
    max_bytes: int = 8 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Create bounded ring-buffered fault logger (normal completions stay out of text logs)."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"flywheel.{name}")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    handler = RotatingFileHandler(log_dir / f"{name}.log", maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def prune_old_logs(log_dir: Path, *, max_total_mb: float = 500.0, ttl_hours: float = 48.0) -> dict[str, int]:
    """Delete fault log segments exceeding TTL or global ring-buffer byte ceiling."""
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return {"deleted_files": 0, "freed_bytes": 0}
    now = time.time()
    cutoff = now - ttl_hours * 3600.0
    deleted, freed = 0, 0
    files = sorted((p for p in log_dir.rglob("*") if p.is_file()), key=lambda p: p.stat().st_mtime)
    remaining = []
    for p in files:
        st = p.stat()
        if st.st_mtime < cutoff:
            freed += st.st_size
            deleted += 1
            p.unlink(missing_ok=True)
        else:
            remaining.append((st.st_mtime, st.st_size, p))
    total = sum(sz for _, sz, _ in remaining)
    limit = int(max_total_mb * 1024 * 1024)
    for _, sz, p in remaining:
        if total <= limit:
            break
        freed += sz
        deleted += 1
        total -= sz
        p.unlink(missing_ok=True)
    return {"deleted_files": deleted, "freed_bytes": freed}


def dir_bytes(root_dir: Path) -> int:
    if not root_dir.exists():
        return 0
    return sum(p.stat().st_size for p in root_dir.rglob("*") if p.is_file() and not p.is_symlink())


def enforce_disk_quota(
    root_dir: Path,
    store: FlywheelStore,
    *,
    soft_gb: float = 10.0,
    hard_gb: float = 20.0,
    top_k_keep: int = 50,
    min_ipsae_keep: float = 0.45,
) -> dict[str, Any]:
    """Enforce 10 GB soft GC + 20 GB hard circuit breaker so runaway growth is impossible."""
    root_dir = Path(root_dir)
    before_bytes = dir_bytes(root_dir)
    before_gb = before_bytes / (1024 ** 3)
    gc_triggered = False
    freed = 0

    if before_gb >= soft_gb:
        gc_triggered = True
        log_res = prune_old_logs(root_dir / "logs")
        freed += log_res["freed_bytes"]
        scratch_dir = root_dir / "scratch"
        if scratch_dir.is_dir():
            for job_dir in sorted(scratch_dir.iterdir()):
                if not job_dir.is_dir():
                    continue
                if time.time() - job_dir.stat().st_mtime > 3600:
                    freed += dir_bytes(job_dir)
                    shutil.rmtree(job_dir, ignore_errors=True)
        # Demote below-threshold non-Top-K L0 structures to AUDIT_ONLY when soft watermark exceeded
        for t in store.query_all("SELECT target_id FROM targets"):
            tid = t["target_id"]
            top_ids = {r["candidate_id"] for r in store.top_candidates(tid, limit=top_k_keep)}
            for cand in store.query_all(
                "SELECT candidate_id, cif_relpath, pae_u8_relpath FROM candidates WHERE target_id=? AND retention_tier='L0_KEEP'",
                (tid,),
            ):
                if cand["candidate_id"] in top_ids:
                    continue
                best_row = store.query_all(
                    "SELECT MAX(ipsae_min) AS best FROM predictions WHERE candidate_id=?",
                    (cand["candidate_id"],),
                )
                best_v = float(best_row[0]["best"] or 0.0) if best_row else 0.0
                if best_v < min_ipsae_keep:
                    for path_s in (cand.get("cif_relpath"), cand.get("pae_u8_relpath")):
                        if path_s:
                            p = Path(path_s)
                            if p.is_file():
                                freed += p.stat().st_size
                                p.unlink(missing_ok=True)
                    with store.transaction() as db:
                        db.execute(
                            "UPDATE candidates SET retention_tier='AUDIT_ONLY', cif_relpath=NULL, pae_u8_relpath=NULL WHERE candidate_id=?",
                            (cand["candidate_id"],),
                        )

    after_bytes = dir_bytes(root_dir)
    after_gb = after_bytes / (1024 ** 3)
    disk_hold = after_gb >= hard_gb
    store.set_flag("disk_hold", {"active": disk_hold, "disk_used_gb": round(after_gb, 4), "hard_gb": hard_gb})
    return {
        "disk_used_gb": round(after_gb, 4),
        "before_gb": round(before_gb, 4),
        "gc_triggered": gc_triggered,
        "freed_bytes": max(freed, before_bytes - after_bytes),
        "disk_hold": disk_hold,
    }
