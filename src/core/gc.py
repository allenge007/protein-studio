"""Four-tier storage lifecycle, shared target store, L1 immediate purge, ring logs, and disk quotas."""
from __future__ import annotations

import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import sqlite3
import stat as stat_mod
import time
from typing import Any, Callable
import uuid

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
    db: sqlite3.Connection | None = None,
) -> bool:
    """Keep full CIF + quantized PAE only for high-scoring, Top-K, or cluster-representative designs."""
    if ipsae_min is None:
        return False
    if ipsae_min >= min_ipsae:
        return True
    if is_cluster_rep and ipsae_min >= 0.30:
        return True
    current_top = (
        store.top_candidates_locked(db, target_id, limit=top_k)
        if db is not None
        else store.top_candidates(target_id, limit=top_k)
    )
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
    defer_cleanup: bool = False,
    min_ipsae_keep: float = 0.45,
    top_k_keep: int = 50,
    db: sqlite3.Connection | None = None,
    staged_writes: list[tuple[Path, Path]] | None = None,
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
            db=db,
        )
        src_cif = Path(rec["structure_path"]) if rec.get("structure_path") else None
        src_npz = Path(rec["confidence_path"]) if rec.get("confidence_path") else None

        cif_rel, pae_rel = None, None
        if promote and src_cif and src_cif.is_file():
            c_dir = assets_root / target_id / cid
            dst_cif = c_dir / f"s{rec['seed']}.cif"
            if staged_writes is not None:
                tmp_cif = c_dir / f".{dst_cif.name}.{uuid.uuid4().hex[:8]}.tmp"
                staged_writes.append((tmp_cif, dst_cif))
                c_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_cif, tmp_cif)
            else:
                c_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_cif, dst_cif)
            cif_rel = str(dst_cif)
            if rec.get("pae") is not None and rec.get("plddt_vec") is not None:
                pae_out = c_dir / f"s{rec['seed']}_pae_u8.npz"
                if staged_writes is not None:
                    tmp_pae = c_dir / f".{pae_out.stem}.{uuid.uuid4().hex[:8]}.tmp.npz"
                    staged_writes.append((tmp_pae, pae_out))
                    quantize_pae_u8(rec["pae"], rec["plddt_vec"], tmp_pae)
                else:
                    quantize_pae_u8(rec["pae"], rec["plddt_vec"], pae_out)
                pae_rel = str(pae_out)
            elif src_npz and src_npz.is_file():
                with np.load(src_npz, allow_pickle=False) as d:
                    pae_out = c_dir / f"s{rec['seed']}_pae_u8.npz"
                    if staged_writes is not None:
                        tmp_pae = c_dir / f".{pae_out.stem}.{uuid.uuid4().hex[:8]}.tmp.npz"
                        staged_writes.append((tmp_pae, pae_out))
                        quantize_pae_u8(d["pae"], d["plddt"], tmp_pae)
                    else:
                        quantize_pae_u8(d["pae"], d["plddt"], pae_out)
                    pae_rel = str(pae_out)
            kept += 1

        cand_kwargs = {
            "target_id": target_id,
            "arm_id": rec["arm_id"],
            "parent_backbone_id": rec.get("parent_backbone_id") or cid,
            "parent_cid": rec.get("parent_cid"),
            "cluster_id": rec.get("cluster_id"),
            "sequence": rec["sequence"],
            "t0_pass": bool(rec.get("t0_pass", True)),
            "rejection_reasons": rec.get("rejection_reasons") or [],
            "diagnostic_sig": rec.get("diagnostic_sig"),
            "retention_tier": "L0_KEEP" if promote else "AUDIT_ONLY",
            "cif_relpath": cif_rel,
            "pae_u8_relpath": pae_rel,
        }
        pred_kwargs = {
            "candidate_id": cid,
            "protocol_digest": rec["protocol_digest"],
            "seed": int(rec["seed"]),
            "tier": rec.get("tier", "T2"),
            "ipsae_min": score,
            "ipsae_t_to_b": rec.get("ipsae_t_to_b"),
            "ipsae_b_to_t": rec.get("ipsae_b_to_t"),
            "ipsae_max": rec.get("ipsae_max"),
            "plddt_binder": rec.get("plddt_binder"),
            "plddt_complex": rec.get("plddt_complex"),
            "assembly_status": rec.get("assembly_status"),
            "glycan_min_dist_a": rec.get("glycan_min_dist_a"),
            "clash_pairs": rec.get("clash_pairs"),
            "independent_delta": rec.get("independent_delta"),
            "peak_vram_mb": rec.get("peak_vram_mb"),
            "inference_sec": rec.get("inference_sec"),
        }
        if db is not None:
            store.record_candidate_locked(db, cid, **cand_kwargs)
            store.record_prediction_locked(db, rec["prediction_id"], **pred_kwargs)
        else:
            store.record_candidate(cid, **cand_kwargs)
            store.record_prediction(rec["prediction_id"], **pred_kwargs)

    # Immediately unlink tar archive & hot scratch artifacts after DB commit unless deferred by caller
    if not defer_cleanup:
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
    total = 0
    for p in root_dir.rglob("*"):
        try:
            if not p.is_symlink() and p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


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
            # Protect any scratch or handoff directories still referenced by QUEUED/DISPATCHING/RUNNING jobs
            protected_dirs: set[str] = set()
            for aj in store.query_all("SELECT job_id, payload_json FROM gpu_jobs WHERE status IN ('QUEUED','DISPATCHING','RUNNING')"):
                protected_dirs.add(str(aj["job_id"]))
                protected_dirs.add(f"handoff_{aj['job_id']}")
                try:
                    ap = json.loads(aj.get("payload_json") or "{}")
                except json.JSONDecodeError:
                    ap = {}
                hdir = ap.get("handoff_dir")
                if hdir:
                    protected_dirs.add(Path(str(hdir)).name)
                for bb in (ap.get("backbones") or []):
                    if isinstance(bb, dict) and bb.get("pdb_path"):
                        protected_dirs.add(Path(str(bb["pdb_path"])).parent.name)
            for job_dir in sorted(scratch_dir.iterdir()):
                if not job_dir.is_dir():
                    continue
                if job_dir.name in protected_dirs:
                    continue
                if time.time() - job_dir.stat().st_mtime > 3600:
                    freed += dir_bytes(job_dir)
                    shutil.rmtree(job_dir, ignore_errors=True)
        def _candidate_path_variants(path_s: str) -> list[Path]:
            p = Path(path_s)
            if p.is_absolute():
                return [p]
            # Match dashboard _resolve_under_runs(): project_root first, then flywheel root_dir
            return [root_dir.parent.parent / path_s, root_dir / path_s]

        def _lstat_or_none(p: Path) -> os.stat_result | None:
            try:
                return os.lstat(p)
            except FileNotFoundError:
                return None

        # Release lingering structure/PAE paths ONLY on un-promoted non-L0_KEEP rows inside a single BEGIN IMMEDIATE TX
        # (re-checking L0_KEEP status and protecting shared L0_KEEP files before unlinking).
        _ = (top_k_keep, min_ipsae_keep)
        for cand in store.query_all(
            """
            SELECT candidate_id, cif_relpath, pae_u8_relpath
            FROM candidates
            WHERE retention_tier != 'L0_KEEP'
              AND (cif_relpath IS NOT NULL OR pae_u8_relpath IS NOT NULL)
            """
        ):
            with store.transaction() as db:
                fresh = db.execute(
                    "SELECT retention_tier, cif_relpath, pae_u8_relpath FROM candidates WHERE candidate_id=?",
                    (cand["candidate_id"],),
                ).fetchone()
                if not fresh or str(fresh["retention_tier"] or "") == "L0_KEEP":
                    continue
                protected_raw: set[str] = set()
                protected_resolved: set[Path] = set()
                for l0_row in db.execute(
                    """
                    SELECT cif_relpath, pae_u8_relpath
                    FROM candidates
                    WHERE retention_tier = 'L0_KEEP'
                      AND (cif_relpath IS NOT NULL OR pae_u8_relpath IS NOT NULL)
                    """
                ).fetchall():
                    for k in ("cif_relpath", "pae_u8_relpath"):
                        lp = l0_row[k]
                        if lp:
                            lp_s = str(lp)
                            protected_raw.add(lp_s)
                            for variant in _candidate_path_variants(lp_s):
                                protected_resolved.add(variant)
                                try:
                                    protected_resolved.add(variant.resolve(strict=False))
                                except OSError:
                                    pass

                new_paths: dict[str, str | None] = {
                    "cif_relpath": fresh["cif_relpath"],
                    "pae_u8_relpath": fresh["pae_u8_relpath"],
                }
                for key in ("cif_relpath", "pae_u8_relpath"):
                    path_s = fresh[key]
                    if not path_s:
                        new_paths[key] = None
                        continue
                    path_str = str(path_s)
                    variants = _candidate_path_variants(path_str)
                    is_protected = path_str in protected_raw
                    if not is_protected:
                        for variant in variants:
                            if variant in protected_resolved:
                                is_protected = True
                                break
                            try:
                                if variant.resolve(strict=False) in protected_resolved:
                                    is_protected = True
                                    break
                            except OSError:
                                pass
                    if is_protected:
                        new_paths[key] = None
                        continue
                    try:
                        target_p: Path | None = None
                        st: os.stat_result | None = None
                        for cand_p in variants:
                            cand_st = _lstat_or_none(cand_p)
                            if cand_st is not None:
                                target_p = cand_p
                                st = cand_st
                                break
                        if st is None:
                            new_paths[key] = None
                        elif stat_mod.S_ISREG(st.st_mode):
                            sz = int(st.st_size)
                            try:
                                assert target_p is not None
                                target_p.unlink()
                            except FileNotFoundError:
                                sz = 0
                            freed += sz
                            new_paths[key] = None
                        else:
                            new_paths[key] = None
                    except OSError:
                        # PermissionError on os.lstat or unlink preserves DB pointer for next GC pass.
                        new_paths[key] = path_str

                if new_paths["cif_relpath"] != fresh["cif_relpath"] or new_paths["pae_u8_relpath"] != fresh["pae_u8_relpath"]:
                    db.execute(
                        """
                        UPDATE candidates
                        SET cif_relpath=?, pae_u8_relpath=?
                        WHERE candidate_id=? AND retention_tier != 'L0_KEEP'
                        """,
                        (new_paths["cif_relpath"], new_paths["pae_u8_relpath"], cand["candidate_id"]),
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
