"""Persistent target-only ColabFold MSA requests, with exact-query validation."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

import requests

from src.core.utils import atomic_json, timestamp
from .context import dossier_directory


def fasta_records(text):
    records = []
    for line in text.replace("\x00", "").splitlines():
        if line.startswith(">"):
            records.append([line[1:], ""])
        elif line.strip() and not line.startswith("#"):
            if not records:
                raise ValueError("Alignment sequence precedes its FASTA header")
            records[-1][1] += line.strip()
    return records


def aligned_sequence(sequence):
    return "".join(c for c in sequence if not c.islower() and c != ".")


def validate_a3m(text, query):
    records = fasta_records(text)
    if not records or aligned_sequence(records[0][1]).replace("-", "") != query:
        raise ValueError("MSA query does not match the exact evaluation target sequence")
    if any(len(aligned_sequence(row[1])) != len(query) for row in records):
        raise ValueError("MSA alignment columns do not match the target")
    return records


def reuse_cached_msa(run, directory, identity, query):
    """Reuse exact-query, exact-protocol results from this target's earlier runs."""
    state_path, output = directory / "msa_request.json", directory / "target_cached.a3m"
    if state_path.exists() or output.exists():
        return None  # Never overwrite an in-flight ticket or an existing result.
    candidates = [run / "1_target_dossier"]
    candidates += sorted(run.parent.glob("*/1_target_dossier"), reverse=True)
    for source in candidates:
        if source == directory or not (source / "msa_request.json").is_file():
            continue
        prior = json.loads((source / "msa_request.json").read_text())
        cached = source / "target_cached.a3m"
        if prior.get("status") != "COMPLETE" or not cached.is_file() or any(prior.get(k) != v for k, v in identity.items()):
            continue
        text = cached.read_text()
        try:
            validate_a3m(text, query)
        except ValueError:
            continue
        checksum = hashlib.sha256(cached.read_bytes()).hexdigest()
        if prior.get("msa_sha256") and prior["msa_sha256"] != checksum:
            continue
        shutil.copyfile(cached, output)
        state = {**prior, "reused_from": os.path.relpath(source / "msa_request.json", run),
                 "reused_at": timestamp(), "msa_sha256": checksum,
                 "source_request_sha256": hashlib.sha256((source / "msa_request.json").read_bytes()).hexdigest()}
        atomic_json(state_path, state)
        return state
    return None


def prepare_msa(run, endpoint="https://api.colabfold.com", wait_seconds=0, strategy_version=1, *, cache_only=False):
    directory = dossier_directory(run, strategy_version)
    query = fasta_records((directory / "target.fasta").read_text())[0][1]
    identity = {"sequence_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "endpoint": endpoint.rstrip("/"), "mode": "env", "templates": False, "paired": False}
    state_path = directory / "msa_request.json"
    reuse_cached_msa(run, directory, identity, query)
    original = run / "1_target_dossier"
    if directory != original and not state_path.exists() and (original / "msa_request.json").exists():
        prior = json.loads((original / "msa_request.json").read_text())
        if prior.get("status") == "COMPLETE" and all(prior.get(k) == v for k, v in identity.items()):
            validate_a3m((original / "target_cached.a3m").read_text(), query)
            shutil.copyfile(original / "target_cached.a3m", directory / "target_cached.a3m")
            atomic_json(state_path, {**prior, "reused_from": str((original / "msa_request.json").relative_to(run))})
    state = json.loads(state_path.read_text()) if state_path.exists() else {**identity, "status": "NOT_SUBMITTED"}
    if any(state.get(k) != v for k, v in identity.items()):
        raise ValueError("Existing MSA request belongs to a different sequence or protocol")
    output = directory / "target_cached.a3m"
    if output.exists() and state["status"] == "COMPLETE":
        validate_a3m(output.read_text(), query)
        preparation_path = directory / "preparation.json"
        if preparation_path.exists():
            preparation = json.loads(preparation_path.read_text())
            preparation.update(msa_status="COMPLETE", msa=state)
            atomic_json(preparation_path, preparation)
        return state
    if cache_only:
        return state
    session = requests.Session()
    session.headers["User-Agent"] = "protein-design-runtime/0.1 target-only-research"
    base = identity["endpoint"]
    if not state.get("ticket_id"):
        if state["status"] == "SUBMISSION_UNKNOWN":
            return state
        state.update(status="SUBMISSION_UNKNOWN", submitted_at=timestamp())
        atomic_json(state_path, state)
        response = session.post(base + "/ticket/msa", data={"q": f">101\n{query}\n", "mode": "env"}, timeout=(15, 60))
        response.raise_for_status()
        reply = response.json()
        state.update(status=reply["status"], ticket_id=reply.get("id"), last_reply=reply)
        atomic_json(state_path, state)
        if not state.get("ticket_id"):
            return state
    deadline = time.monotonic() + wait_seconds
    while True:
        response = session.get(base + "/ticket/" + state["ticket_id"], timeout=(15, 60))
        response.raise_for_status()
        reply = response.json()
        state.update(status=reply["status"], last_reply=reply, checked_at=timestamp())
        atomic_json(state_path, state)
        if state["status"] == "COMPLETE":
            response = session.get(base + "/result/download/" + state["ticket_id"], timeout=(15, 120))
            response.raise_for_status()
            raw = directory / "sources/s1/msa-result.tar.gz"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(response.content)
            entries, seen = [], set()
            with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
                for name in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"):
                    text = archive.extractfile(name).read().decode()
                    for header, sequence in validate_a3m(text, query):
                        if sequence not in seen:
                            entries.append((header, sequence))
                            seen.add(sequence)
            text = "".join(f">{header}\n{sequence}\n" for header, sequence in entries)
            validate_a3m(text, query)
            output.write_text(text)
            state.update(status="COMPLETE", completed_at=timestamp(), sequences=len(entries),
                         msa_sha256=hashlib.sha256(text.encode()).hexdigest(),
                         server_database_version=reply.get("database_version"),
                         database_version_note="Unknown unless returned by the server; preserve downloaded archive and retrieval time")
            atomic_json(state_path, state)
            preparation_path = directory / "preparation.json"
            if preparation_path.exists():
                preparation = json.loads(preparation_path.read_text())
                preparation.update(msa_status="COMPLETE", msa=state)
                atomic_json(preparation_path, preparation)
            return state
        if state["status"] not in {"PENDING", "RUNNING", "UNKNOWN"} or time.monotonic() >= deadline:
            return state
        time.sleep(min(5, max(0, deadline - time.monotonic())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://api.colabfold.com")
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--strategy-version", type=int, default=1)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare_msa(args.run.resolve(), args.endpoint, args.wait, args.strategy_version,
                                 cache_only=args.cache_only), indent=2))
