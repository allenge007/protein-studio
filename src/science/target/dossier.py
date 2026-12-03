"""Fetch traceable S0 database evidence; interpretation remains with the stage agent."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import requests

from src.core.utils import atomic_json, timestamp
from .context import dossier_directory


class EvidenceCollector:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def fetch(self, name, url, *, params=None, binary=False):
        record = {"source_id": name, "requested_url": url, "retrieved_at": timestamp()}
        for attempt in range(2):
            try:
                response = requests.get(url, params=params, timeout=(15, 60),
                                        headers={"User-Agent": "protein-design-research/0.1"})
                record.update(source_url=response.url, http_status=response.status_code)
                response.raise_for_status()
                path = self.directory / name
                path.write_bytes(response.content)
                record.update(path=str(path), sha256=hashlib.sha256(response.content).hexdigest(),
                              status="RETRIEVED")
                if not binary:
                    record["data"] = response.json()
                return record
            except (requests.RequestException, ValueError) as exc:
                record.update(status="UNAVAILABLE", error=str(exc))
                if attempt == 0:
                    time.sleep(1)
        return record


def collect(run_path: Path, uniprot_id=None, pdb_ids=None, strategy_version=1, assemblies=None):
    manifest = json.loads((run_path / "manifest.json").read_text())
    from src.core.config import effective_profile_config
    campaign = effective_profile_config(manifest)
    profile = campaign.get("targets", {}).get(manifest["target_id"], {})
    accession = uniprot_id or profile.get("uniprot_id")
    if not accession or not re.fullmatch(r"[A-Z0-9]+(?:-[0-9]+)?", accession):
        raise ValueError("Resolve a UniProt accession before collecting target evidence")
    pdb_ids = pdb_ids or ([profile["reference_pdb"]] if profile.get("reference_pdb") else [])
    for pdb in pdb_ids:
        if not re.fullmatch(r"[A-Za-z0-9]{4}", pdb):
            raise ValueError("A four-character PDB accession is required")
    dossier = dossier_directory(run_path, strategy_version, manifest=manifest)
    collector = EvidenceCollector(dossier / "sources")
    base_accession = accession.split("-")[0]
    jobs = [("uniprot.json", f"https://rest.uniprot.org/uniprotkb/{base_accession}.json", {})]
    query = f'({manifest["target_id"]} OR {base_accession}) AND (nanobody OR antibody OR binder OR structure)'
    jobs.append(("literature.json", "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                 {"params": {"query": query, "format": "json", "pageSize": 30, "resultType": "core"}}))
    for pdb in pdb_ids:
        lower = pdb.lower()
        jobs.extend([
            (f"{lower}-entry.json", f"https://data.rcsb.org/rest/v1/core/entry/{pdb.upper()}", {}),
            (f"{lower}-uniprot-mapping.json", f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{lower}", {}),
            (f"{lower}-summary.json", f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/summary/{lower}", {}),
            (f"{lower}-molecules.json", f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/molecules/{lower}", {}),
            (f"{lower}.cif", f"https://files.rcsb.org/download/{pdb.upper()}.cif", {"binary": True}),
        ])
    for specification in assemblies or []:
        pdb, assembly_id = specification.split(":", 1)
        if not re.fullmatch(r"[A-Za-z0-9]{4}", pdb) or not re.fullmatch(r"[0-9]+", assembly_id):
            raise ValueError("Specify a source-backed biological assembly as PDB:ID")
        jobs.append((f"{pdb.lower()}-assembly{assembly_id}.cif",
                     f"https://files.rcsb.org/download/{pdb.upper()}-assembly{assembly_id}.cif", {"binary": True}))
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(lambda job: collector.fetch(job[0], job[1], **job[2]), jobs))
    by_id = {source["source_id"]: source for source in sources}
    uni = by_id["uniprot.json"].get("data")
    claims = []
    if uni:
        origin = by_id["uniprot.json"]
        selected = {"FUNCTION", "SUBUNIT", "SUBCELLULAR LOCATION", "PTM", "ALTERNATIVE PRODUCTS"}
        for i, annotation in enumerate(c for c in uni.get("comments", []) if c["commentType"] in selected):
            text = " ".join(t["value"] for t in annotation.get("texts", []))
            if text:
                claims.append({"claim_id": f"uniprot-comment-{i+1}", "subject": annotation["commentType"],
                               "claim": text, "evidence_type": "curated", "source_url": origin["source_url"],
                               "retrieved_at": origin["retrieved_at"], "supporting_excerpt": text,
                               "annotation": annotation, "uncertainty": "Underlying evidence varies; inspect ECO annotations"})
        for i, feature in enumerate(uni.get("features", [])):
            if feature["type"] in {"Signal", "Chain", "Domain", "Glycosylation", "Disulfide bond", "Transmembrane", "Topological domain"}:
                claims.append({"claim_id": f"uniprot-feature-{i+1}", "subject": feature["type"],
                               "claim": feature, "evidence_type": "curated", "source_url": origin["source_url"],
                               "retrieved_at": origin["retrieved_at"], "supporting_excerpt": feature.get("description", ""),
                               "uncertainty": "Annotation is not proof of occupancy in the experimental construct"})
    for source in sources:
        source["path"] = str(Path(source["path"]).relative_to(run_path)) if source.get("path") else None
        source.pop("data", None)
    bundle = {"target_id": manifest["target_id"], "requested_uniprot_id": accession,
              "species": uni.get("organism") if uni else None, "sequence": uni.get("sequence") if uni else None,
              "requested_profile": profile, "objective": manifest["objective"], "sources": sources,
              "curated_claims": claims, "scoring_protocol": campaign.get("protocol"),
              "open_questions": ["Stage agent must verify isoform/construct identity, assembly, reference partners, epitopes and countertargets against these sources",
                                 "Missing glycans are not evidence of no glycosylation; distinguish known occupancy from unmodelled sites"],
              "missing_sources": [s["source_id"] for s in sources if s["status"] != "RETRIEVED"]}
    atomic_json(dossier / "evidence_bundle.json", bundle)
    return {"evidence_bundle": str(dossier / "evidence_bundle.json"),
            "retrieved": sum(s["status"] == "RETRIEVED" for s in sources),
            "missing_sources": bundle["missing_sources"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--uniprot-id")
    parser.add_argument("--pdb", action="append")
    parser.add_argument("--strategy-version", type=int, default=1)
    parser.add_argument("--assembly", action="append", help="Chosen biological assembly PDB:ID; repeat for additional sources")
    args = parser.parse_args()
    print(json.dumps(collect(args.run.resolve(), args.uniprot_id, args.pdb, args.strategy_version, args.assembly), ensure_ascii=False))


if __name__ == "__main__":
    main()
