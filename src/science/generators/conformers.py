"""Resolve observed PDB alternate conformers for generator parsers, retaining provenance."""
from collections import defaultdict
from fractions import Fraction
import hashlib


def prepare_target(source, destination):
    """Select one residue-level altloc by mean occupancy; blank atoms are shared.

    RFantibody's HLT parser allocates a residue for every CA record, but fills
    coordinates using the first matching chain/residue. Duplicate alternate CA
    records consequently leave an all-zero residue. Keep the original S1 file and
    choose an observed conformer in the attempt input, without renumbering.
    """
    raw = source.read_bytes()
    lines = raw.decode("ascii").splitlines(keepends=True)
    alternatives = defaultdict(lambda: defaultdict(list))
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")) and line[16] != " ":
            key = (line[21], line[22:26].strip(), line[26].strip())
            alternatives[key][line[16]].append(Fraction(line[54:60].strip()))
    choices, selections = {}, []
    for key, labels in alternatives.items():
        occupancies = {label: sum(values) / len(values) for label, values in labels.items()}
        chosen = min(occupancies, key=lambda label: (-occupancies[label], label))
        choices[key] = chosen
        selections.append({"chain": key[0], "residue_number": key[1], "insertion_code": key[2],
                           "selected_altloc": chosen,
                           "mean_occupancy_by_altloc": {label: float(value) for label, value in occupancies.items()}})
    output, removed = [], 0
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM", "ANISOU")) and line[16] != " ":
            key = (line[21], line[22:26].strip(), line[26].strip())
            if line[16] != choices[key]:
                removed += line.startswith(("ATOM  ", "HETATM"))
                continue
            line = line[:16] + " " + line[17:]
        output.append(line)
    normalized = "".join(output).encode("ascii")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(normalized)
    return {"source_sha256": hashlib.sha256(raw).hexdigest(),
            "prepared_sha256": hashlib.sha256(normalized).hexdigest(),
            "policy": "One observed altloc per residue: highest mean occupancy, lexical label on ties; blank atoms retained; original numbering and S1 evidence unchanged",
            "residue_selections": selections, "removed_alternate_atom_records": removed}
