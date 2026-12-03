"""Private, mmseqs-readable FASTA copies of recorded reference sets.

The recorded known-binder blacklist keeps provenance comments (lines beginning with
``#``) before the first record. MMseqs2 ``createdb`` in the pinned tool version treats
such a file as empty/invalid, and every T0 attempt then fails before any hit table is
written. The recorded blacklist itself is evidence and must not be rewritten, so each
search materializes a normalized copy inside its own attempt directory: comments are
dropped, record order and sequences are preserved, and concurrent tasks never share a
target database.
"""
from pathlib import Path

from src.science.target.msa import fasta_records


def private_reference_fasta(source, directory, name="references.fasta"):
    """Write a normalized copy of ``source`` under ``directory`` and return its path."""
    source = Path(source)
    records = fasta_records(source.read_text())
    if not records:
        raise ValueError(f"recorded reference FASTA {source} has no sequence records")
    for header, sequence in records:
        if not sequence:
            raise ValueError(f"recorded reference FASTA {source} has an empty record {header!r}")
    destination = Path(directory) / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records))
    return destination
