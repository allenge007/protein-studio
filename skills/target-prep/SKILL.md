---
name: target-prep
description: Prepare content-addressed shared target constructs, official residue scopes, cached target MSAs, epitope hotspots, and assembly/glycan context under `runs/_shared_targets/<TARGET>/`.
---

# Target Preparation Protocol

Every target is prepared **once** into a shared content-addressed directory `runs/_shared_targets/<TARGET>/` and reused read-only across all arms and GPU jobs (never copied per run).

## Required Artifacts per Target

1. `target_input.json`: Official UniProt ID, exact competition `residue_range`, oligomer chain list (`A`, `B`, `C` as required by official stoichiometry — e.g., `TFR1` homodimer, `TL1A`/`TNFA` homotrimers), `templates: false`, and `msa: "target_cached.a3m"`.
2. `target_cached.a3m`: Full-construct target MSA whose query sequence exactly matches the target chain sequence in `target_input.json`.
3. Optional assembly & glycan back-check context (`target_assembly_view.cif`, `epitopes.yaml`, `known_binders_blacklist.fasta`) when adding a new target outside the pre-staged 7 tracks.

## Invariants

- **No silent cropping for official scoring**: Official `ESMFold2` scoring always runs on the full official construct and stoichiometry. Never crop target residues or drop protomers to hide OOM; use verified memory-offload flags (`esmc_offload`, `triangle_early_release`, `lm_pair_offload`) instead.
- **Explicit glycan/competitor attribution**: Record covalently attached glycans and competing partner chains explicitly in target metadata; unresolved glycan coverage stays `unknown` (`NOT_EVALUATED`), never silently treated as `not_applicable`.
- **Natural control baseline**: Record same-protocol `ctrl_ipsae_min` in `targets` table so RSI can normalize gains across targets.
