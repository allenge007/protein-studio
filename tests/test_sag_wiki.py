"""Tests for Obsidian Research Vault + embedding-free SAG2-Wiki multi-hop retrieval."""
from __future__ import annotations

from pathlib import Path
import pytest

from src.memory.jev import JevConfig
from src.wiki import (
    WikiIndex,
    ensure_vault_initialized,
    list_vault_notes,
    read_vault_note,
    search_sag_wiki,
    write_or_append_note,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_vault_init_write_append_and_path_safety(tmp_path: Path):
    vault = tmp_path / "vault"
    out_dir = ensure_vault_initialized(REPO_ROOT, vault_dir=vault)
    assert out_dir == vault.resolve()
    assert len(list_vault_notes(vault)) >= 6  # starter notes copied from configs/vault_template

    # Create a new literature note
    res = write_or_append_note(
        vault,
        "02_literature/BindCraft_Notes.md",
        title="BindCraft Literature Summary",
        content="## Key Finding\nHallucination via AlphaFold2 backpropagation excels on flat interfaces.\nSee [[Multi_Engine_Selection]].",
        frontmatter={"type": "literature", "targets": ["TFR1"], "tags": ["bindcraft", "hallucination"], "horon_refs": ["trigger_alt_engine_research"]},
        log_entry="Added BindCraft summary",
    )
    assert res["path"] == "02_literature/BindCraft_Notes.md"
    assert any(lnk["target"] == "Multi_Engine_Selection" for lnk in res["links"])

    # Append a dated section to the same note
    appended = write_or_append_note(
        vault,
        "02_literature/BindCraft_Notes.md",
        content="Trial on TFR1 yielded 3 novel folds with low clash.",
        section="2026-12-03 TFR1 Trial",
        append=True,
    )
    assert "## 2026-12-03 TFR1 Trial" in appended["content"]
    assert "Hallucination via AlphaFold2" in appended["content"]

    # log.md chronicle recorded entry
    log_txt = (vault / "log.md").read_text(encoding="utf-8")
    assert "BindCraft_Notes" in log_txt

    # Path traversal blocked
    with pytest.raises(ValueError):
        write_or_append_note(vault, "../../escape.md", content="nope")


def test_incremental_wiki_index_and_backlinks(tmp_path: Path):
    vault = tmp_path / "vault"
    db = tmp_path / "wiki_index.sqlite"
    write_or_append_note(
        vault,
        "01_targets/EGFR.md",
        title="EGFR Brief",
        content="## Epitope\nFlat hydrophobic patch. Consider [[RFD4_Partial_Diffusion]].",
        frontmatter={"targets": ["EGFR"]},
    )
    write_or_append_note(
        vault,
        "04_models_and_recipes/RFD4_Partial_Diffusion.md",
        title="RFD4 Partial Diffusion",
        content="## Settings\nUse t=0.03 and 9 MPNN sequences per backbone.",
    )

    idx = WikiIndex(db)
    s1 = idx.sync(vault)
    assert s1["indexed"] >= 2
    assert s1["removed"] == 0

    # Second sync with unchanged files skips everything
    s2 = idx.sync(vault)
    assert s2["indexed"] == 0 and s2["skipped"] >= 2

    # Backlinks resolve EGFR.md -> RFD4_Partial_Diffusion.md
    links = idx.get_links("04_models_and_recipes/RFD4_Partial_Diffusion.md")
    assert any(b["src_path"] == "01_targets/EGFR.md" for b in links["backlinks"])

    # Deleting a note prunes its backlink on next sync
    (vault / "01_targets/EGFR.md").unlink()
    s3 = idx.sync(vault)
    assert s3["removed"] == 1
    assert not any(
        b["src_path"] == "01_targets/EGFR.md"
        for b in idx.get_links("04_models_and_recipes/RFD4_Partial_Diffusion.md")["backlinks"]
    )


def test_sag_wiki_multihop_wikilinks_implicit_terms_and_jev_mock(tmp_path: Path):
    vault = tmp_path / "vault"
    db = tmp_path / "wiki_index.sqlite"
    write_or_append_note(
        vault,
        "01_targets/TFR1.md",
        title="TFR1 Target",
        content="## Failure Mode\nTFR1 dimer frequently hits NO_CONTACT when initial backbone drifts. See [[Alternative_Engine_Guide]].",
        frontmatter={"targets": ["TFR1"], "tags": ["tfr1"]},
    )
    write_or_append_note(
        vault,
        "04_models_and_recipes/Alternative_Engine_Guide.md",
        title="Alternative Engine Guide",
        content="## Escalation\nSwitch from diffusion to BindCraft2 gradient hallucination or PPIFlow flow-matching for flat epitopes.",
        frontmatter={"tags": ["bindcraft2", "ppiflow"]},
    )
    write_or_append_note(
        vault,
        "_templates/noise.md",
        title="Template",
        content="TFR1 NO_CONTACT template placeholder",
    )
    # Add 15 decoy notes with partial query keywords so Alternative_Engine_Guide is NOT in Hop-1 prefilter
    for i in range(15):
        write_or_append_note(
            vault,
            f"03_experiments/Decoy_{i:02d}.md",
            title=f"Decoy {i:02d}",
            content=f"Routine TFR1 dimer telemetry snapshot {i:02d} with normal baseline metrics.",
        )

    # 1) Offline BM25 multi-hop discovers Alternative_Engine_Guide via [[wikilink]] on hop 2
    res_off = search_sag_wiki(
        vault,
        db,
        "TFR1 dimer NO_CONTACT",
        limit=5,
        max_hops=2,
        offline=True,
    )
    assert res_off["engine"] == "bm25_fallback"
    paths_off = [h["path"] for h in res_off["hits"]]
    assert "01_targets/TFR1.md" in paths_off
    assert "04_models_and_recipes/Alternative_Engine_Guide.md" in paths_off
    assert not any(p.startswith("_templates/") or p == "log.md" for p in paths_off)

    # 2) Mocked JEV scorer executes true SAG2 multi-hop scoring with engine='jev'
    def _fake_scorer(query_text: str, candidates: list[dict], _cfg=None) -> list[dict]:
        out = []
        for cand in candidates:
            hay = f"{cand.get('title', '')} {cand.get('text', '')}"
            if "NO_CONTACT" in hay:
                sc = 0.95
            elif "BindCraft2" in hay or "Alternative_Engine_Guide" in hay:
                sc = 0.86
            else:
                sc = 0.20
            out.append({"id": cand["id"], "score": sc})
        return out

    res_jev = search_sag_wiki(
        vault,
        db,
        "TFR1 dimer NO_CONTACT",
        limit=5,
        max_hops=2,
        offline=False,
        jev_cfg=JevConfig(enabled=True, model="typesafe/jev-preview", max_hop1_candidates=12),
        scorer_fn=_fake_scorer,
    )
    assert res_jev["engine"] == "jev"
    assert res_jev["hits"][0]["path"] == "01_targets/TFR1.md"
    assert any(h["path"] == "04_models_and_recipes/Alternative_Engine_Guide.md" and h["hop"] >= 2 for h in res_jev["hits"])

    # Utility helpers smoke check
    assert len(list_vault_notes(vault)) >= 2
    read_back = read_vault_note(vault, "01_targets/TFR1.md")
    assert "NO_CONTACT" in read_back["content"]
