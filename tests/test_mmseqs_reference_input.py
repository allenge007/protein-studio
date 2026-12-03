"""Reference FASTA normalization for MMseqs2 novelty searches."""
from pathlib import Path

from src.science.scoring import official_novelty
from src.science.scoring.mmseqs_input import private_reference_fasta
from src.science.scoring.prefilter import search_blacklist

COMMENTED = """# provenance comment before the first record
# a second comment line
>alpha|role=control
ACDE
FGHI
>beta|role=control
KLMN
"""


def test_private_reference_fasta_drops_comments_and_preserves_records(tmp_path):
    source = tmp_path / "known_binders_blacklist.fasta"
    source.write_text(COMMENTED)
    original = source.read_bytes()
    reference = private_reference_fasta(source, tmp_path / "attempt", "blacklist_reference.fasta")
    assert source.read_bytes() == original
    assert reference.read_text() == ">alpha|role=control\nACDEFGHI\n>beta|role=control\nKLMN\n"
    assert reference != source


def test_private_reference_fasta_rejects_a_file_without_records(tmp_path):
    source = tmp_path / "empty.fasta"
    source.write_text("# only a comment\n")
    try:
        private_reference_fasta(source, tmp_path / "attempt")
    except ValueError as exc:
        assert "no sequence records" in str(exc)
    else:
        raise AssertionError("an empty reference set must not be silently searched")


class _Runner:
    def __init__(self):
        self.commands = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        if command[1] == "easy-search":
            Path(command[4]).write_text("query-a\ttarget-a\t0.5\t10\t0.9\t0.9\t1e-5\t50\n")
        return type("Result", (), {"stdout": "test-version\n", "returncode": 0})()


def test_t0_search_uses_a_private_normalized_reference(tmp_path, monkeypatch):
    source = tmp_path / "known_binders_blacklist.fasta"
    source.write_text(COMMENTED)
    work = tmp_path / "attempt_01" / "1_target_dossier"
    work.mkdir(parents=True)
    runner = _Runner()
    monkeypatch.setattr("src.science.scoring.prefilter.subprocess.run", runner)
    hits, metadata = search_blacklist(
        [{"candidate_id": "query-a", "sequence": "ACDEFGHIKLMN"}], source, work, "/test/mmseqs")
    search_command = runner.commands[0]
    assert search_command[3] == str(work / "blacklist_reference.fasta")
    assert search_command[3] != str(source)
    assert Path(search_command[3]).read_text().startswith(">alpha")
    assert hits["query-a"][0]["target"] == "target-a"
    assert metadata["command"] == search_command


def test_official_novelty_search_uses_a_private_normalized_reference(tmp_path, monkeypatch):
    source = tmp_path / "known_binders_blacklist.fasta"
    source.write_text(COMMENTED)
    runner = _Runner()
    monkeypatch.setattr("src.science.scoring.official_novelty.subprocess.run", runner)
    command, version, hits = official_novelty._search(
        {"query-a": "ACDEFGHIKLMN"}, source, tmp_path, "full_length", "/test/mmseqs", 0.8)
    assert command[3] == str(tmp_path / "full_length" / "references.fasta")
    assert command[3] != str(source)
    assert Path(command[3]).read_text().startswith(">alpha")
    assert version == "test-version"
    assert hits["query-a"][0]["identity_fraction"] == 0.5
