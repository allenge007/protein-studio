"""Zero-embedding SQLite FTS5 incremental passage indexer & Obsidian [[wikilinks]] graph store."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from src.core.utils import utc_now
from src.memory.store import cjk_augmented_tokens
from .vault import parse_markdown_note

WIKI_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS wiki_files (
    rel_path        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    note_type       TEXT NOT NULL DEFAULT 'note',
    targets_json    TEXT NOT NULL DEFAULT '[]',
    tags_json       TEXT NOT NULL DEFAULT '[]',
    horon_refs_json TEXT NOT NULL DEFAULT '[]',
    status          TEXT NOT NULL DEFAULT '',
    mtime_ns        INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    line_count      INTEGER NOT NULL DEFAULT 0,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wiki_passages (
    passage_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path    TEXT NOT NULL REFERENCES wiki_files(rel_path) ON DELETE CASCADE,
    heading     TEXT NOT NULL,
    line_start  INTEGER NOT NULL,
    line_end    INTEGER NOT NULL,
    body        TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS wiki_passages_fts USING fts5(
    passage_id UNINDEXED,
    rel_path,
    heading,
    body,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS wiki_links (
    src_path   TEXT NOT NULL REFERENCES wiki_files(rel_path) ON DELETE CASCADE,
    dst_target TEXT NOT NULL,
    dst_path   TEXT,
    label      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src_path, dst_target)
);

CREATE INDEX IF NOT EXISTS idx_wiki_passages_path ON wiki_passages(rel_path);
CREATE INDEX IF NOT EXISTS idx_wiki_links_dst ON wiki_links(dst_path);
"""


class WikiIndex:
    """Single-file SQLite FTS5 + explicit [[wikilink]] index over an Obsidian Markdown vault."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con:
            con.executescript(WIKI_INDEX_SCHEMA)
            con.commit()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def sync(self, vault_dir: Path, *, force_paths: set[str] | None = None) -> dict[str, Any]:
        """Incrementally index changed Markdown files and resolve Obsidian [[wikilinks]]."""
        vroot = Path(vault_dir).resolve()
        if not vroot.is_dir():
            return {"indexed": 0, "skipped": 0, "removed": 0, "total_files": 0}

        disk_files: dict[str, Path] = {}
        for p in sorted(vroot.rglob("*.md")):
            rel = p.relative_to(vroot).as_posix()
            if any(part.startswith(".") for part in Path(rel).parts):
                continue
            disk_files[rel] = p

        # Build Obsidian-style link lookup maps (exact relpath without .md, and case-insensitive stem)
        by_no_ext: dict[str, str] = {rel.removesuffix(".md").lower(): rel for rel in disk_files}
        by_stem: dict[str, str] = {}
        for rel in disk_files:
            stem = Path(rel).stem.lower()
            by_stem.setdefault(stem, rel)

        def _resolve_wikilink(target: str) -> str | None:
            clean = target.strip().lstrip("/").removesuffix(".md").lower()
            if clean in by_no_ext:
                return by_no_ext[clean]
            stem = Path(clean).name
            return by_stem.get(stem)

        indexed = 0
        skipped = 0
        removed = 0
        now = utc_now()

        with closing(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                existing = {
                    str(r["rel_path"]): (int(r["mtime_ns"]), str(r["sha256"]))
                    for r in con.execute("SELECT rel_path, mtime_ns, sha256 FROM wiki_files").fetchall()
                }
                # Prune deleted notes
                for old_rel in set(existing) - set(disk_files):
                    pids = [int(r["passage_id"]) for r in con.execute("SELECT passage_id FROM wiki_passages WHERE rel_path=?", (old_rel,)).fetchall()]
                    for pid in pids:
                        con.execute("DELETE FROM wiki_passages_fts WHERE passage_id=?", (pid,))
                    con.execute("DELETE FROM wiki_files WHERE rel_path=?", (old_rel,))
                    removed += 1

                for rel, fp in disk_files.items():
                    stat = fp.stat()
                    prev = existing.get(rel)
                    forced = bool(force_paths and rel in force_paths)
                    raw_bytes = fp.read_bytes()
                    sha = hashlib.sha256(raw_bytes).hexdigest()
                    raw = raw_bytes.decode("utf-8", errors="replace")
                    if not forced and prev is not None and prev[1] == sha:
                        if prev[0] != stat.st_mtime_ns:
                            con.execute("UPDATE wiki_files SET mtime_ns=? WHERE rel_path=?", (stat.st_mtime_ns, rel))
                        skipped += 1
                        continue

                    parsed = parse_markdown_note(raw, fallback_title=fp.stem)
                    old_pids = [int(r["passage_id"]) for r in con.execute("SELECT passage_id FROM wiki_passages WHERE rel_path=?", (rel,)).fetchall()]
                    for pid in old_pids:
                        con.execute("DELETE FROM wiki_passages_fts WHERE passage_id=?", (pid,))
                    con.execute("DELETE FROM wiki_passages WHERE rel_path=?", (rel,))
                    con.execute("DELETE FROM wiki_links WHERE src_path=?", (rel,))

                    con.execute(
                        """
                        INSERT INTO wiki_files(rel_path, title, note_type, targets_json, tags_json, horon_refs_json,
                                               status, mtime_ns, sha256, line_count, updated_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(rel_path) DO UPDATE SET
                            title=excluded.title, note_type=excluded.note_type,
                            targets_json=excluded.targets_json, tags_json=excluded.tags_json,
                            horon_refs_json=excluded.horon_refs_json, status=excluded.status,
                            mtime_ns=excluded.mtime_ns, sha256=excluded.sha256,
                            line_count=excluded.line_count, updated_at=excluded.updated_at
                        """,
                        (
                            rel,
                            parsed["title"],
                            parsed["note_type"],
                            json.dumps(parsed["targets"], ensure_ascii=False),
                            json.dumps(parsed["tags"], ensure_ascii=False),
                            json.dumps(parsed["horon_refs"], ensure_ascii=False),
                            str(parsed["frontmatter"].get("status") or ""),
                            int(stat.st_mtime_ns),
                            sha,
                            int(parsed["line_count"]),
                            now,
                        ),
                    )
                    for psg in parsed["passages"]:
                        cur = con.execute(
                            "INSERT INTO wiki_passages(rel_path, heading, line_start, line_end, body) VALUES (?,?,?,?,?)",
                            (rel, psg["heading"], int(psg["line_start"]), int(psg["line_end"]), psg["body"]),
                        )
                        pid = int(cur.lastrowid)
                        con.execute(
                            "INSERT INTO wiki_passages_fts(passage_id, rel_path, heading, body) VALUES (?,?,?,?)",
                            (
                                pid,
                                f"{rel} {cjk_augmented_tokens(rel)}",
                                f"{psg['heading']} {cjk_augmented_tokens(psg['heading'])}",
                                f"{psg['body']} {cjk_augmented_tokens(psg['body'])}",
                            ),
                        )
                    for lk in parsed["links"]:
                        dst = _resolve_wikilink(lk["target"])
                        con.execute(
                            "INSERT OR REPLACE INTO wiki_links(src_path, dst_target, dst_path, label) VALUES (?,?,?,?)",
                            (rel, lk["target"], dst, lk["label"]),
                        )
                    indexed += 1

                # Refresh any unresolved dst_path links when new files appear
                if indexed > 0 or removed > 0:
                    for row in con.execute("SELECT src_path, dst_target FROM wiki_links").fetchall():
                        resolved = _resolve_wikilink(str(row["dst_target"]))
                        con.execute(
                            "UPDATE wiki_links SET dst_path=? WHERE src_path=? AND dst_target=?",
                            (resolved, row["src_path"], row["dst_target"]),
                        )
                con.commit()
            except Exception:
                con.rollback()
                raise

        return {"indexed": indexed, "skipped": skipped, "removed": removed, "total_files": len(disk_files)}

    def indexed_content_signature(self) -> tuple[tuple[str, str], ...]:
        with closing(self._connect()) as con:
            rows = con.execute("SELECT rel_path, sha256 FROM wiki_files ORDER BY rel_path ASC").fetchall()
            return tuple(sorted((str(r["rel_path"]), str(r["sha256"])) for r in rows))

    def get_links(self, rel_path: str) -> dict[str, Any]:
        norm = str(rel_path).strip().lstrip("/")
        if not norm.endswith(".md"):
            norm = f"{norm}.md"
        with closing(self._connect()) as con:
            outgoing = [
                dict(r)
                for r in con.execute(
                    "SELECT dst_target, dst_path, label FROM wiki_links WHERE src_path=? ORDER BY dst_target",
                    (norm,),
                ).fetchall()
            ]
            backlinks = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT wl.src_path, wf.title, wl.label
                    FROM wiki_links wl
                    JOIN wiki_files wf ON wf.rel_path = wl.src_path
                    WHERE wl.dst_path=?
                    ORDER BY wl.src_path
                    """,
                    (norm,),
                ).fetchall()
            ]
        return {"path": norm, "outgoing": outgoing, "backlinks": backlinks}

    def get_links_with_sha(self, rel_path: str) -> tuple[str | None, dict[str, Any]]:
        norm = str(rel_path).strip().lstrip("/")
        if not norm.endswith(".md"):
            norm = f"{norm}.md"
        with closing(self._connect()) as con:
            con.execute("BEGIN DEFERRED")
            try:
                row = con.execute("SELECT sha256 FROM wiki_files WHERE rel_path=?", (norm,)).fetchone()
                sha = str(row["sha256"]) if row is not None else None
                outgoing = [
                    dict(r)
                    for r in con.execute(
                        "SELECT dst_target, dst_path, label FROM wiki_links WHERE src_path=? ORDER BY dst_target",
                        (norm,),
                    ).fetchall()
                ]
                backlinks = [
                    dict(r)
                    for r in con.execute(
                        """
                        SELECT wl.src_path, wf.title, wl.label
                        FROM wiki_links wl
                        JOIN wiki_files wf ON wf.rel_path = wl.src_path
                        WHERE wl.dst_path=?
                        ORDER BY wl.src_path
                        """,
                        (norm,),
                    ).fetchall()
                ]
                con.commit()
            except Exception:
                con.rollback()
                raise
        return sha, {"path": norm, "outgoing": outgoing, "backlinks": backlinks}

    def list_files(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            rows = con.execute("SELECT * FROM wiki_files ORDER BY rel_path ASC").fetchall()
            link_counts = {
                str(r["src_path"]): int(r["cnt"])
                for r in con.execute("SELECT src_path, COUNT(*) AS cnt FROM wiki_links GROUP BY src_path").fetchall()
            }
            back_counts = {
                str(r["dst_path"]): int(r["cnt"])
                for r in con.execute("SELECT dst_path, COUNT(*) AS cnt FROM wiki_links WHERE dst_path IS NOT NULL GROUP BY dst_path").fetchall()
            }
        out = []
        for r in rows:
            rel = str(r["rel_path"])
            out.append({
                "path": rel,
                "folder": str(Path(rel).parent.as_posix()) if "/" in rel else "",
                "title": str(r["title"]),
                "type": str(r["note_type"]),
                "targets": json.loads(r["targets_json"] or "[]"),
                "tags": json.loads(r["tags_json"] or "[]"),
                "horon_refs": json.loads(r["horon_refs_json"] or "[]"),
                "status": str(r["status"] or ""),
                "line_count": int(r["line_count"]),
                "outgoing_count": link_counts.get(rel, 0),
                "backlink_count": back_counts.get(rel, 0),
            })
        return out

    def stats(self) -> dict[str, int]:
        with closing(self._connect()) as con:
            n_files = int(con.execute("SELECT COUNT(*) FROM wiki_files").fetchone()[0])
            n_passages = int(con.execute("SELECT COUNT(*) FROM wiki_passages").fetchone()[0])
            n_links = int(con.execute("SELECT COUNT(*) FROM wiki_links").fetchone()[0])
        return {"files": n_files, "passages": n_passages, "links": n_links}
