"""Horon-inspired SQLite WAL cognitive harness store with ACE empirical evidence counters."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from src.core.utils import utc_now

MEMORY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS concepts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL UNIQUE,
    kind            TEXT NOT NULL DEFAULT 'principle'
                    CHECK(kind IN ('principle','recipe','guardrail','failure_sig','target_card')),
    role            TEXT NOT NULL DEFAULT 'plain'
                    CHECK(role IN ('plain','sensor','logic','guard')),
    target_id       TEXT,
    when_to_read    TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL DEFAULT '',
    is_active       INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0, 1)),
    lifespan        TEXT CHECK(lifespan IS NULL OR lifespan IN ('turn','session','permanent')),
    activation_type TEXT CHECK(activation_type IS NULL OR activation_type IN ('CHAIN','AND','OR')),
    status          TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','retired')),
    hit_count       INTEGER NOT NULL DEFAULT 0,
    help_count      INTEGER NOT NULL DEFAULT 0,
    fail_count      INTEGER NOT NULL DEFAULT 0,
    block_count     INTEGER NOT NULL DEFAULT 0,
    evidence_json   TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS concepts_fts USING fts5(
    concept_id UNINDEXED,
    name,
    when_to_read,
    content,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS concept_tags (
    concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    tag        TEXT NOT NULL,
    PRIMARY KEY (concept_id, tag)
);

CREATE TABLE IF NOT EXISTS concept_transitions (
    from_concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    to_concept_id   INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    weight          REAL NOT NULL DEFAULT 1.0,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (from_concept_id, to_concept_id)
);

CREATE TABLE IF NOT EXISTS compose_members (
    parent_concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    member_concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    order_index       INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (parent_concept_id, order_index)
);

CREATE TABLE IF NOT EXISTS inhibitions (
    target_concept_id    INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    inhibitor_concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    PRIMARY KEY (target_concept_id, inhibitor_concept_id)
);

CREATE TABLE IF NOT EXISTS sensor_hooks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    sensor_concept_id INTEGER NOT NULL UNIQUE REFERENCES concepts(id) ON DELETE CASCADE,
    event_type        TEXT NOT NULL CHECK(event_type IN ('user_message','tool_call','tool_result','eval_settled')),
    tool              TEXT,
    match_pattern     TEXT NOT NULL,
    jev_question      TEXT,
    jev_threshold     REAL DEFAULT 0.6
);

CREATE TABLE IF NOT EXISTS tool_guards (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    guard_concept_id INTEGER NOT NULL UNIQUE REFERENCES concepts(id) ON DELETE CASCADE,
    tool             TEXT NOT NULL,
    args_pattern     TEXT NOT NULL,
    action           TEXT NOT NULL DEFAULT 'block' CHECK(action IN ('block','warn'))
);

CREATE TABLE IF NOT EXISTS hook_audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    tool       TEXT,
    concept_id INTEGER REFERENCES concepts(id) ON DELETE SET NULL,
    decision   TEXT NOT NULL,
    detail     TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_concepts_status_role ON concepts(status, role);
CREATE INDEX IF NOT EXISTS idx_concepts_target ON concepts(target_id, status);
CREATE INDEX IF NOT EXISTS idx_transitions_from ON concept_transitions(from_concept_id, weight DESC);
"""


def cjk_augmented_tokens(text: str) -> str:
    """Augment Chinese spans with overlapping bigrams so SQLite FTS5 unicode61 indexes CJK queries."""
    lower = str(text or "").casefold()
    toks = re.findall(r"[a-z0-9_.-]+", lower)
    for seg in re.findall(r"[\u4e00-\u9fff]+", lower):
        if len(seg) == 1:
            toks.append(seg)
        else:
            toks.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return " ".join(dict.fromkeys(toks))


class MemoryStore:
    """SQLite WAL store for Horon concepts, transitions, executable circuits, and ACE counters."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA temp_store=MEMORY")
        return con

    @contextmanager
    def transaction(self):
        with closing(self._connect()) as con:
            try:
                con.execute("BEGIN IMMEDIATE")
                yield con
                con.commit()
            except Exception:
                con.rollback()
                raise

    def init_schema(self) -> None:
        with closing(self._connect()) as con:
            con.executescript(MEMORY_SCHEMA_SQL)
            con.commit()

    def _sync_fts(self, db: sqlite3.Connection, cid: int, name: str, when_to_read: str, content: str) -> None:
        db.execute("DELETE FROM concepts_fts WHERE concept_id=?", (cid,))
        db.execute(
            "INSERT INTO concepts_fts(concept_id, name, when_to_read, content) VALUES (?,?,?,?)",
            (
                cid,
                f"{name} {cjk_augmented_tokens(name)}",
                f"{when_to_read} {cjk_augmented_tokens(when_to_read)}",
                f"{content} {cjk_augmented_tokens(content)}",
            ),
        )

    def upsert_concept(
        self,
        name: str,
        *,
        kind: str = "principle",
        role: str = "plain",
        when_to_read: str = "",
        content: str = "",
        target_id: str | None = None,
        tags: list[str] | None = None,
        is_active: int | None = None,
        lifespan: str | None = None,
        activation_type: str | None = None,
        status: str = "active",
        evidence: dict[str, Any] | None = None,
        append_content: bool = False,
    ) -> dict[str, Any]:
        """Incrementally create or patch a concept node (never wipes unrelated nodes)."""
        now = utc_now()
        if role == "sensor" and lifespan is None:
            lifespan = "session"
        if role in {"logic", "guard"} and activation_type is None:
            activation_type = "AND"
        if role == "plain":
            is_active = 0
            lifespan = None
            activation_type = None

        with self.transaction() as db:
            existing = db.execute("SELECT * FROM concepts WHERE name=?", (name,)).fetchone()
            if existing is None:
                cur = db.execute(
                    """
                    INSERT INTO concepts(name, kind, role, target_id, when_to_read, content, is_active,
                                         lifespan, activation_type, status, evidence_json, created_at, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        name, kind, role, target_id, when_to_read, content,
                        int(is_active or 0), lifespan, activation_type, status,
                        json.dumps(evidence or {}, ensure_ascii=False), now, now,
                    ),
                )
                cid = int(cur.lastrowid)
                final_wtr = when_to_read
                final_content = content
            else:
                cid = int(existing["id"])
                final_wtr = when_to_read if when_to_read else str(existing["when_to_read"])
                if append_content and content:
                    prev_c = str(existing["content"] or "").rstrip()
                    final_content = f"{prev_c}\n{content}".strip() if prev_c else content
                else:
                    final_content = content if content else str(existing["content"])
                prev_ev = json.loads(existing["evidence_json"] or "{}")
                if evidence:
                    prev_ev.update(evidence)
                final_active = int(existing["is_active"]) if is_active is None else int(is_active)
                db.execute(
                    """
                    UPDATE concepts SET
                        kind=?, role=?, target_id=COALESCE(?, target_id),
                        when_to_read=?, content=?, is_active=?,
                        lifespan=?, activation_type=?, status=?,
                        evidence_json=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        kind, role, target_id, final_wtr, final_content, final_active,
                        lifespan, activation_type, status,
                        json.dumps(prev_ev, ensure_ascii=False), now, cid,
                    ),
                )

            if tags is not None:
                for t in tags:
                    clean_t = str(t).strip().lower()
                    if clean_t:
                        db.execute("INSERT OR IGNORE INTO concept_tags(concept_id, tag) VALUES (?,?)", (cid, clean_t))
            if target_id:
                db.execute("INSERT OR IGNORE INTO concept_tags(concept_id, tag) VALUES (?,?)", (cid, target_id.lower()))
            self._sync_fts(db, cid, name, final_wtr, final_content)
        return self.get_concept(cid)  # type: ignore[return-value]

    def get_concept(self, key: int | str) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
                row = db.execute("SELECT * FROM concepts WHERE id=?", (int(key),)).fetchone()
            else:
                row = db.execute("SELECT * FROM concepts WHERE name=?", (str(key),)).fetchone()
            if not row:
                return None
            cid = int(row["id"])
            tags = [r["tag"] for r in db.execute("SELECT tag FROM concept_tags WHERE concept_id=? ORDER BY tag", (cid,))]
            next_nodes = [
                dict(r)
                for r in db.execute(
                    """
                    SELECT ct.to_concept_id AS id, c.name, ROUND(ct.weight, 3) AS weight
                    FROM concept_transitions ct
                    JOIN concepts c ON c.id = ct.to_concept_id
                    WHERE ct.from_concept_id=? AND c.status='active'
                    ORDER BY ct.weight DESC LIMIT 3
                    """,
                    (cid,),
                )
            ]
            guard = db.execute("SELECT tool, args_pattern, action FROM tool_guards WHERE guard_concept_id=?", (cid,)).fetchone()
            sensor = db.execute(
                "SELECT event_type, tool, match_pattern, jev_question, jev_threshold FROM sensor_hooks WHERE sensor_concept_id=?",
                (cid,),
            ).fetchone()
            out = dict(row)
            out["tags"] = tags
            out["evidence"] = json.loads(out.get("evidence_json") or "{}")
            out["suggested_next"] = next_nodes
            if guard:
                out["tool_guard"] = dict(guard)
            if sensor:
                out["sensor_hook"] = dict(sensor)
            return out

    def list_concepts(
        self,
        *,
        status: str = "active",
        tag: str | None = None,
        target_id: str | None = None,
        role: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if status and status != "all":
            clauses.append("c.status=?")
            args.append(status)
        if target_id:
            clauses.append("(c.target_id=? OR c.target_id IS NULL)")
            args.append(target_id)
        if role:
            clauses.append("c.role=?")
            args.append(role)
        join_sql = ""
        if tag:
            join_sql = "JOIN concept_tags ct ON ct.concept_id = c.id"
            clauses.append("ct.tag=?")
            args.append(tag.strip().lower())
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT DISTINCT c.id FROM concepts c {join_sql} {where} ORDER BY c.updated_at DESC, c.id ASC LIMIT ?"
        args.append(int(limit))
        with closing(self._connect()) as db:
            ids = [int(r["id"]) for r in db.execute(sql, args).fetchall()]
        return [c for cid in ids if (c := self.get_concept(cid)) is not None]

    def read_concepts(self, keys: list[int | str], *, record_transitions: bool = True) -> dict[str, Any]:
        """Read one or more concepts, bump hit_count, update co-reading transitions, and return suggestions."""
        found: list[dict[str, Any]] = []
        for k in keys:
            c = self.get_concept(k)
            if c is not None:
                found.append(c)
        if not found:
            return {"concepts": [], "you_may_also_need": []}

        now = utc_now()
        ids = [int(c["id"]) for c in found]
        with self.transaction() as db:
            for cid in ids:
                db.execute("UPDATE concepts SET hit_count = hit_count + 1 WHERE id=?", (cid,))
            if record_transitions and len(ids) >= 2:
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        a, b = ids[i], ids[j]
                        if a == b:
                            continue
                        for src, dst in ((a, b), (b, a)):
                            db.execute(
                                """
                                INSERT INTO concept_transitions(from_concept_id, to_concept_id, weight, updated_at)
                                VALUES (?,?,1.0,?)
                                ON CONFLICT(from_concept_id, to_concept_id) DO UPDATE SET
                                    weight = concept_transitions.weight + 1.0,
                                    updated_at = excluded.updated_at
                                """,
                                (src, dst, now),
                            )

        # Aggregate [YOU MAY ALSO NEED] neighbors excluding already-read nodes
        read_set = set(ids)
        suggestions: dict[int, dict[str, Any]] = {}
        with closing(self._connect()) as db:
            placeholders = ",".join("?" for _ in ids)
            rows = db.execute(
                f"""
                SELECT ct.to_concept_id AS id, c.name, c.when_to_read, SUM(ct.weight) AS score
                FROM concept_transitions ct
                JOIN concepts c ON c.id = ct.to_concept_id
                WHERE ct.from_concept_id IN ({placeholders}) AND c.status='active'
                GROUP BY ct.to_concept_id
                ORDER BY score DESC LIMIT 8
                """,
                ids,
            ).fetchall()
            for r in rows:
                rid = int(r["id"])
                if rid not in read_set:
                    suggestions[rid] = {
                        "id": rid,
                        "name": str(r["name"]),
                        "when_to_read": str(r["when_to_read"]),
                        "transition_weight": round(float(r["score"]), 3),
                    }
        refreshed = [c for cid in ids if (c := self.get_concept(cid)) is not None]
        return {
            "concepts": refreshed,
            "you_may_also_need": list(suggestions.values())[:5],
        }

    def add_transition(self, from_key: int | str, to_key: int | str, *, weight: float = 1.0) -> None:
        a = self.get_concept(from_key)
        b = self.get_concept(to_key)
        if not a or not b or a["id"] == b["id"]:
            return
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO concept_transitions(from_concept_id, to_concept_id, weight, updated_at)
                VALUES (?,?,?,?)
                ON CONFLICT(from_concept_id, to_concept_id) DO UPDATE SET
                    weight = MAX(concept_transitions.weight, excluded.weight),
                    updated_at = excluded.updated_at
                """,
                (int(a["id"]), int(b["id"]), float(weight), utc_now()),
            )

    def add_compose_member(self, parent_key: int | str, member_key: int | str, *, order_index: int = 1) -> None:
        p = self.get_concept(parent_key)
        m = self.get_concept(member_key)
        if not p or not m:
            raise ValueError(f"Unknown concept in compose_members: {parent_key!r} -> {member_key!r}")
        with self.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO compose_members(parent_concept_id, member_concept_id, order_index) VALUES (?,?,?)",
                (int(p["id"]), int(m["id"]), int(order_index)),
            )

    def add_inhibition(self, target_key: int | str, inhibitor_key: int | str) -> None:
        t = self.get_concept(target_key)
        inh = self.get_concept(inhibitor_key)
        if not t or not inh:
            raise ValueError(f"Unknown concept in inhibitions: {target_key!r} <- {inhibitor_key!r}")
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO inhibitions(target_concept_id, inhibitor_concept_id) VALUES (?,?)",
                (int(t["id"]), int(inh["id"])),
            )

    def upsert_sensor_hook(
        self,
        sensor_key: int | str,
        *,
        event_type: str,
        match_pattern: str,
        tool: str | None = None,
        jev_question: str | None = None,
        jev_threshold: float = 0.6,
    ) -> None:
        s = self.get_concept(sensor_key)
        if not s:
            raise ValueError(f"Unknown sensor concept: {sensor_key!r}")
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO sensor_hooks(sensor_concept_id, event_type, tool, match_pattern, jev_question, jev_threshold)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(sensor_concept_id) DO UPDATE SET
                    event_type=excluded.event_type, tool=excluded.tool,
                    match_pattern=excluded.match_pattern, jev_question=excluded.jev_question,
                    jev_threshold=excluded.jev_threshold
                """,
                (int(s["id"]), event_type, tool, match_pattern, jev_question, float(jev_threshold)),
            )

    def upsert_tool_guard(
        self,
        guard_key: int | str,
        *,
        tool: str,
        args_pattern: str,
        action: str = "block",
    ) -> None:
        g = self.get_concept(guard_key)
        if not g:
            raise ValueError(f"Unknown guard concept: {guard_key!r}")
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO tool_guards(guard_concept_id, tool, args_pattern, action)
                VALUES (?,?,?,?)
                ON CONFLICT(guard_concept_id) DO UPDATE SET
                    tool=excluded.tool, args_pattern=excluded.args_pattern, action=excluded.action
                """,
                (int(g["id"]), tool, args_pattern, action),
            )

    def set_active(self, key: int | str, active: bool) -> None:
        c = self.get_concept(key)
        if not c:
            return
        with self.transaction() as db:
            db.execute("UPDATE concepts SET is_active=?, updated_at=? WHERE id=?", (1 if active else 0, utc_now(), int(c["id"])))

    def record_evidence_outcome(
        self,
        key: int | str,
        *,
        helped: bool,
        evidence_patch: dict[str, Any] | None = None,
        retire_fail_threshold: int = 3,
    ) -> dict[str, Any] | None:
        """ACE-style empirical feedback loop: reward helpful concepts and auto-retire repeatedly ineffective recipes."""
        c = self.get_concept(key)
        if not c:
            return None
        cid = int(c["id"])
        ev = dict(c.get("evidence") or {})
        if evidence_patch:
            ev.update(evidence_patch)
        new_help = int(c["help_count"]) + (1 if helped else 0)
        new_fail = int(c["fail_count"]) + (0 if helped else 1)
        new_status = str(c["status"])
        if not helped and c["kind"] == "recipe" and new_fail >= retire_fail_threshold and new_help == 0:
            new_status = "retired"
        with self.transaction() as db:
            db.execute(
                "UPDATE concepts SET help_count=?, fail_count=?, status=?, evidence_json=?, updated_at=? WHERE id=?",
                (new_help, new_fail, new_status, json.dumps(ev, ensure_ascii=False), utc_now(), cid),
            )
        return self.get_concept(cid)

    def log_hook_event(self, event_type: str, decision: str, detail: str, *, tool: str | None = None, concept_id: int | None = None) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT INTO hook_audit_log(event_type, tool, concept_id, decision, detail, created_at) VALUES (?,?,?,?,?,?)",
                (event_type, tool, concept_id, decision, detail[:500], utc_now()),
            )

    def overview(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            counts = dict(
                db.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN status='active' THEN 1 ELSE 0 END) AS active,
                        SUM(CASE WHEN status='retired' THEN 1 ELSE 0 END) AS retired,
                        SUM(CASE WHEN role='guard' AND status='active' THEN 1 ELSE 0 END) AS active_guards,
                        SUM(CASE WHEN role='sensor' AND status='active' THEN 1 ELSE 0 END) AS active_sensors,
                        COALESCE(SUM(hit_count), 0) AS total_hits,
                        COALESCE(SUM(help_count), 0) AS total_helps,
                        COALESCE(SUM(block_count), 0) AS total_blocks
                    FROM concepts
                    """
                ).fetchone()
            )
            edges = int(db.execute("SELECT COUNT(*) FROM concept_transitions").fetchone()[0])
            recent_hooks = [
                dict(r)
                for r in db.execute(
                    """
                    SELECT h.*, c.name AS concept_name
                    FROM hook_audit_log h LEFT JOIN concepts c ON h.concept_id=c.id
                    ORDER BY h.id DESC LIMIT 20
                    """
                ).fetchall()
            ]
        return {
            "db_path": str(self.db_path),
            "counts": {k: int(v or 0) for k, v in counts.items()} | {"transition_edges": edges},
            "recent_hook_events": recent_hooks,
        }
