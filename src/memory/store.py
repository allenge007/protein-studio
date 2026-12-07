"""Horon-inspired SQLite WAL cognitive harness store with ACE empirical evidence counters."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable
import uuid

from src.core.utils import utc_now

MEMORY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS concepts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT NOT NULL UNIQUE,
    kind             TEXT NOT NULL DEFAULT 'principle'
                     CHECK(kind IN ('principle','recipe','guardrail','failure_sig','target_card')),
    role             TEXT NOT NULL DEFAULT 'plain'
                     CHECK(role IN ('plain','sensor','logic','guard','trigger')),
    target_id        TEXT,
    when_to_read     TEXT NOT NULL DEFAULT '',
    content          TEXT NOT NULL DEFAULT '',
    kb_path          TEXT NOT NULL DEFAULT '',
    is_active        INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0, 1)),
    lifespan         TEXT CHECK(lifespan IS NULL OR lifespan IN ('turn','session','permanent')),
    activation_type  TEXT CHECK(activation_type IS NULL OR activation_type IN ('CHAIN','AND','OR')),
    status           TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','retired')),
    pending_approval INTEGER NOT NULL DEFAULT 0 CHECK(pending_approval IN (0, 1)),
    hit_count        INTEGER NOT NULL DEFAULT 0,
    help_count       INTEGER NOT NULL DEFAULT 0,
    fail_count       INTEGER NOT NULL DEFAULT 0,
    block_count      INTEGER NOT NULL DEFAULT 0,
    evidence_json    TEXT NOT NULL DEFAULT '{}',
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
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
    event_type        TEXT NOT NULL CHECK(event_type IN (
                          'user_message','tool_call','tool_result','eval_settled',
                          'rsi_tick','failure_burst','arm_stagnant'
                      )),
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

CREATE TABLE IF NOT EXISTS policy_triggers (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger_concept_id  INTEGER NOT NULL UNIQUE REFERENCES concepts(id) ON DELETE CASCADE,
    action_type         TEXT NOT NULL CHECK(action_type IN (
                            'ADJUST_GEN_EVAL_RATIO',
                            'PROPOSE_ENGINE_SWITCH',
                            'WAKE_RESEARCH_SURVEY',
                            'TRIGGER_L3B_SANDBOX',
                            'PROMOTE_EXPLORE_SHARE'
                        )),
    action_payload_json TEXT NOT NULL DEFAULT '{}',
    cooldown_hours      REAL NOT NULL DEFAULT 6.0,
    last_fired_at       TEXT,
    requires_approval   INTEGER NOT NULL DEFAULT 1 CHECK(requires_approval IN (0, 1))
);

CREATE TABLE IF NOT EXISTS review_snapshots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type   TEXT NOT NULL CHECK(entity_type IN ('concept','policy','l3b_patch','wiki_proposal')),
    entity_key    TEXT NOT NULL,
    action_kind   TEXT NOT NULL CHECK(action_kind IN ('create','update','retire','merge')),
    review_mode   TEXT NOT NULL DEFAULT 'post_commit' CHECK(review_mode IN ('post_commit','pre_approval')),
    status        TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','approved','rolled_back','rejected')),
    title         TEXT NOT NULL,
    rationale     TEXT NOT NULL DEFAULT '',
    before_json   TEXT,
    after_json    TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    wiki_ref      TEXT,
    created_at    TEXT NOT NULL,
    resolved_at   TEXT
);

CREATE TABLE IF NOT EXISTS research_agendas (
    agenda_id      TEXT PRIMARY KEY,
    source_concept TEXT NOT NULL,
    target_id      TEXT,
    agenda_type    TEXT NOT NULL,
    priority       REAL NOT NULL DEFAULT 1.0,
    summary        TEXT NOT NULL,
    payload_json   TEXT NOT NULL DEFAULT '{}',
    status         TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','IN_PROGRESS','DONE','DISMISSED')),
    wiki_ref       TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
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
CREATE INDEX IF NOT EXISTS idx_reviews_status ON review_snapshots(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reviews_created ON review_snapshots(created_at DESC, id);
CREATE INDEX IF NOT EXISTS idx_reviews_resolved ON review_snapshots(resolved_at DESC, id) WHERE resolved_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_agendas_status ON research_agendas(status, priority DESC);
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

    def __init__(self, db_path: Path | str, *, read_only: bool = False):
        self.db_path = Path(db_path)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            con = sqlite3.connect(uri, uri=True, timeout=10.0)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA query_only=ON")
            con.execute("PRAGMA busy_timeout=5000")
            con.execute("PRAGMA temp_store=MEMORY")
            return con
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
            self._migrate_legacy_tables(con)
            con.executescript(MEMORY_SCHEMA_SQL)
            con.commit()

    def _migrate_legacy_tables(self, con: sqlite3.Connection) -> None:
        """Idempotently migrate existing SQLite DBs to add trigger role, kb_path, pending_approval, and rsi events."""
        row = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='concepts'").fetchone()
        if row and ("'trigger'" not in str(row["sql"]) or "kb_path" not in str(row["sql"])):
            cols = {r["name"] for r in con.execute("PRAGMA table_info(concepts)").fetchall()}
            kb_expr = "kb_path" if "kb_path" in cols else "''"
            pend_expr = "pending_approval" if "pending_approval" in cols else "0"
            con.execute("PRAGMA foreign_keys=OFF")
            con.execute("BEGIN IMMEDIATE")
            try:
                con.execute(
                    """
                    CREATE TABLE concepts_new (
                        id               INTEGER PRIMARY KEY AUTOINCREMENT,
                        name             TEXT NOT NULL UNIQUE,
                        kind             TEXT NOT NULL DEFAULT 'principle'
                                         CHECK(kind IN ('principle','recipe','guardrail','failure_sig','target_card')),
                        role             TEXT NOT NULL DEFAULT 'plain'
                                         CHECK(role IN ('plain','sensor','logic','guard','trigger')),
                        target_id        TEXT,
                        when_to_read     TEXT NOT NULL DEFAULT '',
                        content          TEXT NOT NULL DEFAULT '',
                        kb_path          TEXT NOT NULL DEFAULT '',
                        is_active        INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0, 1)),
                        lifespan         TEXT CHECK(lifespan IS NULL OR lifespan IN ('turn','session','permanent')),
                        activation_type  TEXT CHECK(activation_type IS NULL OR activation_type IN ('CHAIN','AND','OR')),
                        status           TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','retired')),
                        pending_approval INTEGER NOT NULL DEFAULT 0 CHECK(pending_approval IN (0, 1)),
                        hit_count        INTEGER NOT NULL DEFAULT 0,
                        help_count       INTEGER NOT NULL DEFAULT 0,
                        fail_count       INTEGER NOT NULL DEFAULT 0,
                        block_count      INTEGER NOT NULL DEFAULT 0,
                        evidence_json    TEXT NOT NULL DEFAULT '{}',
                        created_at       TEXT NOT NULL,
                        updated_at       TEXT NOT NULL
                    )
                    """
                )
                con.execute(
                    f"""
                    INSERT INTO concepts_new(
                        id, name, kind, role, target_id, when_to_read, content, kb_path,
                        is_active, lifespan, activation_type, status, pending_approval,
                        hit_count, help_count, fail_count, block_count, evidence_json, created_at, updated_at
                    )
                    SELECT
                        id, name, kind, role, target_id, when_to_read, content, {kb_expr},
                        is_active, lifespan, activation_type, status, {pend_expr},
                        hit_count, help_count, fail_count, block_count, evidence_json, created_at, updated_at
                    FROM concepts
                    """
                )
                con.execute("DROP TABLE concepts")
                con.execute("ALTER TABLE concepts_new RENAME TO concepts")
                con.commit()
            except Exception:
                con.rollback()
                raise
            finally:
                con.execute("PRAGMA foreign_keys=ON")

        sh_row = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='sensor_hooks'").fetchone()
        if sh_row and "'rsi_tick'" not in str(sh_row["sql"]):
            con.execute("PRAGMA foreign_keys=OFF")
            con.execute("BEGIN IMMEDIATE")
            try:
                con.execute(
                    """
                    CREATE TABLE sensor_hooks_new (
                        id                INTEGER PRIMARY KEY AUTOINCREMENT,
                        sensor_concept_id INTEGER NOT NULL UNIQUE REFERENCES concepts(id) ON DELETE CASCADE,
                        event_type        TEXT NOT NULL CHECK(event_type IN (
                                              'user_message','tool_call','tool_result','eval_settled',
                                              'rsi_tick','failure_burst','arm_stagnant'
                                          )),
                        tool              TEXT,
                        match_pattern     TEXT NOT NULL,
                        jev_question      TEXT,
                        jev_threshold     REAL DEFAULT 0.6
                    )
                    """
                )
                sh_cols = {r["name"] for r in con.execute("PRAGMA table_info(sensor_hooks)").fetchall()}
                if "id" in sh_cols:
                    con.execute(
                        """
                        INSERT INTO sensor_hooks_new(id, sensor_concept_id, event_type, tool, match_pattern, jev_question, jev_threshold)
                        SELECT id, sensor_concept_id, event_type, tool, match_pattern, jev_question, jev_threshold
                        FROM sensor_hooks
                        """
                    )
                else:
                    con.execute(
                        """
                        INSERT INTO sensor_hooks_new(sensor_concept_id, event_type, tool, match_pattern, jev_question, jev_threshold)
                        SELECT sensor_concept_id, event_type, tool, match_pattern, jev_question, jev_threshold
                        FROM sensor_hooks
                        """
                    )
                con.execute("DROP TABLE sensor_hooks")
                con.execute("ALTER TABLE sensor_hooks_new RENAME TO sensor_hooks")
                con.commit()
            except Exception:
                con.rollback()
                raise
            finally:
                con.execute("PRAGMA foreign_keys=ON")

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
        kb_path: str | None = None,
        target_id: str | None = None,
        tags: list[str] | None = None,
        is_active: int | None = None,
        lifespan: str | None = None,
        activation_type: str | None = None,
        status: str = "active",
        pending_approval: int | None = None,
        evidence: dict[str, Any] | None = None,
        append_content: bool = False,
    ) -> dict[str, Any]:
        """Incrementally create or patch a concept node (never wipes unrelated nodes)."""
        now = utc_now()
        if role == "sensor" and lifespan is None:
            lifespan = "session"
        if role in {"logic", "guard", "trigger"} and activation_type is None:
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
                    INSERT INTO concepts(name, kind, role, target_id, when_to_read, content, kb_path, is_active,
                                         lifespan, activation_type, status, pending_approval, evidence_json, created_at, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        name, kind, role, target_id, when_to_read, content, str(kb_path or ""),
                        int(is_active or 0), lifespan, activation_type, status, int(pending_approval or 0),
                        json.dumps(evidence or {}, ensure_ascii=False), now, now,
                    ),
                )
                cid = int(cur.lastrowid)
                final_wtr = when_to_read
                final_content = content
            else:
                cid = int(existing["id"])
                final_wtr = when_to_read if when_to_read else str(existing["when_to_read"])
                final_kb = str(existing["kb_path"] or "") if kb_path is None else str(kb_path)
                if append_content and content:
                    prev_c = str(existing["content"] or "").rstrip()
                    final_content = f"{prev_c}\n{content}".strip() if prev_c else content
                else:
                    final_content = content if content else str(existing["content"])
                prev_ev = json.loads(existing["evidence_json"] or "{}")
                if evidence:
                    prev_ev.update(evidence)
                final_active = int(existing["is_active"]) if is_active is None else int(is_active)
                final_pending = int(existing["pending_approval"]) if pending_approval is None else int(pending_approval)
                db.execute(
                    """
                    UPDATE concepts SET
                        kind=?, role=?, target_id=COALESCE(?, target_id),
                        when_to_read=?, content=?, kb_path=?, is_active=?,
                        lifespan=?, activation_type=?, status=?, pending_approval=?,
                        evidence_json=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        kind, role, target_id, final_wtr, final_content, final_kb, final_active,
                        lifespan, activation_type, status, final_pending,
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
            trigger = db.execute(
                "SELECT action_type, action_payload_json, cooldown_hours, last_fired_at, requires_approval FROM policy_triggers WHERE trigger_concept_id=?",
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
            if trigger:
                td = dict(trigger)
                td["action_payload"] = json.loads(td.pop("action_payload_json") or "{}")
                out["policy_trigger"] = td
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

    def upsert_policy_trigger(
        self,
        trigger_key: int | str,
        *,
        action_type: str,
        action_payload: dict[str, Any] | None = None,
        cooldown_hours: float = 6.0,
        requires_approval: bool = True,
    ) -> None:
        t = self.get_concept(trigger_key)
        if not t:
            raise ValueError(f"Unknown trigger concept: {trigger_key!r}")
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO policy_triggers(trigger_concept_id, action_type, action_payload_json, cooldown_hours, requires_approval)
                VALUES (?,?,?,?,?)
                ON CONFLICT(trigger_concept_id) DO UPDATE SET
                    action_type=excluded.action_type,
                    action_payload_json=excluded.action_payload_json,
                    cooldown_hours=excluded.cooldown_hours,
                    requires_approval=excluded.requires_approval
                """,
                (
                    int(t["id"]),
                    str(action_type),
                    json.dumps(action_payload or {}, ensure_ascii=False),
                    float(cooldown_hours),
                    1 if requires_approval else 0,
                ),
            )

    def mark_trigger_fired(self, concept_id: int) -> None:
        now = utc_now()
        with self.transaction() as db:
            db.execute("UPDATE policy_triggers SET last_fired_at=? WHERE trigger_concept_id=?", (now, int(concept_id)))
            db.execute("UPDATE concepts SET hit_count = hit_count + 1, updated_at=? WHERE id=?", (now, int(concept_id)))

    def _snapshot_concept_payload(self, concept: dict[str, Any] | None) -> dict[str, Any] | None:
        if concept is None:
            return None
        return {
            "id": int(concept["id"]),
            "name": str(concept["name"]),
            "kind": str(concept["kind"]),
            "role": str(concept["role"]),
            "target_id": concept.get("target_id"),
            "when_to_read": str(concept.get("when_to_read") or ""),
            "content": str(concept.get("content") or ""),
            "kb_path": str(concept.get("kb_path") or ""),
            "status": str(concept.get("status") or "active"),
            "lifespan": concept.get("lifespan"),
            "activation_type": concept.get("activation_type"),
            "tags": list(concept.get("tags") or []),
            "evidence": dict(concept.get("evidence") or {}),
            "tool_guard": concept.get("tool_guard"),
            "sensor_hook": concept.get("sensor_hook"),
            "policy_trigger": concept.get("policy_trigger"),
        }

    def record_review_snapshot(
        self,
        *,
        entity_type: str,
        entity_key: str,
        action_kind: str,
        review_mode: str,
        title: str,
        after: dict[str, Any],
        before: dict[str, Any] | None = None,
        rationale: str = "",
        evidence: dict[str, Any] | None = None,
        wiki_ref: str | None = None,
        coalesce_pending: bool = True,
    ) -> dict[str, Any] | None:
        """Record a Horon pre-mutation baseline snapshot (keeps earliest unapproved before_json on repeated edits).

        Invariant: never leave a 0-diff pending review snapshot. If a direct edit has
        ``before == after`` or a coalesced edit reverts back to the original baseline
        (``A -> B -> A``), the pending snapshot is skipped/auto-cancelled and ``None`` is returned.
        """
        now = utc_now()
        after_canon = json.dumps(after, sort_keys=True, ensure_ascii=False)
        before_canon = json.dumps(before, sort_keys=True, ensure_ascii=False) if before is not None else None
        with self.transaction() as db:
            existing = None
            if coalesce_pending:
                existing = db.execute(
                    """
                    SELECT * FROM review_snapshots
                    WHERE entity_type=? AND entity_key=? AND status='pending'
                    ORDER BY id ASC LIMIT 1
                    """,
                    (entity_type, str(entity_key)),
                ).fetchone()
            if existing is not None:
                sid = int(existing["id"])
                orig_before = json.loads(existing["before_json"]) if existing["before_json"] else None
                orig_before_canon = (
                    json.dumps(orig_before, sort_keys=True, ensure_ascii=False)
                    if orig_before is not None
                    else None
                )
                if orig_before_canon is not None and after_canon == orig_before_canon:
                    db.execute("DELETE FROM review_snapshots WHERE id=?", (sid,))
                    return None
                db.execute(
                    """
                    UPDATE review_snapshots SET
                        action_kind=?, review_mode=?, title=?, rationale=?,
                        after_json=?, evidence_json=?, wiki_ref=COALESCE(?, wiki_ref)
                    WHERE id=?
                    """,
                    (
                        action_kind,
                        review_mode,
                        title,
                        rationale or str(existing["rationale"] or ""),
                        json.dumps(after, ensure_ascii=False),
                        json.dumps(evidence or {}, ensure_ascii=False),
                        wiki_ref,
                        sid,
                    ),
                )
            else:
                if before_canon is not None and after_canon == before_canon:
                    return None
                cur = db.execute(
                    """
                    INSERT INTO review_snapshots(
                        entity_type, entity_key, action_kind, review_mode, status, title,
                        rationale, before_json, after_json, evidence_json, wiki_ref, created_at
                    )
                    VALUES (?,?,?,?, 'pending', ?,?,?,?,?,?,?)
                    """,
                    (
                        entity_type,
                        str(entity_key),
                        action_kind,
                        review_mode,
                        title,
                        rationale,
                        json.dumps(before, ensure_ascii=False) if before is not None else None,
                        json.dumps(after, ensure_ascii=False),
                        json.dumps(evidence or {}, ensure_ascii=False),
                        wiki_ref,
                        now,
                    ),
                )
                sid = int(cur.lastrowid)
        return self.get_review(sid)

    def stage_or_apply_concept(
        self,
        name: str,
        *,
        kind: str = "principle",
        role: str = "plain",
        when_to_read: str = "",
        content: str = "",
        kb_path: str | None = None,
        target_id: str | None = None,
        tags: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        append_content: bool = False,
        tool_guard: dict[str, Any] | None = None,
        sensor_hook: dict[str, Any] | None = None,
        policy_trigger: dict[str, Any] | None = None,
        require_approval: bool | None = None,
        rationale: str = "",
        wiki_ref: str | None = None,
    ) -> dict[str, Any]:
        """Authentic Horon Optimistic Post-Commit Review write:
        - Default (require_approval=False/None): apply neural concept immediately (including guard/sensor/trigger)
          and record a reversible ``post_commit`` baseline snapshot for human Commit or 1-click Rollback.
        - Opt-in (require_approval=True): stage as ``pre_approval`` until human explicitly approves.
        """
        existing = self.get_concept(name)
        before_snap = self._snapshot_concept_payload(existing)
        is_pre_approval = bool(require_approval)
        action_kind = "update" if existing is not None else "create"

        if is_pre_approval:
            final_wtr = when_to_read if when_to_read else str((existing or {}).get("when_to_read") or "")
            if append_content and existing and content:
                prev_c = str(existing.get("content") or "").rstrip()
                final_content = f"{prev_c}\n{content}".strip() if prev_c else content
            else:
                final_content = content if content else str((existing or {}).get("content") or "")
            final_kb = str((existing or {}).get("kb_path") or "") if kb_path is None else str(kb_path)
            proposed = {
                "name": name,
                "kind": kind,
                "role": role,
                "target_id": target_id or (existing or {}).get("target_id"),
                "when_to_read": final_wtr,
                "content": final_content,
                "kb_path": final_kb,
                "tags": list(tags) if tags is not None else list((existing or {}).get("tags") or []),
                "evidence": {**(existing or {}).get("evidence", {}), **(evidence or {})},
                "tool_guard": tool_guard if tool_guard is not None else (existing or {}).get("tool_guard"),
                "sensor_hook": sensor_hook if sensor_hook is not None else (existing or {}).get("sensor_hook"),
                "policy_trigger": policy_trigger if policy_trigger is not None else (existing or {}).get("policy_trigger"),
            }
            if existing is None:
                concept = self.upsert_concept(
                    name,
                    kind=kind,
                    role=role,
                    when_to_read=final_wtr,
                    content=final_content,
                    kb_path=final_kb,
                    target_id=target_id,
                    tags=tags,
                    pending_approval=1,
                    evidence=evidence,
                )
                entity_key = str(concept["id"])
            else:
                concept = existing
                entity_key = str(existing["id"])
            snap = self.record_review_snapshot(
                entity_type="concept",
                entity_key=entity_key,
                action_kind=action_kind,
                review_mode="pre_approval",
                title=f"[{role}] {name}",
                before=before_snap,
                after=proposed,
                rationale=rationale or f"High-leverage {role} mutation staged for human approval",
                evidence=proposed["evidence"],
                wiki_ref=wiki_ref or (final_kb or None),
            )
            return {"concept": concept, "review": snap, "applied": False}

        concept = self.upsert_concept(
            name,
            kind=kind,
            role=role,
            when_to_read=when_to_read,
            content=content,
            kb_path=kb_path,
            target_id=target_id,
            tags=tags,
            pending_approval=0,
            evidence=evidence,
            append_content=append_content,
        )
        if tool_guard:
            self.upsert_tool_guard(
                concept["id"],
                tool=str(tool_guard["tool"]),
                args_pattern=str(tool_guard.get("args_pattern") or ""),
                action=str(tool_guard.get("action") or "block"),
            )
        if sensor_hook:
            self.upsert_sensor_hook(
                concept["id"],
                event_type=str(sensor_hook["event_type"]),
                match_pattern=str(sensor_hook["match_pattern"]),
                tool=sensor_hook.get("tool"),
                jev_question=sensor_hook.get("jev_question"),
                jev_threshold=float(sensor_hook.get("jev_threshold", 0.6)),
            )
        if policy_trigger:
            self.upsert_policy_trigger(
                concept["id"],
                action_type=str(policy_trigger["action_type"]),
                action_payload=dict(policy_trigger.get("action_payload") or {}),
                cooldown_hours=float(policy_trigger.get("cooldown_hours", 6.0)),
                requires_approval=bool(policy_trigger.get("requires_approval", False)),
            )
        if tool_guard or sensor_hook or policy_trigger:
            concept = self.get_concept(concept["id"])  # type: ignore[assignment]
        after_snap = self._snapshot_concept_payload(concept) or {}
        snap = self.record_review_snapshot(
            entity_type="concept",
            entity_key=str(concept["id"]),
            action_kind=action_kind,
            review_mode="post_commit",
            title=f"[{role}] {name}",
            before=before_snap,
            after=after_snap,
            rationale=rationale or "Incremental Horon concept mutation (reversible snapshot)",
            evidence=concept.get("evidence") or {},
            wiki_ref=wiki_ref or (str(concept.get("kb_path") or "") or None),
        )
        return {"concept": concept, "review": snap, "applied": True}

    def _hydrate_review(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["before"] = json.loads(d["before_json"]) if d.get("before_json") else None
        d["after"] = json.loads(d["after_json"]) if d.get("after_json") else {}
        d["evidence"] = json.loads(d["evidence_json"]) if d.get("evidence_json") else {}
        return d

    def get_review(self, snapshot_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM review_snapshots WHERE id=?", (int(snapshot_id),)).fetchone()
        return self._hydrate_review(row)

    def list_reviews(
        self,
        *,
        status: str = "pending",
        entity_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if status and status != "all":
            clauses.append("status=?")
            args.append(status)
        if entity_type:
            clauses.append("entity_type=?")
            args.append(entity_type)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM review_snapshots {where} ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with closing(self._connect()) as db:
            rows = db.execute(sql, args).fetchall()
        return [r for row in rows if (r := self._hydrate_review(row)) is not None]

    def _apply_concept_dict(self, payload: dict[str, Any], *, pending_approval: int = 0) -> dict[str, Any]:
        c = self.upsert_concept(
            str(payload["name"]),
            kind=str(payload.get("kind") or "principle"),
            role=str(payload.get("role") or "plain"),
            when_to_read=str(payload.get("when_to_read") or ""),
            content=str(payload.get("content") or ""),
            kb_path=str(payload.get("kb_path") or ""),
            target_id=payload.get("target_id"),
            tags=list(payload.get("tags") or []),
            lifespan=payload.get("lifespan"),
            activation_type=payload.get("activation_type"),
            status=str(payload.get("status") or "active"),
            pending_approval=pending_approval,
            evidence=dict(payload.get("evidence") or {}),
        )
        cid = int(c["id"])
        tg = payload.get("tool_guard")
        if tg:
            self.upsert_tool_guard(
                cid,
                tool=str(tg["tool"]),
                args_pattern=str(tg["args_pattern"]),
                action=str(tg.get("action") or "block"),
            )
        sh = payload.get("sensor_hook")
        if sh:
            self.upsert_sensor_hook(
                cid,
                event_type=str(sh["event_type"]),
                match_pattern=str(sh["match_pattern"]),
                tool=sh.get("tool"),
                jev_question=sh.get("jev_question"),
                jev_threshold=float(sh.get("jev_threshold", 0.6)),
            )
        pt = payload.get("policy_trigger")
        if pt:
            self.upsert_policy_trigger(
                cid,
                action_type=str(pt["action_type"]),
                action_payload=dict(pt.get("action_payload") or {}),
                cooldown_hours=float(pt.get("cooldown_hours", 6.0)),
                requires_approval=bool(pt.get("requires_approval", True)),
            )
        return self.get_concept(cid)  # type: ignore[return-value]

    def approve_review(
        self,
        snapshot_id: int | None = None,
        *,
        approve_all: bool = False,
        exclude_pre_approval: bool = False,
        apply_callback: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Approve (commit) one or all pending review snapshots; activates pre_approval proposals."""
        if approve_all:
            targets = self.list_reviews(status="pending", limit=200)
            if exclude_pre_approval:
                targets = [r for r in targets if r.get("review_mode") != "pre_approval"]
        else:
            targets = (
                [r]
                if snapshot_id is not None and (r := self.get_review(snapshot_id)) and r["status"] == "pending"
                else []
            )
        approved_items: list[dict[str, Any]] = []
        now = utc_now()
        for snap in targets:
            extra_result: dict[str, Any] | None = None
            if snap["entity_type"] == "concept":
                if snap["review_mode"] == "pre_approval":
                    self._apply_concept_dict(snap["after"], pending_approval=0)
                else:
                    # Ensure concept is marked approved
                    c = self.get_concept(snap["entity_key"])
                    if c:
                        with self.transaction() as db:
                            db.execute("UPDATE concepts SET pending_approval=0 WHERE id=?", (int(c["id"]),))
            elif apply_callback is not None:
                extra_result = apply_callback(snap)
            with self.transaction() as db:
                db.execute(
                    "UPDATE review_snapshots SET status='approved', resolved_at=? WHERE id=?",
                    (now, int(snap["id"])),
                )
            self.log_hook_event("review_commit", "APPROVED", f"{snap['entity_type']}:{snap['title']}", concept_id=int(snap["entity_key"]) if snap["entity_type"] == "concept" and str(snap["entity_key"]).isdigit() else None)
            approved_items.append({"id": snap["id"], "entity_type": snap["entity_type"], "title": snap["title"], "extra": extra_result})
        return {"approved_count": len(approved_items), "approved": approved_items}

    def rollback_review(
        self,
        snapshot_id: int,
        *,
        rollback_callback: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Rollback a pending review snapshot back to its pre-mutation baseline (or discard staged proposal)."""
        snap = self.get_review(snapshot_id)
        if not snap:
            raise ValueError(f"Review snapshot not found: {snapshot_id}")
        if snap["status"] != "pending":
            return {"ok": False, "error": f"Snapshot {snapshot_id} is already {snap['status']}"}

        extra_result: dict[str, Any] | None = None
        if snap["entity_type"] == "concept":
            before = snap.get("before")
            if before is None:
                c = self.get_concept(snap["entity_key"]) or self.get_concept(str(snap["after"].get("name") or ""))
                if c is not None:
                    cid = int(c["id"])
                    with self.transaction() as db:
                        db.execute("DELETE FROM concepts_fts WHERE concept_id=?", (cid,))
                        db.execute("DELETE FROM concepts WHERE id=?", (cid,))
            else:
                # Restore exact baseline fields & side tables
                c = self._apply_concept_dict(before, pending_approval=0)
                cid = int(c["id"])
                with self.transaction() as db:
                    if not before.get("tool_guard"):
                        db.execute("DELETE FROM tool_guards WHERE guard_concept_id=?", (cid,))
                    if not before.get("sensor_hook"):
                        db.execute("DELETE FROM sensor_hooks WHERE sensor_concept_id=?", (cid,))
                    if not before.get("policy_trigger"):
                        db.execute("DELETE FROM policy_triggers WHERE trigger_concept_id=?", (cid,))
                    db.execute("DELETE FROM concept_tags WHERE concept_id=?", (cid,))
                    for t in before.get("tags") or []:
                        db.execute("INSERT OR IGNORE INTO concept_tags(concept_id, tag) VALUES (?,?)", (cid, str(t).lower()))
        elif rollback_callback is not None:
            extra_result = rollback_callback(snap)

        new_status = "rejected" if snap["review_mode"] == "pre_approval" else "rolled_back"
        with self.transaction() as db:
            db.execute(
                "UPDATE review_snapshots SET status=?, resolved_at=? WHERE id=?",
                (new_status, utc_now(), int(snapshot_id)),
            )
        self.log_hook_event("review_commit", new_status.upper(), f"{snap['entity_type']}:{snap['title']}")
        return {"ok": True, "id": snapshot_id, "status": new_status, "title": snap["title"], "extra": extra_result}

    def create_agenda(
        self,
        *,
        source_concept: str,
        agenda_type: str,
        summary: str,
        target_id: str | None = None,
        priority: float = 1.0,
        payload: dict[str, Any] | None = None,
        wiki_ref: str | None = None,
        dedup_open: bool = True,
    ) -> dict[str, Any]:
        """Record an open research agenda emitted by Horon policy trigger neurons."""
        now = utc_now()
        with self.transaction() as db:
            if dedup_open:
                existing = db.execute(
                    """
                    SELECT * FROM research_agendas
                    WHERE source_concept=? AND agenda_type=? AND COALESCE(target_id,'')=COALESCE(?,'') AND status='OPEN'
                    LIMIT 1
                    """,
                    (source_concept, agenda_type, target_id),
                ).fetchone()
                if existing is not None:
                    aid = str(existing["agenda_id"])
                    db.execute(
                        "UPDATE research_agendas SET priority=MAX(priority, ?), summary=?, payload_json=?, updated_at=? WHERE agenda_id=?",
                        (float(priority), summary, json.dumps(payload or {}, ensure_ascii=False), now, aid),
                    )
                    row = db.execute("SELECT * FROM research_agendas WHERE agenda_id=?", (aid,)).fetchone()
                    out = dict(row)
                    out["payload"] = json.loads(out.get("payload_json") or "{}")
                    return out
            aid = f"agenda-{uuid.uuid4().hex[:8]}"
            db.execute(
                """
                INSERT INTO research_agendas(agenda_id, source_concept, target_id, agenda_type, priority, summary, payload_json, status, wiki_ref, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,'OPEN',?,?,?)
                """,
                (aid, source_concept, target_id, agenda_type, float(priority), summary, json.dumps(payload or {}, ensure_ascii=False), wiki_ref, now, now),
            )
            row = db.execute("SELECT * FROM research_agendas WHERE agenda_id=?", (aid,)).fetchone()
            out = dict(row)
            out["payload"] = json.loads(out.get("payload_json") or "{}")
            return out

    def list_agendas(self, *, status: str = "OPEN", target_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if status and status != "all":
            clauses.append("status=?")
            args.append(status)
        if target_id:
            clauses.append("target_id=?")
            args.append(target_id.upper())
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT * FROM research_agendas {where} ORDER BY priority DESC, updated_at DESC LIMIT ?",
                (*args, int(limit)),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.get("payload_json") or "{}")
            out.append(d)
        return out

    def update_agenda(self, agenda_id: str, *, status: str | None = None, wiki_ref: str | None = None) -> dict[str, Any] | None:
        sets = ["updated_at=?"]
        vals: list[Any] = [utc_now()]
        if status is not None:
            sets.append("status=?")
            vals.append(status)
        if wiki_ref is not None:
            sets.append("wiki_ref=?")
            vals.append(wiki_ref)
        vals.append(agenda_id)
        with self.transaction() as db:
            db.execute(f"UPDATE research_agendas SET {', '.join(sets)} WHERE agenda_id=?", vals)
            row = db.execute("SELECT * FROM research_agendas WHERE agenda_id=?", (agenda_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = json.loads(d.get("payload_json") or "{}")
        return d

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
                        SUM(CASE WHEN role='guard' AND status='active' AND pending_approval=0 THEN 1 ELSE 0 END) AS active_guards,
                        SUM(CASE WHEN role='sensor' AND status='active' THEN 1 ELSE 0 END) AS active_sensors,
                        SUM(CASE WHEN role='trigger' AND status='active' AND pending_approval=0 THEN 1 ELSE 0 END) AS active_triggers,
                        COALESCE(SUM(hit_count), 0) AS total_hits,
                        COALESCE(SUM(help_count), 0) AS total_helps,
                        COALESCE(SUM(block_count), 0) AS total_blocks
                    FROM concepts
                    """
                ).fetchone()
            )
            edges = int(db.execute("SELECT COUNT(*) FROM concept_transitions").fetchone()[0])
            pending_reviews = int(db.execute("SELECT COUNT(*) FROM review_snapshots WHERE status='pending'").fetchone()[0])
            open_agendas = int(db.execute("SELECT COUNT(*) FROM research_agendas WHERE status='OPEN'").fetchone()[0])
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
            "counts": {k: int(v or 0) for k, v in counts.items()} | {
                "transition_edges": edges,
                "pending_reviews": pending_reviews,
                "open_agendas": open_agendas,
            },
            "recent_hook_events": recent_hooks,
        }
