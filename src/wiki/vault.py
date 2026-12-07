"""Obsidian-compatible Markdown research vault reader, incremental writer, and frontmatter/wikilink parser."""
from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path
import re
import shutil
from typing import Any

import yaml

from src.core.config import load_local_settings

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]+)?(?:\|([^\[\]]+))?\]\]")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_INLINE_TAG_RE = re.compile(r"(?:^|\s)#([A-Za-z0-9_\-/]+)")

DEFAULT_VAULT_SUBDIRS = (
    "01_targets",
    "02_literature",
    "03_experiments",
    "04_models_and_recipes",
    "05_rsi_proposals",
    "_templates",
)


def resolve_vault_dir(project_root: Path) -> Path:
    """Resolve the active Obsidian vault path (configs/local/settings.yaml override or runs/vault/)."""
    root = Path(project_root).resolve()
    cfg = load_local_settings(root)
    custom = str(cfg.get("wiki_vault_dir") or "").strip()
    if custom:
        p = Path(custom).expanduser()
        return p.resolve() if p.is_absolute() else (root / p).resolve()
    return (root / "runs/vault").resolve()


def resolve_wiki_index_db(project_root: Path) -> Path:
    return Path(project_root).resolve() / "runs/_flywheel/wiki_index.sqlite"


def ensure_vault_initialized(project_root: Path, *, vault_dir: Path | None = None) -> Path:
    """Idempotently initialize an Obsidian vault from configs/vault_template without overwriting user notes."""
    root = Path(project_root).resolve()
    vdir = Path(vault_dir).resolve() if vault_dir is not None else resolve_vault_dir(root)
    vdir.mkdir(parents=True, exist_ok=True)
    for sub in DEFAULT_VAULT_SUBDIRS:
        (vdir / sub).mkdir(parents=True, exist_ok=True)

    tpl_dir = root / "configs/vault_template"
    if tpl_dir.is_dir():
        for src in tpl_dir.rglob("*.md"):
            rel = src.relative_to(tpl_dir)
            dst = vdir / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    return vdir


def _safe_note_path(vault_dir: Path, rel_path: str) -> Path:
    clean = str(rel_path or "").strip().lstrip("/")
    if not clean:
        raise ValueError("Note path must be non-empty")
    if not clean.endswith(".md"):
        clean = f"{clean}.md"
    vroot = Path(vault_dir).resolve()
    target = (vroot / clean).resolve()
    if not str(target).startswith(str(vroot) + "/") and target != vroot:
        raise ValueError(f"Path escapes vault root: {rel_path}")
    return target


def parse_markdown_note(text: str, *, fallback_title: str = "") -> dict[str, Any]:
    """Parse YAML frontmatter, title, headings, [[wikilinks]], tags, and section passages."""
    raw = str(text or "")
    frontmatter: dict[str, Any] = {}
    body = raw
    fm_lines = 0
    m = _FRONTMATTER_RE.match(raw)
    if m:
        try:
            loaded = yaml.safe_load(m.group(1))
            if isinstance(loaded, dict):
                frontmatter = loaded
        except yaml.YAMLError:
            frontmatter = {}
        fm_lines = raw[: m.end()].count("\n")
        body = raw[m.end() :]

    lines = body.splitlines()
    title = str(frontmatter.get("title") or "").strip()
    passages: list[dict[str, Any]] = []
    cur_heading = fallback_title or "Overview"
    cur_start = fm_lines + 1
    cur_buf: list[str] = []

    def _flush(end_line: int) -> None:
        chunk = "\n".join(cur_buf).strip()
        if chunk:
            passages.append({
                "heading": cur_heading,
                "line_start": cur_start,
                "line_end": max(cur_start, end_line),
                "body": chunk,
            })

    for idx, line in enumerate(lines, start=fm_lines + 1):
        hm = _HEADING_RE.match(line)
        if hm:
            level = len(hm.group(1))
            heading_text = hm.group(2).strip()
            if level == 1 and not title:
                title = heading_text
            _flush(idx - 1)
            cur_heading = heading_text
            cur_start = idx
            cur_buf = [line]
        else:
            cur_buf.append(line)
    _flush(fm_lines + len(lines))

    if not passages and body.strip():
        passages.append({
            "heading": title or fallback_title or "Overview",
            "line_start": fm_lines + 1,
            "line_end": fm_lines + max(1, len(lines)),
            "body": body.strip(),
        })

    # Ignore wikilinks inside fenced code blocks or inline code spans (e.g. `[[wikilinks]]`)
    body_no_code = re.sub(r"```.*?```", " ", body, flags=re.DOTALL)
    body_no_code = re.sub(r"`[^`\n]+`", " ", body_no_code)
    links: list[dict[str, str]] = []
    seen_targets: set[str] = set()
    for lm in _WIKILINK_RE.finditer(body_no_code):
        tgt = lm.group(1).strip()
        alias = (lm.group(2) or tgt).strip()
        if tgt and tgt not in seen_targets:
            seen_targets.add(tgt)
            links.append({"target": tgt, "label": alias})

    fm_tags = frontmatter.get("tags") or []
    if isinstance(fm_tags, str):
        fm_tags = [t.strip() for t in re.split(r"[,\s]+", fm_tags) if t.strip()]
    inline_tags = [m.group(1).strip().lower() for m in _INLINE_TAG_RE.finditer(body)]
    tags = list(dict.fromkeys([str(t).strip().lower() for t in fm_tags if str(t).strip()] + inline_tags))

    targets = frontmatter.get("targets") or []
    if isinstance(targets, str):
        targets = [targets]
    targets = [str(t).strip().upper() for t in targets if str(t).strip()]

    horon_refs = frontmatter.get("horon_refs") or []
    if isinstance(horon_refs, str):
        horon_refs = [horon_refs]
    horon_refs = [str(r).strip() for r in horon_refs if str(r).strip()]

    return {
        "title": title or fallback_title,
        "frontmatter": frontmatter,
        "note_type": str(frontmatter.get("type") or "note"),
        "targets": targets,
        "tags": tags,
        "horon_refs": horon_refs,
        "links": links,
        "passages": passages,
        "line_count": len(raw.splitlines()),
        "body": body,
    }


def list_vault_notes(vault_dir: Path, *, folder: str | None = None) -> list[dict[str, Any]]:
    """List all markdown notes inside the Obsidian vault with parsed metadata."""
    vroot = Path(vault_dir).resolve()
    if not vroot.is_dir():
        return []
    base = (vroot / folder.strip("/")).resolve() if folder else vroot
    if not str(base).startswith(str(vroot)) or not base.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for p in sorted(base.rglob("*.md")):
        rel = p.relative_to(vroot).as_posix()
        if any(part.startswith(".") for part in Path(rel).parts):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        parsed = parse_markdown_note(text, fallback_title=p.stem)
        items.append({
            "path": rel,
            "folder": str(Path(rel).parent.as_posix()) if "/" in rel else "",
            "title": parsed["title"],
            "type": parsed["note_type"],
            "targets": parsed["targets"],
            "tags": parsed["tags"],
            "horon_refs": parsed["horon_refs"],
            "links_out": [lk["target"] for lk in parsed["links"]],
            "line_count": parsed["line_count"],
            "status": str(parsed["frontmatter"].get("status") or ""),
            "updated": str(parsed["frontmatter"].get("updated") or ""),
        })
    return items


def read_vault_note(
    vault_dir: Path,
    rel_path: str,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
) -> dict[str, Any]:
    """Read an Obsidian markdown note (full or line-ranged) with parsed frontmatter & wikilinks."""
    vroot = Path(vault_dir).resolve()
    fp = _safe_note_path(vroot, rel_path)
    if not fp.is_file():
        raise FileNotFoundError(f"Vault note not found: {rel_path}")
    raw_bytes = fp.read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = raw_bytes.decode("utf-8", errors="replace")
    all_lines = raw.splitlines()
    parsed = parse_markdown_note(raw, fallback_title=fp.stem)

    if start_line is not None or end_line is not None:
        s = max(1, int(start_line or 1))
        e = min(len(all_lines), int(end_line or len(all_lines)))
        excerpt = "\n".join(all_lines[s - 1 : e])
    else:
        s, e = 1, len(all_lines)
        excerpt = raw

    return {
        "path": fp.relative_to(vroot).as_posix(),
        "abs_path": str(fp),
        "sha256": raw_sha,
        "title": parsed["title"],
        "type": parsed["note_type"],
        "frontmatter": parsed["frontmatter"],
        "targets": parsed["targets"],
        "tags": parsed["tags"],
        "horon_refs": parsed["horon_refs"],
        "links": parsed["links"],
        "line_count": len(all_lines),
        "range": [s, e],
        "content": excerpt,
    }


def _render_frontmatter(fm: dict[str, Any]) -> str:
    dumped = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{dumped}\n---\n\n"


def write_or_append_note(
    vault_dir: Path,
    rel_path: str,
    *,
    title: str | None = None,
    content: str = "",
    frontmatter: dict[str, Any] | None = None,
    section: str | None = None,
    append: bool = False,
    log_entry: str | None = None,
) -> dict[str, Any]:
    """Create, overwrite, or section-append an Obsidian-compliant Markdown note and update log.md."""
    vroot = Path(vault_dir).resolve()
    fp = _safe_note_path(vroot, rel_path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    norm_rel = fp.relative_to(vroot).as_posix()

    if fp.is_file() and (append or section):
        existing_raw = fp.read_text(encoding="utf-8")
        parsed = parse_markdown_note(existing_raw, fallback_title=fp.stem)
        fm = dict(parsed["frontmatter"])
        if frontmatter:
            for k, v in frontmatter.items():
                if isinstance(v, list) and isinstance(fm.get(k), list):
                    fm[k] = list(dict.fromkeys([*fm[k], *v]))
                else:
                    fm[k] = v
        fm["updated"] = today
        body = parsed["body"].rstrip()
        addition = content.strip()
        if section:
            sec_header = f"## {section.strip()}"
            pat = re.compile(rf"(?m)^##\s+{re.escape(section.strip())}\s*$")
            m = pat.search(body)
            if m:
                next_h = re.search(r"(?m)^##\s+", body[m.end() :])
                insert_at = m.end() + next_h.start() if next_h else len(body)
                before = body[:insert_at].rstrip()
                after = body[insert_at:].lstrip("\n")
                body = f"{before}\n\n{addition}\n\n{after}".rstrip() if after else f"{before}\n\n{addition}"
            else:
                body = f"{body}\n\n{sec_header}\n\n{addition}".strip()
        else:
            body = f"{body}\n\n{addition}".strip()
        final_text = (_render_frontmatter(fm) if fm else "") + body + "\n"
    else:
        fm = dict(frontmatter or {})
        fm.setdefault("id", re.sub(r"[^a-z0-9]+", "-", norm_rel.removesuffix(".md").lower()).strip("-"))
        fm.setdefault("type", _infer_note_type(norm_rel))
        fm.setdefault("status", "draft")
        fm.setdefault("created", today)
        fm["updated"] = today
        body = content.strip()
        if title and not body.startswith("# "):
            body = f"# {title.strip()}\n\n{body}".strip()
        final_text = _render_frontmatter(fm) + body + "\n"

    tmp = fp.with_suffix(".md.tmp")
    tmp.write_text(final_text, encoding="utf-8")
    tmp.replace(fp)

    # Append chronicle entry to log.md (unless writing log.md itself)
    if norm_rel != "log.md":
        log_fp = vroot / "log.md"
        wiki_link = f"[[{norm_rel.removesuffix('.md')}]]"
        entry = log_entry or f"更新 {wiki_link}" + (f"（节：`{section}`）" if section else "")
        line = f"- `{today}` {entry}\n"
        if log_fp.is_file():
            with log_fp.open("a", encoding="utf-8") as fh:
                fh.write(line)
        else:
            log_fp.write_text(f"---\nid: vault-log\ntype: log\nstatus: verified\n---\n\n# 科研演进编年史\n\n{line}", encoding="utf-8")

    return read_vault_note(vroot, norm_rel)


def _infer_note_type(rel_path: str) -> str:
    low = rel_path.lower()
    if low.startswith("01_targets/"):
        return "target"
    if low.startswith("02_literature/"):
        return "literature"
    if low.startswith("03_experiments/"):
        return "experiment"
    if low.startswith("04_models_and_recipes/"):
        return "model_recipe"
    if low.startswith("05_rsi_proposals/"):
        return "rsi_proposal"
    return "note"
