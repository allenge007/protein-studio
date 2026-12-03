"""Obsidian-compatible Markdown research knowledge vault + embedding-free SAG2-Wiki multi-hop retrieval."""

from .indexer import WikiIndex
from .sag_wiki import search_sag_wiki
from .vault import (
    ensure_vault_initialized,
    list_vault_notes,
    parse_markdown_note,
    read_vault_note,
    resolve_vault_dir,
    resolve_wiki_index_db,
    write_or_append_note,
)

__all__ = [
    "WikiIndex",
    "ensure_vault_initialized",
    "list_vault_notes",
    "parse_markdown_note",
    "read_vault_note",
    "resolve_vault_dir",
    "resolve_wiki_index_db",
    "search_sag_wiki",
    "write_or_append_note",
]
