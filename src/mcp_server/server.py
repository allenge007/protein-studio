"""Zero-dependency stdlib JSON-RPC 2.0 MCP stdio server for Pi / Antigravity / Claude Code."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, BinaryIO, TextIO

from .tools import TOOL_DEFINITIONS, ProteinToolRegistry

SERVER_INFO = {"name": "protein-design", "version": "0.9.0"}
SUPPORTED_PROTOCOL_VERSION = "2024-11-05"


def handle_rpc_message(registry: ProteinToolRegistry, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request or notification."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications (no id) require no response
    if req_id is None:
        return None

    try:
        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            tname = str(params.get("name") or "")
            targs = params.get("arguments") or {}
            res = registry.call_tool(tname, targs)
            is_err = bool(isinstance(res, dict) and (res.get("blocked_by_horon_guard") or res.get("ok") is False))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": is_err,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": str(exc)},
        }


def run_stdio_server(
    project_root: Path,
    *,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
) -> None:
    """Serve MCP over stdio (supports newline-delimited JSON-RPC, Pi's native MCP transport)."""
    registry = ProteinToolRegistry(project_root)
    inp = in_stream or sys.stdin
    out = out_stream or sys.stdout

    while True:
        line = inp.readline()
        if not line:
            break
        raw = line.strip()
        if not raw:
            continue
        # Support optional LSP-style Content-Length framing if sent by a client
        if raw.lower().startswith("content-length:"):
            length = int(raw.split(":", 1)[1].strip())
            while True:
                hdr = inp.readline()
                if not hdr or hdr.strip() == "":
                    break
            raw = inp.read(length)
            if not raw:
                break
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        resp = handle_rpc_message(registry, msg)
        if resp is not None:
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()
