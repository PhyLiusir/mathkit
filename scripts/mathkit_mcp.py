#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mathkit-mcp -- 常驻 SymPy/SymEngine + 可选 WolframPool 混合 MCP Server 入口。

用法:
  python scripts/mathkit_mcp.py                     # 默认 --wolfram auto（冲突时优雅降级）
  python scripts/mathkit_mcp.py --wolfram off       # 纯 SymPy/SymEngine 常驻热服务
  python scripts/mathkit_mcp.py --wolfram pool      # 托管 Wolfram 主核 + 域隔离 subkernel 池
"""

from __future__ import annotations

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mathkit-mcp", description="mathkit unified hybrid MCP server")
    ap.add_argument(
        "--wolfram",
        choices=("auto", "pool", "off"),
        default="auto",
        help="WolframPool mode: auto (graceful fallback on license_busy), pool, or off",
    )
    ap.add_argument(
        "--eager-wolfram",
        action="store_true",
        help="Start Wolfram controlling kernel eagerly on server startup instead of lazily",
    )
    opts = ap.parse_args(argv)

    import mathkit as mk_mod
    from mathkit_pkg.mcp_server import MathkitMCPServer

    srv = MathkitMCPServer(mk_mod, wolfram_mode=opts.wolfram, eager_wolfram=opts.eager_wolfram)
    return srv.serve_stdio()


def cli_entry() -> None:
    raise SystemExit(main(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
