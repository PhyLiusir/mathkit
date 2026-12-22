# -*- coding: utf-8 -*-
"""mathkit-mcp：零第三方依赖的统一混合 MCP Server（JSON-RPC 2.0 over stdio）。

同时常驻 Python/SymPy/SymEngine（消灭 1.5s 导入冷启动）并可选托管 Wolfram Engine
主核 + 域隔离 subkernel 池（general / hep / xact）。
当宿主已占用 Wolfram 独立主槽位（ExitCode 63）或处于 --wolfram off 模式时，
自动降级为 SymPy 热服务 + 纯 ASCII .wls 发射模式，不崩溃。
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
import traceback

import sympy as sp

from ._state import HAS_SE, STATE
from .qft_process import check_process_rules, default_model_for_process, parse_process_spec
from .wolfram_bridge import preflight_wls, render_eval_wls
from .wolfram_pool import VALID_DOMAINS, WolframPool

SERVER_NAME = "mathkit-mcp"
SERVER_VERSION = "0.1.6"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC = [
    {
        "name": "mathkit_run",
        "description": (
            "Hot in-process execution of any mathkit command (102 commands: algebra, calculus, "
            "ODE, linalg, number theory, stats, physics, vec, phasor, dim, dirac, GR tensor, "
            "forms, gauge, variation, qft, logic, codegen, se). Eliminates SymPy import startup."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string", "description": "mathkit command name (e.g. expand, integrate, tensor, dirac)."},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Positional arguments passed after cmd.",
                    "default": [],
                },
                "sym": {"type": "string", "description": "Optional symbol assumptions, e.g. 'x:positive,n:integer'."},
                "physics": {"type": "boolean", "description": "Protect physics symbols (E/B/H/D/Q/S/...) from SymPy builtins.", "default": False},
                "preserve_e": {"type": "boolean", "description": "Disable lowercase e -> Euler E mapping.", "default": False},
                "engine": {
                    "type": "string",
                    "enum": ["auto", "sympy", "symengine", "wolfram", "cross"],
                    "default": "auto",
                },
                "options": {
                    "type": "object",
                    "description": "Extra CLI flags as key/value pairs (true for bool switches, e.g. {\"diag\": \"1,sin(theta)^2\"}).",
                    "default": {},
                },
            },
            "required": ["cmd"],
        },
    },
    {
        "name": "mathkit_qft",
        "description": (
            "Run QFT dimensional regularization, renormalization, process conservation checks, "
            "and perturbation-order FeynArts diagram generation (pure SymPy/Python: "
            "master/feynman/pv/renorm/rge/check-process; FeynCalc/FeynArts/Package-X: "
            "fc-dirac/fc-uv/fc-tree/fc-1loop/fc-diag with --order, --paint PNG/PDF/SVG/TeX, "
            "and persistent warm hep subkernel reuse). Falls back to a preflight-verified "
            "pure-ASCII .wls script when WolframPool is unavailable."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subcmd": {
                    "type": "string",
                    "enum": [
                        "master", "feynman", "pv", "renorm", "rge", "check-process",
                        "fc-dirac", "fc-uv", "fc-tree", "fc-1loop", "fc-diag",
                    ],
                },
                "args": {"type": "array", "items": {"type": "string"}, "default": []},
                "options": {"type": "object", "default": {}},
                "wl_result_json": {"type": "string", "description": "Optional JSON output produced by an external Wolfram MCP subkernel."},
            },
            "required": ["subcmd"],
        },
    },
    {
        "name": "mathkit_cross_verify",
        "description": (
            "Heterogeneous dual-engine cross-verification (SymPy + Wolfram Engine) with 6-state verdict: "
            "PROVED / LIKELY_MATCH / CONFLICT / WOLFRAM_VERIFIED / SYMPY_VERIFIED / UNKNOWN."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "string",
                    "enum": [
                        "simplify", "expand", "factor", "integrate", "diff",
                        "limit", "series", "solve", "dsolve", "summation", "product",
                    ],
                },
                "args": {"type": "array", "items": {"type": "string"}},
                "sym": {"type": "string", "description": "Optional symbol assumptions, e.g. 'a:positive'."},
                "physics": {"type": "boolean", "default": False},
                "wl_result_json": {"type": "string", "description": "Optional Wolfram JSON payload (or file path) for offline/coexistence cross-verification."},
            },
            "required": ["cmd", "args"],
        },
    },
    {
        "name": "mathkit_wolfram_eval",
        "description": (
            "Evaluate pure-ASCII Wolfram Language code in a domain-isolated subkernel "
            "(general / hep / xact -- FeynCalc and xAct never share a kernel). "
            "Falls back cleanly to a preflight-verified .wls script when WolframPool is unavailable or license_busy."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Pure-ASCII Wolfram Language expression/script."},
                "domain": {"type": "string", "enum": list(VALID_DOMAINS), "default": "general"},
                "timeout": {"type": "integer", "default": 120},
            },
            "required": ["code"],
        },
    },
    {
        "name": "mathkit_status",
        "description": "Report warm Python/SymPy/SymEngine status, command counts, uptime, and WolframPool state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _append_options(argv: list[str], options: dict | None) -> None:
    if not options:
        return
    for k, v in options.items():
        flag = k if str(k).startswith("--") else f"--{k}"
        if v is True:
            argv.append(flag)
        elif v is False or v is None:
            continue
        else:
            argv.extend([flag, str(v)])


def _tool_result(payload: dict, is_error: bool = False) -> dict:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "structuredContent": payload,
        "isError": bool(is_error),
    }


def _invoke_mathkit(mk_mod, argv: list[str], wl_runner=None) -> tuple[int, dict]:
    """在静默 stdout/stderr + STATE.scoped() 内热执行 mathkit.main(argv)。"""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    t0 = time.perf_counter()
    with STATE.scoped(wl_runner=wl_runner):
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            try:
                rc = mk_mod.main(argv)
            except SystemExit as e:
                rc = int(e.code) if isinstance(e.code, int) else (1 if e.code else 0)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw = out_buf.getvalue().strip()
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            data = {"ok": rc == 0, "result": raw}
    except Exception:
        data = {"ok": rc == 0, "result": raw}
        if err_buf.getvalue().strip():
            data["stderr"] = err_buf.getvalue().strip()[:800]
    data["warm"] = True
    data["warm_wall_ms"] = wall_ms
    return int(rc), data


class _UnknownToolError(Exception):
    """MCP tools/call 请求了未知工具名。"""


class MathkitMCPServer:
    """纯标准库 JSON-RPC 2.0 MCP Server（支持换行分隔与 Content-Length 两种 stdio 帧）。"""

    def __init__(self, mk_mod, wolfram_mode: str = "auto", eager_wolfram: bool = False):
        self.mk = mk_mod
        self.pool = WolframPool(mode=wolfram_mode)
        self.started_at = time.monotonic()
        self.total_calls = 0
        self._framing = "jsonl"  # 自动匹配客户端帧格式："jsonl" 或 "content-length"
        if eager_wolfram and wolfram_mode != "off":
            self.pool.ensure_started()

    def _active_wl_runner(self):
        if self.pool.mode == "off":
            return None
        if self.pool.is_ready:
            return self.pool.run_wls
        if self.pool.ensure_started():
            return self.pool.run_wls
        return None

    def _handle_status(self) -> dict:
        se_ver = None
        if HAS_SE:
            try:
                import symengine
                se_ver = getattr(symengine, "__version__", "installed")
            except Exception:
                se_ver = "installed"
        payload = {
            "ok": True,
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "python": sys.version.split()[0],
            "sympy": sp.__version__,
            "symengine": se_ver,
            "warm": True,
            "warm_uptime_s": round(time.monotonic() - self.started_at, 2),
            "total_calls": self.total_calls,
            "builtin_commands": len(self.mk.TABLE),
            "delegated_commands": len(self.mk.DELEGATE),
            "wolfram_pool": self.pool.status(),
        }
        return _tool_result(payload, is_error=False)

    def _handle_run(self, arguments: dict) -> dict:
        cmd = str(arguments.get("cmd") or "").strip()
        if not cmd:
            return _tool_result({"ok": False, "error": "缺少必填参数 cmd"}, is_error=True)
        args = [str(a) for a in (arguments.get("args") or [])]
        argv = ["--json"]
        if arguments.get("sym"):
            argv.extend(["--sym", str(arguments["sym"])])
        if arguments.get("physics"):
            argv.append("--physics")
        if arguments.get("preserve_e"):
            argv.append("--preserve-e")
        eng = arguments.get("engine")
        if eng:
            argv.extend(["--engine", str(eng)])
        opts_dict = dict(arguments.get("options") or {})
        _append_options(argv, opts_dict)

        is_fc_qft = cmd.lower() == "qft" and bool(args) and args[0].lower().startswith("fc-")
        if is_fc_qft and not arguments.get("sym") and not arguments.get("physics") and not arguments.get("preserve_e") and not eng:
            return self._handle_qft({
                "subcmd": args[0],
                "args": args[1:],
                "options": opts_dict,
            })

        needs_wl = (str(eng).lower() in ("wolfram", "cross")) or is_fc_qft
        emit_fallback = False
        if needs_wl:
            if "wl-result" in opts_dict or "wl_result" in opts_dict:
                runner = None
            else:
                runner = self._active_wl_runner()
                if runner is None and "emit-wls" not in opts_dict and "emit_wls" not in opts_dict:
                    argv.extend(["--emit-wls", "-"])
                    emit_fallback = True
        else:
            runner = None

        argv.append(cmd)
        argv.extend(args)

        rc, data = _invoke_mathkit(self.mk, argv, wl_runner=runner)
        if emit_fallback:
            data["mode"] = "emit_fallback"
            data["wolfram_pool_state"] = self.pool.status()["state"]
        return _tool_result(data, is_error=(rc != 0 or not data.get("ok", True)))

    def _handle_qft(self, arguments: dict) -> dict:
        subcmd = str(arguments.get("subcmd") or "").strip().lower()
        if not subcmd:
            return _tool_result({"ok": False, "error": "缺少必填参数 subcmd"}, is_error=True)
        args = [str(a) for a in (arguments.get("args") or [])]
        options = dict(arguments.get("options") or {})
        wl_json = arguments.get("wl_result_json")

        is_fc = subcmd.startswith("fc-")
        if is_fc and wl_json:
            options["wl-result"] = str(wl_json)
            runner = None
        elif is_fc:
            runner = self._active_wl_runner()
            if runner is None and "emit-wls" not in options:
                # 对 fc-diag 若纯 Python 守恒律预检已硬禁戒，则直接短路返回原因（无需回退 .wls）
                if subcmd == "fc-diag":
                    proc_spec = str(options.get("process") or (args[0] if args else "")).strip()
                    if proc_spec:
                        try:
                            ins, outs = parse_process_spec(proc_spec)
                            raw_m = options.get("model")
                            m = default_model_for_process(ins, outs) if (raw_m is None or raw_m is True) else str(raw_m).lower()
                            ord_s = str(options["order"]).strip() if options.get("order") not in (None, True) else None
                            loops_o = int(str(options["loops"]).strip()) if options.get("loops") not in (None, True) and str(options["loops"]).strip().lstrip("-").isdigit() else None
                            pre = check_process_rules(proc_spec, model=m, order_spec=ord_s, loops_opt=loops_o, force=bool(options.get("force")))
                            if not pre["possible"]:
                                argv = ["--json", "qft", subcmd] + args
                                _append_options(argv, options)
                                rc, data = _invoke_mathkit(self.mk, argv, wl_runner=None)
                                return _tool_result(data, is_error=(rc != 0 or not data.get("ok", True)))
                        except Exception:
                            pass
                # 优雅降级为纯 ASCII .wls 发射模式
                options["emit-wls"] = "-"
                argv = ["--json", "qft", subcmd] + args
                _append_options(argv, options)
                rc, data = _invoke_mathkit(self.mk, argv, wl_runner=None)
                data["mode"] = "emit_fallback"
                data["wolfram_pool_state"] = self.pool.status()["state"]
                return _tool_result(data, is_error=(rc != 0 or not data.get("ok", True)))
        else:
            runner = None

        argv = ["--json", "qft", subcmd] + args
        _append_options(argv, options)
        rc, data = _invoke_mathkit(self.mk, argv, wl_runner=runner)
        return _tool_result(data, is_error=(rc != 0 or not data.get("ok", True)))

    def _handle_cross_verify(self, arguments: dict) -> dict:
        cmd = str(arguments.get("cmd") or "").strip().lower()
        args = [str(a) for a in (arguments.get("args") or [])]
        if not cmd or not args:
            return _tool_result({"ok": False, "error": "缺少必填参数 cmd 或 args"}, is_error=True)

        argv = ["--json", "--engine", "cross"]
        if arguments.get("sym"):
            argv.extend(["--sym", str(arguments["sym"])])
        if arguments.get("physics"):
            argv.append("--physics")

        wl_json = arguments.get("wl_result_json")
        if wl_json:
            argv.extend(["--wl-result", str(wl_json)])
            runner = None
            emit_fallback = False
        else:
            runner = self._active_wl_runner()
            emit_fallback = runner is None
            if emit_fallback:
                argv.extend(["--emit-wls", "-"])

        argv.append(cmd)
        argv.extend(args)
        rc, data = _invoke_mathkit(self.mk, argv, wl_runner=runner)
        if emit_fallback:
            data["mode"] = "emit_fallback"
            data["wolfram_pool_state"] = self.pool.status()["state"]
        verdict = data.get("verdict")
        is_err = (rc != 0) or (not data.get("ok", True)) or (verdict in ("CONFLICT", "UNKNOWN"))
        return _tool_result(data, is_error=is_err)

    def _handle_wolfram_eval(self, arguments: dict) -> dict:
        code = str(arguments.get("code") or "")
        domain = str(arguments.get("domain") or "general").lower()
        timeout = int(arguments.get("timeout") or 120)
        if domain not in VALID_DOMAINS:
            return _tool_result(
                {"ok": False, "error": f"未知 domain: {domain}（可选: {', '.join(VALID_DOMAINS)}）"},
                is_error=True,
            )
        rep = preflight_wls(code)
        if not rep["ok"]:
            return _tool_result(
                {"ok": False, "error": "纯 ASCII / 语法预检未通过", "preflight": rep},
                is_error=True,
            )
        if self.pool.ensure_started():
            res = self.pool.eval_code(code, domain=domain, timeout=timeout)
            return _tool_result(res, is_error=not res.get("ok", False))

        # 优雅降级：返回经预检的纯 ASCII .wls 包装脚本
        wrapped = render_eval_wls(code, time_constraint=timeout)
        pool_st = self.pool.status()
        payload = {
            "ok": True,
            "mode": "emit_fallback",
            "domain": domain,
            "wolfram_pool_state": pool_st["state"],
            "wolfram_reason": pool_st["last_error"],
            "preflight": rep,
            "wls_code": wrapped,
            "mcp_hint": 'RunScriptSubkernel["<saved.wls>", <||>]',
        }
        return _tool_result(payload, is_error=False)

    def dispatch_tool(self, name: str, arguments: dict | None) -> dict:
        self.total_calls += 1
        args = arguments if isinstance(arguments, dict) else {}
        if name == "mathkit_status":
            return self._handle_status()
        if name == "mathkit_run":
            return self._handle_run(args)
        if name == "mathkit_qft":
            return self._handle_qft(args)
        if name == "mathkit_cross_verify":
            return self._handle_cross_verify(args)
        if name == "mathkit_wolfram_eval":
            return self._handle_wolfram_eval(args)
        raise _UnknownToolError(f"Unknown tool: {name}")

    def handle_request(self, msg: dict) -> dict | None:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # 通知类消息无需响应
        if method in ("notifications/initialized", "notifications/cancelled"):
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_SPEC}}

        if method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            try:
                res = self.dispatch_tool(tname, targs)
                return {"jsonrpc": "2.0", "id": msg_id, "result": res}
            except _UnknownToolError:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tname}"},
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {
                        "code": -32603,
                        "message": f"{type(exc).__name__}: {exc}",
                        "data": traceback.format_exc(limit=4),
                    },
                }

        if msg_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    # ------------------------------------------------------------ 二进制 stdio 帧读写
    def _read_message(self, stream):
        while True:
            line = stream.readline()
            if not line:
                return None
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith((b"{", b"[")) and b":" in stripped:
                self._framing = "content-length"
                headers = {}
                cur = stripped
                while True:
                    if b":" in cur:
                        k, v = cur.split(b":", 1)
                        headers[k.decode("ascii", "replace").strip().lower()] = v.decode("ascii", "replace").strip()
                    hdr = stream.readline()
                    if not hdr:
                        return None
                    cur = hdr.strip()
                    if cur == b"":
                        break
                raw_len = headers.get("content-length")
                if raw_len is None:
                    raise ValueError("Missing Content-Length header")
                length = int(raw_len)
                if length < 0:
                    raise ValueError(f"Negative Content-Length: {length}")
                chunks = []
                remaining = length
                while remaining > 0:
                    chunk = stream.read(remaining)
                    if not chunk:
                        return None
                    chunks.append(chunk)
                    remaining -= len(chunk)
                return json.loads(b"".join(chunks).decode("utf-8"))
            self._framing = "jsonl"
            return json.loads(stripped.decode("utf-8"))

    def _write_message(self, stream, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self._framing == "content-length":
            frame = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw
        else:
            frame = raw + b"\n"
        stream.write(frame)
        stream.flush()

    def serve_stdio(self) -> int:
        in_stream = sys.stdin.buffer
        out_stream = sys.stdout.buffer
        try:
            while True:
                try:
                    msg = self._read_message(in_stream)
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
                    self._write_message(
                        out_stream,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        },
                    )
                    continue
                if msg is None:
                    break
                if not isinstance(msg, dict):
                    self._write_message(
                        out_stream,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request"},
                        },
                    )
                    continue
                resp = self.handle_request(msg)
                if resp is not None:
                    self._write_message(out_stream, resp)
            return 0
        finally:
            self.pool.close()
