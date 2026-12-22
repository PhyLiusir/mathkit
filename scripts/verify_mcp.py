#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mathkit-mcp 协议级端到端回归测试（零外部许可证依赖，CI 三平台可跑）。

通过真实 stdio 管道启动 scripts/mathkit_mcp.py --wolfram off，逐项验证：
  1. initialize / notifications/initialized / ping
  2. tools/list 完整暴露 5 个工具与有效 inputSchema
  3. mathkit_status 返回正确命令计数与 wolfram_pool 状态
  4. mathkit_run 热执行、--physics 状态严格隔离、委托命令 JSON LaTeX、低延迟热调用
  5. mathkit_qft 纯 SymPy 子命令与 fc-uv 优雅降级 emit_fallback
  6. mathkit_cross_verify PROVED 与 CONFLICT（isError=True）裁决
  7. mathkit_wolfram_eval 拦截非 ASCII 输入并返回 preflight OK 的 emit_fallback
  8. 未知方法返回 JSON-RPC -32601 且服务保持存活
  9. Content-Length 帧模式 stdio 往返兼容

用法:
  python scripts/verify_mcp.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
MCP_SCRIPT = str(HERE / "mathkit_mcp.py")
PY = sys.executable


class _StdioClient:
    def __init__(self, wolfram_mode: str = "off", framing: str = "jsonl"):
        self.framing = framing
        self.proc = subprocess.Popen(
            [PY, MCP_SCRIPT, "--wolfram", wolfram_mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._id = 0

    def send(self, method: str, params=None, notify: bool = False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self._id += 1
            msg["id"] = self._id
        raw = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        assert self.proc.stdin is not None
        if self.framing == "content-length":
            self.proc.stdin.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
        else:
            self.proc.stdin.write(raw + b"\n")
        self.proc.stdin.flush()
        if notify:
            return None
        return self._recv()

    def _recv(self):
        assert self.proc.stdout is not None
        if self.framing == "content-length":
            hdrs = {}
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("EOF from MCP server")
                if line in (b"\r\n", b"\n"):
                    break
                k, v = line.decode("ascii").split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
            length = int(hdrs["content-length"])
            body = self.proc.stdout.read(length)
            return json.loads(body.decode("utf-8"))
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("EOF from MCP server")
        return json.loads(line.decode("utf-8"))

    def call_tool(self, name: str, arguments: dict | None = None):
        return self.send("tools/call", {"name": name, "arguments": arguments or {}})

    def close(self) -> int:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            rc = self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait(timeout=5)
        return rc


def main() -> int:
    fails = 0
    checks = 0

    def assert_check(cond: bool, label: str, detail: str = ""):
        nonlocal fails, checks
        checks += 1
        if cond:
            print(f"PASS  {label}" + (f"  ({detail})" if detail else ""))
        else:
            fails += 1
            print(f"FAIL  {label}" + (f"  -- {detail}" if detail else ""))

    # ---------------- 1) JSONL stdio 协议全链路测试 (--wolfram off)
    cli = _StdioClient(wolfram_mode="off", framing="jsonl")
    try:
        r_init = cli.send("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "verify_mcp", "version": "1.0"},
        })
        assert_check(
            r_init.get("result", {}).get("serverInfo", {}).get("name") == "mathkit-mcp",
            "initialize handshake",
        )
        cli.send("notifications/initialized", notify=True)
        r_ping = cli.send("ping")
        assert_check(r_ping.get("result") == {}, "ping")

        r_tools = cli.send("tools/list")
        tools = r_tools.get("result", {}).get("tools", [])
        names = {t.get("name") for t in tools}
        expected = {
            "mathkit_run", "mathkit_qft", "mathkit_cross_verify",
            "mathkit_wolfram_eval", "mathkit_status",
        }
        qft_enum = next(t for t in tools if t["name"] == "mathkit_qft")["inputSchema"]["properties"]["subcmd"]["enum"]
        assert_check(
            names == expected
            and all(isinstance(t.get("inputSchema"), dict) for t in tools)
            and "fc-1loop" in qft_enum
            and "check-process" in qft_enum
            and "fc-diag" in qft_enum,
            "tools/list exposes all 5 tools with schemas (incl. fc-1loop, check-process, fc-diag)",
            str(sorted(names)),
        )

        # mathkit_status
        st_res = cli.call_tool("mathkit_status")
        st = st_res["result"]["structuredContent"]
        assert_check(
            not st_res["result"]["isError"]
            and st["builtin_commands"] == 68
            and st["delegated_commands"] == 34
            and st["wolfram_pool"]["state"] == "off",
            "mathkit_status counts & pool state",
            f"builtin={st.get('builtin_commands')} delegated={st.get('delegated_commands')}",
        )

        # mathkit_run: warm expand + timing
        r1 = cli.call_tool("mathkit_run", {"cmd": "expand", "args": ["(x+1)^6"]})
        d1 = r1["result"]["structuredContent"]
        assert_check(
            not r1["result"]["isError"] and d1.get("warm") is True and "x**6" in d1.get("result", ""),
            "mathkit_run expand warm",
            f"compute_ms={d1.get('compute_ms')} warm_wall_ms={d1.get('warm_wall_ms')}",
        )

        # Second hot call must be fast (well below cold SymPy import ~1.5s)
        t0 = time.perf_counter()
        r2 = cli.call_tool("mathkit_run", {"cmd": "integrate", "args": ["x^2", "x", "0", "1"]})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        d2 = r2["result"]["structuredContent"]
        assert_check(
            not r2["result"]["isError"]
            and d2.get("result") == "1/3"
            and d2.get("latex") == r"\frac{1}{3}"
            and dt_ms < 1000.0,
            "mathkit_run delegated JSON + warm latency",
            f"dt={dt_ms:.1f}ms result={d2.get('result')}",
        )

        # --physics isolation across consecutive warm calls
        rp = cli.call_tool("mathkit_run", {"cmd": "simplify", "args": ["E*H"], "physics": True})
        dp = rp["result"]["structuredContent"]
        ra = cli.call_tool("mathkit_run", {"cmd": "simplify", "args": ["E"], "physics": False})
        da = ra["result"]["structuredContent"]
        assert_check(
            dp.get("result") == "E*H" and da.get("result") == "E",
            "mathkit_run physics flag isolation",
            f"with_physics={dp.get('result')} after={da.get('result')}",
        )

        # mathkit_run variation / non-Abelian gauge inv / wolfram emit_fallback
        rvar = cli.call_tool("mathkit_run", {"cmd": "variation", "args": ["Derivative(q(t),t)^2/2 - q(t)^2/2", "q(t)", "t"]})
        dvar = rvar["result"]["structuredContent"]
        assert_check(
            not rvar["result"]["isError"] and dvar.get("ok") is True and dvar.get("agree") is True,
            "mathkit_run variation returns valid structured JSON",
        )
        rg_na = cli.call_tool("mathkit_run", {
            "cmd": "gauge",
            "args": ["inv", "[[a,0,0,0],[0,b,0,0],[0,0,0,0]]", "t,x,y,z"],
            "options": {"structure": "1,2,3:1;2,3,1:1;3,1,2:1"},
        })
        dg_na = rg_na["result"]["structuredContent"]
        assert_check(
            not rg_na["result"]["isError"] and dg_na.get("ok") is True and dg_na.get("supported") is False,
            "mathkit_run gauge inv non-Abelian returns valid JSON",
        )
        rw_run = cli.call_tool("mathkit_run", {
            "cmd": "simplify",
            "args": ["E*H"],
            "physics": True,
            "engine": "wolfram",
        })
        dw_run = rw_run["result"]["structuredContent"]
        assert_check(
            not rw_run["result"]["isError"] and dw_run.get("mode") == "emit_fallback",
            "mathkit_run engine=wolfram falls back to emit_fallback when pool off",
        )

        # mathkit_qft pure SymPy + fc-uv emit_fallback
        rq = cli.call_tool("mathkit_qft", {"subcmd": "master", "args": ["0", "2"], "options": {"expand": True}})
        dq = rq["result"]["structuredContent"]
        assert_check(
            not rq["result"]["isError"]
            and dq.get("msbar_canonical") == "Delta_eps + log(mu**2/Delta)",
            "mathkit_qft master 0 2 --expand",
            str(dq.get("msbar_canonical")),
        )
        rf = cli.call_tool("mathkit_qft", {"subcmd": "fc-uv", "args": ["FAD[{q, m}, {q + p, m}]", "q"]})
        df = rf["result"]["structuredContent"]
        assert_check(
            not rf["result"]["isError"]
            and df.get("mode") == "emit_fallback"
            and "PaXEvaluateUVIRSplit" in df.get("code", ""),
            "mathkit_qft fc-uv graceful emit_fallback",
        )
        rf2 = cli.call_tool("mathkit_qft", {
            "subcmd": "fc-uv",
            "args": ["GAD[mu].(GSD[q]+m).GAD[nu].(GSD[q+p]+m)*FAD[{q,m},{q+p,m}]", "q"],
            "options": {"kinematics": "p^2=0", "trace": True, "scheme": "msbar"},
        })
        df2 = rf2["result"]["structuredContent"]
        assert_check(
            not rf2["result"]["isError"]
            and df2.get("mode") == "emit_fallback"
            and "mkSPf[p, p] = 0" in df2.get("code", "")
            and "mkDiracTrace" in df2.get("code", "")
            and "mkFinitePart" in df2.get("code", ""),
            "mathkit_qft fc-uv kinematics/trace/finite_part emit_fallback",
        )
        rtree = cli.call_tool("mathkit_qft", {
            "subcmd": "fc-tree",
            "options": {"process": "u,ubar->g,g", "model": "qcd"},
        })
        dtree = rtree["result"]["structuredContent"]
        tree_code = dtree.get("code", "")
        assert_check(
            not rtree["result"]["isError"]
            and dtree.get("mode") == "emit_fallback"
            and "mkPreFactor -> 1" in tree_code
            and "mkGaugeRules" in tree_code
            and "mkDoPol" in tree_code,
            "mathkit_qft fc-tree emit_fallback (unified iM & gauge)",
        )
        r1l_qed = cli.call_tool("mathkit_qft", {"subcmd": "fc-1loop", "options": {"process": "a->a", "model": "qed"}})
        d1l_qed = r1l_qed["result"]["structuredContent"]
        assert_check(
            not r1l_qed["result"]["isError"]
            and d1l_qed.get("mode") == "emit_fallback"
            and "mkPreFactor -> 1" in d1l_qed.get("code", "")
            and "PaXEvaluateUVIRSplit" in d1l_qed.get("code", ""),
            "mathkit_qft fc-1loop qed emit_fallback",
        )
        r1l_qcd = cli.call_tool("mathkit_qft", {"subcmd": "fc-1loop", "options": {"process": "g->g", "model": "qcd", "nf": 1}})
        d1l_qcd = r1l_qcd["result"]["structuredContent"]
        qcd_code = d1l_qcd.get("code", "")
        excl_lines = [ln for ln in qcd_code.splitlines() if "mkExcludeParticles ->" in ln]
        assert_check(
            not r1l_qcd["result"]["isError"]
            and d1l_qcd.get("mode") == "emit_fallback"
            and "SMQCD" in qcd_code
            and "SUNSimplify" in qcd_code
            and bool(excl_lines)
            and "U[1]" in excl_lines[0]
            and "U[5]" not in excl_lines[0],
            "mathkit_qft fc-1loop qcd emit_fallback (keeps U[5] ghost)",
        )
        rcp1 = cli.call_tool("mathkit_qft", {
            "subcmd": "check-process",
            "args": ["e-,e+->mu-,mu+"],
            "options": {"model": "qed", "order": "e^2"},
        })
        dcp1 = rcp1["result"]["structuredContent"]
        assert_check(
            not rcp1["result"]["isError"] and dcp1.get("possible") is True and dcp1.get("loops") == 0,
            "mathkit_qft check-process e-,e+->mu-,mu+ e^2",
        )
        rcp2 = cli.call_tool("mathkit_qft", {
            "subcmd": "check-process",
            "args": ["a,a->a,a,a"],
            "options": {"model": "qed"},
        })
        dcp2 = rcp2["result"]["structuredContent"]
        assert_check(
            not rcp2["result"]["isError"] and dcp2.get("possible") is False,
            "mathkit_qft check-process Furry theorem forbids 5 photons",
        )
        rdg_bad = cli.call_tool("mathkit_qft", {
            "subcmd": "fc-diag",
            "options": {"process": "u,u->g,g", "model": "qcd", "order": "g_s^2"},
        })
        ddg_bad = rdg_bad["result"]["structuredContent"]
        assert_check(
            not rdg_bad["result"]["isError"]
            and ddg_bad.get("possible") is False
            and ddg_bad.get("n_diagrams") == 0,
            "mathkit_qft fc-diag short-circuits forbidden process with --wolfram off",
        )
        rdg_ok = cli.call_tool("mathkit_qft", {
            "subcmd": "fc-diag",
            "options": {"process": "u,ubar->u,ubar", "model": "sm", "order": "g_s^2*e^2"},
        })
        ddg_ok = rdg_ok["result"]["structuredContent"]
        assert_check(
            not rdg_ok["result"]["isError"]
            and ddg_ok.get("mode") == "emit_fallback"
            and "mkCoupDeg" in ddg_ok.get("code", "")
            and "FeynArts`FAGS" in ddg_ok.get("code", ""),
            "mathkit_qft fc-diag mixed order emit_fallback",
        )

        # mathkit_cross_verify PROVED & CONFLICT
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f_ok:
            json.dump({"ok": True, "expr_wl": "Pi/2", "latex": r"\frac{\pi}{2}", "unevaluated": False, "eq_verdict": "PROVED", "eq_detail": "simplify"}, f_ok)
            p_ok = f_ok.name
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f_bad:
            json.dump({"ok": True, "expr_wl": "Pi/3", "latex": r"\frac{\pi}{3}", "unevaluated": False, "eq_verdict": "FAILED"}, f_bad)
            p_bad = f_bad.name
        try:
            rc_ok = cli.call_tool("mathkit_cross_verify", {"cmd": "integrate", "args": ["1/(1+x^2)", "x", "0", "oo"], "wl_result_json": p_ok})
            dc_ok = rc_ok["result"]["structuredContent"]
            rc_bad = cli.call_tool("mathkit_cross_verify", {"cmd": "integrate", "args": ["1/(1+x^2)", "x", "0", "oo"], "wl_result_json": p_bad})
            dc_bad = rc_bad["result"]["structuredContent"]
            assert_check(
                not rc_ok["result"]["isError"] and dc_ok.get("verdict") == "PROVED",
                "mathkit_cross_verify PROVED",
            )
            assert_check(
                rc_bad["result"]["isError"] and dc_bad.get("verdict") == "CONFLICT" and dc_bad.get("counterexample") is not None,
                "mathkit_cross_verify CONFLICT reports isError=True",
            )
        finally:
            for p in (p_ok, p_bad):
                try:
                    os.unlink(p)
                except OSError:
                    pass

        # mathkit_wolfram_eval non-ASCII guard & pure-ASCII fallback
        rw_bad = cli.call_tool("mathkit_wolfram_eval", {"code": "(* 中文注释 *) 1 + 1"})
        assert_check(rw_bad["result"]["isError"], "mathkit_wolfram_eval rejects non-ASCII")
        rw_ok = cli.call_tool("mathkit_wolfram_eval", {"code": "Integrate[Exp[-x^2], {x, -Infinity, Infinity}]", "domain": "general"})
        dw_ok = rw_ok["result"]["structuredContent"]
        assert_check(
            not rw_ok["result"]["isError"] and dw_ok.get("mode") == "emit_fallback" and "MATHKIT_WL_JSON_BEGIN" in dw_ok.get("wls_code", ""),
            "mathkit_wolfram_eval pure-ASCII emit_fallback",
        )

        # Unknown method returns -32601 and server stays alive
        r_unk = cli.send("no/such/method")
        assert_check(r_unk.get("error", {}).get("code") == -32601, "unknown method returns -32601")
        r_ping2 = cli.send("ping")
        assert_check(r_ping2.get("result") == {}, "server stays alive after -32601")
    finally:
        rc = cli.close()
        assert_check(rc == 0, "jsonl server exited cleanly", f"rc={rc}")

    # ---------------- 2) Content-Length 帧模式兼容测试
    cli2 = _StdioClient(wolfram_mode="off", framing="content-length")
    try:
        r_init2 = cli2.send("initialize", {"protocolVersion": "2024-11-05"})
        r_stat2 = cli2.call_tool("mathkit_status")
        assert_check(
            r_init2.get("result", {}).get("serverInfo", {}).get("name") == "mathkit-mcp"
            and r_stat2["result"]["structuredContent"]["ok"] is True,
            "Content-Length stdio framing round-trip",
        )
        # Header before Content-Length
        raw_p = json.dumps({"jsonrpc": "2.0", "id": 90, "method": "ping"}).encode("utf-8")
        cli2.proc.stdin.write(
            f"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {len(raw_p)}\r\n\r\n".encode("ascii") + raw_p
        )
        cli2.proc.stdin.flush()
        r_hdr_ord = cli2._recv()
        assert_check(
            r_hdr_ord.get("id") == 90 and r_hdr_ord.get("result") == {},
            "Content-Length framing accepts Content-Type before Content-Length",
        )
        # Invalid Content-Length returns -32700 and server stays alive
        cli2.proc.stdin.write(b"Content-Length: abc\r\n\r\n")
        cli2.proc.stdin.flush()
        r_bad_len = cli2._recv()
        r_after_bad = cli2.send("ping")
        assert_check(
            r_bad_len.get("error", {}).get("code") == -32700 and r_after_bad.get("result") == {},
            "invalid Content-Length returns -32700 and server stays alive",
        )
    finally:
        rc2 = cli2.close()
        assert_check(rc2 == 0, "content-length server exited cleanly", f"rc={rc2}")

    print(f"\n{checks - fails}/{checks} MCP checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
