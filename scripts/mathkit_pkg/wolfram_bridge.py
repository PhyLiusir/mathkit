# -*- coding: utf-8 -*-
"""Wolfram Engine 15.0 桥接层：纯 ASCII 预检、可执行文件定位、.wls 生成/发射/直跑与 JSON 解析。

零第三方依赖（仅用标准库），与未安装 Wolfram 的 CI 环境完全兼容。
当常驻 Wolfram MCP 占满独立 wolfram.exe 许可证槽位时，直跑会返回 ExitCode 63；
此时使用 --emit-wls 发射纯 ASCII 脚本并交由 MCP 的 RunScriptSubkernel 执行，
再把产出的 JSON 喂回 --wl-result。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

JSON_BEGIN = "MATHKIT_WL_JSON_BEGIN"
JSON_END = "MATHKIT_WL_JSON_END"

_PRECISION_MARK_RE = re.compile(r"(\d+(?:\.\d*)?)`{1,2}[\d.]*")
_JSON_BLOCK_RE = re.compile(
    re.escape(JSON_BEGIN) + r"\s*(.*?)\s*" + re.escape(JSON_END), re.S
)


def preflight_wls(code: str) -> dict:
    """词法级纯 ASCII / 括号 / 注释 / 字符串 / 顶层续行隐患预检。"""
    n = len(code)
    i = 0
    non_ascii = sum(1 for c in code if ord(c) > 127)
    comment_depth = 0
    in_string = False
    p = br = cr = 0
    neg_balance = False
    line_no = 1
    line_start = True
    line_warnings = []
    prev_line_ended_complete = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line_no += 1
            line_start = True
            i += 1
            continue
        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if comment_depth > 0:
            if ch == "(" and nxt == "*":
                comment_depth += 1
                i += 2
                continue
            if ch == "*" and nxt == ")":
                comment_depth -= 1
                i += 2
                continue
            i += 1
            continue

        if line_start and ch not in " \t\r":
            line_start = False
            if (p == 0 and br == 0 and cr == 0) and prev_line_ended_complete and ch in "+-":
                line_warnings.append(f"L{line_no}: top-level line starts with '{ch}' (WL newline terminates expressions)")

        if ch == "(" and nxt == "*":
            comment_depth += 1
            i += 2
            continue
        if ch == '"':
            in_string = True
        elif ch == "(":
            p += 1
        elif ch == ")":
            p -= 1
            if p < 0:
                neg_balance = True
        elif ch == "[":
            br += 1
        elif ch == "]":
            br -= 1
            if br < 0:
                neg_balance = True
        elif ch == "{":
            cr += 1
        elif ch == "}":
            cr -= 1
            if cr < 0:
                neg_balance = True
        elif ch == ";" and p == 0 and br == 0 and cr == 0:
            prev_line_ended_complete = False
        elif ch not in " \t\r" and p == 0 and br == 0 and cr == 0:
            prev_line_ended_complete = ch not in "=+-*/^,([{"
        i += 1

    balance = (p, br, cr)
    ok = (non_ascii == 0 and comment_depth == 0 and not in_string and balance == (0, 0, 0) and not neg_balance)
    return {
        "ok": ok,
        "non_ascii": non_ascii,
        "balance": balance,
        "neg_balance": neg_balance,
        "unclosed_comment": comment_depth,
        "unclosed_string": in_string,
        "warnings": line_warnings,
    }


def _assert_ascii_wls(code: str) -> str:
    rep = preflight_wls(code)
    if not rep["ok"]:
        raise ValueError(f"生成的 .wls 未通过预检: {rep}")
    return code


def find_wolfram() -> tuple[str, list[str]] | None:
    """定位本机 Wolfram 可执行文件，找不到返回 None。"""
    env = os.environ.get("WOLFRAM_EXE") or os.environ.get("WOLFRAMSCRIPT")
    if env and Path(env).is_file():
        args = ["-file"] if "wolframscript" in Path(env).name.lower() else ["-noprompt", "-script"]
        return env, args

    win_roots = [
        Path(r"C:\Program Files\Wolfram Research\Wolfram Engine"),
        Path(r"C:\Program Files\Wolfram Research\Mathematica"),
    ]
    for root in win_roots:
        if root.is_dir():
            for exe in sorted(root.glob("*\\wolfram.exe"), reverse=True):
                return str(exe), ["-noprompt", "-script"]

    for name in ("wolfram", "wolframscript"):
        found = shutil.which(name)
        if found:
            return found, (["-file"] if name == "wolframscript" else ["-noprompt", "-script"])
    return None


def _wl_str_lit(s: str) -> str:
    """把纯 ASCII 字符串安全转义为 WL 双引号字面量。"""
    if any(ord(c) > 127 for c in s):
        raise ValueError(f"WL 字面量含非 ASCII 字符: {s!r}")
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "") + '"'


def render_eval_wls(
    wl_code: str,
    wl_assum: str = "True",
    sympy_wl: str | None = None,
    probe_vars: list[str] | None = None,
    time_constraint: int = 120,
) -> str:
    """生成 100% 纯 ASCII 的 Wolfram 求值与可选符号等价判据脚本。"""
    tc = max(1, int(time_constraint))
    assum = (wl_assum or "True").strip()
    cmp_block = 'eqVerdict = "SKIP";\neqDetail = "";\n'
    if sympy_wl is not None:
        sympy_wl_lit = _wl_str_lit(sympy_wl)
        cmp_block = f'''mkSymExpr = Check[ToExpression[{sympy_wl_lit}, InputForm], $Failed];
eqVerdict = "UNKNOWN";
eqDetail = "";
If[mkSymExpr =!= $Failed && mkRes =!= $Aborted && mkRes =!= $Failed && ! TrueQ[mkUneval],
  mkDiff = Quiet[mkRes - mkSymExpr];
  If[mkDiff === 0,
    eqVerdict = "PROVED"; eqDetail = "identical",
    mkD1 = Quiet[TimeConstrained[Simplify[mkDiff, Assumptions -> mkAssum], 45, $Aborted]];
    If[mkD1 === 0 || mkD1 === True,
      eqVerdict = "PROVED"; eqDetail = "simplify",
      mkD2 = Quiet[TimeConstrained[FullSimplify[mkDiff, Assumptions -> mkAssum], 60, $Aborted]];
      If[mkD2 === 0 || mkD2 === True,
        eqVerdict = "PROVED"; eqDetail = "fullsimplify",
        If[TrueQ[Quiet[PossibleZeroQ[mkDiff, Assumptions -> mkAssum]]],
          eqVerdict = "LIKELY"; eqDetail = "possible_zero",
          eqVerdict = "FAILED"; eqDetail = ToString[mkD1, InputForm]]]]]];
'''

    script = f'''(* mathkit generated Wolfram evaluation script -- PURE ASCII ONLY *)
mkT0 = AbsoluteTime[];
mkAssum = {assum};
mkMsgs = {{}};
Unprotect[$MessageList];
$MessageList = {{}};
Protect[$MessageList];

mkRes = Assuming[mkAssum, TimeConstrained[Check[{wl_code}, $Failed], {tc}, $Aborted]];
mkMsgs = ToString /@ Take[$MessageList, UpTo[8]];
mkElapsedMs = Round[1000.0 * (AbsoluteTime[] - mkT0)];

mkHeadList = {{Integrate, Sum, Product, Limit, DSolve, Solve, Root}};
mkUneval = TrueQ[mkRes === $Aborted || mkRes === $Failed] || AnyTrue[mkHeadList, ! FreeQ[mkRes, #] &];
mkOk = ! TrueQ[mkRes === $Aborted || mkRes === $Failed];
mkExprStr = ToString[mkRes, InputForm];
mkLatexStr = Quiet[Check[ToString[TeXForm[mkRes]], ""]];

mkNumStr = "";
If[mkOk && ! mkUneval && FreeQ[mkRes, List] && FreeQ[mkRes, Rule] && Variables[mkRes] === {{}},
  mkNumVal = Quiet[Check[N[mkRes, 25], $Failed]];
  If[NumericQ[mkNumVal],
    mkNumStr = ToString[mkNumVal, InputForm]]];

{cmp_block}
mkPayload = <|
  "ok" -> mkOk,
  "expr_wl" -> mkExprStr,
  "latex" -> mkLatexStr,
  "numeric" -> mkNumStr,
  "unevaluated" -> mkUneval,
  "messages" -> mkMsgs,
  "eq_verdict" -> eqVerdict,
  "eq_detail" -> eqDetail,
  "elapsed_ms" -> ToString[mkElapsedMs]
|>;

mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
mkOut = Environment["WL_OUT"];
If[StringQ[mkOut] && mkOut =!= "",
  Export[mkOut, mkJson, "Text"]];
Print["{JSON_BEGIN}"];
Print[mkJson];
Print["{JSON_END}"];
Exit[If[mkOk, 0, 2]];
'''
    return _assert_ascii_wls(script)


def _strip_precision_marks(raw: str) -> str:
    return _PRECISION_MARK_RE.sub(r"\1", raw)


def load_wl_result(path_or_text: str) -> dict:
    """读取 Wolfram 产出的 JSON（文件路径、裸 JSON 或带 BEGIN/END 标记的 stdout 日志）。"""
    p = Path(path_or_text)
    if p.is_file():
        raw = p.read_text(encoding="utf-8", errors="replace")
    else:
        raw = str(path_or_text)
    stripped = raw.strip()
    # 先尝试直接解析整段 JSON（避免外层 JSON 的 log 数组里嵌套了 BEGIN/END 标记时被误截取）
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(raw)
    body = m.group(1).strip() if m else stripped
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        data = json.loads(_strip_precision_marks(body))
    if not isinstance(data, dict):
        raise ValueError("Wolfram JSON 输出不是对象")
    return data


def emit_wls(wls_code: str, out_path: str) -> dict:
    """验证纯 ASCII 预检并写入 .wls 文件（out_path == '-' 则仅返回内容供 stdout 打印）。"""
    rep = preflight_wls(wls_code)
    if not rep["ok"]:
        raise ValueError(f".wls 预检失败: {rep}")
    written = None
    if out_path and out_path != "-":
        dest = Path(out_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(wls_code, encoding="ascii", newline="\n")
        written = str(dest)
    return {
        "ok": True,
        "path": written,
        "preflight": rep,
        "code": wls_code,
        "mcp_hint": (
            f'RunScriptSubkernel["{written.replace(chr(92), "/")}", <||>]'
            if written else "RunScriptSubkernel[\"<saved.wls>\", <||>]"
        ),
    }


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
        else:
            os.killpg(os.getpgid(proc.pid), 9)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    finally:
        try:
            proc.wait(timeout=15)
        except Exception:
            pass


def run_wls_direct(wls_code: str, timeout: int = 120, extra_env: dict[str, str] | None = None) -> dict:
    """直调本机 wolfram.exe -noprompt -script 执行 .wls。

    若常驻 Wolfram MCP 占满许可证主槽位，会明确提示 ExitCode 63 及 --emit-wls 过渡命令。
    """
    _assert_ascii_wls(wls_code)
    found = find_wolfram()
    if found is None:
        return {
            "ok": False,
            "error": "未找到本机 Wolfram Engine（可设置环境变量 WOLFRAM_EXE，或用 --emit-wls 生成脚本交给 MCP 执行）",
        }
    exe, pre = found
    tmp = Path(tempfile.mkdtemp(prefix="mathkit_wl_"))
    wls_p = tmp / "job.wls"
    out_p = tmp / "out.json"
    try:
        wls_p.write_text(wls_code, encoding="ascii", newline="\n")
        env = os.environ.copy()
        if extra_env:
            for k, v in extra_env.items():
                env[str(k)] = str(v)
        env["WL_OUT"] = str(out_p)
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [exe, *pre, str(wls_p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            stdout_b, stderr_b = proc.communicate(timeout=timeout + 60)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            return {"ok": False, "error": f"Wolfram 进程超时（>{timeout + 60}s），已终止进程树"}
        wall_ms = (time.perf_counter() - t0) * 1000.0
        stdout = (stdout_b or b"").decode("utf-8", "replace")
        stderr = (stderr_b or b"").decode("utf-8", "replace")
        if out_p.is_file():
            payload = load_wl_result(str(out_p))
            payload.setdefault("wall_ms", round(wall_ms, 1))
            return payload
        if JSON_BEGIN in stdout and JSON_END in stdout:
            payload = load_wl_result(stdout)
            payload.setdefault("wall_ms", round(wall_ms, 1))
            return payload
        detail = (stderr or stdout)[-800:].strip()
        if proc.returncode in (1, 63) and "No valid password found" in detail:
            return {
                "ok": False,
                "exit_code": proc.returncode,
                "license_busy": True,
                "error": (
                    "Wolfram 独立进程许可证槽位已占满（ExitCode %d: No valid password found）。"
                    "若当前宿主已连接常驻 Wolfram MCP，请改用 --emit-wls <path> 生成脚本并经 MCP 的 "
                    "RunScriptSubkernel 执行，再把结果传给 --wl-result <json>。"
                    % proc.returncode
                ),
            }
        return {"ok": False, "exit_code": proc.returncode, "error": f"Wolfram 未产出 JSON（exit={proc.returncode}）: {detail}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
