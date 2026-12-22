# -*- coding: utf-8 -*-
"""常驻 Wolfram Engine 主核 + 按域隔离的 subkernel 池（纯标准库）。

设计要点：
1. 许可证法：本机 Wolfram Engine 只允许 1 个控制主进程 + 8 个 -subkernel 进程。
   - mode="off"  ：绝不启动 wolfram.exe（CI 三平台零依赖）。
   - mode="auto" ：首次调用 Wolfram 时惰性启动；若主槽位已被宿主现有 Wolfram MCP 占用
                   （ExitCode 63: No valid password found），自动降级为 state="license_busy"，
                   让 mathkit-mcp 继续保持 SymPy 热服务并退回纯 ASCII .wls 发射模式，不崩溃。
   - mode="pool" ：显式托管模式（同样在槽位冲突时诚实报告 license_busy，不挂死）。
2. 域隔离：eval_code(code, domain=...) 为 "general" / "hep" / "xact" 各维护独立 subkernel，
   绝不把 FeynCalc 与 xAct 装进同一个内核。
3. 进程清理：atexit + close() 双保险，发送 QUIT -> CloseKernels[] -> _kill_tree。
"""

from __future__ import annotations

import atexit
from collections import deque
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .wolfram_bridge import _assert_ascii_wls, _kill_tree, find_wolfram, load_wl_result

VALID_DOMAINS = ("general", "hep", "xact")

# 纯 ASCII 控制脚本：从 stdin 读取请求 JSON 路径，分发到域隔离 subkernel 并写回响应 JSON。
_POOL_HOST_WLS = r'''(* mathkit-mcp persistent Wolfram pool host -- PURE ASCII ONLY *)
$poolDir = Environment["WL_POOL_DIR"];
If[! StringQ[$poolDir] || $poolDir === "", $poolDir = Directory[]];
$poolKernels = <||>;
$poolHepReady = False;

poolWriteJson[path_String, assoc_Association] :=
  Export[path, ExportString[assoc, "RawJSON", "Compact" -> True], "Text"];

poolGetKernel[dom_String] := Module[{k, kl},
  If[KeyExistsQ[$poolKernels, dom],
    k = $poolKernels[dom];
    If[Quiet@ParallelEvaluate[True, k] === True, Return[k]]];
  If[dom === "hep", $poolHepReady = False];
  kl = Quiet@LaunchKernels[1];
  If[! ListQ[kl] || Length[kl] < 1, Return[$Failed]];
  k = First[kl];
  $poolKernels[dom] = k;
  k];

poolEnsureHep[k_] := Module[{ok},
  If[TrueQ[$poolHepReady] && TrueQ[Quiet@ParallelEvaluate[TrueQ[Global`$mkFCLoaded], k]],
    Return[True]];
  ok = Quiet@ParallelEvaluate[
    ToExpression[
      "$FeynCalcStartupMessages = False; " <>
      "FeynCalc`$FeynHelpersLoadInterfaces = {\"PackageX\"}; " <>
      "$LoadAddOns = {\"FeynArts\", \"FeynHelpers\"}; " <>
      "Quiet@Check[Needs[\"FeynCalc`\"], $Failed]; " <>
      "FeynArts`$FAVerbose = 0; " <>
      "Quiet@Off[FeynCalc`TID::zerogram]; " <>
      "Global`$mkFCLoaded = MemberQ[$Packages, \"FeynCalc`\"]; " <>
      "Global`$mkFALoaded = MemberQ[$Packages, \"FeynArts`\"]; " <>
      "Global`$mkPaXLoaded = TrueQ[Global`$mkFCLoaded] && (Quiet@Check[Length[ToExpression[\"FeynCalc`PaXEvaluate\", InputForm, DownValues]], 0] > 0); " <>
      "TrueQ[Global`$mkFCLoaded]"
    ],
    k];
  $poolHepReady = TrueQ[ok];
  $poolHepReady];

poolHandleEval[req_Association] := Module[
  {dom, code, tc, k, res},
  dom = Lookup[req, "domain", "general"];
  code = Lookup[req, "code", ""];
  tc = Lookup[req, "time_constraint", 120];
  If[! StringQ[code] || StringTrim[code] === "",
    Return[<|"ok" -> False, "error" -> "EMPTY_CODE"|>]];
  k = poolGetKernel[dom];
  If[k === $Failed,
    Return[<|"ok" -> False, "exit_code" -> 63, "error" -> "LAUNCH_SUBKERNEL_FAILED"|>]];
  If[dom === "hep", poolEnsureHep[k]];
  res = ParallelEvaluate[
    Module[{t0, msgs, val, uneval, ok, exprStr, latexStr, numStr, headList},
      t0 = AbsoluteTime[];
      Unprotect[$MessageList]; $MessageList = {}; Protect[$MessageList];
      val = TimeConstrained[Check[ToExpression[code], $Failed], tc, $Aborted];
      msgs = ToString /@ Take[$MessageList, UpTo[8]];
      headList = {Integrate, Sum, Product, Limit, DSolve, Solve, Root};
      uneval = TrueQ[val === $Aborted || val === $Failed] || AnyTrue[headList, ! FreeQ[val, #] &];
      ok = ! TrueQ[val === $Aborted || val === $Failed];
      exprStr = ToString[val, InputForm];
      latexStr = Quiet[Check[ToString[TeXForm[val]], ""]];
      numStr = "";
      If[ok && ! uneval && FreeQ[val, List] && FreeQ[val, Rule] && Variables[val] === {},
        With[{nv = Quiet[Check[N[val, 25], $Failed]]},
          If[NumericQ[nv], numStr = ToString[nv, InputForm]]]];
      <|"ok" -> ok, "domain" -> dom, "expr_wl" -> exprStr, "result" -> exprStr,
        "latex" -> latexStr, "numeric" -> numStr, "unevaluated" -> uneval,
        "messages" -> msgs, "elapsed_ms" -> ToString[Round[1000.0 (AbsoluteTime[] - t0)]]|>
    ],
    k];
  If[AssociationQ[res], res, <|"ok" -> False, "error" -> ToString[res, InputForm]|>]];

poolHandleDomainWls[req_Association] := Module[
  {dom, wlsName, outName, tc, envAssoc, wlsFile, outFile, k, isHep, t0, res},
  dom = Lookup[req, "domain", "hep"];
  wlsName = Lookup[req, "wls_name", ""];
  outName = Lookup[req, "out_name", ""];
  tc = Lookup[req, "time_constraint", 240];
  envAssoc = Lookup[req, "env", <||>];
  If[! AssociationQ[envAssoc], envAssoc = <||>];
  wlsFile = FileNameJoin[{$poolDir, wlsName}];
  outFile = FileNameJoin[{$poolDir, outName}];
  If[! FileExistsQ[wlsFile],
    Return[<|"ok" -> False, "exit_code" -> 127, "error" -> ("FILE_NOT_FOUND: " <> wlsName)|>]];
  t0 = AbsoluteTime[];
  k = poolGetKernel[dom];
  If[k === $Failed,
    Return[<|"ok" -> False, "exit_code" -> 63, "error" -> "LAUNCH_SUBKERNEL_FAILED"|>]];
  isHep = (dom === "hep");
  If[isHep, poolEnsureHep[k]];
  res = With[{f = wlsFile, of = outFile, start = t0, limit = tc, d = dom, hepFlag = isHep, ea = envAssoc},
    ParallelEvaluate[
      Module[{log = {}, rv, code = 0},
        If[StringQ[of] && of =!= "", SetEnvironment["WL_OUT" -> of]];
        SetEnvironment["WL_SCRIPT_DIR" -> DirectoryName[f]];
        KeyValueMap[(SetEnvironment[#1 -> ToString[#2]]) &, ea];
        If[hepFlag && TrueQ[Global`$mkFCLoaded],
          Quiet@ToExpression["FeynCalc`FCClearScalarProducts[]"]];
        WithCleanup[
          Block[{
            Print = (AppendTo[log, StringJoin[ToString /@ {##}]];) &,
            Exit = (Throw[If[{##} === {}, 0, First[{##}]], "MKPoolExit"]) &
          },
            rv = TimeConstrained[Catch[Get[f], "MKPoolExit"], limit, $Aborted]],
          KeyValueMap[(SetEnvironment[#1 -> ""]) &, ea];
          If[hepFlag && TrueQ[Global`$mkFCLoaded],
            Quiet@ToExpression["FeynCalc`FCClearScalarProducts[]"]];
          Quiet@ClearAll["Global`mk*"]];
        If[rv === $Aborted,
          <|"ok" -> False, "exit_code" -> 124, "error" -> "TIME_CONSTRAINED_ABORTED",
            "elapsed_ms" -> ToString[Round[1000.0 (AbsoluteTime[] - start)]],
            "domain" -> d, "hep_warm" -> hepFlag, "log" -> log|>,
          code = If[IntegerQ[rv], rv, 0];
          <|"ok" -> (code === 0), "exit_code" -> code,
            "elapsed_ms" -> ToString[Round[1000.0 (AbsoluteTime[] - start)]],
            "domain" -> d, "hep_warm" -> hepFlag, "log" -> log|>]
      ],
      k]];
  If[AssociationQ[res], res, <|"ok" -> False, "error" -> ToString[res, InputForm]|>]];

poolHandleWls[req_Association] := Module[
  {wlsName, outName, envAssoc, wlsFile, outFile, kl, k, t0, res},
  wlsName = Lookup[req, "wls_name", ""];
  outName = Lookup[req, "out_name", ""];
  envAssoc = Lookup[req, "env", <||>];
  If[! AssociationQ[envAssoc], envAssoc = <||>];
  wlsFile = FileNameJoin[{$poolDir, wlsName}];
  outFile = FileNameJoin[{$poolDir, outName}];
  If[! FileExistsQ[wlsFile],
    Return[<|"ok" -> False, "exit_code" -> 127, "error" -> ("FILE_NOT_FOUND: " <> wlsName)|>]];
  t0 = AbsoluteTime[];
  kl = Quiet@LaunchKernels[1];
  If[! ListQ[kl] || Length[kl] < 1,
    Return[<|"ok" -> False, "exit_code" -> 63, "error" -> "LAUNCH_SUBKERNEL_FAILED"|>]];
  k = First[kl];
  res = WithCleanup[
    With[{f = wlsFile, of = outFile, start = t0, ea = envAssoc},
      ParallelEvaluate[
        Module[{log = {}, code = 0},
          If[StringQ[of] && of =!= "", SetEnvironment["WL_OUT" -> of]];
          SetEnvironment["WL_SCRIPT_DIR" -> DirectoryName[f]];
          KeyValueMap[(SetEnvironment[#1 -> ToString[#2]]) &, ea];
          Block[{
            Print = (AppendTo[log, StringJoin[ToString /@ {##}]];) &,
            Exit = (Throw[If[{##} === {}, 0, First[{##}]], "MKPoolExit"]) &
          },
            code = Catch[Get[f], "MKPoolExit"];
            If[! IntegerQ[code], code = 0]];
          KeyValueMap[(SetEnvironment[#1 -> ""]) &, ea];
          <|"ok" -> (code === 0), "exit_code" -> code,
            "elapsed_ms" -> ToString[Round[1000.0 (AbsoluteTime[] - start)]],
            "log" -> log|>
        ],
        k]],
    Quiet@CloseKernels[k]];
  If[AssociationQ[res], res, <|"ok" -> False, "error" -> ToString[res, InputForm]|>]];

Print["MATHKIT_POOL_READY"];
While[True,
  line = InputString[""];
  If[line === EndOfFile || line === $Failed, Break[]];
  line = StringTrim[line];
  If[line === "", Continue[]];
  If[line === "QUIT", Break[]];
  reqPath = FileNameJoin[{$poolDir, "req_" <> line <> ".json"}];
  respPath = FileNameJoin[{$poolDir, "resp_" <> line <> ".json"}];
  req = Quiet@Check[Import[reqPath, "RawJSON"], $Failed];
  If[! AssociationQ[req],
    Print["MATHKIT_POOL_ERR BAD_REQ " <> line]; Continue[]];
  kind = Lookup[req, "kind", "eval"];
  ans = Switch[kind,
    "eval", poolHandleEval[req],
    "run_wls", If[StringQ[Lookup[req, "domain", ""]] && Lookup[req, "domain", ""] =!= "",
                  poolHandleDomainWls[req], poolHandleWls[req]],
    "domains", <|"ok" -> True, "domains" -> Keys[$poolKernels], "hep_ready" -> TrueQ[$poolHepReady]|>,
    _, <|"ok" -> False, "error" -> ("UNKNOWN_KIND: " <> ToString[kind])|>];
  poolWriteJson[respPath, ans];
  Print["MATHKIT_POOL_DONE " <> line]
];
Quiet@CloseKernels[];
Exit[0];
'''

_assert_ascii_wls(_POOL_HOST_WLS)


class WolframPool:
    """管理 1 个常驻 Wolfram 控制主核与按域隔离的 subkernel 池。"""

    def __init__(self, mode: str = "auto", startup_timeout: int = 45):
        if mode not in ("off", "auto", "pool"):
            raise ValueError(f"未知 wolfram 模式: {mode}（可选: off / auto / pool）")
        self.mode = mode
        self.startup_timeout = startup_timeout
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._stdout_q: queue.Queue[str | None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=200)
        self._stderr_thread: threading.Thread | None = None
        self._tmp_dir: Path | None = None
        self._state = "off" if mode == "off" else "idle"
        self._last_error = ""
        self._active_domains: set[str] = set()
        self._hep_ready = False
        self._seq = 0
        self._found = find_wolfram() if mode != "off" else None
        if mode != "off" and self._found is None:
            self._state = "unavailable"
            self._last_error = "未找到本机 wolfram.exe（可设 WOLFRAM_EXE 环境变量）"
        atexit.register(self.close)

    @property
    def is_ready(self) -> bool:
        return self._state == "ready" and self._proc is not None and self._proc.poll() is None

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "exe_found": self._found is not None,
            "exe_path": self._found[0] if self._found else None,
            "state": self._state,
            "active_domains": sorted(self._active_domains),
            "hep_ready": self._hep_ready,
            "last_error": self._last_error or None,
        }

    def ensure_started(self) -> bool:
        """惰性启动常驻主核；若槽位被占或不可用则返回 False 并记录状态。"""
        with self._lock:
            if self.mode == "off":
                return False
            if self.is_ready:
                return True
            if self._state in ("license_busy", "unavailable"):
                return False
            if self._found is None:
                self._state = "unavailable"
                return False

            exe, pre = self._found
            tmp = Path(tempfile.mkdtemp(prefix="mathkit_wlpool_"))
            host_wls = tmp / "pool_host.wls"
            host_wls.write_text(_POOL_HOST_WLS, encoding="ascii", newline="\n")
            try:
                env = os.environ.copy()
                env["WL_POOL_DIR"] = str(tmp)
                proc = subprocess.Popen(
                    [exe, *pre, str(host_wls)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    bufsize=0,
                )
            except OSError as exc:
                shutil.rmtree(tmp, ignore_errors=True)
                self._state = "unavailable"
                self._last_error = f"启动 Wolfram 失败: {exc}"
                return False

            self._tmp_dir = tmp
            self._proc = proc
            self._stderr_tail.clear()
            q: queue.Queue[str | None] = queue.Queue()
            self._stdout_q = q

            def _pump(stream, out_q):
                try:
                    for raw_line in iter(stream.readline, b""):
                        out_q.put(raw_line.decode("utf-8", "replace").strip())
                finally:
                    out_q.put(None)

            def _pump_err(stream, tail):
                try:
                    for raw_line in iter(stream.readline, b""):
                        tail.append(raw_line.decode("utf-8", "replace").rstrip())
                except Exception:
                    pass

            threading.Thread(target=_pump, args=(proc.stdout, q), daemon=True).start()
            err_th = threading.Thread(target=_pump_err, args=(proc.stderr, self._stderr_tail), daemon=True)
            err_th.start()
            self._stderr_thread = err_th

            t_deadline = time.monotonic() + self.startup_timeout
            buf_lines = []
            ready = False
            while time.monotonic() < t_deadline:
                rem = max(0.05, t_deadline - time.monotonic())
                try:
                    line = q.get(timeout=min(0.5, rem))
                except queue.Empty:
                    if proc.poll() is not None:
                        break
                    continue
                if line is None:
                    break
                buf_lines.append(line)
                if "MATHKIT_POOL_READY" in line:
                    ready = True
                    break

            if ready:
                self._state = "ready"
                self._last_error = ""
                return True

            rc = proc.poll()
            err_tail = ""
            if rc is not None and self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
            if self._stderr_tail:
                err_tail = "\n".join(self._stderr_tail)
            joined = ("\n".join(buf_lines) + "\n" + err_tail).strip()
            self._teardown_locked()
            if rc in (1, 63) and "No valid password found" in joined:
                self._state = "license_busy"
                self._last_error = (
                    f"Wolfram 独立主槽位已占满（ExitCode {rc}: No valid password found）；"
                    "已降级为 SymPy 热服务 + 纯 ASCII .wls 发射模式。"
                )
            else:
                self._state = "error"
                self._last_error = f"Wolfram 主核启动失败（exit={rc}）: {joined[-400:]}"
            return False

    def _send_request_locked(self, req: dict, timeout: int) -> dict:
        if not self.is_ready or self._tmp_dir is None:
            return {"ok": False, "error": self._last_error or f"pool_state={self._state}"}
        self._seq += 1
        seq_id = str(self._seq)
        req_p = self._tmp_dir / f"req_{seq_id}.json"
        resp_p = self._tmp_dir / f"resp_{seq_id}.json"
        req_p.write_text(json.dumps(req, ensure_ascii=True), encoding="utf-8")
        try:
            assert self._proc is not None and self._proc.stdin is not None
            # 只经 stdin 发送纯 ASCII 数字序号，彻底规避 Windows ANSI 路径乱码
            self._proc.stdin.write((seq_id + "\n").encode("ascii"))
            self._proc.stdin.flush()
            deadline = time.monotonic() + timeout + 60
            done = False
            err_line = ""
            q = self._stdout_q
            while q is not None and time.monotonic() < deadline:
                rem = max(0.05, deadline - time.monotonic())
                try:
                    line = q.get(timeout=min(0.5, rem))
                except queue.Empty:
                    if self._proc.poll() is not None:
                        break
                    continue
                if line is None:
                    break
                line = line.strip('"')
                if line == f"MATHKIT_POOL_DONE {seq_id}" or line == "MATHKIT_POOL_DONE":
                    done = True
                    break
                if line.startswith("MATHKIT_POOL_ERR"):
                    err_line = line
                    break
            if err_line:
                return {"ok": False, "error": err_line}
            if not done:
                self._teardown_locked()
                self._state = "error"
                self._last_error = f"Wolfram 池请求超时或主核退出（>{timeout + 60}s）"
                return {"ok": False, "error": self._last_error}
            if not resp_p.is_file():
                return {"ok": False, "error": "Wolfram 池未产出响应 JSON"}
            return load_wl_result(str(resp_p))
        finally:
            for f in (req_p, resp_p):
                try:
                    f.unlink(missing_ok=True)
                except Exception:
                    pass

    def eval_code(self, code: str, domain: str = "general", timeout: int = 120) -> dict:
        """在指定隔离域 subkernel 中执行纯 ASCII Wolfram 代码。"""
        if domain not in VALID_DOMAINS:
            return {"ok": False, "error": f"未知 subkernel 域: {domain}（可选: {', '.join(VALID_DOMAINS)}）"}
        try:
            _assert_ascii_wls(code)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not self.ensure_started():
            return {"ok": False, "state": self._state, "license_busy": self._state == "license_busy",
                    "error": self._last_error}
        with self._lock:
            res = self._send_request_locked(
                {"kind": "eval", "domain": domain, "code": code, "time_constraint": int(timeout)},
                timeout=timeout,
            )
            if res.get("ok"):
                self._active_domains.add(domain)
                if domain == "hep":
                    self._hep_ready = True
            return res

    def run_wls(
        self,
        wls_code: str,
        timeout: int = 180,
        domain: str | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> dict:
        """在一次性隔离 subkernel（或指定常驻域 subkernel）中执行纯 ASCII .wls 并返回解析后的 JSON。"""
        if domain is not None and domain not in VALID_DOMAINS:
            return {"ok": False, "error": f"未知 subkernel 域: {domain}（可选: {', '.join(VALID_DOMAINS)}）"}
        _assert_ascii_wls(wls_code)
        if not self.ensure_started():
            return {"ok": False, "state": self._state, "license_busy": self._state == "license_busy",
                    "error": self._last_error}
        with self._lock:
            assert self._tmp_dir is not None
            self._seq += 1
            job_wls_name = f"job_{self._seq}.wls"
            job_out_name = f"job_{self._seq}.json"
            job_wls = self._tmp_dir / job_wls_name
            job_out = self._tmp_dir / job_out_name
            job_wls.write_text(wls_code, encoding="ascii", newline="\n")
            try:
                res = self._send_request_locked(
                    {
                        "kind": "run_wls",
                        "wls_name": job_wls_name,
                        "out_name": job_out_name,
                        "domain": domain or "",
                        "time_constraint": int(timeout),
                        "env": {str(k): str(v) for k, v in (extra_env or {}).items()},
                    },
                    timeout=timeout,
                )
                data = None
                if job_out.is_file():
                    data = load_wl_result(str(job_out))
                else:
                    # 回退解析打印日志中的 JSON 标记
                    log = res.get("log") or []
                    if log:
                        joined = "\n".join(str(x) for x in log)
                        try:
                            data = load_wl_result(joined)
                        except Exception:
                            data = None
                if data is None:
                    data = res
                if domain and isinstance(data, dict):
                    data.setdefault("pool_domain", domain)
                    if domain == "hep":
                        data.setdefault("hep_warm", True)
                        if data.get("ok") or res.get("hep_warm"):
                            self._active_domains.add("hep")
                            self._hep_ready = True
                return data
            finally:
                for f in (job_wls, job_out):
                    try:
                        f.unlink(missing_ok=True)
                    except Exception:
                        pass

    def _teardown_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_q = None
        self._stderr_thread = None
        self._active_domains.clear()
        self._hep_ready = False
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=5)
            except Exception:
                pass
            if proc.poll() is None:
                _kill_tree(proc)
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def close(self) -> None:
        with self._lock:
            self._teardown_locked()
            if self._state == "ready":
                self._state = "closed"
