# -*- coding: utf-8 -*-
"""双层路由与异构双引擎（SymPy + Wolfram Engine）交叉验证三级裁决器。

裁决状态：
  PROVED           : 符号差精确归零（WL-side EqVerdict 或 SymPy simplify）
  LIKELY_MATCH     : 符号未能归零，但满足假设的随机高精度数值抽检一致
  CONFLICT         : 数值反例证明两引擎结果不一致（ok=False，返回非零退出码）
  WOLFRAM_VERIFIED : SymPy 未求值/残留惰性对象，Wolfram 给出有效闭式
  SYMPY_VERIFIED   : Wolfram 未求值/失败，SymPy 给出有效闭式
  UNKNOWN          : 两端均未给出足够证据，绝不冒充 PASS（ok=False）
"""

from __future__ import annotations

import math
import random

import sympy as sp

from ._state import STATE
from .wolfram_bridge import _strip_precision_marks, emit_wls, load_wl_result, render_eval_wls, run_wls_direct
from .wolfram_codec import (
    WOLFRAM_CMDS,
    _rename_reserved_in_expr,
    _to_wl,
    build_wl_task,
    decode_wl_to_sympy,
)

_UNEVAL_HEADS = (sp.Integral, sp.Sum, sp.Product, sp.Limit)


def has_unevaluated(expr) -> bool:
    if expr is None or not hasattr(expr, "has"):
        return False
    return bool(expr.has(*_UNEVAL_HEADS))


def _sample_value(sym: sp.Symbol, rng: random.Random):
    if sym.is_integer is True:
        if sym.is_positive is True:
            return rng.randint(1, 6)
        if sym.is_negative is True:
            return -rng.randint(1, 6)
        return rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
    if sym.is_positive is True:
        return sp.Rational(rng.randint(3, 30), 10)
    if sym.is_negative is True:
        return -sp.Rational(rng.randint(3, 30), 10)
    val = rng.choice((-1, 1)) * sp.Rational(rng.randint(3, 25), 10)
    return val


def _numeric_compare(a, b, n_probe: int = 5, tol: float = 1e-10, conflict_tol: float = 1e-6):
    """在满足假设的随机点上高精度比较两个 SymPy 表达式。"""
    free = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    if not free:
        try:
            va = complex(sp.N(a, 25))
            vb = complex(sp.N(b, 25))
        except Exception:
            return "unknown", 0, None, None
        if not (math.isfinite(va.real) and math.isfinite(va.imag)
                and math.isfinite(vb.real) and math.isfinite(vb.imag)):
            return "unknown", 0, None, None
        err = abs(va - vb) / max(abs(va), abs(vb), 1e-15)
        if err <= tol:
            return "match", 1, err, None
        if err > conflict_tol:
            return "conflict", 1, err, {"point": {}, "sympy": str(va), "wolfram": str(vb)}
        return "unknown", 1, err, None

    rng = random.Random(20261221)
    used = 0
    worst = 0.0
    for _ in range(n_probe * 8):
        if used >= n_probe:
            break
        pt = {s: _sample_value(STATE.sym_assumptions.get(s.name, s), rng) for s in free}
        try:
            va = complex(sp.N(a.subs(pt), 25))
            vb = complex(sp.N(b.subs(pt), 25))
        except Exception:
            continue
        if not (math.isfinite(va.real) and math.isfinite(va.imag)
                and math.isfinite(vb.real) and math.isfinite(vb.imag)):
            continue
        used += 1
        err = abs(va - vb) / max(abs(va), abs(vb), 1e-15)
        if err > worst:
            worst = err
        if err > conflict_tol:
            return "conflict", used, err, {
                "point": {str(k): str(v) for k, v in pt.items()},
                "sympy": str(va),
                "wolfram": str(vb),
            }
    if used >= min(3, n_probe):
        return ("match" if worst <= tol else "unknown"), used, worst, None
    return "unknown", used, (worst if used else None), None


def _parse_wl_complex(num_str: str) -> complex:
    """解析 Wolfram 输出的实/复数值字符串（含精度反引号、*^ 科学记数与 *I）。"""
    cleaned = _strip_precision_marks(str(num_str)).strip().replace("*^", "e").replace(" ", "")
    try:
        return complex(cleaned.replace("I", "j"))
    except ValueError:
        from sympy.parsing.mathematica import parse_mathematica
        wl_clean = _strip_precision_marks(str(num_str)).strip()
        return complex(sp.N(parse_mathematica(wl_clean), 25))


def judge_cross(
    sympy_expr,
    wl_payload: dict,
    rev_map: dict[str, str] | None = None,
    sympy_uneval: bool = False,
    n_probe: int = 5,
    tol: float = 1e-10,
) -> dict:
    """对 SymPy 与 Wolfram Engine 的结果执行异构双引擎三级裁决。"""
    wl_ok = bool(wl_payload.get("ok"))
    wl_expr_str = str(wl_payload.get("expr_wl") or "").strip()
    wl_latex = str(wl_payload.get("latex") or "").strip()
    wl_uneval = bool(wl_payload.get("unevaluated"))
    wl_eq = str(wl_payload.get("eq_verdict") or "").upper()
    wl_num = str(wl_payload.get("numeric") or "").strip()

    sympy_str = "" if sympy_expr is None else str(sympy_expr)
    sympy_valid = sympy_expr is not None and not sympy_uneval and not has_unevaluated(sympy_expr)
    wl_valid = wl_ok and bool(wl_expr_str) and not wl_uneval

    base = {
        "sympy_str": sympy_str,
        "wl_str": wl_expr_str,
        "wl_latex": wl_latex,
        "max_rel_err": None,
        "probe_count": 0,
        "counterexample": None,
        "decode_note": None,
    }

    # 单边有效情形
    if not sympy_valid and wl_valid:
        return {
            **base,
            "verdict": "WOLFRAM_VERIFIED",
            "ok": True,
            "note": f"SymPy 未求值/失败，Wolfram 给出闭式" + (f"（numeric={wl_num}）" if wl_num else ""),
        }
    if sympy_valid and not wl_valid:
        return {
            **base,
            "verdict": "SYMPY_VERIFIED",
            "ok": True,
            "note": "Wolfram 未求值/失败，SymPy 给出闭式",
        }
    if not sympy_valid and not wl_valid:
        return {
            **base,
            "verdict": "UNKNOWN",
            "ok": False,
            "note": "双引擎均未得到可用闭式结果",
        }

    # 1) Wolfram 端符号等价证明优先
    if wl_eq == "PROVED":
        return {
            **base,
            "verdict": "PROVED",
            "ok": True,
            "max_rel_err": 0.0,
            "note": f"Wolfram 符号差归零（{wl_payload.get('eq_detail') or 'exact'}）",
        }

    # 2) 解码回 SymPy 做符号差检查与高精度数值抽检
    wl_sympy, dec_note = decode_wl_to_sympy(wl_expr_str, rev_map=rev_map)
    base["decode_note"] = dec_note
    if wl_sympy is not None:
        try:
            diff = sp.simplify(sympy_expr - wl_sympy)
            if diff == 0:
                return {
                    **base,
                    "verdict": "PROVED",
                    "ok": True,
                    "max_rel_err": 0.0,
                    "note": "SymPy 符号差精确归零",
                }
        except Exception:
            pass

        status, cnt, worst, cex = _numeric_compare(sympy_expr, wl_sympy, n_probe=n_probe, tol=tol)
        base["probe_count"] = cnt
        base["max_rel_err"] = worst
        base["counterexample"] = cex
        if status == "conflict":
            return {
                **base,
                "verdict": "CONFLICT",
                "ok": False,
                "note": f"发现反例，双引擎数值不一致（rel_err={worst:.3e}）",
            }
        if status == "match":
            return {
                **base,
                "verdict": "LIKELY_MATCH",
                "ok": True,
                "note": f"符号形式不同，但 {cnt} 点高精度数值一致（max_rel_err={worst:.2e}）",
            }

    # 3) 若 WL 端给出 LIKELY（PossibleZeroQ）
    if wl_eq == "LIKELY":
        return {
            **base,
            "verdict": "LIKELY_MATCH",
            "ok": True,
            "note": "Wolfram PossibleZeroQ 判定等价（启发式，非严格符号证明）",
        }

    # 4) 若两边均为纯数值标量但 WL 无法 parse_mathematica，则尝试比对 numeric 字段
    if wl_num and not sympy_expr.free_symbols:
        try:
            va = complex(sp.N(sympy_expr, 25))
            vb = _parse_wl_complex(wl_num)
            err = abs(va - vb) / max(abs(va), abs(vb), 1e-15)
            base["probe_count"] = 1
            base["max_rel_err"] = err
            if err <= tol:
                return {**base, "verdict": "LIKELY_MATCH", "ok": True, "note": f"标量数值一致（rel_err={err:.2e}）"}
            if err > 1e-6:
                return {
                    **base,
                    "verdict": "CONFLICT",
                    "ok": False,
                    "counterexample": {"point": {}, "sympy": str(va), "wolfram": str(vb)},
                    "note": f"标量数值冲突（rel_err={err:.3e}）",
                }
        except Exception:
            pass

    return {
        **base,
        "verdict": "UNKNOWN",
        "ok": False,
        "note": f"无法确认等价性（{dec_note or 'sympy/wl 未收敛'}）",
    }


def _emit_cross_output(out, mode: str, verdict: dict):
    out.engine = mode
    if out.as_json:
        return out.finish(
            verdict.get("wl_str") if mode == "wolfram" else verdict["verdict"],
            ok=verdict["ok"],
            error=(None if verdict["ok"] else verdict["note"]),
            note=verdict["note"],
            extra=verdict,
            latex=verdict.get("wl_latex") or "",
        )
    print(f"裁决: {verdict['verdict']} ({'PASS' if verdict['ok'] else 'FAIL'})")
    if verdict.get("sympy_str"):
        print(f"SymPy:   {verdict['sympy_str']}")
    print(f"Wolfram: {verdict.get('wl_str') or '(空)'}")
    if verdict.get("wl_latex"):
        print(f"LaTeX:   ${verdict['wl_latex']}$")
    if verdict.get("max_rel_err") is not None:
        print(f"误差:    max_rel_err={verdict['max_rel_err']:.2e} (probes={verdict['probe_count']})")
    if verdict.get("counterexample"):
        print(f"反例:    {verdict['counterexample']}")
    print(f"说明:    {verdict['note']}")
    return 0 if verdict["ok"] else 1


def run_wolfram_or_cross(mode: str, cmd: str, out, rest: list[str], opt: dict, run_sympy_fn):
    """处理 --engine wolfram 与 --engine cross 的统一入口。"""
    if cmd not in WOLFRAM_CMDS:
        return out.finish(
            ok=False,
            error=f"命令 {cmd!r} 暂不支持 --engine {mode}（支持: {', '.join(sorted(WOLFRAM_CMDS))}）",
        )

    task = build_wl_task(cmd, rest, opt)
    sympy_expr = None
    sympy_wl = None
    sympy_uneval = False
    sympy_err = None

    if mode == "cross":
        sympy_expr, sympy_uneval, sympy_err = run_sympy_fn(cmd, rest, opt)
        if sympy_expr is not None and not sympy_uneval and not has_unevaluated(sympy_expr):
            try:
                sympy_wl = _to_wl(_rename_reserved_in_expr(sympy_expr, task.get("fwd_map", {})))
            except Exception:
                sympy_wl = None

    tc = int(opt.get("timeout", 120)) if str(opt.get("timeout", "")).isdigit() else 120
    wls_code = render_eval_wls(
        task["wl_code"],
        wl_assum=task["assumptions"],
        sympy_wl=sympy_wl,
        probe_vars=task["free_syms"],
        time_constraint=tc,
    )

    # 1) --emit-wls PATH (或 '-')：仅发射经纯 ASCII 预检的 .wls
    emit_path = opt.get("emit-wls")
    if emit_path is not None and emit_path is not True:
        info = emit_wls(wls_code, str(emit_path))
        out.engine = mode
        if out.as_json:
            return out.finish(
                info["path"] or "stdout",
                ok=True,
                note=info["mcp_hint"],
                extra={"preflight": info["preflight"], "code": info["code"], "mcp_hint": info["mcp_hint"]},
                latex="",
            )
        if emit_path == "-":
            print(info["code"])
        else:
            print(f"已写入纯 ASCII 脚本: {info['path']}")
            print(f"预检: OK (non_ascii=0, balance={info['preflight']['balance']})")
            print(f"MCP 执行: {info['mcp_hint']}")
        return 0

    # 2) --wl-result PATH：加载外部（如 MCP RunScriptSubkernel）产出的 JSON
    wl_res_path = opt.get("wl-result")
    if wl_res_path is not None and wl_res_path is not True:
        wl_payload = load_wl_result(str(wl_res_path))
    elif callable(STATE.wl_runner):
        # 3) 常驻 WolframPool（mathkit-mcp 注入）
        wl_payload = STATE.wl_runner(wls_code, timeout=tc)
    else:
        # 4) 默认直调本机 wolfram.exe
        wl_payload = run_wls_direct(wls_code, timeout=tc)

    if mode == "wolfram":
        out.engine = "wolfram"
        if not wl_payload.get("ok"):
            return out.finish(
                ok=False,
                error=wl_payload.get("error") or f"Wolfram 求值失败: {wl_payload.get('messages')}",
                extra=wl_payload,
            )
        expr_wl = wl_payload.get("expr_wl", "")
        latex = wl_payload.get("latex", "")
        note = "Wolfram 原始字符串输出"
        if wl_payload.get("unevaluated"):
            note += "（⚠ 含未求值头部）"
        return out.finish(expr_wl, ok=True, note=note, extra=wl_payload, latex=latex)

    # mode == "cross"
    verdict = judge_cross(
        sympy_expr,
        wl_payload,
        rev_map=task["rev_map"],
        sympy_uneval=(sympy_uneval or sympy_err is not None),
    )
    if sympy_err:
        verdict["sympy_error"] = sympy_err
    return _emit_cross_output(out, mode, verdict)
