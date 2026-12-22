#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mathkit -- SymPy + SymEngine 统一符号计算 CLI（mathkit skill 主入口）。

结构已拆分为 scripts/mathkit_pkg/ 模块包，本文件保留为薄入口与向后兼容导出层：
  _state.py   : RuntimeState、表达式安全守卫、parse/Out/SymEngine 快路径
  hardened.py : 原 math_tool 加固层（双通道数值对账）
  domains.py  : 代数/靶向化简/微积分/围道/求解/线代/数论/统计/逻辑/代码生成/几何/置换/绘图
  physics.py  : 单位/Wigner/CG/氢原子/Dirac/物理符号保护/矢量/相量/量纲/变分/规范场
  gr_core.py  : GR 基础张量/协变导数/Lie/Bianchi/Killing
  gr_ext.py   : ADM/能量条件/结构常数/Kerr 稀疏标量曲率/NP/微分形式/c_tensor

用法示例:
  python scripts/mathkit.py expand "(x+1)^100"
  python scripts/mathkit.py linalg eigen "[[1,2],[2,1]]"
  python scripts/mathkit.py --json integrate "x^2" x 0 1
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time

_T_PROC_START = time.perf_counter()

# 确保 audit_docs.py / selfcheck.py 通过 spec_from_file_location 加载本文件时仍能找到 mathkit_pkg
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

import sympy as sp  # noqa: E402

from mathkit_pkg._state import (  # noqa: E402
    ENGINE_NAMES,
    STATE,
    SYM_ASSUMPTIONS,
    TRIG_METHODS,
    Out,
    c_se,
    parse,
    register_syms,
    set_import_ms,
)
from mathkit_pkg.domains import (  # noqa: E402
    _simple,
    c_codegen,
    c_collect,
    c_contour,
    c_degree,
    c_diophantine,
    c_discriminant,
    c_expand,
    c_factor,
    c_factor_terms,
    c_fourier_transform,
    c_fu,
    c_gcd,
    c_geo,
    c_groebner,
    c_ilaplace,
    c_ineq,
    c_laplace,
    c_lcm,
    c_linalg,
    c_linsolve,
    c_logic,
    c_minpoly,
    c_neval,
    c_nonlinsolve,
    c_nroots,
    c_nsolve,
    c_nt,
    c_perm,
    c_plot,
    c_pretty,
    c_refine,
    c_resultant,
    c_rewrite,
    c_roots,
    c_rsolve,
    c_simp,
    c_simplify,
    c_solveset,
    c_stats,
    c_to_numpy,
    c_trigsimp,
)
from mathkit_pkg.cross_verify import (  # noqa: E402
    WOLFRAM_CMDS,
    has_unevaluated,
    run_wolfram_or_cross,
)
from mathkit_pkg.gr_ext import c_forms, c_tensor  # noqa: E402
from mathkit_pkg.hardened import _delegate, _mt_main  # noqa: E402
from mathkit_pkg.qft import c_qft  # noqa: E402
from mathkit_pkg.physics import (  # noqa: E402
    _DEps,
    _DG,
    _DG5,
    _DMet,
    _d_parse,
    _d_simplify,
    _d_trace,
    c_cg,
    c_convert,
    c_dim,
    c_dirac,
    c_gauge,
    c_hydrogen,
    c_phasor,
    c_variation,
    c_vec,
    c_wigner,
    register_physics_syms,
)

IMPORT_MS = set_import_ms(_T_PROC_START)

# 取值受限的选项：只有下一个 token 命中白名单才算作它的值，否则视为「缺值」。
_VALUE_FLAGS = {"engine": ENGINE_NAMES, "method": TRIG_METHODS}

# 纯布尔选项：永不消费后继 token。
_BOOL_FLAGS = {
    "json", "trace", "trig", "no-check", "coeffs", "deep", "force",
    "preserve-e", "normalize", "quiet", "physics", "metric", "quick",
    "float", "numeric", "sparse", "assume-dimensionless",
    # 张量 / 相量 / QFT 布尔开关（漏在这里放在位置参数前会吞掉矩阵/矢量参数）
    "first", "lower", "all", "no-simplify", "cross",
    "euclid", "expand",
    "dirac", "keep-tadpoles", "keep-wf", "truncated", "no-truncate", "paint",
}

# 允许转发给内置加固层 _mt_main 的选项白名单（取代易漏项的黑名单）
_DELEGATE_OPTS = {
    "float", "numeric", "deep", "preserve-e", "coeffs",
    "subs", "jac", "at",
}


# ================================================================ 主表
TABLE = {
    # 代数
    "simplify": c_simplify,
    "expand": c_expand,
    "factor": c_factor,
    "apart": _simple("apart", lambda e, *a: sp.apart(e, *a)),
    "together": _simple("together", sp.together),
    "cancel": _simple("cancel", sp.cancel),
    "trigsimp": c_trigsimp,
    "refine": c_refine,
    "fu": c_fu,
    "factor_terms": c_factor_terms,
    "simp": c_simp,
    "logcombine": _simple("logcombine", lambda e: sp.logcombine(e, force=True)),
    "powsimp": _simple("powsimp", sp.powsimp),
    "radsimp": _simple("radsimp", sp.radsimp),
    "collect": c_collect,
    "rewrite": c_rewrite,
    "gcd": c_gcd,
    "lcm": c_lcm,
    "resultant": c_resultant,
    "discriminant": c_discriminant,
    "groebner": c_groebner,
    "roots": c_roots,
    "nroots": c_nroots,
    "minpoly": c_minpoly,
    "degree": c_degree,
    # 微积分新增
    "laplace": c_laplace,
    "ilaplace": c_ilaplace,
    "ftransform": c_fourier_transform,
    "contour": c_contour,
    # 求解新增
    "solveset": c_solveset,
    "linsolve": c_linsolve,
    "nonlinsolve": c_nonlinsolve,
    "rsolve": c_rsolve,
    "diophantine": c_diophantine,
    "ineq": c_ineq,
    "nsolve": c_nsolve,
    # 线代 / 数论 / 统计 / 单位 / 物理 / 逻辑
    "linalg": c_linalg,
    "nt": c_nt,
    "stats": c_stats,
    "convert": c_convert,
    "wigner": c_wigner,
    "cg": c_cg,
    "hydrogen": c_hydrogen,
    "dirac": c_dirac,
    "tensor": c_tensor,
    "logic": c_logic,
    "se": c_se,
    "geo": c_geo,
    "perm": c_perm,
    "neval": c_neval,
    "plot": c_plot,
    "pretty": c_pretty,
    "expand_trig": _simple("expand_trig", sp.expand_trig),
    "ratsimp": _simple("ratsimp", sp.ratsimp),
    "sqrtdenest": _simple("sqrtdenest", sp.sqrtdenest),
    "powdenest": _simple("powdenest", sp.powdenest),
    "signsimp": _simple("signsimp", sp.signsimp),
    "separatevars": _simple("separatevars", sp.separatevars),
    "besselsimp": _simple("besselsimp", sp.besselsimp),
    "codegen": c_codegen,
    "to-numpy": c_to_numpy,
    # 物理 / 矢量 / 变分 / 规范场 / 微分形式
    "vec": c_vec,
    "phasor": c_phasor,
    "dim": c_dim,
    "variation": c_variation,
    "gauge": c_gauge,
    "forms": c_forms,
    "qft": c_qft,
}

# 走内置加固层 _delegate() 的命令（原 math_tool 实现，已并入 mathkit_pkg/hardened.py）
DELEGATE = {
    "integrate", "subs-integrate", "limit", "series", "summation", "product",
    "residue", "residues", "dsolve", "ode-series", "multi-integrate", "converge",
    "fourier", "orthdiag", "dist", "expect", "var", "mgf", "mle", "ci",
    "check", "evalf", "latex", "nsimplify", "gammasimp", "combsimp",
    "hyperexpand", "matrix", "matrix-eqsolve", "numeric-integrate", "subs", "coeff",
    "solve", "diff",
}


HELP = """mathkit -- SymPy + SymEngine 统一符号计算

用法: mathkit.py [--json] [--engine auto|sympy|symengine|wolfram|cross] [--sym "x:positive"] <命令> [参数...]

代数     simplify/expand/factor/apart/together/cancel/trigsimp/logcombine/
         powsimp/radsimp/collect/rewrite/gcd/lcm/resultant/discriminant/
         groebner/roots/nroots/minpoly/degree
化简     refine EXPR "x:positive,y:real"      假设下化简（simplify 无此能力）
         trigsimp EXPR [--method matching|groebner|combined] [--deep]
         fu EXPR [--rule TR8]                  Hardy 规则集，可单条触发
         factor_terms EXPR                     只提公因子，不展开
         simp EXPR [--order "cancel,trigsimp,fu,factor_terms"] [--probe 3] [--no-check]
                                              自动流水线：ops 变小 + 数值抽检通过才采纳
微积分   diff/integrate/limit/series/summation/product/residue/
         laplace/ilaplace/ftransform
留数     contour EXPR VAR --domain upper|lower|unit|all [--trig] [--no-check]
         （极点枚举 → 按围道筛选 → 2πi·ΣRes → 双通道对账）
求解     solve/solveset/linsolve/nonlinsolve/dsolve/rsolve/diophantine/ineq/nsolve
线代     linalg <det|inv|rank|rref|trace|transpose|nullspace|columnspace|rowspace|
         charpoly|eigen|eigenvects|jordan|qr|cholesky|svd|pinv|expm|norm|cond|solve> MAT [ARG]
数论     nt <factorint|isprime|primes|totient|divisors|nextprime|primepi|crt|cf|
         binomial|partitions> 参数...
统计     stats <pdf|cdf|quantile|sample> <分布> 参数...；dist/expect/var/mgf 走加固层
单位     convert "3*km/hour" "m/s"
物理符号 --physics   把 E/B/H/D/A/J/S/Q/... 注册为实数符号，避开 SymPy 内置的
         E(欧拉数)/Q(assumptions)/S(sympify) 劫持（vec/phasor/dim 内部自动保护）
矢量     vec <cross|dot|div|curl|grad|lap|conv|dyad> V [W] [--coords "x,y,z"]
         vec check LHS RHS          # 矢量恒等式符号对账
         vec identities             # 6 条常用恒等式一次性对账
相量     phasor avg A B [--cross]   # (1/2)Re(A*·B) 或 (1/2)Re(A*×B)
         phasor check LHS RHS       # 符号对账 + 3 点随机复数抽检
         phasor rms A               # |A|/sqrt(2)
量纲     dim of EXPR | dim check EXPR1 EXPR2 [--defs "Q:0,0,1,1,0,0,0"]
变分     variation L "q(t)" "t" | variation L "phi(t,x,y,z)" "t,x,y,z"
物理     wigner j1 j2 j3 m1 m2 m3 [--kind 3j|6j|9j] / cg j1 m1 j2 m2 j m / hydrogen n l [r]
Dirac    dirac EXPR [--trace] [--dim D] [--g5-scheme ndr]
         支持任意维数 D（保留 O(D-4) 项）与线性组合 (pslash + m)(pslash - m)
QFT      qft <master|feynman|pv|renorm|rge|check-process|fc-dirac|fc-uv|fc-tree|fc-1loop|fc-diag> ...
         # 纯 SymPy/Python：master / feynman / pv (A0,B0) / renorm / rge / check-process
         # FeynCalc/FeynArts/Package-X：fc-dirac / fc-uv / fc-tree / fc-1loop / fc-diag (--order,--paint)
Wolfram  --engine wolfram|cross [--emit-wls PATH|-] [--wl-result JSON] <命令> ...
         # 双引擎交叉验证：PROVED / LIKELY_MATCH / CONFLICT / WOLFRAM_VERIFIED / UNKNOWN
GR张量   tensor <metric|christoffel|riemann|ricci|scalar|einstein|
         kretschmann|weyl|geodesic|covdiff|divergence|metric-compat|
         lie|bianchi|killing|adm|energy|structure|np>
         度规 坐标 [--diag] [--all] [--no-simplify] [--sparse]
         约定：默认号差 −+++，Riemann/Ricci 与 Wald(1984) 一致
微分形式 forms <wedge|d|hodge|cartan|bianchi> ...
规范场   gauge <field|inv|covd> A 坐标 [--structure "a,b,c:1;.."] [--lam "Λ"]
逻辑     logic <sat|simplify|dnf|cnf> "表达式" [--syms p,q,r]
输出     latex / codegen EXPR [--lang c|fortran|rust|julia|octave] / to-numpy EXPR [vars]
其它     evalf / check / matrix / solve / diff ... 走内置加固层（无需外部依赖）
"""


def _parse_argv(argv):
    """解析 CLI 参数为 (as_json, pos, opt, rejected_val)。"""
    as_json = False
    pos, opt, rejected_val = [], {}, {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help", "help"):
            return None, None, None, None
        if a == "--json":
            as_json = True
        elif a.startswith("--"):
            key = a[2:]
            if "=" in key:
                k, v = key.split("=", 1)
                opt[k] = v
            elif key in _VALUE_FLAGS:
                allowed = _VALUE_FLAGS[key]
                if i + 1 < len(argv) and argv[i + 1].lower() in allowed:
                    opt[key] = argv[i + 1].lower()
                    i += 1
                else:
                    opt[key] = True
                    if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                        rejected_val[key] = argv[i + 1]
            elif key in _BOOL_FLAGS:
                opt[key] = True
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                opt[key] = argv[i + 1]
                i += 1
            else:
                opt[key] = True
        else:
            pos.append(a)
        i += 1
    return as_json, pos, opt, rejected_val


def _validate_engine(out, opt, rejected_val):
    """校验 --engine 参数，返回合法引擎名或 None（已输出错误）。"""
    _eng = opt.get("engine", "auto")
    if _eng is True:
        names = " / ".join(ENGINE_NAMES)
        bad = rejected_val.get("engine")
        if bad is not None:
            if bad.lower() in TABLE or bad.lower() in DELEGATE:
                out.finish(ok=False, error=(
                    "--engine 需要一个引擎名（%s）；%r 是命令名，不是引擎名。"
                    "若想用 SymEngine 跑 %r，请写 --engine symengine %r"
                    % (names, bad, bad, bad)))
                return None
            out.finish(ok=False, error="--engine 需要一个引擎名（%s）；收到 %r。" % (names, bad))
            return None
        out.finish(ok=False, error="--engine 需要一个引擎名（%s）" % names)
        return None
    _eng = str(_eng).lower()
    if _eng not in ENGINE_NAMES:
        out.finish(ok=False, error="未知引擎: %s（可选：%s）" % (_eng, " / ".join(ENGINE_NAMES)))
        return None
    return _eng


def _run_sympy_for_cross(cmd, rest, opt):
    """在 --engine cross 内部执行 SymPy 基线并返回 (sympy_expr, is_uneval, err_str)。"""
    buf = io.StringIO()
    try:
        prev_eng = STATE.engine
        STATE.engine = "sympy"
        if cmd in DELEGATE:
            keep = []
            for k, v in opt.items():
                if k not in _DELEGATE_OPTS:
                    continue
                if v is True:
                    keep.append("--" + k)
                else:
                    keep.extend(["--" + k, str(v)])
            with contextlib.redirect_stdout(buf):
                rc = _mt_main(["--json", cmd] + list(rest) + keep)
            raw = buf.getvalue().strip()
            try:
                data = json.loads(raw)
            except Exception:
                return None, False, (raw or f"sympy_delegate_failed(rc={rc})")
            if not data.get("ok") or rc != 0:
                return None, False, str(data.get("error") or raw)
            rstr = data.get("result_str")
            if not rstr:
                return None, False, "empty_result"
            try:
                expr = parse(rstr)
                return expr, has_unevaluated(expr), None
            except Exception as e:
                return None, False, f"parse_sympy_result_failed:{e}"

        if cmd in TABLE:
            sub_opt = {k: v for k, v in opt.items() if k not in ("engine", "emit-wls", "wl-result", "fallback", "timeout")}
            sub_out = Out(cmd, as_json=True)
            with contextlib.redirect_stdout(buf):
                rc = TABLE[cmd](sub_out, list(rest), sub_opt)
            raw = buf.getvalue().strip()
            try:
                data = json.loads(raw)
            except Exception:
                return None, False, (raw or f"sympy_table_failed(rc={rc})")
            if not data.get("ok") or rc != 0:
                return None, False, str(data.get("error") or raw)
            rstr = data.get("result")
            if not rstr:
                return None, False, "empty_result"
            try:
                expr = parse(rstr)
                return expr, has_unevaluated(expr), None
            except Exception as e:
                return None, False, f"parse_sympy_result_failed:{e}"
        return None, False, f"unknown_cmd:{cmd}"
    except Exception as e:
        return None, False, f"{type(e).__name__}: {e}"
    finally:
        STATE.engine = prev_eng


def main(argv):
    as_json, pos, opt, rejected_val = _parse_argv(argv)
    if pos is None or not pos:
        print(HELP)
        return 0

    cmd = pos[0].lower()
    rest = pos[1:]
    out = Out(cmd, as_json)

    _eng = _validate_engine(out, opt, rejected_val)
    if _eng is None:
        return 1

    if "sym" in opt and (opt["sym"] is True or not isinstance(opt["sym"], str) or not opt["sym"].strip()):
        return out.finish(ok=False, error='--sym 需要参数，例如 --sym "n:integer,x:positive"')

    with STATE.scoped():
        STATE.engine = _eng
        if "sym" in opt:
            register_syms(opt["sym"])
        if opt.get("physics"):
            register_physics_syms()
        if opt.get("preserve-e"):
            STATE.e_map_enabled = False

        if _eng in ("wolfram", "cross"):
            try:
                return run_wolfram_or_cross(_eng, cmd, out, rest, opt, _run_sympy_for_cross)
            except SystemExit:
                raise
            except Exception as e:
                msg = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                return out.finish(ok=False, error=msg)

        if _eng == "auto" and opt.get("fallback") == "wolfram" and cmd in WOLFRAM_CMDS:
            s_expr, s_uneval, s_err = _run_sympy_for_cross(cmd, rest, opt)
            if s_expr is not None and not s_uneval and s_err is None:
                return out.finish(s_expr, ok=True)
            reason = "sympy_error" if s_err else "unevaluated_result"
            try:
                rc = run_wolfram_or_cross("wolfram", cmd, out, rest, opt, _run_sympy_for_cross)
                if not as_json:
                    print(f"注: 已从 sympy 自动升级至 wolfram（原因: {reason}）")
                return rc
            except Exception as e:
                return out.finish(ok=False, error=f"{type(e).__name__}: {e}")

        if cmd in DELEGATE:
            keep = []
            for k, v in opt.items():
                if k not in _DELEGATE_OPTS:
                    continue
                if v is True:
                    keep.append("--" + k)
                else:
                    keep.extend(["--" + k, str(v)])
            return _delegate(out, [cmd] + rest + keep)

        if cmd not in TABLE:
            return out.finish(ok=False, error=f"未知命令: {cmd}（mathkit.py --help 查看清单）")

        try:
            return TABLE[cmd](out, rest, opt)
        except SystemExit:
            raise
        except Exception as e:
            msg = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            return out.finish(ok=False, error=msg)


def cli_entry():
    """pyproject.toml console_scripts 入口。"""
    raise SystemExit(main(sys.argv[1:]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
