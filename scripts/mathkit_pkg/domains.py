# -*- coding: utf-8 -*-
"""通用数学域处理器：代数、靶向化简、多项式、积分变换、围道、求解、线代、数论、统计、逻辑、代码生成、几何、置换、绘图。"""

from __future__ import annotations

import sympy as sp
from sympy import S

from ._state import (
    HAS_SE,
    STATE,
    TRIG_METHODS,
    _emit,
    _parse,
    _print_timing,
    _split,
    _sym,
    _vars,
    c_se,
    safe_sympify,
)
from .hardened import _matrix, _res_at_oo

# ================================================================ 代数
def _opt_str(opt, key, default):
    val = opt.get(key)
    if val is None:
        return default
    if val is True:
        raise ValueError(f"--{key} 需要取值")
    return str(val)


def _opt_int(opt, key, default):
    val = opt.get(key)
    if val is None:
        return default
    if val is True:
        raise ValueError(f"--{key} 需要整数取值")
    try:
        return int(val)
    except (TypeError, ValueError):
        raise ValueError(f"--{key} 需要整数取值，收到 {val!r}")


def _opt_float(opt, key, default):
    val = opt.get(key)
    if val is None:
        return default
    if val is True:
        raise ValueError(f"--{key} 需要数值取值")
    try:
        return float(val)
    except (TypeError, ValueError):
        raise ValueError(f"--{key} 需要数值取值，收到 {val!r}")


def c_simplify(out, pos, opt):
    return _emit(out, sp.simplify(_parse(pos[0])))


def c_expand(out, pos, opt):
    if STATE.engine == "symengine" and HAS_SE:
        return c_se(out, ["expand", pos[0]], opt)
    return _emit(out, sp.expand(_parse(pos[0])))


def c_factor(out, pos, opt):
    expr = _parse(pos[0])
    mod = opt.get("modulus")
    if mod is True:
        raise ValueError("--modulus 需要整数取值")
    r = sp.factor(expr, modulus=int(mod)) if mod is not None else sp.factor(expr)
    return _emit(out, r)


def _simple(name, fn):
    def handler(out, pos, opt):
        args = [_parse(p) for p in pos]
        return _emit(out, fn(*args))
    return handler


def c_collect(out, pos, opt):
    return _emit(out, sp.collect(_parse(pos[0]), _sym(pos[1])))


def c_rewrite(out, pos, opt):
    target = pos[1].strip()
    fn = getattr(sp, target, None)
    if fn is None:
        return out.finish(ok=False, error=f"未知重写目标: {target}")
    return _emit(out, _parse(pos[0]).rewrite(fn))


# ---------------------------------------------------------------- 靶向化简（新增）
# simplify 是「挨个试 + 按 count_ops 挑最短」的启发式：没有 assumptions 参数，
# 也经常原地打转（sin^2/(1-cos) 它化不动）。下面补的是它够不着的那几块。
_ASSUME_PROPS = (
    "positive", "negative", "nonzero", "nonnegative", "nonpositive",
    "real", "complex", "imaginary", "nonreal", "rational", "irrational",
    "integer", "prime", "even", "odd", "finite", "infinite", "hermitian",
)


def _predicates(spec):
    """'x:positive,y:real' -> ([Q.positive(x), Q.real(y)], 无法识别的项)。"""
    preds, bad = [], []
    for item in _split(spec or ""):
        if ":" not in item:
            bad.append(item)
            continue
        name, prop = item.split(":", 1)
        prop = prop.strip().lower()
        if prop not in _ASSUME_PROPS:
            bad.append(item)
            continue
        preds.append(getattr(sp.Q, prop)(_sym(name.strip())))
    return preds, bad


def c_refine(out, pos, opt):
    """refine EXPR ["x:positive,..."] —— 在假设下化简（simplify 没有这个能力）。

    sqrt(x**2)：simplify 原样返回；refine(x:real) -> Abs(x)；refine(x:positive) -> x。
    """
    expr = _parse(pos[0])
    spec = pos[1] if len(pos) > 1 else opt.get("assume", "")
    if not isinstance(spec, str):
        spec = ""
    preds, bad = _predicates(spec)
    if bad:
        return out.finish(ok=False, error="无法识别的假设: %s（写法 x:positive，可选属性见 SKILL）"
                          % ", ".join(bad))
    if not preds:
        return out.finish(ok=False, error='refine 需要假设，例如 refine "sqrt(x^2)" "x:real"')
    # refine() 只收一个 assumptions 对象，多个谓词必须用 And 合成
    r = sp.refine(expr, sp.And(*preds))
    return out.finish(r, note="假设: " + ", ".join(str(p) for p in preds))


def c_fu(out, pos, opt):
    """fu EXPR [--rule TR8] —— Hardy 规则集；--rule 只跑单条规则。"""
    import importlib
    # 注意：sympy.simplify.fu 在包命名空间里被同名函数遮蔽，必须走 import_module。
    _fumod = importlib.import_module("sympy.simplify.fu")
    expr = _parse(pos[0])
    rule = opt.get("rule")
    if isinstance(rule, str) and rule.strip():
        rule = rule.strip()
        if not rule.startswith("TR"):
            return out.finish(ok=False, error="--rule 只接受 TR* 规则（如 TR2i / TR8 / TRmorrie / TR22）")
        fn = getattr(_fumod, rule, None)
        if not callable(fn):
            return out.finish(ok=False, error="未知 fu 规则: %s" % rule)
        return _emit(out, fn(expr))
    return _emit(out, _fumod.fu(expr))


def c_factor_terms(out, pos, opt):
    """factor_terms EXPR —— 只提公因子，不展开（factor 会先把式子摊平）。"""
    return _emit(out, sp.factor_terms(_parse(pos[0])))


def c_trigsimp(out, pos, opt):
    """trigsimp EXPR [--method matching|groebner|combined] [--deep]"""
    expr = _parse(pos[0])
    if len(pos) > 1:
        return out.finish(ok=False, error="多余的参数: %s（--method 只接受 %s）"
                          % (" ".join(pos[1:]), " / ".join(TRIG_METHODS)))
    method = opt.get("method", "matching")
    if method is True:
        return out.finish(ok=False, error="--method 需要取值: %s" % " / ".join(TRIG_METHODS))
    method = str(method).lower()
    if method not in TRIG_METHODS:
        return out.finish(ok=False, error="未知 trigsimp 方法: %s（可选: %s）"
                          % (method, " / ".join(TRIG_METHODS)))
    deep = bool(opt.get("deep"))
    r = sp.trigsimp(expr, method=method, deep=deep)
    note = None
    if method != "matching":
        note = ("method=%s：结果形状与 matching 不同（不是精度差异），更慢，且依赖进程哈希种子——"
                "同一输入跨进程可能给出 cos 基或 sin 基两种等价形式；要可复现就用 matching" % method)
    if deep:
        note = (note + "；" if note else "") + "deep=True：对子表达式递归触发"
    return out.finish(r, note=note)


# ---- 自动流水线：逐步尝试 + 数值抽检 + 变差就回退
_SIMP_STEPS = ("cancel", "trigsimp", "fu", "factor_terms")


def _fu_default(e):
    import importlib
    return importlib.import_module("sympy.simplify.fu").fu(e)


_SIMP_OPS = {
    "cancel": sp.cancel,
    "together": sp.together,
    "ratsimp": sp.ratsimp,
    "radsimp": sp.radsimp,
    "factor_terms": sp.factor_terms,
    "factor": sp.factor,
    "sqrtdenest": sp.sqrtdenest,
    "expand_trig": sp.expand_trig,
    "trigsimp": sp.trigsimp,
    "trigsimp-groebner": lambda e: sp.trigsimp(e, method="groebner"),
    "fu": _fu_default,
    "simplify": sp.simplify,
    "expand": sp.expand,
}


def _same_on_samples(a, b, n=3, seed=0, tol=1e-9):
    """随机实点上比对两个表达式。返回 (是否一致, 有效点数, 最大相对偏差)。

    一致 = True / 不一致 = False / 无法数值化 = None（绝不冒充 PASS）。
    抽检盲区：随机点几乎不会落在孤立奇点上，所以 cancel 填洞抓不到。
    """
    import math
    import random

    vs = sorted(a.free_symbols | b.free_symbols, key=str)
    if not vs:
        try:
            na, nb = complex(sp.N(a, 25)), complex(sp.N(b, 25))
        except Exception:
            return None, 0, None
        if not (math.isfinite(na.real) and math.isfinite(na.imag)
                and math.isfinite(nb.real) and math.isfinite(nb.imag)):
            return None, 0, None
        rel = abs(na - nb) / max(abs(na), abs(nb), 1e-12)
        return rel <= tol, 1, rel
    try:
        fa = sp.lambdify(vs, a, "math")
        fb = sp.lambdify(vs, b, "math")
    except Exception:
        return None, 0, None
    rng = random.Random(seed)
    used, worst = 0, 0.0
    for _ in range(n * 8):
        if used >= n:
            break
        pt = [rng.choice((-1, 1)) * rng.uniform(0.2, 3.0) for _ in vs]
        try:
            va, vb = complex(fa(*pt)), complex(fb(*pt))
        except Exception:
            continue
        if not (math.isfinite(va.real) and math.isfinite(va.imag)
                and math.isfinite(vb.real) and math.isfinite(vb.imag)):
            continue
        used += 1
        worst = max(worst, abs(va - vb) / max(abs(va), abs(vb), 1e-12))
    if used == 0:
        return None, 0, None
    return worst <= tol, used, worst


def _brief(e, n=88):
    s = str(e).replace("\n", " ")
    return s if len(s) <= n else s[:n] + "…"


def _holes(orig, res):
    """单变量下找出被 cancel 填掉的可去奇点：原式无定义、化简后有值。

    cancel((x^2-1)/(x-1)) = x+1 在 x=1 处把洞填了 —— 这是数学上不等价的改写，
    随机数值抽检抓不到（几乎不会命中奇点），所以单独枚举分母的零点来查。
    """
    import math

    fs = sorted(orig.free_symbols, key=str)
    if len(fs) != 1:
        return []
    v = fs[0]
    try:
        dens = sp.denom(sp.together(orig))
        if dens == 1:
            return []
        roots = sp.solve(dens, v)
    except Exception:
        return []
    if not isinstance(roots, list):
        return []
    holes = []
    for r in roots:
        try:
            a = complex(sp.N(orig.subs(v, r), 20))
            b = complex(sp.N(res.subs(v, r), 20))
        except Exception:
            continue
        if not math.isfinite(abs(a)) and math.isfinite(abs(b)):
            holes.append(r)
    return holes


def c_simp(out, pos, opt):
    """simp EXPR [--order "cancel,trigsimp,fu,factor_terms"] [--probe N] [--no-check]

    按固定顺序依次尝试，只有同时满足「count_ops 严格变小」和「数值抽检通过」才采纳，
    否则回退到上一步。--no-check 关掉数值抽检（只剩 count_ops 判据，慎用）。
    """
    if not pos:
        return out.finish(ok=False, error='用法: simp EXPR [--order "cancel,trigsimp,fu,factor_terms"]')
    orig = _parse(pos[0])
    order_s = opt.get("order")
    if isinstance(order_s, str) and order_s.strip():
        steps = [s.strip() for s in _split(order_s) if s.strip()]
    else:
        steps = list(_SIMP_STEPS)
    unknown = [s for s in steps if s not in _SIMP_OPS]
    if unknown:
        return out.finish(ok=False, error="未知步骤: %s（可用: %s）"
                          % (", ".join(unknown), " / ".join(sorted(_SIMP_OPS))))
    try:
        n_probe = int(opt.get("probe", 3))
    except Exception:
        n_probe = 3
    do_check = not bool(opt.get("no-check"))

    cur, cur_ops = orig, sp.count_ops(orig)
    lines = ["原式: $%s$   ops=%d" % (sp.latex(orig), cur_ops)]
    trace, applied, warn = [], [], []

    for name in steps:
        try:
            cand = _SIMP_OPS[name](cur)
        except Exception as e:
            lines.append("  %-18s 跳过（%s）" % (name, type(e).__name__))
            trace.append({"step": name, "accepted": False, "reason": "exception",
                          "error": type(e).__name__})
            continue
        if cand == cur:
            lines.append("  %-18s 无变化" % name)
            trace.append({"step": name, "accepted": False, "reason": "unchanged"})
            continue
        cand_ops = sp.count_ops(cand)
        verdict, reason = "✗ 回退", None
        ok_num = None
        if do_check:
            ok_num, used, worst = _same_on_samples(cur, cand, n=n_probe)
            if ok_num is False:
                verdict, reason = "✗ 回退", "数值不符"
                warn.append("%s 改变了表达式的值（最大相对偏差 %.1e），已回退" % (name, worst))
                lines.append("  %-18s ops %d → %d   %s（数值不符 %.1e）  %s"
                             % (name, cur_ops, cand_ops, verdict, worst, _brief(cand)))
                trace.append({"step": name, "accepted": False, "reason": "numeric",
                              "rel": worst, "candidate": str(cand)})
                continue
        # 主判据 ops 严格变小；ops 持平时用字符数做次级判据（sin(x)*cos(x) 与
        # sin(2x)/2 的 ops 都是 3，后者更短也更好读，不该被判成「变差」）。
        cur_len, cand_len = len(str(cur)), len(str(cand))
        better = cand_ops < cur_ops or (cand_ops == cur_ops and cand_len < cur_len)
        if not better:
            reason = "not_simpler"
            why = "ops 未变小" if cand_ops > cur_ops else "ops 持平且未变短"
            extra = "，数值一致" if ok_num else ""
            lines.append("  %-18s ops %d → %d   %s（%s%s）  %s"
                         % (name, cur_ops, cand_ops, verdict, why, extra, _brief(cand)))
            trace.append({"step": name, "accepted": False, "reason": reason,
                          "ops_before": cur_ops, "ops_after": cand_ops,
                          "candidate": str(cand)})
            continue
        tag = "✓ 采纳" + ("（已数值抽检）" if ok_num else ("（未能数值抽检）" if do_check else ""))
        note2 = "" if cand_ops < cur_ops else "，字符数 %d → %d" % (cur_len, cand_len)
        lines.append("  %-18s ops %d → %d   %s%s  %s"
                     % (name, cur_ops, cand_ops, tag, note2, _brief(cand)))
        trace.append({"step": name, "accepted": True, "ops_before": cur_ops,
                      "ops_after": cand_ops, "result": str(cand)})
        cur, cur_ops = cand, cand_ops
        applied.append(name)

    if not applied:
        lines.append("没有步骤能改进：原式已按 count_ops 最小。换靶向工具再试——"
                     "三角试 trigsimp --method groebner / fu，带假设的试 refine，"
                     "或 --order \"simplify,factor\" 换流水线")
    if "cancel" in applied:
        hs = _holes(orig, cur)
        if hs:
            vs = sorted(orig.free_symbols, key=str)
            vname = vs[0] if vs else "x"
            warn.append("cancel 填掉了可去奇点 %s：原式在该点无定义，化简后有值，"
                        "两者定义域不同，跨奇点使用前请自行确认"
                        % ", ".join("%s=%s" % (vname, h) for h in hs))
    if warn:
        lines.append("")
        for w in warn:
            lines.append("⚠️ " + w)

    if out.as_json:
        return out.finish(cur, note="\n".join(lines), extra={
            "steps": trace, "applied": applied,
            "ops_before": sp.count_ops(orig), "ops_after": cur_ops,
        })
    print("\n".join(lines))
    print("结果: %s" % cur)
    print("LaTeX: $%s$" % sp.latex(cur))
    _print_timing(out)
    return 0


def c_gcd(out, pos, opt):
    a, b = _parse(pos[0]), _parse(pos[1])
    return _emit(out, sp.gcd(a, b))


def c_lcm(out, pos, opt):
    return _emit(out, sp.lcm(_parse(pos[0]), _parse(pos[1])))


def c_resultant(out, pos, opt):
    var = _sym(pos[2]) if len(pos) > 2 else _free_var(pos[0], pos[1])
    return _emit(out, sp.resultant(_parse(pos[0]), _parse(pos[1]), var))


def c_discriminant(out, pos, opt):
    var = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    return _emit(out, sp.discriminant(_parse(pos[0]), var))


def _free_var(*exprs):
    syms = set()
    for e in exprs:
        syms |= set(_parse(e).free_symbols)
    if len(syms) != 1:
        raise RuntimeError(f"无法自动判定变量（候选: {sorted(map(str, syms))}），请显式给一个")
    return syms.pop()


def c_groebner(out, pos, opt):
    polys = [_parse(p) for p in _split(pos[0])]
    vs = _vars(pos[1])
    order = _opt_str(opt, "order", "lex")
    G = sp.groebner(polys, *vs, order=order)
    return _emit(out, G)


def c_roots(out, pos, opt):
    poly = _parse(pos[0])
    var = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    return _emit(out, sp.roots(poly, var))


def c_nroots(out, pos, opt):
    poly = _parse(pos[0])
    n = _opt_int(opt, "n", 15)
    return _emit(out, sp.nroots(poly, n=n, maxsteps=200))


def c_minpoly(out, pos, opt):
    var = _sym(pos[1]) if len(pos) > 1 else sp.Symbol("x")
    return _emit(out, sp.minimal_polynomial(_parse(pos[0]), var))


def c_degree(out, pos, opt):
    poly = _parse(pos[0])
    var = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    p = sp.Poly(poly, var)
    return _emit(out, f"degree={p.degree()}  lc={p.LC()}  coeffs={p.all_coeffs()}")


# ================================================================ 微积分（新增）
def c_laplace(out, pos, opt):
    from sympy.integrals.transforms import laplace_transform
    expr = _parse(pos[0])
    t = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    s = sp.Symbol("s")
    return _emit(out, laplace_transform(expr, t, s, noconds=True))


def c_ilaplace(out, pos, opt):
    from sympy.integrals.transforms import inverse_laplace_transform
    expr = _parse(pos[0])
    s = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    t = sp.Symbol("t", positive=True)
    return _emit(out, inverse_laplace_transform(expr, s, t).rewrite(sp.Heaviside))


def c_fourier_transform(out, pos, opt):
    from sympy.integrals.transforms import fourier_transform
    expr = _parse(pos[0])
    x = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    k = sp.Symbol("k")
    return _emit(out, fourier_transform(expr, x, k))


# ================================================================ 留数定理（围道积分）
def _cplx(p):
    """复数点 -> python complex；不可数值化返回 None。"""
    try:
        return complex(sp.N(p, 20))
    except Exception:
        return None


def _dedup_poles(cands):
    """按数值距离去重（1e-12 相对），保留先出现的符号形式。"""
    kept = []
    for p, v in cands:
        if all(abs(v - w) > 1e-12 * max(1.0, abs(v)) for _, w in kept):
            kept.append((p, v))
    return kept


def _num_residues_sum(f, var, pts):
    """逐极点小圆围道求数值留数并求和。

    小圆半径取到最近邻极点距离的 0.3 倍，保证圈内只有一个奇点；圆上被积函数光滑，
    mpmath 不会像大围道那样因振荡而失去精度。每点自带 r / (r/2) 双半径自检。
    """
    import mpmath as mp
    try:
        fa = sp.lambdify(var, f, "mpmath")
    except Exception as e:
        return None, "lambdify 失败: %s" % e
    ii = mp.mpc(0, 1)
    tot = mp.mpc(0, 0)
    for pc in pts:
        others = [abs(pc - q) for q in pts if abs(pc - q) > 1e-9]
        d = min(others) if others else max(abs(pc), 1.0)
        r = 0.3 * min(d, max(abs(pc), 1.0))

        def ring(rr, pc=pc):
            def g(t):
                z = mp.mpc(pc.real, pc.imag) + rr * mp.exp(ii * t)
                return fa(z) * ii * rr * mp.exp(ii * t)
            return mp.quad(g, [0, 2 * mp.pi]) / (2 * ii * mp.pi)

        try:
            v1, v2 = ring(r), ring(r / 2)
        except Exception as e:
            return None, "极点 %s 数值围道失败: %.120s" % (pc, e)
        if abs(v1 - v2) > 1e-6 * max(1.0, abs(v1)):
            return None, "极点 %.4g 处双半径不一致（%.3g / %.3g）" % (abs(pc), abs(v1), abs(v2))
        tot += v1
    return complex(tot), None


def _close(a, b, tol=1e-8):
    """相对一致判定：返回 (是否一致, 相对偏差)。任一方含自由符号时先试符号等价，
    不可数值化则返回 (None, None)（由 _verdict 显示为「无法比较」，不冒充 FAIL）。"""
    try:
        if getattr(a, "free_symbols", None) or getattr(b, "free_symbols", None):
            if sp.simplify(a - b) == 0:
                return True, 0.0
    except Exception:
        pass
    try:
        na, nb = complex(sp.N(a, 20)), complex(sp.N(b, 20))
        d = abs(na - nb)
        scale = max(abs(na), abs(nb), 1e-12)
        return d <= tol * scale + 1e-13, d / scale
    except Exception:
        return None, None


def _verdict(ok, rel):
    """把三态判定转成可读文本（ok=None 表示无法比较，绝不冒充 FAIL）。"""
    if ok is None:
        return "无法比较（含自由符号），跳过"
    return "PASS" if ok else "FAIL（相对偏差 %.1e）" % rel


def c_contour(out, pos, opt):
    """contour EXPR VAR --domain upper|lower|unit|all [--trig] [--no-check]

    留数定理算围道积分：枚举极点 -> 按围道筛选 -> 2πi·ΣRes -> 双通道对账。
    --trig 先做 z=e^{iθ} 代换，把 ∫₀^{2π} F(θ)dθ 变成 |z|=1 上的围道积分。
    """
    if len(pos) < 2:
        raise ValueError(
            "用法: contour EXPR VAR --domain upper|lower|unit|all [--trig] [--no-check]")
    f0 = _parse(pos[0])
    var0 = _sym(pos[1])
    domain = _opt_str(opt, "domain", "upper").lower()
    if domain not in ("upper", "lower", "unit", "all"):
        raise ValueError("--domain 只能是 upper / lower / unit / all")
    do_trig = bool(opt.get("trig"))
    do_check = not bool(opt.get("no-check"))
    lines = []
    warn = []

    f, var = f0, var0
    target = None
    if do_trig:
        z = sp.Symbol("z")
        g = sp.expand_trig(f0)
        g = g.subs({sp.cos(var0): (z + 1 / z) / 2,
                    sp.sin(var0): (z - 1 / z) / (2 * sp.I)})
        f = sp.simplify(g / (sp.I * z))
        var = z
        if domain in ("upper", "all"):
            domain = "unit"
        target = (f0, var0, sp.S.Zero, 2 * sp.pi)
        lines.append("三角代换 z=e^{iθ}: ∫₀^{2π}F(θ)dθ = ∮_{|z|=1} F·dz/(iz)")
        lines.append("  → 被积函数 $%s$" % sp.latex(f))
    elif domain in ("upper", "lower"):
        target = (f0, var0, -sp.oo, sp.oo)

    # ---- 极点：分母的根（含分子可去奇点，由 Res=0 自证）
    fr = sp.cancel(sp.together(f))
    num, den = fr.as_numer_denom()
    periodic = {sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc,
                sp.sinh, sp.cosh, sp.tanh, sp.coth}
    if den.has(*periodic):
        warn.append("分母含周期函数 %s：极点为无穷族，枚举只覆盖解出的有限个"
                    % sorted({fn.__name__ for fn in periodic if den.has(fn)}))
    rts = []
    try:
        rts = sp.solve(sp.Eq(den, 0), var)
    except Exception as e:
        warn.append("极点求解失败（%s）" % e)
    cands = [(sp.simplify(p), _cplx(p)) for p in rts]
    n_sym = sum(1 for _, v in cands if v is None)
    if n_sym:
        warn.append(f"跳过 {n_sym} 个含符号参数的极点（无法数值判定围道内外）")
    poles = _dedup_poles([(p, v) for p, v in cands if v is not None])
    if not poles:
        return out.finish(ok=False, error="未能解出极点（分母可能含超越/复合结构）；"
                                         "本质奇点/支点请用 residue 逐点求")

    def inside(v):
        if domain == "upper":
            return v.imag > 1e-12
        if domain == "lower":
            return v.imag < -1e-12
        if domain == "unit":
            return abs(v) < 1 - 1e-12
        return True

    rows, total = [], S.Zero
    for p, v in poles:
        tag = []
        try:
            r = sp.simplify(sp.residue(f, var, p))
        except Exception:
            r = None
            tag.append("求留数失败")
        if r is not None and r == 0:
            try:
                if sp.limit(f, var, p).is_finite:
                    tag.append("可去奇点")
            except Exception:
                pass
        inn = inside(v)
        if r is not None and inn:
            total += r
        rows.append((p, v, r, inn, tag))

    # ---- 输出极点表
    lines.append("极点（共 %d 个）:" % len(poles))
    for p, v, r, inn, tag in rows:
        rs = "—" if r is None else "$%s$" % sp.latex(r)
        extra = ("，" + "，".join(tag)) if tag else ""
        lines.append("  %s = $%s$  Res = %s  [%s%s]"
                     % (var.name, sp.latex(p), rs, "围道内" if inn else "外", extra))

    total = sp.simplify(total)
    coeff = 2 * sp.pi * sp.I * (-1 if domain == "lower" else 1)
    value = sp.simplify(coeff * total)
    lines.append("Σ_{围道内} Res = $%s$" % sp.latex(total))
    lines.append("留数定理: ∮ = %s·ΣRes = $%s$"
                 % ("-2πi" if domain == "lower" else "2πi", sp.latex(value)))
    if domain == "all":
        warn.append("--domain all 的 2πi·ΣRes = -Res_∞，一般不是任何实积分，仅供核对用")
    on_axis = []
    if domain in ("upper", "lower"):
        on_axis = [p for p, v, _, _, _ in rows if abs(v.imag) <= 1e-12]
        if on_axis:
            warn.append("实轴上有极点 %s：半圆围道须缩进（或取主值），"
                        "2πi·ΣRes 不等于原积分" % ", ".join(str(p) for p in on_axis))
    # cos/sin + 未声明符号的参数：半圆闭合不合法（cos(az) 一侧指数增长）
    if domain in ("upper", "lower") and f.has(sp.cos, sp.sin):
        free = [s for s in f.free_symbols if s != var]
        undeclared = [s for s in free if not s.is_positive]
        if undeclared:
            warn.append("被积函数含 cos/sin 且参数 %s 未给正性假设：沿半圆闭合时 "
                        "cos(a·z) 在 Im z→±∞ 一侧按 e^{|a|R} 指数增长，Jordan 引理不成立，"
                        "结果（如 π·cosh(a)）通常只对 a=0 成立。请改写为 exp(I*a*x) 并加 "
                        "--sym \"%s:positive\"" % (", ".join(map(str, undeclared)),
                                                   undeclared[0]))

    # ---- 对账 1：真实积分的符号封闭形式
    if do_check and target is not None:
        te, tv, lo, hi = target
        try:
            sym_int = sp.integrate(te, (tv, lo, hi))
        except Exception as e:
            sym_int, lines = None, lines + [".. 符号积分对账失败（%s）" % type(e).__name__]
        if sym_int is not None:
            if sym_int.has(sp.Integral):
                lines.append(".. 符号积分对账: 原积分无封闭形式，跳过")
            else:
                sym_int = sp.simplify(sym_int)
                ok, rel = _close(sym_int, value)
                lines.append("对账① 直接符号积分 = $%s$ → %s"
                             % (sp.latex(sym_int), _verdict(ok, rel)))
                if ok is False:
                    warn.append("与直接符号积分不一致，优先信任直接积分并检查围道/极点筛选")

    # ---- 对账 2：围道内每个极点逐一做小圆数值围道，与符号留数比对
    if do_check and domain != "all":
        pts_in = [v for _, v, r, inn, _ in rows if inn and r is not None]
        if pts_in:
            num_sum, err = _num_residues_sum(f, var, pts_in)
            if num_sum is None:
                lines.append(".. 数值留数对账跳过: %s" % err)
                warn.append("留数未经数值验证（%s），符号结果请自查" % err)
            else:
                ok, rel = _close(total, num_sum)
                lines.append("对账② 围道内 %d 点小圆数值留数 Σ = $%s$ → %s"
                             % (len(pts_in), sp.latex(sp.N(num_sum, 12)),
                                _verdict(ok, rel)))

    # ---- 对账 3：全平面留数 + Res_∞ = 0，检查极点是否漏枚举
    if do_check:
        r_inf = None
        try:
            r_inf = _res_at_oo(f, var)
        except Exception:
            r_inf = None
        if r_inf is None:
            lines.append(".. 对账③ 跳过：f 在 ∞ 的留数算不出（本质奇点），极点完整性未验证")
        else:
            s_all = S.Zero
            for _, _, r, _, _ in rows:
                if r is not None:
                    s_all += r
            ok, rel = _close(s_all + r_inf, 0)
            lines.append("对账③ Σ_all Res + Res_∞ = $%s$ → %s（极点枚举%s）"
                         % (sp.latex(sp.simplify(s_all + r_inf)), _verdict(ok, rel),
                            "完整" if ok else ("可能有遗漏" if ok is False else "未验证")))

    if warn:
        lines.append("")
        for w in warn:
            lines.append("⚠️ " + w)

    if out.as_json:
        return out.finish(value, note="\n".join(lines), extra={
            "domain": domain,
            "poles": [str(p) for p, _, _, _, _ in rows],
            "residues": [None if r is None else str(r) for _, _, r, _, _ in rows],
            "usable": not bool(on_axis),
        })
    print("\n".join(lines))
    if on_axis:
        print("结果: %s  ← 不可用：实轴有极点，须缩进绕行后再取极限" % value)
    else:
        print("结果: %s" % value)
    print("LaTeX: $%s$" % sp.latex(value))
    _print_timing(out)
    return 0


# ================================================================ 求解（新增）
def c_solveset(out, pos, opt):
    eq = _parse(pos[0])
    var = _sym(pos[1])
    dom = {"reals": S.Reals, "complex": S.Complexes, "integers": S.Integers}.get(
        _opt_str(opt, "domain", "complex").lower(), S.Complexes)
    if isinstance(eq, sp.Eq):
        eq = eq.lhs - eq.rhs
    return _emit(out, sp.solveset(eq, var, domain=dom))


def c_linsolve(out, pos, opt):
    eqs = [_parse(p) for p in _split(pos[0])]
    eqs = [e.lhs - e.rhs if isinstance(e, sp.Eq) else e for e in eqs]
    return _emit(out, sp.linsolve(eqs, *_vars(pos[1])))


def c_nonlinsolve(out, pos, opt):
    eqs = [_parse(p) for p in _split(pos[0])]
    eqs = [e.lhs - e.rhs if isinstance(e, sp.Eq) else e for e in eqs]
    return _emit(out, sp.nonlinsolve(eqs, *_vars(pos[1])))


def c_rsolve(out, pos, opt):
    eq = _parse(pos[0])
    name = pos[1].strip()
    if "(" in name:
        fn = _parse(name)
    else:
        n = sp.Symbol("n")
        free = sorted(eq.free_symbols, key=str)
        if free and n not in eq.free_symbols:
            n = free[0]
        fn = sp.Function(name)(n)
    return _emit(out, sp.rsolve(eq, fn))


def c_diophantine(out, pos, opt):
    eq = _parse(pos[0])
    if isinstance(eq, sp.Eq):
        eq = eq.lhs - eq.rhs
    vs = _vars(pos[1]) if len(pos) > 1 else None
    return _emit(out, sp.diophantine(eq) if not vs else sp.diophantine(eq, *vs))


def c_ineq(out, pos, opt):
    expr = _parse(pos[0])
    var = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    return _emit(out, sp.solve_univariate_inequality(expr, var))


def c_nsolve(out, pos, opt):
    eq = _parse(pos[0])
    var = _sym(pos[1])
    x0 = _opt_float(opt, "x0", 1.0)
    if isinstance(eq, sp.Eq):
        eq = eq.lhs - eq.rhs
    return _emit(out, sp.nsolve(eq, var, x0))


# ================================================================ 线性代数
def c_linalg(out, pos, opt):
    op = pos[0].lower()
    M = _matrix(pos[1])
    if op == "solve":
        b = _matrix(pos[2]) if len(pos) > 2 else None
        return _emit(out, M.solve(b))
    if op == "det":
        return _emit(out, M.det())
    if op == "inv":
        return _emit(out, M.inv())
    if op == "rank":
        return _emit(out, M.rank())
    if op == "rref":
        return _emit(out, M.rref())
    if op == "trace":
        return _emit(out, M.trace())
    if op == "transpose":
        return _emit(out, M.T)
    if op == "nullspace":
        return _emit(out, M.nullspace())
    if op == "columnspace":
        return _emit(out, M.columnspace())
    if op == "rowspace":
        return _emit(out, M.rowspace())
    if op == "charpoly":
        return _emit(out, M.charpoly().as_expr())
    if op in ("eigen", "eigenvals"):
        return _emit(out, M.eigenvals())
    if op in ("eigenvects",):
        return _emit(out, M.eigenvects())
    if op == "jordan":
        P, J = M.jordan_form()
        return _emit(out, f"P={P}\nJ={J}")
    if op == "qr":
        Q, R = M.QRdecomposition()
        return _emit(out, f"Q={Q}\nR={R}")
    if op == "cholesky":
        return _emit(out, M.cholesky())
    if op == "svd":
        return _emit(out, M.singular_values())
    if op == "pinv":
        return _emit(out, M.pinv())
    if op == "expm":
        return _emit(out, M.exp())
    if op == "norm":
        return _emit(out, M.norm())
    if op in ("cond", "condition_number"):
        return _emit(out, M.condition_number())
    if op == "pow":
        return _emit(out, M ** int(pos[2]))
    if op == "diagonalize":
        P, D = M.diagonalize()
        return _emit(out, f"P={P}\nD={D}")
    if op == "lstsq":
        return _emit(out, M.solve_least_squares(_matrix(pos[2])))
    if op == "hstack":
        return _emit(out, M.row_join(_matrix(pos[2])))
    if op == "vstack":
        return _emit(out, M.col_join(_matrix(pos[2])))
    if op == "conjugate":
        return _emit(out, M.conjugate())
    if op == "nullity":
        return _emit(out, len(M.nullspace()))
    if op == "gramschmidt":
        vecs = [sp.Matrix(r) for r in M.tolist()]
        return _emit(out, sp.Matrix.orthogonalize(*vecs, normalize=bool(opt.get("normalize"))))
    if op == "adjugate":
        return _emit(out, M.adjugate())
    return out.finish(ok=False, error=f"未知 linalg 操作: {op}")


# ================================================================ 数论
def c_nt(out, pos, opt):
    op = pos[0].lower()
    if op == "factorint":
        return _emit(out, sp.factorint(int(_parse(pos[1]))))
    if op == "isprime":
        return _emit(out, sp.isprime(int(_parse(pos[1]))))
    if op == "primes":
        return _emit(out, list(sp.primerange(int(pos[1]), int(pos[2]))))
    if op == "totient":
        return _emit(out, sp.totient(int(pos[1])))
    if op == "divisors":
        return _emit(out, sp.divisors(int(pos[1])))
    if op == "nextprime":
        return _emit(out, sp.nextprime(int(pos[1])))
    if op == "primepi":
        return _emit(out, sp.primepi(int(pos[1])))
    if op == "crt":
        r = [int(v) for v in _split(pos[1])]
        m = [int(v) for v in _split(pos[2])]
        from sympy.ntheory.modular import crt
        return _emit(out, crt(m, r))
    if op == "cf":
        from sympy.ntheory.continued_fraction import continued_fraction
        return _emit(out, continued_fraction(_parse(pos[1])))
    if op == "binomial":
        return _emit(out, sp.binomial(int(pos[1]), int(pos[2])))
    if op == "partitions":
        from sympy.functions.combinatorial.numbers import partition
        return _emit(out, partition(int(pos[1])))
    return out.finish(ok=False, error=f"未知数论操作: {op}")


# ================================================================ 统计
_DISTS = {
    "normal": lambda a: sp.stats.Normal("X", safe_sympify(a[0]), safe_sympify(a[1])),
    "uniform": lambda a: sp.stats.Uniform("X", safe_sympify(a[0]), safe_sympify(a[1])),
    "exp": lambda a: sp.stats.Exponential("X", safe_sympify(a[0])),
    "poisson": lambda a: sp.stats.Poisson("X", safe_sympify(a[0])),
    "binomial": lambda a: sp.stats.Binomial("X", int(a[0]), safe_sympify(a[1])),
    "geom": lambda a: sp.stats.Geometric("X", safe_sympify(a[0])),
    "gamma": lambda a: sp.stats.Gamma("X", safe_sympify(a[0]), safe_sympify(a[1])),
    "chi2": lambda a: sp.stats.ChiSquared("X", safe_sympify(a[0])),
    "t": lambda a: sp.stats.StudentT("X", safe_sympify(a[0])),
    "beta": lambda a: sp.stats.Beta("X", safe_sympify(a[0]), safe_sympify(a[1])),
    "f": lambda a: sp.stats.FDistribution("X", safe_sympify(a[0]), safe_sympify(a[1])),
    "lognormal": lambda a: sp.stats.LogNormal("X", safe_sympify(a[0]), safe_sympify(a[1])),
}


def c_stats(out, pos, opt):
    from sympy.stats import density, cdf as scdf, quantile, sample
    if len(pos) < 2:
        raise ValueError("用法: stats <pdf|cdf|quantile|sample> DIST PARAMS... [X]")
    op = pos[0].lower()
    name = pos[1].lower()
    if name not in _DISTS:
        return out.finish(ok=False, error=f"未知分布: {name}（可用: {', '.join(_DISTS)}）")
    two_param = ("normal", "uniform", "binomial", "gamma", "beta", "f", "lognormal")
    n_params = 2 if name in two_param else 1
    need = 2 + n_params if op == "sample" else 3 + n_params
    if len(pos) < need:
        raise ValueError(f"stats {op} {name} 需要至少 {need} 个参数，收到 {len(pos)} 个")
    if name == "binomial":
        args = [pos[2], _parse(pos[3])]
    else:
        args = [_parse(p) for p in pos[2:2 + n_params]]
    X = _DISTS[name](args)
    if op == "pdf":
        x = _parse(pos[2 + n_params])
        return _emit(out, density(X)(x))
    if op == "cdf":
        return _emit(out, scdf(X)(_parse(pos[2 + n_params])))
    if op == "quantile":
        return _emit(out, quantile(X)(_parse(pos[2 + n_params])))
    if op == "sample":
        n = _opt_int(opt, "n", 5)
        seed = _opt_int(opt, "seed", 0)
        vals = sample(X, size=n, seed=seed)
        return _emit(out, [round(float(v), 6) for v in vals])
    return out.finish(ok=False, error=f"未知统计操作: {op}")




# ================================================================ 逻辑
def c_logic(out, pos, opt):
    from sympy.logic.boolalg import simplify_logic, to_dnf, to_cnf
    from sympy.logic.inference import satisfiable
    op = pos[0].lower()
    e = safe_sympify(pos[1], locals={v: sp.Symbol(v) for v in _split(_opt_str(opt, "syms", "p,q,r"))})
    if op == "sat":
        return _emit(out, satisfiable(e))
    if op == "simplify":
        return _emit(out, simplify_logic(e))
    if op == "dnf":
        return _emit(out, to_dnf(e, force=True))
    if op == "cnf":
        return _emit(out, to_cnf(e, force=True))
    return out.finish(ok=False, error=f"未知逻辑操作: {op}")


# ================================================================ 输出 / 代码
def c_codegen(out, pos, opt):
    expr = _parse(pos[0])
    lang = _opt_str(opt, "lang", "c").lower()
    from sympy.printing.codeprinter import ccode, fcode, rust_code
    from sympy.printing.julia import julia_code
    from sympy.printing.octave import octave_code
    printer = {"c": ccode, "fortran": fcode, "rust": rust_code,
               "julia": julia_code, "octave": octave_code}.get(lang)
    if printer is None:
        return out.finish(ok=False, error=f"不支持的语言: {lang}（c/fortran/rust/julia/octave）")
    return _emit(out, printer(expr, assign_to=_opt_str(opt, "name", "f_result")))


def c_to_numpy(out, pos, opt):
    expr = _parse(pos[0])
    vs = _vars(pos[1]) if len(pos) > 1 else sorted(expr.free_symbols, key=str)
    arg = ", ".join(map(str, vs))
    code = (f"import numpy as np\nfrom sympy import symbols, lambdify\n"
            f"{arg} = symbols('{ ' '.join(map(str, vs)) }')\n"
            f"f = lambdify(({arg},), {expr!r}, 'numpy')")
    return _emit(out, code)


# ================================================================ 补充：几何 / 置换 / 数值 / 绘图
def c_geo(out, pos, opt):
    from sympy.geometry import (Point, Point3D, Line, Segment, Circle, Ellipse,
                                Polygon, Triangle, Plane, intersection)
    ns = dict(Point=Point, Point3D=Point3D, Line=Line, Segment=Segment, Circle=Circle,
              Ellipse=Ellipse, Polygon=Polygon, Triangle=Triangle, Plane=Plane)
    op = pos[0].lower()
    objs = [safe_sympify(p, locals=ns) for p in pos[1:]]
    if op == "distance":
        return _emit(out, objs[0].distance(objs[1]))
    if op == "intersection":
        return _emit(out, intersection(*objs))
    if op == "area":
        return _emit(out, objs[0].area)
    if op == "equation":
        return _emit(out, objs[0].equation())
    if op == "contains":
        return _emit(out, objs[0].contains(objs[1]))
    if op == "centroid":
        return _emit(out, objs[0].centroid)
    return out.finish(ok=False, error=f"未知几何操作: {op}（distance/intersection/area/equation/contains/centroid）")


def c_perm(out, pos, opt):
    from sympy.combinatorics import Permutation, PermutationGroup
    op = pos[0].lower()
    if op == "group":
        gens = [Permutation(safe_sympify(g)) for g in _split(pos[1])]
        G = PermutationGroup(gens)
        return _emit(out, f"order={G.order()}  is_abelian={G.is_abelian}  is_cyclic={G.is_cyclic}")
    pm = Permutation(safe_sympify(pos[1]))
    if op == "order":
        return _emit(out, pm.order())
    if op == "sign":
        return _emit(out, pm.signature())
    if op == "cycles":
        return _emit(out, pm.cyclic_form)
    if op == "inverse":
        return _emit(out, pm ** -1)
    if op == "array":
        return _emit(out, pm.array_form)
    if op == "power":
        return _emit(out, pm ** int(pos[2]))
    return out.finish(ok=False, error=f"未知置换操作: {op}（order/sign/cycles/inverse/array/power/group）")


def c_neval(out, pos, opt):
    """数值求值：表达式 + 'x=1,y=2'，走 lambdify/numpy。"""
    expr = _parse(pos[0])
    subs = {}
    for kv in (_split(pos[1]) if len(pos) > 1 else []):
        k, v = kv.split("=", 1)
        subs[_sym(k.strip())] = float(sp.N(_parse(v)))
    f = sp.lambdify(tuple(subs), expr, "numpy")
    val = f(*subs.values())
    return _emit(out, val)


def c_plot(out, pos, opt):
    """画图并存 PNG：plot EXPR 'x:-5:5' [--out out.png]"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return out.finish(ok=False, error="plot 需要可选依赖 matplotlib（pip install matplotlib）")
    import numpy as np

    expr = _parse(pos[0])
    default_var = sorted(expr.free_symbols, key=str)[0] if expr.free_symbols else sp.Symbol("x")
    spec = pos[1] if len(pos) > 1 else f"{default_var}:-5:5"
    var_s, lo_s, hi_s = spec.split(":")
    var = _sym(var_s)
    f = sp.lambdify(var, expr, "numpy")
    xs = np.linspace(float(_parse(lo_s)), float(_parse(hi_s)), _opt_int(opt, "points", 800))
    ys = f(xs)
    if np.ndim(ys) == 0:
        ys = np.full_like(xs, float(np.real_if_close(ys)), dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    ax.plot(xs, ys, lw=1.6)
    ax.axhline(0, lw=0.6, color="0.6")
    ax.axvline(0, lw=0.6, color="0.6")
    ax.set_xlabel(str(var))
    ax.set_title(str(expr)[:80])
    ax.grid(alpha=0.25, lw=0.5)
    path = _opt_str(opt, "out", "mathkit_plot.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return _emit(out, f"saved: {path}")


def c_pretty(out, pos, opt):
    return _emit(out, "\n" + sp.pretty(_parse(pos[0])))


