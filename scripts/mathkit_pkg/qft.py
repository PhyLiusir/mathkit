# -*- coding: utf-8 -*-
"""QFT 单圈计算、维数正规化与重整化模块。

提供两层能力：
1. 纯 SymPy（零外部许可证依赖，CI 全覆盖）：
   - master  : d 维单圈主积分 ∫ d^d l/(2π)^d (l^2)^a/(l^2 - Δ)^b + ε 洛朗展开
   - feynman : 费曼参数化与动量配方（含恒等式自动回代对账）
   - pv      : Passarino–Veltman 标量基函数 A0 / B0（明确给出归一化约定）
   - renorm  : MS / MSbar 抵消项提取与有限部分无极点自检
   - rge     : 求解 μ dg/dμ = β(g) 并自动回代验解
2. Wolfram + FeynCalc / FeynArts / Package-X 桥接（纯 ASCII .wls，内置 6 条 HEP 静默红线）：
   - fc-dirac : FeynCalc 任意维 D Dirac 化简 / 求迹（FCContract）
   - fc-uv    : TID + PaXEvaluateUVIRSplit 精确 UV/IR 极点分离（SeriesCoefficient）
   - fc-tree  : FeynArts + FeynCalc 树图 |M|^2（Dimension->4、非零参考矢量、SUNSimplify 超时）
"""

from __future__ import annotations

import sympy as sp
from sympy import S

from ._state import STATE, _parse, _print_timing, _split, _sym
from .wolfram_bridge import (
    JSON_BEGIN,
    JSON_END,
    _assert_ascii_wls,
    emit_wls,
    load_wl_result,
    run_wls_direct,
)

# ------------------------------------------------------------------ 辅助：MSbar 展开
def _laurent_in_eps(expr, eps, max_ord=0):
    """在 eps=0 处做洛朗展开至 O(eps^max_ord)，返回 (series_no_order, poles_dict)。"""
    ser = sp.series(expr, eps, 0, max_ord + 1).removeO()
    ser = sp.expand(ser)
    poles = {}
    for k in (-2, -1):
        c = sp.simplify(ser.coeff(eps, k))
        if c != 0:
            poles[k] = c
    return ser, poles


def _msbar_rewrite(ser, eps):
    """将 1/eps 提取为 Delta_eps = 1/eps - gamma_E + log(4*pi) 的规范形式。"""
    delta_sym = sp.Symbol("Delta_eps")
    p1 = sp.simplify(ser.coeff(eps, -1))
    p2 = sp.simplify(ser.coeff(eps, -2))
    delta_def = 1 / eps - sp.EulerGamma + sp.log(4 * sp.pi)
    finite_msbar = sp.simplify(ser - p2 / eps**2 - p1 * delta_def)
    canon = p2 / eps**2 + p1 * delta_sym + finite_msbar
    return delta_sym, p1, p2, finite_msbar, canon


def _emit_or_json(out, payload, lines):
    if out.as_json:
        res = payload.get("result", "")
        return out.finish(res, ok=payload.get("ok", True), note=payload.get("note"), extra=payload)
    print("\n".join(lines))
    _print_timing(out)
    return 0 if payload.get("ok", True) else 1


# ------------------------------------------------------------------ 1. qft master
def _qft_master(out, pos, opt):
    """qft master A B [--delta D] [--dim "4-2*eps"] [--mu mu] [--euclid] [--expand]"""
    if len(pos) < 2:
        raise ValueError('用法: qft master A B [--delta Delta] [--dim "4-2*eps"] [--mu mu] [--euclid] [--expand]')
    a = _parse(pos[0])
    b = _parse(pos[1])
    delta = _parse(str(opt.get("delta", "Delta"))) if opt.get("delta") is not True else sp.Symbol("Delta", positive=True)
    if delta == sp.Symbol("Delta"):
        delta = sp.Symbol("Delta", positive=True)
    mu = _parse(str(opt.get("mu", "mu"))) if opt.get("mu") is not True else sp.Symbol("mu", positive=True)
    if mu == sp.Symbol("mu"):
        mu = sp.Symbol("mu", positive=True)
    euclid = bool(opt.get("euclid"))
    do_expand = bool(opt.get("expand"))
    dim_str = str(opt.get("dim", "4-2*eps")) if opt.get("dim") is not True else "4-2*eps"
    d = _parse(dim_str)
    eps = _sym("eps")
    if eps not in d.free_symbols and do_expand:
        # 尝试从 d 的自由符号中找 epsilon
        fs = sorted(d.free_symbols, key=str)
        eps = fs[0] if fs else eps

    pref = S.One if euclid else sp.I * (S(-1) ** (a - b))
    exact = (
        pref
        / (4 * sp.pi) ** (d / 2)
        * sp.gamma(a + d / 2)
        * sp.gamma(b - a - d / 2)
        / (sp.gamma(d / 2) * sp.gamma(b))
        * delta ** (a - b + d / 2)
    )
    # 规范化乘上 (mu^2)^((4-d)/2)
    with_mu = exact * (mu**2) ** ((4 - d) / 2)

    lines = [
        f"单圈主积分 ({'Euclidean' if euclid else 'Minkowski'}): "
        f"∫ d^d l/(2π)^d (l^2)^({a}) / (l^2 {'+' if euclid else '-'} Δ)^({b})",
        f"维数: d = {d}",
        f"闭式: {sp.simplify(exact)}",
    ]
    payload = {
        "ok": True,
        "result": str(sp.simplify(exact)),
        "exact": str(sp.simplify(exact)),
        "euclid": euclid,
        "dim": str(d),
    }

    if do_expand:
        ser, poles = _laurent_in_eps(with_mu, eps, max_ord=0)
        # 在标量系数 1/(16*pi^2) 外单独展示 MSbar 组合
        common_pref = (S.One if euclid else sp.I * (S(-1) ** (a - b))) / (16 * sp.pi**2)
        stripped = sp.expand(ser / common_pref)
        _, p1, p2, fin_msbar, canon = _msbar_rewrite(stripped, eps)
        free_ok = not fin_msbar.has(1 / eps) and sp.simplify(fin_msbar.coeff(eps, -1)) == 0
        lines += [
            f"乘标度因子 (mu^2)^((4-d)/2) 后在 {eps} -> 0 展开:",
            f"  公共前置因子: {common_pref}",
            f"  完整展开: {common_pref} * ({stripped})",
            f"  UV 1/{eps} 极点系数 (除以公共因子): {p1}",
            f"  MSbar 规范形 (Delta_eps = 1/{eps} - EulerGamma + log(4*pi)): {canon}",
            f"  MSbar 有限部分: {fin_msbar}",
            f"  有限部分无极点自检 -> {'PASS' if free_ok else 'FAIL'}",
        ]
        payload.update({
            "prefactor": str(common_pref),
            "series": str(ser),
            "uv_pole_1": str(p1),
            "uv_pole_2": str(p2),
            "msbar_canonical": str(canon),
            "msbar_finite": str(fin_msbar),
            "check": "PASS" if free_ok else "FAIL",
            "result": str(stripped),
        })
    return _emit_or_json(out, payload, lines)


# ------------------------------------------------------------------ 2. qft feynman
def _qft_feynman(out, pos, opt):
    """qft feynman "D1,D2,..." LOOPVAR"""
    if len(pos) < 2:
        raise ValueError('用法: qft feynman "l^2 - m^2, (l + p)^2 - m^2" l')
    d_strs = _split(pos[0])
    if len(d_strs) < 2:
        raise ValueError("费曼参数化至少需要 2 个分母（逗号分隔）")
    lvar = _sym(pos[1])
    denoms = [_parse(s) for s in d_strs]
    n = len(denoms)
    x_syms = [sp.Symbol(f"x{i + 1}") for i in range(n - 1)]
    weights = x_syms + [1 - sum(x_syms)]
    combo = sp.expand(sum(w * d for w, d in zip(weights, denoms)))

    poly = sp.Poly(combo, lvar)
    if poly.degree() != 2:
        raise ValueError(f"分母组合对 {lvar} 不是二次式（degree={poly.degree()}）")
    c2 = sp.simplify(poly.coeff_monomial(lvar**2))
    c1 = sp.simplify(poly.coeff_monomial(lvar))
    c0 = sp.simplify(poly.coeff_monomial(S.One))
    shift = sp.simplify(c1 / (2 * c2))
    delta = sp.simplify(-(c0 - c1**2 / (4 * c2)) / c2)

    check_diff = sp.expand(c2 * ((lvar + shift) ** 2 - delta) - combo)
    ok = check_diff == 0

    lines = [
        f"费曼参数化（{n} 个传播子，权系数 x_1..x_{n-1}，x_{n} = 1 - Σx_i）",
        f"  组合式 Σ x_i D_i = {combo}",
        f"  二次项系数: {c2}",
        f"  动量平移: {lvar} -> {lvar} - ({shift})",
        f"  配方 Δ(x) = {delta}",
        f"  对账 c2*(({lvar} + q)^2 - Δ) - Σ x_i D_i = {check_diff} → {'PASS' if ok else 'FAIL'}",
    ]
    payload = {
        "ok": ok,
        "result": str(delta),
        "shift": str(shift),
        "delta": str(delta),
        "params": [str(s) for s in x_syms],
        "check": "PASS" if ok else "FAIL",
    }
    return _emit_or_json(out, payload, lines)


# ------------------------------------------------------------------ 3. qft pv
def _qft_pv(out, pos, opt):
    """qft pv A0 M2 [--mu mu] [--expand] | qft pv B0 P2 M1SQ M2SQ [--mu mu] [--expand]"""
    if not pos:
        raise ValueError("用法: qft pv A0 M2 | qft pv B0 P2 M1SQ M2SQ")
    fn = pos[0].upper()
    mu = _parse(str(opt.get("mu", "mu"))) if opt.get("mu") is not True else sp.Symbol("mu", positive=True)
    if mu == sp.Symbol("mu"):
        mu = sp.Symbol("mu", positive=True)
    eps = sp.Symbol("eps")
    d = 4 - 2 * eps
    norm_note = "归一化: (mu^(4-d) / (i π^(d/2))) ∫ d^d l ...  (与常规 1/(16π²) 约定差 i/(16π²))"
    delta_sym = sp.Symbol("Delta_eps")

    if fn == "A0":
        if len(pos) < 2:
            raise ValueError("用法: qft pv A0 M2 [--mu mu] [--expand]")
        m2 = _parse(pos[1])
        if sp.simplify(m2) == 0:
            lines = ["PV 标量函数 A0(0)", f"  {norm_note}", "  维数正规化下无标度积分 A0(0) = 0"]
            return _emit_or_json(out, {"ok": True, "result": "0", "uv_pole": "0", "finite": "0"}, lines)
        exact = mu ** (2 * eps) * sp.gamma(1 - d / 2) * m2 ** (d / 2 - 1)
        # 按标准 A0 定义: m^2 (Delta_eps + log(mu^2/m^2) + 1)
        # 注意 Gamma(eps-1) = -1/eps + gamma_E - 1 + O(eps)，加负号对齐标准约定
        a0_std = -mu ** (2 * eps) * (4 * sp.pi) ** eps * sp.gamma(eps - 1) * m2 ** (1 - eps)
        ser, _ = _laurent_in_eps(a0_std, eps, max_ord=0)
        _, p1, _, fin, canon = _msbar_rewrite(ser, eps)
        lines = [
            f"PV 标量函数 A0({m2})",
            f"  {norm_note}",
            f"  UV 1/eps 极点: {p1}",
            f"  MSbar 展开 (Delta_eps = 1/eps - EulerGamma + log(4*pi)): {canon}",
            f"  MSbar 有限部分: {fin}",
        ]
        return _emit_or_json(
            out,
            {"ok": True, "result": str(canon), "uv_pole": str(p1), "finite": str(fin), "exact": str(exact)},
            lines,
        )

    if fn == "B0":
        if len(pos) < 4:
            raise ValueError("用法: qft pv B0 P2 M1SQ M2SQ [--mu mu] [--expand]")
        p2, m1sq, m2sq = _parse(pos[1]), _parse(pos[2]), _parse(pos[3])
        x = sp.Symbol("x", real=True)
        delta_x = sp.simplify(x * m2sq + (1 - x) * m1sq - x * (1 - x) * p2)
        lines = [
            f"PV 标量函数 B0({p2}, {m1sq}, {m2sq})",
            f"  {norm_note}",
            f"  Δ(x) = {delta_x}",
            f"  UV 1/eps 极点: 1",
        ]
        fin_expr = None
        if sp.simplify(p2) == 0 and sp.simplify(m1sq - m2sq) == 0:
            if sp.simplify(m1sq) == 0:
                lines.append("  无标度积分: B0(0, 0, 0) = 0（UV 与 IR 极点抵消）")
                return _emit_or_json(
                    out,
                    {"ok": True, "result": "0", "uv_pole": "1 (UV) - 1 (IR) = 0", "finite": "0"},
                    lines,
                )
            fin_expr = sp.log(mu**2 / m1sq)
        elif sp.simplify(p2) == 0:
            if sp.simplify(m1sq) == 0:
                fin_expr = sp.log(mu**2 / m2sq) + 1
            elif sp.simplify(m2sq) == 0:
                fin_expr = sp.log(mu**2 / m1sq) + 1
            else:
                fin_expr = 1 + (m1sq * sp.log(mu**2 / m1sq) - m2sq * sp.log(mu**2 / m2sq)) / (m1sq - m2sq)
        else:
            try:
                it = sp.integrate(sp.log(mu**2 / delta_x), (x, 0, 1))
                if not it.has(sp.Integral):
                    fin_expr = sp.simplify(it)
            except Exception:
                fin_expr = None

        if fin_expr is not None:
            canon = delta_sym + fin_expr
            lines.append(f"  MSbar 展开 (Delta_eps = 1/eps - EulerGamma + log(4*pi)): {canon}")
            lines.append(f"  MSbar 有限部分: {fin_expr}")
            res_str = str(canon)
        else:
            lines.append(f"  有限部分费曼积分表示: ∫_0^1 dx log(mu^2 / ({delta_x}))")
            res_str = f"Delta_eps + Integral(log(mu^2/({delta_x})), (x, 0, 1))"
        return _emit_or_json(
            out,
            {"ok": True, "result": res_str, "uv_pole": "1", "delta_x": str(delta_x),
             "finite": str(fin_expr) if fin_expr is not None else "integral"},
            lines,
        )

    raise ValueError(f"不支持的 PV 函数: {fn}（目前支持 A0 / B0）")


# ------------------------------------------------------------------ 4. qft renorm
def _qft_renorm(out, pos, opt):
    """qft renorm EXPR [--eps eps] [--scheme msbar|ms]"""
    if not pos:
        raise ValueError("用法: qft renorm EXPR [--eps eps] [--scheme msbar|ms]")
    expr = _parse(pos[0])
    eps_name = str(opt.get("eps", "eps")) if opt.get("eps") is not True else "eps"
    eps = _sym(eps_name)
    scheme = str(opt.get("scheme", "msbar")).lower()
    if scheme not in ("ms", "msbar"):
        raise ValueError(f"不支持的重整化方案: {scheme}（可选: ms / msbar）")

    ser, poles = _laurent_in_eps(expr, eps, max_ord=0)
    p2 = poles.get(-2, S.Zero)
    p1 = poles.get(-1, S.Zero)
    if scheme == "ms":
        ct = -(p2 / eps**2 + p1 / eps)
        finite = sp.simplify(ser + ct)
        delta_desc = f"纯极点 ({p2}/{eps}^2 + {p1}/{eps})"
    else:
        delta_def = 1 / eps - sp.EulerGamma + sp.log(4 * sp.pi)
        ct = -(p2 / eps**2 + p1 * delta_def)
        finite = sp.simplify(ser + ct)
        delta_desc = f"MSbar 极点 (Delta_eps = 1/{eps} - EulerGamma + log(4*pi))"

    check_ok = (
        sp.simplify(finite.coeff(eps, -1)) == 0
        and sp.simplify(finite.coeff(eps, -2)) == 0
        and not finite.has(1 / eps)
    )
    lines = [
        f"重整化方案: {scheme.upper()}  (正规化参数: {eps})",
        f"  原式展开至 O({eps}^0): {ser}",
        f"  1/{eps}^2 极点系数: {p2}",
        f"  1/{eps}   极点系数: {p1}",
        f"  抵消项 δ ({delta_desc}): {ct}",
        f"  重整化有限部分 (原式 + δ): {finite}",
        f"  无极点残留自检 -> {'PASS' if check_ok else 'FAIL'}",
    ]
    payload = {
        "ok": check_ok,
        "result": str(finite),
        "scheme": scheme,
        "pole_2": str(p2),
        "pole_1": str(p1),
        "counterterm": str(ct),
        "finite": str(finite),
        "check": "PASS" if check_ok else "FAIL",
    }
    return _emit_or_json(out, payload, lines)


# ------------------------------------------------------------------ 5. qft rge
def _qft_rge(out, pos, opt):
    """qft rge BETA_EXPR G_VAR MU_VAR"""
    if len(pos) < 3:
        raise ValueError('用法: qft rge "3*lam^2/(16*pi^2)" lam mu')
    beta_expr = _parse(pos[0])
    g_sym = _sym(pos[1])
    mu_sym = _sym(pos[2])
    g_fn = sp.Function(g_sym.name)(mu_sym)
    ode = sp.Eq(mu_sym * sp.diff(g_fn, mu_sym), beta_expr.subs(g_sym, g_fn))

    sol = None
    verified = False
    try:
        sol = sp.dsolve(ode, g_fn)
        cand = sol[0] if isinstance(sol, list) else sol
        if isinstance(cand, sp.Equality) and cand.lhs == g_fn:
            resid = sp.simplify(mu_sym * sp.diff(cand.rhs, mu_sym) - beta_expr.subs(g_sym, cand.rhs))
            verified = (resid == 0)
        elif isinstance(cand, sp.Equality):
            # 隐式解：对 mu 全微分核验
            diff_eq = sp.diff(cand.lhs - cand.rhs, mu_sym)
            solved_dg = sp.solve(diff_eq, sp.diff(g_fn, mu_sym))
            if solved_dg:
                resid = sp.simplify(mu_sym * solved_dg[0] - beta_expr.subs(g_sym, g_fn))
                verified = (resid == 0)
    except Exception:
        sol = None

    lines = [
        f"重整化群方程 (RGE): {mu_sym} * d{g_sym}/d{mu_sym} = {beta_expr}",
        f"  通解: {sol}",
        f"  回代验证 -> {'PASS' if verified else 'UNKNOWN'}",
    ]
    payload = {
        "ok": sol is not None,
        "result": str(sol),
        "ode": str(ode),
        "check": "PASS" if verified else "UNKNOWN",
    }
    return _emit_or_json(out, payload, lines)


# ------------------------------------------------------------------ 6. FeynCalc / Package-X .wls 桥接
def _fc_run_or_emit(out, wls_code: str, opt: dict, mode_label: str):
    emit_path = opt.get("emit-wls")
    if emit_path is not None and emit_path is not True:
        info = emit_wls(wls_code, str(emit_path))
        out.engine = "wolfram-fc"
        if out.as_json:
            return out.finish(
                info["path"] or "stdout",
                ok=True,
                note=info["mcp_hint"],
                extra={"mode": mode_label, "preflight": info["preflight"], "code": info["code"], "mcp_hint": info["mcp_hint"]},
                latex="",
            )
        if emit_path == "-":
            print(info["code"])
        else:
            print(f"已写入纯 ASCII {mode_label} 脚本: {info['path']}")
            print(f"预检: OK (non_ascii=0, balance={info['preflight']['balance']})")
            print(f"MCP 执行: {info['mcp_hint']}")
        return 0

    wl_res_path = opt.get("wl-result")
    if wl_res_path is not None and wl_res_path is not True:
        payload = load_wl_result(str(wl_res_path))
    elif callable(STATE.wl_runner):
        tc = int(opt.get("timeout", 240)) if str(opt.get("timeout", "")).isdigit() else 240
        payload = STATE.wl_runner(wls_code, timeout=tc)
    else:
        tc = int(opt.get("timeout", 240)) if str(opt.get("timeout", "")).isdigit() else 240
        payload = run_wls_direct(wls_code, timeout=tc)

    out.engine = "wolfram-fc"
    ok = bool(payload.get("ok"))
    return out.finish(
        payload.get("uv_pole") or payload.get("result") or payload.get("expr_wl") or "",
        ok=ok,
        error=(None if ok else (payload.get("error") or "FeynCalc 执行失败")),
        note=mode_label,
        extra=payload,
        latex=payload.get("latex") or "",
    )


def _qft_fc_dirac(out, pos, opt):
    """qft fc-dirac EXPR [--dim D] [--trace] [--emit-wls PATH] [--wl-result JSON]"""
    if not pos:
        raise ValueError('用法: qft fc-dirac "gamma^mu gamma^nu gamma_mu" [--dim D] [--trace] [--emit-wls path|-]')
    text = pos[0]
    dim_str = str(opt.get("dim", "D")) if opt.get("dim") is not True else "D"
    do_trace = bool(opt.get("trace"))
    # 将简写 gamma^mu / gamma_mu 转为 FeynCalc 语法 GAD[mu]
    toks = []
    for t in text.replace("*", " ").replace(",", " ").split():
        tl = t.lower()
        if tl in ("gamma5", "g5"):
            toks.append("GA[5]")
        elif tl.endswith("slash"):
            toks.append(f"GSD[{t[:-5]}]")
        elif tl.startswith(("gamma^", "g^", "gamma_", "g_")):
            sep = "^" if "^" in t else "_"
            toks.append(f"GAD[{t.split(sep, 1)[1]}]")
        else:
            raise ValueError(f"fc-dirac 无法解析记号: {t}")
    fc_expr = ".".join(toks)
    op_expr = f"DiracTrace[{fc_expr}]" if do_trace else fc_expr

    wls = f'''(* mathkit qft fc-dirac -- PURE ASCII ONLY *)
$FeynCalcStartupMessages = False;
Needs["FeynCalc`"];
FCContract = Symbol["FeynCalc`Contract"];
mkDim = ToExpression[{repr(dim_str).replace("'", '"')}];
mkRaw = ToExpression[{repr(op_expr).replace("'", '"')}];
mkRes = FeynCalc`DiracSimplify[FCContract[mkRaw]];
mkRes = If[mkDim === 4, FeynCalc`ChangeDimension[mkRes, 4], mkRes];
mkPayload = <|
  "ok" -> True,
  "result" -> ToString[mkRes, InputForm],
  "expr_wl" -> ToString[mkRes, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkRes]], ""]],
  "dim" -> ToString[mkDim, InputForm],
  "trace" -> {str(do_trace)},
  "shadow_contract" -> Context[Evaluate[FCContract]]
|>;
mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
mkOut = Environment["WL_OUT"];
If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
Print["{JSON_BEGIN}"];
Print[mkJson];
Print["{JSON_END}"];
Exit[0];
'''
    _assert_ascii_wls(wls)
    return _fc_run_or_emit(out, wls, opt, "fc-dirac")


def _qft_fc_uv(out, pos, opt):
    """qft fc-uv EXPR LOOPMOM [--split uvir|combined] [--emit-wls PATH] [--wl-result JSON]"""
    if len(pos) < 2:
        raise ValueError('用法: qft fc-uv "FAD[{q, m}, {q + p, m}]" q [--split uvir|combined] [--emit-wls path|-]')
    expr_str = pos[0]
    loop_mom = pos[1].strip()
    split_mode = str(opt.get("split", "uvir")).lower()
    use_split = split_mode != "combined"

    expr_lit = '"' + expr_str.replace("\\", "\\\\").replace('"', '\\"') + '"'
    mom_lit = '"' + loop_mom.replace("\\", "\\\\").replace('"', '\\"') + '"'
    pax_fn_name = "FeynCalc`PaXEvaluateUVIRSplit" if use_split else "FeynCalc`PaXEvaluate"
    eps_sym_name = "FeynCalc`EpsilonUV" if use_split else "FeynCalc`Epsilon"
    wls = f'''(* mathkit qft fc-uv -- PURE ASCII ONLY *)
(* Safety: load Package-X via FeynHelpers so X` never shadows FeynCalc`Contract,
   and resolve all FeynCalc symbols dynamically AFTER Needs["FeynCalc`"] to prevent
   single-file parse-time shadowing inside Global`. *)
$FeynCalcStartupMessages = False;
FeynCalc`$FeynHelpersLoadInterfaces = {{"PackageX"}};
$LoadAddOns = {{"FeynHelpers"}};
Needs["FeynCalc`"];
Off[FeynCalc`TID::zerogram];

mkContract = Symbol["FeynCalc`Contract"];
mkTID = Symbol["FeynCalc`TID"];
mkToPaVe = Symbol["FeynCalc`ToPaVe"];
mkPaxFn = Symbol["{pax_fn_name}"];
mkEpsSym = Symbol["{eps_sym_name}"];
mkEpsAll = Symbol["FeynCalc`Epsilon"];
mkEpsUV = Symbol["FeynCalc`EpsilonUV"];
mkEpsIR = Symbol["FeynCalc`EpsilonIR"];
mkFCReplaceD = Symbol["FeynCalc`FCReplaceD"];
mkChangeDim = Symbol["FeynCalc`ChangeDimension"];
mkExplicit = Symbol["FeynCalc`FeynAmpDenominatorExplicit"];
mkPrefOpt = Symbol["FeynCalc`PaXImplicitPrefactor"];
mkC0Opt = Symbol["FeynCalc`PaXC0Expand"];
mkD0Opt = Symbol["FeynCalc`PaXD0Expand"];
mkPaVeOpt = Symbol["FeynCalc`UsePaVeBasis"];

mkInput = mkChangeDim[ToExpression[{expr_lit}], D];
mkMom = ToExpression[{mom_lit}];
mkTid = mkToPaVe[mkTID[mkContract[mkInput], mkMom, mkPaVeOpt -> True], mkMom];
mkPax = mkPaxFn[mkTid, mkPrefOpt -> 1/(2 Pi)^(4 - 2 mkEpsAll), mkC0Opt -> True, mkD0Opt -> True];
mkPax4 = mkExplicit[mkChangeDim[mkFCReplaceD[mkPax, D -> 4 - 2 mkEpsSym], 4]];

mkPoleCoeff[expr_, eps_, ord_Integer] := Module[{{e, terms}},
  e = Expand[expr /. ConditionalExpression[v_, _] :> v, eps];
  terms = Select[If[Head[e] === Plus, List @@ e, {{e}}], ! FreeQ[#, eps] &];
  If[terms === {{}}, Return[0]];
  Total[Function[t,
    If[Head[t] === Times,
      With[{{fs = List @@ t}},
        (Times @@ Select[fs, FreeQ[#, eps] &]) *
        SeriesCoefficient[Times @@ Select[fs, ! FreeQ[#, eps] &], {{eps, 0, ord}}]],
      SeriesCoefficient[t, {{eps, 0, ord}}]]] /@ terms]];

mkUV1 = mkPoleCoeff[mkPax4, mkEpsSym, -1];
mkIR2 = {"mkPoleCoeff[mkPax4, mkEpsIR, -2]" if use_split else "mkPoleCoeff[mkPax4, mkEpsAll, -2]"};
mkIR1 = {"mkPoleCoeff[mkPax4, mkEpsIR, -1]" if use_split else "0"};
mkFreeOk = FreeQ[mkUV1, mkEpsAll] && FreeQ[mkUV1, mkEpsUV] && FreeQ[mkUV1, mkEpsIR] && FreeQ[mkUV1, D];

mkPayload = <|
  "ok" -> mkFreeOk,
  "mode" -> "{split_mode}",
  "uv_pole" -> ToString[mkUV1, InputForm],
  "ir_pole_2" -> ToString[mkIR2, InputForm],
  "ir_pole_1" -> ToString[mkIR1, InputForm],
  "pax_raw" -> ToString[mkPax4, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkUV1]], ""]],
  "free_of_eps_and_d" -> mkFreeOk,
  "shadow_contract" -> Context[Evaluate[mkContract]]
|>;
mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
mkOut = Environment["WL_OUT"];
If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
Print["{JSON_BEGIN}"];
Print[mkJson];
Print["{JSON_END}"];
Exit[If[mkFreeOk, 0, 4]];
'''
    _assert_ascii_wls(wls)
    return _fc_run_or_emit(out, wls, opt, "fc-uv")


_PARTICLE_MAP = {
    "u": "F[3, {1}]", "ubar": "-F[3, {1}]",
    "d": "F[4, {1}]", "dbar": "-F[4, {1}]",
    "e": "F[2, {1}]", "ebar": "-F[2, {1}]",
    "e-": "F[2, {1}]", "e+": "-F[2, {1}]",
    "mu": "F[2, {2}]", "mubar": "-F[2, {2}]",
    "g": "V[5]", "a": "V[1]", "gamma": "V[1]",
}


def _qft_fc_tree(out, pos, opt):
    """qft fc-tree --process "u,ubar->g,g" [--model qcd|qed] [--emit-wls PATH] [--wl-result JSON]"""
    proc_spec = str(opt.get("process") or (pos[0] if pos else "")).strip()
    if "->" not in proc_spec:
        raise ValueError('用法: qft fc-tree --process "u,ubar->g,g" [--model qcd|qed] [--emit-wls path|-]')
    lhs_s, rhs_s = proc_spec.split("->", 1)
    ins = [x.strip().lower() for x in lhs_s.split(",") if x.strip()]
    outs = [x.strip().lower() for x in rhs_s.split(",") if x.strip()]
    for p in ins + outs:
        if p not in _PARTICLE_MAP:
            raise ValueError(f"未知粒子记号: {p}（支持: {', '.join(sorted(_PARTICLE_MAP))}）")
    model = str(opt.get("model", "qcd")).lower()
    if model == "qed":
        fa_model = "{SM, UnitarySM}"
    else:
        fa_model = "{SM, SMQCD}"

    in_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in ins) + "}"
    out_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in outs) + "}"
    n_in = len(ins)
    n_out = len(outs)
    # 找出所有外线规范玻色子动量，强制绑非零参考矢量
    in_moms = [f"p{i + 1}" for i in range(n_in)]
    out_moms = [f"k{i + 1}" for i in range(n_out)]
    all_moms = in_moms + out_moms
    gauge_out_moms = [out_moms[i] for i, p in enumerate(outs) if _PARTICLE_MAP[p].startswith("V[")]
    pol_lines = []
    for i, p in enumerate(outs):
        if _PARTICLE_MAP[p].startswith("V["):
            candidates = [m for m in gauge_out_moms if m != out_moms[i]]
            if not candidates:
                candidates = [m for m in all_moms if m != out_moms[i]]
            ref = candidates[0]
            pol_lines.append(f"mkSq = DoPolarizationSums[mkSq, {out_moms[i]}, {ref}];")
    pol_code = "\n".join(pol_lines) if pol_lines else "(* no external massless gauge bosons *)"

    wls = f'''(* mathkit qft fc-tree -- PURE ASCII ONLY *)
(* Safeguards: Dimension->4, non-zero ref vector in DoPolarizationSums, SUNSimplify TimeConstrained->900 *)
$FeynCalcStartupMessages = False;
$LoadAddOns = {{"FeynArts"}};
Needs["FeynCalc`"];
$FAVerbose = 0;
FCContract = FeynCalc`Contract;

mkTops = CreateTopologies[0, {n_in} -> {n_out}];
mkDiags = InsertFields[mkTops, {in_wl} -> {out_wl}, Model -> {fa_model}, GenericModel -> {{Lorentz}}];
mkAmps = CreateFeynAmp[mkDiags, Truncated -> False];
mkFC = FCFAConvert[mkAmps,
  IncomingMomenta -> {{{", ".join(in_moms)}}},
  OutgoingMomenta -> {{{", ".join(out_moms)}}},
  UndoChiralSplittings -> True,
  ChangeDimension -> 4,
  List -> False];
mkAmp = Total[If[ListQ[mkFC], mkFC, {{mkFC}}]];
mkSq = mkAmp * ComplexConjugate[mkAmp];
mkSq = FermionSpinSum[mkSq];
{pol_code}
mkSq = DiracSimplify[FCContract[mkSq]];
mkSq = SUNSimplify[mkSq, TimeConstrained -> 900];
mkFreeD = FreeQ[mkSq, D];

mkPayload = <|
  "ok" -> mkFreeD,
  "process" -> "{proc_spec}",
  "model" -> "{model}",
  "expr_wl" -> ToString[mkSq, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkSq]], ""]],
  "free_of_d" -> mkFreeD,
  "shadow_contract" -> Context[Evaluate[FCContract]]
|>;
mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
mkOut = Environment["WL_OUT"];
If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
Print["{JSON_BEGIN}"];
Print[mkJson];
Print["{JSON_END}"];
Exit[If[mkFreeD, 0, 4]];
'''
    _assert_ascii_wls(wls)
    return _fc_run_or_emit(out, wls, opt, "fc-tree")


_QFT_OPS = {
    "master": _qft_master,
    "feynman": _qft_feynman,
    "pv": _qft_pv,
    "renorm": _qft_renorm,
    "rge": _qft_rge,
    "fc-dirac": _qft_fc_dirac,
    "fc-uv": _qft_fc_uv,
    "fc-tree": _qft_fc_tree,
}


def c_qft(out, pos, opt):
    """qft <master|feynman|pv|renorm|rge|fc-dirac|fc-uv|fc-tree> ..."""
    if not pos:
        return out.finish(ok=False, error=f"用法: qft <{'|'.join(_QFT_OPS)}> ...")
    op = pos[0].lower()
    handler = _QFT_OPS.get(op)
    if handler is None:
        return out.finish(ok=False, error=f"未知 qft 子命令: {op}（可选: {', '.join(_QFT_OPS)}）")
    return handler(out, pos[1:], opt)
