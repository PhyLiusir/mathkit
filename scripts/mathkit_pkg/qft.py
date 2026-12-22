# -*- coding: utf-8 -*-
"""QFT 单圈计算、维数正规化与重整化模块。

统一约定（Pure SymPy 与 Wolfram / FeynCalc / FeynArts / Package-X 两层完全一致）：
  - 度规 (+,-,-,-)，Denner 1993 / SMQCD 协变导数 D_μ = ∂_μ + i e Q_f A_μ + i g_s T^a G_μ^a
  - Tr(γ^5 γ^μ γ^ν γ^ρ γ^σ) = -4 i ε^{μνρσ}（$LeviCivitaSign = -1）
  - 振幅统一为 iM（fc-tree / fc-1loop / fc-diag 均设 PreFactor -> 1）
  - 内线默认 Feynman 规范 ξ=1（可通过 --gauge rxi 保留符号 ξ）
  - 维数正规化 D = 4 - 2ε，测度 μ^{4-D} ∫ d^D q/(2π)^D，Δ_ε = 1/ε - γ_E + ln(4π)
  - qft pv * i/(16π²) == qft master == fc-uv == fc-1loop

提供两层能力：
1. 纯 SymPy / 纯 Python（零外部许可证依赖，CI 全覆盖）：
   - master        : d 维单圈主积分 ∫ d^d l/(2π)^d (l^2)^a/(l^2 - Δ)^b + ε 洛朗展开
   - feynman       : 费曼参数化与动量配方（含恒等式自动回代对账）
   - pv            : Passarino–Veltman 标量基函数 A0 / B0（LoopTools/Denner/MSbar 归一化）
   - renorm        : MS / MSbar 抵消项提取与有限部分无极点自检
   - rge           : 求解 μ dg/dμ = β(g) 并自动回代验解
   - check-process : 完整 SM 粒子守恒律、Furry 定理、微扰阶奇偶性与衰变阈值预检
2. Wolfram + FeynCalc / FeynArts / Package-X 桥接（纯 ASCII .wls，内置 6 条 HEP 静默红线，支持常驻 hep 热核复用）：
   - fc-dirac : FeynCalc 任意维 D Dirac 化简 / 求迹（FCContract）
   - fc-uv    : TID + PaXEvaluateUVIRSplit 精确 UV/IR 极点分离、O(ε^0) 有限部分与 MS/MSbar 抵消项
                （支持 --kinematics、--dirac/--trace、--scheme msbar|ms|none）
   - fc-tree  : FeynArts + FeynCalc 树图 |iM|^2（Dimension->4、模型过滤、全外线极化求和、--gauge/--pol-sum）
   - fc-1loop : FeynArts + FeynCalc + Package-X 端到端单圈图生成 → iM 振幅 → TID → 极点/有限部分/MSbar
   - fc-diag  : 按微扰耦合阶（e^n / g_s^n / g_s^a*e^b / LO / NLO / NNLO）判定可发生性、筛图并导出 PNG/PDF/SVG/TeX
"""

from __future__ import annotations

import re
from pathlib import Path

import sympy as sp
from sympy import S

from ._state import STATE, _parse, _print_timing, _split, _sym
from .qft_process import (
    PARTICLE_FA_MAP as _PARTICLE_MAP,
    QUARK_ORDER as _QUARK_ORDER,
    VALID_MODELS,
    check_process_rules,
    default_model_for_process,
    fa_particle_label,
    parse_perturbation_order,
    parse_process_spec as _parse_process_spec,
)
from .wolfram_bridge import (
    JSON_BEGIN,
    JSON_END,
    _assert_ascii_wls,
    emit_wls,
    load_wl_result,
    preflight_wls,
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
    norm_expr = "(16*pi^2/I) * mu^(4-d) * Integral(d^d l / (2*pi)^d)"
    norm_note = (
        "归一化: ((2π mu)^(4-d) / (i π²)) ∫ d^d l ... "
        "= (16π² / i) * mu^(4-d) ∫ d^d l/(2π)^d ...  "
        "(乘 i/(16π²) 即与 qft master / fc-uv / fc-1loop 精确一致)"
    )
    delta_sym = sp.Symbol("Delta_eps")

    if fn == "A0":
        if len(pos) < 2:
            raise ValueError("用法: qft pv A0 M2 [--mu mu] [--expand]")
        m2 = _parse(pos[1])
        if sp.simplify(m2) == 0:
            lines = ["PV 标量函数 A0(0)", f"  {norm_note}", "  维数正规化下无标度积分 A0(0) = 0"]
            return _emit_or_json(
                out,
                {"ok": True, "result": "0", "uv_pole": "0", "finite": "0", "exact": "0", "normalization": norm_expr},
                lines,
            )
        # 按统一 LoopTools/Denner/MSbar 归一化：乘 i/(16π²) 与 qft master 0 1 --delta m^2 恒等
        exact = -mu ** (2 * eps) * (4 * sp.pi) ** eps * sp.gamma(1 - d / 2) * m2 ** (d / 2 - 1)
        ser, _ = _laurent_in_eps(exact, eps, max_ord=0)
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
            {
                "ok": True,
                "result": str(canon),
                "uv_pole": str(p1),
                "finite": str(fin),
                "exact": str(exact),
                "normalization": norm_expr,
            },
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
        exact_b0 = None
        if sp.simplify(p2) == 0 and sp.simplify(m1sq - m2sq) == 0:
            if sp.simplify(m1sq) == 0:
                lines.append("  无标度积分: B0(0, 0, 0) = 0（UV 与 IR 极点抵消）")
                return _emit_or_json(
                    out,
                    {
                        "ok": True,
                        "result": "0",
                        "uv_pole": "1 (UV) - 1 (IR) = 0",
                        "finite": "0",
                        "exact": "0",
                        "normalization": norm_expr,
                    },
                    lines,
                )
            exact_b0 = mu ** (2 * eps) * (4 * sp.pi) ** eps * sp.gamma(eps) * m1sq ** (-eps)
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
        payload = {
            "ok": True,
            "result": res_str,
            "uv_pole": "1",
            "delta_x": str(delta_x),
            "finite": str(fin_expr) if fin_expr is not None else "integral",
            "normalization": norm_expr,
        }
        if exact_b0 is not None:
            payload["exact"] = str(exact_b0)
        return _emit_or_json(out, payload, lines)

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


# ------------------------------------------------------------------ 6. FeynCalc / FeynArts / Package-X 共享辅助
_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_KIN_POW2_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\s*(?:\^|\*\*)\s*2$")
_KIN_DOT_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\s*\.\s*([A-Za-z][A-Za-z0-9]*)$")
_KIN_SP_RE = re.compile(r"^(?:SP|SPD|ScalarProduct)\s*\[\s*([A-Za-z][A-Za-z0-9]*)\s*,\s*([A-Za-z][A-Za-z0-9]*)\s*\]$")


def _wl_str(s: str) -> str:
    if any(ord(c) > 127 for c in s):
        raise ValueError(f"Wolfram 字符串含非 ASCII 字符: {s!r}")
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _wls_hep_loader(*, need_fa: bool = False, need_pax: bool = False) -> str:
    """生成幂等纯 ASCII HEP 栈加载块（兼容冷启动与常驻 hep 热核复用）。

    只要加载 FeynCalc 栈并涉及 FeynArts 或 Package-X，就在冷启动时一次性把
    FeynArts 与 FeynHelpers(PackageX) 一起挂入 $LoadAddOns，避免同一 subkernel
    先跑 fc-tree/fc-diag 再跑 fc-uv/fc-1loop 时触发滞后加载的 $FeynHelpersDirectory::shdw。
    """
    load_pax = need_pax or need_fa
    addons = []
    if need_fa:
        addons.append('"FeynArts"')
    if load_pax:
        addons.append('"FeynHelpers"')
    addons_wl = "{" + ", ".join(addons) + "}"
    pax_pre = '  FeynCalc`$FeynHelpersLoadInterfaces = {"PackageX"};\n' if load_pax else ""
    pax_late = ""
    if need_pax:
        pax_late = '''If[! TrueQ[Global`$mkPaXLoaded],
  FeynCalc`$FeynHelpersLoadInterfaces = {"PackageX"};
  If[FileExistsQ[FileNameJoin[{FeynCalc`$FeynCalcDirectory, "AddOns", "FeynHelpers", "FeynHelpers.m"}]],
    Get[FileNameJoin[{FeynCalc`$FeynCalcDirectory, "AddOns", "FeynHelpers", "FeynHelpers.m"}]]];
  Global`$mkPaXLoaded = (Quiet@Check[Length[ToExpression["FeynCalc`PaXEvaluate", InputForm, DownValues]], 0] > 0)];
'''
    fa_late = ""
    if need_fa:
        fa_late = '''If[! TrueQ[Global`$mkFALoaded],
  Global`$mkFALoaded = MemberQ[$Packages, "FeynArts`"]];
'''
    return f'''If[! TrueQ[Global`$mkFCLoaded],
  $FeynCalcStartupMessages = False;
{pax_pre}  $LoadAddOns = {addons_wl};
  Needs["FeynCalc`"];
  Quiet@If[MemberQ[$Packages, "FeynArts`"], ToExpression["FeynArts`$FAVerbose = 0"]];
  Quiet@Off[FeynCalc`TID::zerogram];
  Global`$mkFCLoaded = MemberQ[$Packages, "FeynCalc`"];
  Global`$mkFALoaded = MemberQ[$Packages, "FeynArts`"];
  Global`$mkPaXLoaded = (Quiet@Check[Length[ToExpression["FeynCalc`PaXEvaluate", InputForm, DownValues]], 0] > 0)];
{fa_late}{pax_late}'''


def _wls_pole_helpers() -> str:
    """生成精确 Laurent 极点提取与 O(eps^0) 有限部分提取辅助函数。"""
    return '''mkPoleCoeff[expr_, eps_, ord_Integer] := Module[{e, terms},
  e = Expand[expr /. ConditionalExpression[v_, _] :> v, eps];
  terms = Select[If[Head[e] === Plus, List @@ e, {e}], ! FreeQ[#, eps] &];
  If[terms === {}, Return[0]];
  Total[Function[t,
    If[Head[t] === Times,
      With[{fs = List @@ t},
        (Times @@ Select[fs, FreeQ[#, eps] &]) *
        SeriesCoefficient[Times @@ Select[fs, ! FreeQ[#, eps] &], {eps, 0, ord}]],
      SeriesCoefficient[t, {eps, 0, ord}]]] /@ terms]];

mkFinitePart[expr_, epsList_List] := Module[{e, patt, terms, isFree, freeTerms, depTerms, evalTerm},
  patt = Alternatives @@ epsList;
  e = Expand[expr /. ConditionalExpression[v_, _] :> v, patt];
  terms = If[Head[e] === Plus, List @@ e, {e}];
  isFree[t_] := AllTrue[epsList, FreeQ[t, #] &];
  freeTerms = Select[terms, isFree];
  depTerms = Select[terms, ! isFree[#] &];
  evalTerm[t_] := Fold[
    Function[{acc, ep},
      If[acc === 0 || FreeQ[acc, ep], acc,
        If[Head[acc] === Times,
          With[{fs = List @@ acc},
            (Times @@ Select[fs, FreeQ[#, ep] &]) *
            SeriesCoefficient[Times @@ Select[fs, ! FreeQ[#, ep] &], {ep, 0, 0}]],
          SeriesCoefficient[acc, {ep, 0, 0}]]]],
    t, epsList];
  Total[freeTerms] + Total[evalTerm /@ depTerms]];
'''


def _parse_kinematics_wl(spec: str) -> tuple[str, list[str]]:
    """解析 --kinematics 规则为纯 ASCII Wolfram ScalarProduct 赋值语句。

    支持语法（逗号或分号分隔，允许括号内逗号）:
      p^2=0, p1.p2=s/2, SP[p1,p2]=s/2, SPD[p1,p2]=s/2, ScalarProduct[p1,p2]=s/2
    """
    if not spec or not spec.strip():
        return "", []
    if any(ord(c) > 127 for c in spec):
        raise ValueError("--kinematics 仅支持纯 ASCII 字符")
    items: list[str] = []
    for seg in _split(spec, ";"):
        for part in _split(seg, ","):
            if part.strip():
                items.append(part.strip())
    stmts: list[str] = []
    norm_rules: list[str] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"无法解析运动学条件（缺少 '='）: {item!r}")
        lhs, rhs = item.split("=", 1)
        lhs = lhs.strip()
        rhs = rhs.strip().replace("**", "^")
        if not rhs or not preflight_wls(rhs)["ok"]:
            raise ValueError(f"无法解析运动学条件右端表达式: {item!r}")
        m_pow = _KIN_POW2_RE.match(lhs)
        m_dot = _KIN_DOT_RE.match(lhs)
        m_sp = _KIN_SP_RE.match(lhs)
        if m_pow:
            p = m_pow.group(1)
            stmts.append(f"With[{{mkSPf = mkSP}}, mkSPf[{p}, {p}] = {rhs}];")
            norm_rules.append(f"{p}^2={rhs}")
        elif m_dot:
            p1, p2 = m_dot.group(1), m_dot.group(2)
            stmts.append(f"With[{{mkSPf = mkSP}}, mkSPf[{p1}, {p2}] = {rhs}];")
            norm_rules.append(f"{p1}.{p2}={rhs}")
        elif m_sp:
            p1, p2 = m_sp.group(1), m_sp.group(2)
            stmts.append(f"With[{{mkSPf = mkSP}}, mkSPf[{p1}, {p2}] = {rhs}];")
            norm_rules.append(f"SP[{p1},{p2}]={rhs}")
        else:
            raise ValueError(
                f"无法解析运动学条件左端: {lhs!r}（支持 p^2=..., p1.p2=..., SP[p1,p2]=..., SPD[p1,p2]=...）"
            )
    return "\n".join(stmts), norm_rules


def _external_momenta(n_in: int, n_out: int) -> tuple[list[str], list[str]]:
    if n_in == 1 and n_out == 1:
        return ["p"], ["p"]
    in_moms = ["p"] if n_in == 1 else [f"p{i + 1}" for i in range(n_in)]
    out_moms = ["k"] if n_out == 1 else [f"k{i + 1}" for i in range(n_out)]
    return in_moms, out_moms


def _parse_gauge_opt(opt: dict) -> tuple[str, str]:
    raw = opt.get("gauge", "feynman")
    gauge = "feynman" if (raw is None or raw is True) else str(raw).strip().lower()
    if gauge == "feynman":
        return "feynman", 'ToExpression["{_FeynArts`FAGaugeXi -> 1}"]'
    if gauge == "rxi":
        return "rxi", "{}"
    raise ValueError(f"不支持的 --gauge 模式: {gauge}（可选: feynman / rxi）")


def _parse_mandelstam_wl(spec: str, in_moms: list[str], out_moms: list[str]) -> str:
    """解析 --mandelstam 's,t,u[:m1,m2,m3,m4]' 为 SetMandelstam 调用（仅限 2->2）。"""
    if len(in_moms) != 2 or len(out_moms) != 2:
        raise ValueError("--mandelstam 仅支持 2->2 散射过程")
    if any(ord(c) > 127 for c in spec):
        raise ValueError("--mandelstam 仅支持纯 ASCII 字符")
    if ":" in spec:
        vars_s, mass_s = spec.split(":", 1)
    else:
        vars_s, mass_s = spec, "0,0,0,0"
    mvars = [v.strip() for v in vars_s.split(",") if v.strip()]
    if len(mvars) != 3 or not all(_IDENT_RE.match(v) for v in mvars):
        raise ValueError(f"--mandelstam 需要 3 个 Mandelstam 变量名（例如 's,t,u'）: {spec!r}")
    masses = [m.strip().replace("**", "^") for m in _split(mass_s, ",") if m.strip()]
    if len(masses) != 4 or not all(preflight_wls(m)["ok"] for m in masses):
        raise ValueError(f"--mandelstam 需要 4 个质量表达式（例如 's,t,u:m,m,0,0'）: {spec!r}")
    s_v, t_v, u_v = mvars
    p1, p2 = in_moms
    k1, k2 = out_moms
    return f"mkSetMandelstam[{s_v}, {t_v}, {u_v}, {p1}, {p2}, -{k1}, -{k2}, {', '.join(masses)}];"


def _parse_diagram_slice(spec: str) -> list[int]:
    """解析图切片 '1-3,5' 为 1-based 有序正整数列表。"""
    if not spec or not spec.strip():
        raise ValueError("--diagrams 不能为空")
    out_idx: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"无法解析图切片区间: {part!r}（示例: '1-3,5'）")
            lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            if lo < 1 or hi < lo:
                raise ValueError(f"非法图切片区间: {part!r}（要求 1 <= lo <= hi）")
            out_idx.update(range(lo, hi + 1))
        else:
            if not part.isdigit() or int(part) < 1:
                raise ValueError(f"非法图编号: {part!r}（要求正整数）")
            out_idx.add(int(part))
    if not out_idx:
        raise ValueError(f"--diagrams 未包含有效编号: {spec!r}")
    return sorted(out_idx)


def _format_trunc(val, limit: int = 2000) -> str:
    s = "" if val is None else str(val)
    if len(s) > limit:
        return s[:limit] + "...(已截断；用 --json 取全文)"
    return s


def _format_fc_diag_lines(payload: dict) -> list[str]:
    poss = payload.get("possible")
    lines = [
        f"[fc-diag] 过程: {payload.get('process', '')} | 模型: {payload.get('model', '')} | "
        f"请求阶: {payload.get('requested_order', '')} | 圈数 L={payload.get('loops', '?')}",
        f"  判定: {'允许 (POSSIBLE)' if poss else '禁戒 (FORBIDDEN)'}",
        f"  图数: 匹配 {payload.get('n_diagrams_matched', 0)} / 总计 {payload.get('n_diagrams_total', 0)}",
    ]
    bd = payload.get("order_breakdown") or {}
    if bd:
        bd_s = ", ".join(f"{k}: {v}" for k, v in bd.items())
        lines.append(f"  该圈数耦合阶分布: {bd_s}")
    hint = payload.get("higher_order_hint")
    if hint and isinstance(hint, dict):
        hbd = hint.get("order_breakdown") or {}
        hbd_s = ", ".join(f"{k}: {v}" for k, v in hbd.items())
        lines.append(
            f"  提示: 低阶为 0 图，但在 L={hint.get('loops')} 发现 {hint.get('n_diagrams')} 张图"
            + (f" ({hbd_s})" if hbd_s else "")
        )
    if payload.get("onshell_decay_allowed") is False:
        lines.append("  在壳衰变运动学: 禁戒（离壳顶点/子过程仍可存在）")
    elif payload.get("onshell_decay_allowed") is True:
        lines.append("  在壳衰变运动学: 允许")
    for r in payload.get("reasons") or []:
        lines.append(f"  禁戒原因: {r}")
    for n in payload.get("notes") or []:
        lines.append(f"  注: {n}")
    diags = payload.get("diagrams") or []
    if diags:
        shown = diags[:12]
        lines.append(f"  匹配图列表 (显示前 {len(shown)} / {len(diags)}):")
        for d in shown:
            ints = ", ".join(d.get("internals") or []) or "(contact/none)"
            lines.append(f"    #{d.get('index')} [{d.get('order')}] 内线: {ints}")
    pfiles = payload.get("paint_files") or []
    if pfiles:
        lines.append(f"  已导出图像/TeX ({len(pfiles)} 个文件):")
        for pf in pfiles:
            lines.append(f"    {pf}")
    return lines


def _fc_run_or_emit(out, wls_code: str, opt: dict, mode_label: str, extra_env: dict[str, str] | None = None, postprocess=None):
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
    tc = int(opt.get("timeout", 240)) if str(opt.get("timeout", "")).isdigit() else 240
    if wl_res_path is not None and wl_res_path is not True:
        payload = load_wl_result(str(wl_res_path))
    elif callable(STATE.wl_runner):
        try:
            payload = STATE.wl_runner(wls_code, timeout=tc, domain="hep", extra_env=extra_env)
        except TypeError:
            try:
                payload = STATE.wl_runner(wls_code, timeout=tc, domain="hep")
            except TypeError:
                payload = STATE.wl_runner(wls_code, timeout=tc)
    else:
        payload = run_wls_direct(wls_code, timeout=tc, extra_env=extra_env)

    if callable(postprocess) and isinstance(payload, dict):
        payload = postprocess(payload)

    out.engine = "wolfram-fc"
    ok = bool(payload.get("ok"))
    if not out.as_json and ok and mode_label == "fc-diag":
        print("\n".join(_format_fc_diag_lines(payload)))
        _print_timing(out)
        return 0

    if not out.as_json and ok and mode_label in ("fc-uv", "fc-1loop"):
        scheme = str(payload.get("scheme") or "msbar").upper()
        gauge_tag = f" | gauge={payload.get('gauge')}" if payload.get("gauge") else ""
        lines = [f"[{mode_label}] mode={payload.get('mode', 'uvir')} | scheme={scheme}{gauge_tag}"]
        if mode_label == "fc-1loop":
            lines.append(
                f"  过程: {payload.get('process', '')} | 模型: {payload.get('model', '')} | "
                f"图数: {payload.get('n_diagrams_selected', payload.get('n_diagrams', '?'))}/{payload.get('n_diagrams', '?')}"
            )
        kin = payload.get("kinematics")
        if kin:
            lines.append(f"  运动学: {', '.join(kin) if isinstance(kin, list) else kin}")
        lines.append(f"  UV 1/eps 极点:   {payload.get('uv_pole', '')}")
        lines.append(f"  IR 1/eps^2 极点: {payload.get('ir_pole_2', '0')}")
        lines.append(f"  IR 1/eps 极点:   {payload.get('ir_pole_1', '0')}")
        if "finite_part" in payload and payload.get("finite_part") not in (None, ""):
            lines.append(f"  O(eps^0) 有限部分: {_format_trunc(payload.get('finite_part'))}")
        ct_label = "MSbar 抵消项" if scheme == "MSBAR" else "MS 抵消项"
        fin_label = "MSbar 有限部分" if scheme == "MSBAR" else "MS 有限部分"
        if payload.get("msbar_counterterm") not in (None, ""):
            lines.append(f"  {ct_label}: {_format_trunc(payload.get('msbar_counterterm'))}")
        if payload.get("msbar_finite") not in (None, ""):
            lines.append(f"  {fin_label}: {_format_trunc(payload.get('msbar_finite'))}")
        if payload.get("latex"):
            lines.append(f"  LaTeX: ${payload.get('latex')}$")
        lines.append(
            f"  自检: free_of_eps_and_d={payload.get('free_of_eps_and_d')} | "
            f"finite_check={payload.get('finite_check', 'N/A')} | "
            f"shadow_contract={payload.get('shadow_contract', 'N/A')}"
        )
        print("\n".join(lines))
        _print_timing(out)
        return 0

    note = f"{mode_label}; {payload['warning']}" if payload.get("warning") else mode_label
    return out.finish(
        payload.get("uv_pole") or payload.get("result") or payload.get("expr_wl") or "",
        ok=ok,
        error=(None if ok else (payload.get("error") or "FeynCalc 执行失败")),
        note=note,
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
{_wls_hep_loader()}
mkContract = Symbol["FeynCalc`Contract"];
mkDiracSimp = Symbol["FeynCalc`DiracSimplify"];
mkChangeDim = Symbol["FeynCalc`ChangeDimension"];
mkDim = ToExpression[{_wl_str(dim_str)}];
mkRaw = ToExpression[{_wl_str(op_expr)}];
mkRes = mkDiracSimp[mkContract[mkRaw]];
mkRes = If[mkDim === 4, mkChangeDim[mkRes, 4], mkRes];
mkPayload = <|
  "ok" -> True,
  "result" -> ToString[mkRes, InputForm],
  "expr_wl" -> ToString[mkRes, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkRes]], ""]],
  "dim" -> ToString[mkDim, InputForm],
  "trace" -> {str(do_trace)},
  "shadow_contract" -> Context[Evaluate[mkContract]]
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
    """qft fc-uv EXPR LOOPMOM [--split uvir|combined] [--kinematics ...] [--dirac] [--trace] [--scheme msbar|ms|none] [--emit-wls PATH] [--wl-result JSON]"""
    if len(pos) < 2:
        raise ValueError(
            '用法: qft fc-uv "FAD[{q, m}, {q + p, m}]" q '
            '[--split uvir|combined] [--kinematics "p^2=0"] [--dirac] [--trace] '
            '[--scheme msbar|ms|none] [--emit-wls path|-]'
        )
    expr_str = pos[0]
    loop_mom = pos[1].strip()
    if not _IDENT_RE.match(loop_mom):
        raise ValueError(f"非法圈动量变量名: {loop_mom!r}")
    split_mode = str(opt.get("split", "uvir")).lower()
    if split_mode not in ("uvir", "combined"):
        raise ValueError(f"不支持的 --split 模式: {split_mode}（可选: uvir / combined）")
    use_split = split_mode != "combined"

    scheme = str(opt.get("scheme", "msbar")).lower()
    if scheme not in ("msbar", "ms", "none"):
        raise ValueError(f"不支持的 --scheme 模式: {scheme}（可选: msbar / ms / none）")

    do_dirac = bool(opt.get("dirac"))
    do_trace = bool(opt.get("trace"))

    kin_raw = opt.get("kinematics")
    kin_wl = ""
    kin_rules: list[str] = []
    if kin_raw is not None and kin_raw is not True:
        kin_wl, kin_rules = _parse_kinematics_wl(str(kin_raw))

    expr_lit = _wl_str(expr_str)
    mom_lit = _wl_str(loop_mom)
    kin_list_wl = "{" + ", ".join(_wl_str(r) for r in kin_rules) + "}"
    pax_fn_name = "FeynCalc`PaXEvaluateUVIRSplit" if use_split else "FeynCalc`PaXEvaluate"
    eps_sym_name = "FeynCalc`EpsilonUV" if use_split else "FeynCalc`Epsilon"

    if do_trace and "DiracTrace" not in expr_str:
        pre_stmt = "mkPre = mkDiracSimp[mkDiracTrace[mkContract[mkInput]]];"
    elif do_dirac or do_trace:
        pre_stmt = "mkPre = mkDiracSimp[mkContract[mkInput]];"
    else:
        pre_stmt = (
            "mkPre = If[! FreeQ[mkInput, mkDiracGamma] || ! FreeQ[mkInput, mkDiracTrace], "
            "mkDiracSimp[mkContract[mkInput]], mkContract[mkInput]];"
        )

    if use_split and scheme == "msbar":
        renorm_block = '''mkCT = If[mkUV1 === 0, 0, -mkUV1 * (1/mkEpsUV - EulerGamma + Log[4 Pi])];
mkRenFin = If[mkUV1 === 0, mkFinite,
  TimeConstrained[Simplify[mkFinite + mkUV1 * (EulerGamma - Log[4 Pi]), Assumptions -> {mkScaleMu > 0}], 15,
    mkFinite + mkUV1 * (EulerGamma - Log[4 Pi])]];'''
        ct_str = "ToString[mkCT, InputForm]"
        renfin_str = "ToString[mkRenFin, InputForm]"
    elif use_split and scheme == "ms":
        renorm_block = '''mkCT = If[mkUV1 === 0, 0, -mkUV1 / mkEpsUV];
mkRenFin = mkFinite;'''
        ct_str = "ToString[mkCT, InputForm]"
        renfin_str = "ToString[mkRenFin, InputForm]"
    else:
        renorm_block = 'mkCT = ""; mkRenFin = "";'
        ct_str = '""'
        renfin_str = '""'

    wls = f'''(* mathkit qft fc-uv -- PURE ASCII ONLY *)
(* Safety: load Package-X via FeynHelpers so X` never shadows FeynCalc`Contract,
   and resolve all FeynCalc symbols dynamically AFTER Needs["FeynCalc`"]. *)
{_wls_hep_loader(need_pax=True)}
mkContract = Symbol["FeynCalc`Contract"];
mkTID = Symbol["FeynCalc`TID"];
mkToPaVe = Symbol["FeynCalc`ToPaVe"];
mkDiracSimp = Symbol["FeynCalc`DiracSimplify"];
mkDiracTrace = Symbol["FeynCalc`DiracTrace"];
mkDiracGamma = Symbol["FeynCalc`DiracGamma"];
mkClearSP = Symbol["FeynCalc`FCClearScalarProducts"];
mkSP = Symbol["FeynCalc`ScalarProduct"];
mkScaleMu = Symbol["FeynCalc`ScaleMu"];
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

mkClearSP[];
{kin_wl}

mkInput = mkChangeDim[ToExpression[{expr_lit}], D];
mkMom = ToExpression[{mom_lit}];
{pre_stmt}
mkTid = mkToPaVe[mkTID[mkPre, mkMom, mkPaVeOpt -> True], mkMom];
mkPax = mkPaxFn[mkTid, mkPrefOpt -> 1/(2 Pi)^(4 - 2 mkEpsAll), mkC0Opt -> True, mkD0Opt -> True];
mkPax4 = mkExplicit[mkChangeDim[mkFCReplaceD[mkPax, D -> 4 - 2 mkEpsSym], 4]];

{_wls_pole_helpers()}
mkUV1 = mkPoleCoeff[mkPax4, mkEpsSym, -1];
mkUV1 = TimeConstrained[Simplify[mkUV1, Assumptions -> {{mkScaleMu > 0}}], 15, mkUV1];
mkIR2 = {"mkPoleCoeff[mkPax4, mkEpsIR, -2]" if use_split else "mkPoleCoeff[mkPax4, mkEpsAll, -2]"};
mkIR1 = {"mkPoleCoeff[mkPax4, mkEpsIR, -1]" if use_split else "0"};
mkFinite = mkFinitePart[mkPax4, {{mkEpsUV, mkEpsIR, mkEpsAll}}];
mkFinite = TimeConstrained[Simplify[mkFinite, Assumptions -> {{mkScaleMu > 0}}], 15, mkFinite];
{renorm_block}

mkFreeOk = FreeQ[mkUV1, mkEpsAll] && FreeQ[mkUV1, mkEpsUV] && FreeQ[mkUV1, mkEpsIR] && FreeQ[mkUV1, D] &&
           FreeQ[mkFinite, mkEpsAll] && FreeQ[mkFinite, mkEpsUV] && FreeQ[mkFinite, mkEpsIR] && FreeQ[mkFinite, D];
mkFinOk = FreeQ[mkUV1, Indeterminate | ComplexInfinity | DirectedInfinity] &&
          FreeQ[mkFinite, Indeterminate | ComplexInfinity | DirectedInfinity];
mkOk = TrueQ[mkFreeOk] && TrueQ[mkFinOk];

mkPayload = <|
  "ok" -> mkOk,
  "mode" -> "{split_mode}",
  "scheme" -> "{scheme}",
  "measure" -> "mu^(4-D) * Integral(d^D q / (2*pi)^D)",
  "msbar_delta" -> "1/eps - EulerGamma + log(4*pi)",
  "kinematics" -> {kin_list_wl},
  "uv_pole" -> ToString[mkUV1, InputForm],
  "ir_pole_2" -> ToString[mkIR2, InputForm],
  "ir_pole_1" -> ToString[mkIR1, InputForm],
  "finite_part" -> ToString[mkFinite, InputForm],
  "msbar_counterterm" -> {ct_str},
  "msbar_finite" -> {renfin_str},
  "pax_raw" -> ToString[mkPax4, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkUV1]], ""]],
  "free_of_eps_and_d" -> TrueQ[mkFreeOk],
  "finite_check" -> TrueQ[mkFinOk],
  "shadow_contract" -> Context[Evaluate[mkContract]]
|>;
mkClearSP[];
mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
mkOut = Environment["WL_OUT"];
If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
Print["{JSON_BEGIN}"];
Print[mkJson];
Print["{JSON_END}"];
Exit[Which[! TrueQ[mkFinOk], 5, ! TrueQ[mkFreeOk], 4, True, 0]];
'''
    _assert_ascii_wls(wls)
    return _fc_run_or_emit(out, wls, opt, "fc-uv")



def _refine_exclusions(base_excl: list[str], ext_bases: set[str]) -> list[str]:
    """保留所有外线粒子，自动细化可能误排除外线粒子的 FeynArts 粒子类。"""
    out: list[str] = []
    for pat in base_excl:
        if pat == "S[_]":
            if any(b.startswith("S[") for b in ext_bases):
                continue
            out.append(pat)
        elif pat == "F[1]":
            kept = {b for b in ext_bases if b.startswith("F[1,")}
            if kept:
                for g in (1, 2, 3):
                    cand = f"F[1, {{{g}}}]"
                    if cand not in kept:
                        out.append(cand)
            else:
                out.append(pat)
        elif pat == "F[2]":
            kept = {b for b in ext_bases if b.startswith("F[2,")}
            if kept:
                for g in (1, 2, 3):
                    cand = f"F[2, {{{g}}}]"
                    if cand not in kept:
                        out.append(cand)
            else:
                out.append(pat)
        elif pat == "F[3]":
            kept = {b for b in ext_bases if b.startswith("F[3,")}
            if kept:
                for g in (1, 2, 3):
                    cand = f"F[3, {{{g}}}]"
                    if cand not in kept:
                        out.append(cand)
            else:
                out.append(pat)
        elif pat == "F[4]":
            kept = {b for b in ext_bases if b.startswith("F[4,")}
            if kept:
                for g in (1, 2, 3):
                    cand = f"F[4, {{{g}}}]"
                    if cand not in kept:
                        out.append(cand)
            else:
                out.append(pat)
        elif pat in ext_bases:
            continue
        else:
            out.append(pat)
    return out


def _default_model_exclusions(model: str, ins: list[str], outs: list[str], nf: int | None) -> tuple[str, str]:
    ext_bases = {_PARTICLE_MAP[p].lstrip("-") for p in ins + outs}
    if model == "qed":
        fa_model = "{SM, UnitarySM}"
        excl = _refine_exclusions(
            ["S[_]", "V[2]", "V[3]", "V[5]", "U[_]", "F[1]", "F[3]", "F[4]", "F[2, {2}]", "F[2, {3}]"],
            ext_bases,
        )
        return fa_model, "{" + ", ".join(excl) + "}"
    if model == "qed-all":
        fa_model = "{SM, UnitarySM}"
        excl = _refine_exclusions(
            ["S[_]", "V[2]", "V[3]", "V[5]", "U[_]", "F[1]", "F[3]", "F[4]"],
            ext_bases,
        )
        return fa_model, "{" + ", ".join(excl) + "}"
    if model == "qcd":
        fa_model = "{SM, SMQCD}"
        nf_val = 1 if nf is None else nf
        if not (0 <= nf_val <= 6):
            raise ValueError(f"--nf 必须在 0..6 之间，收到: {nf_val}")
        # 严格保留 V[5] 胶子与 U[5] QCD 鬼场，只排除电弱玻色子、电弱鬼场与轻子
        base = ["S[_]", "V[1]", "V[2]", "V[3]", "U[1]", "U[2]", "U[3]", "U[4]", "F[1]", "F[2]"]
        excl = _refine_exclusions(base, ext_bases)
        active_quarks = set(_QUARK_ORDER[:nf_val]) | {b for b in ext_bases if b in _QUARK_ORDER}
        for qf in _QUARK_ORDER:
            if qf not in active_quarks:
                excl.append(qf)
        return fa_model, "{" + ", ".join(excl) + "}"
    if model == "ew":
        return "{SM, SMQCD}", "{V[5], U[5]}"
    if model == "sm":
        return "{SM, SMQCD}", "{}"
    raise ValueError(f"不支持的模型: {model}（可选: {', '.join(VALID_MODELS)}）")


_default_1loop_exclusions = _default_model_exclusions


def _qft_check_process(out, pos, opt):
    """qft check-process "e-,e+->mu-,mu+" [--model qed|qed-all|qcd|ew|sm] [--order ...] [--loops L]"""
    proc_spec = str(opt.get("process") or (pos[0] if pos else "")).strip()
    if not proc_spec:
        raise ValueError(
            '用法: qft check-process "e-,e+->mu-,mu+" [--model qed|qed-all|qcd|ew|sm] [--order "e^2"|LO|NLO] [--loops L]'
        )
    raw_model = opt.get("model")
    model = "sm" if (raw_model is None or raw_model is True) else str(raw_model).lower()
    order_spec = None
    if opt.get("order") is not None and opt.get("order") is not True:
        order_spec = str(opt["order"]).strip()
    loops_opt = None
    if opt.get("loops") is not None and opt.get("loops") is not True:
        ls = str(opt["loops"]).strip()
        if not ls.lstrip("-").isdigit():
            raise ValueError(f"--loops 必须是非负整数，收到: {ls!r}")
        loops_opt = int(ls)
    force = bool(opt.get("force"))

    res = check_process_rules(proc_spec, model=model, order_spec=order_spec, loops_opt=loops_opt, force=force)
    ord_tail = f" (L = {res['loops']})" if res["loops"] is not None else f" (通式: {res['allowed_order_formula']})"
    lines = [
        f"[check-process] 过程: {res['process']} ({' + '.join(res['in_particles'])} -> {' + '.join(res['out_particles'])}) | 模型: {res['model']}",
        f"  判定: {'允许 (POSSIBLE)' if res['possible'] else '禁戒 (FORBIDDEN)'}",
        f"  微扰阶/圈数: {res['order']}{ord_tail}",
    ]
    if res["onshell_decay_allowed"] is not None:
        lines.append(
            f"  在壳衰变运动学: {'允许' if res['onshell_decay_allowed'] else '禁戒（离壳顶点/子过程仍可存在）'}"
        )
    chk_s = " | ".join(f"{k}={v}" for k, v in res["checks"].items())
    lines.append(f"  守恒律检查: {chk_s}")
    for r in res["reasons"]:
        lines.append(f"  禁戒原因: {r}")
    for n in res["notes"]:
        lines.append(f"  注: {n}")

    payload = {**res, "result": "POSSIBLE" if res["possible"] else "FORBIDDEN"}
    return _emit_or_json(out, payload, lines)


def _qft_fc_tree(out, pos, opt):
    """qft fc-tree --process "u,ubar->g,g" [--model qcd|qed|qed-all|ew|sm] [--nf N] [--gauge feynman|rxi] [--pol-sum physical|covariant] [--emit-wls PATH] [--wl-result JSON]"""
    proc_spec = str(opt.get("process") or (pos[0] if pos else "")).strip()
    ins, outs = _parse_process_spec(proc_spec)
    raw_model = opt.get("model")
    model = "qcd" if (raw_model is None or raw_model is True) else str(raw_model).lower()
    nf_val = None
    if opt.get("nf") is not None and opt.get("nf") is not True:
        nf_s = str(opt["nf"]).strip()
        if not nf_s.isdigit():
            raise ValueError(f"--nf 必须是 0..6 的整数，收到: {nf_s!r}")
        nf_val = int(nf_s)
    gauge_mode, gauge_rule_wl = _parse_gauge_opt(opt)
    raw_ps = opt.get("pol-sum", "physical")
    pol_sum = "physical" if (raw_ps is None or raw_ps is True) else str(raw_ps).strip().lower()
    if pol_sum not in ("physical", "covariant"):
        raise ValueError(f"不支持的 --pol-sum 模式: {pol_sum}（可选: physical / covariant）")

    fa_model, excl_wl = _default_model_exclusions(model, ins, outs, nf_val)

    in_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in ins) + "}"
    out_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in outs) + "}"
    proc_wl = f"{in_wl} -> {out_wl}"
    n_in = len(ins)
    n_out = len(outs)
    in_moms, out_moms = _external_momenta(n_in, n_out)
    all_moms = in_moms + out_moms
    ext_specs = [(m, _PARTICLE_MAP[p]) for m, p in zip(in_moms, ins)] + [
        (m, _PARTICLE_MAP[p]) for m, p in zip(out_moms, outs)
    ]
    massless_gauge_moms = [m for m, fa in ext_specs if fa in ("V[1]", "V[5]")]
    n_ext_gluons = sum(1 for _, fa in ext_specs if fa == "V[5]")
    on_shell_massless_wl = "\n".join(
        f"With[{{mkSPf = mkSP}}, mkSPf[{m}, {m}] = 0];" for m in massless_gauge_moms
    )
    pol_lines = []
    for mom, fa in ext_specs:
        if fa in ("V[1]", "V[5]"):
            if pol_sum == "covariant":
                pol_lines.append(f"mkSq = mkDoPol[mkSq, {mom}, 0];")
            else:
                candidates = [m for m in massless_gauge_moms if m != mom]
                if not candidates:
                    candidates = [m for m in all_moms if m != mom]
                ref = candidates[0] if candidates else "0"
                pol_lines.append(f"mkSq = mkDoPol[mkSq, {mom}, {ref}];")
        elif fa in ("V[2]", "V[3]", "-V[3]"):
            pol_lines.append(f"mkSq = mkDoPol[mkSq, {mom}];")
    pol_code = "\n".join(pol_lines) if pol_lines else "(* no external vector bosons *)"

    wls = f'''(* mathkit qft fc-tree -- PURE ASCII ONLY *)
(* Unified convention: iM (PreFactor->1), gauge={gauge_mode}, pol_sum={pol_sum}, Dimension->4, SUNSimplify TimeConstrained->900 *)
{_wls_hep_loader(need_fa=True)}
mkContract = Symbol["FeynCalc`Contract"];
mkDiracSimp = Symbol["FeynCalc`DiracSimplify"];
mkSUNSimp = Symbol["FeynCalc`SUNSimplify"];
mkDoPol = Symbol["FeynCalc`DoPolarizationSums"];
mkFermSpin = Symbol["FeynCalc`FermionSpinSum"];
mkCC = Symbol["FeynCalc`ComplexConjugate"];
mkFCFAConvert = Symbol["FeynCalc`FCFAConvert"];
mkClearSP = Symbol["FeynCalc`FCClearScalarProducts"];
mkSP = Symbol["FeynCalc`ScalarProduct"];
mkCreateTopologies = Symbol["FeynArts`CreateTopologies"];
mkInsertFields = Symbol["FeynArts`InsertFields"];
mkInsertLevel = Symbol["FeynArts`InsertionLevel"];
mkExcludeParticles = Symbol["FeynArts`ExcludeParticles"];
mkCreateFeynAmp = Symbol["FeynArts`CreateFeynAmp"];
mkTruncated = Symbol["FeynArts`Truncated"];
mkPreFactor = Symbol["FeynArts`PreFactor"];
mkGaugeRules = Symbol["FeynArts`GaugeRules"];
mkModel = Symbol["FeynArts`Model"];
mkGenModel = Symbol["FeynArts`GenericModel"];
mkInMom = Symbol["FeynCalc`IncomingMomenta"];
mkOutMom = Symbol["FeynCalc`OutgoingMomenta"];
mkUndoChiral = Symbol["FeynCalc`UndoChiralSplittings"];
mkDropSumOver = Symbol["FeynCalc`DropSumOver"];
mkSMPOpt = Symbol["FeynCalc`SMP"];
mkChangeDimOpt = Symbol["FeynCalc`ChangeDimension"];

mkClearSP[];
{on_shell_massless_wl}
mkTops = mkCreateTopologies[0, {n_in} -> {n_out}];
mkDiags = mkInsertFields[mkTops, ToExpression[{_wl_str(proc_wl)}],
  mkInsertLevel -> ToExpression["{{Particles}}"],
  mkModel -> ToExpression[{_wl_str(fa_model)}],
  mkGenModel -> ToExpression["{{Lorentz}}"],
  mkExcludeParticles -> ToExpression[{_wl_str(excl_wl)}]];
mkAmps = mkCreateFeynAmp[mkDiags, mkTruncated -> False, mkPreFactor -> 1, mkGaugeRules -> {gauge_rule_wl}];
If[Length[mkAmps] === 0,
  mkClearSP[];
  mkPayload = <|"ok" -> False, "error" -> "NO_DIAGRAMS_GENERATED", "process" -> "{proc_spec}", "model" -> "{model}", "n_diagrams" -> 0, "amplitude_convention" -> "iM", "gauge" -> "{gauge_mode}", "pol_sum" -> "{pol_sum}"|>;
  mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
  mkOut = Environment["WL_OUT"];
  If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
  Print["{JSON_BEGIN}"];
  Print[mkJson];
  Print["{JSON_END}"];
  Exit[2]];
mkFC = mkFCFAConvert[mkAmps,
  mkInMom -> {{{", ".join(in_moms)}}},
  mkOutMom -> {{{", ".join(out_moms)}}},
  mkUndoChiral -> True,
  mkDropSumOver -> True,
  mkSMPOpt -> True,
  mkChangeDimOpt -> 4,
  List -> False];
mkAmp = Total[If[ListQ[mkFC], mkFC, {{mkFC}}]];
mkSq = mkAmp * mkCC[mkAmp];
mkSq = mkFermSpin[mkSq];
{pol_code}
mkSq = mkDiracSimp[mkContract[mkSq]];
mkSq = mkSUNSimp[mkSq, TimeConstrained -> 900];
mkFreeD = FreeQ[mkSq, D];

mkPayload = <|
  "ok" -> mkFreeD,
  "process" -> "{proc_spec}",
  "model" -> "{model}",
  "amplitude_convention" -> "iM",
  "gauge" -> "{gauge_mode}",
  "pol_sum" -> "{pol_sum}",
  "n_diagrams" -> Length[mkAmps],
  "expr_wl" -> ToString[mkSq, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkSq]], ""]],
  "free_of_d" -> mkFreeD,
  "shadow_contract" -> Context[Evaluate[mkContract]]
|>;
mkClearSP[];
mkJson = ExportString[mkPayload, "RawJSON", "Compact" -> True];
mkOut = Environment["WL_OUT"];
If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
Print["{JSON_BEGIN}"];
Print[mkJson];
Print["{JSON_END}"];
Exit[If[mkFreeD, 0, 4]];
'''
    _assert_ascii_wls(wls)
    post = None
    if pol_sum == "covariant" and n_ext_gluons >= 2:
        def _post_tree(payload: dict) -> dict:
            payload["warning"] = (
                "协变极化求和 (-g^{μν}) 在外线胶子数 >= 2 时未扣除 Faddeev–Popov 外线鬼场贡献，"
                "结果可能含非物理极化；建议改用默认 --pol-sum physical"
            )
            return payload
        post = _post_tree
    return _fc_run_or_emit(out, wls, opt, "fc-tree", postprocess=post)


def _qft_fc_1loop(out, pos, opt):
    """qft fc-1loop --process "a->a" [--model qed|qed-all|qcd|sm] [--nf N] [--gauge feynman|rxi] [--kinematics ...] [--mandelstam ...] [--diagrams ...] [--split uvir|combined] [--scheme msbar|ms|none]"""
    proc_spec = str(opt.get("process") or (pos[0] if pos else "")).strip()
    if not proc_spec:
        raise ValueError(
            '用法: qft fc-1loop --process "a->a" [--model qed|qed-all|qcd|sm] [--nf 1] '
            '[--gauge feynman|rxi] [--kinematics "p^2=0"] [--mandelstam "s,t,u:m,m,0,0"] [--diagrams "1-2"] '
            '[--split uvir|combined] [--scheme msbar|ms|none] [--emit-wls path|-]'
        )
    ins, outs = _parse_process_spec(proc_spec)

    # 若未显式指定 --model，含胶子或夸克时默认 qcd，否则 qed
    raw_model = opt.get("model")
    if raw_model is None or raw_model is True:
        has_qcd = any(_PARTICLE_MAP[p].lstrip("-") in ("V[5]",) or _PARTICLE_MAP[p].lstrip("-") in _QUARK_ORDER for p in ins + outs)
        model = "qcd" if has_qcd else "qed"
    else:
        model = str(raw_model).lower()

    nf_val = None
    if opt.get("nf") is not None and opt.get("nf") is not True:
        nf_s = str(opt["nf"]).strip()
        if not nf_s.isdigit():
            raise ValueError(f"--nf 必须是 0..6 的整数，收到: {nf_s!r}")
        nf_val = int(nf_s)

    gauge_mode, gauge_rule_wl = _parse_gauge_opt(opt)
    fa_model, excl_wl = _default_1loop_exclusions(model, ins, outs, nf_val)
    if opt.get("exclude") is not None and opt.get("exclude") is not True:
        raw_excl = str(opt["exclude"]).strip()
        if any(ord(c) > 127 for c in raw_excl) or not preflight_wls(raw_excl)["ok"]:
            raise ValueError(f"--exclude 语法或编码非法: {raw_excl!r}")
        excl_wl = raw_excl

    split_mode = str(opt.get("split", "uvir")).lower()
    if split_mode not in ("uvir", "combined"):
        raise ValueError(f"不支持的 --split 模式: {split_mode}（可选: uvir / combined）")
    use_split = split_mode != "combined"

    scheme = str(opt.get("scheme", "msbar")).lower()
    if scheme not in ("msbar", "ms", "none"):
        raise ValueError(f"不支持的 --scheme 模式: {scheme}（可选: msbar / ms / none）")

    n_in, n_out = len(ins), len(outs)
    in_moms, out_moms = _external_momenta(n_in, n_out)

    loop_mom = str(opt.get("loop-mom", "q")).strip() if opt.get("loop-mom") is not True else "q"
    if not _IDENT_RE.match(loop_mom):
        raise ValueError(f"非法圈动量变量名: {loop_mom!r}")
    if loop_mom in in_moms + out_moms:
        raise ValueError(f"圈动量 {loop_mom!r} 不能与外动量 {in_moms + out_moms} 重名")

    mandel_wl = ""
    if opt.get("mandelstam") is not None and opt.get("mandelstam") is not True:
        mandel_wl = _parse_mandelstam_wl(str(opt["mandelstam"]), in_moms, out_moms)

    kin_wl = ""
    kin_rules: list[str] = []
    if opt.get("kinematics") is not None and opt.get("kinematics") is not True:
        kin_wl, kin_rules = _parse_kinematics_wl(str(opt["kinematics"]))

    slice_idx: list[int] | None = None
    if opt.get("diagrams") is not None and opt.get("diagrams") is not True:
        slice_idx = _parse_diagram_slice(str(opt["diagrams"]))

    excl_tops = []
    if not opt.get("keep-tadpoles"):
        excl_tops.append("Tadpoles")
    if not opt.get("keep-wf"):
        excl_tops.append("WFCorrections")
    excl_tops_wl = "{" + ", ".join(excl_tops) + "}"

    if opt.get("no-truncate"):
        truncated = False
    elif opt.get("truncated"):
        truncated = True
    else:
        truncated = (n_in == 1 and n_out == 1)

    in_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in ins) + "}"
    out_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in outs) + "}"
    proc_wl = f"{in_wl} -> {out_wl}"
    kin_list_wl = "{" + ", ".join(_wl_str(r) for r in kin_rules) + "}"
    pax_fn_name = "FeynCalc`PaXEvaluateUVIRSplit" if use_split else "FeynCalc`PaXEvaluate"
    eps_sym_name = "FeynCalc`EpsilonUV" if use_split else "FeynCalc`Epsilon"
    slice_wl = "All" if slice_idx is None else ("{" + ", ".join(str(i) for i in slice_idx) + "}")

    if use_split and scheme == "msbar":
        renorm_block = '''mkCT = If[mkUV1 === 0, 0, -mkUV1 * (1/mkEpsUV - EulerGamma + Log[4 Pi])];
mkRenFin = If[mkUV1 === 0, mkFinite,
  TimeConstrained[Simplify[mkFinite + mkUV1 * (EulerGamma - Log[4 Pi]), Assumptions -> {mkScaleMu > 0}], 15,
    mkFinite + mkUV1 * (EulerGamma - Log[4 Pi])]];'''
        ct_str = "ToString[mkCT, InputForm]"
        renfin_str = "ToString[mkRenFin, InputForm]"
    elif use_split and scheme == "ms":
        renorm_block = '''mkCT = If[mkUV1 === 0, 0, -mkUV1 / mkEpsUV];
mkRenFin = mkFinite;'''
        ct_str = "ToString[mkCT, InputForm]"
        renfin_str = "ToString[mkRenFin, InputForm]"
    else:
        renorm_block = 'mkCT = ""; mkRenFin = "";'
        ct_str = '""'
        renfin_str = '""'

    wls = f'''(* mathkit qft fc-1loop -- PURE ASCII ONLY *)
(* Safety: PreFactor->1 prevents double-counting 1/(2 Pi)^4 with PaXImplicitPrefactor;
   U[5] QCD ghost is preserved for --model qcd; FCClearScalarProducts isolates kinematics. *)
{_wls_hep_loader(need_fa=True, need_pax=True)}
mkContract = Symbol["FeynCalc`Contract"];
mkTID = Symbol["FeynCalc`TID"];
mkToPaVe = Symbol["FeynCalc`ToPaVe"];
mkDiracSimp = Symbol["FeynCalc`DiracSimplify"];
mkSUNSimp = Symbol["FeynCalc`SUNSimplify"];
mkSUNDelta = Symbol["FeynCalc`SUNDelta"];
mkSUNTF = Symbol["FeynCalc`SUNTF"];
mkSUNF = Symbol["FeynCalc`SUNF"];
mkClearSP = Symbol["FeynCalc`FCClearScalarProducts"];
mkSP = Symbol["FeynCalc`ScalarProduct"];
mkSetMandelstam = Symbol["FeynCalc`SetMandelstam"];
mkScaleMu = Symbol["FeynCalc`ScaleMu"];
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
mkFCFAConvert = Symbol["FeynCalc`FCFAConvert"];
mkInMom = Symbol["FeynCalc`IncomingMomenta"];
mkOutMom = Symbol["FeynCalc`OutgoingMomenta"];
mkLoopMom = Symbol["FeynCalc`LoopMomenta"];
mkChangeDimOpt = Symbol["FeynCalc`ChangeDimension"];
mkUndoChiral = Symbol["FeynCalc`UndoChiralSplittings"];
mkDropSumOver = Symbol["FeynCalc`DropSumOver"];
mkSMPOpt = Symbol["FeynCalc`SMP"];
mkCreateTopologies = Symbol["FeynArts`CreateTopologies"];
mkExcludeTops = Symbol["FeynArts`ExcludeTopologies"];
mkInsertFields = Symbol["FeynArts`InsertFields"];
mkInsertLevel = Symbol["FeynArts`InsertionLevel"];
mkModel = Symbol["FeynArts`Model"];
mkGenModel = Symbol["FeynArts`GenericModel"];
mkExcludeParticles = Symbol["FeynArts`ExcludeParticles"];
mkCreateFeynAmp = Symbol["FeynArts`CreateFeynAmp"];
mkTruncated = Symbol["FeynArts`Truncated"];
mkPreFactor = Symbol["FeynArts`PreFactor"];
mkGaugeRules = Symbol["FeynArts`GaugeRules"];

mkEmitAndExit[assoc_, code_Integer] := Module[{{js, outP}},
  mkClearSP[];
  js = ExportString[assoc, "RawJSON", "Compact" -> True];
  outP = Environment["WL_OUT"];
  If[StringQ[outP] && outP =!= "", Export[outP, js, "Text"]];
  Print["{JSON_BEGIN}"];
  Print[js];
  Print["{JSON_END}"];
  Exit[code]];

mkClearSP[];
{mandel_wl}
{kin_wl}

mkTops = mkCreateTopologies[1, {n_in} -> {n_out},
  mkExcludeTops -> ToExpression[{_wl_str(excl_tops_wl)}]];
mkDiags = mkInsertFields[mkTops, ToExpression[{_wl_str(proc_wl)}],
  mkInsertLevel -> ToExpression["{{Particles}}"],
  mkModel -> ToExpression[{_wl_str(fa_model)}],
  mkGenModel -> ToExpression["{{Lorentz}}"],
  mkExcludeParticles -> ToExpression[{_wl_str(excl_wl)}]];
mkAmps = mkCreateFeynAmp[mkDiags, mkTruncated -> {str(truncated)}, mkPreFactor -> 1, mkGaugeRules -> {gauge_rule_wl}];
mkFCList = mkFCFAConvert[mkAmps,
  mkInMom -> {{{", ".join(in_moms)}}},
  mkOutMom -> {{{", ".join(out_moms)}}},
  mkLoopMom -> {{{loop_mom}}},
  mkChangeDimOpt -> D,
  mkUndoChiral -> True,
  mkDropSumOver -> True,
  mkSMPOpt -> True,
  mkContract -> True,
  List -> True];
If[! ListQ[mkFCList], mkFCList = If[mkFCList === 0 || mkFCList === Null, {{}}, {{mkFCList}}]];
mkNDiags = Length[mkFCList];
If[mkNDiags === 0,
  mkEmitAndExit[<|"ok" -> False, "error" -> "NO_DIAGRAMS_GENERATED", "process" -> "{proc_spec}", "model" -> "{model}", "n_diagrams" -> 0|>, 2]];

mkSlice = {slice_wl};
mkIdx = If[mkSlice === All, Range[mkNDiags], Select[mkSlice, 1 <= # <= mkNDiags &]];
If[mkIdx === {{}},
  mkEmitAndExit[<|"ok" -> False, "error" -> "EMPTY_DIAGRAM_SLICE", "process" -> "{proc_spec}", "model" -> "{model}", "n_diagrams" -> mkNDiags|>, 2]];

mkMom = ToExpression[{_wl_str(loop_mom)}];
mkTidList = Table[
  mkToPaVe[mkTID[mkSUNSimp[mkDiracSimp[mkContract[mkFCList[[mkI]]]], TimeConstrained -> 900], mkMom, mkPaVeOpt -> True], mkMom],
  {{mkI, mkIdx}}];
mkTidTotal = Total[mkTidList];

mkPax = mkPaxFn[mkTidTotal, mkPrefOpt -> 1/(2 Pi)^(4 - 2 mkEpsAll), mkC0Opt -> True, mkD0Opt -> True];
mkPax4 = mkExplicit[mkChangeDim[mkFCReplaceD[mkPax, D -> 4 - 2 mkEpsSym], 4]];

{_wls_pole_helpers()}
mkUV1 = mkPoleCoeff[mkPax4, mkEpsSym, -1];
mkHasColor = ! FreeQ[mkUV1, mkSUNDelta] || ! FreeQ[mkUV1, mkSUNTF] || ! FreeQ[mkUV1, mkSUNF];
mkUV1 = If[mkHasColor,
  TimeConstrained[Factor[mkSUNSimp[mkUV1, TimeConstrained -> 900]], 30, mkUV1],
  TimeConstrained[Simplify[mkUV1, Assumptions -> {{mkScaleMu > 0}}], 20, mkUV1]];
mkIR2 = {"mkPoleCoeff[mkPax4, mkEpsIR, -2]" if use_split else "mkPoleCoeff[mkPax4, mkEpsAll, -2]"};
mkIR1 = {"mkPoleCoeff[mkPax4, mkEpsIR, -1]" if use_split else "0"};
mkFinite = mkFinitePart[mkPax4, {{mkEpsUV, mkEpsIR, mkEpsAll}}];
mkFinite = TimeConstrained[Simplify[mkFinite, Assumptions -> {{mkScaleMu > 0}}], 15, mkFinite];
{renorm_block}

mkFreeOk = FreeQ[mkUV1, mkEpsAll] && FreeQ[mkUV1, mkEpsUV] && FreeQ[mkUV1, mkEpsIR] && FreeQ[mkUV1, D] &&
           FreeQ[mkFinite, mkEpsAll] && FreeQ[mkFinite, mkEpsUV] && FreeQ[mkFinite, mkEpsIR] && FreeQ[mkFinite, D];
mkFinOk = FreeQ[mkUV1, Indeterminate | ComplexInfinity | DirectedInfinity] &&
          FreeQ[mkFinite, Indeterminate | ComplexInfinity | DirectedInfinity];
mkOk = TrueQ[mkFreeOk] && TrueQ[mkFinOk];

mkPayload = <|
  "ok" -> mkOk,
  "mode" -> "{split_mode}",
  "scheme" -> "{scheme}",
  "process" -> "{proc_spec}",
  "model" -> "{model}",
  "amplitude_convention" -> "iM",
  "gauge" -> "{gauge_mode}",
  "measure" -> "mu^(4-D) * Integral(d^D q / (2*pi)^D)",
  "msbar_delta" -> "1/eps - EulerGamma + log(4*pi)",
  "n_diagrams" -> mkNDiags,
  "n_diagrams_selected" -> Length[mkIdx],
  "kinematics" -> {kin_list_wl},
  "uv_pole" -> ToString[mkUV1, InputForm],
  "ir_pole_2" -> ToString[mkIR2, InputForm],
  "ir_pole_1" -> ToString[mkIR1, InputForm],
  "finite_part" -> ToString[mkFinite, InputForm],
  "msbar_counterterm" -> {ct_str},
  "msbar_finite" -> {renfin_str},
  "pax_raw" -> ToString[mkPax4, InputForm],
  "latex" -> Quiet[Check[ToString[TeXForm[mkUV1]], ""]],
  "free_of_eps_and_d" -> TrueQ[mkFreeOk],
  "finite_check" -> TrueQ[mkFinOk],
  "shadow_contract" -> Context[Evaluate[mkContract]]
|>;
mkEmitAndExit[mkPayload, Which[! TrueQ[mkFinOk], 5, ! TrueQ[mkFreeOk], 4, True, 0]];
'''
    _assert_ascii_wls(wls)
    return _fc_run_or_emit(out, wls, opt, "fc-1loop")


def _qft_fc_diag(out, pos, opt):
    """qft fc-diag --process "u,ubar->u,ubar" [--model qed|qed-all|qcd|ew|sm] [--order "g_s^2*e^2"|LO|NLO|NNLO] [--loops L] [--paint] [--out PATH]"""
    proc_spec = str(opt.get("process") or (pos[0] if pos else "")).strip()
    if not proc_spec:
        raise ValueError(
            '用法: qft fc-diag --process "u,ubar->u,ubar" [--model qed|qed-all|qcd|ew|sm] '
            '[--order "g_s^2*e^2"|LO|NLO|NNLO] [--loops L] [--nf N] [--diagrams "1-8"] '
            '[--paint] [--out diag.png|diag.pdf|diag.svg|diag.tex] [--emit-wls path|-]'
        )
    ins, outs = _parse_process_spec(proc_spec)

    raw_model = opt.get("model")
    if raw_model is None or raw_model is True:
        model = default_model_for_process(ins, outs)
    else:
        model = str(raw_model).lower()
    if model not in VALID_MODELS:
        raise ValueError(f"不支持的模型: {model}（可选: {', '.join(VALID_MODELS)}）")

    order_spec = None
    if opt.get("order") is not None and opt.get("order") is not True:
        order_spec = str(opt["order"]).strip()
    loops_opt = None
    if opt.get("loops") is not None and opt.get("loops") is not True:
        ls = str(opt["loops"]).strip()
        if not ls.lstrip("-").isdigit():
            raise ValueError(f"--loops 必须是非负整数，收到: {ls!r}")
        loops_opt = int(ls)
    force = bool(opt.get("force"))

    pre = check_process_rules(proc_spec, model=model, order_spec=order_spec, loops_opt=loops_opt, force=force)
    if order_spec is None and loops_opt is None:
        ord_info = parse_perturbation_order(None, len(ins) + len(outs), model, None, force=force, default_relative=True)
    else:
        ord_info = pre["order_info"]

    nf_val = None
    if opt.get("nf") is not None and opt.get("nf") is not True:
        nf_s = str(opt["nf"]).strip()
        if not nf_s.isdigit():
            raise ValueError(f"--nf 必须是 0..6 的整数，收到: {nf_s!r}")
        nf_val = int(nf_s)

    gauge_mode, gauge_rule_wl = _parse_gauge_opt(opt)
    fa_model, excl_wl = _default_model_exclusions(model, ins, outs, nf_val)
    if opt.get("exclude") is not None and opt.get("exclude") is not True:
        raw_excl = str(opt["exclude"]).strip()
        if any(ord(c) > 127 for c in raw_excl) or not preflight_wls(raw_excl)["ok"]:
            raise ValueError(f"--exclude 语法或编码非法: {raw_excl!r}")
        excl_wl = raw_excl

    # 守恒律 / 模型 / Furry 定理 / 阶数奇偶性硬禁戒时，毫秒级直接短路返回
    has_emit = opt.get("emit-wls") is not None and opt.get("emit-wls") is not True
    has_wl_res = opt.get("wl-result") is not None and opt.get("wl-result") is not True
    if not pre["possible"] and not has_emit and not has_wl_res:
        payload = {
            "ok": True,
            "mode": "fc-diag",
            "process": proc_spec,
            "model": model,
            "amplitude_convention": "iM",
            "gauge": gauge_mode,
            "requested_order": ord_info["order_str"],
            "loops": ord_info["loops"],
            "possible": False,
            "n_diagrams": 0,
            "n_diagrams_total": 0,
            "n_diagrams_matched": 0,
            "order_breakdown": {},
            "diagrams": [],
            "paint_files": [],
            "painted_count": 0,
            "higher_order_hint": None,
            "onshell_decay_allowed": pre["onshell_decay_allowed"],
            "reasons": pre["reasons"],
            "notes": pre["notes"],
            "conservation": pre,
            "result": "FORBIDDEN",
        }
        return _emit_or_json(out, payload, _format_fc_diag_lines(payload))

    max_probe = 2
    if opt.get("max-loop-probe") is not None and opt.get("max-loop-probe") is not True:
        mp_s = str(opt["max-loop-probe"]).strip()
        if not mp_s.isdigit():
            raise ValueError(f"--max-loop-probe 必须是 0..3 的整数，收到: {mp_s!r}")
        max_probe = min(3, max(0, int(mp_s)))

    excl_tops = []
    if not opt.get("keep-tadpoles"):
        excl_tops.append("Tadpoles")
    if not opt.get("keep-wf"):
        excl_tops.append("WFCorrections")
    excl_tops_wl = "{" + ", ".join(excl_tops) + "}"

    slice_idx: list[int] | None = None
    if opt.get("diagrams") is not None and opt.get("diagrams") is not True:
        slice_idx = _parse_diagram_slice(str(opt["diagrams"]))
    slice_wl = "All" if slice_idx is None else ("{" + ", ".join(str(i) for i in slice_idx) + "}")

    out_opt = opt.get("out")
    do_paint = bool(opt.get("paint")) or (out_opt is not None and out_opt is not True)
    extra_env: dict[str, str] | None = None
    cols = int(opt.get("cols", 4)) if str(opt.get("cols", "")).isdigit() else 4
    rows = int(opt.get("rows", 4)) if str(opt.get("rows", "")).isdigit() else 4
    dpi = int(opt.get("dpi", 300)) if str(opt.get("dpi", "")).isdigit() else 300
    max_paint = int(opt.get("max-paint", 32)) if str(opt.get("max-paint", "")).isdigit() else 32
    cols = max(1, cols)
    rows = max(1, rows)
    dpi = max(72, dpi)
    max_paint = max(1, max_paint)

    if do_paint:
        if out_opt is not None and out_opt is not True:
            paint_path = Path(str(out_opt)).resolve()
        else:
            paint_path = (Path.cwd() / "feynman_diag.png").resolve()
        ext = paint_path.suffix.lower()
        if ext not in (".png", ".pdf", ".svg", ".tex"):
            raise ValueError(f"--out 仅支持 .png / .pdf / .svg / .tex，收到: {paint_path.name}")
        extra_env = {"WL_PAINT_OUT": str(paint_path)}

    in_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in ins) + "}"
    out_wl = "{" + ", ".join(_PARTICLE_MAP[p] for p in outs) + "}"
    proc_wl = f"{in_wl} -> {out_wl}"
    n_in, n_out = len(ins), len(outs)

    ord_kind = ord_info["kind"]
    target_l = -1 if ord_info["loops"] is None else int(ord_info["loops"])
    target_gs = -1 if ord_info["gs_pow"] is None else int(ord_info["gs_pow"])
    target_el = -1 if ord_info["e_pow"] is None else int(ord_info["e_pow"])
    rel_offset = 0 if ord_info["offset"] is None else int(ord_info["offset"])
    max_cap = 3 if not force else max(3, target_l)

    paint_block = ""
    if do_paint:
        paint_block = f'''mkPaintFiles = {{}};
mkPaintedCount = 0;
If[Length[mkMatchIdx] > 0,
  mkPaintOut = Environment["WL_PAINT_OUT"];
  If[StringQ[mkPaintOut] && mkPaintOut =!= "",
    mkSlice = {slice_wl};
    mkPaintPool = If[mkSlice === All, mkMatchIdx, mkMatchIdx[[Select[mkSlice, 1 <= # <= Length[mkMatchIdx] &]]]];
    mkPaintIdx = Take[mkPaintPool, UpTo[{max_paint}]];
    If[Length[mkPaintIdx] > 0,
      mkPaintDir = DirectoryName[mkPaintOut];
      If[mkPaintDir =!= "" && ! DirectoryQ[mkPaintDir],
        CreateDirectory[mkPaintDir, CreateIntermediateDirectories -> True]];
      mkSubDiags = mkDiagramExtract[mkDiags, mkPaintIdx];
      mkG = mkPaint[mkSubDiags, mkColsRows -> {{{cols}, {rows}}}, mkNumbering -> mkSimple, mkAutoEdit -> False, DisplayFunction -> Identity];
      mkExt = ToLowerCase[FileExtension[mkPaintOut]];
      mkBase = FileBaseName[mkPaintOut];
      If[mkExt === "tex",
        Export[mkPaintOut, mkG, "TeX"];
        If[FileExistsQ[mkPaintOut], AppendTo[mkPaintFiles, mkPaintOut]];
        mkSty = FileNameJoin[{{FeynCalc`$FeynArtsDirectory, "feynarts.sty"}}];
        If[FileExistsQ[mkSty],
          mkStyDst = FileNameJoin[{{mkPaintDir, "feynarts.sty"}}];
          CopyFile[mkSty, mkStyDst, OverwriteTarget -> True];
          If[FileExistsQ[mkStyDst], AppendTo[mkPaintFiles, mkStyDst]]];
        mkMainTex = FileNameJoin[{{mkPaintDir, mkBase <> "-main.tex"}}];
        mkWrap = StringJoin[
          "\\\\documentclass[11pt]{{article}}\\n",
          "\\\\usepackage{{feynarts}}\\n",
          "\\\\usepackage{{pstricks}}\\n",
          "\\\\usepackage{{pst-node}}\\n",
          "\\\\usepackage{{pst-coil}}\\n",
          "\\\\usepackage{{pst-grad}}\\n",
          "\\\\usepackage{{pst-tools}}\\n",
          "\\\\usepackage[margin=2cm]{{geometry}}\\n",
          "\\\\pagestyle{{empty}}\\n",
          "\\\\begin{{document}}\\n\\\\begin{{center}}\\n",
          "\\\\input{{" <> FileNameTake[mkPaintOut] <> "}}\\n",
          "\\\\end{{center}}\\n\\\\end{{document}}\\n"];
        Export[mkMainTex, mkWrap, "Text"];
        If[FileExistsQ[mkMainTex], AppendTo[mkPaintFiles, mkMainTex]],
        mkGfx = Show[mkG];
        mkSheets = If[Head[mkGfx] === List, mkGfx, {{mkGfx}}];
        If[mkExt === "png",
          Export[mkPaintOut, First[mkSheets], ImageResolution -> {dpi}],
          Export[mkPaintOut, First[mkSheets]]];
        If[FileExistsQ[mkPaintOut], AppendTo[mkPaintFiles, mkPaintOut]];
        If[Length[mkSheets] > 1,
          Do[
            mkShPath = FileNameJoin[{{mkPaintDir, mkBase <> "-" <> ToString[mkSi] <> "." <> mkExt}}];
            If[mkExt === "png",
              Export[mkShPath, mkSheets[[mkSi]], ImageResolution -> {dpi}],
              Export[mkShPath, mkSheets[[mkSi]]]];
            If[FileExistsQ[mkShPath], AppendTo[mkPaintFiles, mkShPath]],
            {{mkSi, Length[mkSheets]}}]]];
      mkPaintedCount = Length[mkPaintIdx]]]];'''
    else:
        paint_block = "mkPaintFiles = {}; mkPaintedCount = 0;"

    wls = f'''(* mathkit qft fc-diag -- PURE ASCII ONLY *)
(* Safety: structural coupling power extraction on raw FeynArts`FAGS and FCGV["EL"];
   internal particle labels pulled from Insertions[Particles]; Unicode-safe WL_PAINT_OUT env. *)
{_wls_hep_loader(need_fa=True)}
mkCreateTopologies = Symbol["FeynArts`CreateTopologies"];
mkExcludeTops = Symbol["FeynArts`ExcludeTopologies"];
mkInsertFields = Symbol["FeynArts`InsertFields"];
mkInsertLevel = Symbol["FeynArts`InsertionLevel"];
mkModel = Symbol["FeynArts`Model"];
mkGenModel = Symbol["FeynArts`GenericModel"];
mkExcludeParticles = Symbol["FeynArts`ExcludeParticles"];
mkCreateFeynAmp = Symbol["FeynArts`CreateFeynAmp"];
mkPreFactor = Symbol["FeynArts`PreFactor"];
mkGaugeRules = Symbol["FeynArts`GaugeRules"];
mkDiagramExtract = Symbol["FeynArts`DiagramExtract"];
mkPaint = Symbol["FeynArts`Paint"];
mkColsRows = Symbol["FeynArts`ColumnsXRows"];
mkNumbering = Symbol["FeynArts`Numbering"];
mkSimple = Symbol["FeynArts`Simple"];
mkAutoEdit = Symbol["FeynArts`AutoEdit"];
mkPropHead = Symbol["FeynArts`Propagator"];
mkIntHead = Symbol["FeynArts`Internal"];
mkLoopHead = Symbol["FeynArts`FALoop"];
mkFieldHead = Symbol["FeynArts`Field"];
mkInsHead = Symbol["FeynArts`Insertions"];
mkPartHead = Symbol["FeynArts`Particles"];
mkFAGS = Symbol["FeynArts`FAGS"];
mkFCGV = Symbol["FeynCalc`FCGV"];
mkEL = mkFCGV["EL"];

mkCoupDeg[expr_, sym_] := Which[
  expr === sym, 1,
  FreeQ[expr, sym], 0,
  Head[expr] === Power, If[NumericQ[expr[[2]]], expr[[2]] * mkCoupDeg[expr[[1]], sym], 0],
  Head[expr] === Plus, Max[mkCoupDeg[#, sym] & /@ (List @@ expr)],
  True, Total[mkCoupDeg[#, sym] & /@ (List @@ expr)]];

mkOrderStr[gs_Integer, el_Integer] := Module[{{parts = {{}}}},
  If[gs > 0, AppendTo[parts, If[gs === 1, "g_s", "g_s^" <> ToString[gs]]]];
  If[el > 0, AppendTo[parts, If[el === 1, "e", "e^" <> ToString[el]]]];
  If[parts === {{}}, "1", StringRiffle[parts, "*"]]];

mkTallyAssoc[coups_List] := Association[
  (mkOrderStr @@ First[#] -> Last[#]) & /@ SortBy[Tally[coups], First]];

mkBuildAtLoop[l_Integer] := Module[{{tops, diags, amps}},
  tops = If[l === 0,
    mkCreateTopologies[0, {n_in} -> {n_out}],
    mkCreateTopologies[l, {n_in} -> {n_out}, mkExcludeTops -> ToExpression[{_wl_str(excl_tops_wl)}]]];
  diags = mkInsertFields[tops, ToExpression[{_wl_str(proc_wl)}],
    mkInsertLevel -> ToExpression["{{Particles}}"],
    mkModel -> ToExpression[{_wl_str(fa_model)}],
    mkGenModel -> ToExpression["{{Lorentz}}"],
    mkExcludeParticles -> ToExpression[{_wl_str(excl_wl)}]];
  amps = List @@ mkCreateFeynAmp[diags, mkPreFactor -> 1, mkGaugeRules -> {gauge_rule_wl}];
  {{diags, amps}}];

mkDiagInternals[diags_, idx_Integer] := Module[{{sub, intFields, partIns, rules}},
  sub = mkDiagramExtract[diags, {{idx}}];
  intFields = DeleteDuplicates@Cases[sub, mkPropHead[mkIntHead | mkLoopHead[_]][__, f_ /; Head[f] === mkFieldHead] :> f, Infinity];
  partIns = Cases[sub, mkInsHead[mkPartHead][__], Infinity];
  rules = Cases[partIns, Rule[f_ /; Head[f] === mkFieldHead, p_] :> (f -> p), Infinity];
  ToString[#, InputForm] & /@ (intFields /. rules)];

mkKind = "{ord_kind}";
mkTargetL = {target_l};
mkTargetGS = {target_gs};
mkTargetEL = {target_el};
mkOffset = {rel_offset};
mkMaxProbe = {max_probe};
mkMaxCap = {max_cap};
mkHint = Null;
mkResolvedL = mkTargetL;
mkDiags = {{}};
mkAmps = {{}};
mkCoups = {{}};
mkMatchIdx = {{}};

Which[
  mkKind === "exact",
    {{mkDiags, mkAmps}} = mkBuildAtLoop[mkTargetL];
    mkCoups = ({{mkCoupDeg[Last[#], mkFAGS], mkCoupDeg[Last[#], mkEL]}}) & /@ mkAmps;
    mkMatchIdx = Flatten@Position[mkCoups, {{mkTargetGS, mkTargetEL}}];
    If[mkMatchIdx === {{}} && mkTargetL === 0 && mkMaxProbe >= 1,
      Do[
        Module[{{dp, ap, cp}},
          {{dp, ap}} = mkBuildAtLoop[mkLp];
          If[Length[ap] > 0,
            cp = ({{mkCoupDeg[Last[#], mkFAGS], mkCoupDeg[Last[#], mkEL]}}) & /@ ap;
            mkHint = <|"loops" -> mkLp, "n_diagrams" -> Length[ap], "order_breakdown" -> mkTallyAssoc[cp]|>;
            Break[]]],
        {{mkLp, 1, mkMaxProbe}}]],
  mkKind === "relative",
    mkLmin = None;
    Do[
      Module[{{dp, ap}},
        {{dp, ap}} = mkBuildAtLoop[mkLp];
        If[Length[ap] > 0,
          mkLmin = mkLp;
          If[mkOffset === 0, mkDiags = dp; mkAmps = ap];
          Break[]]],
      {{mkLp, 0, mkMaxProbe}}];
    If[mkLmin === None,
      mkResolvedL = -1;
      mkDiags = {{}}; mkAmps = {{}}; mkCoups = {{}}; mkMatchIdx = {{}},
      mkResolvedL = mkLmin + mkOffset;
      If[mkResolvedL > mkMaxCap,
        mkOut = Environment["WL_OUT"];
        mkErr = <|"ok" -> False, "error" -> ("LOOP_CAP_EXCEEDED: L=" <> ToString[mkResolvedL]), "process" -> "{proc_spec}", "model" -> "{model}"|>;
        mkJson = ExportString[mkErr, "RawJSON", "Compact" -> True];
        If[StringQ[mkOut] && mkOut =!= "", Export[mkOut, mkJson, "Text"]];
        Print["{JSON_BEGIN}"]; Print[mkJson]; Print["{JSON_END}"];
        Exit[2]];
      If[mkOffset =!= 0, {{mkDiags, mkAmps}} = mkBuildAtLoop[mkResolvedL]];
      mkCoups = ({{mkCoupDeg[Last[#], mkFAGS], mkCoupDeg[Last[#], mkEL]}}) & /@ mkAmps;
      mkMatchIdx = Range[Length[mkAmps]]],
  True,
    {{mkDiags, mkAmps}} = mkBuildAtLoop[mkTargetL];
    mkResolvedL = mkTargetL;
    mkCoups = ({{mkCoupDeg[Last[#], mkFAGS], mkCoupDeg[Last[#], mkEL]}}) & /@ mkAmps;
    mkMatchIdx = Range[Length[mkAmps]]];

mkBreakdown = If[mkCoups === {{}}, <||>, mkTallyAssoc[mkCoups]];
mkDiagMeta = If[mkMatchIdx === {{}}, {{}},
  Table[
    <|"index" -> mkI,
      "order" -> mkOrderStr @@ mkCoups[[mkI]],
      "gs_pow" -> First[mkCoups[[mkI]]],
      "e_pow" -> Last[mkCoups[[mkI]]],
      "internals" -> mkDiagInternals[mkDiags, mkI]|>,
    {{mkI, Take[mkMatchIdx, UpTo[50]]}}]];

{paint_block}

mkPayload = <|
  "ok" -> True,
  "mode" -> "fc-diag",
  "process" -> "{proc_spec}",
  "model" -> "{model}",
  "amplitude_convention" -> "iM",
  "gauge" -> "{gauge_mode}",
  "requested_order" -> "{ord_info['order_str']}",
  "loops" -> If[mkResolvedL < 0, Null, mkResolvedL],
  "possible" -> (Length[mkMatchIdx] > 0),
  "n_diagrams" -> Length[mkMatchIdx],
  "n_diagrams_total" -> Length[mkAmps],
  "n_diagrams_matched" -> Length[mkMatchIdx],
  "order_breakdown" -> mkBreakdown,
  "diagrams" -> mkDiagMeta,
  "higher_order_hint" -> mkHint,
  "paint_files" -> mkPaintFiles,
  "painted_count" -> mkPaintedCount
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

    def _post(payload: dict) -> dict:
        if isinstance(payload.get("diagrams"), list):
            for d in payload["diagrams"]:
                if isinstance(d, dict) and isinstance(d.get("internals"), list):
                    d["internals"] = [fa_particle_label(x) for x in d["internals"]]
        payload.setdefault("conservation", pre)
        payload.setdefault("onshell_decay_allowed", pre["onshell_decay_allowed"])
        payload.setdefault("notes", pre["notes"])
        payload.setdefault("reasons", [] if payload.get("possible") else (
            payload.get("reasons") or [f"模型 {model} 在请求阶 {ord_info['order_str']} 下无合法费曼图"]
        ))
        if payload.get("possible"):
            payload["result"] = f"POSSIBLE ({payload.get('n_diagrams_matched', 0)} diagrams)"
        else:
            payload["result"] = "FORBIDDEN"
        return payload

    return _fc_run_or_emit(out, wls, opt, "fc-diag", extra_env=extra_env, postprocess=_post)


_QFT_OPS = {
    "master": _qft_master,
    "feynman": _qft_feynman,
    "pv": _qft_pv,
    "renorm": _qft_renorm,
    "rge": _qft_rge,
    "check-process": _qft_check_process,
    "fc-dirac": _qft_fc_dirac,
    "fc-uv": _qft_fc_uv,
    "fc-tree": _qft_fc_tree,
    "fc-1loop": _qft_fc_1loop,
    "fc-diag": _qft_fc_diag,
}


def c_qft(out, pos, opt):
    """qft <master|feynman|pv|renorm|rge|check-process|fc-dirac|fc-uv|fc-tree|fc-1loop|fc-diag> ..."""
    if not pos:
        return out.finish(ok=False, error=f"用法: qft <{'|'.join(_QFT_OPS)}> ...")
    op = pos[0].lower()
    handler = _QFT_OPS.get(op)
    if handler is None:
        return out.finish(ok=False, error=f"未知 qft 子命令: {op}（可选: {', '.join(_QFT_OPS)}）")
    return handler(out, pos[1:], opt)
