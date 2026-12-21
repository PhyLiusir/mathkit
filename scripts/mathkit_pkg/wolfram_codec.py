# -*- coding: utf-8 -*-
"""SymPy <-> Wolfram Language 双向安全编解码器。

设计原则：
1. 物理保留字隔离：WL 中 E/I/D/N/O/C/K 是受保护符号，用户 Symbol 同名时进入 WL 前
   重命名为 mkSym<Name>，返回时按词边界逆映射回原名（数学常数 sp.E / sp.I 不受影响）。
2. 假设透传：STATE.sym_assumptions 自动翻译为 Assuming[...] 条件。
3. 修复 SymPy mathematica_code 的已知坑：Derivative 不再包一层 Hold[D[...]]。
4. 防大表达式往返悬崖：超过 max_len 的 WL 字符串跳过 parse_mathematica 逆解析。
"""

from __future__ import annotations

import re

import sympy as sp
from sympy.printing.mathematica import MCodePrinter

from ._state import STATE, _guard_expr_text, _sym, parse, split_top, split_top_kv

WL_RESERVED = ("E", "I", "D", "N", "O", "C", "K")

WOLFRAM_CMDS = {
    "simplify",
    "expand",
    "factor",
    "integrate",
    "diff",
    "limit",
    "series",
    "solve",
    "dsolve",
    "summation",
    "product",
}

_COND_WRAP_RE = re.compile(r"^\s*ConditionalExpression\[(.*)\]\s*$", re.S)


class _MathkitWLPrinter(MCodePrinter):
    """定制 Wolfram Language 打印器：去掉 Hold[D[...]]，补齐 Equality/常数映射。"""

    def _print_Derivative(self, expr):
        inner = self._print(expr.expr)
        vars_ = []
        for var, count in expr.variable_count:
            if count == 1:
                vars_.append(self._print(var))
            else:
                vars_.append("{%s, %s}" % (self._print(var), self._print(count)))
        return "D[%s, %s]" % (inner, ", ".join(vars_))

    def _print_Equality(self, expr):
        return "(%s) == (%s)" % (self._print(expr.lhs), self._print(expr.rhs))

    def _print_EulerGamma(self, expr):
        return "EulerGamma"

    def _print_Infinity(self, expr):
        return "Infinity"

    def _print_NegativeInfinity(self, expr):
        return "-Infinity"


_WL_PRINTER = _MathkitWLPrinter()


def _to_wl(expr) -> str:
    return _WL_PRINTER.doprint(expr)


def _rename_reserved_in_expr(expr, fwd_map: dict[str, str]):
    """只重命名用户 sp.Symbol 中与 WL 保留字同名的符号（不动 sp.E / sp.I）。"""
    if not fwd_map or not hasattr(expr, "atoms"):
        return expr
    subs = {}
    for sym in expr.atoms(sp.Symbol):
        if sym.name in fwd_map:
            new_name = fwd_map[sym.name]
            subs[sym] = sp.Symbol(new_name, **sym.assumptions0)
    return expr.xreplace(subs) if subs else expr


def _build_reserved_maps(syms) -> tuple[dict[str, str], dict[str, str]]:
    """根据涉及的 Symbol 集合构造 fwd_map 与 rev_map。"""
    fwd, rev = {}, {}
    for sym in sorted(syms, key=lambda s: s.name):
        if sym.name in WL_RESERVED and sym.name not in fwd:
            safe = f"mkSym{sym.name}"
            fwd[sym.name] = safe
            rev[safe] = sym.name
    return fwd, rev


def _sym_assumption_to_wl(sym: sp.Symbol, wl_name: str) -> list[str]:
    """把 SymPy Symbol 假设翻译为 WL Assuming 谓词列表。"""
    preds = []
    if sym.is_positive is True:
        preds.append(f"{wl_name} > 0")
    elif sym.is_negative is True:
        preds.append(f"{wl_name} < 0")
    elif sym.is_nonnegative is True:
        preds.append(f"{wl_name} >= 0")
    elif sym.is_nonpositive is True:
        preds.append(f"{wl_name} <= 0")
    elif sym.is_nonzero is True:
        preds.append(f"{wl_name} != 0")

    if sym.is_integer is True:
        preds.append(f"Element[{wl_name}, Integers]")
    elif sym.is_real is True and not any(
        x in preds for x in (f"{wl_name} > 0", f"{wl_name} < 0", f"{wl_name} >= 0", f"{wl_name} <= 0")
    ):
        preds.append(f"Element[{wl_name}, Reals]")
    return preds


def _collect_assumptions_wl(expr_syms, fwd_map: dict[str, str]) -> str:
    """只收集出现在表达式本身中的符号假设（避免 --physics 塞入 40+ 个无关谓词）。"""
    preds = []
    seen = set()
    names = sorted({s.name for s in expr_syms})
    for name in names:
        sym = STATE.sym_assumptions.get(name)
        if sym is None:
            for s in expr_syms:
                if s.name == name:
                    sym = s
                    break
        if sym is None:
            continue
        wl_name = fwd_map.get(name, name)
        for p in _sym_assumption_to_wl(sym, wl_name):
            if p not in seen:
                seen.add(p)
                preds.append(p)
    return " && ".join(preds) if preds else "True"


def encode_sympy_to_wl(expr, assumptions=None) -> dict:
    """将 SymPy 表达式安全编码为 WL 字符串 + Assuming 条件 + 逆映射表。"""
    syms = set(expr.atoms(sp.Symbol)) if hasattr(expr, "atoms") else set()
    if assumptions:
        for s in assumptions.values():
            if isinstance(s, sp.Symbol):
                syms.add(s)
    fwd_map, rev_map = _build_reserved_maps(syms)
    safe_expr = _rename_reserved_in_expr(expr, fwd_map)
    wl_str = _to_wl(safe_expr)
    assum_str = _collect_assumptions_wl(syms, fwd_map)
    free_syms = sorted(s.name for s in (expr.free_symbols if hasattr(expr, "free_symbols") else set()))
    return {
        "wl": wl_str,
        "assumptions": assum_str,
        "rev_map": rev_map,
        "fwd_map": fwd_map,
        "free_syms": free_syms,
    }


def _split_top_wl_args(body: str) -> list[str]:
    """按顶层逗号切分 WL 函数参数。"""
    parts, depth, cur = [], 0, []
    in_str = False
    i = 0
    while i < len(body):
        ch = body[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(body):
                cur.append(body[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch in "([{":
                depth += 1
                cur.append(ch)
            elif ch in ")]}":
                depth -= 1
                cur.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _unwrap_conditional(wl_str: str) -> tuple[str, str | None]:
    """解包 WL ConditionalExpression[val, cond] -> (val, cond)。"""
    m = _COND_WRAP_RE.match(wl_str)
    if not m:
        return wl_str, None
    args = _split_top_wl_args(m.group(1))
    if len(args) == 2:
        return args[0], args[1]
    return wl_str, None


def _apply_rev_map(wl_str: str, rev_map: dict[str, str] | None) -> str:
    if not rev_map:
        return wl_str
    out = wl_str
    for safe, orig in rev_map.items():
        out = re.sub(rf"\b{re.escape(safe)}\b", orig, out)
    return out


def decode_wl_to_sympy(wl_str: str, rev_map: dict[str, str] | None = None, max_len: int = 4000):
    """将 WL 字符串安全逆解析回 SymPy；大表达式或不可解析时返回 (None, reason)。"""
    if not wl_str or not isinstance(wl_str, str):
        return None, "empty"
    s = wl_str.strip()
    if len(s) > max_len:
        return None, "skipped_large_expr"
    s, cond = _unwrap_conditional(s)
    s = _apply_rev_map(s, rev_map)
    if any(tok in s for tok in ("$Aborted", "$Failed", "Indeterminate")):
        return None, f"wl_sentinel:{s[:60]}"
    try:
        _guard_expr_text(s)
    except ValueError as e:
        return None, f"guard_rejected:{e}"
    from sympy.parsing.mathematica import parse_mathematica

    try:
        expr = parse_mathematica(s)
    except Exception as e:
        return None, f"parse_failed:{type(e).__name__}: {e}"
    # 恢复 STATE.sym_assumptions 中的带假设符号对象
    if hasattr(expr, "atoms") and STATE.sym_assumptions:
        subs = {}
        for sym in expr.atoms(sp.Symbol):
            target = STATE.sym_assumptions.get(sym.name)
            if target is not None and target != sym:
                subs[sym] = target
        if subs:
            expr = expr.xreplace(subs)
    note = f"cond:{cond}" if cond else None
    return expr, note


def _merge_maps(*enc_list):
    fwd, rev, assums, free = {}, {}, [], set()
    for e in enc_list:
        fwd.update(e.get("fwd_map", {}))
        rev.update(e.get("rev_map", {}))
        a = e.get("assumptions", "True")
        if a and a != "True" and a not in assums:
            assums.append(a)
        free.update(e.get("free_syms", []))
    return fwd, rev, (" && ".join(assums) if assums else "True"), sorted(free)


def build_wl_task(cmd: str, rest: list[str], opt: dict) -> dict:
    """将 mathkit CLI 命令翻译为纯 ASCII 的 WL 求值代码与元数据。"""
    cmd = cmd.lower()
    if cmd not in WOLFRAM_CMDS:
        raise ValueError(
            "命令 %r 暂不支持 Wolfram 后端（支持: %s）" % (cmd, ", ".join(sorted(WOLFRAM_CMDS)))
        )

    def _enc(expr, extra_syms=()):
        syms = set(expr.atoms(sp.Symbol)) if hasattr(expr, "atoms") else set()
        for s in extra_syms:
            if isinstance(s, sp.Symbol):
                syms.add(s)
        fwd, rev = _build_reserved_maps(syms)
        safe = _rename_reserved_in_expr(expr, fwd)
        return {
            "wl": _to_wl(safe),
            "assumptions": _collect_assumptions_wl(syms, fwd),
            "fwd_map": fwd,
            "rev_map": rev,
            "free_syms": sorted(s.name for s in (expr.free_symbols if hasattr(expr, "free_symbols") else set())),
        }

    # 只收集出现在表达式本身的符号（避免 --physics 把 40+ 个无关符号塞进 Assuming）
    all_syms = set()

    if cmd in ("simplify", "expand", "factor"):
        if not rest:
            raise ValueError(f"用法: {cmd} EXPR")
        e = parse(rest[0])
        all_syms |= e.atoms(sp.Symbol)
        fwd, rev = _build_reserved_maps(all_syms)
        wl_e = _to_wl(_rename_reserved_in_expr(e, fwd))
        assum = _collect_assumptions_wl(all_syms, fwd)
        wl_fn = {"simplify": "FullSimplify", "expand": "Expand", "factor": "Factor"}[cmd]
        wl_code = f"{wl_fn}[{wl_e}]"
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": sorted(s.name for s in e.free_symbols)}

    if cmd == "integrate":
        if len(rest) not in (2, 4):
            raise ValueError("用法: integrate EXPR VAR [A B]")
        e = parse(rest[0])
        v = _sym(rest[1])
        objs = [e, v]
        bounds = None
        if len(rest) == 4:
            a, b = parse(rest[2]), parse(rest[3])
            objs.extend([a, b])
            bounds = (a, b)
        for o in objs:
            all_syms |= o.atoms(sp.Symbol)
        fwd, rev = _build_reserved_maps(all_syms)
        wl_e = _to_wl(_rename_reserved_in_expr(e, fwd))
        wl_v = _to_wl(_rename_reserved_in_expr(v, fwd))
        assum = _collect_assumptions_wl(all_syms, fwd)
        if bounds is None:
            wl_code = f"Integrate[{wl_e}, {wl_v}]"
            free = sorted(s.name for s in e.free_symbols)
        else:
            wl_a = _to_wl(_rename_reserved_in_expr(bounds[0], fwd))
            wl_b = _to_wl(_rename_reserved_in_expr(bounds[1], fwd))
            wl_code = f"Integrate[{wl_e}, {{{wl_v}, {wl_a}, {wl_b}}}]"
            free = sorted(s.name for s in ((e.free_symbols | bounds[0].free_symbols | bounds[1].free_symbols) - {v}))
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": free}

    if cmd == "diff":
        if len(rest) not in (2, 3):
            raise ValueError("用法: diff EXPR VAR [N]")
        e = parse(rest[0])
        v = _sym(rest[1])
        n = int(rest[2]) if len(rest) == 3 else 1
        all_syms |= e.atoms(sp.Symbol) | {v}
        fwd, rev = _build_reserved_maps(all_syms)
        wl_e = _to_wl(_rename_reserved_in_expr(e, fwd))
        wl_v = _to_wl(_rename_reserved_in_expr(v, fwd))
        assum = _collect_assumptions_wl(all_syms, fwd)
        wl_code = f"D[{wl_e}, {{{wl_v}, {n}}}]"
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": sorted(s.name for s in e.free_symbols)}

    if cmd == "limit":
        if len(rest) not in (3, 4):
            raise ValueError("用法: limit EXPR VAR POINT [DIR]")
        e = parse(rest[0])
        v = _sym(rest[1])
        pt = parse(rest[2])
        d = rest[3].strip() if len(rest) == 4 else "+/-"
        all_syms |= e.atoms(sp.Symbol) | pt.atoms(sp.Symbol) | {v}
        fwd, rev = _build_reserved_maps(all_syms)
        wl_e = _to_wl(_rename_reserved_in_expr(e, fwd))
        wl_v = _to_wl(_rename_reserved_in_expr(v, fwd))
        wl_pt = _to_wl(_rename_reserved_in_expr(pt, fwd))
        assum = _collect_assumptions_wl(all_syms, fwd)
        dir_opt = ""
        if d == "+":
            dir_opt = ', Direction -> "FromAbove"'
        elif d == "-":
            dir_opt = ', Direction -> "FromBelow"'
        wl_code = f"Limit[{wl_e}, {wl_v} -> {wl_pt}{dir_opt}]"
        free = sorted(s.name for s in ((e.free_symbols | pt.free_symbols) - {v}))
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": free}

    if cmd == "series":
        if len(rest) not in (3, 4):
            raise ValueError("用法: series EXPR VAR POINT [N]")
        e = parse(rest[0])
        v = _sym(rest[1])
        pt = parse(rest[2])
        n = int(rest[3]) if len(rest) == 4 else 6
        all_syms |= e.atoms(sp.Symbol) | pt.atoms(sp.Symbol) | {v}
        fwd, rev = _build_reserved_maps(all_syms)
        wl_e = _to_wl(_rename_reserved_in_expr(e, fwd))
        wl_v = _to_wl(_rename_reserved_in_expr(v, fwd))
        wl_pt = _to_wl(_rename_reserved_in_expr(pt, fwd))
        assum = _collect_assumptions_wl(all_syms, fwd)
        wl_code = f"Normal[Series[{wl_e}, {{{wl_v}, {wl_pt}, {n}}}]]"
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": sorted(s.name for s in e.free_symbols)}

    if cmd == "solve":
        if len(rest) != 2:
            raise ValueError('用法: solve "EQS" "VARS"')
        eq_strs = split_top(rest[0])
        var_strs = split_top(rest[1])
        eqs = []
        for s in eq_strs:
            kv = split_top_kv(s, "==")
            if kv is None:
                kv = split_top_kv(s, "=")
            if kv is not None:
                eqs.append(sp.Eq(parse(kv[0]), parse(kv[1])))
            else:
                eqs.append(sp.Eq(parse(s), 0))
        vs = [_sym(v) for v in var_strs]
        for eq in eqs:
            all_syms |= eq.atoms(sp.Symbol)
        all_syms |= set(vs)
        fwd, rev = _build_reserved_maps(all_syms)
        wl_eqs = [_to_wl(_rename_reserved_in_expr(eq, fwd)) for eq in eqs]
        wl_vs = [_to_wl(_rename_reserved_in_expr(v, fwd)) for v in vs]
        assum = _collect_assumptions_wl(all_syms, fwd)
        eq_part = wl_eqs[0] if len(wl_eqs) == 1 else "{" + ", ".join(wl_eqs) + "}"
        v_part = wl_vs[0] if len(wl_vs) == 1 else "{" + ", ".join(wl_vs) + "}"
        wl_code = f"Solve[{eq_part}, {v_part}]"
        free = sorted(s.name for eq in eqs for s in (eq.free_symbols - set(vs)))
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": free}

    if cmd == "dsolve":
        if len(rest) != 2:
            raise ValueError('用法: dsolve "EQ" "y(x)"')
        kv = split_top_kv(rest[0], "==")
        if kv is None:
            kv = split_top_kv(rest[0], "=")
        if kv is not None:
            eq = sp.Eq(parse(kv[0]), parse(kv[1]))
        else:
            parsed = parse(rest[0])
            eq = parsed if isinstance(parsed, sp.Equality) else sp.Eq(parsed, 0)
        func_expr = parse(rest[1])
        x_var = func_expr.args[0]
        all_syms |= eq.atoms(sp.Symbol) | func_expr.atoms(sp.Symbol)
        fwd, rev = _build_reserved_maps(all_syms)
        wl_eq = _to_wl(_rename_reserved_in_expr(eq, fwd))
        wl_f = _to_wl(_rename_reserved_in_expr(func_expr, fwd))
        wl_x = _to_wl(_rename_reserved_in_expr(x_var, fwd))
        assum = _collect_assumptions_wl(all_syms, fwd)
        wl_code = f"DSolve[{wl_eq}, {wl_f}, {wl_x}]"
        return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
                "fwd_map": fwd, "free_syms": sorted(s.name for s in eq.free_symbols)}

    # summation / product: VAR LO HI EXPR
    if len(rest) != 4:
        raise ValueError(f"用法: {cmd} VAR LO HI EXPR")
    v = _sym(rest[0])
    lo, hi, e = parse(rest[1]), parse(rest[2]), parse(rest[3])
    all_syms |= {v} | lo.atoms(sp.Symbol) | hi.atoms(sp.Symbol) | e.atoms(sp.Symbol)
    fwd, rev = _build_reserved_maps(all_syms)
    wl_e = _to_wl(_rename_reserved_in_expr(e, fwd))
    wl_v = _to_wl(_rename_reserved_in_expr(v, fwd))
    wl_lo = _to_wl(_rename_reserved_in_expr(lo, fwd))
    wl_hi = _to_wl(_rename_reserved_in_expr(hi, fwd))
    assum = _collect_assumptions_wl(all_syms, fwd)
    wl_fn = "Sum" if cmd == "summation" else "Product"
    wl_code = f"{wl_fn}[{wl_e}, {{{wl_v}, {wl_lo}, {wl_hi}}}]"
    free = sorted(s.name for s in ((e.free_symbols | lo.free_symbols | hi.free_symbols) - {v}))
    return {"cmd": cmd, "wl_code": wl_code, "assumptions": assum, "rev_map": rev,
            "fwd_map": fwd, "free_syms": free}
