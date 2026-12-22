# -*- coding: utf-8 -*-
"""物理域：单位换算、Wigner/CG、氢原子、Dirac 代数、--physics 符号保护、矢量/相量/量纲/变分/规范场。"""

from __future__ import annotations

import itertools
import random
import time

import sympy as sp
from sympy import S
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import parse_expr

from ._state import (
    ALIAS_DICT,
    GUARD_SYMS,
    STATE,
    TRANS,
    _emit,
    _guard_expr_text,
    _parse,
    _print_timing,
    _split,
    _sym,
    parse,
)
from .gr_core import _gr_coords, _gr_simp

# ================================================================ 单位 / 物理
def c_convert(out, pos, opt):
    import sympy.physics.units as u
    from sympy.physics.units import convert_to
    ns = {k: getattr(u, k) for k in dir(u) if not k.startswith("_")}
    src = sp.sympify(pos[0], locals=ns)
    dst = sp.sympify(pos[1], locals=ns)
    res = convert_to(src, dst)
    return _emit(out, sp.N(res, 6))


def c_wigner(out, pos, opt):
    from sympy.physics.wigner import wigner_3j, wigner_6j, wigner_9j
    vals = [_parse(p) for p in pos]
    fn = {"3j": wigner_3j, "6j": wigner_6j, "9j": wigner_9j}[opt.get("kind", "3j")]
    return _emit(out, fn(*vals))


def c_cg(out, pos, opt):
    from sympy.physics.wigner import clebsch_gordan
    return _emit(out, clebsch_gordan(*[_parse(p) for p in pos]))


def c_hydrogen(out, pos, opt):
    from sympy.physics.hydrogen import R_nl, E_nl
    n, l = int(pos[0]), int(pos[1])
    r = _sym(pos[2]) if len(pos) > 2 else sp.Symbol("r")
    Z = int(opt.get("Z", 1))
    return _emit(out, f"R_{n}{l}={R_nl(n, l, r, Z)}  E={E_nl(n, l)} Hartree")


# ================================================================ Dirac 代数
class _DG(sp.Function):
    """gamma^mu（up=1）/ gamma_mu（up=-1）。"""
    is_commutative = False

    def _sympystr(self, pr):
        idx, up = self.args
        return "gamma%s%s" % ("^" if up == 1 else "_", idx)

    def _latex(self, pr):
        idx, up = self.args
        s = pr._print(idx)
        return (r"\gamma^{%s}" if up == 1 else r"\gamma_{%s}") % s


class _DG5(sp.Function):
    is_commutative = False

    def _sympystr(self, pr):
        return "gamma5"

    def _latex(self, pr):
        return r"\gamma^{5}"


class _DSlash(sp.Function):
    is_commutative = False

    def _sympystr(self, pr):
        return "%s/" % self.args[0]

    def _latex(self, pr):
        return r"%s\!\!/" % pr._print(self.args[0])


class _DMet(sp.Function):
    @classmethod
    def eval(cls, a, b):
        if sp.default_sort_key(a) > sp.default_sort_key(b):
            return _DMet(b, a)
        return None

    def _sympystr(self, pr):
        return "g(%s,%s)" % self.args

    def _latex(self, pr):
        a, b = self.args
        return r"g^{%s %s}" % (pr._print(a), pr._print(b))


class _DP2(sp.Function):
    def _sympystr(self, pr):
        return "%s^2" % self.args[0]

    def _latex(self, pr):
        return r"%s^{2}" % pr._print(self.args[0])


class _DDot(sp.Function):
    @classmethod
    def eval(cls, a, b):
        if a == b:
            return _DP2(a)
        if sp.default_sort_key(a) > sp.default_sort_key(b):
            return _DDot(b, a)
        return None

    def _sympystr(self, pr):
        return "(%s.%s)" % self.args

    def _latex(self, pr):
        a, b = self.args
        return r"%s\!\cdot\!%s" % (pr._print(a), pr._print(b))


class _DMom(sp.Function):
    def _sympystr(self, pr):
        p, mu = self.args
        return "%s^%s" % (p, mu)

    def _latex(self, pr):
        p, mu = self.args
        return r"%s^{%s}" % (pr._print(p), pr._print(mu))


class _DEps(sp.Function):
    @classmethod
    def eval(cls, *args):
        names = [str(a) for a in args]
        if len(set(names)) < len(names):
            return S.Zero
        keys = [sp.default_sort_key(a) for a in args]
        order = sorted(range(len(args)), key=lambda i: keys[i])
        if order != list(range(len(args))):
            inv = sum(1 for i in range(len(order)) for j in range(i + 1, len(order))
                      if order[i] > order[j])
            return (-1 if inv % 2 else 1) * _DEps(*[args[i] for i in order])
        return None

    def _sympystr(self, pr):
        return "eps(%s)" % ",".join(map(str, self.args))

    def _latex(self, pr):
        return r"\varepsilon^{%s}" % " ".join(pr._print(a) for a in self.args)


_D_ALIAS = {"μ": "mu", "ν": "nu", "ρ": "rho", "σ": "sigma", "λ": "lam",
            "τ": "tau", "α": "alpha", "β": "beta", "κ": "kappa", "ω": "omega"}


def _d_sym(name):
    name = name.strip().strip("{}").strip()
    return sp.Symbol(_D_ALIAS.get(name, name))


def _d_parse(text):
    """记号 -> 算子序列。支持 gamma^mu / gamma_mu / gamma5 / pslash / 希腊字母。"""
    out = []
    for t in text.replace("*", " ").replace(",", " ").split():
        tl = t.lower()
        if tl in ("gamma5", "g5", "γ5", "gamma^5", "g^5"):
            out.append(_DG5())
        elif tl.endswith("slash"):
            out.append(_DSlash(_d_sym(t[:-5])))
        elif tl.startswith("gamma^") or tl.startswith("g^") or tl.startswith("γ^"):
            out.append(_DG(_d_sym(t.split("^")[1]), sp.Integer(1)))
        elif tl.startswith("gamma_") or tl.startswith("g_") or tl.startswith("γ_"):
            out.append(_DG(_d_sym(t.split("_")[1]), sp.Integer(-1)))
        else:
            raise ValueError("无法解析记号: %s（用 gamma^mu / gamma_mu / gamma5 / pslash）" % t)
    return out


def _d_is_pair(x, y):
    return (isinstance(x, _DG) and isinstance(y, _DG)
            and x.args[0] == y.args[0] and x.args[1] != y.args[1])


def _d_find_pair(seq):
    """找最内层配对（区间内无其它配对），保证中间段是纯 γ 串。"""
    n = len(seq)
    for i in range(n):
        for j in range(i + 1, n):
            if _d_is_pair(seq[i], seq[j]):
                if not any(_d_is_pair(seq[a], seq[b])
                           for a in range(i + 1, j) for b in range(a + 1, j)):
                    return i, j
    return None


def _d_idx(x):
    if isinstance(x, _DG):
        return x.args[0]
    if isinstance(x, _DSlash):
        return sp.Symbol("_s_" + str(x.args[0]))
    raise ValueError("非 γ 对象: %r" % x)


def _d_slash_name(sym):
    s = str(sym)
    return sp.Symbol(s[3:]) if s.startswith("_s_") else None


def _d_met(a, b):
    """指标对的度规；slash 的哑指标分别落成 p·q / p^nu / p^2。"""
    na, nb = _d_slash_name(a), _d_slash_name(b)
    if na is not None and nb is not None:
        return _DDot(na, nb)
    if na is not None:
        return _DMom(na, b)
    if nb is not None:
        return _DMom(nb, a)
    return _DMet(a, b)


def _d_match(items):
    """完美匹配：yield (pairs, sign)，符号 = (-1)^{拉开距离之和}。"""
    if not items:
        yield [], 1
        return
    first, rest = items[0], items[1:]
    for i in range(len(rest)):
        for pairs, s in _d_match(rest[:i] + rest[i + 1:]):
            yield [(first, rest[i])] + pairs, s * (-1) ** i


def _d_is_dim_4(dim) -> bool:
    if dim is None:
        return True
    try:
        return sp.simplify(dim - 4) == 0
    except Exception:
        return False


def _d_contract_general(mid, dim):
    """一般维数 D 下 γ^mu (γ^{a1}...γ^{ak}) γ_mu 的精确展开。

    返回 list[(scalar_coeff, [gamma_ops])]：
      k=0: D
      k=1: (2 - D) γ^a
      k=2: 4 g^{ab} + (D - 4) γ^a γ^b
      k=3: -2 γ^c γ^b γ^a + (4 - D) γ^a γ^b γ^c
      k>=4: 精确反对易递推
            γ^μ γ^{a1}...γ^{ak} γ_μ = 2 γ^{a2}...γ^{ak} γ^{a1} - γ^{a1} (γ^μ γ^{a2}...γ^{ak} γ_μ)
    """
    k = len(mid)
    if k == 0:
        return [(dim, [])]
    if k == 1:
        return [(2 - dim, [mid[0]])]
    if k == 2:
        a0, a1 = mid
        return [
            (S(4) * _d_met(_d_idx(a0), _d_idx(a1)), []),
            (dim - 4, [a0, a1]),
        ]
    if k == 3:
        a0, a1, a2 = mid
        return [
            (S(-2), [a2, a1, a0]),
            (4 - dim, [a0, a1, a2]),
        ]
    first, rest = mid[0], mid[1:]
    out = [(S(2), list(rest) + [first])]
    for coeff, seq_r in _d_contract_general(rest, dim):
        out.append((-coeff, [first] + seq_r))
    return out


def _d_contract_metrics(scalar, seq, dim, dummies=None):
    """收缩标量中的 g^{mu nu} 与 γ 串中的配对哑指标。"""
    cur_s = sp.expand(scalar)
    cur_seq = list(seq)
    if cur_s == 0:
        return S.Zero, []
    dummy_set = set(dummies) if dummies else set()

    changed = True
    while changed:
        changed = False
        # 1) g(mu, mu) -> D
        if cur_s.has(_DMet):
            for m in list(cur_s.atoms(_DMet)):
                if m.args[0] == m.args[1]:
                    cur_s = cur_s.xreplace({m: dim})
                    changed = True
        if not changed and cur_s.has(_DMet) and cur_seq:
            factors = list(cur_s.args) if isinstance(cur_s, sp.Mul) else [cur_s]
            g_indices = {}
            for pos, op in enumerate(cur_seq):
                if isinstance(op, _DG):
                    g_indices.setdefault(op.args[0], []).append((pos, op.args[1]))
            for fi, f in enumerate(factors):
                if isinstance(f, _DMet) and f.args[0] != f.args[1]:
                    a, b = f.args
                    other_mets = [x for j, x in enumerate(factors) if j != fi and isinstance(x, _DMet)]
                    # 情况 A：g(a, b) * γ_a (或 γ^a) 且 a 是已被收缩的哑指标
                    if (a in dummy_set and a in g_indices and len(g_indices[a]) == 1
                            and not any(a in x.args for x in other_mets)):
                        pos_a, up_a = g_indices[a][0]
                        new_factors = factors[:fi] + factors[fi + 1:]
                        cur_s = sp.Mul(*new_factors) if new_factors else S.One
                        cur_seq[pos_a] = _DG(b, -up_a)
                        changed = True
                        break
                    if (b in dummy_set and b in g_indices and len(g_indices[b]) == 1
                            and not any(b in x.args for x in other_mets)):
                        pos_b, up_b = g_indices[b][0]
                        new_factors = factors[:fi] + factors[fi + 1:]
                        cur_s = sp.Mul(*new_factors) if new_factors else S.One
                        cur_seq[pos_b] = _DG(a, -up_b)
                        changed = True
                        break
                    # 情况 B：g(a, b) 与 γ 串中的 γ_a ... γ_b 配对
                    if (a in g_indices and b in g_indices
                            and len(g_indices[a]) == 1 and len(g_indices[b]) == 1
                            and not any(a in x.args or b in x.args for x in other_mets)):
                        pos_a, up_a = g_indices[a][0]
                        pos_b, up_b = g_indices[b][0]
                        if up_a == -1 or up_b == -1:
                            new_factors = factors[:fi] + factors[fi + 1:]
                            cur_s = sp.Mul(*new_factors) if new_factors else S.One
                            if up_a == -1:
                                cur_seq[pos_a] = _DG(b, S.One)
                            else:
                                cur_seq[pos_b] = _DG(a, S.One)
                            changed = True
                            break
    return sp.expand(cur_s), cur_seq


def _d_simplify_term_general(scalar, seq, dim):
    """在一般维数 D 下化简单个 (scalar, seq) 项，返回 SymPy 表达式。"""
    # 预先登记原式中成对出现的上下指标为哑指标（即使其中一只先被 g(nu,rho) 替换，
    # 另一只 gamma_nu 仍可与 g(nu,rho) 正确收缩为 gamma^rho）。
    idx_vars = {}
    for op in seq:
        if isinstance(op, _DG):
            idx_vars.setdefault(op.args[0], set()).add(op.args[1])
    init_dummies = frozenset(k for k, vs in idx_vars.items() if 1 in vs and -1 in vs)
    stack = [(sp.expand(scalar), list(seq), init_dummies)]
    result = S.Zero
    while stack:
        sc, sq, dummies = stack.pop()
        if sc == 0:
            continue
        sc, sq = _d_contract_metrics(sc, sq, dim, dummies=dummies)
        sq, s5 = _d_norm_g5(sq)
        sc = sc * s5
        # pslash pslash -> p^2
        hit = None
        for i in range(len(sq) - 1):
            if (isinstance(sq[i], _DSlash) and isinstance(sq[i + 1], _DSlash)
                    and sq[i].args[0] == sq[i + 1].args[0]):
                hit = i
                break
        if hit is not None:
            stack.append((sc * _DP2(sq[hit].args[0]), sq[:hit] + sq[hit + 2:], dummies))
            continue
        pr = _d_find_pair(sq)
        if pr is None:
            if sq:
                result += sp.expand(sc) * sp.Mul(*sq)
            else:
                result += sp.expand(sc)
            continue
        i, j = pr
        new_dummies = dummies | {sq[i].args[0]}
        mid = sq[i + 1:j]
        prefix, suffix = sq[:i], sq[j + 1:]
        for coeff, mid_out in _d_contract_general(mid, dim):
            new_sc = sp.expand(sc * coeff)
            new_sq = prefix + mid_out + suffix
            if isinstance(new_sc, sp.Add):
                for t in new_sc.args:
                    stack.append((t, list(new_sq), new_dummies))
            else:
                stack.append((new_sc, new_sq, new_dummies))
    return sp.expand(result)


def _d_simplify(seq, dim=None):
    """Clifford 收缩：支持 D=4 快速路径与一般维数 D（保留 O(D-4) 项，用于维数正规化）。"""
    if dim is not None and not _d_is_dim_4(dim):
        return _d_simplify_term_general(S.One, seq, dim)
    seq, s5 = _d_norm_g5(seq)
    seq = list(seq)
    scalar = S.One * s5
    while True:
        hit = None
        for i in range(len(seq) - 1):
            if isinstance(seq[i], _DSlash) and isinstance(seq[i + 1], _DSlash) \
                    and seq[i].args[0] == seq[i + 1].args[0]:
                hit = i
                break
        if hit is not None:
            scalar *= _DP2(seq[hit].args[0])
            seq = seq[:hit] + seq[hit + 2:]
            continue
        pr = _d_find_pair(seq)
        if pr is None:
            break
        i, j = pr
        mid = seq[i + 1:j]
        if len(mid) % 2 == 1:
            seq = seq[:i] + list(reversed(mid)) + seq[j + 1:]
            scalar *= -2
        else:
            s = S.Zero
            for pairs, sign in _d_match(mid):
                term = S.One
                for a, b in pairs:
                    term *= _d_met(_d_idx(a), _d_idx(b))
                s += sign * term
            scalar *= 4 * s
            seq = seq[:i] + seq[j + 1:]
    return sp.expand(scalar * sp.Mul(*seq))


def _d_norm_g5(seq):
    """把 γ5 全部推到末尾；每个 γ5 穿过 n 个 γ 贡献 (-1)^n。"""
    pos = [i for i, x in enumerate(seq) if isinstance(x, _DG5)]
    swaps = sum(sum(1 for x in seq[p + 1:] if not isinstance(x, _DG5)) for p in pos)
    sign = S(-1) ** (swaps % 2)
    rest = [x for x in seq if not isinstance(x, _DG5)]
    return (rest + [_DG5()] if len(pos) % 2 else rest), sign


def _d_tr_gammas(seq):
    """tr(γ^{a1}...γ^{an}) 递推；奇数个为 0，tr(1)=4。"""
    n = len(seq)
    if n % 2 == 1:
        return S.Zero
    if n == 0:
        return S(4)
    if n == 2:
        return 4 * _d_met(_d_idx(seq[0]), _d_idx(seq[1]))
    total = S.Zero
    for j in range(1, n):
        total += (-1) ** (j + 1) * _d_met(_d_idx(seq[0]), _d_idx(seq[j])) \
                 * _d_tr_gammas(seq[1:j] + seq[j + 1:])
    return total


def _d_trace_seq(seq, dim=None):
    seq, sign = _d_norm_g5(seq)
    n5 = sum(1 for x in seq if isinstance(x, _DG5))
    gs = [x for x in seq if not isinstance(x, _DG5)]
    is4 = _d_is_dim_4(dim)
    if n5 % 2 == 1:
        if len(gs) < 4:
            return S.Zero
        if len(gs) == 4:
            if not is4:
                raise ValueError(
                    "tr(gamma5 * 4 gamma) 依赖纯 4 维 Levi-Civita 张量 eps^{abcd}，在 D ≠ 4 下未定义"
                )
            return sign * (-4 * sp.I) * _DEps(*[_d_idx(g) for g in gs])
        raise NotImplementedError("tr(gamma5 × 6 个以上 gamma) 暂未实现（该项需手算或查表）")
    return sign * _d_tr_gammas(gs)


def _d_trace(expr, dim=None):
    expr = sp.expand(expr)
    if isinstance(expr, sp.Add):
        return sp.expand(sum(_d_trace(t, dim=dim) for t in expr.args))
    ops, scal = [], S.One
    for f in (expr.args if isinstance(expr, sp.Mul) else [expr]):
        if f.is_commutative:
            scal *= f
        else:
            ops.append(f)
    return 4 * scal if not ops else scal * _d_trace_seq(ops, dim=dim)


def _d_split_sum_top(text: str) -> list[tuple[int, str]]:
    """按顶层 + / - 切分线性组合项。"""
    parts, depth, cur = [], 0, []
    sign = 1
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif depth == 0 and ch in "+-":
            s = "".join(cur).strip()
            if s:
                parts.append((sign, s))
                cur = []
                sign = 1 if ch == "+" else -1
            else:
                sign = sign if ch == "+" else -sign
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append((sign, tail))
    return parts


def _d_tokenize_factors(text: str) -> list[str]:
    """把含括号因子的乘积串切分成顶层因子列表（支持 (pslash + m) gamma^mu）。"""
    out, cur, depth = [], [], 0
    for ch in text:
        if ch == "(":
            if depth == 0 and "".join(cur).strip():
                out.append("".join(cur).strip())
                cur = []
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
            if depth == 0:
                out.append("".join(cur).strip())
                cur = []
        elif depth == 0 and ch in " \t*,":
            if "".join(cur).strip():
                out.append("".join(cur).strip())
                cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _d_is_gamma_token(tok: str) -> bool:
    tl = tok.lower()
    return (
        tl in ("gamma5", "g5", "γ5", "gamma^5", "g^5")
        or tl.endswith("slash")
        or tl.startswith(("gamma^", "g^", "γ^", "gamma_", "g_", "γ_"))
    )


def _d_parse_expr(text: str) -> list[tuple[sp.Expr, list]]:
    """解析 Dirac 表达式（支持 pslash + m、(pslash + m) (pslash - m) 等线性组合）为 [(scalar, seq), ...]。"""
    top = _d_split_sum_top(text.strip())
    if len(top) > 1 or (len(top) == 1 and top[0][0] < 0):
        out_terms = []
        for sgn, sub in top:
            for sc, sq in _d_parse_expr(sub):
                out_terms.append((sp.expand(sgn * sc), sq))
        return out_terms

    def _expand_factor(tok: str) -> list[tuple[sp.Expr, list]]:
        if tok.startswith("(") and tok.endswith(")"):
            return _d_parse_expr(tok[1:-1])
        if _d_is_gamma_token(tok):
            return [(S.One, _d_parse(tok))]
        return [(parse(tok), [])]

    terms = [(S.One, [])]
    for tok in _d_tokenize_factors(top[0][1] if top else text):
        sub_terms = _expand_factor(tok)
        new_terms = []
        for s1, q1 in terms:
            for s2, q2 in sub_terms:
                new_terms.append((sp.expand(s1 * s2), q1 + q2))
        terms = new_terms
    return terms


def c_dirac(out, pos, opt):
    """dirac EXPR [--trace] [--dim D] [--g5-scheme ndr]：Clifford 代数化简或求迹。"""
    if not pos and isinstance(opt.get("trace"), str):
        pos, opt = [opt["trace"]], {**opt, "trace": True}
    if not pos:
        raise ValueError("用法: dirac EXPR [--trace] [--dim D]（记号: gamma^mu / gamma_mu / gamma5 / pslash）")
    text = " ".join(pos)
    do_tr = bool(opt.get("trace"))
    dim_opt = opt.get("dim")
    dim = _parse(str(dim_opt)) if (dim_opt is not None and dim_opt is not True) else S(4)
    is4 = _d_is_dim_4(dim)
    g5_scheme = str(opt.get("g5-scheme") or "strict").lower()

    has_combo = any(ch in text for ch in ("(", ")", "+", "-"))
    if has_combo:
        terms = _d_parse_expr(text)
    else:
        terms = [(S.One, _d_parse(text))]

    has_g5 = any(isinstance(op, _DG5) for _, sq in terms for op in sq)
    if has_g5 and not is4 and g5_scheme != "ndr":
        raise ValueError(
            "D ≠ 4 时 gamma5 存在正则化方案歧义（NDR / BMHV）；"
            "请显式传 --g5-scheme ndr（仅适用于无反常迹）"
        )

    e = S.Zero
    for sc, sq in terms:
        e += sp.expand(sc * _d_simplify(sq, dim=dim))
    e = sp.expand(e)
    if do_tr:
        e = _d_trace(e, dim=dim)
    extra = {"input": text, "trace": do_tr, "dim": str(dim)}
    if has_g5 and not is4:
        extra["g5_scheme"] = g5_scheme
    if out.as_json:
        return out.finish(e, extra=extra)
    print("输入: %s" % text)
    if not is4:
        print("维数: D = %s%s" % (dim, f" (gamma5 scheme={g5_scheme})" if has_g5 else ""))
    print("%s: %s" % ("迹" if do_tr else "化简", e))
    print("LaTeX: $%s$" % sp.latex(e))
    return 0



# ================================================================ 物理/矢量扩展
# 动机（2026-11-08 验算郭硕鸿《电动力学》第五章公式手册时实测）：
#   SymPy 全局命名空间里 E=欧拉数、Q=assumptions、S=sympify、N、O 都在，
#   parse_expr 会把电磁学主符号静默劫持：simplify "E*H" → e*H，
#   simplify "Q^2" → TypeError: AssumptionKeys ** Integer。
#   默认行为不能改（会破坏既有自检），故提供显式 --physics 开关，
#   并让下面三个新命令内部统一走「受保护解析器」pparse。
PHYSICS_NAMES = (
    "E", "B", "H", "D", "A", "J", "S", "Q", "P", "m", "p", "rho", "sigma",
    "mu0", "eps0", "eps", "mu", "lam", "omega", "phi", "varphi", "psi",
    "R", "r", "a", "b", "l", "k", "c", "t", "x", "y", "z", "theta",
    "I0", "V", "w", "g", "j", "T", "f", "v", "u", "n",
)


def physics_ld(complex_syms=False):
    """受保护的 local_dict：物理名先占位，压过 SymPy 全局内置对象。"""
    ld = dict(ALIAS_DICT)
    if STATE.e_map_enabled:
        ld["e"] = sp.E
    ld.update(STATE.sym_assumptions)    # --sym 显式声明优先级最高
    kw = {} if complex_syms else {"real": True}
    for n_ in PHYSICS_NAMES:
        ld.setdefault(n_, sp.Symbol(n_, **kw))
    # 任意标量/分量函数：验证矢量恒等式必须用一般函数，常数分量会让导数恒等式平凡成立。
    # 注意："f" 与 "g" 已在 PHYSICS_NAMES 中注册为物理量符号（频率 / 动量密度），不再重复作为 Function 占位。
    for n_ in ("h", "f1", "f2", "f3", "g1", "g2", "g3",
               "Ax", "Ay", "Az", "Ex", "Ey", "Ez", "Bx", "By", "Bz"):
        ld.setdefault(n_, sp.Function(n_))
    # 兜底：GUARD_SYMS 里没被 PHYSICS_NAMES 覆盖的（目前只有 Lambda）也要钉住，
    # 且排在 PHYSICS_NAMES 之后，保证既有 E/Q/S 的 real=True 行为不变。
    for n_ in GUARD_SYMS:
        ld.setdefault(n_, sp.Symbol(n_))
    return ld


def register_physics_syms():
    """--physics：把物理符号注册进当前作用域的 sym_assumptions（main() 退出时自动还原）。"""
    for n_ in PHYSICS_NAMES:
        STATE.sym_assumptions.setdefault(n_, sp.Symbol(n_, real=True))


def pparse(s, complex_syms=False):
    _guard_expr_text(s)
    return parse_expr(s, transformations=TRANS,
                      local_dict=physics_ld(complex_syms=complex_syms))


# ---------------- 3D 矢量算子（显式分量，不依赖 sympy.vector 坐标系对象） -----
def _m3(xs):
    return sp.Matrix(3, 1, list(xs))


def _as_v3(e):
    if isinstance(e, sp.Matrix):
        e = list(e)
    if isinstance(e, (list, tuple)) and len(e) == 3:
        return [sp.sympify(q) for q in e]
    raise ValueError("需要三分量矢量：[a,b,c] 或 Matrix([a,b,c])")


def _coords(opt):
    return [_sym(c.strip()) for c in opt.get("coords", "x,y,z").split(",")]


def v_cross(u, v):
    u, v = _as_v3(u), _as_v3(v)
    return _m3([u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]])


def v_dot(u, v):
    return sum(a*b for a, b in zip(_as_v3(u), _as_v3(v)))


def v_grad(f, cs):
    return _m3([sp.diff(f, c) for c in cs])


def v_div(V, cs):
    V = _as_v3(V)
    return sum(sp.diff(V[i], cs[i]) for i in range(3))


def v_curl(V, cs):
    V = _as_v3(V)
    return _m3([sp.diff(V[2], cs[1])-sp.diff(V[1], cs[2]),
                sp.diff(V[0], cs[2])-sp.diff(V[2], cs[0]),
                sp.diff(V[1], cs[0])-sp.diff(V[0], cs[1])])


def v_lap(V, cs):
    return _m3([sum(sp.diff(q, c, 2) for c in cs) for q in _as_v3(V)])


def v_conv(V, cs):
    """(V·∇)V —— 对流导数项，(∇×V)×V 恒等式里会出现。"""
    V = _as_v3(V)
    return _m3([sum(V[k]*sp.diff(V[i], cs[k]) for k in range(3)) for i in range(3)])


def v_dyad(x, J, part="sym"):
    """并矢 xJ 的对称 / 反对称部分（§5.4 多极展开要用）。"""
    x, J = _as_v3(x), _as_v3(J)
    M = sp.Matrix(3, 3, lambda i, j: x[i]*J[j])
    return (M + M.T)/2 if part.startswith("sym") else (M - M.T)/2


def vfuncs(cs):
    return {
        "cross": v_cross, "dot": v_dot,
        "div": lambda V: v_div(V, cs),
        "curl": lambda V: v_curl(V, cs),
        "grad": lambda f: v_grad(f, cs),
        "lap": lambda V: v_lap(V, cs),
        "conv": lambda V: v_conv(V, cs),
        "norm2": lambda V: v_dot(V, V),
        "dyad": lambda x, J: v_dyad(x, J, "sym"),
        "dyad_a": lambda x, J: v_dyad(x, J, "antisym"),
    }


def vparse(s, cs):
    _guard_expr_text(s)
    ld = physics_ld()
    ld.update(vfuncs(cs))
    return parse_expr(s, transformations=TRANS, local_dict=ld)


def _vsimp(e):
    if isinstance(e, sp.Matrix):
        return e.applyfunc(lambda q: sp.simplify(q))
    return sp.simplify(e)


def _vzero(e):
    if isinstance(e, sp.Matrix):
        return all(sp.simplify(q) == 0 for q in e)
    return sp.simplify(e) == 0


VEC_IDENTITIES = [
    ("curl(grad f)=0",
     "curl(grad(f1(x,y,z)))", "Matrix([0,0,0])"),
    ("div(curl V)=0",
     "div(curl(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)])))", "0"),
    ("curl(curl V)=grad(div V)-lap(V)  [5.1 达朗贝尔方程]",
     "curl(curl(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)])))",
     "grad(div(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)])))"
     " - lap(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)]))"),
    ("(curl V)xV=(V.grad)V-grad(|V|^2)/2  [5.7 应力张量]",
     "cross(curl(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)])),"
     "Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)]))",
     "conv(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)]))"
     " - grad(norm2(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)])))/2"),
    ("BAC-CAB: a x (b x c)=b(a.c)-c(a.b)",
     "cross(Matrix([a1,a2,a3]),cross(Matrix([b1,b2,b3]),Matrix([c1,c2,c3])))",
     "dot(Matrix([a1,a2,a3]),Matrix([c1,c2,c3]))*Matrix([b1,b2,b3])"
     " - dot(Matrix([a1,a2,a3]),Matrix([b1,b2,b3]))*Matrix([c1,c2,c3])"),
    ("(e.x)J-(e.J)x = -e x (x x J)  [5.4 并矢反对称部分]",
     "dot(Matrix([e1,e2,e3]),Matrix([x1,x2,x3]))*Matrix([J1,J2,J3])"
     " - dot(Matrix([e1,e2,e3]),Matrix([J1,J2,J3]))*Matrix([x1,x2,x3])",
     "-cross(Matrix([e1,e2,e3]),cross(Matrix([x1,x2,x3]),Matrix([J1,J2,J3])))"),
]


def c_vec(out, pos, opt):
    """vec <op> ...  |  vec check LHS RHS  |  vec identities"""
    if not pos:
        return out.finish(ok=False, error="vec 需要子命令：cross/dot/div/curl/grad/lap/"
                                          "conv/dyad/check/identities")
    op = pos[0].lower()
    cs = _coords(opt)
    if op == "identities":
        rows, bad = [], 0
        for name, lhs, rhs in VEC_IDENTITIES:
            try:
                d = _vsimp(vparse(lhs, cs) - vparse(rhs, cs))
                ok = _vzero(d)
            except Exception as exc:
                ok, d = False, "%s: %s" % (type(exc).__name__, exc)
            bad += 0 if ok else 1
            rows.append("  %-58s %s" % (name, "PASS" if ok else "FAIL  " + str(d)[:80]))
        txt = "矢量恒等式对账（%d/%d 通过）\n" % (len(rows)-bad, len(rows)) + "\n".join(rows)
        return out.finish(result="%d/%d PASS" % (len(rows)-bad, len(rows)),
                          ok=(bad == 0), note=txt,
                          extra={"passed": len(rows)-bad, "total": len(rows),
                                 "details": rows})
    if op == "check":
        if len(pos) < 3:
            return out.finish(ok=False, error="vec check LHS RHS")
        d = _vsimp(vparse(pos[1], cs) - vparse(pos[2], cs))
        ok = _vzero(d)
        return out.finish(result=("PASS  (LHS-RHS = 0)" if ok else "FAIL  (LHS-RHS = %s)" % d),
                          ok=ok)
    if op == "dyad":
        if len(pos) < 3:
            return out.finish(ok=False, error="vec dyad X J [--part antisym]")
        M = v_dyad(vparse(pos[1], cs), vparse(pos[2], cs),
                   "antisym" if str(opt.get("part", "sym")).startswith("anti") else "sym")
        return _emit(out, M)
    fn = {"cross": lambda: v_cross(vparse(pos[1], cs), vparse(pos[2], cs)),
          "dot": lambda: v_dot(vparse(pos[1], cs), vparse(pos[2], cs)),
          "div": lambda: v_div(vparse(pos[1], cs), cs),
          "curl": lambda: v_curl(vparse(pos[1], cs), cs),
          "grad": lambda: v_grad(vparse(pos[1], cs), cs),
          "lap": lambda: v_lap(vparse(pos[1], cs), cs),
          "conv": lambda: v_conv(vparse(pos[1], cs), cs)}.get(op)
    if fn is None:
        return out.finish(ok=False, error="未知 vec 子命令: %s" % op)
    return _emit(out, _vsimp(fn()))


# ---------------- 相量 / 时间平均 -------------------------------------------
def c_phasor(out, pos, opt):
    """phasor avg A B [--cross] | phasor check LHS RHS | phasor rms A"""
    if not pos:
        return out.finish(ok=False, error="phasor 需要子命令：avg/check/rms")
    op = pos[0].lower()
    ld = physics_ld(complex_syms=True)
    ld.update({"cross": v_cross, "dot": v_dot})

    def pp(s):
        _guard_expr_text(s)
        return parse_expr(s, transformations=TRANS, local_dict=ld)

    if op == "avg":
        if len(pos) < 3:
            return out.finish(ok=False, error="phasor avg A B [--cross]")
        A, B = pp(pos[1]), pp(pos[2])
        if opt.get("cross"):
            prod = v_cross([sp.conjugate(q) for q in _as_v3(A)], B)
            res = prod.applyfunc(lambda q: sp.simplify(sp.re(q)/2))
        else:
            a, b = ([sp.conjugate(q) for q in _as_v3(A)], _as_v3(B)) \
                if isinstance(A, sp.Matrix) or isinstance(B, sp.Matrix) else (sp.conjugate(A), B)
            res = sp.simplify(sp.re(v_dot(a, b))/2) if isinstance(a, list) \
                else sp.simplify(sp.re(a*b)/2)
        return _emit(out, res)
    if op == "rms":
        A = pp(pos[1])
        return _emit(out, sp.simplify(sp.Abs(A)/sp.sqrt(2)))
    if op == "check":
        if len(pos) < 3:
            return out.finish(ok=False, error="phasor check LHS RHS")
        A, B = pp(pos[1]), pp(pos[2])
        d = sp.simplify(A - B)
        if isinstance(d, sp.Matrix):
            d = d.applyfunc(sp.simplify)
        sym_ok = _vzero(d)
        # 随机复数点数值兜底：防 SymPy 的 re()/conjugate() 在假设不足时静默给 0
        rng = random.Random(20261108)
        syms = sorted(A.free_symbols | B.free_symbols, key=str)
        num_ok = True
        for _ in range(3):
            pairs = {s: complex(rng.uniform(-2, 2), rng.uniform(-2, 2)) for s in syms}
            try:
                da = (A - B).subs(pairs)
                if hasattr(da, "applyfunc"):
                    da = da.applyfunc(lambda q: complex(sp.N(q)))
                    bad = max(abs(complex(q)) for q in da)
                else:
                    bad = abs(complex(sp.N(da)))
                if bad > 1e-8:
                    num_ok = False
            except Exception:
                num_ok = False
        ok = sym_ok and num_ok
        return out.finish(result="PASS  (符号差=0, 3 点复数抽检通过)" if ok
                          else "FAIL  (符号差=%s, 数值抽检=%s)" % (d, num_ok), ok=ok)
    return out.finish(ok=False, error="未知 phasor 子命令: %s" % op)


# ---------------- 量纲核对（SI 七维指数向量） --------------------------------
# [M, L, T, I, Θ, N, J] = kg, m, s, A, K, mol, cd 的指数
SI_LABELS = ("kg", "m", "s", "A", "K", "mol", "cd")
DIM_TABLE = {
    "E": (1, 1, -3, -1, 0, 0, 0),      # V/m
    "B": (1, 0, -2, -1, 0, 0, 0),      # T
    "H": (0, -1, 0, 1, 0, 0, 0),       # A/m
    "D": (0, -2, 1, 1, 0, 0, 0),       # C/m^2
    "A": (1, 1, -2, -1, 0, 0, 0),      # Wb/m
    "J": (0, -2, 0, 1, 0, 0, 0),       # A/m^2
    "S": (1, 0, -3, 0, 0, 0, 0),       # W/m^2
    "Q": (0, 0, 1, 1, 0, 0, 0),        # C
    "P": (1, 2, -3, 0, 0, 0, 0),       # W
    "p": (0, 1, 1, 1, 0, 0, 0),        # C·m
    "m": (1, 0, 0, 0, 0, 0, 0),        # kg
    "g": (1, -2, -1, 0, 0, 0, 0),      # 动量密度
    "j": (1, -1, -1, 0, 0, 0, 0),      # 角动量密度
    "w": (1, -1, -2, 0, 0, 0, 0),      # 能量密度
    "mu0": (1, 1, -2, -2, 0, 0, 0),    # H/m
    "eps0": (-1, -3, 4, 2, 0, 0, 0),   # F/m
    "mu": (1, 1, -2, -2, 0, 0, 0),
    "eps": (-1, -3, 4, 2, 0, 0, 0),
    "c": (0, 1, -1, 0, 0, 0, 0),
    "v": (0, 1, -1, 0, 0, 0, 0),
    "rho": (0, -3, 1, 1, 0, 0, 0),
    "sigma": (-1, -3, 3, 2, 0, 0, 0),  # S/m (电导率)
    "k": (0, -1, 0, 0, 0, 0, 0),
    "omega": (0, 0, -1, 0, 0, 0, 0),
    "lam": (0, 1, 0, 0, 0, 0, 0), "l": (0, 1, 0, 0, 0, 0, 0),
    "a": (0, 1, 0, 0, 0, 0, 0), "b": (0, 1, 0, 0, 0, 0, 0),
    "R": (0, 1, 0, 0, 0, 0, 0), "r": (0, 1, 0, 0, 0, 0, 0),
    "x": (0, 1, 0, 0, 0, 0, 0), "y": (0, 1, 0, 0, 0, 0, 0),
    "z": (0, 1, 0, 0, 0, 0, 0),
    "t": (0, 0, 1, 0, 0, 0, 0), "T": (0, 0, 1, 0, 0, 0, 0),
    "phi": (1, 2, -3, -1, 0, 0, 0), "varphi": (1, 2, -3, -1, 0, 0, 0),
    "V": (1, 2, -3, -1, 0, 0, 0), "I0": (0, 0, 0, 1, 0, 0, 0),
    "theta": (0, 0, 0, 0, 0, 0, 0), "psi": (0, 0, 0, 0, 0, 0, 0),
    "n": (0, 0, 0, 0, 0, 0, 0), "f": (0, 0, -1, 0, 0, 0, 0),
}


def _dim_str(d):
    parts = ["%s^%s" % (lab, sp.nsimplify(e)) for lab, e in zip(SI_LABELS, d) if e != 0]
    return "·".join(parts) if parts else "1 (无量纲)"


def _dim_of(e, defs, unknown, depth=0):
    z = (0,)*7
    if e.is_Number:
        return z
    if e.is_Symbol:
        if e.name in defs:
            return defs[e.name]
        unknown.add(e.name)
        return z
    if e.is_Add:
        dims = [_dim_of(a, defs, unknown, depth+1) for a in e.args]
        if any(d != dims[0] for d in dims[1:]):
            raise ValueError("量纲不齐（加法各项量纲不同）: %s" % [d for d in dims])
        return dims[0]
    if e.is_Mul:
        out = list(z)
        for a in e.args:
            d = _dim_of(a, defs, unknown, depth+1)
            out = [x+y for x, y in zip(out, d)]
        return tuple(out)
    if e.is_Pow:
        d = _dim_of(e.base, defs, unknown, depth+1)
        if e.exp.free_symbols:
            raise ValueError("指数含自由符号，无法判量纲: %s" % e)
        q = sp.Rational(e.exp)
        return tuple(q*x for x in d)
    # ⚠️ 下面这段曾经是「一律返回无量纲 + 只把函数名丢进 unknown」，两个后果都是**静默错答案**：
    #   ① `sin(E)` 不会报「参数带量纲」，直接给无量纲；
    #   ② 未知函数 `f(x)` 的量纲同样被当成 1。
    # 现改为：已知超越函数必须参数无量纲（否则报错），未定义函数按「量纲未知」登记、交给上层报错。
    if isinstance(e, AppliedUndef):
        unknown.add("%s(...)" % e.func.__name__)
        for a in e.args:
            _dim_of(a, defs, unknown, depth+1)   # 参数里的表外符号也要登记出来
        return z
    if isinstance(e, sp.Function):
        for a in e.args:
            da = _dim_of(a, defs, unknown, depth+1)
            if any(da):
                raise ValueError("%s 的参数必须无量纲，但 %s 的量纲是 %s"
                                 % (e.func.__name__, a, _dim_str(da)))
        return z
    unknown.add(str(e.func.__name__))
    return z


def _dim_defs(opt):
    defs = dict(DIM_TABLE)
    extra = opt.get("defs")
    if extra is True:
        raise ValueError('--defs 需要取值，如 --defs "alpha:0,0,0,0,0,0,0"')
    if extra:
        for item in str(extra).split(";"):
            if ":" not in item:
                continue
            k, v = item.split(":", 1)
            vec = tuple(sp.Rational(x) for x in v.split(","))
            if len(vec) != 7:
                raise ValueError("--defs 量纲向量必须恰有 7 个分量 [M,L,T,I,Θ,N,J]，收到 %r (%d 个)" % (item, len(vec)))
            defs[k.strip()] = vec
    return defs


def c_dim(out, pos, opt):
    """dim of EXPR | dim check EXPR1 EXPR2 [--defs "Q:0,0,1,1,0,0,0"] [--assume-dimensionless]

    内置表 DIM_TABLE 的键是**物理量符号**，不是 SI 单位名：`A` 是矢量势（Wb/m，不是安培）、
    `m` 是质量（不是米）、`t` 是时间、`T` 也是时间。`kg / s / K / mol / cd` 与「米」都不在内。
    表外符号默认**报错**（--assume-dimensionless 才按无量纲放行）。
    """
    if len(pos) < 2:
        return out.finish(ok=False, error="dim of EXPR  |  dim check EXPR1 EXPR2")
    op, defs = pos[0].lower(), _dim_defs(opt)
    unknown = set()

    def one(s):
        return _dim_of(pparse(s), defs, unknown)

    def _refuse(unk):
        """表外符号 → 明确拒绝，不再静默按无量纲算。"""
        if not unk or opt.get("assume-dimensionless"):
            return None
        return (
            "无法判量纲：这些符号不在内置表里 —— %s\n"
            "  · 内置表的键是**物理量符号**，不是 SI 单位名：A=矢量势(Wb/m) 而非安培、"
            "m=质量 而非米、t/T=时间；kg / s / K / mol / cd 与「米」都没有内置。\n"
            "  · 按单位式算请自己给定义，例如 kg·m/s²：\n"
            "      --defs \"kg:1,0,0,0,0,0,0;m:0,1,0,0,0,0,0;s:0,0,1,0,0,0,0\"\n"
            "    （--defs 的向量是 [kg,m,s,A,K,mol,cd] 七个指数，用分号分隔多项）\n"
            "  · 若确认它们确实无量纲，再加 --assume-dimensionless 显式放行。"
            % ", ".join(sorted(unk))
        )

    if op == "of":
        d = one(pos[1])
        msg = _refuse(unknown)
        if msg:
            return out.finish(ok=False, error=msg)
        return _emit(out, "[%s]  %s%s" % (", ".join(map(str, d)), _dim_str(d),
                                          "  (--assume-dimensionless 生效，未知符号按无量纲处理: %s)"
                                          % sorted(unknown) if unknown else ""))
    if op == "check":
        if len(pos) < 3:
            return out.finish(ok=False, error="dim check EXPR1 EXPR2")
        d1 = one(pos[1])
        u1, unknown = set(unknown), set()      # 两侧分别登记，避免互相掩盖
        d2 = one(pos[2])
        msg = _refuse(u1 | unknown)
        if msg:
            return out.finish(ok=False, error=msg)
        ok = d1 == d2
        return out.finish(result="%s  L:[%s] %s   R:[%s] %s" %
                          ("PASS" if ok else "FAIL", ",".join(map(str, d1)), _dim_str(d1),
                           ",".join(map(str, d2)), _dim_str(d2)), ok=ok)
    return out.finish(ok=False, error="未知 dim 子命令: %s（of/check）" % op)


# ---------------- 变分原理：Euler–Lagrange 方程 ------------------------------
# 书上 §15.1（拉氏理论）/ §15.4（经典场论的哈氏形式）的出发点。
# 用 SymPy 的 euler_equations 做主路径，同时用「手写公式」独立再算一遍做对账：
# 两条路径必须给出同一个左端，否则说明某一方对 Der求导/全导数 的处理有偏差。
def _el_manual(L, f, varns):
    """手写 Euler–Lagrange：∂L/∂φ − ∂_μ( ∂L/∂(∂_μφ) ) 。
    单自变量时退化为 ∂L/∂q − d/dt(∂L/∂q̇)。"""
    s = sp.diff(L, f)
    for v in varns:
        s -= sp.diff(sp.diff(L, sp.Derivative(f, v)), v)
    return sp.expand(s)


def c_variation(out, pos, opt):
    """variation LAGRANGIAN "q(t)" "t"
    变分原理：从拉氏量得 Euler–Lagrange 方程。单自变量为有限自由度，多自变量为场论。

        variation "Derivative(q(t),t)^2/2 - q(t)^2/2" "q(t)" "t"
        variation "..." "phi(t,x,y,z)" "t,x,y,z"
    """
    from sympy.calculus.euler import euler_equations
    if len(pos) != 3:
        raise ValueError(
            '用法: variation LAGRANGIAN "q(t)" "t"          # 有限自由度\n'
            '   或: variation LAGRANGIAN "phi(t,x,y,z)" "t,x,y,z"   # 场论\n'
            '   例: variation "Derivative(q(t),t)^2/2 - q(t)^2/2" "q(t)" "t"\n'
            '   提示：拉氏量里导数请写成 Derivative(q(t),t)，不要写 q\'。')
    L = parse(pos[0])
    funcs = [parse(s) for s in _split(pos[1])]
    varns = [parse(s) for s in _split(pos[2])]
    for f in funcs:
        if not isinstance(f, AppliedUndef):
            raise ValueError("被变分的场必须写成函数形式（q(t) / phi(t,x,y,z)），收到: %s" % f)
        if not set(varns) <= set(f.args):
            raise ValueError("%s 的自变量与给定自变量 %s 不匹配"
                             % (f, [str(v) for v in varns]))
    for v in varns:
        if not getattr(v, "is_Symbol", False):
            raise ValueError("自变量必须是符号，收到: %s" % v)

    header_lines = [
        "拉氏量: $%s$" % sp.latex(L),
        "变分对象: %s    自变量: %s"
        % (", ".join(str(f) for f in funcs), ", ".join(str(v) for v in varns)),
        "模式: %s" % ("有限自由度（1 个自变量）" if len(varns) == 1
                      else "场论（%d 个自变量）" % len(varns)),
    ]

    eqs = euler_equations(L, funcs, varns)
    if not eqs:
        return out.finish(ok=False,
                          error="Euler–Lagrange 没有给出方程：拉氏量可能根本不依赖这些场")
    if len(eqs) != len(funcs):
        return out.finish(ok=False,
                          error="方程数(%d) != 场数(%d)，结果不可信" % (len(eqs), len(funcs)))

    lines, ok_all = list(header_lines), True
    for f, eq in zip(funcs, eqs):
        lhs = sp.expand(eq.lhs - eq.rhs)          # 统一成「左端 = 0」
        lines.append("  [%s]  %s  = 0" % (f, sp.sstr(lhs)))
        # 对账：手写公式独立再算一遍。两条路径必须给出同一左端。
        man = _el_manual(L, f, varns)
        d = sp.simplify(lhs - man)
        same = (d == 0)
        ok_all = ok_all and same
        lines.append("        对账 ∂L/∂φ − ∂_μ∂L/∂(∂_μφ) 独立重算 → %s%s"
                     % ("PASS" if same else "FAIL",
                        "" if same else "（差 %s）" % sp.sstr(d)))
        if len(varns) == 1:
            order = sp.ode_order(sp.Eq(lhs, 0), f)
            lines.append("        常微分方程阶数: %d" % order)
    lines.append("共 %d 个 Euler–Lagrange 方程；对账 %s"
                 % (len(eqs), "全部一致 → PASS" if ok_all else "存在不一致 → FAIL"))
    if out.as_json:
        return out.finish([str(sp.expand(e.lhs - e.rhs)) for e in eqs], ok=ok_all,
                          extra={"n": len(eqs), "agree": ok_all})
    print("\n".join(lines))
    _print_timing(out)
    return 0 if ok_all else 1





_ZERO = S.Zero


# ============================================================ 小工具
def _gx(X):
    """坐标：允许 "t,x,y,z" / 符号列表 / 字符串列表。"""
    if isinstance(X, str):
        return _gr_coords(X)
    return [x if isinstance(x, sp.Basic) else _parse(str(x)) for x in X]


def _gseq(v):
    """把 "[a,b,c]" / "a,b,c" / list / tuple 统一成元素列表（不解析元素）。"""
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            v = v[1:-1]
        return _split(v)
    return list(v)


def _ge(v):
    """单个分量：表达式原样，字符串走 _parse。"""
    return v if isinstance(v, sp.Basic) else _parse(str(v))


def _parse_structure(spec):
    """解析结构常数 f^a_{bc}，返回 (dict (a,b,c)->expr, dim)。

    字符串格式（推荐）：分号分隔的条目，每条 ``a,b,c:值``（值省略 = 1），如 SU(2)：
        "1,2,3:1; 2,3,1:1; 3,1,2:1"
    自动按 f^a_{bc} = −f^a_{cb} 补全反对称伙伴（显式给出的条目优先，不会被覆盖）。

    也接受 dict {(a,b,c): expr}：**按原样使用，不补全**（做反例对照用；若 f 对 b↔c
    不对称，F 的反对称性检查会如实 FAIL）。

    dim = 出现过的最大群指标；spec 为 None/True 时返回 (None, 0) 表示阿贝尔。
    """
    if spec is None or spec is True:
        return None, 0
    if isinstance(spec, dict):
        out = {(int(a), int(b), int(c)): _ge(v) for (a, b, c), v in spec.items()}
        if not out:
            return None, 0
        return out, max(max(k) for k in out)
    explicit = {}
    for ent in str(spec).replace("；", ";").replace("|", ";").split(";"):
        ent = ent.strip()
        if not ent:
            continue
        if ":" in ent:
            k, v = ent.split(":", 1)
            val = _ge(v.strip())
        else:
            k, val = ent, S.One
        try:
            idx = [int(t.strip()) for t in k.split(",")]
        except ValueError:
            raise ValueError('--structure 条目 "%s" 不是 "a,b,c:值" 形式' % ent)
        if len(idx) != 3:
            raise ValueError('--structure 条目 "%s" 需要 3 个群指标（a,b,c）' % ent)
        a, b, c = idx
        if a < 1 or b < 1 or c < 1:
            raise ValueError("结构常数指标从 1 开始（f^a_bc），收到 %s" % (idx,))
        explicit[(a, b, c)] = val

    out = dict(explicit)
    for (a, b, c), v in explicit.items():
        if (a, c, b) not in explicit:
            out[(a, c, b)] = -v          # 反对称伙伴
    dim = max(max(k) for k in out) if out else 0
    return out, dim


def _gauge_amps(A, n, dim):
    """把 A 归一化成 {a: [A^a_0, …, A^a_{n−1}]}；阿贝尔用 a=0 这一层。"""
    if dim == 0:
        seq = _gseq(A)
        if len(seq) != n:
            raise ValueError("A 需要 %d 个分量（A_μ，μ=0..%d），收到 %d 个"
                             % (n, n - 1, len(seq)))
        return {0: [_ge(x) for x in seq]}

    if isinstance(A, dict):
        raw = {int(a): _gseq(v) for a, v in A.items()}
    else:
        seq = _gseq(A)
        raw = {}
        for i, v in enumerate(seq):
            nested = isinstance(v, (list, tuple)) or (
                isinstance(v, str) and v.strip().startswith("["))
            if not nested:
                raise ValueError(
                    "非阿贝尔情形 A 必须是「每群指标一组」的嵌套列表，"
                    '如 "[[a,0,0,0],[0,b,0,0],[0,0,0,0]]"；收到第 %d 个元素 %r'
                    % (i + 1, v))
            raw[i + 1] = _gseq(v)

    out = {}
    for a in range(1, dim + 1):
        comp = [_ge(x) for x in raw.get(a, [])]
        if len(comp) > n:
            raise ValueError("A^%d 给了 %d 个分量，超过时空维数 %d" % (a, len(comp), n))
        out[a] = comp + [_ZERO] * (n - len(comp))
    return out


def _tri(flag):
    return "PASS" if flag else "FAIL"


# ============================================================ 核心：_gauge_field
def _gauge_field(A, X, structure=None, simp=True):
    """规范场强 F_μν（阿贝尔）/ F^a_μν（非阿贝尔）。

    A: 长度 n 的列表（A_μ，μ=0..n−1）。
       非阿贝尔时给「每群指标一组」的嵌套列表（或 dict {a: [...]}），a 从 1 开始。
    structure: None（阿贝尔）或 dict (a,b,c)->expr（f^a_bc）；也接受 _parse_structure
       的字符串格式（"1,2,3:1; 2,3,1:1; 3,1,2:1"）。
    返回 dict：
        F       {(mu,nu): expr}（阿贝尔）或 {(a,mu,nu): expr}（非阿贝尔，全 16×dim 项）
        anti    bool：F_μν + F_νμ = 0 是否恒成立
        bianchi bool 或 None：∂_[λF_μν]=0（阿贝尔）/ D_[λF^a_μν]=0（非阿贝尔）；
                n<3 时三元组为空，视为平凡成立（返回 True 并写进 lag_msg）
        dim     规范群维数（阿贝尔 0）
        lag_msg 已实现/未实现清单（不装懂）
    另附 anti_bad / bianchi_bad（失败的具体指标）、amps、n、X、kind、structure、ms。

    说明：F 全为下指标分量，∂_μA_ν − ∂_νA_μ 不需要度规，故本实现不引入度规，
    也不做升指标（F^{μν} 需要时请自行用 g^{μα}g^{νβ} 收缩）。
    """
    t0 = time.perf_counter()
    X = _gx(X)
    n = len(X)
    st, dim = _parse_structure(structure)
    if st is not None and dim == 0:
        raise ValueError("给出了 --structure 但没有任何非零结构常数")
    amps = _gauge_amps(A, n, dim)

    F = {}
    anti_bad = []

    if dim == 0:
        A0 = amps[0]
        # 每个有序对**独立**计算（不靠 F_νμ = −F_μν 抄），下面的反对称检查才是真检查
        for mu in range(n):
            for nu in range(n):
                if mu == nu:
                    F[(mu, nu)] = _ZERO
                else:
                    v = sp.diff(A0[nu], X[mu]) - sp.diff(A0[mu], X[nu])
                    F[(mu, nu)] = _gr_simp(v) if simp else v
        for mu in range(n):
            for nu in range(mu + 1, n):
                if F[(mu, nu)] + F[(nu, mu)] != 0:
                    anti_bad.append((mu, nu))
    else:
        by_a = {}
        for (a, b, c), f in st.items():
            if f != 0:
                by_a.setdefault(a, []).append((b, c, f))
        for a in range(1, dim + 1):
            Aa = amps[a]
            terms = by_a.get(a, [])
            for mu in range(n):
                for nu in range(n):
                    if mu == nu:
                        F[(a, mu, nu)] = _ZERO
                    else:
                        v = sp.diff(Aa[nu], X[mu]) - sp.diff(Aa[mu], X[nu])
                        for b, c, f in terms:
                            v += f * amps[b][mu] * amps[c][nu]
                        F[(a, mu, nu)] = _gr_simp(v) if simp else v
            for mu in range(n):
                for nu in range(mu + 1, n):
                    if F[(a, mu, nu)] + F[(a, nu, mu)] != 0:
                        anti_bad.append((a, mu, nu))

    # ---------------------------------------------------------------- Bianchi
    bianchi_bad = []
    if n < 3:
        bianchi = True                      # 三元组为空，平凡成立
    elif dim == 0:
        for i, j, k in itertools.combinations(range(n), 3):
            # ∂_λF_μν + ∂_μF_νλ + ∂_νF_λμ  （(λ,μ,ν) = (i,j,k)）
            s = (sp.diff(F[(j, k)], X[i]) + sp.diff(F[(k, i)], X[j])
                 + sp.diff(F[(i, j)], X[k]))
            s = _gr_simp(s) if simp else s
            if s != 0:
                bianchi_bad.append((i, j, k))
        bianchi = not bianchi_bad
    else:
        def _D(a, lam, mu, nu):
            """D_λ F^a_μν = ∂_λF^a_μν + f^a_bc A^b_λ F^c_μν（协变导数，伴随表示）。"""
            v = sp.diff(F[(a, mu, nu)], X[lam])
            for b, c, f in by_a.get(a, []):
                v += f * amps[b][lam] * F[(c, mu, nu)]
            return v

        for a in range(1, dim + 1):
            for i, j, k in itertools.combinations(range(n), 3):
                s = _D(a, i, j, k) + _D(a, j, k, i) + _D(a, k, i, j)
                s = _gr_simp(s) if simp else s
                if s != 0:
                    bianchi_bad.append((a, i, j, k))
        bianchi = not bianchi_bad

    # ---------------------------------------------------------------- 结论
    if dim == 0:
        kind = "abelian"
        lag = ("已实现：F_μν=∂_μA_ν−∂_νA_μ；反对称性；齐次 Maxwell（Bianchi）"
               "∂_[λF_μν]=0；规范不变性（用 _gauge_invariance 实算复核）；"
               "协变导数 D_μφ=∂_μφ+A_μφ（_gauge_covd，单位电荷）。"
               "未实现：非阿贝尔（需 --structure）；升指标 F^{μν}（本实现不引入度规）。")
    else:
        kind = "yang-mills"
        lag = ("已实现：F^a_μν=∂_μA^a_ν−∂_νA^a_μ+f^a_bc A^b_μA^c_ν；反对称性"
               "（f^a_bc 按 b↔c 反对称自动补全）；非阿贝尔 Bianchi D_[λF^a_μν]=0"
               "（含 f·A·F 项）；协变导数（伴随表示）"
               "(D_μφ)^a=∂_μφ^a+f^a_bc A^b_μφ^c（_gauge_covd）。"
               "未实现：升指标；有限规范变换 U F U^{-1} 的协变律（只做了流代数层面的"
               "Bianchi，没做 F→UFU^{-1} 的验证）。")
    if n < 3:
        lag += " 注意：n=%d<3，Bianchi 的独立三元组为空，判定为平凡成立。" % n

    ms = (time.perf_counter() - t0) * 1000
    return {"F": F, "anti": not anti_bad, "bianchi": bianchi, "dim": dim,
            "lag_msg": lag, "kind": kind, "n": n, "X": X, "amps": amps,
            "structure": st, "anti_bad": anti_bad, "bianchi_bad": bianchi_bad,
            "ms": ms}


# ============================================================ 协变导数（附加）
def _gauge_covd(A, X, phi, structure=None, simp=True):
    """D_μ φ。

    阿贝尔：      D_μφ = ∂_μφ + A_μ φ            （φ 为单个表达式，单位电荷）
    非阿贝尔：    (D_μφ)^a = ∂_μφ^a + f^a_bc A^b_μ φ^c   （伴随表示）

    返回 {"D": {(mu,): expr} 或 {(a,mu): expr}, "dim":…, "kind":…}。
    升指标、U(1) 任意电荷 e（D=∂+i e A）未实现。
    """
    t0 = time.perf_counter()
    X = _gx(X)
    n = len(X)
    st, dim = _parse_structure(structure)
    amps = _gauge_amps(A, n, dim)
    D = {}
    if dim == 0:
        p = _ge(phi)
        for mu in range(n):
            v = sp.diff(p, X[mu]) + amps[0][mu] * p
            D[(mu,)] = _gr_simp(v) if simp else v
        kind = "abelian"
    else:
        if isinstance(phi, dict):
            praw = {int(a): _ge(v) for a, v in phi.items()}
        else:
            seq = _gseq(phi)
            if len(seq) == 1 and not isinstance(seq[0], (list, tuple, str)):
                raise ValueError("非阿贝尔的 φ 需要 dim=%d 个分量" % dim)
            praw = {i + 1: _ge(v) for i, v in enumerate(seq)}
        ph = {a: praw.get(a, _ZERO) for a in range(1, dim + 1)}
        for a in range(1, dim + 1):
            for mu in range(n):
                v = sp.diff(ph[a], X[mu])
                for (sa, b, c), f in st.items():
                    if sa != a or f == 0:
                        continue
                    v += f * amps[b][mu] * ph[c]
                D[(a, mu)] = _gr_simp(v) if simp else v
        kind = "yang-mills"
    return {"D": D, "dim": dim, "kind": kind, "n": n, "X": X,
            "ms": (time.perf_counter() - t0) * 1000}


# ============================================================ 规范不变性（实算）
def _gauge_invariance(A, X, lam=None, structure=None, simp=True):
    """A_μ → A_μ + ∂_μΛ 后重算 F，逐分量验证 F 不变（差分恒为 0）。

    只对阿贝尔有意义：非阿贝尔下 F 不是不变量，而是协变（F → U F U^{-1}），
    有限变换本实现未做，故直接返回 ok=None 并说明，不假装通过。
    """
    t0 = time.perf_counter()
    X = _gx(X)
    n = len(X)
    st, dim = _parse_structure(structure)
    if dim != 0:
        return {"ok": None, "diffs": {}, "lam": None, "n": n, "X": X,
                "note": ("非阿贝尔规范变换下 F→U F U^{-1} 而非不变，"
                         "本实现未做有限规范变换，故不提供该项检查"),
                "ms": (time.perf_counter() - t0) * 1000}

    if lam is None:
        # 默认 Λ 取二次多项式：含交叉项 t·x 等，∂_μ∂_νΛ 与 ∂_ν∂_μΛ 必须对上，
        # 这是对实现顺序的一次真实检验（不是恒等式上的自娱自乐）。
        lam = _ZERO
        for i in range(n):
            lam += sp.Symbol("lam%d" % i) * X[i]
        for i in range(n):
            for j in range(i, n):
                lam += sp.Symbol("lam%d%d" % (i, j)) * X[i] * X[j]
    lam = _ge(lam)

    amps = _gauge_amps(A, n, dim)
    A0 = amps[0]
    G0 = _gauge_field(A0, X, None, simp)
    A1 = [A0[mu] + sp.diff(lam, X[mu]) for mu in range(n)]
    G1 = _gauge_field(A1, X, None, simp)

    diffs = {}
    for mu in range(n):
        for nu in range(n):
            d = G1["F"][(mu, nu)] - G0["F"][(mu, nu)]
            diffs[(mu, nu)] = _gr_simp(d) if simp else d
    ok = all(v == 0 for v in diffs.values())
    bad = {k: v for k, v in diffs.items() if v != 0}
    note = ("A_μ → A_μ + ∂_μΛ 下 F 逐分量不变（%d 个分量差分全为 0）" % len(diffs)
            if ok else "规范不变性失败：%d 个分量差分非零" % len(bad))
    return {"ok": ok, "diffs": diffs, "bad": bad, "lam": lam, "n": n, "X": X,
            "F0": G0["F"], "F1": G1["F"], "note": note,
            "ms": (time.perf_counter() - t0) * 1000}


# ============================================================ 打印
def _glbl(k):
    if len(k) == 2:
        return "F_%d%d" % k
    return "F^%d_%d%d" % k


def _gauge_lines(Gf, A, X, show_all=False):
    """打印用字符串列表。"""
    X = Gf.get("X", _gx(X))
    n, dim, F = Gf["n"], Gf["dim"], Gf["F"]
    if dim == 0:
        lines = ["规范场强 F_μν = ∂_μA_ν − ∂_νA_μ（阿贝尔 / 电磁场）"]
        lines.append("  A_μ = (%s)" % ", ".join(str(e) for e in Gf["amps"][0]))
    else:
        lines = ["规范场强 F^a_μν = ∂_μA^a_ν − ∂_νA^a_μ + f^a_bc A^b_μ A^c_ν"
                 "（非阿贝尔，dim = %d）" % dim]
        for a in range(1, dim + 1):
            lines.append("  A^%d_μ = (%s)" % (a, ", ".join(str(e) for e in Gf["amps"][a])))
        nf = len([1 for (a, b, c), v in Gf["structure"].items() if v != 0])
        lines.append("  结构常数：%d 个非零分量（f^a_bc 按 b↔c 反对称补全）" % nf)
    lines.append("  坐标顺序 (%s)；共 %d 个分量" % (", ".join(str(x) for x in X), len(F)))

    ent = sorted(F.items())
    nz = [(k, v) for k, v in ent if v != 0]
    shown = ent if show_all else nz
    for k, v in shown:
        lines.append("  [%s] = %s" % (_glbl(k), v))
    if not nz:
        lines.append("  （全部分量为零）")
    lines.append("非零 %d / 共 %d" % (len(nz), len(ent)))

    lines.append("%s → %s" % ("反对称 F^a_μν + F^a_νμ = 0" if dim else
                              "反对称 F_μν + F_νμ = 0", _tri(Gf["anti"])))
    if Gf["anti_bad"]:
        lines.append("  违反分量: %s" % ", ".join(_glbl(k) for k in Gf["anti_bad"]))
    if dim == 0:
        bl = "Bianchi ∂_[λF_μν] = 0"
    else:
        bl = "Bianchi D_[λF^a_μν] = 0（D_λF^a_μν = ∂_λF^a_μν + f^a_bc A^b_λ F^c_μν）"
    lines.append("%s → %s" % (bl, _tri(Gf["bianchi"]) if Gf["bianchi"] is not None
                              else "未实现"))
    if Gf["bianchi_bad"]:
        lines.append("  违反分量: %s"
                     % ", ".join("(%s)" % ",".join(str(i) for i in k)
                                 for k in Gf["bianchi_bad"]))
    lines.append("规范群维数 dim = %d%s" % (dim, "（阿贝尔）" if dim == 0 else ""))
    lines.append("说明: " + Gf["lag_msg"])
    lines.append("耗时: %.1f ms" % Gf["ms"])
    return lines


# ============================================================ 分支体（可粘贴）
def _gauge_branch(out, A, X, opt, simp):
    """对应 c_gauge 里的 `if op == "field":` 分支体。"""
    st = opt.get("structure")
    if st is True:
        raise ValueError('--structure 需要取值，如 --structure "1,2,3:1; 2,3,1:1; 3,1,2:1"')
    show_all = bool(opt.get("all"))
    G = _gauge_field(A, X, st, simp)
    lines = _gauge_lines(G, A, X, show_all)
    nz = {_glbl(k): str(v) for k, v in sorted(G["F"].items()) if v != 0}
    if out.as_json:
        return out.finish(nz, ok=bool(G["anti"] and G["bianchi"]),
                          note="dim=%d，非零 %d" % (G["dim"], len(nz)),
                          extra={"dim": G["dim"], "kind": G["kind"],
                                 "anti": G["anti"], "bianchi": G["bianchi"],
                                 "F": {_glbl(k): str(v) for k, v in sorted(G["F"].items())}})
    print("\n".join(lines))
    _print_timing(out)
    return 0


# ---------------- 规范场（顶层命令 gauge）--------------------------------------
def c_gauge(out, pos, opt):
    """gauge <field|inv|covd> "A" "coords" [--structure "a,b,c:1;.."] [--lam "L"]

    阿贝尔：F_μν = ∂_μA_ν − ∂_νA_μ；非阿贝尔：F^a_μν 再加 f^a_bc A^b_μ A^c_ν。
    依据：书附录 I §I.8「规范场强与曲率」（p.309）。
    """
    if not pos:
        raise ValueError(
            '用法: gauge field "[[A0,A1,A2,A3]]" "t,x,y,z" [--structure "1,2,3:1;2,3,1:1;3,1,2:1"]\n'
            '  或: gauge inv  "[[A0,A1,A2,A3]]" "t,x,y,z" [--lam "Lambda"]   # 规范不变性实算\n'
            '  或: gauge covd "[[A0,A1,A2,A3]]" "t,x,y,z" "phi"              # 协变导数 D_mu')
    sub = pos[0].lower()
    rest = pos[1:]
    simp = not bool(opt.get("no-simplify"))

    if sub in ("field", "f", "strength"):
        if len(rest) < 2:
            raise ValueError('用法: gauge field "[[A0,A1,A2,A3]]" "t,x,y,z" [--structure ...]')
        return _gauge_branch(out, rest[0], rest[1], opt, simp)

    if sub in ("invariance", "inv", "gaugeinv"):
        if len(rest) < 2:
            raise ValueError('用法: gauge inv "[[A0,A1,A2,A3]]" "coords" [--lam "Lambda"]')
        lam = opt.get("lam")
        if lam is True:
            lam = None
        R = _gauge_invariance(rest[0], rest[1], lam, opt.get("structure"), simp)
        if R["ok"] is None:
            if out.as_json:
                return out.finish(None, ok=True, note=R["note"], extra={"supported": False})
            print(R["note"])
            _print_timing(out)
            return 0
        lines = ["规范不变性：A_mu -> A_mu + d_mu Lambda，重算 F 并与原 F 逐分量比较",
                 "  Lambda = %s" % R["lam"]]
        for k, v in sorted(R["diffs"].items()):
            lines.append("  d%s = %s" % (_glbl(k), v))
        lines.append("逐分量差分全为 0 → %s" % _tri(R["ok"]))
        lines.append(R["note"])
        if out.as_json:
            return out.finish(ok=R["ok"],
                              extra={"diffs": {_glbl(k): str(v)
                                               for k, v in R["diffs"].items()}})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if sub in ("covd", "covariant"):
        if len(rest) < 3:
            raise ValueError('用法: gauge covd "[[A0,A1,A2,A3]]" "coords" "phi" [--structure ...]')
        R = _gauge_covd(rest[0], rest[1], rest[2], opt.get("structure"), simp)
        lines = ["协变导数（%s）" % ("阿贝尔 D_mu phi = d_mu phi + A_mu phi"
                                     if R["dim"] == 0 else
                                     "非阿贝尔（伴随）(D_mu phi)^a = d_mu phi^a + f^a_bc A^b_mu phi^c")]
        for k, v in sorted(R["D"].items()):
            lines.append("  [D%s_%d] = %s"
                         % ("^%d" % k[0] if len(k) == 2 else "", k[-1], v))
        if out.as_json:
            return out.finish(extra={"D": {str(k): str(v) for k, v in R["D"].items()}})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    raise ValueError("未知 gauge 子命令: %s（可选: field / inv / covd）" % sub)


