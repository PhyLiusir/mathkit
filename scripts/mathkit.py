#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mathkit -- SymPy + SymEngine 统一符号计算 CLI（mathkit skill 的主入口）。

设计分三层：
  1) 路由层：命令 -> 处理器；math_tool 里已加固的命令（integrate/limit/residue/
     dsolve/summation/...）直接委托，避免重复实现与重复踩坑。
  2) 能力层：本文件新增代数、线代、数论、统计、单位、物理、逻辑、代码生成等域。
  3) 引擎层：expand/diff/simplify 可选 SymEngine 加速，带数值抽检与自动回退。

用法示例（Windows Git Bash，python 用托管 venv 绝对路径）：
  PY="/c/Users/联想/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
  "$PY" "$HOME/.workbuddy/skills/mathkit/scripts/mathkit.py" expand "(x+1)^100"
  "$PY" ... mathkit.py linalg eigen "[[1,2],[2,1]]"
  "$PY" ... mathkit.py --json factorint 2^61-1
"""

from __future__ import annotations

# time 提前到其它 import 之前，只为拿到「模块导入阶段」的起点。
# 实测 import sympy 要 1.9 s，而真正计算常常只需 0.4 s —— 不拆开报，
# 用户只会看到「这条命令跑了 2.6 秒」并误以为算法慢。
import time

_T_PROC_START = time.perf_counter()

import io
import contextlib
import json
import math
import os
import sys

import mpmath as mp
import random
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, convert_xor, rationalize)

import sympy as sp
from sympy import S

TRANS = tuple(standard_transformations) + (convert_xor, rationalize)
TRANS_FLOAT = tuple(t for t in TRANS if t is not rationalize)

# 局部字典：常见教材写法的别名映射 + 小写 e → E（--preserve-e 可关闭）
E_MAP_ENABLED = True


def _lg(x):
    return sp.log(x, 10)


ALIAS_DICT = {
    "ln": sp.log,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "arccot": sp.acot, "arcsec": sp.asec, "arccsc": sp.acsc,
    "arcsinh": sp.asinh, "arccosh": sp.acosh, "arctanh": sp.atanh,
    "lg": _lg,
}
LOCAL_DICT = dict(ALIAS_DICT)
LOCAL_DICT["e"] = sp.E

# 全局符号假设表（由 --sym "n:integer,m:positive" 注入）
SYM_ASSUMPTIONS = {}
_ASSUME_MAP = {
    "real": {"real": True},
    "pos": {"positive": True}, "positive": {"positive": True},
    "nonneg": {"nonnegative": True}, "nonnegative": {"nonnegative": True},
    "int": {"integer": True}, "integer": {"integer": True},
    "nat": {"integer": True, "positive": True}, "natural": {"integer": True, "positive": True},
    "neg": {"negative": True}, "negative": {"negative": True},
    "nz": {"nonzero": True}, "nonzero": {"nonzero": True},
}


def register_syms(spec):
    """注册符号假设：spec 形如 'n:integer,m:positive'（省略冒号默认 real）。"""
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, ass = part.split(":", 1)
        else:
            name, ass = part, "real"
        name, ass = name.strip(), ass.strip().lower()
        kw = _ASSUME_MAP.get(ass)
        if kw is None:
            raise ValueError("未知假设 '%s'（可用: %s）" % (ass, "/".join(sorted(_ASSUME_MAP))))
        SYM_ASSUMPTIONS[name] = sp.Symbol(name, **kw)


def _sym(name):
    """取积分/求和变量：若 --sym 已声明过该符号，返回【带假设】的那个，
    否则新建无假设符号。⚠️ 否则 integrand（带假设符号）与积分变量（新符号）不是同一个对象，积分会静默失败。"""
    name = name.strip()
    return SYM_ASSUMPTIONS.get(name, sp.Symbol(name))


# ---------------------------------------------------------------- 基础工具

# 全局符号防劫持表（P0-1）。
# parse_expr 的默认命名空间是 `from sympy import *`，里面有一批对象会**静默抢走**
# 物理主符号，症状分别是：
#   Q      -> AssumptionKeys        `Q^2` 抛 TypeError: unsupported operand ** 
#   S      -> SingletonRegistry     `S*Q` 抛 SympifyError
#   Lambda -> sympy.core.function.Lambda   `Lambda*r^2/3` 抛 TypeError: replace()
# 这三条都是「不报错就出错答案」或「直接崩」级别的坑，故钉成普通 Symbol。
# ⚠️ 必须是【无假设】Symbol：_sym() 造的是裸符号，若这里带 real=True，
#    两者不是同一个对象，diff 会对着「无关变量」静默求导得 0（见 _sym 注释）。
# 刻意**不**接管这些名字（保持现状，避免破坏既有用法）：
#   I（虚数单位）、e（自然常数，另有 --preserve-e）、E（自然常数，需要电场符号请用
#   --physics 或 --sym "E:real"）、N（数值求值）、O（阶记号）、gamma/beta（特殊函数，
#   dirac 命令另有约定）、zeta（Riemann zeta）、pi/oo/nan/zoo。
GUARD_SYMS = ("Q", "S", "Lambda")


def parse(s, rational=True):
    """把字符串解析为 sympy 表达式。
    ^ -> **；小数 -> Rational；e -> E；教材别名（ln/arcsin/arctan/...）-> sympy 函数；
    GUARD_SYMS 钉死被 SymPy 内置对象劫持的名字（Q/S/Lambda）；
    并叠加 --sym 注册的符号假设（优先级最高，可覆盖 GUARD_SYMS）。"""
    ld = {}
    ld.update(ALIAS_DICT)          # ln/arcsin 等别名始终可用
    if E_MAP_ENABLED:
        ld["e"] = sp.E
    for _n in GUARD_SYMS:          # 必须排在 SYM_ASSUMPTIONS 之前：--sym 说了算
        ld.setdefault(_n, sp.Symbol(_n))
    ld.update(SYM_ASSUMPTIONS)
    return parse_expr(s, transformations=(TRANS if rational else TRANS_FLOAT),
                      local_dict=ld)


def split_top(s, sep=","):
    """按顶层分隔符切分（忽略括号内的分隔符）。"""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip() != ""]


def split_top_kv(s, tok):
    """在第一个顶层 tok 处切成两半；找不到返回 None。"""
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and s.startswith(tok, i):
            return s[:i], s[i + len(tok):]
    return None


def to_mp(x):
    """sympy 数 -> mpmath 数（支持 oo）。"""
    if x == sp.oo:
        return mp.inf
    if x == -sp.oo:
        return -mp.inf
    return mp.mpf(str(sp.N(x, 30)))


def is_zero(expr):
    try:
        return sp.simplify(expr) == 0
    except Exception:
        return False


class _MT_Out:
    """统一输出：人类可读行 + 可选 JSON。
    非 JSON 模式下**逐行流式刷新**——长任务被 timeout 杀掉时仍保留已算出的内容。"""

    def __init__(self, as_json=False):
        self.as_json = as_json
        self.stream = not as_json
        self.lines = []
        self.notes = []
        self.result_str = None
        self.result_latex = None
        self.result_numeric = None

    def line(self, s=""):
        self.lines.append(s)
        if self.stream:
            print(s, flush=True)

    def set_result(self, expr, numeric_digits=20):
        self.result_str = str(expr)
        try:
            self.result_latex = sp.latex(expr)
        except Exception:
            self.result_latex = None
        try:
            self.result_numeric = str(sp.N(expr, numeric_digits))
        except Exception:
            self.result_numeric = None
        return expr

    def note(self, s):
        self.notes.append(s)
        if self.stream:
            print(".. %s" % s, flush=True)

    def finish(self, ok=True, error=None):
        if self.as_json:
            payload = {
                "ok": ok,
                "lines": self.lines,
                "notes": self.notes,
                "result_str": self.result_str,
                "result_latex": self.result_latex,
                "result_numeric": self.result_numeric,
            }
            if error:
                payload["error"] = str(error)
            print(json.dumps(payload, ensure_ascii=False, default=str), flush=True)
        else:
            if self.stream:
                # 行与备注已流式打印过，这里只补错误信息
                if error:
                    print("ERROR: %s" % error, flush=True)
            else:
                if error:
                    print("ERROR: %s" % error)
                for ln in self.lines:
                    print(ln)
                if self.notes:
                    print("备注:")
                    for nt in self.notes:
                        print("  - %s" % nt)
        return 0 if ok else (2 if error is not None and str(error) == "CHECK_FAILED" else 1)


# ---------------------------------------------------------------- 各命令实现

def _wallis_rule(f, var, a, b):
    """Wallis 型积分规则：∫₀^{π/2} sin^p·cos^q dx = (1/2)B((p+1)/2,(q+1)/2)。
    匹配 sin/cos 的纯幂乘积；返回闭式或 None。"""
    try:
        if not (sp.simplify(a) == 0 and sp.simplify(b - sp.pi / 2) == 0):
            return None
        p = sp.S.Zero
        q = sp.S.Zero
        rest = f
        for term in sp.Mul.make_args(sp.expand_power_base(sp.powsimp(f, force=True))):
            if term.is_Pow and term.base == sp.sin(var):
                p += term.exp
            elif term.is_Pow and term.base == sp.cos(var):
                q += term.exp
            elif term == sp.sin(var):
                p += 1
            elif term == sp.cos(var):
                q += 1
            else:
                return None
        if p == 0 and q == 0:
            return None
        beta = sp.beta((p + 1) / 2, (q + 1) / 2)
        g = sp.simplify(sp.Rational(1, 2) * beta).rewrite(sp.gamma)
        g = sp.simplify(g)
        return g
    except Exception:
        return None


def _slow_to_eval(res):
    """判断结果的 evalf 是否会非常慢（Bessel/超几何/椭圆类特殊函数 + 超大表达式）。"""
    try:
        slow = (sp.besselj, sp.bessely, sp.besseli, sp.besselk, sp.hankel1, sp.hankel2,
                sp.hyper, sp.meijerg, sp.elliptic_k, sp.elliptic_f, sp.elliptic_e,
                sp.LambertW, sp.zeta, sp.polylog)
        if res.has(*slow):
            return True
        return sp.count_ops(res) > 150
    except Exception:
        return True


def cmd_integrate(out, args, opts):
    if len(args) not in (2, 4):
        raise ValueError("用法: integrate EXPR VAR [A B]")
    f = parse(args[0])
    var = _sym(args[1])
    out.line("被积函数: $%s$" % sp.latex(f))
    if opts.get("numeric"):
        a, b = (parse(args[2]), parse(args[3])) if len(args) == 4 else (None, None)
        if a is None:
            raise ValueError("--numeric 模式需要定积分边界 A B")
        out.line("积分变量: %s ，区间 [%s, %s]" % (var, a, b))
        val, err = _quad(f, var, a, b)
        out.set_result(val)
        out.line("数值结果: %s（误差估计 %s）" % (sp.N(val, 15), sp.Float(str(err), 3)))
        return
    anchor = None
    if len(args) == 2:
        out.line("不定积分  d/d%s:" % var)
        res = sp.integrate(f, var)
    else:
        a, b = parse(args[2]), parse(args[3])
        out.line("定积分  %s : %s -> %s" % (var, a, b))
        # 数值锚点：先给一个数值估计（通常秒级），符号路线挂起/被杀时也拿得到结果
        try:
            v0, e0 = _quad(f, var, a, b)
            anchor = v0
            if abs(e0) <= sp.Float("0.02") * max(abs(v0), sp.Float("1e-6")):
                out.line("数值锚点: %s（误差估计 %s）" % (sp.N(v0, 15), sp.Float(str(e0), 3)))
            else:
                out.line("数值锚点: %s（误差估计 %s —— 偏大，仅供参考）"
                         % (sp.N(v0, 10), sp.Float(str(e0), 3)))
        except Exception as e:
            out.line("数值锚点: 失败（%s）" % (str(e) or repr(e)))
        res = sp.integrate(f, (var, a, b))
        # 兜底：规则式积分器（manualintegrate 常能处理 integrate 失败的三角有理式）
        if isinstance(res, sp.Integral) or res.has(sp.Integral):
            try:
                mr = sp.manualintegrate(f, var)
                if not isinstance(mr, sp.Integral) and not mr.has(sp.Integral):
                    bound = mr.subs(var, b) - mr.subs(var, a)
                    if not bound.has(sp.nan) and not bound.has(sp.zoo):
                        out.note("integrate 未成功，manualintegrate 兜底成功")
                        res = sp.simplify(bound)
            except Exception:
                pass
    # 结果净化：超几何 → 初等/Γ 表达；三角化简
    if not isinstance(res, sp.Integral) and res.has(sp.hyper):
        try:
            h = sp.hyperexpand(res)
            if not h.has(sp.hyper):
                out.note("结果含超几何函数，已 hyperexpand 化简")
                res = h
        except Exception:
            pass
    # 结果净化 2：MeijerG —— 做题场景下不可用，强制换初等/Γ 表达（2026-10-17 新增）
    if not isinstance(res, sp.Integral) and res.has(sp.meijerg):
        try:
            h2 = sp.hyperexpand(res)
            if not h2.has(sp.meijerg):
                h2 = sp.simplify(h2)
                out.note("结果含 MeijerG，已 hyperexpand 化为初等/Γ 表达")
                res = h2
        except Exception:
            pass
    if not isinstance(res, sp.Integral) and res.has(sp.meijerg):
        # 换初等表达失败 → 用【高精度数值锚点】反猜闭式（锚点有 ~20 位，1e-8 紧公差下安全；
        # 与 limit 不同：那里采样只有 6-7 位，反猜会出伪闭式）
        guessed = None
        if anchor is not None:
            try:
                g = sp.nsimplify(sp.Float(str(sp.N(anchor, 22)), 22),
                                 [sp.pi, sp.E, sp.log(2), sp.log(3), sp.sqrt(2), sp.sqrt(3), sp.EulerGamma],
                                 rational=False, tolerance=1e-8)
                if (not g.free_symbols
                        and abs(complex(sp.N(g, 22)) - complex(anchor))
                        < 1e-9 * max(abs(complex(anchor)), 1e-12)):
                    guessed = g
            except Exception:
                guessed = None
        if guessed is not None:
            out.note("结果含 MeijerG 且无法符号化简 → 由高精度数值锚点反猜闭式 $%s$"
                     "（猜测，已按 1e-9 回代校验；非严格证明）" % sp.latex(guessed))
            res = guessed
        else:
            out.note("⚠️ 结果仍含 MeijerG：数学上可能等价，但对做题无意义。"
                     "请换元/分部/级数重算，或以上方数值锚点为准")
    # 兜底：含符号参数未求值 → 先试 Wallis 规则，再给参数加正/整数假设后重试
    if isinstance(res, sp.Integral) or res.has(sp.Integral):
        if len(args) == 4:
            wr = _wallis_rule(f, var, a, b)
            if wr is not None and not wr.has(sp.Integral):
                out.note("命中 Wallis 型积分规则 ∫₀^{π/2} sin^p·cos^q = B((p+1)/2,(q+1)/2)/2")
                res = wr
        if isinstance(res, sp.Integral) or res.has(sp.Integral):
            params = f.free_symbols - {var}
            if params:
                try:
                    subs_map = {p: sp.Symbol(p.name, positive=True, integer=True) for p in params}
                    f2 = f.subs(subs_map)
                    r2 = sp.integrate(f2, var) if len(args) == 2 else sp.integrate(f2, (var, a, b))
                    r2 = r2.subs({v: k for k, v in subs_map.items()})
                    if not isinstance(r2, sp.Integral) and not r2.has(sp.Integral):
                        out.note("给符号参数 %s 加【正整数】假设后求解成功（未加假设时 sympy 失败）"
                                 % sorted(p.name for p in params))
                        res = sp.simplify(r2)
                        if res.has(sp.hyper):
                            try:
                                res = sp.hyperexpand(res)
                            except Exception:
                                pass
                except Exception:
                    pass
    if isinstance(res, sp.Integral) or res.has(sp.Integral):
        if isinstance(res, sp.Integral):
            out.note("sympy 未能求出闭式原函数（返回未求值 Integral）")
        else:
            out.note("⚠️ 结果中仍残留未求值积分（部分求值）：这不是完整答案")
        if len(args) == 4:
            try:
                val, err = _quad(f, var, a, b)
                bad = _scan_singular(f, var, a, b)
                if bad:
                    out.note("⚠️ 区间内被积函数存在奇点/不可采样点（前几个: %s），"
                             "降级数值结果可能不可信" % [sp.N(x, 6) for x in bad])
                if abs(err) > sp.Float("0.05") * max(abs(val), sp.Float("1e-8")):
                    out.note("⚠️ 误差估计 %s 相对值过大（>5%%），降级数值结果不可信"
                             % sp.Float(str(err), 5))
                out.line("降级数值积分: %s （误差估计 %s）" % (val, sp.Float(str(err), 5)))
                if res.has(sp.Integral):
                    out.set_result(val)
                    out.line("结果（残留未求值积分，已改用数值）: %s" % sp.N(val, 15))
                    out.note("建议换路线：换元 / 分部 / 围道 / 级数 / 对称性；"
                             "或在 --sym 里给符号参数加假设后重试")
                    return
            except Exception as e:
                msg = str(e) or repr(e)
                out.note("数值降级也失败: %s" % msg)
                if f.free_symbols - {var}:
                    out.note("被积函数含符号参数 %s：请代入具体数值后分别验证，再归纳通式"
                             % sorted(f.free_symbols - {var}, key=str))
        out.set_result(res)
        out.line("结果（未求值）: $%s$" % sp.latex(res))
        return
    # 符号结果 vs 数值锚点对账（定积分；抓"闭式给但不等于积分值"的静默错答）
    if (anchor is not None and res.is_number and not res.has(sp.zoo)
            and not res.has(sp.meijerg) and not res.has(sp.hyper)):
        try:
            rv = complex(sp.N(res, 20))
            av = complex(anchor)
            scale = max(abs(av), abs(rv), 1.0)
            dev = abs(rv - av) / scale
            if dev > 1e-6:
                out.note("⚠️ 符号结果 %s 与数值锚点 %s 相对偏差 %.2e：请复核（可能漏项/符号错）"
                         % (sp.N(res, 12), sp.N(anchor, 12), dev))
            else:
                out.line("数值对账: 符号结果 ≈ 锚点 -> PASS")
        except Exception:
            pass
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    ops = sp.count_ops(res)
    try:
        if not _slow_to_eval(res) and ops <= 150:
            out.line("数值: %s" % sp.N(res, 20))
        else:
            out.line("数值: 跳过 evalf（%s，高精度数值评估极慢；需要数值请用 numeric-integrate）"
                     % ("含 Bessel/超几何/椭圆类特殊函数" if ops <= 150 else "表达式含 %d 个算子" % ops))
    except Exception:
        pass
    # 符号/数值对账（含复数误判纠正）；表达式过于庞大（如 Bessel 型闭式）时跳过以免数值评估极慢
    if len(args) == 4:
        if _slow_to_eval(res):
            out.note("跳过数值对账：结果含慢速特殊函数或算子数 %d 过大，evalf 可能耗时数分钟"
                     % sp.count_ops(res))
            return
        try:
            val, err = _quad(f, var, a, b)
            if abs(err) <= sp.Float("0.02") * max(abs(val), sp.Float("1e-6")):
                resn = complex(sp.N(res, 20))
                valn = complex(sp.N(val, 20))
                # 情形 1：符号结果有显著虚部，而数值积分是实的 → 分支切割误判，改用数值
                if abs(resn.imag) > 1e-6 * max(abs(resn.real), 1e-8) and abs(valn.imag) < 1e-8:
                    out.note("⚠️ 符号结果含伪虚部 %s（分支切割/对数支），数值积分给出实值："
                             "**上面的符号结果作废**，采用数值实部 %s"
                             % (sp.N(sp.im(res), 8), sp.N(sp.re(val), 12)))
                    res = _clean_num(sp.re(val))
                    out.set_result(res)
                    out.line("最终结果: $%s$" % sp.latex(sp.N(res, 15)))
                    return
                d = abs(resn - valn)
                scale = max(abs(resn), abs(valn), 1e-8)
                if d > 1e-6 * scale:
                    out.note("⚠️ 符号结果 evalf=%s 与数值积分 %s（误差 %s）偏差 %s：两侧不一致"
                             "（mpmath 对振荡/缓衰被积函数常不准，符号闭式也可能数值不稳定）。"
                             "请用 check 符号化简或换积分区间判定以哪侧为准"
                             % (sp.N(res, 12), sp.N(val, 12), sp.Float(str(err), 3), "%.3e" % d))
        except Exception:
            pass


def _scan_singular(f, var, a, b, n=80):
    """扫描 [a,b] 内被积函数的奇点（NaN/inf/求值异常）。
    返回不可积采样点列表（截断到前 6 个）。可去奇点（0/0）也会被 mpmath 采成 NaN，
    是数值积分静默出错的常见根因。"""
    if a in (sp.oo, -sp.oo) or b in (sp.oo, -sp.oo):
        return []  # 无穷区间跳过扫描（变换坐标下奇点检测不可靠）
    try:
        fa = sp.lambdify(var, f, "mpmath")
        am, bm = to_mp(a), to_mp(b)
    except Exception:
        return []
    bad = []
    for i in range(n + 1):
        t = am + (bm - am) * mp.mpf(i) / n
        try:
            v = fa(t)
            vc = complex(v)
            if not (math.isfinite(vc.real) and math.isfinite(vc.imag)):
                bad.append(t)
        except Exception:
            bad.append(t)
    return bad[:6]


def _quad(f, var, a, b):
    fa = sp.lambdify(var, f, "mpmath")
    # mpmath>=1.3 默认只返回值；error=True 才返回 (值, 误差估计)
    val, err = mp.quad(fa, [to_mp(a), to_mp(b)], error=True)
    return _mp_to_sympy(val, 20), err


def cmd_subs_integrate(out, args, opts):
    """带代换的积分：subs-integrate EXPR VAR A B SUB，SUB 形如 x=(1-t)/(1+t)。"""
    if len(args) != 5:
        raise ValueError("用法: subs-integrate EXPR VAR A B SUB")
    f = parse(args[0])
    old = _sym(args[1])
    a, b = parse(args[2]), parse(args[3])
    kv = split_top_kv(args[4], "=")
    if kv is None:
        raise ValueError("SUB 需形如 x=(1-t)/(1+t)")
    lhs_name, rhs_str = kv[0].strip(), kv[1].strip()
    if lhs_name != old.name:
        raise ValueError("SUB 左端 %s 应与积分变量 %s 一致" % (lhs_name, old.name))
    rhs = parse(rhs_str)
    cands = [s for s in rhs.free_symbols if s != old]
    if len(cands) != 1:
        raise ValueError("无法从 SUB 确定新变量（右端自由符号应为 1 个）: %s" % rhs.free_symbols)
    t = cands[0]
    if old not in f.free_symbols:
        raise ValueError("被积函数中不出现积分变量 %s" % old.name)

    sol_a = sp.solve(sp.Eq(rhs, a), t)
    sol_b = sp.solve(sp.Eq(rhs, b), t)
    if len(sol_a) != 1 or len(sol_b) != 1:
        raise ValueError("代换在边界处解不唯一，请手动处理: t(%s)=%s, t(%s)=%s" % (a, sol_a, b, sol_b))
    ta, tb = sol_a[0], sol_b[0]
    sign = 1
    lo, hi = ta, tb
    if (ta - tb).is_real is not False and sp.N(ta) > sp.N(tb):
        lo, hi, sign = tb, ta, -1

    g = sp.simplify(f.subs(old, rhs) * sp.diff(rhs, t))
    extra = g.free_symbols - {t}
    if extra:
        out.note("代换后仍含其他符号 %s，按常量处理" % extra)
    out.line("代换: %s = %s" % (old.name, rhs_str))
    out.line("新积分变量: %s ，边界 %s -> %s ，%s -> %s" % (t, a, ta, b, tb))
    out.line("新被积函数（含 Jacobian）: $%s$" % sp.latex(g))
    res = sp.integrate(g, (t, lo, hi))
    if isinstance(res, sp.Integral):
        out.note("代换后 sympy 仍未求出闭式")
        out.set_result(sign * res)
        out.line("结果（未求值）: $%s$" % sp.latex(sign * res))
        return
    res = sp.simplify(sign * res)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    try:
        out.line("数值: %s" % sp.N(res, 20))
    except Exception:
        pass


def cmd_diff(out, args, opts):
    if len(args) not in (2, 3):
        raise ValueError("用法: diff EXPR VAR [N]")
    f = parse(args[0])
    var = _sym(args[1])
    n = int(args[2]) if len(args) == 3 else 1
    out.line("函数: $%s$" % sp.latex(f))
    out.line("求导: d^%s/d%s^%s" % (n, var.name, n))
    res = sp.diff(f, var, n)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    # --at "x=1[,...]"：求导后立即代入（避免 CLI 无法管道、手工转录出错）
    if opts.get("at"):
        mapping = {}
        for part in split_top(opts["at"]):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError("--at 项缺少 '='：%r（应形如 x=1）" % part)
            name, val = part.split("=", 1)
            mapping[_sym(name.strip())] = parse(val.strip())
        val = res.subs(mapping)
        try:
            val = sp.simplify(val)
        except Exception:
            pass
        out.line("代入 %s 后: $%s$" % (", ".join("%s=%s" % (k, sp.latex(v)) for k, v in mapping.items()),
                                     sp.latex(val)))
        out.set_result(val)
        out.line("结果: $%s$" % sp.latex(val))
        if val.is_number:
            try:
                out.line("数值: %s" % sp.N(val, 20))
            except Exception:
                pass


def cmd_solve(out, args, opts):
    if len(args) != 2:
        raise ValueError("用法: solve EQS VARS（VARS 可用 all 表示全部自由符号）")
    eq_strs = split_top(args[0])
    eqs = []
    for es in eq_strs:
        kv = split_top_kv(es, "==")      # 先试 ==，否则 "=" 会误切 x^2-1==0
        if kv is None:
            kv = split_top_kv(es, "=")
        if kv is None:
            eqs.append(parse(es))
        else:
            eqs.append(sp.Eq(parse(kv[0]), parse(kv[1])))
    if args[1].strip().lower() == "all":
        syms = sorted(set().union(*[e.free_symbols for e in eqs]), key=lambda s: s.name)
    else:
        syms = [_sym(s) for s in split_top(args[1])]
    out.line("方程组: %s" % ", ".join(sp.latex(e) for e in eqs))
    out.line("未知数: %s" % ", ".join(s.name for s in syms))
    sols = sp.solve(eqs, syms, dict=True)
    if not sols:
        out.line("结果: 无解")
        out.set_result(sp.S.EmptySet)
        return
    for i, sd in enumerate(sols, 1):
        out.line("解 %d: %s" % (i, ", ".join("%s = %s" % (k, v) for k, v in sd.items())))
    out.set_result(sols)
    if len(sols) == 1:
        out.line("结果: %s" % ", ".join("%s = %s" % (k, v) for k, v in sols[0].items()))
    else:
        out.line("结果: %s" % sols)


def cmd_simplify(out, args, opts):
    if len(args) != 1:
        raise ValueError("用法: simplify EXPR")
    f = parse(args[0]).doit()
    out.line("输入: $%s$" % sp.latex(f))
    res = sp.simplify(f, deep=True) if opts.get("deep") else sp.simplify(f)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    if sp.simplify(res) == 0:
        out.note("结果化简为 0（恒等式成立）")


def cmd_basic(out, args, opts, func, name):
    if len(args) != 1:
        raise ValueError("用法: %s EXPR" % name)
    f = parse(args[0])
    out.line("输入: $%s$" % sp.latex(f))
    res = func(f)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))


def _fmt_num(v, prec=10):
    """安全格式化数值（支持复数，避免 '%.10f' % complex 抛 TypeError 被吞）。"""
    try:
        c = complex(v)
        if abs(c.imag) < 1e-12 * max(abs(c.real), 1):
            return "%.*f" % (prec, c.real)
        return "%.*f%+.10fi" % (prec, c.real, c.imag)
    except Exception:
        return str(v)


def _num_limit(f, var, pt, d):
    """数值极限：沿指定方向采样，返回 (极限估计, 稳定性说明)。高精度（dps=25）。"""
    old_dps = mp.mp.dps
    try:
        mp.mp.dps = 25
        fa = sp.lambdify(var, f, "mpmath")
    except Exception:
        mp.mp.dps = old_dps
        return None, "lambdify 失败"
    try:
        if pt == sp.oo:
            xs = [mp.mpf(10)**k for k in (1, 2, 3, 4, 4.5, 5, 5.5, 6)]
        elif pt == -sp.oo:
            xs = [-mp.mpf(10)**k for k in (1, 2, 3, 4, 4.5, 5, 5.5, 6)]
        else:
            p = mp.mpf(str(sp.N(pt, 30)))
            eps = [mp.mpf("0.1")**k for k in range(1, 10)]
            xs = [p + e for e in eps] if d != "-" else [p - e for e in eps]
        vals = []
        for x in xs:
            try:
                vals.append(complex(fa(x)))
            except Exception:
                continue
        if not vals:
            return None, "采样失败"
        last = vals[-1]
        drift = abs(last - vals[-2]) if len(vals) > 1 else float("inf")
        return last, drift
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)
    finally:
        mp.mp.dps = old_dps


def cmd_limit(out, args, opts):
    if len(args) not in (3, 4):
        raise ValueError("用法: limit EXPR VAR POINT [DIR]，DIR in {+,-,+/-}")
    f = parse(args[0])
    var = _sym(args[1])
    pt = parse(args[2])
    d = args[3] if len(args) == 4 else "+-"
    out.line("函数: $%s$" % sp.latex(f))
    arrow = {"+-": "", "+": "+", "-": "-"}[d]
    out.line("极限: %s -> %s%s" % (var.name, pt, arrow))
    try:
        res = sp.limit(f, var, pt, d)
    except ValueError as e:        # sympy 对左右极限不等的情形直接抛 ValueError("... does not exist ...")
        msg = str(e)
        if "does not exist" in msg:
            out.line("sympy 判定极限不存在: %s" % msg)
            out.note("双侧极限不存在（左右极限不等）；结果记为 NaN，exit 0")
            out.set_result(sp.S.NaN)
            return
        raise
    except Exception as e:
        # sympy 的 gruntz 在变限积分/多变量情形常抛 mrv 等异常（2026-10-17 实测：
        # Integral 上限含 x² 时 "Don't know how to calculate the mrv"）→ 不再直接崩，
        # 标记为 NaN，交给下面的数值采样兜底
        out.note("⚠️ sympy 求极限抛异常（%s: %s）；改用数值采样兜底" % (type(e).__name__, e))
        res = sp.S.NaN
    # 双侧极限未求值 → 分别求左右极限，相等则采用（sympy 对 dir='+-' 常比单侧弱）
    if (isinstance(res, sp.Limit) or res.has(sp.Limit)) and d == "+-":
        try:
            rp = sp.limit(f, var, pt, "+")
            rm = sp.limit(f, var, pt, "-")
            okp = not isinstance(rp, sp.Limit) and not rp.has(sp.Limit)
            okm = not isinstance(rm, sp.Limit) and not rm.has(sp.Limit)
            if okp and okm and sp.simplify(rp - rm) == 0:
                out.line("双侧极限未求值，但左右极限相等 -> 采用 $%s$" % sp.latex(rp))
                res = rp
            elif okp and okm:
                out.line("左右极限不等: 左 $%s$ / 右 $%s$ -> 双侧极限不存在" % (sp.latex(rm), sp.latex(rp)))
                res = sp.S.NaN
        except Exception:
            pass
    if isinstance(res, sp.Limit) or res.has(sp.Limit):
        # 兜底 1：幂指函数 f^g —— 取 u=g·ln f 的极限再指数化（1^∞、∞^0 型）
        out.note("直接求极限未求值，尝试幂指改写 / exp-log / 级数兜底")
        alt = None
        if f.is_Pow:
            base, expo = f.base, f.exp
            # 兜底 0：标准 1^∞ 公式 lim f^g = exp(lim g·(f−1))（f→1 时）
            try:
                lb = sp.limit(base, var, pt, d)
                if isinstance(lb, sp.Limit) or lb.has(sp.Limit):
                    lb_p = sp.limit(base, var, pt, "+")
                    lb_m = sp.limit(base, var, pt, "-")
                    if not isinstance(lb_p, sp.Limit) and sp.simplify(lb_p - lb_m) == 0:
                        lb = lb_p
                if sp.simplify(lb - 1) == 0:
                    u0 = sp.limit(expo * (base - 1), var, pt, d)
                    if isinstance(u0, sp.Limit) or u0.has(sp.Limit):
                        u0p = sp.limit(expo * (base - 1), var, pt, "+")
                        u0m = sp.limit(expo * (base - 1), var, pt, "-")
                        if not isinstance(u0p, sp.Limit) and sp.simplify(u0p - u0m) == 0:
                            u0 = u0p
                    if not isinstance(u0, sp.Limit) and not u0.has(sp.Limit) and u0.is_finite is not False:
                        alt = sp.exp(sp.simplify(u0))
                        out.line("1^∞ 公式: lim g·(f−1) = $%s$ -> e^该值" % sp.latex(u0))
            except Exception:
                pass
        if alt is None and f.is_Pow:
            base, expo = f.base, f.exp
            try:
                u = sp.limit(sp.expand_log(expo * sp.log(base), force=True), var, pt, d)
                if not isinstance(u, sp.Limit) and not u.has(sp.Limit):
                    alt = sp.exp(sp.simplify(u))
                    out.line("幂指改写: lim(g·ln f) = $%s$ -> e^该值" % sp.latex(u))
            except Exception:
                alt = None
        if alt is None:
            try:
                alt = sp.limit(sp.expand_log(f.rewrite(sp.exp), force=True), var, pt, d)
            except Exception:
                alt = None
        if alt is None or isinstance(alt, sp.Limit) or alt.has(sp.Limit):
            try:
                s = sp.series(f, var, pt, 4).removeO()
                alt = sp.limit(s, var, pt, d)
            except Exception:
                alt = None
        # 兜底 3：1^∞/∞^0 型 —— 分别洛朗展开 g 与 ln(f) 再相乘取主导项
        if (alt is None or isinstance(alt, sp.Limit) or alt.has(sp.Limit)) and f.is_Pow:
            try:
                base, expo = f.base, f.exp
                lg = sp.series(sp.log(base), var, pt, 5).removeO()
                eg = sp.series(expo, var, pt, 5).removeO()
                u3 = sp.limit(sp.expand(lg * eg), var, pt, d)
                if (not isinstance(u3, sp.Limit) and not u3.has(sp.Limit)
                        and not u3.has(sp.nan) and u3.is_finite is not False):
                    alt = sp.exp(sp.simplify(u3))
                    out.line("洛朗主导项兜底: lim(g·ln f) = $%s$ -> e^该值" % sp.latex(u3))
            except Exception:
                pass
        if alt is not None and (isinstance(alt, sp.Limit) or alt.has(sp.Limit) or alt.has(sp.nan)):
            alt = None
        if alt is not None and not isinstance(alt, sp.Limit) and not alt.has(sp.Limit):
            out.line("兜底结果: $%s$" % sp.latex(alt))
            res = alt
        else:
            out.note("⚠️ 兜底也失败：sympy 未能求出该极限（结果不是答案；可尝试先化简/换元/取对数）")
    # 数值对账：符号极限与采样值比较，抓静默错答案（如 ∞）
    try:
        numval, drift = _num_limit(f, var, pt, d)
    except Exception:
        numval, drift = None, None
    if numval is not None and res is sp.S.NaN:
        out.note("符号路线失败 → 采用数值采样 %s（非闭式，需自行确认）" % _fmt_num(numval))
        res = _clean_num(_mp_to_sympy(numval, 12))
    if numval is not None and not isinstance(res, sp.Limit) and not res.has(sp.Limit):
        try:
            stable = (drift is not None) and (drift < 1e-6 * max(abs(complex(numval)), 1.0))
            out.line("数值采样: %s（相邻差 %s）" % (_fmt_num(numval), _fmt_num(drift, 3)))
            if res in (sp.oo, -sp.oo, sp.zoo):
                if stable and abs(complex(numval)) < 1e6:
                    out.note("⚠️ 符号给出发散值 %s，但数值采样有限且收敛（%s）：符号结果错误，"
                             "已改用采样值（请自行寻求闭式）" % (res, _fmt_num(numval)))
                    res = _clean_num(_mp_to_sympy(numval, 12))
                elif stable:
                    out.note("符号发散且采样也发散 -> 一致")
                else:
                    out.note("符号发散、采样也未收敛：无法对账，请换路线复核")
            elif res.is_number:
                rn = complex(sp.N(res, 20))
                diff = abs(complex(numval) - rn)
                # 相对误差分母用两者模长的较大者；都为 0 时才退化为绝对差
                den = max(abs(complex(numval)), abs(rn))
                rel = diff / den if den > 1e-12 else diff
                if rel <= 1e-4:
                    out.line("数值对账: 采样 %s ≈ 符号结果 -> PASS" % _fmt_num(numval))
                elif stable:
                    out.note("⚠️ 数值采样 %s 与符号结果 %s 偏差 %.3e：符号结果可疑"
                             % (_fmt_num(numval), sp.N(res, 12), diff))
                elif rel > 0.5:
                    # 采样虽未收敛，但两条路线差一个量级 —— 符号结果几乎确定是错的，禁止静默放行。
                    # 此处【刻意不做闭式反猜】：采样通常只有 6-7 位有效数字，
                    # nsimplify 会返回 -13/18+sqrt(385)/18 这类"看着干净"的伪闭式（2026-10-17 实测）。
                    newres = _clean_num(_mp_to_sympy(numval, 12))
                    out.note("⚠️ **符号结果与数值采样相差 %.0f%%**（符号 %s / 采样 %s）："
                             "sympy 的极限结果几乎确定是错的，已改用采样值。"
                             "采样仅约 6-7 位有效数字，求闭式请换路线，或自行用 nsimplify 回代验证"
                             % (rel * 100, sp.N(res, 10), _fmt_num(numval)))
                    res = newres
                else:
                    out.note("采样尚未收敛（相邻差偏大），但采样 %s 与符号结果接近（相对差 %.1e），暂采信符号结果"
                             % (_fmt_num(numval), rel))
        except Exception as e:
            out.note("数值对账异常（不影响符号结果）: %s: %s" % (type(e).__name__, e))
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))


def _term_degree(t, var):
    """单项按 var 的幂次排序用：非整数/符号幂次也能给出可比值。"""
    t = sp.expand(t)
    try:
        return float(sp.Poly(t, var).degree())
    except Exception:
        _, e = t.as_coeff_exponent(var)
        try:
            return float(e)
        except Exception:
            return 0.0


def cmd_series(out, args, opts):
    if len(args) not in (3, 4):
        raise ValueError("用法: series EXPR VAR POINT [N]")
    f = parse(args[0])
    var = _sym(args[1])
    pt = parse(args[2])
    n = int(args[3]) if len(args) == 4 else 6
    out.line("函数: $%s$" % sp.latex(f))
    out.line("展开: %s = %s 附近，阶数 %d" % (var.name, pt, n))
    res = sp.series(f, var, pt, n)
    out.set_result(res.removeO())
    out.line("结果: $%s$" % sp.latex(res))
    # 去掉 O 项的行与主行同序（按幂次降序），便于人工对照 c_{-1}
    no = res.removeO()
    terms = sorted(sp.Add.make_args(no), key=lambda t: _term_degree(t, var), reverse=True)
    out.line("去掉 O 项: $%s$" % sp.latex(sp.Add(*terms)))
    # --coeffs：按幂次从低到高列出系数（泰勒题直接读 a0,a1,a2,a3；选择题可对选项）
    if opts.get("coeffs"):
        try:
            shift = sp.expand(no.subs(var, var + pt))  # 平移到 0 附近再取系数
            p = sp.Poly(shift, var)
            cs = p.all_coeffs()[::-1]
            out.line("系数（低→高，c0 为常数项）: %s"
                     % " | ".join("c%d=%s" % (i, sp.latex(c)) for i, c in enumerate(cs)))
        except Exception as e:
            out.note("系数提取失败（可能含非多项式项）: %s: %s" % (type(e).__name__, e))


def cmd_sumprod(out, args, opts, func, name, sym):
    if len(args) != 4:
        raise ValueError("用法: %s VAR LO HI EXPR（注意顺序：先求和变量，再上下限，最后表达式）" % name)
    # 参数校验：VAR 必须是单个符号名，否则用户多半把 EXPR 写在了前面
    var_raw = args[0].strip()
    if not (var_raw.replace("_", "").isalnum() and not var_raw[0].isdigit()):
        raise ValueError(
            "第一个参数 %r 不是合法变量名。正确顺序为: %s VAR LO HI EXPR\n"
            "例如: %s n 1 oo \"1/n^2\"（若你写成了 %s \"表达式\" lo hi，请调换）"
            % (var_raw, name, name, name))
    k = _sym(var_raw)
    lo, hi = parse(args[1]), parse(args[2])
    f = parse(args[3])
    out.line("表达式: $%s$" % sp.latex(f))
    out.line("%s: %s = %s 到 %s" % (name, k.name, lo, hi))
    res = func(f, (k, lo, hi))
    unresolved = (res.has(sp.Sum) or res.has(sp.Product)
                  or isinstance(res, (sp.Sum, sp.Product)))
    if unresolved:
        out.note("⚠️ sympy 未能求出该%s的闭式（返回未求值形式）——不给出误导性数值" % name)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    if not unresolved:
        try:
            out.line("数值: %s" % sp.N(res, 20))
        except Exception:
            pass
    # 数值对账：对收敛级数抽样部分和，抓符号错答案
    if hi == sp.oo and not unresolved:
        try:
            nv = sp.N(res, 20)
            if nv.is_number and nv.is_finite:
                kk = k
                term = f
                partial = sum(sp.N(term.subs(kk, j), 25) for j in range(int(sp.N(lo, 5)), int(sp.N(lo, 5)) + 4000))
                d = abs(sp.N(nv - partial, 10))
                if d > sp.Float("1e-3") * max(abs(nv), sp.Float(1)):
                    out.note("⚠️ 符号结果 %s 与 4000 项部分和 %s 偏差 %s：符号结果可疑"
                             % (sp.N(nv, 12), sp.N(partial, 12), sp.N(d, 6)))
                else:
                    out.line("部分和对账(4000 项): %s -> PASS" % sp.N(partial, 12))
        except Exception:
            pass


def _matrixify(s):
    """把字符串里顶层的 [[...],[...]] 片段包成 Matrix(...)，避免 sympify 把 list 当作数值序列相乘。"""
    out = []
    i, n = 0, len(s)
    while i < n:
        if s[i] == "[":
            depth, j = 0, i
            while j < n:
                if s[j] == "[":
                    depth += 1
                elif s[j] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            literal = s[i:j + 1]
            out.append("Matrix(%s)" % literal)
            i = j + 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _sympify_matrix(s):
    """把 '[[1,2],[3,4]]' 或含 Matrix(...) 的表达式解析为 Matrix。
    注意：【不】应用 e→E 映射，避免矩阵元素名 e 被当成欧拉常数。"""
    s = s.strip()
    if "[[" in s and "Matrix(" not in s:
        s = _matrixify(s)
    ld = {"Matrix": sp.Matrix}
    ld.update(SYM_ASSUMPTIONS)
    return sp.sympify(s, locals=ld)


def cmd_matrix(out, args, opts):
    """matrix OP MAT... —— OP in det/inv/eigenvals/eigenvects/rref/rank/trace/transpose/
    nullspace/charpoly/pow/mul/add/sub/pow_expr"""
    if len(args) < 2:
        raise ValueError("用法: matrix OP MAT [ARG]；OP 见帮助")
    op = args[0].lower()
    if op in ("mul", "add", "sub"):
        mats = [_sympify_matrix(a) for a in args[1:]]
        if op == "mul":
            res = mats[0]
            for m in mats[1:]:
                res = res * m
        elif op == "add":
            res = mats[0]
            for m in mats[1:]:
                res = res + m
        else:
            res = mats[0]
            for m in mats[1:]:
                res = res - m
        out.set_result(res)
        out.line("%s = $%s$" % (op, sp.latex(res)))
        out.line("（展开形式）%s" % res)
        return
    if op in ("pow", "power"):
        if len(args) != 3:
            raise ValueError("用法: matrix pow MAT N（N 为整数，负整数表示逆的幂）")
        m = _sympify_matrix(args[1])
        n = int(args[2])
        res = m**n
        out.line("矩阵 (%dx%d):" % (m.rows, m.cols))
        out.line("$%s$" % sp.latex(m))
        out.set_result(res)
        out.line("A^%d = $%s$" % (n, sp.latex(res)))
        out.line("（展开形式）%s" % res)
        return
    if len(args) != 2:
        raise ValueError("用法: matrix OP MAT，OP in det/inv/eigenvals/eigenvects/rref/rank/trace/transpose/nullspace/charpoly/pow/mul/add/sub")
    mat_str = args[1]
    m = _sympify_matrix(mat_str)
    out.line("矩阵 (%dx%d):" % (m.rows, m.cols))
    out.line("$%s$" % sp.latex(m))
    if op == "det":
        res = m.det()
    elif op == "inv":
        res = m.inv()
    elif op == "eigenvals":
        res = m.eigenvals()
    elif op == "eigenvects":
        res = m.eigenvects()
    elif op == "rref":
        res = m.rref()[0]
    elif op == "rank":
        res = m.rank()
    elif op == "trace":
        res = m.trace()
    elif op == "transpose":
        res = m.T
    elif op == "nullspace":
        res = m.nullspace()
    elif op == "charpoly":
        lam = sp.Symbol("lambda")
        res = m.charpoly(lam).as_expr()
    else:
        raise ValueError("不支持的矩阵运算: %s" % op)
    out.set_result(res)
    out.line("%s = %s" % (op, res))
    out.line("结果: %s" % res)
    # 多项式结果（det/charpoly/trace）自动给系数表：行列式求某项系数是高频考点
    if op in ("det", "charpoly", "trace") and len(res.free_symbols) == 1:
        _v = list(res.free_symbols)[0]
        try:
            _p = sp.Poly(sp.expand(res), _v)
            _cs = _p.all_coeffs()[::-1]
            out.line("多项式系数（按 %s 次数低→高）: %s"
                     % (_v.name, " | ".join("c%d=%s" % (i, sp.latex(c)) for i, c in enumerate(_cs))))
        except Exception:
            pass
    if op == "eigenvals":
        try:
            ev = list(m.eigenvals().keys())
            pos = sum(1 for e in ev if sp.N(e) > 0)
            neg = sum(1 for e in ev if sp.N(e) < 0)
            zer = sum(1 for e in ev if sp.simplify(e) == 0)
            out.note("惯性指数（按特征值符号）: 正 %d / 负 %d / 零 %d —— 可直接读二次型规范形" % (pos, neg, zer))
            out.line("结果: 正惯性 %d / 负惯性 %d / 零 %d" % (pos, neg, zer))
        except Exception:
            pass


def cmd_matrix_eqsolve(out, args, opts):
    """matrix eqsolve "LHS == RHS" VARS —— 把矩阵方程逐元素展平成标量方程组再解。
    未知量用符号矩阵元素（如 [[a,b],[c,d]]）书写。"""
    if len(args) != 2:
        raise ValueError('用法: matrix eqsolve "[[1,1],[0,1]]*[[a,b],[c,d]] == [[a,b],[c,d]]*[[1,1],[0,1]]" a,b,c,d')
    kv = split_top_kv(args[0], "==")
    if kv is None:
        raise ValueError("需要 == 连接两边")
    lhs = _sympify_matrix(kv[0])
    rhs = _sympify_matrix(kv[1])
    if lhs.shape != rhs.shape:
        raise ValueError("两边矩阵形状不同: %s vs %s" % (lhs.shape, rhs.shape))
    diff = lhs - rhs
    eqs = [sp.expand(diff[i, j]) for i in range(diff.rows) for j in range(diff.cols)]
    eqs = [e for e in eqs if e != 0]
    syms = [sp.Symbol(s.strip()) for s in split_top(args[1])] if args[1].strip().lower() != "all" \
        else sorted(set().union(*[e.free_symbols for e in eqs]), key=lambda s: s.name)
    out.line("矩阵方程: $%s = %s$" % (sp.latex(lhs), sp.latex(rhs)))
    out.line("展平得到 %d 个标量方程，未知量 %s" % (len(eqs), [s.name for s in syms]))
    sols = sp.solve(eqs, syms, dict=True)
    if not sols:
        out.line("结果: 无解（或仅平凡约束）")
        out.set_result(sp.S.EmptySet)
        return
    for i, sd in enumerate(sols, 1):
        out.line("解 %d: %s" % (i, ", ".join("%s = %s" % (k, v) for k, v in sd.items())))
    out.set_result(sols)
    if syms:
        free = [s for s in syms if s not in sols[0]]
        if free:
            out.note("自由参数: %s（通解含这些任意常数）" % ", ".join(s.name for s in free))


def cmd_evalf(out, args, opts):
    if len(args) not in (1, 2):
        raise ValueError("用法: evalf EXPR [N]")
    f = parse(args[0])
    n = int(args[1]) if len(args) == 2 else 20
    out.line("输入: $%s$" % sp.latex(f))
    res = sp.N(f, n)
    out.set_result(res)
    out.line("数值(%d 位): %s" % (n, res))


def cmd_subs(out, args, opts):
    """subs EXPR "k=v,k=v"：代入具体值求值（配合 diff / dsolve / integrate 结果的落地）"""
    if len(args) != 2:
        raise ValueError('用法: subs EXPR "k=v,k=v"（例：subs "t^2+1" "t=0"；'
                         '多元：subs "x*y" "x=2,y=3"）')
    expr = parse(args[0])
    mapping = {}
    for part in split_top(args[1]):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError("代入项缺少 '='：%r（应形如 t=0）" % part)
        name, val = part.split("=", 1)
        name, val = name.strip(), val.strip()
        if not name or not val:
            raise ValueError("代入项不完整：%r" % part)
        mapping[_sym(name)] = parse(val)
    out.line("代入: %s" % ", ".join("%s=%s" % (k, sp.latex(v)) for k, v in mapping.items()))
    res = expr.subs(mapping)
    try:
        res = sp.simplify(res)
    except Exception:
        pass
    if res.has(sp.zoo) or res.has(sp.nan):
        out.note("⚠️ 代入后出现 zoo/nan：可能有定义域问题（如除以 0、对数在非正处）")
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    if res.is_number:
        try:
            out.line("数值: %s" % sp.N(res, 20))
        except Exception:
            pass


def cmd_coeff(out, args, opts):
    """coeff EXPR VAR N：取 VAR^N 的系数（行列式/泰勒求某项系数）"""
    if len(args) != 3:
        raise ValueError("用法: coeff EXPR VAR N（如 coeff \"x^4-5*x^3+2\" x 3 → -5）")
    f = parse(args[0])
    var = _sym(args[1])
    try:
        n = int(args[2])
    except ValueError:
        raise ValueError("N 必须是整数，收到 %r" % args[2])
    e = sp.expand(f)
    out.line("展开: $%s$" % sp.latex(e))
    c = e.coeff(var, n)
    out.set_result(c)
    out.line("结果: $%s$" % sp.latex(c))
    out.note("%s^%d 的系数" % (var.name, n))


def cmd_latex(out, args, opts):
    if len(args) != 1:
        raise ValueError("用法: latex EXPR")
    f = parse(args[0])
    out.set_result(f)
    out.line(sp.latex(f))


def cmd_nsimplify(out, args, opts):
    if len(args) < 1:
        raise ValueError("用法: nsimplify NUMBER [CONSTS]，CONSTS 形如 pi,E,sqrt(2)")
    num = parse(args[0], rational=False)
    consts = [parse(c, rational=False) for c in split_top(args[1])] if len(args) > 1 else []
    if consts:
        out.line("常数池: %s" % ", ".join(str(c) for c in consts))
    res = sp.nsimplify(num, constants=consts)
    out.set_result(res)
    out.line("数值输入: %s" % num)
    out.line("闭式猜测: $%s$" % sp.latex(res))
    try:
        out.line("回代数值: %s" % sp.N(res, 20))
        out.line("相对偏差: %s" % sp.N(abs(res - num) / max(abs(num), sp.Float(1e-300)), 10))
    except Exception:
        pass


def cmd_gamma_simp(out, args, opts, func, name):
    if len(args) != 1:
        raise ValueError("用法: %s EXPR" % name)
    f = parse(args[0])
    out.line("输入: $%s$" % sp.latex(f))
    res = func(f)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))


def cmd_check(out, args, opts):
    """双通道验证：符号化简 + 30 位数值对账。"""
    if len(args) == 3 and args[1] == "==":
        args = [args[0] + " == " + args[2]]
    if len(args) != 1:
        raise ValueError("用法: check LHS == RHS（可写成单个字符串，或 LHS == RHS 三个参数）")
    kv = split_top_kv(args[0], "==")
    if kv is None:
        raise ValueError("需要 == 连接的两边")
    lhs, rhs = parse(kv[0]), parse(kv[1])
    out.line("左边: $%s$" % sp.latex(lhs))
    out.line("右边: $%s$" % sp.latex(rhs))
    diff = sp.simplify(sp.expand(lhs - rhs))
    sym_ok = (diff == 0)
    dnum = None
    num_channel = True
    if (lhs - rhs).free_symbols:
        out.note("表达式含自由符号 %s，跳过数值通道（符号通道 %s）"
                 % (sorted((lhs - rhs).free_symbols, key=str), "PASS" if sym_ok else "未证/不等"))
        num_ok = sym_ok
        num_channel = False
    else:
        try:
            dnum = sp.N(lhs - rhs, 30)
            scale = max(abs(sp.N(rhs, 30)), sp.Float(1))
            num_ok = abs(dnum) < sp.Float("1e-25") * scale
        except Exception:
            dnum, num_ok = None, False
            num_channel = False
    out.line("符号通道: simplify(lhs-rhs) = %s -> %s" % (diff, "PASS" if sym_ok else "未证/不等"))
    if num_channel:
        out.line("数值通道: (lhs-rhs)@30位 = %s -> %s" % (dnum, "PASS" if num_ok else "FAIL"))
    out.set_result(diff)
    if sym_ok or num_ok:
        if sym_ok and num_channel and num_ok:
            how = "符号+数值双通道"
        elif sym_ok and not num_channel:
            how = "符号通道；数值通道因含自由符号跳过"
        elif sym_ok:
            how = "符号通道（数值通道给出 FAIL，注意数值放大误差）"
        else:
            how = "仅数值通道"
        out.line("结论: 两边相等（%s）" % how)
        if not sym_ok:
            out.note("符号通道未能化简到 0（可能是 sympy 缺相应恒等式，如 Gamma 反射公式），仅数值 30 位一致")
        return
    out.line("结论: 两边不相等")
    raise RuntimeError("CHECK_FAILED")


def _mp_to_sympy(v, digits=20):
    """mpmath 数 -> sympy（支持复数；mpmath 的 mpc 不能直接进 Float）。"""
    try:
        if isinstance(v, (mp.mpc, complex)):
            re_v = mp.mpf(v.real)
            im_v = mp.mpf(v.imag)
            return sp.Float(str(re_v), digits) + sp.I * sp.Float(str(im_v), digits)
        return sp.Float(str(mp.mpf(v)), digits)
    except Exception:
        return sp.sympify(str(v))


def _laurent_c_minus1(f, var, pt, n=6):
    """用级数展开取洛朗系数 c_{-1}（sp.residue 失败时的降级路径）。
    含其他自由符号（如符号阶数 m）时立即放弃：符号级数展开可能死循环。"""
    g = f if pt == 0 else f.subs(var, var + pt)
    extra = g.free_symbols - {var}
    if extra:
        raise ValueError("表达式含其他自由符号 %s，符号级数降级不适用（会死循环）" % sorted(extra, key=str))
    s = sp.series(g, var, 0, n).removeO()
    c = s.coeff(var, -1)
    if c == 0 and n < 14:
        # 高阶极点可能展开阶数不够，提高阶数重试
        s = sp.series(g, var, 0, 14).removeO()
        c = s.coeff(var, -1)
    return sp.simplify(c)


def _clean_num(x):
    """剥掉数值噪声虚部（|Im| < 1e-15·|Re| 视为 0）。"""
    try:
        if x.is_number:
            im, re = sp.im(x), sp.re(x)
            if abs(sp.N(im, 20)) < sp.Float("1e-15") * max(abs(sp.N(re, 20)), sp.Float(1)):
                return sp.re(x)
    except Exception:
        pass
    return x


def _num_residue(f, var, pt, r=0.5):
    """数值围道留数：Res = (1/2πi)∮_{|z-pt|=r} f dz（mpmath 高精度）。
    双半径自检：r 与 r/3 不一致说明圆内圈进其他奇点，返回 ok=False。
    这是 residue 的独立第二通道，用来抓 sympy 对本質奇点静默返回 0 的 bug。"""
    try:
        fa = sp.lambdify(var, f, "mpmath")
    except Exception as e:
        return None, None, "lambdify 失败: %s" % e
    if not (pt.is_number and pt.is_finite):
        return None, None, "留数点 %s 不可数值化（符号/无穷）" % pt
    try:
        pc = complex(sp.N(pt, 30))
    except Exception as e:
        return None, None, "留数点数值化失败: %s" % e

    def contour(rr):
        def integrand(t):
            z = mp.mpc(pc.real, pc.imag) + rr * mp.exp(1j * mp.mpf(t))
            dz = 1j * rr * mp.exp(1j * mp.mpf(t))
            return fa(z) * dz
        return mp.quad(integrand, [0, 2 * mp.pi]) / (2j * mp.pi)

    try:
        v1 = _mp_to_sympy(contour(r), 15)
        v2 = _mp_to_sympy(contour(r / 3.0), 15)
        v1 = _clean_num(v1)
        v2 = _clean_num(v2)
        d = abs(sp.N(v1 - v2, 15))
        scale = max(abs(sp.N(v1, 15)), abs(sp.N(v2, 15)), sp.Float(1e-8))
        consistent = bool(d < sp.Float("1e-8") * scale or d < sp.Float("1e-13"))
        if not consistent:
            return v1, False, ("半径 r=%s 与 r/3=%s 的围道结果不一致（%s vs %s）："
                               "圆内可能圈进其他奇点，请显式给更小 RADIUS"
                               % (r, r / 3.0, sp.N(v1, 8), sp.N(v2, 8)))
        return v1, True, None
    except Exception as e:
        return None, None, "%s: %s" % (type(e).__name__, e)


def _num_residue_oo(f, var, R=50.0):
    """∞ 留数的数值通道：Res_oo = -(1/2πi)∮_{|z|=R} f dz（大圆，逆时针）。"""
    try:
        fa = sp.lambdify(var, f, "mpmath")
    except Exception as e:
        return None, "lambdify 失败: %s" % e
    try:
        def integrand(t):
            z = R * mp.exp(1j * mp.mpf(t))
            dz = 1j * R * mp.exp(1j * mp.mpf(t))
            return fa(z) * dz
        val = -mp.quad(integrand, [0, 2 * mp.pi]) / (2j * mp.pi)
        return _mp_to_sympy(val, 15), None
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)


def _res_at_oo(f, var):
    """Res_{var=oo} f = -Res_{w=0} f(1/w)/w^2；sp.residue 失败则降级到级数取 c_{-1}。"""
    w = sp.Dummy("w")
    g = f.subs(var, 1 / w) / w**2
    try:
        return sp.simplify(-sp.residue(g, w, 0))
    except Exception:
        try:
            return -_laurent_c_minus1(g, w, 0)
        except Exception:
            return None


def cmd_residue(out, args, opts):
    """residue EXPR VAR POINT [RADIUS]：单点留数；POINT 可为 oo。
    双通道：符号（sp.residue / 级数 c_{-1}） + 数值围道积分（独立第二通道）。
    ⚠️ sympy 对本質奇点可能静默返回 0，数值通道是唯一能抓到的手段。"""
    if len(args) not in (3, 4):
        raise ValueError("用法: residue EXPR VAR POINT [RADIUS]（POINT 可为数字/符号/oo）")
    f = parse(args[0])
    var = _sym(args[1])
    pt_raw = args[2].strip()
    radius = float(args[3]) if len(args) == 4 else 0.5
    out.line("函数: $%s$" % sp.latex(f))
    is_oo = pt_raw in ("oo", "inf", "Infinity")
    if is_oo:
        out.line("求 %s -> oo 处的留数（变换 z=1/w, Res=-Res[f(1/w)/w^2, w=0]）" % var.name)
        r_sym = _res_at_oo(f, var)
        r_num, err = _num_residue_oo(f, var)
        num_ok = True  # 大圆数值通道无半径自检，视为可信但会在不一致时降权
    else:
        pt = parse(pt_raw)
        out.line("求 %s = %s 处的留数" % (var.name, pt))
        try:
            r_sym = sp.residue(f, var, pt)
        except Exception as e:
            out.note("sp.residue 失败（%s: %s），降级为级数展开取 c_{-1}" % (type(e).__name__, e))
            try:
                r_sym = _laurent_c_minus1(f, var, pt)
            except Exception as e2:
                out.note("级数降级也失败（%s: %s），只能依赖数值通道" % (type(e2).__name__, e2))
                r_sym = None
        r_num, num_ok, err = _num_residue(f, var, pt, radius)
    if err:
        out.note("数值围道通道提示: %s" % err)
    # 判定
    res = None
    if r_sym is not None:
        res = sp.simplify(r_sym)
        out.line("符号通道结果: $%s$" % sp.latex(res))
    if r_num is not None:
        out.line("数值围道结果: $%s$（双半径自检 %s）" % (
            sp.latex(sp.N(r_num, 12)), "通过" if num_ok else "未通过"))
    if r_sym is None and r_num is not None:
        res = r_num
        out.note("仅数值通道获得结果（符号通道不可用），结果为数值形式，需自行闭式化/验证")
    if r_sym is not None and r_num is not None:
        try:
            d = abs(sp.N(sp.simplify(r_sym - r_num), 20))
            scale = max(abs(sp.N(r_num, 20)), abs(sp.N(r_sym, 20)), sp.Float(1))
            # 绝对下限 1e-13：两通道都接近 0 时（真留数为 0）不该报警
            if d < sp.Float("1e-9") * scale and d < sp.Float("1e-13"):
                out.line("两通道: PASS（一致）")
            elif not num_ok:
                out.line("两通道: ⚠️ 数值围道双半径自检未通过，符号结果保留（数值通道不可靠）")
            else:
                out.line("两通道: ⚠️ 不一致！符号 $%s$ vs 数值 $%s$（差 %s）"
                         % (sp.latex(sp.N(r_sym, 12)), sp.latex(sp.N(r_num, 12)), sp.N(d, 6)))
                if sp.simplify(r_sym) == 0 and abs(sp.N(r_num, 20)) > sp.Float("1e-12"):
                    out.note("符号通道为 0 而数值围道非零（双半径自检已通过）：sympy 漏判"
                             "（本質奇点/高阶极点常见）。⚠️ 采用数值围道结果，符号结果不可信")
                    res = r_num
                else:
                    out.note("两通道有差异：检查半径内是否含其他奇点（可显式给 RADIUS 缩小）或分支切割")
        except Exception as e:
            out.note("两通道比较失败: %s" % e)
    if res is None:
        out.line("⚠️ 两通道均未获得结果，无法给出留数（拒绝输出 0，避免静默错答案）")
        out.note("若表达式含符号参数（如阶数 m），请代入具体数值后再求；"
                 "若是本质奇点，可尝试 series 展开手工取 1/z 系数")
        out.set_result(sp.S.NaN)
        return
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    try:
        out.line("数值: %s" % sp.N(res, 20))
    except Exception:
        pass


def cmd_residues(out, args, opts):
    """residues EXPR VAR：自动找有理/亚纯函数全部有限极点并求各点留数。
    非有理（含本质奇点/支点）时降级为提示，用 residue 手动指定。"""
    if len(args) != 2:
        raise ValueError("用法: residues EXPR VAR")
    f = parse(args[0])
    var = _sym(args[1])
    out.line("函数: $%s$" % sp.latex(f))
    fr = sp.cancel(sp.together(f))
    num, den = fr.as_numer_denom()
    # 周期/超越分母警示：极点可能是无穷族，枚举不完整
    periodic_fns = {sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh, sp.coth}
    if den.has(*periodic_fns):
        out.note("⚠️ 分母含周期函数 %s：奇点为无穷族（如 2kπ），自动枚举只覆盖已解出的有限个，"
                 "「有限极点留数之和」对无穷族无意义（应收敛性问题），请勿直接引用"
                 % sorted({fn.__name__ for fn in periodic_fns if den.has(fn)}))
    poles = []
    try:
        roots = sp.solve(sp.Eq(den, 0), var)
        poles = [sp.simplify(r) for r in roots]
        poles = sorted(set(poles), key=lambda p: (sp.re(sp.N(p, 10)) if p.is_finite else 0))
    except Exception as e:
        out.note("自动找极点失败（%s）；对本质奇点/支点请改用 residue 手动指定" % e)
        poles = []
    if not poles:
        out.note("未能从分母自动解出极点（分母可能含超越/复合结构）。请用 residue 逐点求。")
        out.set_result(sp.S.NaN)
        return
    total = sp.S.Zero
    for p in poles:
        try:
            r = sp.simplify(sp.residue(f, var, p))
        except Exception as e:
            out.line("%s = %s: 求留数失败 (%s)" % (var.name, p, e))
            continue
        total += r
        out.line("极点 %s = %s : Res = $%s$" % (var.name, sp.latex(p), sp.latex(r)))
    total = sp.simplify(total)
    out.set_result(total)
    out.line("有限极点留数之和: $%s$ （数值: %s）" % (sp.latex(total), sp.N(total, 15)))
    try:
        roo = _res_at_oo(f, var)
        out.line("Res_oo = $%s$ （校验: Sum_finite + Res_oo = $%s$，应化简为 0）"
                 % (sp.latex(roo), sp.latex(sp.simplify(total + roo))))
    except Exception:
        out.note("Res_oo 计算失败（函数在 oo 可能不是孤立奇点）")


def cmd_dsolve(out, args, opts):
    """dsolve EQ FUNC：解 ODE 并用 checkodesol 回代验证。EQ 缺 '=' 视为 expr=0。
    注意：sympy 求不出闭式时可能返回截断级数（含 Order 项），会如实标注。"""
    if len(args) != 2:
        raise ValueError("用法: dsolve EQ FUNC（如 dsolve \"(1-z)*Derivative(w(z),(z,2)) + z*Derivative(w(z),z) - w(z) = 0\" w）")
    eq_expr, f, ivar, fname = _parse_ode(args)
    eq = sp.Eq(eq_expr, 0)
    out.line("方程: $%s$" % sp.latex(eq))
    out.line("未知函数: %s(%s)" % (fname, ivar.name))
    if eq_expr.has(sp.Integral):
        out.note("⚠️ 方程含积分项（积分方程），sympy dsolve 无法直接求解——**拒绝输出可疑解**。"
                 "正确路线：对自变量求导化为 ODE。例：f' + a f = ∫₀ˣf(t)dt 两边求导得 "
                 "f'' + a f' = f；初值由原式取 x=0 得 f'(0) = −a f(0)。"
                 "再对化得的 ODE 用 dsolve，最后回代原方程验证")
        out.set_result(sp.S.NaN)
        return
    try:
        hints = sp.classify_ode(eq, f)
        out.line("sympy 提示(前5): %s" % ", ".join(list(hints)[:5]))
    except Exception:
        hints = []
    sols = sp.dsolve(eq, f)
    sol_list = sols if isinstance(sols, list) else [sols]
    for i, s in enumerate(sol_list, 1):
        rhs = s.rhs if hasattr(s, "rhs") else s
        if rhs.has(sp.Order):
            out.line("解 %d: $%s$" % (i, sp.latex(rhs)))
            out.line("  ⚠️ 这只是截断级数近似（sympy 无闭式解），不作为精确答案；请改用 ode-series")
            continue
        try:
            ok, expr = sp.checkodesol(eq, s, f)
            out.line("解 %d: $%s$" % (i, sp.latex(rhs)))
            out.line("  回代验证(checkodesol): %s（残差 $%s$）" % ("PASS" if ok else "FAIL", sp.latex(sp.simplify(expr))))
        except Exception as e:
            out.line("解 %d: $%s$  回代验证异常: %s" % (i, sp.latex(rhs), e))
    out.set_result(sols)
    if sol_list:
        _rhs = sol_list[0].rhs if hasattr(sol_list[0], "rhs") else sol_list[0]
        out.line("结果: $%s$" % sp.latex(_rhs))
        if len(sol_list) > 1:
            out.note("共 %d 组解，上面只把首组写成「结果」行；其余见「解 2/3…」" % len(sol_list))


# ---------------------------------------------------------------- ODE 级数求解辅助（自研，绕开 sympy hint bug）

def _parse_ode(args):
    """解析 'EQ FUNC' -> (eq_expr, f, ivar, fname)。EQ 缺 '=' 视为 expr=0。
    '==' 与 '=' 等价（2026-10-17 修：此前 dsolve 只按 '=' 切分，写 '==' 会抛裸 SyntaxError）。
    `Eq(lhs, rhs)` 也接受，并统一折成 `lhs − rhs`（2026-11-09 修：此前 Eq(...) 会被
    cmd_dsolve 的无条件 `sp.Eq(expr, 0)` 折成 `False` → dsolve 抛 AssertionError：
    `Eq(Equality, 0)` 在 SymPy 里求值成布尔 False，而不是"以该等式为零"）。"""
    eq_s = args[0].replace("==", "=")
    kv = split_top_kv(eq_s, "=")
    try:
        if kv is None:
            eq_expr = parse(eq_s)
        else:
            eq_expr = parse(kv[0]) - parse(kv[1])
    except Exception as e:
        raise ValueError("方程表达式解析失败：收到 %r（%s: %s）。"
                         "提示：导数写 Derivative(y(x),x)；等号可写 '=' 或 '=='；"
                         "也可只写表达式表示 '=0'；或直接写 Eq(lhs, rhs)" % (args[0], type(e).__name__, e))
    # Eq(lhs, rhs) → lhs − rhs；其它关系式（<, <=, !=）不是 ODE，明确拒绝
    # ⚠️ sympy 1.14 的顶层命名空间**没有** sp.Relational（只有 sp.Equality/sp.Ne/…），
    #    必须从 sympy.core.relational 取。
    from sympy.core.relational import Relational, Equality
    if isinstance(eq_expr, Relational):
        if not isinstance(eq_expr, Equality):
            raise ValueError("只支持等式 Eq(lhs, rhs)，收到 %r（不等式不是 ODE）"
                             % type(eq_expr).__name__)
        eq_expr = sp.expand(eq_expr.lhs - eq_expr.rhs)
    fname = args[1].strip()
    # 兼容 y(x) / y 两种写法：只取函数名，自变量从导数中反推
    if "(" in fname:
        fname = fname.split("(", 1)[0].strip()
    ivars = set()
    for der in eq_expr.atoms(sp.Derivative):
        ivars.update(der.variables)
    if not ivars:
        raise ValueError("方程中未出现对自变量的导数，无法确定自变量")
    ivar = sorted(ivars, key=str)[0]
    f = sp.Function(fname)(ivar)
    return eq_expr, f, ivar, fname


def _ode_order(eq_expr):
    return max(d.derivative_count for d in eq_expr.atoms(sp.Derivative))


def _coeff_degs(expr, f, ivar, dorder):
    """返回 [(j, lmin_j)]：c_j(z)=coef of w^{(j)} 中 ivar 的【最低】幂次。
    完整性规则用最低次：幂次 P 上第 j 项的最大级数指标 k=P+j-lmin_j（常数项贡献最大 k），
    只有 k<=n 时方程才未被截断污染。"""
    out = []
    for j in range(dorder + 1):
        c = expr.coeff(sp.Derivative(f, ivar, j)) if j > 0 else expr.coeff(f)
        if c != 0:
            c = sp.expand(c)
            lmin = None
            for term in sp.Add.make_args(c):
                _, e = term.as_coeff_exponent(ivar)
                if lmin is None or e < lmin:
                    lmin = e
            if lmin is None:
                lmin = sp.S.Zero
            out.append((j, int(lmin) if lmin.is_number else 0))
    return out


def _complete_powers(cd, n, lo, hi):
    """幂次 P 完整（所有非零项的级数指标 k=P+j-lmin_j<=n）的列表。"""
    keep = []
    for P in range(lo, hi + 1):
        if all(P + j - lmin <= n for j, lmin in cd):
            keep.append(P)
    return keep


def _resid_check(eq_expr, f, ivar, ws, cd, n, divide=None):
    """回代验证：残差只允许出现在'不完整幂次'上（截断伪影）。返回 (ok, bad_powers)。"""
    resid = sp.expand((eq_expr.doit()).subs(f, ws).doit())
    if divide is not None:
        resid = sp.expand(resid / divide)
    if resid == 0:
        return True, []
    lo = _min_exponent(resid, ivar)
    lo = int(lo) if (lo is not None and lo.is_number and lo != sp.S.NegativeInfinity) else 0
    try:
        poly = sp.Poly(resid, ivar)
    except sp.PolynomialError:
        return False, None
    bad = []
    for k in range(0, poly.degree() + 1):
        c = sp.simplify(poly.coeff_monomial(ivar**k))
        if c == 0:
            continue
        P = k + lo
        # P 在预平移坐标下是否完整幂次（完整幂次上残差必须为 0）
        if all(P + j - dj <= n for j, dj in cd):
            bad.append(P)
    return (not bad), bad


def _min_exponent(expr, ivar):
    """expr 展开后 ivar 的最小幂次（可为符号表达式如 rho-1）；恒为 0 的表达式返回 0。"""
    expr = sp.expand(expr)
    if expr == 0:
        return sp.S.Zero
    mn = None
    for term in sp.Add.make_args(expr):
        _, e = term.as_coeff_exponent(ivar)
        if e is sp.S.NegativeInfinity or e is sp.S.Infinity:
            continue
        if mn is None or e < mn:
            mn = e
    return mn if mn is not None else sp.S.Zero


def _power_series_ordinary(eq_expr, f, ivar, n, out):
    """常点幂级数：w = Σ_{k=0}^{n} a_k z^k，逐次幂收集系数解线性递推。
    只保留"完整"幂次方程（所有项的级数指标 k=P+j-d_j<=n），截断伪影幂次丢弃。"""
    dorder = _ode_order(eq_expr)
    a = sp.symbols("a0:%d" % (n + 1))
    w = sum(a[k] * ivar**k for k in range(n + 1))
    resid = sp.expand((eq_expr.doit()).subs(f, w).doit())
    try:
        poly = sp.Poly(resid, ivar)
    except sp.PolynomialError:
        out.note("残差不是 z 的多项式（系数可能非常函数），常点法失效")
        return None
    expr0 = sp.expand(eq_expr.doit())
    cd = _coeff_degs(expr0, f, ivar, dorder)
    deg = poly.degree()
    keep = _complete_powers(cd, n, 0, deg)
    eqs = [sp.expand(poly.coeff_monomial(ivar**P)) for P in keep]
    unknowns = list(a[dorder:])
    eqs = [e for e in eqs if e != 0]
    solset = sp.linsolve(eqs, unknowns)
    if not solset:
        out.note("线性递推无解：截断阶数 n=%d 可能不够，或方程非常点/非线性" % n)
        return None
    tup = list(solset)[0]
    subst = dict(zip(unknowns, tup))
    w_sol = w.subs(subst)
    free = [a[k] for k in range(dorder)]
    leftover = {s for s in w_sol.free_symbols if s not in free and s != ivar}
    if leftover:
        out.note("截断阶数 n=%d 下仍有未定系数 %s：级数未闭合，建议增大 n 重试" % (n, leftover))
    w_sol = sp.collect(sp.expand(w_sol), free)
    basis = []
    for k in range(dorder):
        vals = {a[j]: (1 if j == k else 0) for j in range(dorder)}
        basis.append(sp.expand(w_sol.subs(vals)))
    return basis


def _frobenius_regular(eq_expr, f, ivar, n, out):
    """正则奇点 Frobenius：w = z^ρ Σ_{k=0}^{n} a_k z^k。返回 [(rho, w)] 列表。
    负幂次先整体平移，再丢最高 dorder 个幂次方程。"""
    dorder = _ode_order(eq_expr)
    rho = sp.Symbol("rho")
    a = sp.symbols("b0:%d" % (n + 1))
    series = sum(a[k] * ivar**k for k in range(n + 1))
    w = ivar**rho * series
    resid = sp.expand((eq_expr.doit()).subs(f, w).doit() / ivar**rho)
    if resid == 0:
        out.note("符号残差恒为 0（方程被级数恒等满足？检查输入）")
        return None
    mn = _min_exponent(resid, ivar)
    shift = -mn if (mn.is_number and mn != sp.S.NegativeInfinity and mn < 0) else 0
    if shift:
        resid = sp.expand(resid * ivar**shift)
    try:
        poly = sp.Poly(resid, ivar)
    except sp.PolynomialError:
        out.note("残差含 z 的非整数/符号幂次，Frobenius 收集失败")
        return None
    deg = poly.degree()
    lo = int(mn) if (mn.is_number and mn != sp.S.NegativeInfinity) else 0
    expr0 = sp.expand(eq_expr.doit())
    cd = _coeff_degs(expr0, f, ivar, dorder)
    # 预平移坐标下幂次 P 对应平移后 P+shift；完整幂次按预平移坐标算
    keep = _complete_powers(cd, n, lo, deg - shift)
    eqs = {P + shift: sp.expand(poly.coeff_monomial(ivar**(P + shift)))
           for P in keep}
    eqs = {k: v for k, v in eqs.items() if v != 0}
    if not eqs:
        out.note("残差恒为零？检查 n")
        return None
    kmin = min(eqs.keys())
    indicial = sp.expand(eqs[kmin])
    if not indicial.has(a[0]):
        out.note("最低次系数不含 a0，结构异常: %s" % indicial)
        return None
    indicial_expr = sp.expand(sp.cancel(indicial / a[0]))
    roots = sp.solve(sp.Eq(indicial_expr, 0), rho)
    out.line("指标方程: $%s = 0$ ，根 ρ = %s" % (sp.latex(indicial_expr), roots))
    results = []
    unknowns = list(a)  # 全部 b 作未知量：共振根可能强制 b0=0，由 linsolve 自行参数化
    for r in roots:
        eqs_r = [sp.expand(e.subs(rho, r)) for e in eqs.values()]
        solset = sp.linsolve(eqs_r, unknowns)
        if not solset:
            out.note("ρ = %s: 递推无解（n 太小或非正则奇点）" % r)
            continue
        tup = list(solset)[0]
        subst = dict(zip(unknowns, tup))
        ws = (ivar**rho * series).subs(rho, r).subs(subst)
        free_syms = sorted([s for s in ws.free_symbols if s in a], key=str)
        if not free_syms:
            out.note("ρ = %s: 递推强制所有系数为 0，该根无 Frobenius 解（对数解情形）" % r)
            continue
        if len(free_syms) > dorder:
            out.note("ρ = %s: 自由参数 %s 多于方程阶数，n=%d 递推未闭合，建议增大 n" % (r, free_syms, n))
        ws = sp.collect(sp.expand(ws), free_syms)
        results.append((r, ws))
    if len(roots) == 2:
        d = sp.simplify(roots[0] - roots[1])
        if d.is_integer and d != 0:
            out.note("两指标根差为整数 %s：第二解一般含对数项，无法自动给出；"
                     "可用降阶法 w2 = w1·∫exp(−∫P dz)/w1² dz 手工求" % d)
    return results


def cmd_ode_series(out, args, opts):
    """ode-series EQ FUNC [N]：z=0 邻域幂级数解。
    自动判常点/正则奇点：先试常点待定系数法，失败再试 Frobenius。
    自研实现，不依赖 sympy 的 2nd_power_series_* hint（有 bug）。"""
    if len(args) not in (2, 3):
        raise ValueError("用法: ode-series EQ FUNC [N]")
    eq_expr, f, ivar, fname = _parse_ode(args[:2])
    n = int(args[2]) if len(args) == 3 else 10
    out.line("方程: $%s = 0$" % sp.latex(eq_expr))
    out.line("在 %s = 0 附近求幂级数解，截断阶数 n=%d" % (ivar.name, n))
    # 判点型：p(z)=-coef_w'/coef_w'', q(z)=-coef_w/coef_w'' 在 0 处解析则常点
    expr = sp.expand(eq_expr.doit())
    cw2 = expr.coeff(sp.Derivative(f, (ivar, 2)))
    cw1 = expr.coeff(sp.Derivative(f, ivar))
    cw0 = (expr - cw2 * sp.Derivative(f, (ivar, 2)) - cw1 * sp.Derivative(f, ivar))
    if cw0 != 0 and not cw0.has(f):
        raise ValueError("无法把方程整理为线性形式 w'' + p w' + q w（cw0=%s 不含 %s）" % (cw0, f))
    p = sp.simplify(-cw1 / cw2)
    q = sp.simplify(-cw0 / (cw2 * f))
    dorder = _ode_order(eq_expr)
    cd = _coeff_degs(expr, f, ivar, dorder)
    ordinary = True
    try:
        if sp.limit(p, ivar, 0) not in (sp.S.NaN,) and not p.has(ivar) or sp.limit(p, ivar, 0).is_finite:
            pass
    except Exception:
        pass
    try:
        p0 = sp.limit(p, ivar, 0)
        q0 = sp.limit(q, ivar, 0)
        # ⚠️ is_finite 对「无假设符号」返回 None（不是 False）。None 只表示"判不了"，
        # 绝不能当成"非常点"：否则 f'' + w²f = 0 这类常系数方程（极限是符号 w²）会被
        # 误判成正则奇点，进 Frobenius 分支吐出含 1/w^10 的**伪解**，再被
        # 「残差随阶数衰减」的判据判成 **假 PASS**（2026-11-09 实测，docs-dev 复现）。
        # 判成常点时若待定系数法失败，下面有「转 Frobenius 再试」的兜底，所以放宽是安全的。
        # 例外：极限是 AccumBounds（如 sin(1/t) 在 0 附近）时 is_finite 也可能是 True，
        # 那种情况必须踢回奇异分支。
        _acc = getattr(sp, "AccumBounds", None)
        _osc = (lambda e: _acc is not None and isinstance(e, _acc))
        ordinary = ((p0.is_finite is not False and not _osc(p0))
                    and (q0.is_finite is not False and not _osc(q0)))
    except Exception:
        ordinary = False
    if ordinary:
        # ⚠️ 措辞边界（2026-11-09 docs-dev 复现）：判据只验「p、q 在 0 的极限有限」，
        # 由「极限有限」推不出「解析」。实测 q = -√t（支点）、-|t|（不可导）、
        # -t²log t（极点）都会被判成常点。这种措辞越界只影响标签不影响结果：
        # 常点法失败会自动兜底到 Frobenius 并诚实报错，不产伪解。
        # 真做解析性判据要分别处理支割/不可导/极点/本性奇点，成本远高于收益。
        out.line("点型判定: z=0 为常点 (p=%s, q=%s 在 0 有有限极限)" % (sp.latex(p), sp.latex(q)))
        res = _power_series_ordinary(eq_expr, f, ivar, n, out)
        if res is None:
            out.note("常点法失败，转 Frobenius 再试")
            res_f = _frobenius_regular(eq_expr, f, ivar, n, out)
            if res_f:
                for r, ws in res_f:
                    out.line("Frobenius 解 (ρ=%s): $%s$" % (sp.latex(r), sp.latex(ws)))
            out.set_result(sp.S.Zero)
            return
        basis = res
        for i, ws in enumerate(basis, 1):
            out.line("独立解 %d (第 %d 个自由系数=1，其余=0): $%s$" % (i, i - 1, sp.latex(ws)))
        # 回代验证（只惩罚完整幂次上的残差）
        for i, ws in enumerate(basis, 1):
            ok, bad = _resid_check(eq_expr, f, ivar, ws, cd, n)
            out.line("解 %d 回代: %s" % (i, "PASS（残差仅为截断伪影）" if ok else
                                         "FAIL，完整幂次 %s 上有残差" % bad))
        out.set_result(sp.Add(*basis))
        return
    # 非常点 -> 正则奇点判定
    zp = sp.simplify(ivar * p)
    zq = sp.simplify(ivar**2 * q)
    reg = False
    try:
        reg = sp.limit(zp, ivar, 0).is_finite and sp.limit(zq, ivar, 0).is_finite
    except Exception:
        reg = False
    if not reg:
        out.note("z=0 不是正则奇点（zp=%s, zq=%s），Frobenius 不适用" % (sp.latex(zp), sp.latex(zq)))
        out.set_result(sp.S.NaN)
        return
    out.line("点型判定: z=0 为正则奇点 (zp=%s, zq=%s)" % (sp.latex(zp), sp.latex(zq)))
    res_f = _frobenius_regular(eq_expr, f, ivar, n, out)
    if res_f:
        for r, ws in res_f:
            ok, bad = _resid_check(eq_expr, f, ivar, ws, cd, n, divide=ivar**r)
            out.line("Frobenius 解 (ρ=%s): $%s$  回代: %s" % (
                sp.latex(r), sp.latex(ws),
                "PASS（残差仅为截断伪影）" if ok else "FAIL，完整幂次 %s 上有残差" % bad))
    out.set_result(sp.S.Zero)


def cmd_numeric_integrate(out, args, opts):
    if len(args) != 4:
        raise ValueError("用法: numeric-integrate EXPR VAR A B")
    f = parse(args[0])
    var = _sym(args[1])
    a, b = parse(args[2]), parse(args[3])
    out.line("被积函数: $%s$" % sp.latex(f))
    out.line("区间: [%s, %s]" % (a, b))
    bad = _scan_singular(f, var, a, b)
    if bad:
        out.note("⚠️ 区间内被积函数存在奇点/不可采样点（前几个: %s）："
                 "含可去奇点（0/0）时 mpmath 可能静默给出错误值。"
                 "请分段积分（绕开奇点）或先用代数化简消去奇点" % [sp.N(x, 6) for x in bad])
    val, err = _quad(f, var, a, b)
    if abs(err) > sp.Float("0.05") * max(abs(val), sp.Float("1e-8")):
        out.note("⚠️ 误差估计 %s 相对值 %s 过大（>5%%）：结果不可信（被积函数振荡/衰减慢/"
                 "含未处理奇点）。建议分段积分或改用围道/级数方法" % (sp.Float(str(err), 5), sp.N(err, 3)))
    out.set_result(val)
    out.line("数值积分: %s" % val)
    out.line("误差估计: %s" % sp.Float(str(err), 5))


# ---------------------------------------------------------------- 分发

# ---------------------------------------------------------------- 多重积分

def _parse_domain(spec):
    """'y:0:x' -> (y, 0, x)。"""
    parts = split_top(spec, ":")
    if len(parts) != 3:
        raise ValueError('积分域应写成 "变量:下限:上限"（如 "y:0:x"），收到 %r' % spec)
    return _sym(parts[0]), parse(parts[1]), parse(parts[2])


def _quad_multi(f, doms):
    """嵌套 mpmath 数值积分（doms 内层在前，从外向内递归）。"""
    fe = sp.lambdify([d[0] for d in doms], f, "mpmath")

    def rec(idx, env):
        if idx < 0:
            return fe(*[env[d[0]] for d in doms])
        v, lo, hi = doms[idx]
        outer = [d[0] for d in doms[idx + 1:]]
        env_outer = [env[u] for u in outer]
        a = sp.lambdify(outer, lo, "mpmath")(*env_outer)
        b = sp.lambdify(outer, hi, "mpmath")(*env_outer)
        if a == b:
            return mp.mpf(0)

        def inner(u, _env=env, _v=v, _idx=idx):
            e = dict(_env)
            e[_v] = u
            return rec(_idx - 1, e)

        return mp.quad(inner, [a, b])

    return rec(len(doms) - 1, {})


def cmd_multi_integrate(out, args, opts):
    """multi-integrate EXPR "v1:LO:HI" "v2:LO2:HI2" ... —— 多重（累次）积分，**内层在前**。
    --subs "x=r*cos(t),y=r*sin(t)" 自动代换并乘 |Jacobian|；--jac EXPR 手动给 Jacobian。"""
    if len(args) < 3:
        raise ValueError(
            '用法: multi-integrate EXPR "内层变量:LO:HI" "外层变量:LO2:HI2" ...\n'
            '  例: multi-integrate "x*y" "y:0:x" "x:0:1"        （先对 y 积，再对 x 积）\n'
            '  极坐标: multi-integrate "exp(-(x^2+y^2))" "r:0:oo" "t:0:2*pi" '
            '--subs "x=r*cos(t),y=r*sin(t)"')
    expr = parse(args[0])
    doms = [_parse_domain(a) for a in args[1:]]
    f = expr
    if opts.get("subs"):
        rules = []
        for part in split_top(opts["subs"]):
            kv = split_top_kv(part, "=")
            if kv is None:
                raise ValueError('--subs 每项应形如 x=r*cos(t)，收到 %r' % part)
            rules.append((parse(kv[0]), parse(kv[1])))
        old = [l for l, _ in rules]
        f = f.subs(rules)
        out.line("变量代换: %s" % "，".join("$%s=%s$" % (sp.latex(a), sp.latex(b)) for a, b in rules))
        news = []
        for _, r in rules:
            news.extend([s for s in r.free_symbols if s not in old])
        news = sorted(set(news), key=str)
        if len(news) == len(old) >= 1:
            J = sp.simplify(sp.Matrix([[sp.diff(r, u) for u in news] for _, r in rules]).det())
            Jabs = sp.simplify(sp.Abs(J))
            out.line("Jacobian: $\\left|\\frac{\\partial(x_1,\\dots)}{\\partial(u_1,\\dots)}\\right| = |%s| = %s$"
                     % (sp.latex(J), sp.latex(Jabs)))
            if Jabs.has(sp.Abs):
                out.note("⚠️ Jacobian 符号无法判定，已保留 |J| 原样；建议用 --sym 声明新变量为正"
                         "（如 --sym \"r:positive\"），或改用 --jac 手动给因子的正形式")
            f = f * Jabs
        else:
            out.note("旧/新变量个数不匹配（或新变量与旧变量同名），未自动计算 Jacobian；可用 --jac 手动给")
    if opts.get("jac"):
        jv = parse(opts["jac"])
        f = f * jv
        out.line("手动乘入 Jacobian 因子: $%s$" % sp.latex(jv))
    try:
        f = sp.simplify(f)
    except Exception:
        pass
    out.line("被积函数（代换后）: $%s$" % sp.latex(f))

    # 累次积分写法（内层先包）
    tex = sp.latex(f)
    for v, lo, hi in doms:
        tex = r"\int_{%s}^{%s} %s\,d%s" % (sp.latex(lo), sp.latex(hi), tex, sp.latex(v))
    out.line("累次积分: $%s$" % tex)

    res = f
    for i, (v, lo, hi) in enumerate(doms, 1):
        try:
            res = sp.trigsimp(sp.simplify(res))
        except Exception:
            pass
        res = sp.integrate(res, (v, lo, hi))
        out.line("第 %d 步（对 %s 积分，%s → %s）: $%s$"
                 % (i, sp.latex(v), sp.latex(lo), sp.latex(hi), sp.latex(res)))
        if isinstance(res, sp.Integral) or res.has(sp.Integral):
            out.note("⚠️ 第 %d 步 sympy 未求出闭式" % i)
            break
    if isinstance(res, sp.Integral) or res.has(sp.Integral):
        try:
            val = _quad_multi(f, doms)
            out.line("降级数值积分: %s" % mp.nstr(val, 15))
            out.set_result(sp.Float(str(val), 15))
        except Exception as e:
            out.note("数值降级失败: %s" % (str(e) or repr(e)))
            out.note("建议：换积分次序 / 换元 / 加 --sym 假设后重试，或拆成多次单变量 integrate")
            out.set_result(res)
        return
    res = sp.simplify(res)
    out.set_result(res)
    out.line("结果: $%s$" % sp.latex(res))
    if not res.free_symbols:
        try:
            out.line("数值: %s" % sp.N(res, 20))
        except Exception:
            pass


# ---------------------------------------------------------------- 判敛

def _safe_conv(obj):
    """sympy 的 is_convergent() 返回 S.true / S.false / None，统一成 Python 布尔。"""
    try:
        v = obj.is_convergent()
    except Exception:
        return None
    if v == True:      # noqa: E712  (S.true == True 成立)
        return True
    if v == False:     # noqa: E712
        return False
    return None


def _partial_trend(f, k, lo, Ns=(100, 200, 400, 800)):
    """算部分和快照，用于给收敛/发散一个数值迹象（不是证明）。"""
    snaps = {}
    try:
        acc = sp.Float(0)
        lo_i = int(sp.N(lo, 5))
        Nmax = max(Ns)
        for j in range(lo_i, lo_i + Nmax):
            acc = acc + sp.N(f.subs(k, j), 30)
            if (j - lo_i + 1) in Ns:
                snaps[j - lo_i + 1] = acc
    except Exception:
        return None
    return snaps


def _has_neg_one_pow(expr):
    for p in expr.atoms(sp.Pow):
        if p.base == sp.S.NegativeOne:
            return True
    return False


def _alt_part(f, k):
    """若 f 是交错项 (-1)^k·a_k（或 (-1)^{k+1}·a_k），返回 a_k；否则 None。
    ⚠️ 必须确认商里【没有】(-1) 的幂，否则正项级数会被误判成交错级数。"""
    for sgn in ((-1) ** k, (-1) ** (k + 1)):
        try:
            q = sp.simplify(f / sgn)
        except Exception:
            continue
        if _has_neg_one_pow(q):
            continue
        try:
            if sp.limit(q, k, sp.oo) == 0:
                return q
        except Exception:
            continue
    return None


def cmd_converge(out, args, opts):
    """converge EXPR VAR [LO] —— 判级数；converge EXPR VAR A B —— 判反常积分。"""
    if len(args) not in (2, 3, 4):
        raise ValueError('用法: converge EXPR VAR [LO]（判 Σ_{n=LO}^{∞}）'
                         ' 或 converge EXPR VAR A B（判 ∫_A^B，B 可为 oo）')
    f = parse(args[0])
    k = _sym(args[1])
    if len(args) <= 3:
        lo = parse(args[2]) if len(args) == 3 else sp.Integer(1)
        out.line("级数: $\\sum_{%s=%s}^{\\infty} %s$" % (sp.latex(k), sp.latex(lo), sp.latex(f)))
        c = _safe_conv(sp.Sum(f, (k, lo, sp.oo)))
        ca = _safe_conv(sp.Sum(sp.Abs(f), (k, lo, sp.oo)))
        out.line("sympy is_convergent: Σa_n=%s ，Σ|a_n|=%s" % (c, ca))
        if c is True:
            if ca is True:
                label, why = "绝对收敛", "Σa_n 与 Σ|a_n| 均收敛（sympy 判定）"
            elif ca is False:
                label, why = "条件收敛", "Σa_n 收敛但 Σ|a_n| 发散"
            else:
                label, why = "收敛", "sympy 判定 Σa_n 收敛；绝对收敛性未判定"
        elif c is False:
            label, why = "发散", "sympy 判定 Σa_n 发散（通项不趋于 0 或部分和无界）"
        else:
            label, why = None, None
        if label is None:
            try:
                sv = sp.summation(f, (k, lo, sp.oo))
                if not sv.has(sp.Sum) and sv.is_finite:
                    label, why = "收敛", "可直接求和得到有限值 $%s$" % sp.latex(sv)
            except Exception:
                pass
        if label is None:
            a = _alt_part(f, k)
            if a is not None:
                out.line("识别为交错级数，取 $a_n=%s$" % sp.latex(a))
                try:
                    dec = sp.limit(a - a.subs(k, k + 1), k, sp.oo)
                except Exception:
                    dec = None
                mono = dec is not None and getattr(dec, "is_nonnegative", None) is not False
                out.line("Leibniz 检查: $a_n\\to0$ 成立；单调性 $a_n-a_{n+1}\\to%s$%s"
                         % (sp.latex(dec) if dec is not None else "（未能求出）",
                            "（非负，递减）" if mono else "（未能确证递减，需人工看）"))
                label = "条件收敛（Leibniz 判别法）" if mono else "可能收敛（Leibniz 前提未完全确证）"
                why = "交错级数 + 通项趋于 0" + (" + 单调递减" if mono else "")
            else:
                try:
                    ratio = sp.Abs(f.subs(k, k + 1) / f)
                    Lr = sp.limit(ratio, k, sp.oo)
                except Exception:
                    Lr = None
                try:
                    Lrt = sp.limit(sp.Abs(f) ** (1 / k), k, sp.oo)
                except Exception:
                    Lrt = None
                if Lr is not None and getattr(Lr, "is_number", False):
                    out.line("比值判别: $\\lim|a_{n+1}/a_n|=%s$" % sp.latex(Lr))
                    if sp.N(Lr) < 1:
                        label, why = "绝对收敛", "比值判别 L<1"
                    elif sp.N(Lr) > 1:
                        label, why = "发散", "比值判别 L>1"
                if label is None and Lrt is not None and getattr(Lrt, "is_number", False):
                    out.line("根值判别: $\\lim|a_n|^{1/n}=%s$" % sp.latex(Lrt))
                    if sp.N(Lrt) < 1:
                        label, why = "绝对收敛", "根值判别 L<1"
                    elif sp.N(Lrt) > 1:
                        label, why = "发散", "根值判别 L>1"
                if label is None:
                    label, why = "无法判定", "sympy 与比式/根式判别均未给出结论"
        snaps = _partial_trend(f, k, lo)
        if snaps:
            out.line("部分和迹象: %s" % "，".join("S_%d=%s" % (n, sp.N(v, 10)) for n, v in sorted(snaps.items())))
            keys = sorted(snaps)
            if len(keys) >= 2:
                d = abs(snaps[keys[-1]] - snaps[keys[-2]])
                out.line("相邻快照差 |S_%d−S_%d| = %s" % (keys[-1], keys[-2], sp.N(d, 6)))
        out.set_result(label)
        out.line("判定: **%s**%s" % (label, "（依据：%s）" % why if why else ""))
        if label == "无法判定":
            out.note("建议：手写比较判别/积分判别，或换用 --sym 加假设后重试；"
                     "部分和迹象只作参考，不是证明")
        return
    # 反常积分
    a, b = parse(args[2]), parse(args[3])
    out.line("反常积分: $\\int_{%s}^{%s} %s\\,d%s$" % (sp.latex(a), sp.latex(b), sp.latex(f), sp.latex(k)))
    c = _safe_conv(sp.Integral(f, (k, a, b)))
    ca = _safe_conv(sp.Integral(sp.Abs(f), (k, a, b)))
    out.line("sympy is_convergent: ∫f=%s ，∫|f|=%s" % (c, ca))
    if c is True:
        label = "绝对收敛" if ca is True else ("条件收敛" if ca is False else "收敛")
        why = "sympy 判定 ∫f 收敛" + ("，且 ∫|f| 收敛" if ca is True else
                                     ("，但 ∫|f| 发散" if ca is False else ""))
    elif c is False:
        label, why = "发散", "sympy 判定积分发散"
    else:
        label, why = None, "sympy 未判定"
    if a != -sp.oo and b != sp.oo:
        bad = _scan_singular(f, k, a, b)
        if bad:
            out.note("区间内出现奇点/不可采样点: %s（端点或内部瑕点，按反常积分处理）"
                     % [sp.N(x, 6) for x in bad])
    val = err = None
    try:
        val, err = _quad(f, k, a, b)
        out.line("数值: %s（误差估计 %s）" % (sp.N(val, 12), sp.Float(str(err), 3)))
    except Exception as e:
        out.note("数值积分失败: %s" % (str(e) or repr(e)))
    if label is None:
        try:
            iv = sp.integrate(f, (k, a, b))
            if not iv.has(sp.Integral) and iv.is_finite is True:
                label, why = "收敛", "可直接算出有限值 $%s$" % sp.latex(iv)
        except Exception:
            pass
    if label is None:
        if b == sp.oo:
            for p in (1, 2, 3, 4):
                try:
                    L = sp.limit(f * k ** p, k, sp.oo)
                except Exception:
                    L = None
                if (L is not None and getattr(L, "is_number", False)
                        and L != 0 and getattr(L, "is_finite", False)):
                    out.line("量级判别: $x^{%s}f(x)\\to%s$（非零有限），故 f 与 $1/x^{%s}$ 同阶"
                             % (p, sp.latex(L), p))
                    label = "收敛" if p > 1 else "发散"
                    why = "比较判别（与 p=%s 的 p 积分同阶）" % p
                    break
        if label is None:
            try:
                vn, en = sp.N(val), sp.N(err)
                if vn.is_finite and abs(vn) < sp.Float("1e8"):
                    if abs(en) <= sp.Float("1e-4") * max(abs(vn), sp.Float(1)):
                        label, why = "收敛（数值迹象）", "数值积分给出有限值 %s（误差 %s）" % (vn, en)
                    else:
                        label, why = "无法判定", "数值误差过大，不可作为判据"
                else:
                    label, why = "发散（数值迹象）", "数值积分发散/无界"
            except Exception:
                label, why = "无法判定", "符号与数值通道均未给出结论"
    out.set_result(label)
    out.line("判定: **%s**%s" % (label, "（依据：%s）" % why if why else ""))
    if label.startswith("无法判定"):
        out.note("建议：手写比较判别/等价量分析；瑕点处可先做 x−a 的等价无穷小替换")


# ---------------------------------------------------------------- 傅里叶级数

def cmd_fourier(out, args, opts):
    """fourier EXPR VAR L [N] —— 在 [-L, L] 上展开，N 为截断项数（默认 5）。"""
    if len(args) not in (3, 4):
        raise ValueError('用法: fourier EXPR VAR L [N]（区间 [-L, L]，N 默认 5）')
    f = parse(args[0])
    x = _sym(args[1])
    L = parse(args[2])
    N = int(args[3]) if len(args) == 4 else 5
    out.line("函数: $f(x)=%s$ ，区间 $[%s, %s]$" % (sp.latex(f), sp.latex(-L), sp.latex(L)))
    n = sp.Symbol("n", integer=True, positive=True)
    a0 = an = bn = None
    try:
        a0 = sp.simplify(sp.integrate(f, (x, -L, L)) / L)
        an = sp.simplify(sp.integrate(f * sp.cos(n * sp.pi * x / L), (x, -L, L)) / L)
        bn = sp.simplify(sp.integrate(f * sp.sin(n * sp.pi * x / L), (x, -L, L)) / L)
        if any(v is not None and v.has(sp.Integral) for v in (a0, an, bn)):
            out.note("系数通式含未求值积分，改用数值/截断写法")
            a0 = an = bn = None
    except Exception as e:
        out.note("系数通式求解失败: %s" % (str(e) or repr(e)))
    if a0 is not None:
        out.line("$a_0=\\frac{1}{L}\\int_{-L}^{L}f\\,dx=%s$" % sp.latex(a0))
        out.line("$a_n=\\frac{1}{L}\\int_{-L}^{L}f\\cos\\frac{n\\pi x}{L}dx=%s$" % sp.latex(an))
        out.line("$b_n=\\frac{1}{L}\\int_{-L}^{L}f\\sin\\frac{n\\pi x}{L}dx=%s$" % sp.latex(bn))
    try:
        S = sp.fourier_series(f, (x, -L, L)).truncate(N)
        out.line("前 %d 项（sympy fourier_series）: $%s$" % (N, sp.latex(sp.simplify(S))))
    except Exception as e:
        if an is not None and bn is not None:
            S = a0 / 2 + sum((an * sp.cos(k * sp.pi * x / L) + bn * sp.sin(k * sp.pi * x / L)).subs(n, k)
                             for k in range(1, N + 1))
            S = sp.simplify(S)
            out.line("前 %d 项（由 a_n/b_n 手工拼装）: $%s$" % (N, sp.latex(S)))
        else:
            S = None
            out.note("傅里叶和构造失败: %s" % (str(e) or repr(e)))
    try:
        fL = sp.limit(f, x, L, "-")
        fmL = sp.limit(f, x, -L, "+")
        endv = sp.simplify((fL + fmL) / 2)
        out.line("端点 $x=\\pm %s$ 处，和函数收敛于 $\\frac{f(-L^+)+f(L^-)}{2}=%s$"
                 "（连续时即 $f(\\pm L)$；间断时取左右极限平均）"
                 % (sp.latex(L), sp.latex(endv)))
        if sp.simplify(fL - fmL) != 0:
            out.note("端点左右极限不等 → 该点是和函数的间断点，级数在端点收敛于平均值（Dirichlet 定理）")
    except Exception:
        pass
    out.line("提示：连续点处 $S(x)=f(x)$；间断点 $x_0$ 处 $S(x_0)=\\frac{f(x_0^-)+f(x_0^+)}{2}$")
    out.set_result(S)


# ---------------------------------------------------------------- 正交对角化

def cmd_orthdiag(out, args, opts):
    """orthdiag MAT —— 实对称矩阵正交对角化（QᵀAQ=Λ），附双自检与二次型标准化。"""
    if len(args) != 1:
        raise ValueError('用法: orthdiag "[[2,1],[1,2]]"（实对称矩阵）')
    m = _sympify_matrix(args[0])
    if m.rows != m.cols:
        raise ValueError("需要方阵，收到 %dx%d" % (m.rows, m.cols))
    out.line("A = $%s$" % sp.latex(m))
    if m.is_symmetric() is False:
        raise ValueError("矩阵不对称 —— 正交对角化只对实对称矩阵成立（考研二次型必为对称阵）")
    if m.is_symmetric() is None:
        out.note("无法确证对称性（含未定符号），仍按对称阵处理，请自行确认")
    try:
        P, D = m.diagonalize(normalize=True)
    except Exception as e:
        raise ValueError("对角化失败（矩阵可能不可对角化）: %s" % (str(e) or repr(e)))
    out.line("特征值对角阵 $\\Lambda=%s$" % sp.latex(D))
    out.line("正交矩阵 $Q=%s$（列为标准正交特征向量）" % sp.latex(P))
    out.line("自检 $Q^TQ=%s$" % sp.latex(sp.simplify(P.T * P)))
    out.line("自检 $Q^TAQ=%s$" % sp.latex(sp.simplify(P.T * m * P)))
    ev = [sp.simplify(D[i, i]) for i in range(m.rows)]
    ys = sp.symbols("y1:%d" % (m.rows + 1))
    qform = sum(ev[i] * ys[i] ** 2 for i in range(m.rows))
    out.line("令 $x=Qy$，则 $x^TAx=%s$" % sp.latex(qform))
    try:
        nums = [sp.N(e) for e in ev]
        if all(v > 0 for v in nums):
            kind = "正定"
        elif all(v < 0 for v in nums):
            kind = "负定"
        elif all(v >= 0 for v in nums) or all(v <= 0 for v in nums):
            kind = "半正定/半负定（有零特征值）"
        else:
            kind = "不定"
        out.line("定性: **%s**（特征值 %s）" % (kind, [sp.N(e, 8) for e in ev]))
    except Exception:
        pass
    out.set_result(D)


# ---------------------------------------------------------------- 概率统计

def _stats():
    import sympy.stats as _st
    return _st


_DIST_ARGS = {
    "normal": ("Normal", 2, "N(μ, σ²)，σ 为标准差"),
    "uniform": ("Uniform", 2, "U(a, b)"),
    "exp": ("Exponential", 1, "Exp(λ)，λ 为速率"),
    "poisson": ("Poisson", 1, "P(λ)"),
    "binomial": ("Binomial", 2, "B(n, p)"),
    "geom": ("Geometric", 1, "G(p)"),
    "gamma": ("Gamma", 2, "Gamma(k, θ)"),
    "chi2": ("ChiSquared", 1, "χ²(k)"),
    "t": ("StudentT", 1, "t(ν)"),
    "beta": ("Beta", 2, "Beta(a, b)"),
    "f": ("F", 2, "F(d1, d2)"),
    "lognormal": ("LogNormal", 2, "lnN(μ, σ)"),
}
_DISCRETE = {"poisson", "binomial", "geom"}


def _make_rv(args):
    """args = [分布名, 参数...] -> (name, RandomSymbol X)。"""
    if not args:
        raise ValueError("缺少分布名，可用: %s" % " / ".join(sorted(_DIST_ARGS)))
    key = args[0].strip().lower()
    if key not in _DIST_ARGS:
        raise ValueError("未知分布 %r，可用: %s" % (key, " / ".join(sorted(_DIST_ARGS))))
    fname, npar, desc = _DIST_ARGS[key]
    if len(args) != 1 + npar:
        raise ValueError("%s 需要 %d 个参数（%s），收到 %d 个"
                         % (key, npar, desc, len(args) - 1))
    params = [parse(a) for a in args[1:]]
    st = _stats()
    X = getattr(st, fname)("X", *params)
    return key, X, desc


def _mgf_calc(X, key, t):
    """M(t)=E(e^{tX})；离散型 sympy 常给未求值的 Sum，这里用 pmf 显式求和兜底。"""
    st = _stats()
    M = sp.simplify(st.E(sp.exp(t * X)))
    if isinstance(M, sp.Piecewise):
        M = M.args[0][0]
    if M.has(sp.Sum) or M.has(sp.Integral):
        # 用 z=exp(t) 把 e^{tk} 换成 z^k（sympy 才能识别几何级数），求和后回代
        z = sp.Symbol("z")
        k = sp.Symbol("k", integer=True, nonnegative=True)
        for lo in (0, 1):
            try:
                pmf = sp.expand(X.pspace.distribution.pdf(k), force=True)
                S = sp.summation(pmf * z ** k, (k, lo, sp.oo))
                if S.has(sp.Piecewise):
                    # 分段式通常形如 Piecewise(主支, (Sum, True))/2，取主支
                    S = S.replace(lambda e: isinstance(e, sp.Piecewise),
                                  lambda e: e.args[0][0])
                if S.has(sp.Sum) or S.has(sp.Integral):
                    continue
                M2 = sp.simplify(S.subs(z, sp.exp(t)))
                if sp.simplify(M2.subs(t, 0)) == 1:
                    return M2
            except Exception:
                continue
    return M


def cmd_dist(out, args, opts):
    if len(args) < 2:
        raise ValueError("用法: dist NAME 参数...（NAME: %s）" % " / ".join(sorted(_DIST_ARGS)))
    key, X, desc = _make_rv(args)
    st = _stats()
    out.line("分布: **%s** —— %s" % (key, desc))
    try:
        out.line("$E(X)=%s$" % sp.latex(sp.simplify(st.E(X))))
    except Exception as e:
        out.note("期望失败: %s" % (str(e) or repr(e)))
    try:
        out.line("$Var(X)=%s$" % sp.latex(sp.simplify(st.variance(X))))
    except Exception as e:
        out.note("方差失败: %s" % (str(e) or repr(e)))
    x = sp.Symbol("x") if key not in _DISCRETE else sp.Symbol("k", integer=True, nonnegative=True)
    res = None
    try:
        res = st.density(X)(x)
        if res.has(sp.DiracDelta):
            try:
                res = X.pspace.distribution.pdf(x)
            except Exception:
                pass
        out.line("%s $=%s$" % ("分布律 $P(X=k)$" if key in _DISCRETE else "密度 $f(x)$", sp.latex(res)))
    except Exception as e:
        out.note("密度/分布律失败: %s" % (str(e) or repr(e)))
    t = sp.Symbol("t")
    try:
        M = _mgf_calc(X, key, t)
        if isinstance(M, sp.Piecewise):
            M = M.args[0][0]
            out.note("mgf 原为分段式（含收敛域条件），已取收敛域内的主支")
        if not M.has(sp.Integral) and not M.has(sp.Sum):
            out.line("矩母函数 $M(t)=E(e^{tX})=%s$" % sp.latex(M))
    except Exception:
        out.note("矩母函数未能求出（部分分布不存在 mgf，如 t 分布）")
    out.set_result(res)


def cmd_expect(out, args, opts):
    if len(args) < 2:
        raise ValueError("用法: expect EXPR NAME 参数...（随机变量统一写 X 或 x）")
    key, X, _ = _make_rv(args[1:])
    e0 = parse(args[0])
    expr = e0.subs(sp.Symbol("X"), X).subs(sp.Symbol("x"), X)
    st = _stats()
    out.line("X ~ %s，求 $E[%s]$" % (key, sp.latex(e0)))
    val = sp.simplify(st.E(expr))
    out.set_result(val)
    out.line("结果: $%s$" % sp.latex(val))
    try:
        if not val.free_symbols:
            out.line("数值: %s" % sp.N(val, 15))
    except Exception:
        pass


def cmd_var(out, args, opts):
    """var NAME 参数... [EXPR] —— 不给 EXPR 就给 Var(X)；给了就按 E(g²)−E(g)² 算。"""
    if len(args) < 2:
        raise ValueError("用法: var NAME 参数... [EXPR]（如 var normal 0 1 ；var normal 0 1 \"x^2\"）")
    key = args[0].strip().lower()
    if key not in _DIST_ARGS:
        raise ValueError("未知分布 %r" % key)
    npar = _DIST_ARGS[key][1]
    has_expr = len(args) == 2 + npar
    if len(args) not in (1 + npar, 2 + npar):
        raise ValueError("%s 需要 %d 个参数，可再跟一个表达式" % (key, npar))
    key, X, _ = _make_rv(args[: 1 + npar])
    st = _stats()
    if not has_expr:
        out.line("X ~ %s，$Var(X)=%s$" % (key, sp.latex(sp.simplify(st.variance(X)))))
        out.set_result(sp.simplify(st.variance(X)))
        return
    g0 = parse(args[-1])
    g = g0.subs(sp.Symbol("X"), X).subs(sp.Symbol("x"), X)
    E1 = sp.simplify(st.E(g))
    E2 = sp.simplify(st.E(g ** 2))
    V = sp.simplify(E2 - E1 ** 2)
    out.line("$E[%s]=%s$ ，$E[%s^2]=%s$" % (sp.latex(g0), sp.latex(E1), sp.latex(g0), sp.latex(E2)))
    out.set_result(V)
    out.line("$Var(%s)=E(g^2)-[E(g)]^2=%s$" % (sp.latex(g0), sp.latex(V)))


def cmd_mgf(out, args, opts):
    if len(args) < 2:
        raise ValueError("用法: mgf NAME 参数...")
    key, X, _ = _make_rv(args)
    st = _stats()
    t = sp.Symbol("t")
    M = _mgf_calc(X, key, t)
    if isinstance(M, sp.Piecewise):
        M = M.args[0][0]
        out.note("mgf 原为分段式（含收敛域条件），已取收敛域内的主支")
    out.set_result(M)
    out.line("$M(t)=E(e^{tX})=%s$" % sp.latex(M))
    try:
        out.line("$M(0)=%s$（应等于 1）" % sp.latex(sp.simplify(M.subs(t, 0))))
        out.line("$M'(0)=%s$（应等于 E(X)）" % sp.latex(sp.simplify(sp.diff(M, t).subs(t, 0))))
    except Exception:
        pass


def cmd_mle(out, args, opts):
    """mle LOGLIK VAR —— 对数似然对参数求导置零，并检验二阶导（极大）条件。"""
    if len(args) != 2:
        raise ValueError('用法: mle LOGLIK VAR（LOGLIK 为对数似然，含数据符号；'
                         '如 mle "n*log(theta)-theta*S" theta）')
    L = parse(args[0])
    th = sp.Symbol(args[1])
    out.line("对数似然: $\\ell(%s)=%s$" % (sp.latex(th), sp.latex(L)))
    d1 = sp.simplify(sp.diff(L, th))
    out.line("得分函数: $\\ell\'(%s)=%s$" % (sp.latex(th), sp.latex(d1)))
    sols = sp.solve(sp.Eq(d1, 0), th)
    if not sols:
        out.line("无驻点解 —— 极值可能在参数空间边界，需单独讨论")
        out.set_result(sp.S.EmptySet)
        return
    d2 = sp.simplify(sp.diff(L, th, 2))
    out.line("二阶导: $\\ell\'\'(%s)=%s$" % (sp.latex(th), sp.latex(d2)))
    best = None
    for s in sols:
        d2v = sp.simplify(d2.subs(th, s))
        if not (d2v.is_negative or d2v.is_positive):
            # 符号未定：按「数据/参数均为正」重判（考研似然里的 n、Σxᵢ 都是正量）
            try:
                pmap = {q: sp.Symbol(q.name, positive=True) for q in d2v.free_symbols}
                d2v2 = sp.simplify(d2v.subs(pmap))
                if d2v2.is_negative or d2v2.is_positive:
                    out.note("二阶导在原符号下符号未定，按「数据/参数为正」判定：$\\ell''=%s$"
                             % sp.latex(d2v2))
                    d2v = d2v2
            except Exception:
                pass
        try:
            if d2v.is_negative:
                verdict = "极大值 ✅"
                best = s
            elif d2v.is_positive:
                verdict = "极小值（舍去）"
            else:
                verdict = "二阶导符号未定，需人工判（可用 --sym 给数据符号加正假设）"
        except Exception:
            verdict = "二阶导符号未定"
        out.line("驻点 $\\hat{%s}=%s$ ，$\\ell''=%s$ → %s"
                 % (sp.latex(th), sp.latex(s), sp.latex(d2v), verdict))
    out.set_result(best if best is not None else sols[0])
    if best is not None:
        out.line("最大似然估计: $\\hat{%s}=%s$" % (sp.latex(th), sp.latex(best)))
        out.line("结果: $%s$" % sp.latex(best))


def _t_quantile(df, p):
    """t(df) 的上分位数，用 mpmath 数值反解。
    ⚠️ 不要用 sympy 的 st.quantile(StudentT)：符号反解会挂死（实测 SIGTERM）。"""
    d = mp.mpf(str(sp.N(df, 20)))
    pp = mp.mpf(str(sp.N(p, 20)))

    def F(q):
        x = d / (d + q * q)
        tail = 0.5 * mp.betainc(d / 2, mp.mpf("0.5"), 0, x, regularized=True)
        return (1 - tail if q > 0 else tail) - pp

    return mp.findroot(F, mp.mpf(1))


def cmd_ci(out, args, opts):
    """ci normal MU SIGMA N LEVEL（σ 已知，z 区间）；ci t XBAR S N LEVEL（σ 未知，t 区间）。"""
    if len(args) != 5:
        raise ValueError('用法: ci normal MU SIGMA N LEVEL（σ 已知） 或 ci t XBAR S N LEVEL（σ 未知）\n'
                         '  例: ci normal 0 1 16 0.95 ；ci t 3.2 0.5 9 0.95')
    kind = args[0].strip().lower()
    a1, a2, n, lvl = parse(args[1]), parse(args[2]), parse(args[3]), parse(args[4])
    q = sp.simplify((1 + lvl) / 2)
    st = _stats()
    if kind in ("normal", "z"):
        Z = st.Normal("Z", 0, 1)
        zq = st.quantile(Z)(q)
        if a1 != 0:
            out.note("z 区间用于 μ 未知但 σ 已知的场合；你给了 MU=%s，结果是在其附近的形式区间" % a1)
        half = sp.simplify(zq * a2 / sp.sqrt(n))
        lo, hi = sp.simplify(a1 - half), sp.simplify(a1 + half)
        mid = a1
        out.line("枢轴量 $Z=\\frac{\\bar X-\\mu}{\\sigma/\\sqrt n}\\sim N(0,1)$，"
                 "$z_{\\alpha/2}=%s$" % sp.latex(zq))
        out.line("置信区间: $[%s,\\ %s]$" % (sp.latex(lo), sp.latex(hi)))
        out.line("半宽: $%s\\cdot\\frac{%s}{\\sqrt{%s}}=%s$"
                 % (sp.latex(zq), sp.latex(a2), sp.latex(n), sp.latex(half)))
    elif kind in ("t", "student"):
        df = n - 1
        tqv = sp.Float(str(_t_quantile(df, q)), 15)
        half = sp.simplify(tqv * a2 / sp.sqrt(n))
        lo, hi = sp.simplify(a1 - half), sp.simplify(a1 + half)
        out.line("枢轴量 $T=\\frac{\\bar X-\\mu}{S/\\sqrt n}\\sim t(%s)$，$t_{\\alpha/2}(%s)\\approx %s$"
                 % (df, df, sp.N(tqv, 10)))
        out.line("置信区间: $[%s,\\ %s]$" % (sp.latex(lo), sp.latex(hi)))
        out.line("半宽: $%s\\cdot\\frac{%s}{\\sqrt{%s}}=%s$"
                 % (sp.N(tqv, 10), sp.latex(a2), sp.latex(n), sp.latex(sp.N(half, 10))))
    else:
        raise ValueError("只支持 normal（σ 已知）/ t（σ 未知），收到 %r" % kind)
    out.set_result(sp.Tuple(lo, hi))
    try:
        out.line("数值: [%s, %s]" % (sp.N(lo, 8), sp.N(hi, 8)))
    except Exception:
        pass


def _mt_main_inner(argv):
    global E_MAP_ENABLED
    flags = {"--json": "json", "--float": "float", "--numeric": "numeric", "--deep": "deep",
             "--preserve-e": "preserve_e", "--coeffs": "coeffs"}
    opts = {v: False for v in flags.values()}
    opts.update({"subs": None, "jac": None, "at": None})
    positional = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("--subs", "--jac", "--at"):
            if i + 1 >= len(argv):
                print("ERROR: %s 需要参数（如 --subs \"x=r*cos(t),y=r*sin(t)\"）" % tok)
                return 1
            opts[tok[2:]] = argv[i + 1]
            i += 2
            continue
        if tok == "--sym":
            if i + 1 >= len(argv):
                print("ERROR: --sym 需要参数，如 --sym \"n:integer\"")
                return 1
            register_syms(argv[i + 1])
            i += 2
            continue
        if tok in flags:
            opts[flags[tok]] = True
            if tok == "--preserve-e":
                E_MAP_ENABLED = False
        else:
            positional.append(tok)
        i += 1
    if not positional or positional[0] in ("-h", "--help", "help", "commands"):
        print(__doc__)
        return 0
    cmd = positional[0]
    args = positional[1:]
    rational = not opts["float"]
    global parse
    _parse_orig = parse

    def parse(s, rational=rational):  # noqa: F811
        return _parse_orig(s, rational=rational)

    out = _MT_Out(opts["json"])
    try:
        if cmd == "integrate":
            cmd_integrate(out, args, opts)
        elif cmd == "subs-integrate":
            cmd_subs_integrate(out, args, opts)
        elif cmd == "multi-integrate":
            cmd_multi_integrate(out, args, opts)
        elif cmd == "converge":
            cmd_converge(out, args, opts)
        elif cmd == "fourier":
            cmd_fourier(out, args, opts)
        elif cmd == "orthdiag":
            cmd_orthdiag(out, args, opts)
        elif cmd == "dist":
            cmd_dist(out, args, opts)
        elif cmd == "expect":
            cmd_expect(out, args, opts)
        elif cmd == "var":
            cmd_var(out, args, opts)
        elif cmd == "mgf":
            cmd_mgf(out, args, opts)
        elif cmd == "mle":
            cmd_mle(out, args, opts)
        elif cmd == "ci":
            cmd_ci(out, args, opts)
        elif cmd == "diff":
            cmd_diff(out, args, opts)
        elif cmd == "solve":
            cmd_solve(out, args, opts)
        elif cmd == "simplify":
            cmd_simplify(out, args, opts)
        elif cmd in ("expand", "factor", "together", "apart", "cancel", "hyperexpand",
                     "trigsimp", "logcombine", "radsimp", "powsimp"):
            cmd_basic(out, args, opts, getattr(sp, cmd), cmd)
        elif cmd == "limit":
            cmd_limit(out, args, opts)
        elif cmd == "series":
            cmd_series(out, args, opts)
        elif cmd == "summation":
            cmd_sumprod(out, args, opts, sp.summation, "summation", "sum")
        elif cmd == "product":
            cmd_sumprod(out, args, opts, sp.product, "product", "prod")
        elif cmd == "matrix":
            cmd_matrix(out, args, opts)
        elif cmd == "matrix-eqsolve":
            cmd_matrix_eqsolve(out, args, opts)
        elif cmd == "evalf":
            cmd_evalf(out, args, opts)
        elif cmd == "subs":
            cmd_subs(out, args, opts)
        elif cmd == "coeff":
            cmd_coeff(out, args, opts)
        elif cmd == "latex":
            cmd_latex(out, args, opts)
        elif cmd == "nsimplify":
            cmd_nsimplify(out, args, opts)
        elif cmd == "gammasimp":
            cmd_gamma_simp(out, args, opts, sp.gammasimp, "gammasimp")
        elif cmd == "combsimp":
            cmd_gamma_simp(out, args, opts, sp.combsimp, "combsimp")
        elif cmd == "check":
            cmd_check(out, args, opts)
        elif cmd == "numeric-integrate":
            cmd_numeric_integrate(out, args, opts)
        elif cmd == "residue":
            cmd_residue(out, args, opts)
        elif cmd == "residues":
            cmd_residues(out, args, opts)
        elif cmd == "dsolve":
            cmd_dsolve(out, args, opts)
        elif cmd == "ode-series":
            cmd_ode_series(out, args, opts)
        else:
            out.finish(ok=False, error="未知命令: %s（用 help 查看用法）" % cmd)
            return 1
    except RuntimeError as e:
        return out.finish(ok=False, error=e)
    except Exception as e:
        msg = ("%s: %s" % (type(e).__name__, e)).strip()
        if msg in ("", ":", "Exception:", type(e).__name__ + ":"):
            msg = repr(e)
        # 内部哑变量名（Dummy 生成 _w/_x）对用户不可读，替换为友好名
        msg = msg.replace("_w", "w").replace("_x", "x")
        return out.finish(ok=False, error=msg)
    return out.finish(ok=True)

def _mt_main(argv):
    """math_tool 入口的隔离包装。

    math_tool 的 main 里有 `global parse` + `def parse(...)`，且**从不恢复** ——
    独立进程跑一条命令无所谓，但合并进 mathkit 后，一次 --float 委托会把全局
    parse 永久换成 rational=False，后续所有命令的 1/4 都悄悄变成 0.25。
    这里保存/恢复 parse 与 E_MAP_ENABLED，把副作用限制在单次调用内。
    """
    global parse, E_MAP_ENABLED
    _saved_parse, _saved_emap = parse, E_MAP_ENABLED
    try:
        return _mt_main_inner(argv)
    finally:
        parse, E_MAP_ENABLED = _saved_parse, _saved_emap


# ---------------------------------------------------------------- 输出编码
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ---------------------------------------------------------------- 可选引擎
try:
    import symengine as _se
    HAS_SE = True
except Exception:
    _se = None
    HAS_SE = False

ENGINE = "auto"

# 模块导入阶段耗时（ms）。不含 Python 解释器自身启动（约 0.5 s，脚本内部测不到），
# 但覆盖了 import sympy / math_tool / symengine 这几笔真正的大头。
IMPORT_MS = (time.perf_counter() - _T_PROC_START) * 1000

# --engine 只接受这三个值；用白名单判断「下一个 token 是不是引擎名」，
# 避免 `--engine expand "x^2"` 把命令名当成引擎值吞掉。
ENGINE_NAMES = ("auto", "sympy", "symengine")

TRIG_METHODS = ("matching", "groebner", "combined")

# 取值受限的选项：只有下一个 token 命中白名单才算作它的值，否则视为「缺值」。
_VALUE_FLAGS = {"engine": ENGINE_NAMES, "method": TRIG_METHODS}

# 纯布尔选项：永不消费后继 token。没有这张表时 `--trace EXPR` 会把表达式吃成
# 选项值（旧文档因此要求「布尔开关一律放最后」），这条限制现在取消了。
_BOOL_FLAGS = {
    "json", "trace", "trig", "no-check", "coeffs", "deep", "force",
    "preserve-e", "normalize", "quiet", "physics", "metric", "quick",
    # float / numeric 是委托层（math_tool）的布尔开关。漏在这里的后果很隐蔽：
    # `mathkit.py --float integrate "x^2" x` 会把 "integrate" 吃成 --float 的值，
    # 命令名消失 → 报「未知命令: x^2」。（2026-11-09 实测）
    "float", "numeric",
    # P1：曲率快路径（不造 256 分量 Riemann、不做逐分量化简）
    "sparse",
    # dim 的显式放行开关（见 c_dim）：默认遇到表外符号直接报错，不许静默按无量纲算。
    "assume-dimensionless",
}

# 只对 mathkit 自己路由命令有意义的开关：**不能**转发给委托层。
# 踩过的坑：`--physics solve "r^2-2*M*r+a^2+Q^2" r` 报「用法: solve EQS VARS」——
# math_tool 的选项表里没有 --physics，它把这个 token 当位置参数收下，
# solve 于是拿到 3 个位置参数。同理 --trace/--no-check/--diag 等也会污染。
_ROUTER_ONLY_OPTS = {
    "physics", "diag", "field", "degree", "all", "first", "lower",
    "no-simplify", "no-check", "trace", "trig", "force", "quiet",
    "normalize", "deadline", "quick",
}


# ---------------------------------------------------------------- 解析工具
# math_tool 内部叫 parse / split_top / _sympify_matrix，mathkit 历史代码用带下划线的名字。
# 这里做一次别名，避免改动 100+ 处调用点。_sym 两边同名同义，直接用 math_tool 的。
_parse = parse
_matrix = _sympify_matrix
_split = split_top


def _vars(spec: str):
    return [_sym(v) for v in _split(spec)] if spec else []


# ---------------------------------------------------------------- 引擎层
def _se_expr(text):
    """字符串直接进 SymEngine（避免先造 SymPy 对象再转换）。"""
    return _se.sympify(text.replace("^", "**"))


def c_se(out, pos, opt):
    """全程留在 SymEngine：结果不转回 SymPy（大表达式转回会被 O(n²) 展平拖死）。"""
    if not HAS_SE:
        return out.finish(ok=False, error="未安装 symengine，先 pip install symengine")
    op = pos[0].lower()
    e = _se_expr(pos[1])
    if op == "expand":
        r = e.expand()
    elif op == "diff":
        v = _se.Symbol(pos[2])
        n = int(pos[3]) if len(pos) > 3 else 1
        r = _se.diff(e, v, n)
    elif op == "subs":
        r = e
        for kv in _split(pos[2]):
            k, v = kv.split("=", 1)
            r = r.subs(_se.Symbol(k.strip()), _se.sympify(v.strip()))
    elif op == "series":
        v = _se.Symbol(pos[2])
        n = int(pos[3]) if len(pos) > 3 else 10
        r = _se.series(e, v, 0, n)
    elif op == "eval":
        r = e
        for kv in _split(pos[2]):
            k, v = kv.split("=", 1)
            r = r.subs(_se.Symbol(k.strip()), _se.sympify(v.strip()))
        r = r.evalf()
    else:
        return out.finish(ok=False, error=f"未知 se 操作: {op}（expand/diff/subs/series/eval）")
    out.engine = "symengine"
    text = str(r)
    if out.as_json:
        return out.finish(text, note="SymEngine 字符串结果（未转回 SymPy）")
    print(f"结果: {text}")
    print("引擎: symengine（字符串结果，未转回 SymPy）")
    return 0


# ---------------------------------------------------------------- 结果输出
class Out:
    def __init__(self, cmd, as_json=False):
        self.cmd = cmd
        self.as_json = as_json
        self.t0 = time.perf_counter()
        self.engine = "sympy"

    def finish(self, result=None, ok=True, error=None, note=None, extra=None):
        ms = (time.perf_counter() - self.t0) * 1000
        text = "" if result is None else str(result)
        shown = text if len(text) <= 3000 else (
            text[:3000] + f"...(已截断，共 {len(text)} 字符；用 --json 取全文)")
        latex = ""
        if ok and text and len(text) < 4000:
            try:
                latex = sp.latex(result)
            except Exception:
                latex = ""
        total = IMPORT_MS + ms
        if self.as_json:
            payload = {
                "ok": ok, "cmd": self.cmd, "result": text, "latex": latex,
                "engine": self.engine,
                # 三段耗时：compute 是本命令的计算，import 是解释器加载 SymPy 的固定成本，
                # total 才是用户体感的端到端（仍不含解释器自身启动，约 0.5 s）
                "compute_ms": round(ms, 1),
                "import_ms": round(IMPORT_MS, 1),
                "total_ms": round(total, 1),
                "ms": round(ms, 1),          # 兼容旧字段，等价于 compute_ms
                "error": error, "note": note,
            }
            if extra:
                payload.update(extra)
            print(json.dumps(payload, ensure_ascii=False))
        elif ok:
            if note:
                print(f"注: {note}")
            print(f"结果: {shown}")
            if latex:
                print(f"LaTeX: ${latex}$")
            print(f"引擎: {self.engine} | 计算 {ms:.0f} ms | 导入 {IMPORT_MS:.0f} ms"
                  f" | 总计 {total / 1000:.2f} s")
        else:
            print(f"错误: {error}")
        return 0 if ok else 1


def _emit(out, value, engine=None):
    if engine:
        out.engine = engine
    return out.finish(value)


def _print_timing(out):
    """多行输出（contour / tensor / simp）的收尾计时行，与 Out.finish 同格式。"""
    c = (time.perf_counter() - out.t0) * 1000
    print("引擎: %s | 计算 %.0f ms | 导入 %.0f ms | 总计 %.2f s"
          % (out.engine, c, IMPORT_MS, (IMPORT_MS + c) / 1000))


# ---------------------------------------------------------------- 通用装饰
def _delegate(out, argv):
    """把命令交给内置的 math_tool 实现执行，保留其原有输出格式。"""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = _mt_main(argv)
    except SystemExit as e:
        rc = int(e.code or 0)
    text = buf.getvalue().rstrip()
    if out.as_json:
        return out.finish(text, ok=(rc == 0), error=None if rc == 0 else text,
                          extra={"delegated": True})
    print(text)
    return rc


# ================================================================ 代数
def c_simplify(out, pos, opt):
    return _emit(out, sp.simplify(_parse(pos[0])))


def c_expand(out, pos, opt):
    if ENGINE == "symengine" and HAS_SE:
        return c_se(out, ["expand", pos[0]], opt)
    return _emit(out, sp.expand(_parse(pos[0])))


def c_factor(out, pos, opt):
    expr = _parse(pos[0])
    mod = opt.get("modulus")
    r = sp.factor(expr, modulus=int(mod)) if mod else sp.factor(expr)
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
        if not (math.isfinite(na.real) and math.isfinite(nb.real)):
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
    order = opt.get("order", "lex")
    G = sp.groebner(polys, *vs, order=order)
    return _emit(out, G)


def c_roots(out, pos, opt):
    poly = _parse(pos[0])
    var = _sym(pos[1]) if len(pos) > 1 else _free_var(pos[0])
    return _emit(out, sp.roots(poly, var))


def c_nroots(out, pos, opt):
    poly = _parse(pos[0])
    n = int(opt.get("n", 15))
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
    domain = str(opt.get("domain", "upper")).lower()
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
        opt.get("domain", "complex").lower(), S.Complexes)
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
    x0 = float(opt.get("x0", 1.0))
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
    from sympy import ntheory as nt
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
    "normal": lambda a: sp.stats.Normal("X", sp.sympify(a[0]), sp.sympify(a[1])),
    "uniform": lambda a: sp.stats.Uniform("X", sp.sympify(a[0]), sp.sympify(a[1])),
    "exp": lambda a: sp.stats.Exponential("X", sp.sympify(a[0])),
    "poisson": lambda a: sp.stats.Poisson("X", sp.sympify(a[0])),
    "binomial": lambda a: sp.stats.Binomial("X", int(a[0]), sp.sympify(a[1])),
    "geom": lambda a: sp.stats.Geometric("X", sp.sympify(a[0])),
    "gamma": lambda a: sp.stats.Gamma("X", sp.sympify(a[0]), sp.sympify(a[1])),
    "chi2": lambda a: sp.stats.ChiSquared("X", sp.sympify(a[0])),
    "t": lambda a: sp.stats.StudentT("X", sp.sympify(a[0])),
    "beta": lambda a: sp.stats.Beta("X", sp.sympify(a[0]), sp.sympify(a[1])),
    "f": lambda a: sp.stats.FDistribution("X", sp.sympify(a[0]), sp.sympify(a[1])),
    "lognormal": lambda a: sp.stats.LogNormal("X", sp.sympify(a[0]), sp.sympify(a[1])),
}


def c_stats(out, pos, opt):
    from sympy.stats import density, cdf as scdf, quantile, sample
    op = pos[0].lower()
    name = pos[1].lower()
    if name not in _DISTS:
        return out.finish(ok=False, error=f"未知分布: {name}（可用: {', '.join(_DISTS)}）")
    args = [_parse(p) for p in pos[2:2 + 2]] if name in (
        "normal", "uniform", "gamma", "beta", "f", "lognormal") else [_parse(p) for p in pos[2:3]]
    if name in ("binomial",):
        args = [pos[2], _parse(pos[3])]
    X = _DISTS[name](args)
    if op == "pdf":
        x = _parse(pos[-1])
        return _emit(out, density(X)(x))
    if op == "cdf":
        return _emit(out, scdf(X)(_parse(pos[-1])))
    if op == "quantile":
        return _emit(out, quantile(X)(_parse(pos[-1])))
    if op == "sample":
        n = int(opt.get("n", 5))
        seed = int(opt.get("seed", 0))
        vals = sample(X, size=n, seed=seed)
        return _emit(out, [round(float(v), 6) for v in vals])
    return out.finish(ok=False, error=f"未知统计操作: {op}")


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


def _d_simplify(seq):
    """Clifford 收缩：k 奇 → -2·反转；k 偶 → 4·Σ(±g·g 全配对)。γ5 先推到末尾。"""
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


def _d_trace_seq(seq):
    seq, sign = _d_norm_g5(seq)
    n5 = sum(1 for x in seq if isinstance(x, _DG5))
    gs = [x for x in seq if not isinstance(x, _DG5)]
    if n5 % 2 == 1:
        if len(gs) < 4:
            return S.Zero
        if len(gs) == 4:
            return sign * (-4 * sp.I) * _DEps(*[_d_idx(g) for g in gs])
        raise NotImplementedError("tr(gamma5 × 6 个以上 gamma) 暂未实现（该项需手算或查表）")
    return sign * _d_tr_gammas(gs)


def _d_trace(expr):
    expr = sp.expand(expr)
    if isinstance(expr, sp.Add):
        return sp.expand(sum(_d_trace(t) for t in expr.args))
    ops, scal = [], S.One
    for f in (expr.args if isinstance(expr, sp.Mul) else [expr]):
        if f.is_commutative:
            scal *= f
        else:
            ops.append(f)
    return 4 * scal if not ops else scal * _d_trace_seq(ops)


def c_dirac(out, pos, opt):
    """dirac EXPR [--trace]：Clifford 代数化简（保留自由指标）或求迹。"""
    if not pos and isinstance(opt.get("trace"), str):
        pos, opt = [opt["trace"]], {**opt, "trace": True}
    if not pos:
        raise ValueError("用法: dirac EXPR [--trace]（记号: gamma^mu / gamma_mu / gamma5 / pslash）")
    text = " ".join(pos)
    do_tr = bool(opt.get("trace"))
    e = _d_simplify(_d_parse(text))
    if do_tr:
        e = _d_trace(e)
    if out.as_json:
        return out.finish(e, extra={"input": text, "trace": do_tr})
    print("输入: %s" % text)
    print("%s: %s" % ("迹" if do_tr else "化简", e))
    print("LaTeX: $%s$" % sp.latex(e))
    return 0


# ================================================================ 广义相对论：张量
# 公式（n 维；协变/逆变只按矩阵行列取值，不按符号差判号）：
#   Γ^λ_μν  = ½ g^{λσ}(∂_μ g_νσ + ∂_ν g_μσ − ∂_σ g_μν)
#   Γ_λμν   = ½(∂_μ g_νλ + ∂_ν g_μλ − ∂_λ g_μν)
#   R^ρ_σμν = ∂_μ Γ^ρ_νσ − ∂_ν Γ^ρ_μσ + Γ^ρ_μλ Γ^λ_νσ − Γ^ρ_νλ Γ^λ_μσ
#   R_σν    = R^ρ_σρν,   R = g^{σν}R_σν,   G_μν = R_μν − ½R g_μν
#   K       = R_{ρσμν}R^{ρσμν}
#
# 为什么不复用 sympy.diffgeom：实测它要求坐标符号必须与 cs.coord_functions()
# 返回的是同一个对象；传自己造的 Symbol（同名、只是假设不同）会被判为无关变量，
# 求导静默返回 0 —— 张量全零且不报错。另外 metric_to_* 的返回值在 SymPy 1.x
# 之间从 dict 改成了 NDimArray。把这两条封装进来等于把坑一起打包，故自实现。
GR_OPS = ("metric", "christoffel", "riemann", "ricci", "scalar",
          "einstein", "kretschmann", "weyl", "geodesic",
          "covdiff", "divergence", "metric-compat", "lie", "bianchi",
          "killing",
          # 2026-11-09 P2：ADM 3+1 分解 / 能量条件 / 李代数结构常数
          "adm", "energy", "structure",
          # P1：Newman–Penrose Weyl 标量
          "np")

# 需要「张量场」作为输入的 op：分量 + 每个指标的上/下都得给
GR_FIELD_OPS = ("covdiff", "divergence", "lie")


def _gr_kinds(spec):
    """'u,d' -> ['u','d']；u = 上指标，d = 下指标。顺序即分量的指标顺序。"""
    s = str(spec).replace(",", "").replace(" ", "").lower()
    if not s:
        raise ValueError('指标串为空，例如 "u,d" 表示 (1,1) 型张量')
    bad = [c for c in s if c not in ("u", "d")]
    if bad:
        raise ValueError("指标串只接受 u（上）/ d（下），收到 %r" % "".join(bad))
    return list(s)


def _gr_field(spec, rank, n):
    """把 "[[a,b],[c,d]]" 展平成 {(i,j): expr}，并校验形状与维数一致。"""
    raw = _parse(spec)
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    acc = {}

    def walk(node, path):
        if len(path) == rank:
            if isinstance(node, (list, tuple)):
                raise ValueError("张量是 %d 阶，但分量多嵌套了一层" % rank)
            acc[path] = sp.sympify(node)
            return
        if not isinstance(node, (list, tuple)):
            raise ValueError("张量是 %d 阶，第 %d 层应为列表" % (rank, len(path) + 1))
        if len(node) != n:
            raise ValueError("第 %d 层应有 %d 个分量，实际 %d 个"
                             % (len(path) + 1, n, len(node)))
        for i, ch in enumerate(node):
            walk(ch, path + (i,))

    walk(raw, ())
    return acc


def _gr_covdiff(field, kinds, Gam, X, n, simp):
    """∇_μ T^{a…}_{b…} = ∂_μ T + Σ_上 Γ^{a_k}_{μλ}T^{…λ…} − Σ_下 Γ^λ_{μ b_k}T^{…λ…}

    返回 {(导数指标, k1, k2, …): expr}：阶数 +1，**导数指标排在最前**。
    拿 g 本身（kinds="dd"）跑一遍，结果恒为零 —— 这就是 metric-compat。
    """
    rank = len(kinds)
    out = {}
    for idx, val in field.items():
        for mu in range(n):
            v = sp.diff(val, X[mu])
            for pos in range(rank):
                for lam in range(n):
                    new = list(idx)
                    new[pos] = lam
                    t = field.get(tuple(new), S.Zero)
                    if t == 0:
                        continue
                    if kinds[pos] == "u":
                        v += Gam[idx[pos]][mu][lam] * t
                    else:
                        v -= Gam[lam][mu][idx[pos]] * t
            out[(mu,) + idx] = _gr_simp(v) if simp else v
    return out


def _gr_simp(e):
    """GR 专用化简。三条路各有所长，实测数据：

    - ``cancel``：有理式通分。Schwarzschild 的 Ricci 残项 **9 ms** 归零，
      而 ``simplify`` 要 113 ms、``trigsimp`` 根本不动。
    - ``trigsimp``：三角恒等，但对 tan/cot 形式常常放弃 ——
      sin(2θ)/(2tanθ) − cos(2θ) 用 simplify 990 ms 原样返回。
    - ``trigsimp ∘ rewrite(sin)``：把 tan/cot 拆成 sin/cos 再化简，
      上例 183 ms 得到 sin²θ。

    所以按 cancel → trigsimp → trigsimp∘rewrite 顺序试，取 count_ops 最小者。
    任何一步得到精确 0 就立即返回（GR 里大量分量本该为零，这是最常见情形）。
    """
    if e.is_number and e == 0:
        return S.Zero

    best = e
    try:
        c = sp.cancel(e)
        if c == 0:
            return S.Zero
        best = c
    except Exception:
        pass

    try:
        t = sp.trigsimp(best)
        if t == 0:
            return S.Zero
        if sp.count_ops(t) < sp.count_ops(best):
            best = t
    except Exception:
        pass

    try:
        alt = sp.trigsimp(e.rewrite(sp.sin))
        if alt == 0:
            return S.Zero
        if sp.count_ops(alt) < sp.count_ops(best):
            best = alt
    except Exception:
        pass

    return best


def _gr_coords(spec):
    names = [s.strip() for s in _split(spec) if s.strip()]
    if not names:
        raise ValueError("坐标列表为空")
    return [_sym(n) for n in names]


def _gr_parse(rest, opt):
    """解析度规与坐标，返回 (g, ginv, X)。支持位置参数矩阵或 --diag 简写。"""
    if opt.get("diag") is not None:
        d = opt["diag"]
        if d is True:
            raise ValueError('--diag 需要取值，如 --diag "1,sin(theta)^2"')
        g = sp.diag(*[_parse(v) for v in _split(str(d))])
        if not rest:
            raise ValueError('用 --diag 时仍要给出坐标，如: tensor ricci '
                             '--diag "1,sin(theta)^2" "theta,phi"')
        X = _gr_coords(rest[0])
    else:
        if len(rest) < 2:
            raise ValueError('用法: tensor <op> "[[g00,g01],[g10,g11]]" "coords"\n'
                             '   或: tensor <op> --diag "g00,g11,..." "coords"')
        g = _matrix(rest[0])
        X = _gr_coords(rest[1])
    n = len(X)
    if g.rows != n or g.cols != n:
        raise ValueError("度规是 %dx%d，但给了 %d 个坐标" % (g.rows, g.cols, n))
    if sp.simplify(g - g.T) != sp.zeros(n, n):
        raise ValueError("度规必须对称（g != g^T），检查非对角元")
    g = sp.Matrix(g)
    try:
        ginv = g.inv()
    except Exception as e:
        raise ValueError("度规不可逆（%s）" % type(e).__name__)
    return g, ginv, X


def _gr_dg(g, X):
    """dg[mu][nu][sig] = ∂_sig g_{mu nu}"""
    n = len(X)
    return [[[sp.diff(g[mu, nu], X[sig]) for sig in range(n)]
             for nu in range(n)] for mu in range(n)]


def _gr_christoffel2(g, ginv, X, simp):
    n = len(X)
    dg = _gr_dg(g, X)
    G = [[[S.Zero] * n for _ in range(n)] for _ in range(n)]
    for lam in range(n):
        for mu in range(n):
            for nu in range(mu, n):
                s = S.Zero
                for sig in range(n):
                    s += ginv[lam, sig] * (dg[nu][sig][mu] + dg[mu][sig][nu]
                                           - dg[mu][nu][sig])
                v = s / 2
                G[lam][mu][nu] = G[lam][nu][mu] = (_gr_simp(v) if simp else v)
    return G


def _gr_christoffel1(g, X, simp):
    n = len(X)
    dg = _gr_dg(g, X)
    G = [[[S.Zero] * n for _ in range(n)] for _ in range(n)]
    for lam in range(n):
        for mu in range(n):
            for nu in range(mu, n):
                v = (dg[nu][lam][mu] + dg[mu][lam][nu] - dg[mu][nu][lam]) / 2
                G[lam][mu][nu] = G[lam][nu][mu] = (_gr_simp(v) if simp else v)
    return G


def _gr_riemann(G, X, simp):
    """R^ρ_σμν，利用 μ↔ν 反对称只算一半。"""
    n = len(X)
    dG = [[[[sp.diff(G[rho][mu][nu], X[sig]) for sig in range(n)]
            for nu in range(n)] for mu in range(n)] for rho in range(n)]
    R = [[[[S.Zero] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for rho in range(n):
        for sig in range(n):
            for mu in range(n):
                for nu in range(mu + 1, n):
                    t = dG[rho][nu][sig][mu] - dG[rho][mu][sig][nu]
                    for lam in range(n):
                        t += (G[rho][mu][lam] * G[lam][nu][sig]
                              - G[rho][nu][lam] * G[lam][mu][sig])
                    t = _gr_simp(t) if simp else t
                    R[rho][sig][mu][nu] = t
                    R[rho][sig][nu][mu] = -t
    return R


def _gr_ricci(R, n, simp):
    Ric = [[S.Zero] * n for _ in range(n)]
    for sig in range(n):
        for nu in range(sig, n):
            v = sum(R[rho][sig][rho][nu] for rho in range(n))
            Ric[sig][nu] = Ric[nu][sig] = (_gr_simp(v) if simp else v)
    return Ric


def _gr_scalar(Ric, ginv, n, simp):
    v = sum(ginv[i, j] * Ric[i][j] for i in range(n) for j in range(n))
    return _gr_simp(v) if simp else v


def _gr_einstein(Ric, g, Rs, n, simp):
    out = [[S.Zero] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            v = Ric[i][j] - Rs * g[i, j] / 2
            out[i][j] = _gr_simp(v) if simp else v
    return out


def _gr_lower(R, g, n):
    """R_{ρσμν} = g_{ρα} R^α_σμν"""
    out = [[[[S.Zero] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for rho in range(n):
        for sig in range(n):
            for mu in range(n):
                for nu in range(n):
                    out[rho][sig][mu][nu] = sum(
                        g[rho, a] * R[a][sig][mu][nu] for a in range(n))
    return out


def _gr_kretschmann(Rl, ginv, n, simp):
    """K = R_{ρσμν}R^{ρσμν}。

    必须升满四个指标。踩过的坑：只写 Σ R_{ρσμν}·(ginv R ginv)_{ρσ} 会得到
    R_{ρσμν}R^{ρσ}_{μν}（后两个指标没升），那不是标量，Schwarzschild 下会给出
    含 sin²θ 的怪式子而不是 48M²/r⁶。

    做法：把四指标张量展平成 n²×n² 矩阵 A_{(ρσ),(μν)} = R_{ρσμν}，
    度规提升算子 G_{(ρσ),(αβ)} = g^{ρα}g^{σβ}（即 kron(ginv, ginv)），
    则 K = Σ A_{ij}(G A G)_{ij}。
    """
    idx = [(a, b) for a in range(n) for b in range(n)]
    m = n * n
    A = sp.Matrix(m, m, lambda i, j: Rl[idx[i][0]][idx[i][1]][idx[j][0]][idx[j][1]])
    G = sp.Matrix(m, m, lambda i, j: ginv[idx[i][0], idx[j][0]] * ginv[idx[i][1], idx[j][1]])
    B = G * A * G
    total = sum(A[i, j] * B[i, j] for i in range(m) for j in range(m))
    return _gr_simp(total) if simp else total


def _gr_weyl(R, Ric, g, ginv, Rs, n, simp):
    """C^ρ_σμν（n≥3）；无迹性 C^ρ_σρν = 0 由本地自检核对。"""
    if n < 3:
        raise ValueError("Weyl 张量需要 n≥3（n=2 时公式分母 n−2 = 0）")
    Rup = [[sum(ginv[rho, a] * Ric[a][mu] for a in range(n)) for mu in range(n)]
           for rho in range(n)]

    def d(i, j):
        return S.One if i == j else S.Zero

    c1 = S.One / (n - 2)
    c2 = Rs / ((n - 1) * (n - 2))
    C = [[[[S.Zero] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for rho in range(n):
        for sig in range(n):
            for mu in range(n):
                for nu in range(n):
                    v = R[rho][sig][mu][nu]
                    v -= c1 * (d(rho, mu) * Ric[nu][sig] - d(rho, nu) * Ric[mu][sig]
                               + g[nu, sig] * Rup[rho][mu] - g[mu, sig] * Rup[rho][nu])
                    v += c2 * (d(rho, mu) * g[nu, sig] - d(rho, nu) * g[mu, sig])
                    C[rho][sig][mu][nu] = _gr_simp(v) if simp else v
    return C


def _gr_geodesic(G, X, n):
    """d²x^a/dλ² = −Γ^a_μν v^μ v^ν（v^μ = dx^μ/dλ）"""
    v = [sp.Symbol("v_" + str(x)) for x in X]
    rows = []
    for a in range(n):
        s = S.Zero
        for mu in range(n):
            for nu in range(mu, n):
                c = G[a][mu][nu]
                if c == 0:
                    continue
                s += c * (1 if mu == nu else 2) * v[mu] * v[nu]
        rows.append((X[a], sp.simplify(-s)))
    return v, rows


def _gr_flat(tensor, n, rank):
    """嵌套 list -> {(i,j,...): expr}"""
    acc = {}

    def walk(node, idx):
        if len(idx) == rank:
            acc[tuple(idx)] = node
            return
        for i in range(n):
            walk(node[i], idx + [i])

    walk(tensor, [])
    return acc


def _gr_show(out, title, comps, n, rank, show_all, X):
    ent = sorted(comps.items())
    nz = [(k, v) for k, v in ent if v != 0]
    shown = ent if show_all else nz
    head = "%s：非零 %d / 共 %d   坐标顺序 (%s)" % (
        title, len(nz), len(ent), ", ".join(str(x) for x in X))
    lines = [head]
    for k, v in shown:
        lines.append("  [%s] = %s" % (",".join(str(i) for i in k), v))
    if not nz:
        lines.append("  （全部分量为零）")
    return lines, nz


def _gr_lie(T, kinds, v, X, n, simp=True):
    """李导数 L_v T（**偏导形式**，不需要联络）。

        L_v T^{a…}_{b…} = v^c ∂_c T^{a…}_{b…}
                          − Σ_上指标 T^{…λ…} ∂_λ v^{a_k}
                          + Σ_下指标 T^{…λ…} ∂_{b_k} v^λ

    T     : {(i,j,…): expr}，指标顺序与 kinds 一致
    kinds : 'u'/'d' 列表，例如 "u,d"
    v     : **上指标**分量 [v^0, …, v^{n−1}]

    为什么值得单独实现：`L_v g_μν` 展开后恒等于 `∇_μv_ν + ∇_νv_μ`（Killing 方程左端），
    但两条路走的是完全不同的代码（一条只用偏导与度规，一条要过 Christoffel 与协变导数），
    互为交叉校验。实测 Schwarzschild 上两者逐分量相等、且 (r,0,0,0) 被判 FAIL，
    说明这个检查不是恒真。
    """
    rank = len(kinds)
    dv = [[sp.diff(v[c], X[b]) for c in range(n)] for b in range(n)]  # dv[b][c]=∂_b v^c
    out = {}
    for idx, val in T.items():
        s = sum(v[c] * sp.diff(val, X[c]) for c in range(n))
        for pos in range(rank):
            for lam in range(n):
                new = list(idx)
                new[pos] = lam
                t = T.get(tuple(new), S.Zero)
                if t == 0:
                    continue
                if kinds[pos] == "u":
                    s -= dv[lam][idx[pos]] * t      # − T^{…λ…} ∂_λ v^{a_k}
                else:
                    s += dv[idx[pos]][lam] * t      # + T^{…λ…} ∂_{b_k} v^λ
        out[idx] = _gr_simp(s) if simp else s
    return out


# ================================================================ Bianchi 恒等式校验
# 三条要验的恒等式（梁灿彬《微分几何入门与广义相对论》p94 / p96）：
#   1) 代数循环   R^ρ_[σμν] = 0        —— 只要求 Γ^λ_μν 对 μν 对称
#   2) 收缩 Bianchi ∇^a G_ab = 0        —— 第二 Bianchi + 度规相容
#   3) 微分 Bianchi ∇_[λ R_μν]σ^ρ = 0  —— 第二 Bianchi（只要求联络无挠）
#
# ⚠️ 必须诚实交代的边界（2026-11-09 实测确认）：
#   Γ 由 g 现算（Levi-Civita）时，上面三条**全都是恒等式**，数学上不可能 FAIL：
#     · 1) 只需 Γ 对 μν 对称；2) 只需无挠；3) ∇^aG_ab = −½R∇_a g^ab，而 ∇g ≡ 0。
#   所以默认模式的价值是**端到端自洽校验**（能抓 Γ/Riemann/covdiff 的指标或符号实现错误），
#   而不是"证明了这个度规满足 Bianchi"。要让它真能 FAIL，用 --conn 传入非 Levi-Civita
#   联络（Palatini / Einstein–Cartan / teleparallel 里联络带挠率，Bianchi 不再恒成立；
#   也用于校验手算或文献抄来的 Γ）。
#
# 性能策略（实测，见 references/gr_killing_bianchi.md）：
#   · Riemann 保持稀疏：dR 只对非零分量求导；
#   · ∇R 用 memo 化的 cov_R 按需组装，只碰反称化真正用到的指标组合；
#   · 零判定先走 40 位有理点数值判零，只有数值判为非零才调 _gr_simp；
#   · 三项分开计时，第 3 项超预算就降级成 1)+2) 并如实打印。

import itertools
from sympy.core.function import AppliedUndef

_VALS = [
    sp.Rational(3, 2), sp.Rational(7, 3), sp.Rational(5, 4), sp.Rational(11, 6),
    sp.Rational(13, 5), sp.Rational(2, 7), sp.Rational(9, 8), sp.Rational(17, 10),
    sp.Rational(19, 7), sp.Rational(23, 11), sp.Rational(4, 3), sp.Rational(29, 12),
    sp.Rational(31, 9), sp.Rational(37, 13), sp.Rational(41, 15), sp.Rational(43, 17),
]


def _probe_point(atoms, seed):
    """给每个原子取一个固定的千位精度有理数（同一 seed 下可复现）。"""
    out = {}
    for i, a in enumerate(atoms):
        out[a] = _VALS[(i + 5 * seed) % len(_VALS)]
    return out


def _num_zero(expr, seeds=(0, 1), tol=1e-20):
    """把自由符号 / 未定义函数 / 未定义函数的导数各自当成独立变量代入有理数，
    用 40 位精度求值判零。返回 True / False / None（判不了，比如代入后出极点）。

    为什么可以各自当独立变量：这些恒等式必须对**任意**度规函数成立，
    所以把 a(t)、a'(t)、a''(t) 当成互相独立的量去取值是合法且更强的检验。
    """
    if expr == 0:
        return True
    if expr.is_number:
        try:
            return abs(complex(expr.evalf(40))) < tol
        except Exception:
            return None
    free = sorted(expr.free_symbols, key=str)
    derivs = sorted(expr.atoms(sp.Derivative), key=str)
    appld = sorted(expr.atoms(AppliedUndef), key=str)
    for sd in seeds:
        sub = {}
        sub.update(_probe_point(free, sd))
        # 导数必须先换：否则 a(t) 先被换成数，Derivative(a(t), t) 会退化成 0
        sub.update(_probe_point(derivs, sd + 3))
        sub.update(_probe_point(appld, sd + 7))
        try:
            v = expr.subs(sub, simultaneous=True)
            if v.has(sp.Float):
                v = sp.nsimplify(v)
            if v in (sp.zoo, sp.nan) or v.has(sp.zoo, sp.nan):
                return None
            c = complex(v.evalf(40))
        except Exception:
            return None
        if abs(c) > tol:
            return False
    return True


def _is_zero(expr, simp=True, confirm_ops=500):
    """零判定：数值判零为主，表达式不大时再用 _gr_simp 复核成精确 0。"""
    if expr == 0:
        return True, S.Zero
    z = _num_zero(expr)
    if z is False:
        return False, None
    if z is True:
        if simp and sp.count_ops(expr) <= confirm_ops:
            try:
                s = _gr_simp(expr)
                if s == 0:
                    return True, S.Zero
            except Exception:
                pass
        return True, S.Zero
    # 数值判不了：退回符号化简
    s = _gr_simp(expr) if simp else expr
    return s == 0, s


def _residual_str(e, limit=240):
    if e == 0:
        return "0"
    t = str(e).replace("**", "^")
    return t if len(t) <= limit else t[:limit] + " …"


# ------------------------------------------------------------------ 三项检查
def _check_cyclic(R, n, simp):
    """R^ρ_[σμν] = 0。n<3 时无独立分量（全由 μ↔ν 反对称自动满足）。"""
    n_checked, worst, worst_key = 0, S.Zero, None
    for rho in range(n):
        for s, m, v in itertools.combinations(range(n), 3):
            n_checked += 1
            t = R[rho][s][m][v] + R[rho][m][v][s] + R[rho][v][s][m]
            ok, _ = _is_zero(t, simp)
            if not ok:
                t = _gr_simp(t) if simp else t
                if sp.count_ops(t) > sp.count_ops(worst):
                    worst, worst_key = t, (rho, s, m, v)
    note = "n<3，无独立分量（自动满足）" if n_checked == 0 else ""
    return {
        "name": "代数循环 R^ρ_[σμν] = 0",
        "pass": worst == 0,
        "n_checked": n_checked,
        "max_residual": worst,
        "worst": worst_key,
        "note": note,
    }


def _check_contracted(g, ginv, G, X, n, simp, R):
    """∇^a G_ab = 0。

    前提是 Γ 必须是 g 的 Levi-Civita 联络。可以精确推出
        ∇^a G_ab = −½ R ∇_a g^ab
    所以只要 ∇g ≠ 0（联络与度规不相容），哪怕 R = 0 侥幸归零，这个前提也已经
    不成立。这里把前提和结论一起验：∇_α g_μν = 0 且 ∇^a G_ab = 0。

    R 由调用方传入，避免在这里重算一遍 Riemann（Schwarzschild 上这一项就值 1.2 s）。
    """
    Ric = _gr_ricci(R, n, simp)
    Rs = _gr_scalar(Ric, ginv, n, simp)
    E = _gr_einstein(Ric, g, Rs, n, simp)
    Gup = {(a, b): sum(ginv[a, c] * E[c][b] for c in range(n))
           for a in range(n) for b in range(n)}

    # 前提：度规相容性
    gg = {(i, j): g[i, j] for i in range(n) for j in range(n)}
    Dg = _gr_covdiff(gg, ["d", "d"], G, X, n, False)
    compat_bad = []
    for k, v in Dg.items():
        ok, _ = _is_zero(v, simp, confirm_ops=200)
        if not ok:
            compat_bad.append((k, _gr_simp(v) if simp else v))

    D = _gr_covdiff(Gup, ["u", "d"], G, X, n, False)
    n_checked, worst, worst_key = 0, S.Zero, None
    for b in range(n):
        n_checked += 1
        t = sum(D[(mu, mu, b)] for mu in range(n))
        ok, _ = _is_zero(t, simp)
        if not ok:
            t = _gr_simp(t) if simp else t
            if sp.count_ops(t) > sp.count_ops(worst):
                worst, worst_key = t, (b,)

    if compat_bad and worst == 0:
        # ∇g≠0 但残差恰好为零（R=0 时会发生）——前提已破，仍判 FAIL 并说明
        worst = compat_bad[0][1]
        worst_key = compat_bad[0][0]
        note = ("前提 ∇_α g_μν = 0 不成立（%d 个分量非零），"
                "收缩 Bianchi 的前提已破；残差 = −½R∇_a g^ab 刚好因 R=0 归零"
                % len(compat_bad))
    elif compat_bad:
        note = "前提 ∇_α g_μν = 0 不成立（%d 个分量非零）" % len(compat_bad)
    else:
        note = "前提 ∇_α g_μν = 0 成立（Levi-Civita 联络）"
    return {
        "name": "收缩 Bianchi ∇^a G_ab = 0",
        "pass": worst == 0,
        "n_checked": n_checked,
        "max_residual": worst,
        "worst": worst_key,
        "note": note,
    }


def _check_differential(R, G, X, n, simp, deadline, t0):
    """∇_[λ R_μν]σ^ρ = 0，即 ∇_λR^ρ_σμν + ∇_μR^ρ_σνλ + ∇_νR^ρ_σλμ = 0。

    ∇R 用 memo 化的 cov_R 按需算：只对 Riemann 的非零分量求导，只在反称化真正
    用到的 (λ,ρ,σ,μ,ν) 上组装。返回 (check_dict, degraded)。
    """
    nzR = {(a, b, c, d): R[a][b][c][d]
           for a in range(n) for b in range(n) for c in range(n) for d in range(n)
           if R[a][b][c][d] != 0}
    dR = {}
    for idx, val in nzR.items():
        for lam in range(n):
            dR[(lam,) + idx] = sp.diff(val, X[lam])

    memo = {}

    def cov_R(lam, rho, sig, mu, nu):
        """∇_λ R^ρ_σμν = ∂_λR + Γ^ρ_λa R^a − Γ^a_λσ R^ρ_a − Γ^a_λμ R^ρ_a − Γ^a_λν R^ρ_a"""
        key = (lam, rho, sig, mu, nu)
        hit = memo.get(key)
        if hit is not None:
            return hit
        # 注意：∂_λR = 0 并不代表 ∇_λR = 0，Γ 项必须无条件加上。
        # （早期版本在这里写了 if v != 0: 的短路，Schwarzschild 上直接漏算，
        #  残差冒出 -3*M*sin²θ/r² —— 这就是「优化引入的假 FAIL」。）
        v = dR.get(key, S.Zero)
        for a in range(n):
            v += G[rho][lam][a] * R[a][sig][mu][nu]
            v -= G[a][lam][sig] * R[rho][a][mu][nu]
            v -= G[a][lam][mu] * R[rho][sig][a][nu]
            v -= G[a][lam][nu] * R[rho][sig][mu][a]
        memo[key] = v
        return v

    n_checked, worst, worst_key = 0, S.Zero, None
    degraded = False
    for rho in range(n):
        for sig in range(n):
            for l, m, nu in itertools.combinations(range(n), 3):
                try:
                    t = (cov_R(l, rho, sig, m, nu)
                         + cov_R(m, rho, sig, nu, l)
                         + cov_R(nu, rho, sig, l, m))
                except Exception:
                    continue
                n_checked += 1
                ok, _ = _is_zero(t, simp, confirm_ops=1200)
                if not ok:
                    t = _gr_simp(t) if simp else t
                    if sp.count_ops(t) > sp.count_ops(worst):
                        worst, worst_key = t, (rho, sig, l, m, nu)
                if deadline is not None and (n_checked & 7) == 0 \
                        and time.perf_counter() - t0 > deadline:
                    degraded = True
                    break
            if degraded:
                break
        if degraded:
            break

    if degraded:
        note = "超出 %g s 预算，只验了 %d 组" % (deadline, n_checked)
    elif n_checked == 0:
        note = "n<3，无独立分量（自动满足）"
    else:
        note = ""
    return {
        "name": "微分 Bianchi ∇_[λ R_μν]σ^ρ = 0",
        "pass": worst == 0,
        "n_checked": n_checked,
        "max_residual": worst,
        "worst": worst_key,
        "note": note,
    }, degraded


# ------------------------------------------------------------------ 主入口
def _gr_bianchi(g, ginv, G, X, quick=False, deep=False, simp=True, deadline=None):
    """三类 Bianchi 恒等式校验。

    参数
      g, ginv  : 度规与其逆（sympy Matrix）
      G        : _gr_christoffel2 给出的 Γ[λ][μ][ν]
      X        : 坐标列表
      quick    : 只验 1) 代数循环 + 2) 收缩
      deep     : 强制跑 3) 微分（忽略 deadline）
      simp     : 是否允许符号化简（False 则纯数值判零，更快）
      deadline : 默认 30 s；仅约束第 3 项

    返回 {"checks": [...], "degraded": bool, "seconds": float, "ok": bool, "n": int}
    """
    t0 = time.perf_counter()
    n = len(X)
    budget = deadline if deadline is not None else (None if deep else 30.0)

    checks = []
    R = _gr_riemann(G, X, simp)

    c1 = _check_cyclic(R, n, simp)
    checks.append(c1)

    c2 = _check_contracted(g, ginv, G, X, n, simp, R)
    checks.append(c2)

    degraded = False
    if not quick:
        c3, degraded = _check_differential(R, G, X, n, simp, budget, t0)
        if not degraded:
            checks.append(c3)

    return {
        "checks": checks,
        "degraded": degraded,
        "budget": budget,
        "seconds": time.perf_counter() - t0,
        "n": n,
        "R": _gr_scalar(_gr_ricci(R, n, simp), ginv, n, simp),
        "ok": all(c["pass"] for c in checks),
        "skipped": [] if not degraded else [c3["name"]],
        "summary": " / ".join("%s:%s" % ("PASS" if c["pass"] else "FAIL", c["name"].split()[0])
                              for c in checks),
    }


def _gr_bianchi_lines(res, n, X):
    """把结果排成与 metric-compat 一致的文本：先列每项，再逐行对账，最后总计。"""
    lines = ["Bianchi 恒等式校验（n=%d，坐标顺序 (%s)）"
             % (n, ", ".join(str(x) for x in X))]
    for i, c in enumerate(res["checks"], 1):
        lines.append("  %d) %s：checked=%d，max|res|=%s"
                     % (i, c["name"], c["n_checked"], _residual_str(c["max_residual"])))
        if c["note"]:
            lines.append("     · %s" % c["note"])
        if not c["pass"] and c["worst"] is not None:
            lines.append("     · 最大残差在 [%s]"
                         % ",".join(str(k) for k in c["worst"]))
    if res["degraded"]:
        lines.append("  注意: 微分 Bianchi（第 3 项）超出 %g s 预算，已降级为 1)+2)；"
                     "要跑完请加 --deep" % (res["budget"] or 0))
    for c in res["checks"]:
        lines.append("对账 %s → %s" % (c["name"], "PASS" if c["pass"] else "FAIL"))
    npass = sum(1 for c in res["checks"] if c["pass"])
    tail = "（耗时 %.2f s）" % res["seconds"]
    if res["degraded"]:
        tail = "，另 1 项（微分 Bianchi）因超预算跳过" + tail
    lines.append("总计 %d 项检查，PASS %d / FAIL %d%s"
                 % (len(res["checks"]), npass, len(res["checks"]) - npass, tail))
    return lines


# ------------------------------------------------------------------ c_tensor 分支


# ================================================================ Killing 场
# 判定：--field "1,0,0,0"  → 逐分量核 ∇_μξ_ν + ∇_νξ_μ = 0
# 求解：不给 --field       → 多项式/三角函数拟设 + 有理点取样求零空间 + 精确回代
#
# ⚠️ 求解模式是**拟设**，不是一般度规的通解：只覆盖「坐标多项式（次数 ≤ --degree）」
#    与「度规里出现的 sin/cos 的单项式组合」。拿不到就如实说拿不到，不补不猜。
#    每个解都会用判定逻辑**精确回代**一遍（残差恒为 0 才算数），所以不会有伪解，
#    但可能有漏解 —— 这点必须对用户讲清楚（输出里有专门一行说明）。
#    维数上限 n(n+1)/2（书 p1168 定理 J-1）只作报警用：超了说明算错，不是度规太对称。

def _gr_killing(g, ginv, G, X, field=None, degree=2, simp=True):
    """Killing 场：判定（给 ξ^μ）或求解（字典拟设 + 线性代数 + 精确回代）。

    判定模式（field 非空）
        把 ξ^μ 降指标成 ξ_μ，算 K_μν = ∇_μξ_ν + ∇_νξ_μ，逐分量 _gr_simp 判精确 0。

    求解模式
        ξ^μ = Σ_k c_k b_k(X)（b_k 取自「字典」），K_μν 对 c **线性**，于是 K=0 是齐次
        线性方程组。零空间维数就是 Killing 场维数：

        1. 取若干**真实点**，把 K_μν 在点上求值 → 每点给 n(n+1)/2 行方程；
        2. 方程在取样点上是**有理数**，故系数矩阵元素全为 sp.Rational：逐行清分母成整数行
           （行缩放不改变零空间），再交给 SymPy 的 Matrix.nullspace() 做**精确 RREF**。
           RREF 给出规范形基（主元列取 1、其余主元列为 0），所以「解本身就是标准基向量」
           的情形直接得到 0/±1 系数，不会出现浮点 SVD 里那种天文数字的混合基；
        3. 零空间向量逐分量清分母（lcm）再除 content（gcd），保持整数且互素；
           然后**精确回代**重算 K_μν，逐分量 _gr_simp 判 0。只有恒零的才算数 ——
           绝不把线性代数结果当结论（这是「无伪解」的唯一保证）；
        4. 维数 = 精确复核通过的解个数；> n(n+1)/2 就是算错了（报警 + 截断）。

    ★ 取样为什么合法（全篇最关键）
      - 真解的残差**恒等于零**，所以在任何真实点上也必然为零 → 取样不会漏解。
      - 因此取样必须是「真实点」的合法求值：sin/cos 取勾股有理值
        sinx = 2t/(1+t²)、cosx = (1−t²)/(1+t²)（= x 取 2·arctan t 这个真实角度），
        **三角与裸坐标绝不各自独立乱取**。
        踩过的坑：把 sinθ 和 tanθ 各自独立随机，连 Schwarzschild 的 ∂_t 都会被判掉 ——
        因为 sin²θ/tanθ 只在真实值上等于 sinθcosθ。
      - 三角坐标不能同时以「裸坐标」形式出现（否则一致性断了）：代码显式检查，
        不满足就跳过该档字典并写进 note，而不是硬算出个假维数。
      - 度规里的自由参数（M、L）和未定函数（FRW 的 a(t)、a'(t)）随机取有理数：
        真解对这些量恒成立，特化只可能**放松**约束 → 最多放进伪解，伪解由第 3 步剔除。

    拟设的局限（写进 note，不装懂）
        只能给出「字典张成的有限维子空间里的解」。拿不到最大对称维数，只说明**该字典**
        没覆盖那些生成元（含 √、cot θ、sinh、e^{±t} 等），不能反推度规不对称。
    """
    n = len(X)
    maxdim = n * (n + 1) // 2
    t_start = time.perf_counter()
    BUDGET = 420                     # 未知数上限（精确 RREF 的规模预算）

    def _lower(up):
        return [sum(g[mu, nu] * up[nu] for nu in range(n)) for mu in range(n)]

    def _raise(low):
        return [sum(ginv[mu, nu] * low[nu] for nu in range(n)) for mu in range(n)]

    def _residual(xi_low, do_simp):
        f = {(i,): xi_low[i] for i in range(n)}
        D = _gr_covdiff(f, ["d"], G, X, n, do_simp)
        out = {}
        for mu in range(n):
            for nu in range(mu, n):
                v = D[(mu, nu)] + D[(nu, mu)]
                out[(mu, nu)] = (_gr_simp(v) if do_simp else v)
        return out

    def _check(xi_low):
        R = _residual([_gr_simp(e) for e in xi_low], True)
        return {k: v for k, v in R.items() if v != 0}, R

    # ---------------------------------------------------------------- 判定模式
    if field is not None:
        up = ([_parse(t) for t in _split(field)] if isinstance(field, str)
              else [sp.sympify(t) for t in field])
        if len(up) != n:
            raise ValueError("--field 需要 %d 个上指标分量 ξ^μ（逗号分隔），收到 %d 个"
                             % (n, len(up)))
        low = [_gr_simp(e) for e in _lower(up)]
        bad, R = _check(low)
        ok = not bad
        note = ("ξ^μ = (%s) 满足 ∇_μξ_ν + ∇_νξ_μ = 0" % ", ".join(str(e) for e in up)
                if ok else "ξ^μ = (%s) 不满足 Killing 方程：%d/%d 个独立分量非零"
                % (", ".join(str(e) for e in up), len(bad), len(R)))
        return {"mode": "check", "pass": ok, "dim": None, "maxdim": maxdim,
                "warn": False, "residuals": R,
                "solutions": [{"up": up, "low": low}], "note": note,
                "stages": [], "ms": (time.perf_counter() - t_start) * 1000}

    # ---------------------------------------------------------------- 求解模式
    # 度规含**未定义函数**（FRW 的 a(t) 是典型）时，多项式拟设与 a(t) 的函数依赖不闭合：
    # 取样时要把 a(t)、a'(t) 当独立原子，零空间解的个数会随取样点漂移。实测 FRW k=0
    # 在 --degree 1/2 下都超过 3 分钟无结果（比静默卡住更糟的是用户以为它在算）。
    # 与其挂死，不如立刻说清并给出可走的路。判定模式不受影响（它不需要拟设）。
    _undef = set()
    for _i in range(n):
        for _j in range(n):
            _undef |= g[_i, _j].atoms(AppliedUndef)
    if _undef:
        raise ValueError(
            "求解模式不支持度规含未定义函数（%s）：拟设基与函数的依赖关系不闭合，"
            "实测会长时间无结果。可走的路：① 用判定模式 tensor killing --field \"...\" "
            "核对你已知的 ξ；② 把函数取成具体形式（如 a(t)=t^(2/3)）再试。"
            % ", ".join(sorted(str(u) for u in _undef)))

    def _trignorm(e):
        """tan/cot/sec/csc 全换成 sin/cos 再通分 —— 之后只剩 sin(x)、cos(x) 和裸坐标，
        取样的一致性才有保证（否则 sin²θ/tanθ 这种混合形式必被误判）。"""
        try:
            return sp.cancel(sp.expand(e.rewrite(sp.sin)))
        except Exception:
            return e

    g2 = [[_trignorm(g[i, j]) for j in range(n)] for i in range(n)]
    G2 = [[[_trignorm(G[lam][mu][nu]) for nu in range(n)]
           for mu in range(n)] for lam in range(n)]
    dg2 = [[[_trignorm(sp.diff(g2[i][j], X[sig])) for j in range(n)]
            for i in range(n)] for sig in range(n)]

    # 取样求值专用的「单角化」副本：cot θ 经 rewrite(sin) 变成 sin(2θ)/(2sin²θ)，
    # 倍角不在勾股替换表里 → 会被当成独立常数，与 sin/cos 的取值自相矛盾（实测会把
    # ∂_φ 判掉）。只在这里展开，_dictionary/_has_bare 仍看原式，字典选择行为不变。
    _c = sp.expand_trig
    g2x = [[_c(g2[i][j]) for j in range(n)] for i in range(n)]
    G2x = [[[_c(G2[l][mm][nu]) for nu in range(n)]
           for mm in range(n)] for l in range(n)]
    dg2x = [[[_c(dg2[sig][i][j]) for j in range(n)]
             for i in range(n)] for sig in range(n)]

    def _has_bare(e, x):
        """e 里是否还有「裸」坐标 x（不算 sin(x)/cos(x) 里的那个 x）。"""
        return e.subs({sp.sin(x): sp.Symbol("_S_"), sp.cos(x): sp.Symbol("_C_")}).has(x)

    def _has_trig(e, x):
        return e.has(sp.sin(x)) or e.has(sp.cos(x))

    def _total_degree(atoms, deg):
        """总次数 ≤ deg 的单项式。"""
        out = []

        def rec(i, left, acc):
            if i == len(atoms):
                out.append(acc)
                return
            for k in range(left + 1):
                rec(i + 1, left - k, acc * atoms[i] ** k)

        rec(0, deg, S.One)
        return out

    def _fourier(atoms, deg):
        """两个三角原子 sin/cos 的乘积里，总次数 ≤ deg 的那批（= 角度方向的低阶谐波）。"""
        out = []
        for a in range(deg + 1):
            for b in range(deg + 1 - a):
                out.append(atoms[0] ** a * atoms[1] ** b)
        return out

    def _dictionary():
        """按坐标类型自动选字典，返回 (每坐标的候选函数列表, 是否合法, 说明)。

        规则：三角坐标 → sin/cos 的 ≤degree 次谐波；第一个循环坐标（一般是时间）→ 只要常数；
        其余循环坐标（角度）→ {1, sin, cos}；剩下的（类径向）→ x^{-1..degree}。
        """
        opts, why = [], []
        for i, x in enumerate(X):
            trig = any(_has_trig(G2[l][mm][nu], x)
                       for l in range(n) for mm in range(n) for nu in range(n))
            if trig:
                if any(_has_bare(G2[l][mm][nu], x)
                       for l in range(n) for mm in range(n) for nu in range(n)):
                    return None, False, ("坐标 %s 同时以 sin/cos 与裸坐标形式出现，"
                                         "三角字典的取样一致性无法保证" % x)
                opts.append(_fourier([sp.sin(x), sp.cos(x)], degree))
                why.append("%s→sin/cos ≤%d 次" % (x, degree))
            elif all(sp.diff(g2[a][b], x) == 0 for a in range(n) for b in range(n)):
                if i == 0:
                    opts.append([S.One])
                    why.append("%s→{1}" % x)
                else:
                    opts.append([S.One, sp.sin(x), sp.cos(x)])
                    why.append("%s→{1,sin,cos}" % x)
            else:
                opts.append([x ** k for k in range(-1, degree + 1)])
                why.append("%s→x^{−1..%d}" % (x, degree))
        return opts, True, "，".join(why)

    class _Basis(object):
        """字典基：各坐标候选函数的所有乘积（每个乘积唯一，不会重复入基）。"""
        def __init__(self, opts):
            self.opts = opts
            self.exprs = [sp.expand(sp.prod(p)) for p in itertools.product(*opts)]
            self.trig_coords = [x for i, x in enumerate(X)
                                if any(e.has(sp.sin(x)) or e.has(sp.cos(x)) for e in self.exprs)]

    def _solve_cfg(basis, kind, label, rng):
        K = len(basis.exprs)
        N = n * K
        neq = n * (n + 1) // 2

        db = [[sp.diff(b, x) for b in basis.exprs] for x in X]
        # 三角坐标：基里含 sin/cos 的（字典档），或度规本身含 sin/cos 的（多项式档）。
        # 二者都要按勾股值取样，否则 g 与 ∂g 在取样点上不再满足链式法则
        # （sin²θ 与 2sinθcosθ 一旦各自取随机数，∂_φ 这种真解都会被判掉）。
        tcs = set(basis.trig_coords)
        tcs |= {x for x in X
                if any(_has_trig(G2[l][mm][nu], x)
                       for l in range(n) for mm in range(n) for nu in range(n))}

        # 收集所有需要数值化的自由符号（参数 M/L、未定函数 a(t) 及其导数）
        extra_syms = set()
        pool = list(basis.exprs) + [e for row in db for e in row]
        pool += [g2[i][j] for i in range(n) for j in range(n)]
        pool += [dg2[s][i][j] for s in range(n) for i in range(n) for j in range(n)]
        pool += [G2[l][mm][nu] for l in range(n) for mm in range(n) for nu in range(n)]
        for e in pool:
            for s in e.free_symbols:
                if s not in X:
                    extra_syms.add(s)

        _proxy_cache = {}

        def _ratize(e):
            """兜底：把取样点处残留的**非有理数值**（如 √2、π、复合角度的 sin）换成分母有界的
            有理代理，让系数矩阵严格落在 QQ 上（旧实现靠 float() 吞掉它们）。

            真解的残差恒等于 0，换任何赋值仍是 0 → 代理只可能**放松**约束，
            最多放进伪解，而那些伪解由精确回代剔除。正常路径不走这里：
            三角坐标已按勾股值取样，g/∂g 在真实角度上是一致的。
            """
            if e.is_Rational is True:
                return e
            if e.is_number is not True:
                return e if not e.args else e.func(*[_ratize(a) for a in e.args])

            def _proxy(v):
                p = _proxy_cache.get(v)
                if p is None:
                    p = sp.Rational(rng.randint(1, 97), rng.randint(1, 29))
                    _proxy_cache[v] = p
                return p

            if not e.args:
                return _proxy(e)
            v = e.func(*[_ratize(a) for a in e.args])
            return v if v.is_Rational is True else _proxy(v)

        # 三角坐标里「裸坐标」还会出现的（多项式档的 x^k、或度规里混着裸 x）：
        # 勾股参数 t 只是角的 tan(x/2)，不是角本身，只能另外给一个有理值。
        # 它不进 g/∂g，所以 ∂_φ 这类只含 g、∂g 的行不受影响。
        bare_tcs = {x for x in tcs
                    if any(_has_bare(b, x) for b in basis.exprs)
                    or any(_has_bare(g2[i][j], x) for i in range(n) for j in range(n))}

        P = max(3, int(1.4 * N / neq) + 3)
        rows = []
        for _ in range(P):
            sub_trig, sub_bare = {}, {s: sp.Rational(rng.randint(1, 19), rng.randint(1, 9))
                                      for s in extra_syms}
            for x in X:
                t = sp.Rational(rng.randint(2, 37), rng.randint(1, 11))
                if x in tcs:                       # 勾股值：sinx=2t/(1+t²), cosx=(1−t²)/(1+t²)
                    sub_trig[sp.sin(x)] = 2 * t / (1 + t ** 2)
                    sub_trig[sp.cos(x)] = (1 - t ** 2) / (1 + t ** 2)
                    if x in bare_tcs:
                        sub_bare[x] = t
                else:
                    sub_bare[x] = t

            def _val(e, _st=sub_trig, _sb=sub_bare):
                # 两趟替换：先 sin/cos（勾股），再剩下的裸坐标 —— 同一 dict 里同时放
                # sin(x) 和 x，subs 会先把 sin(x) 变成 sin(t)，勾股值就失效了。
                # 度规/联络那边已经用 g2x/G2x/dg2x 做过单角化。
                if _st:
                    e = e.subs(_st)
                if _sb:
                    e = e.subs(_sb)
                return _ratize(e)

            bv = [_val(b) for b in basis.exprs]
            dbv = [[_val(db[mu][k]) for k in range(K)] for mu in range(n)]
            gv = [[_val(g2x[i][j]) for j in range(n)] for i in range(n)]
            dgv = [[[_val(dg2x[sig][i][j]) for j in range(n)]
                    for i in range(n)] for sig in range(n)]
            Gv = [[[_val(G2x[l][mm][nu]) for nu in range(n)]
                   for mm in range(n)] for l in range(n)]
            for mu in range(n):
                for nu in range(mu, n):
                    row = [sp.S.Zero] * N
                    for nu0 in range(n):
                        for kb in range(K):
                            b = bv[kb]
                            if kind == "low":
                                c_nu = 1 if nu == nu0 else 0
                                c_mu = 1 if mu == nu0 else 0
                                dc_nu = dc_mu = 0
                                c0 = 1
                            else:
                                c_nu, c_mu = gv[nu][nu0], gv[mu][nu0]
                                dc_nu = dgv[mu][nu][nu0]     # ∂_μ g_{ν ν0}
                                dc_mu = dgv[nu][mu][nu0]     # ∂_ν g_{μ ν0}
                                c0 = gv[nu0][nu0]
                            row[nu0 * K + kb] = (dc_nu * b + c_nu * dbv[mu][kb]
                                                 + dc_mu * b + c_mu * dbv[nu][kb]
                                                 - 2 * Gv[nu0][mu][nu] * c0 * b)
                    rows.append(row)

        if not rows:
            return None

        def _int_row(vals):
            """精确有理行 → 互素整数行。行缩放不改变零空间，但让 RREF 走整数运算。"""
            fr, den = [], 1
            for e in vals:
                c = sp.Rational(e)
                fr.append(c)
                if c.q != 1:
                    den = den * c.q // _gcd(den, c.q)
            out = [int(c * den) for c in fr]
            g0 = 0
            for v in out:
                g0 = _gcd(g0, abs(v))
            if g0 > 1:
                out = [v // g0 for v in out]
            return out

        # 精确零空间：SymPy 走 RREF，主元列取 1、其余主元列为 0 → 规范形基。
        # 解本身就是标准基向量时直接得到 0/±1，不会出现浮点 SVD 那种混合基。
        A = sp.Matrix([_int_row(row) for row in rows])
        t_rref = time.perf_counter()
        null = A.nullspace()
        rref_ms = (time.perf_counter() - t_rref) * 1000
        nullity = len(null)
        rank = N - nullity                          # 秩-零化度定理（精确）

        sols, seen, dead = [], set(), 0
        for vec in null:
            coefs = [sp.Rational(v) for v in vec]
            den = 1
            for c in coefs:
                den = den * c.q // _gcd(den, c.q)
            ints = [int(c * den) for c in coefs]
            g0 = 0
            for v in ints:
                g0 = _gcd(g0, abs(v))
            if g0 == 0:
                continue
            ints = [v // g0 for v in ints]
            key = tuple(ints)
            if key in seen:
                continue
            seen.add(key)
            cs = [sp.Integer(v) for v in ints]
            comp = [sp.expand(sum(cs[nu * K + k] * basis.exprs[k] for k in range(K)))
                    for nu in range(n)]
            if kind == "low":
                xi_low = [_gr_simp(e) for e in comp]
                up = _raise(xi_low)
            else:
                up = [_gr_simp(e) for e in comp]
                xi_low = [_gr_simp(e) for e in _lower(up)]
            bad, _ = _check(xi_low)
            if bad:
                dead += 1
                continue
            sols.append({"up": [_gr_simp(e) for e in up], "low": xi_low})
        return {"label": label, "kind": kind, "n_basis": K, "unknowns": N,
                "eqs": neq, "points": P, "rows": len(rows), "rank": rank,
                "nullity": nullity, "rref_ms": rref_ms, "sols": sols,
                "verified": len(sols), "rejected": dead, "skipped": False}

    plan = [("poly/上指标 总次数≤%d" % degree, ("total", list(X), degree), "up", [])]
    opts, okd, why = _dictionary()
    if okd:
        b = _Basis(opts)
        plan.append(("字典/下指标（%s）" % why, ("given", b), "low", b.trig_coords))

    stages, best = [], []
    rng = random.Random(20261109)
    for label, spec, kind, _tcs in plan:
        if spec[0] == "total":
            basis = _Basis([_total_degree(spec[1], spec[2])])
        else:
            basis = spec[1]
        if n * len(basis.exprs) > BUDGET:
            stages.append({"label": label, "skipped": True, "n_basis": len(basis.exprs),
                           "unknowns": n * len(basis.exprs)})
            continue
        st = _solve_cfg(basis, kind, label, rng)
        if st is None:
            stages.append({"label": label, "skipped": True, "n_basis": len(basis.exprs),
                           "unknowns": n * len(basis.exprs)})
            continue
        stages.append(st)
        if len(st["sols"]) > len(best):
            best = st["sols"]
        if len(best) >= maxdim:
            break

    dim = len(best)
    warn = dim > maxdim
    bits = ["求解模式：%d 维 Killing 场（上限 n(n+1)/2 = %d）" % (min(dim, maxdim), maxdim)]
    for st in stages:
        if st.get("skipped"):
            bits.append("%s：基 %d 个（未知 %d）→ 超出规模预算 %d，跳过"
                        % (st["label"], st["n_basis"], st["unknowns"], BUDGET))
        else:
            bits.append("%s：未知 %d / 方程 %d / 取样 %d 点（%d 行）→ 精确秩 %d，"
                        "零空间 %d（RREF %.0f ms），精确复核通过 %d%s"
                        % (st["label"], st["unknowns"], st["eqs"], st["points"],
                           st["rows"], st["rank"], st["nullity"], st["rref_ms"],
                           st["verified"],
                           ("（剔除 %d 个伪解）" % st["rejected"]) if st["rejected"] else ""))
    if warn:
        bits.append("⚠ 维数超过 n(n+1)/2，结果不可信，已按上限截断上报")
    elif dim < maxdim:
        bits.append("未达最大对称维数：这只是字典张成的有限维子空间里的解，"
                    "非多项式生成元（√、cot θ、sinh 等）不在基内，不能据此断言度规不对称")
    if dim == 0:
        bits.append("该字典下未找到非零 Killing 场（度规仍可能有基外的 Killing 场）")

    return {"mode": "solve", "pass": dim > 0 and not warn,
            "dim": (maxdim if warn else dim), "maxdim": maxdim, "warn": warn,
            "residuals": {}, "solutions": best,
            "stages": [{k: v for k, v in st.items() if k != "sols"} for st in stages],
            "note": "；".join(bits), "ms": (time.perf_counter() - t_start) * 1000}


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return abs(a)


# ============================================================ c_tensor 分支（可粘贴）
def _gr_killing_branch(out, g, ginv, G, X, opt, n, simp):
    """对应 c_tensor 里的 `if op == "killing":` 分支体。"""
    fs = opt.get("field")
    if fs is True:
        raise ValueError('--field 需要取值，如 --field "1,0,0,0"（ξ^μ 上指标分量）')
    deg = opt.get("degree", 2)
    if deg is True:
        deg = 2
    try:
        deg = int(deg)
    except (TypeError, ValueError):
        raise ValueError("--degree 需要整数，收到 %r" % (deg,))
    if deg < 0 or deg > 4:
        raise ValueError("--degree 取 0..4（再高拟设会爆炸，收益极小）")

    K = _gr_killing(g, ginv, G, X, field=fs if isinstance(fs, str) else None,
                    degree=deg, simp=simp)

    if K["mode"] == "check":
        bad = {k: v for k, v in K["residuals"].items() if v != 0}
        lines = ["Killing 方程 ∇_μξ_ν + ∇_νξ_μ = 0（ξ^μ = (%s)，%d 个独立分量）"
                 % ("、".join(str(e) for e in K["solutions"][0]["up"]),
                    len(K["residuals"]))]
        if bad:
            for k, v in sorted(bad.items()):
                lines.append("  [%s] = %s" % (",".join(str(i) for i in k), v))
        else:
            lines.append("  （全部为零）")
        lines.append("对账 ∇_μξ_ν + ∇_νξ_μ = 0 → %s" % ("PASS" if K["pass"] else "FAIL"))
        if out.as_json:
            return out.finish("PASS" if K["pass"] else "FAIL", note=K["note"], extra={
                "mode": "check", "pass": K["pass"],
                "residuals": {str(k): str(v) for k, v in bad.items()}})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    lines = ["Killing 场求解（n = %d，拟设次数 ≤ %d，理论维数上限 n(n+1)/2 = %d）"
             % (n, deg, K["maxdim"])]
    for st in K["stages"]:
        if st.get("skipped"):
            lines.append("  · %s：基 %d 个 → 超出规模预算，跳过"
                         % (st["label"], st["n_basis"]))
        else:
            lines.append("  · %s：未知 %d，方程 %d，取样 %d 点 → 精确秩 %d，零空间 %d，"
                         "精确复核 %d 个"
                         % (st["label"], st["unknowns"], st["eqs"], st["points"],
                            st["rank"], st["nullity"], st["verified"]))
    for i, sol in enumerate(K["solutions"], 1):
        lines.append("  ξ_(%d)^μ = (%s)" % (i, ", ".join(str(e) for e in sol["up"])))
        lines.append("        ξ_μ = (%s)" % ", ".join(str(e) for e in sol["low"]))
    lines.append("Killing 场维数 = %d（上限 %d）%s"
                 % (K["dim"], K["maxdim"], "  ⚠ 超过上限，不可信" if K["warn"] else ""))
    lines.append("对账 维数 ≤ n(n+1)/2 且每个解精确满足 Killing 方程 → %s"
                 % ("PASS" if K["pass"] else "FAIL"))
    if out.as_json:
        return out.finish(K["dim"], note=K["note"], extra={
            "mode": "solve", "dim": K["dim"], "maxdim": K["maxdim"], "warn": K["warn"],
            "solutions": [{"up": [str(e) for e in s["up"]],
                           "low": [str(e) for e in s["low"]]} for s in K["solutions"]]})
    print("\n".join(lines))
    _print_timing(out)
    return 0


# ============================================================ 最小 CLI


def c_tensor(out, pos, opt):
    """tensor <op> METRIC|--diag COORDS —— GR 张量运算（Christoffel/Riemann/Ricci/…）"""
    if not pos:
        raise ValueError("用法: tensor <%s> 度规 坐标" % "|".join(GR_OPS))
    op = pos[0].lower()
    if op not in GR_OPS:
        return out.finish(ok=False, error="未知 tensor 操作: %s（可选: %s）"
                          % (op, " / ".join(GR_OPS)))
    simp = not bool(opt.get("no-simplify"))
    show_all = bool(opt.get("all"))

    # covdiff / divergence / lie 要先摘出「张量场 + 指标串」，剩下的才是度规与坐标
    field_spec, kinds = None, None
    if op == "covdiff":
        if len(pos) < 4:
            raise ValueError('用法: tensor covdiff "[[T..]]" "u,d" 度规 坐标\n'
                             '   例: tensor covdiff "[[r,0],[0,r]]" "u,d" '
                             '--diag "1,r^2" "r,phi"')
        field_spec, kinds = pos[1], _gr_kinds(pos[2])
        rest = pos[3:]
    elif op == "lie":
        # 两种用法：
        #   tensor lie --metric --along "1,0,0,0" --diag "<g>" "<coords>"
        #   tensor lie "[[T..]]" "u,d" --along "v^0,v^1,.." 度规 坐标
        if opt.get("metric"):
            rest = pos[1:]
        else:
            if len(pos) < 4 or str(opt.get("along") or "").strip() in ("", "True"):
                raise ValueError(
                    '用法: tensor lie --metric --along "1,0,0,0" --diag "<g>" "<coords>"\n'
                    '   或: tensor lie "[[T..]]" "u,d" --along "v0,v1,.." 度规 坐标\n'
                    '   例: tensor lie --metric --along "1,0,0,0" '
                    '--diag "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2" "t,r,theta,phi"')
            field_spec, kinds = pos[1], _gr_kinds(pos[2])
            rest = pos[3:]
    elif op == "divergence":
        if len(pos) < 3:
            raise ValueError('用法: tensor divergence "[V^0,V^1,..]" 度规 坐标\n'
                             '   例: tensor divergence "[r,0]" --diag "1,r^2" "r,phi"')
        field_spec, kinds = pos[1], ["u"]
        rest = pos[2:]
    elif op == "energy":
        # 能动张量用位置参数给（和 covdiff/divergence 一致），后面才是度规与坐标
        if len(pos) < 3:
            raise ValueError('用法: tensor energy "[[T_00,..],..]" 度规 坐标 [--assume "rho:positive"]\n'
                             '   例: tensor energy "[[rho,0,0,0],[0,p,0,0],[0,0,p,0],[0,0,0,p]]" '
                             '--diag "-1,1,1,1" "t,x,y,z" --assume "rho:positive,p:positive"')
        field_spec, kinds = pos[1], ["d", "d"]
        rest = pos[2:]
    else:
        rest = pos[1:]

    g, ginv, X = _gr_parse(rest, opt)
    n = len(X)
    field = _gr_field(field_spec, len(kinds), n) if field_spec is not None else None

    # ---- 2026-11-09 P2：三个新 op（各自的分支体在文件后半的「P2」区块里）----
    if op == "adm":
        A = _gr_adm(g, ginv, X, simp)
        if out.as_json:
            return out.finish(
                {"N": str(A["N"]), "Ktrace": str(A["Ktrace"]),
                 "R3": str(A["R3"]), "H": str(A["H"])}, ok=A["ok"],
                note="beta^i 与 K_ij 见 extra",
                extra={"beta_up": [str(x) for x in A["beta_up"]],
                       "K": {"%d,%d" % (i + 1, j + 1): str(A["K"][i][j])
                             for i in range(n - 1) for j in range(n - 1)},
                       "Mom": [str(x) for x in A["Mom"]], "ok": A["ok"]})
        print("\n".join(_gr_adm_lines(A, X)))
        _print_timing(out)
        return 0 if A["ok"] else 1
    if op == "energy":
        return _gr_energy_branch(out, field, g, ginv, X, opt, n, simp)
    if op == "structure":
        return _gr_structure_branch(out, g, ginv, None, X, opt, n, simp)
    if op == "np":
        return _np_branch(out, g, ginv, X, opt, n, simp)

    # ---- P1 快路径 --sparse -------------------------------------------------
    # 只对标量曲率开放：它不需要 256 分量 Riemann，能直接缩并 Ricci 再对
    # 「一个标量」做多项式恒等判据。ricci/einstein 等仍需全部分量，暂不走这条路。
    if opt.get("sparse"):
        if op != "scalar":
            return out.finish(ok=False, error=(
                "--sparse 目前只支持 tensor scalar（要输出全部 16 个 Ricci 分量时"
                "没有「只化一个标量」这个捷径）。请去掉 --sparse 或改用 scalar。"))
        A = _gr_sparse_scalar(g, ginv, X)
        R = A["R"]
        lines = ["标量曲率 R（--sparse 快路径：不造 Riemann、全程不逐分量化简）",
                 "  R = %s" % R,
                 "  方法：① Γ(simp=False) → ② 直算 Ricci(不经过 4 阶张量) → "
                 "③ 16 项各自 cancel → ④ sin/cos 提为独立符号 s,c → "
                 "⑤ 分子对 ⟨s²+c²−1⟩ 做 Groebner 约化",
                 "  判据：%s" % A["proof"],
                 "  规模：缩并后 %d 项、ops=%d、三角坐标 %d 个；计算 %.0f ms"
                 % (A["nterms"], A["ops"], A["ntrig"], A["ms"])]
        if "不可信" in A["proof"]:
            lines.append("  ⚠ 未能完成严格归约，上面的 R 只是未化简形式，不要当结论用")
        if out.as_json:
            return out.finish(str(R), ok=("不可信" not in A["proof"]),
                              note=A["proof"], extra={"ops": A["ops"],
                                                      "ms": round(A["ms"], 1)})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "lie":
        v_spec = opt.get("along")
        if v_spec is None or v_spec is True:
            raise ValueError('tensor lie 需要 --along "v^0,v^1,…"（v 的**上指标**分量）')
        v = [_parse(t) for t in _split(str(v_spec))]
        if len(v) != n:
            raise ValueError("--along 需要 %d 个分量（v 是上指标），收到 %d 个"
                             % (n, len(v)))
        if field_spec is None:      # --metric：T = g，结果就是 Killing 方程左端
            T, kk = {(i, j): g[i, j] for i in range(n) for j in range(n)}, ["d", "d"]
            title = "L_v g_μν（= ∇_μv_ν + ∇_νv_μ，Killing 方程左端）"
        else:
            T, kk = field, list(kinds)
            title = "L_v T^%s" % "".join(kk)
        Lu = _gr_lie(T, kk, v, X, n, simp)
        lines, nz = _gr_show(out, title, Lu, n, len(kk), show_all, X)
        lines.append("v^μ = (%s)    （上指标分量，坐标顺序同上）"
                     % ", ".join(str(e) for e in v))
        if not nz:
            lines.append("全零 → v 是（该度规的）Killing 场" if field_spec is None
                         else "全零 → L_v T = 0（T 沿 v 不变）")
        else:
            lines.append("非零 → v 不是 Killing 场（L_v g ≠ 0）"
                         if field_spec is None else "非零 → L_v T ≠ 0")
        if out.as_json:
            return out.finish({str(k): str(val) for k, val in nz},
                              extra={"nonzero": len(nz), "total": len(Lu),
                                     "kinds": list(kk),
                                     "is_killing": (not nz and kk == ["d", "d"])})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "metric":
        det = sp.simplify(g.det())
        lines = ["度规 g_μν："]
        lines += ["  [%s] = %s" % (",".join(str(i) for i in k), v)
                  for k, v in sorted(_gr_flat(g.tolist(), n, 2).items())]
        lines.append("逆度规 g^μν：")
        lines += ["  [%s] = %s" % (",".join(str(i) for i in k), sp.simplify(v))
                  for k, v in sorted(_gr_flat(ginv.tolist(), n, 2).items())]
        lines.append("det(g) = %s" % det)
        if out.as_json:
            return out.finish(det, extra={
                "g": {str(k): str(v) for k, v in _gr_flat(g.tolist(), n, 2).items()},
                "ginv": {str(k): str(v) for k, v in _gr_flat(ginv.tolist(), n, 2).items()},
                "det": str(det)})
        print("\n".join(lines))
        print("结果: det(g) = %s" % det)
        _print_timing(out)
        return 0

    if op == "scalar":
        G = _gr_christoffel2(g, ginv, X, simp)
        R = _gr_riemann(G, X, simp)
        Ric = _gr_ricci(R, n, simp)
        Rs = _gr_scalar(Ric, ginv, n, simp)
        # 对账：G^μ_μ = −R(n−2)/2
        trG = sum(ginv[i, j] * Ric[i][j] for i in range(n) for j in range(n))
        trG = sp.simplify(trG - Rs * n / 2)
        expect = sp.simplify(-Rs * (n - 2) / 2)
        chk = "PASS" if sp.simplify(trG - expect) == 0 else "FAIL"
        note = "对账 G^μ_μ = −R(n−2)/2 → %s" % chk
        return out.finish(Rs, note=note, extra={"check": chk, "dim": n})

    if op == "geodesic":
        G = _gr_christoffel2(g, ginv, X, simp)
        v, rows = _gr_geodesic(G, X, n)
        lines = ["测地线方程（仿射参数 λ，v_x = dx/dλ）："]
        for x, rhs in rows:
            lines.append("  d²%s/dλ² = %s" % (x, rhs))
        if out.as_json:
            return out.finish({str(x): str(r) for x, r in rows},
                              extra={"velocities": [str(s) for s in v]})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    G = _gr_christoffel2(g, ginv, X, simp)

    if op == "killing":
        return _gr_killing_branch(out, g, ginv, G, X, opt, n, simp)

    if op == "bianchi":
        _bud = opt.get("budget", 30)
        try:
            _bud = float(_bud)
        except (TypeError, ValueError):
            _bud = 30.0
        _conn = opt.get("conn")
        _patch = opt.get("conn-patch")
        if _conn is not None and _conn is not True:
            _raw = _gr_field(str(_conn), 3, n)
            _Gc = [[[S.Zero] * n for _ in range(n)] for _ in range(n)]
            for (_l, _m, _n2), _v in _raw.items():
                _Gc[_l][_m][_n2] = _v
            _Guse, _src = _Gc, "外部联络（--conn）"
        elif _patch is not None and _patch is not True:
            # 在 Levi-Civita 上**覆盖**若干分量：--conn-patch "1,2,2=1.1*(2*M-r); 1,1,2=0"
            # 动机：整张 Γ 有 n³ 个分量，手打 64 个数不现实；而检验 Palatini/带挠联络
            # 或核对自己手算的某个分量时，只需要改这一两个。
            _Guse = [[[G[_l][_m][_n2] for _n2 in range(n)] for _m in range(n)]
                     for _l in range(n)]
            _cnt = 0
            for _item in str(_patch).split(";"):
                _item = _item.strip()
                if not _item:
                    continue
                if "=" not in _item:
                    raise ValueError('--conn-patch 每项要写成 "λ,μ,ν=表达式"，收到 %r' % _item)
                _k, _v = _item.split("=", 1)
                try:
                    _idx = [int(x) for x in _k.replace(",", " ").split()]
                except ValueError:
                    raise ValueError('--conn-patch 指标必须是整数：%r' % _k)
                if len(_idx) != 3 or any(not (0 <= i < n) for i in _idx):
                    raise ValueError("--conn-patch 指标要 3 个、范围 0..%d：%r" % (n - 1, _k))
                _Guse[_idx[0]][_idx[1]][_idx[2]] = _parse(_v)
                _cnt += 1
            _src = "Levi-Civita + --conn-patch（覆盖 %d 处）" % _cnt
        else:
            _Guse, _src = G, "Levi-Civita（由 g 现算）"
        res = _gr_bianchi(g, ginv, _Guse, X,
                          quick=bool(opt.get("quick")),
                          deep=bool(opt.get("deep")),
                          simp=simp,
                          deadline=None if opt.get("deep") else _bud)
        lines = _gr_bianchi_lines(res, n, X)
        lines.append("联络来源: %s" % _src)
        _honest = None
        if _src == "Levi-Civita（由 g 现算）":
            _honest = ("注: Γ 由 g 现算时上述各项均为恒等式（第二 Bianchi 只需无挠，"
                       "∇^aG_ab 只需 ∇g=0）。本模式的用途是端到端自洽校验；"
                       "要让它能 FAIL，请用 --conn/--conn-patch 传入非 Levi-Civita 联络。")
            lines.append(_honest)
        lines.append("R = %s%s" % (res["R"], "（真空解）" if res["R"] == 0 else ""))
        if out.as_json:
            return out.finish(res["summary"], ok=res["ok"], note=_honest, extra={
                "n": n, "degraded": res["degraded"],
                "seconds": round(res["seconds"], 3), "connection": _src,
                "ricci_scalar": str(res["R"]),
                "checks": [{"name": c["name"], "pass": c["pass"],
                            "n_checked": c["n_checked"],
                            "max_residual": str(c["max_residual"]),
                            "note": c["note"]} for c in res["checks"]]})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "christoffel":
        first = bool(opt.get("first"))
        C = _gr_christoffel1(g, X, simp) if first else G
        title = ("Christoffel 第一类 Γ_λμν" if first
                 else "Christoffel 第二类 Γ^λ_μν")
        comps = _gr_flat(C, n, 3)
        lines, nz = _gr_show(out, title, comps, n, 3, show_all, X)
        if out.as_json:
            return out.finish({str(k): str(v) for k, v in nz},
                              extra={"nonzero": len(nz), "total": len(comps),
                                     "kind": 1 if first else 2})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "metric-compat":
        gg = {(i, j): g[i, j] for i in range(n) for j in range(n)}
        D = _gr_covdiff(gg, ["d", "d"], G, X, n, simp)
        nz = {k: v for k, v in D.items() if v != 0}
        ok = not nz
        lines = ["度量相容性 ∇_α g_μν（%d 个分量）" % len(D)]
        if ok:
            lines.append("  （全部为零 —— 联络与度规相容，这正是 Levi-Civita 联络的定义性质）")
        else:
            for k, v in sorted(nz.items()):
                lines.append("  [%s] = %s" % (",".join(str(i) for i in k), v))
        lines.append("对账 ∇_α g_μν = 0 → %s" % ("PASS" if ok else "FAIL"))
        if out.as_json:
            return out.finish("PASS" if ok else "FAIL", extra={
                "nonzero": len(nz), "total": len(D),
                "components": {str(k): str(v) for k, v in nz.items()}})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "covdiff":
        D = _gr_covdiff(field, kinds, G, X, n, simp)
        lines, nz = _gr_show(out, "∇_μ T^%s" % "".join(kinds), D, n,
                             len(kinds) + 1, show_all, X)
        lines.append("约定：导数指标排在最前；上/下依指标串 %r" % "".join(kinds))
        if out.as_json:
            return out.finish({str(k): str(v) for k, v in nz},
                              extra={"nonzero": len(nz), "total": len(D),
                                     "kinds": list(kinds)})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "divergence":
        D = _gr_covdiff(field, ["u"], G, X, n, simp)
        div = sum(D[(m, m)] for m in range(n))
        div = _gr_simp(div) if simp else div
        return out.finish(div, note="∇_μ V^μ（协变散度，标量）")

    R = _gr_riemann(G, X, simp)

    if op == "riemann":
        if opt.get("lower"):
            comps = _gr_flat(_gr_lower(R, g, n), n, 4)
            title = "Riemann 全下指标 R_ρσμν"
        else:
            comps = _gr_flat(R, n, 4)
            title = "Riemann R^ρ_σμν"
        lines, nz = _gr_show(out, title, comps, n, 4, show_all, X)
        if out.as_json:
            return out.finish({str(k): str(v) for k, v in nz},
                              extra={"nonzero": len(nz), "total": len(comps),
                                     "lower": bool(opt.get("lower"))})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    Ric = _gr_ricci(R, n, simp)

    if op == "ricci":
        sym_ok = all(sp.simplify(Ric[i][j] - Ric[j][i]) == 0
                     for i in range(n) for j in range(n))
        comps = {(i, j): Ric[i][j] for i in range(n) for j in range(n)}
        lines, nz = _gr_show(out, "Ricci R_μν", comps, n, 2, show_all, X)
        lines.append("对账 R_μν = R_νμ → %s" % ("PASS" if sym_ok else "FAIL"))
        if not nz:
            lines.append("  → 真空解（Ricci 平坦，但 Riemann 一般不为零）")
        if out.as_json:
            return out.finish({str(k): str(v) for k, v in nz},
                              extra={"nonzero": len(nz), "total": n * n,
                                     "symmetric": sym_ok, "vacuum": not nz})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "einstein":
        Rs = _gr_scalar(Ric, ginv, n, simp)
        E = _gr_einstein(Ric, g, Rs, n, simp)
        comps = {(i, j): E[i][j] for i in range(n) for j in range(n)}
        lines, nz = _gr_show(out, "Einstein G_μν", comps, n, 2, show_all, X)
        lines.append("R = %s" % Rs)
        if out.as_json:
            return out.finish({str(k): str(v) for k, v in nz},
                              extra={"nonzero": len(nz), "total": n * n,
                                     "ricci_scalar": str(Rs)})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    if op == "kretschmann":
        Rl = _gr_lower(R, g, n)
        K = _gr_kretschmann(Rl, ginv, n, simp)
        return out.finish(K, note="K = R_{ρσμν}R^{ρσμν}（曲率非零的判据：K=0 且 Riemann=0 才是平直）")

    if op == "weyl":
        Rs = _gr_scalar(Ric, ginv, n, simp)
        C = _gr_weyl(R, Ric, g, ginv, Rs, n, simp)
        comps = _gr_flat(C, n, 4)
        lines, nz = _gr_show(out, "Weyl C^ρ_σμν", comps, n, 4, show_all, X)
        # 对账：全无迹 C^ρ_σρν = 0
        tr_ok = all(sp.simplify(sum(C[rho][sig][rho][nu] for rho in range(n))) == 0
                    for sig in range(n) for nu in range(n))
        lines.append("对账 C^ρ_σρν = 0（无迹）→ %s" % ("PASS" if tr_ok else "FAIL"))
        if not nz and Rs == 0:
            lines.append("  → 共形平坦（Weyl 为零）")
        if out.as_json:
            return out.finish({str(k): str(v) for k, v in nz},
                              extra={"nonzero": len(nz), "total": len(comps),
                                     "traceless": tr_ok})
        print("\n".join(lines))
        _print_timing(out)
        return 0

    return out.finish(ok=False, error="未实现的 tensor 操作: %s" % op)


# ================================================================ 逻辑
def c_logic(out, pos, opt):
    from sympy.logic.boolalg import simplify_logic, to_dnf, to_cnf
    from sympy.logic.inference import satisfiable
    op = pos[0].lower()
    e = sp.sympify(pos[1], locals={v: sp.Symbol(v) for v in _split(opt.get("syms", "p,q,r"))})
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
    lang = opt.get("lang", "c").lower()
    from sympy.printing.codeprinter import ccode, fcode, rust_code
    from sympy.printing.julia import julia_code
    from sympy.printing.octave import octave_code
    printer = {"c": ccode, "fortran": fcode, "rust": rust_code,
               "julia": julia_code, "octave": octave_code}.get(lang)
    if printer is None:
        return out.finish(ok=False, error=f"不支持的语言: {lang}（c/fortran/rust/julia/octave）")
    return _emit(out, printer(expr, assign_to=opt.get("name", "f_result")))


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
    objs = [sp.sympify(p, locals=ns) for p in pos[1:]]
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
        gens = [Permutation(sp.sympify(g)) for g in _split(pos[1])]
        G = PermutationGroup(gens)
        return _emit(out, f"order={G.order()}  is_abelian={G.is_abelian}  is_cyclic={G.is_cyclic}")
    pm = Permutation(sp.sympify(pos[1]))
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
        subs[_sym(k.strip())] = float(v)
    f = sp.lambdify(tuple(subs), expr, "numpy")
    val = f(*subs.values())
    return _emit(out, val)


def c_plot(out, pos, opt):
    """画图并存 PNG：plot EXPR 'x:-5:5' [--out out.png]"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    expr = _parse(pos[0])
    spec = pos[1] if len(pos) > 1 else f"{sorted(expr.free_symbols, key=str)[0]}:-5:5"
    var_s, lo_s, hi_s = spec.split(":")
    var = _sym(var_s)
    f = sp.lambdify(var, expr, "numpy")
    xs = np.linspace(float(_parse(lo_s)), float(_parse(hi_s)), int(opt.get("points", 800)))
    ys = f(xs)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    ax.plot(xs, ys, lw=1.6)
    ax.axhline(0, lw=0.6, color="0.6")
    ax.axvline(0, lw=0.6, color="0.6")
    ax.set_xlabel(str(var))
    ax.set_title(str(expr)[:80])
    ax.grid(alpha=0.25, lw=0.5)
    path = opt.get("out", "mathkit_plot.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return _emit(out, f"saved: {path}")


def c_pretty(out, pos, opt):
    return _emit(out, "\n" + sp.pretty(_parse(pos[0])))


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
    if E_MAP_ENABLED:
        ld["e"] = sp.E
    ld.update(SYM_ASSUMPTIONS)          # --sym 显式声明优先级最高
    kw = {} if complex_syms else {"real": True}
    for n_ in PHYSICS_NAMES:
        ld.setdefault(n_, sp.Symbol(n_, **kw))
    # 任意标量/分量函数：验证矢量恒等式必须用一般函数，常数分量会让导数恒等式平凡成立
    for n_ in ("f", "g", "h", "f1", "f2", "f3", "g1", "g2", "g3",
               "Ax", "Ay", "Az", "Ex", "Ey", "Ez", "Bx", "By", "Bz"):
        ld.setdefault(n_, sp.Function(n_))
    # 兜底：GUARD_SYMS 里没被 PHYSICS_NAMES 覆盖的（目前只有 Lambda）也要钉住，
    # 且排在 PHYSICS_NAMES 之后，保证既有 E/Q/S 的 real=True 行为不变。
    for n_ in GUARD_SYMS:
        ld.setdefault(n_, sp.Symbol(n_))
    return ld


def register_physics_syms():
    """--physics：把这些名字注册成全局带假设符号，影响本次进程的所有命令。"""
    for n_ in PHYSICS_NAMES:
        SYM_ASSUMPTIONS.setdefault(n_, sp.Symbol(n_, real=True))


def pparse(s, complex_syms=False):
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
    "sigma": (-1, -3, 4, 2, 0, 0, 0),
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
    if extra:
        for item in extra.split(";"):
            if ":" not in item:
                continue
            k, v = item.split(":", 1)
            defs[k.strip()] = tuple(sp.Rational(x) for x in v.split(","))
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

    print("拉氏量: $%s$" % sp.latex(L))
    print("变分对象: %s    自变量: %s"
          % (", ".join(str(f) for f in funcs), ", ".join(str(v) for v in varns)))
    print("模式: %s" % ("有限自由度（1 个自变量）" if len(varns) == 1
                        else "场论（%d 个自变量）" % len(varns)))

    eqs = euler_equations(L, funcs, varns)
    if not eqs:
        return out.finish(ok=False,
                          error="Euler–Lagrange 没有给出方程：拉氏量可能根本不依赖这些场")
    if len(eqs) != len(funcs):
        return out.finish(ok=False,
                          error="方程数(%d) != 场数(%d)，结果不可信" % (len(eqs), len(funcs)))

    lines, ok_all = [], True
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




# ============================================================ 核心：_gr_adm
def _gr_adm(g, ginv, X, simp=True):
    """ADM 3+1 分解：时移 N、位移 β、诱导度规 γ_ij、外曲率 K_ij、约束 H/M_i。

    约定：坐标顺序 (t, x1, x2, x3)，**第 0 个坐标是时间**，号差 −+++。

        g_tt = −N² + β_i β^i,   g_ti = β_i,   g_ij = γ_ij
        N = sqrt(β_i β^i − g_tt),   β^i = γ^{ij} β_j,   γ^{ij} = (γ_ij)^{-1}
        K_ij = (1/(2N)) ( ∂_t γ_ij − D_i β_j − D_j β_i )
        D_i β_j = ∂_i β_j − Γ^(3)k_ij β_k
        K = γ^{ij} K_ij
        H   = ³R + K² − K_ij K^ij                      （真空约束应为 0）
        M_i = D_j (K^j_i − δ^j_i K)                     （真空约束应为 0）

    ★ 三维 Christoffel 必须用 3×3 的 γ_ij 单独算，**不能**拿四维 Γ 的空间分量截断：
      四维 Γ^λ_μν 的 λ,μ,ν 都是时空指标，截断下来的 Γ^k_ij 与三维的 Γ^(3)k_ij
      差一个不含时间导数的项？——不，二者数值上相同（因为 g_ti = β_i 且空间-空间
      求导不涉及 g_tt），但 **γ 的逆是 3×3 的逆**，与 g^{ij} 一般不同（差 β 的二次项）。
      这里老老实实重建 3×3 度规再求逆，避免那个坑。

    ★ N 的符号：只取主值 sqrt(β² − g_tt) > 0。若 β² − g_tt 在符号上不显然为正，
      返回的 N 里就是一个裸 sqrt —— 不做假设性化简，也不会因此谎报 ok。

    ok 的判据（都是**可证伪的代数恒等式**，不是"跑完了"）：
      1. 反解回 g：−N² + β_iβ^i == g_tt，β_i == g_ti，γ_ij == g_ij；
      2. γ^{ij} γ_jk == δ^i_k；
      3. K_ij 对称（K_ij − K_ji == 0）。
    """
    n = len(X)
    if n != 4:
        raise ValueError("ADM 分解需要 4 维时空（第 0 个坐标是时间），收到 %d 个坐标"
                         % n)
    t = X[0]
    xs = X[1:]
    sp3 = range(3)

    def _s(e):
        return _gr_simp(e) if simp else e

    # ---------------------------------------------------------------- 1) N / β / γ
    beta_low = [_s(g[0, i + 1]) for i in sp3]
    gamma = sp.Matrix(3, 3, lambda i, j: g[i + 1, j + 1])
    gammainv = gamma.inv()
    gammainv = sp.Matrix(3, 3, lambda i, j: _s(gammainv[i, j]))

    beta_up = [_s(sum(gammainv[i, j] * beta_low[j] for j in sp3)) for i in sp3]
    beta2 = _s(sum(beta_low[i] * beta_up[i] for i in sp3))

    Nsq = _s(beta2 - g[0, 0])
    N = sp.sqrt(Nsq)
    if simp:
        N = _s(N)
        try:
            alt = sp.sqrtdenest(N)
            if sp.count_ops(alt) < sp.count_ops(N):
                N = alt
        except Exception:
            pass

    # ---------------------------------------------------------------- 2) 三维联络 / ³R
    G3 = _gr_christoffel2(gamma, gammainv, xs, simp)
    R3full = _gr_riemann(G3, xs, simp)
    Ric3 = _gr_ricci(R3full, 3, simp)
    R3 = _gr_scalar(Ric3, gammainv, 3, simp)

    # ---------------------------------------------------------------- 3) 外曲率 K_ij
    dgdt = [[_s(sp.diff(gamma[i, j], t)) for j in sp3] for i in sp3]

    # D_i β_j = ∂_i β_j − Γ^(3)k_ij β_k（i,j 是三维指标，k 求和）
    Dbeta = [[_s(sp.diff(beta_low[j], xs[i])
                 - sum(G3[k][i][j] * beta_low[k] for k in sp3)) for j in sp3]
             for i in sp3]

    # K_ij = (∂_t γ_ij − D_iβ_j − D_jβ_i) / (2N)
    K = [[_s((dgdt[i][j] - Dbeta[i][j] - Dbeta[j][i]) / (2 * N)) for j in sp3]
         for i in sp3]

    K_up = [[_s(sum(gammainv[i, a] * gammainv[j, b] * K[a][b]
                     for a in sp3 for b in sp3)) for j in sp3]
            for i in sp3]
    # K^j_i = γ^{ja} K_ai（K 对称，等价于 K^j{}_i）
    K_mix = [[_s(sum(gammainv[j, a] * K[a][i] for a in sp3)) for i in sp3]
             for j in sp3]

    Ktrace = _s(sum(gammainv[i, j] * K[i][j] for i in sp3 for j in sp3))
    KijKij = _s(sum(K[i][j] * K_up[i][j] for i in sp3 for j in sp3))

    # ---------------------------------------------------------------- 4) 约束
    H = _s(R3 + Ktrace ** 2 - KijKij)

    # T^j_i = K^j_i − δ^j_i K
    Tmix = [[_s(K_mix[j][i] - (Ktrace if i == j else S.Zero)) for i in sp3]
            for j in sp3]
    # M_i = D_j T^j_i = ∂_j T^j_i + Γ^j_{jl} T^l_i − Γ^l_{ji} T^j_l
    Mom = []
    for i in sp3:
        v = S.Zero
        for j in sp3:
            v += sp.diff(Tmix[j][i], xs[j])
            v += sum(G3[j][j][l] * Tmix[l][i] for l in sp3)
            v -= sum(G3[l][j][i] * Tmix[j][l] for l in sp3)
        Mom.append(_s(v))

    # ---------------------------------------------------------------- 5) 自检 ok
    checks = []
    checks.append(_s(-N ** 2 + beta2 - g[0, 0]))                 # 反解 g_tt
    for i in sp3:
        checks.append(_s(beta_low[i] - g[0, i + 1]))              # 反解 g_ti
        for j in sp3:
            checks.append(_s(gamma[i, j] - g[i + 1, j + 1]))      # 反解 g_ij
            checks.append(_s(sum(gammainv[i, k] * gamma[k, j] for k in sp3)
                             - (S.One if i == j else S.Zero)))    # γ^{-1}γ = 1
            checks.append(_s(K[i][j] - K[j][i]))                  # K 对称
    ok = all(c == 0 for c in checks)

    return {"N": N, "Nsq": Nsq,
            "beta_low": beta_low, "beta_up": beta_up,
            "gamma": gamma, "gammainv": gammainv,
            "K": K, "K_up": K_up, "Ktrace": Ktrace,
            "R3": R3, "H": H, "Mom": Mom,
            "KijKij": KijKij, "ok": ok}


# ============================================================ 打印（可粘贴）
def _gr_adm_lines(A, X):
    """把 _gr_adm 的结果排成逐项文本，风格与 _gr_show 一致。"""
    n = len(X)
    lines = ["ADM 3+1 分解（n=%d，坐标顺序 (%s)，时间坐标 = %s，号差 −+++）"
             % (n, ", ".join(str(x) for x in X), X[0])]

    lines.append("时移函数 N = %s" % A["N"])
    lines.append("        N² = %s" % A["Nsq"])

    lines.append("位移矢量 β_i = (%s)" % ", ".join(str(e) for e in A["beta_low"]))
    lines.append("           β^i = (%s)" % ", ".join(str(e) for e in A["beta_up"]))

    g = A["gamma"]
    nz = [(i, j, g[i, j]) for i in range(3) for j in range(3) if g[i, j] != 0]
    lines.append("诱导度规 γ_ij：非零 %d / 共 9（对称，列上三角）" % len(nz))
    for i, j, v in [(i, j, g[i, j]) for i in range(3) for j in range(i, 3)]:
        if v != 0:
            lines.append("  γ[%d%d] = %s" % (i + 1, j + 1, v))
    if not nz:
        lines.append("  （全部分量为零）")

    K = A["K"]
    nzK = [(i, j) for i in range(3) for j in range(3) if K[i][j] != 0]
    lines.append("外曲率 K_ij：非零 %d / 共 9（对称，列上三角）" % len(nzK))
    for i in range(3):
        for j in range(i, 3):
            if K[i][j] != 0:
                lines.append("  K[%d%d] = %s" % (i + 1, j + 1, K[i][j]))
    if not nzK:
        lines.append("  （全部分量为零）")

    lines.append("迹 K = γ^{ij}K_ij = %s" % A["Ktrace"])
    lines.append("K_ij K^ij = %s" % A["KijKij"])
    lines.append("三维 Ricci 标量 ³R = %s" % A["R3"])
    lines.append("哈密顿约束 H = ³R + K² − K_ijK^ij = %s" % A["H"])
    lines.append("动量约束 M_i = D_j(K^j_i − δ^j_i K)：")
    for i, v in enumerate(A["Mom"]):
        lines.append("  M[%d] = %s" % (i + 1, v))
    if all(v == 0 for v in A["Mom"]):
        lines.append("  （全部分量为零）")

    lines.append("自检（反解 g / γ^{-1}γ=1 / K 对称）→ %s" % ("PASS" if A["ok"] else "FAIL"))
    if A["H"] == 0 and all(v == 0 for v in A["Mom"]):
        lines.append("真空约束 H = 0、M_i = 0 → PASS（该切片是真空解）")
    else:
        lines.append("H/M_i 不全为零 → 需要物质源：ρ = H/(16π)、j_i = M_i/(16π)"
                     "（8πG=1 约定下）")
    return lines



# ============================================================ 假设解析
# name:pred 里可用的谓词。直接复用 mathkit 自己的 _ASSUME_PROPS（refine 用的那套），
# 保证 `tensor energy --assume` 与 `refine "expr" "x:positive"` 的话术完全一致；
# 万一主文件改了这个表，这里也跟着变，不会分裂成两套写法。
_PROPS = tuple(globals().get("_ASSUME_PROPS", (
    "positive", "negative", "nonzero", "nonnegative", "nonpositive",
    "real", "complex", "imaginary", "nonreal", "rational", "irrational",
    "integer", "prime", "even", "odd", "finite", "infinite", "hermitian")))
_PRED = {}
for _p in _PROPS:
    try:
        _PRED[_p] = getattr(sp.Q, _p)
    except AttributeError:            # 该版 SymPy 没有这个谓词 → 不放进词表
        pass
_PRED.setdefault("zero", sp.Q.zero)   # 本地补一个（"ρ:zero" 这种假设很常用）


def _gr_assume(spec, syms):
    """把 'rho:positive,p:positive' 解析成 (Q 事实列表, 命中的名字, 没命中的名字)。

    断言左边可以是**符号名**，也可以是**表达式**（如 "rho-p:nonnegative"，
    用来表达「ρ ≥ p」这类不是单个符号能说清的假设）。

    ⚠️ 关键：断言必须作用在 **T/度规里那个真实的 Symbol 对象** 上。SymPy 的 ask
    按表达式结构匹配事实，Symbol('rho') 与 Symbol('rho', real=True) 是两个不同对象，
    用错对象会让 ask 永远返回 None（看起来像「判不出来」，其实是断言没接上）。
    所以这里按**名字**去 syms 里找现成的符号，找不到才尝试当表达式解析。
    """
    if spec is None or spec is True or str(spec).strip() == "":
        return [], [], []
    byname = {s.name: s for s in syms}
    facts, used, unused = [], [], []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError('--assume 需要 "名字:性质" 形式（如 "rho:positive"），'
                             '收到 %r' % chunk)
        name, prop = [t.strip() for t in chunk.split(":", 1)]
        if prop not in _PRED:
            raise ValueError("未知假设性质 %r（可用: %s）"
                             % (prop, "/".join(sorted(_PRED))))
        sym = byname.get(name)
        if sym is not None:
            used.append(name)
        elif any(c in name for c in "+-*/^() "):
            # 表达式形式的左端：只接受「自由符号都在 T/度规里」的那些
            try:
                sym = _parse(name)
            except Exception:
                sym = None
            if sym is not None and sym.free_symbols <= syms:
                used.append(name)
            else:
                sym = sp.Symbol(name)
                unused.append(name)
        else:
            sym = sp.Symbol(name)
            unused.append(name)
        facts.append(_PRED[prop](sym))
    return facts, used, unused


def _gr_judge(expr, A):
    """expr ≥ 0 ? → 'PASS' / 'FAIL' / 'UNKNOWN'。

    先走 SymPy 的**属性**快判（不跑 SAT，快几个量级），再问 sp.ask；
    非负判不出来时再看一眼严格正/严格负/为零（数学上蕴含，不算猜）：
    正 ⇒ 非负、负 ⇒ 非非负、等于 0 ⇒ 非负。剩下的就是 UNKNOWN。
    """
    try:
        e = _gr_simp(sp.expand(expr))
    except Exception:
        e = expr
    if e == 0:
        return "PASS"
    # 属性快判：2*rho**2、exp(x)、Abs(x) 之类直接出结论
    try:
        if e.is_nonnegative is True:
            return "PASS"
        if e.is_negative is True:
            return "FAIL"
    except Exception:
        pass
    try:
        r = sp.ask(sp.Q.nonnegative(e), A)
    except Exception:
        r = None
    if r is True:
        return "PASS"
    if r is False:
        return "FAIL"
    try:
        if sp.ask(sp.Q.positive(e), A) is True:
            return "PASS"
        if sp.ask(sp.Q.negative(e), A) is True:
            return "FAIL"
        if sp.ask(sp.Q.zero(e), A) is True:
            return "PASS"
    except Exception:
        pass
    return "UNKNOWN"


# ============================================================ 核心：_gr_energy
def _gr_energy(T, g, ginv, X, assume="", simp=True):
    """能量条件判定（主值分解 + 三值输出）。

    参数
        T     : {(i,j): expr} 或 n×n Matrix —— **下指标** T_ab（必须对称）
        g/ginv: 度规与逆度规（sympy Matrix）
        X     : 坐标符号列表（决定 n）
        assume: "rho:positive,p:positive" 形式的符号假设（左端可写表达式，
                如 "rho-p:nonnegative"）
        simp  : 只为与其他 _gr_* 接口一致。判据**总是**在 _gr_simp 之后的形式上做：
                sp.ask 按表达式结构推理，同一条件的两种等价写法可能一个给出结论、
                另一个给 None，若不先规范化就会自相矛盾（踩过这类坑）。

    返回 dict
        type    'I' 或 'other'
        rho     Type I 时的能量密度（= −λ0）；other 时 None
        p       Type I 时的压强列表（n−1 个）；other 时 []
        tr      T = g^{ab}T_ab
        conds   {"NEC": [(label, expr, "PASS"/"FAIL"/"UNKNOWN", which), …], …}
        overall {cond: 三值}；FAIL 优先于 UNKNOWN
        eigs    特征值摘要 [{"val","mult","nvec","real"}]
        note/reason/assume_used/assume_unused/traces_ok
    """
    n = len(X)

    # ---------------------------------------------------------------- 归一化 T
    if hasattr(T, "rows") and hasattr(T, "cols"):
        Tm = sp.Matrix(T)
        if Tm.shape != (n, n):
            raise ValueError("T 是 %dx%d，但坐标有 %d 个" % (Tm.rows, Tm.cols, n))
    else:
        Tm = sp.zeros(n, n)
        for (i, j), v in T.items():
            Tm[i, j] = v

    bad = [(i, j) for i in range(n) for j in range(i + 1, n)
           if _gr_simp(Tm[i, j] - Tm[j, i]) != 0]
    if bad:
        raise ValueError("能量动量张量必须对称：T[%d,%d] ≠ T[%d,%d]"
                         % (bad[0][0], bad[0][1], bad[0][1], bad[0][0]))

    # ---------------------------------------------------------------- 假设
    syms = set()
    for i in range(n):
        for j in range(n):
            syms |= Tm[i, j].free_symbols
            syms |= g[i, j].free_symbols
    syms -= set(X)
    facts, used, unused = _gr_assume(assume, syms)
    # 物理量都是实数：默认给所有自由符号 real（只给 real，不给任何符号方向），
    # 否则连「特征值是不是实的」都判不了，Type 分类会无谓地落到 UNKNOWN。
    facts = [sp.Q.real(s) for s in sorted(syms, key=str)] + facts
    A = sp.And(*facts) if facts else True

    def _is_real(x):
        if x.is_number:
            return x.is_real
        try:
            r = sp.ask(sp.Q.real(x), A)
        except Exception:
            r = None
        return r if r is not None else x.is_real

    tr = _gr_simp(sum(ginv[i, j] * Tm[i, j] for i in range(n) for j in range(n)))

    def _other(reason, eigs=None):
        return {"type": "other", "rho": None, "p": [], "tr": tr,
                "conds": {k: [("—", None, "UNKNOWN", "—")]
                          for k in ("NEC", "WEC", "SEC", "DEC")},
                "overall": {k: "UNKNOWN" for k in ("NEC", "WEC", "SEC", "DEC")},
                "eigs": eigs or [], "traces_ok": None, "note": reason,
                "reason": reason, "assume_used": used, "assume_unused": unused,
                "assume_raw": str(assume or "")}

    # ---------------------------------------------------------------- 主值分解
    M = ginv * Tm                     # T^a_b
    try:
        ev = M.eigenvects()           # [(λ, 重数, [特征向量…]), …]
    except Exception as exc:          # noqa: BLE001
        return _other("T^a_b 的特征分解失败（%s: %s）→ 无法判定能量条件"
                      % (type(exc).__name__, exc))

    eigs = [{"val": val, "mult": mult, "vecs": vecs, "real": _is_real(val)}
            for val, mult, vecs in ev]

    def _eigs_brief():
        out = []
        for e in eigs:
            out.append({"val": str(e["val"]), "mult": e["mult"],
                        "nvec": len(e["vecs"]), "real": e["real"]})
        return out

    nonreal = [e for e in eigs if e["real"] is False]
    if nonreal:
        return _other("T^a_b 有非实特征值 %s → 没有实的类时特征基，不是 Type I"
                      "（Type IV 或 N 类），不能套 Type I 公式"
                      % "、".join(str(e["val"]) for e in nonreal), _eigs_brief())
    unsure = [e for e in eigs if e["real"] is None]
    if unsure:
        return _other("无法判定特征值 %s 是否实（缺假设）→ 类型不确定，不用 Type I 公式"
                      % "、".join(str(e["val"]) for e in unsure), _eigs_brief())

    nvec = sum(len(e["vecs"]) for e in eigs)
    if nvec < n:
        return _other("T^a_b 只有 %d/%d 个线性无关特征向量（不可对角化）→ 不是 Type I"
                      "（Type II/III/N：存在非平凡若当块）" % (nvec, n), _eigs_brief())

    # ---------------------------------------------------------------- 逐个特征的因果性
    def _causal(v):
        try:
            norm = _gr_simp(sum(g[a, b] * v[a] * v[b]
                                for a in range(n) for b in range(n)))
        except Exception:
            norm = S.NaN
        if v.has(sp.I):
            return "complex", norm
        if norm == 0:
            return "null", norm
        try:
            if sp.ask(sp.Q.negative(norm), A) is True:
                return "timelike", norm
            if sp.ask(sp.Q.positive(norm), A) is True:
                return "spacelike", norm
            if norm.is_number:
                return ("timelike" if norm.is_negative else
                        "spacelike" if norm.is_positive else "unknown"), norm
        except Exception:
            pass
        return "unknown", norm

    timelike, spacelike, nulls, unknowns = [], [], [], []
    for e in eigs:
        for v in e["vecs"]:
            kind, norm = _causal(v)
            rec = {"val": e["val"], "vec": v, "norm": norm}
            {"timelike": timelike, "spacelike": spacelike,
             "null": nulls, "unknown": unknowns,
             "complex": unknowns}.get(kind, unknowns).append(rec)

    if unknowns:
        return _other("特征向量 %s 的因果性质判不出来（g_ab v^a v^b = %s）→ 类型不确定"
                      % ("、".join(str(r["vec"].T.tolist()) for r in unknowns[:2]),
                         "、".join(str(r["norm"]) for r in unknowns[:2])), _eigs_brief())
    if nulls:
        return _other("存在类光特征向量（g_ab v^a v^b = 0，λ = %s）→ 不是 Type I"
                      "（Type II/N：无类时特征方向）"
                      % "、".join(str(r["val"]) for r in nulls), _eigs_brief())
    if len(timelike) != 1:
        return _other("类时特征向量有 %d 个（Type I 要求恰好 1 个）→ 类型异常"
                      % len(timelike), _eigs_brief())

    rho = _gr_simp(-timelike[0]["val"])
    ps = [_gr_simp(r["val"]) for r in spacelike]
    if len(ps) != n - 1:
        return _other("类空特征向量 %d 个（应为 %d 个）→ 特征基不完整"
                      % (len(ps), n - 1), _eigs_brief())

    # 对账：tr(T) 必须等于 −ρ+Σp。不成立说明特征值配对错了 → 不许往下判。
    chk = _gr_simp(tr - (-rho + sum(ps)))
    if chk != 0:
        return _other("对账失败：tr(T) = %s 与 −ρ+Σp = %s 不相等（差 %s）→ 结果不可信"
                      % (tr, _gr_simp(-rho + sum(ps)), chk), _eigs_brief())

    # ---------------------------------------------------------------- 四条判据
    # 同一表达式在四条条件里反复出现（ρ+p₁ 被 NEC/WEC/SEC/DEC 各问一次），
    # 而 sp.ask 一次要几十毫秒 —— 按表达式记忆化，省掉 3/4 的重复推理。
    _jmemo = {}

    def _judge(expr):
        key = str(expr)
        if key not in _jmemo:
            _jmemo[key] = _gr_judge(expr, A)
        return _jmemo[key]

    nec, dec = [], []
    for i, pi in enumerate(ps, 1):
        tag = "p%d" % i
        nec.append(("rho+%s" % tag, _gr_simp(rho + pi), _judge(rho + pi), tag))
        dec.append(("rho-%s" % tag, _gr_simp(rho - pi), _judge(rho - pi), tag))

    wec = [("rho", rho, _judge(rho), "rho")] + list(nec)
    prho = ("rho", rho, _judge(rho), "rho")
    sum_p = _gr_simp(sum(ps))
    sec = [("rho+sum(p)", _gr_simp(rho + sum_p), _judge(rho + sum_p), "sum")] + list(nec)
    dec = [prho] + dec + list(nec)

    conds = {"NEC": nec, "WEC": wec, "SEC": sec, "DEC": dec}

    def _overall(items):
        vs = [it[2] for it in items]
        if "FAIL" in vs:
            return "FAIL"
        if "UNKNOWN" in vs:
            return "UNKNOWN"
        return "PASS"

    overall = {k: _overall(v) for k, v in conds.items()}

    note = "Type I：ρ = −λ0，p_i = λ_i"
    if unused:
        note += "；--assume 里的 %s 未出现在 T 或度规中（已忽略）" % "、".join(unused)
    if not used and not unused and syms:
        note += "；未给 --assume，符号的符号方向未知 → 相关判据为 UNKNOWN"

    return {"type": "I", "rho": rho, "p": ps, "tr": tr, "conds": conds,
            "overall": overall, "eigs": _eigs_brief(), "traces_ok": True,
            "note": note, "reason": "", "assume_used": used,
            "assume_unused": unused, "assume_raw": str(assume or "")}



# ============================================================ 打印
_COND_DOC = {
    "NEC": ("NEC", "T_ab k^a k^b ≥ 0（∀ 类光 k）", "ρ+p_i ≥ 0"),
    "WEC": ("WEC", "T_ab u^a u^b ≥ 0（∀ 类时 u）", "ρ ≥ 0 且 ρ+p_i ≥ 0"),
    "SEC": ("SEC", "T_ab Z^a Z^b ≥ −T/2（∀ 单位类时 Z）", "ρ+Σp_i ≥ 0 且 ρ+p_i ≥ 0"),
    "DEC": ("DEC", "W^a=−T^a_b Z^b 为未来指向类时/类光", "ρ ≥ 0 且 |p_i| ≤ ρ"),
}


def _gr_energy_lines(E):
    """把 _gr_energy 的结果排成可直接 print 的字符串列表。"""
    L = ["能量条件（T^a_b = g^{aσ}T_σb 的主值分解）"]
    L.append("  T ≡ g^{ab}T_ab = %s" % E["tr"])
    if E["eigs"]:
        L.append("  T^a_b 特征值：" + "；".join(
            "λ = %s（重数 %d，%s，特征向量 %d 个）"
            % (e["val"], e["mult"],
               "实" if e["real"] is True else ("非实" if e["real"] is False else "实性未知"),
               e["nvec"]) for e in E["eigs"]))

    if E["type"] != "I":
        L.append("  类型：**非 Type I** —— %s" % E["reason"])
        L.append("  结论：四条能量条件均无法判定 → UNKNOWN（不硬套 Type I 公式）")
        for k in ("NEC", "WEC", "SEC", "DEC"):
            L.append("    %s %s  ⟺  %s" % (_COND_DOC[k][0], _COND_DOC[k][1], _COND_DOC[k][2]))
            L.append("      → UNKNOWN")
        L.append("  汇总： NEC UNKNOWN | WEC UNKNOWN | SEC UNKNOWN | DEC UNKNOWN")
        return L

    L.append("  类型：Type I（存在唯一类时特征向量）")
    if E.get("assume_raw"):
        L.append("  假设：%s" % E["assume_raw"])
    L.append("  ρ = −λ0 = %s" % E["rho"])
    L.append("  p = (%s)" % ", ".join(str(p) for p in E["p"]))
    L.append("  判据（正交归标架；等号也算满足）：")
    for k in ("NEC", "WEC", "SEC", "DEC"):
        name, doc, form = _COND_DOC[k]
        L.append("    %s  %s  ⟺  %s" % (name, doc, form))
        for label, expr, verdict, which in E["conds"][k]:
            tail = "" if verdict != "UNKNOWN" else "   ← 符号待定"
            L.append("      %-12s = %-28s → %s%s"
                     % (label, str(expr), verdict, tail))
        L.append("      %s 合计 → %s" % (name, E["overall"][k]))
    L.append("  汇总： " + " | ".join("%s %s" % (k, E["overall"][k])
                                     for k in ("NEC", "WEC", "SEC", "DEC")))
    if E["note"]:
        L.append("  注：%s" % E["note"])
    return L


# ============================================================ c_tensor 分支（可粘贴）
def _gr_energy_branch(out, T, g, ginv, X, opt, n, simp):
    """对应 c_tensor 里的 `if op == "energy":` 分支体。"""
    assume = opt.get("assume")
    if assume is True:
        raise ValueError('--assume 需要取值，如 --assume "rho:positive,p:positive"')
    E = _gr_energy(T, g, ginv, X, assume=assume or "", simp=simp)
    if out.as_json:
        return out.finish(
            {k: E["overall"][k] for k in ("NEC", "WEC", "SEC", "DEC")},
            ok=True, note=E["note"],
            extra={"type": E["type"], "dim": n,
                   "rho": None if E["rho"] is None else str(E["rho"]),
                   "p": [str(p) for p in E["p"]],
                   "tr": str(E["tr"]),
                   "overall": E["overall"],
                   "conds": {k: [{"label": c[0],
                                  "expr": None if c[1] is None else str(c[1]),
                                  "verdict": c[2], "which": c[3]} for c in v]
                             for k, v in E["conds"].items()},
                   "eigs": E["eigs"], "reason": E["reason"],
                   "traces_ok": E["traces_ok"]})
    print("\n".join(_gr_energy_lines(E)))
    _print_timing(out)
    return 0



# ============================================================ 基础：对易子
def _vs_bracket(xi, eta, X, n, simp=True):
    """两个上指标矢量场的对易子： [ξ, η]^μ = ξ^ν ∂_ν η^μ − η^ν ∂_ν ξ^μ"""
    out = []
    for mu in range(n):
        v = sum(xi[nu] * sp.diff(eta[mu], X[nu])
                - eta[nu] * sp.diff(xi[mu], X[nu]) for nu in range(n))
        out.append(_gr_simp(v) if simp else sp.cancel(v))
    return out


# ============================================================ 取样：把表达式精确求值到有理数
_TRIG_REP = {
    "tan": lambda a: sp.sin(a) / sp.cos(a),
    "cot": lambda a: sp.cos(a) / sp.sin(a),
    "sec": lambda a: 1 / sp.cos(a),
    "csc": lambda a: 1 / sp.sin(a),
}


def _trignorm(e):
    """tan/cot/sec/csc → sin/cos，再 expand_trig + cancel（只为取样，不改输出）。"""
    try:
        e = e.replace(lambda f: type(f).__name__ in _TRIG_REP,
                      lambda f: _TRIG_REP[type(f).__name__](f.args[0]))
        return sp.cancel(sp.expand_trig(sp.expand(e)))
    except Exception:
        return e


def _coord_kind(exprs, X):
    """每个坐标是「三角」还是「裸」；同时以两种形式出现时报错（取样一致性无法保证）。

    先 _trignorm（tan/cot→sin/cos），再把 sin(x)/cos(x) 换成哑符，剩下的才是「裸 x」。
    """
    kinds = []
    exprs = [_trignorm(e) for e in exprs]
    for x in X:
        trig = any(e.has(sp.sin(x)) or e.has(sp.cos(x)) for e in exprs)
        stripped = [e.subs({sp.sin(x): sp.Dummy(), sp.cos(x): sp.Dummy()})
                    for e in exprs]
        bare = any(e.has(x) for e in stripped)
        if trig and bare:
            raise ValueError("坐标 %s 同时以 sin/cos 与裸变量形式出现，取样一致性无法保证；"
                             "请先把表达式统一成 sin/cos 形式" % x)
        kinds.append("trig" if trig else "bare")
    return kinds


def _sample_points(exprs, X, need, max_tries=200):
    """生成若干**精确有理**取样点。三角坐标用勾股有理值 (sin,cos)=(2t/(1+t²),(1−t²)/(1+t²))，
    保证同一个点上的 sin 与 cos 自洽（这是 killing_proto 里踩过的坑）。

    ⚠ 取样点必须**两两不同且各坐标互不重合**：用重复点堆叠会人为压低秩，
    把 10 个 Poincaré 生成元误判成线性相关（实测踩过）。这里取严格递增的有理数序列。
    """
    kinds = _coord_kind(exprs, X)
    params = sorted({s for e in exprs for s in e.free_symbols if s not in X}, key=str)
    pts, p = [], 0
    while len(pts) < need and p < max_tries:
        sub = {}
        for i, x in enumerate(X):
            # ⚠ 每个坐标必须用**不同的增量**：若所有坐标同步加同一个步长，
            # 取样点会落在一条直线上，10 个 Poincaré 生成元的堆叠矩阵会假性降秩到 7。
            num = (p + 1) * (i + 2) * 5 + i + 1
            den = (p + 1) * (i + 2) + 3
            t = sp.Rational(num, den)
            if kinds[i] == "trig":
                sub[sp.sin(x)] = 2 * t / (1 + t ** 2)
                sub[sp.cos(x)] = (1 - t ** 2) / (1 + t ** 2)
            else:
                sub[x] = t
        for j, s in enumerate(params):
            sub[s] = sp.Rational((p + 1) * (j + 3) * 7 + 2, (p + 1) * (j + 2) + 5)
        pts.append(sub)
        p += 1
    return pts, kinds


def _val(e, sub):
    """在取样点上精确求值（不化简原式，只对取样副本 trignorm）。"""
    v = sp.cancel(sp.expand(_trignorm(e).subs(sub)))
    if v.free_symbols:
        raise ValueError("取样后仍有自由符号 %s（表达式 %s）" % (v.free_symbols, e))
    return v


# ============================================================ 基独立性 + 常数线性关系
def _basis_rank(fields, X, n, pts):
    """把全部基矢在所有取样点的分量堆成矩阵，求**常数系数**下的秩。

    秩 < m  ⇔  存在非零**常数**组合 Σ c_k e_k ≡ 0（基在常数域上线性相关）。
    注意这与「逐点秩」不同：S² 的三个 Killing 场逐点秩只有 2，但常数域秩是 3。
    """
    m = len(fields)
    rows = []
    for sub in pts:
        for mu in range(n):
            rows.append([_val(fields[k][mu], sub) for k in range(m)])
    A = sp.Matrix(rows)
    return A, A.rank()


def _nullspace_relation(A, m):
    """从堆叠矩阵的零空间取一条**常数**线性关系，规范成整系数可读形式。

    用 rref 的「自由变量置 1」取解（纯有理数），不用 Matrix.nullspace()：
    后者会把基向量归一化成长度 1，带出平方根，无法还原成干净的整数系数。
    """
    try:
        R, piv = A.rref()
    except Exception:
        return None
    piv = list(piv)
    free = [c for c in range(m) if c not in piv]
    if not free:
        return None
    f = free[0]
    v = [S.Zero] * m
    v[f] = S.One
    for i, c in enumerate(piv):
        v[c] = -R[i, f]
    # 通分 → 整数 → 除公因子 → 首个非零项取正
    den = 1
    for c in v:
        den = sp.ilcm(den, sp.denom(sp.nsimplify(c)))
    ints = [sp.Integer(sp.nsimplify(c * den)) for c in v]
    g = 0
    for c in ints:
        g = sp.igcd(g, abs(int(c)))
    if g:
        ints = [c / g for c in ints]
    for c in ints:
        if c != 0:
            if c < 0:
                ints = [-x for x in ints]
            break
    return ints


def _fmt_relation(coefs):
    bits = []
    for k, c in enumerate(coefs):
        c = sp.nsimplify(c)
        if c == 0:
            continue
        if c == 1:
            t = "e_%d" % (k + 1)
        elif c == -1:
            t = "−e_%d" % (k + 1)
        else:
            t = "%s·e_%d" % (c, k + 1)
        bits.append(t)
    return " + ".join(bits).replace("+ −", "− ") + " = 0"


# ============================================================ 解 C（堆叠 + linsolve + 精确回代）
def _solve_const_coeffs(fields, br, X, n, m, pts, cache=None):
    """解「常数」c_k：Σ_k c_k e_k(p) = br(p)，对所有取样点 p 同时成立。

    先 sp.linear_eq_to_matrix 把方程整理成 (A, b)，再 sp.linsolve 在 QQ 上精确求解。
    返回 (coeffs, rank, reason)：无唯一解时 coeffs = None，reason 说明原因。
    cache 用来缓存「表达式在某点上的值」——55 对对易子会反复用到同一批基矢取值，
    _trignorm 不便宜，缓存后 Minkowski 从 ~6.7 s 降到 ~1 s。
    """
    def _v(e, sub):
        if cache is None:
            return _val(e, sub)
        key = (id(e), id(sub))
        if key not in cache:
            cache[key] = _val(e, sub)
        return cache[key]

    cs = sp.symbols("_c0:%d" % m)
    eqs = []
    for sub in pts:
        for mu in range(n):
            eq = sum(cs[k] * _v(fields[k][mu], sub) for k in range(m)) - _v(br[mu], sub)
            eqs.append(sp.expand(eq))
    A, b = sp.linear_eq_to_matrix(eqs, cs)
    r_a = A.rank()
    r_aug = A.row_join(b).rank()
    if r_aug > r_a:
        return None, r_a, ("方程组不相容：增广秩 %d > 系数秩 %d，"
                           "该对易子不在基的张成空间内" % (r_aug, r_a))
    if r_a < m:
        return None, r_a, "系数秩 %d < 基矢数 %d，解不唯一" % (r_a, m)
    sol = sp.linsolve((A, b), cs)
    if sol in (None, sp.EmptySet):
        return None, r_a, "linsolve 返回空集"
    lst = list(sol)
    if len(lst) != 1 or len(lst[0]) != m:
        return None, r_a, "linsolve 返回 %d 个解分支" % len(lst)
    if any(v.free_symbols & set(cs) for v in lst[0]):
        return None, r_a, "linsolve 返回参数化解（不唯一）"
    return [sp.nsimplify(v) for v in lst[0]], r_a, ""


# ============================================================ 核心：_gr_structure
def _gr_structure(g, ginv, X, fields, simp=True):
    """从一个给定基 {e_i} 算李代数结构常数 C^k_{ij}： [e_i, e_j] = Σ_k C^k_{ij} e_k。

    fields : list[list[expr]]，每个元素是长度 n 的**上指标**分量
    返回 dict：
        C        : {(k,i,j): expr}，k,i,j 均为 0 起的下标（全 m^3 项都有值）
        n        : 坐标维数
        dim      : 基矢个数 m
        indep    : 基在**常数系数**下是否线性无关
        anti     : 反对称性 C^k_{ij} = −C^k_{ji} 是否成立
        jacobi   : Jacobi 恒等式是否成立
        basis_rank : 堆叠矩阵的精确秩（< dim 即线性相关）
        lag_msg  : 人类可读的状态/诊断信息（维数、秩、耗时、失败原因）
        brackets : {(i,j): [分量]} 原始对易子，便于人工核对

    基不独立时**不抛异常**，而是返回 indep=False + 一条显式常数关系；
    由 _gr_structure_lines / CLI 把它当错误报出，绝不输出假的结构常数表。
    """
    t0 = time.perf_counter()
    n = len(X)
    fields = [[sp.sympify(c) for c in f] for f in fields]
    m = len(fields)

    if m == 0:
        raise ValueError("没有给基矢（fields 为空）")
    for idx, f in enumerate(fields):
        if len(f) != n:
            raise ValueError("第 %d 个矢量场给了 %d 个分量，但坐标维数 n = %d"
                             % (idx + 1, len(f), n))

    all_exprs = [e for f in fields for e in f]
    want = max(3, (m // max(n, 1)) + 3)
    pts, _kinds = _sample_points(all_exprs, X, need=want, max_tries=30)
    if len(pts) < 2:
        raise ValueError("无法生成足够的实数取样点（%d 个）" % len(pts))

    A, rank = _basis_rank(fields, X, n, pts)
    # 秩还没到 m 时补点重试（可能是取样点取少了，而不是真的相关）
    extra = 0
    while rank < m and len(pts) < want + 8 and extra < 8:
        extra += 1
        more, _ = _sample_points(all_exprs, X, need=len(pts) + 1, max_tries=60)
        if len(more) <= len(pts):
            break
        pts = more
        A, rank = _basis_rank(fields, X, n, pts)

    if rank < m:
        rel = _nullspace_relation(A, m)
        msg = ("基不是线性无关的：%d 个基矢在**常数系数**下秩只有 %d。"
               "此时 C^k_{ij} 不唯一，拒绝给出结构常数。"
               % (m, rank))
        if rel is not None:
            msg += "常数线性关系：" + _fmt_relation(rel)
        return {"C": {}, "n": n, "dim": m, "indep": False,
                "anti": False, "jacobi": False, "basis_rank": rank,
                "brackets": {}, "pts": len(pts),
                "lag_msg": msg + "（%.1f ms）" % ((time.perf_counter() - t0) * 1000)}

    # ---------------------------------------------------------------- 逐对算 C
    C, brackets, methods = {}, {}, set()
    _cache = {}
    for i in range(m):
        for j in range(i, m):
            br = _vs_bracket(fields[i], fields[j], X, n, simp)
            brackets[(i, j)] = br
            if all(_gr_simp(e) == 0 for e in br):
                for k in range(m):
                    C[(k, i, j)] = S.Zero
                continue
            sol, ar, why = _solve_const_coeffs(fields, br, X, n, m, pts, _cache)
            if sol is None:
                more, _ = _sample_points(all_exprs + br, X, need=len(pts) + 4,
                                         max_tries=80)
                if len(more) > len(pts):
                    pts = more
                    _cache = {}
                    sol, ar, why = _solve_const_coeffs(fields, br, X, n, m, pts, _cache)
            if sol is None:
                raise RuntimeError(
                    "第 (%d,%d) 对对易子无法展开在给定基上：%s" % (i + 1, j + 1, why))
            methods.add("linsolve/QQ")
            for k in range(m):
                C[(k, i, j)] = sol[k]

    # 反称的一侧置负（随后仍逐项精确核对）
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(m):
                C[(k, j, i)] = _gr_simp(-C[(k, i, j)])

    # ---------------------------------------------------------------- 精确回代
    bad = []
    for i in range(m):
        for j in range(m):
            br = brackets[(min(i, j), max(i, j))]
            if i > j:
                br = [_gr_simp(-e) for e in br]
            for mu in range(n):
                res = _gr_simp(br[mu] - sum(C[(k, i, j)] * fields[k][mu]
                                             for k in range(m)))
                if res != 0:
                    bad.append(((i, j, mu), res))
    if bad:
        raise RuntimeError(
            "精确回代失败：把解出的 C 代回 [e_i,e_j] 后仍有 %d 个非零残差，"
            "例如 [%d,%d] 的第 %d 分量残差为 %s —— 拒绝输出可疑结果"
            % (len(bad), bad[0][0][0] + 1, bad[0][0][1] + 1,
               bad[0][0][2] + 1, bad[0][1]))

    # ---------------------------------------------------------------- 反对称
    anti_bad = []
    for k in range(m):
        for i in range(m):
            for j in range(m):
                if _gr_simp(C[(k, i, j)] + C[(k, j, i)]) != 0:
                    anti_bad.append((k, i, j))
    anti = not anti_bad

    # ---------------------------------------------------------------- Jacobi（真算）
    # Σ_m ( C^m_{ij} C^k_{ml} + C^m_{jl} C^k_{mi} + C^m_{li} C^k_{mj} ) = 0
    jac_bad, nchk = [], 0
    for k in range(m):
        for i in range(m):
            for j in range(m):
                for l in range(m):
                    nchk += 1
                    s = S.Zero
                    for mm in range(m):
                        s += (C[(mm, i, j)] * C[(k, mm, l)]
                              + C[(mm, j, l)] * C[(k, mm, i)]
                              + C[(mm, l, i)] * C[(k, mm, j)])
                    if _gr_simp(s) != 0:
                        jac_bad.append((k, i, j, l))
    jacobi = not jac_bad

    ms = (time.perf_counter() - t0) * 1000
    lag = ("基 %d 个（n = %d），常数域秩 %d（堆叠 %d 个取样点），"
           "%d 对对易子用 %s 求解，精确回代全过；反对称 %s，Jacobi %s（检查 %d 组）；%.1f ms"
           % (m, n, rank, len(pts), m * (m + 1) // 2,
              "/".join(sorted(methods)) or "零判定",
              "PASS" if anti else "FAIL", "PASS" if jacobi else "FAIL", nchk, ms))
    return {"C": C, "n": n, "dim": m, "indep": True, "anti": anti,
            "jacobi": jacobi, "basis_rank": rank, "brackets": brackets,
            "pts": len(pts), "lag_msg": lag, "ms": round(ms, 1),
            "anti_bad": anti_bad, "jacobi_bad": jac_bad}


# ============================================================ 打印
def _gr_structure_lines(S):
    """把 _gr_structure 的结果渲染成打印用字符串列表。"""
    if not S.get("indep"):
        return ["李代数结构常数：基不独立 → FAIL",
                "  " + S.get("lag_msg", ""),
                "  （C 不唯一，未输出任何结构常数）"]

    m, n = S["dim"], S["n"]
    L = ["李代数结构常数 C^k_{ij}（约定 [e_i, e_j] = Σ_k C^k_{ij} e_k，n = %d）" % n,
         "  基矢 %d 个；常数域秩 %d → %s"
         % (m, S["basis_rank"], "线性无关 PASS" if S["basis_rank"] == m else "FAIL")]

    nz = [((k, i, j), v) for (k, i, j), v in S["C"].items()
          if _gr_simp(v) != 0 and i < j]
    L.append("  非零结构常数（只列 i < j，其余由反对称给出）：%d 项" % len(nz))
    if not nz:
        L.append("    （全部为零：该基对易封闭于阿贝尔李代数）")
    for (k, i, j), v in sorted(nz):
        L.append("    C^%d_{%d,%d} = %s" % (k + 1, i + 1, j + 1, v))

    L.append("  反对称 C^k_{ij} = −C^k_{ji} → %s（逐项核对 %d 项）"
             % ("PASS" if S["anti"] else "FAIL", m ** 3))
    if not S["anti"]:
        for t in S.get("anti_bad", [])[:5]:
            L.append("    FAIL 于 (k,i,j) = (%d,%d,%d)" % tuple(x + 1 for x in t))

    L.append("  Jacobi 恒等式 Σ_m(C^m_{ij}C^k_{ml} + C^m_{jl}C^k_{mi} + C^m_{li}C^k_{mj}) = 0"
             " → %s" % ("PASS" if S["jacobi"] else "FAIL"))
    if not S["jacobi"]:
        for t in S.get("jacobi_bad", [])[:5]:
            L.append("    FAIL 于 (k,i,j,l) = (%d,%d,%d,%d)" % tuple(x + 1 for x in t))
    L.append("  " + S.get("lag_msg", ""))
    return L


# ============================================================ c_tensor 分支（可粘贴）
def _gr_structure_branch(out, g, ginv, G, X, opt, n, simp):
    """对应 c_tensor 里的 `if op == "structure":` 分支体。

    --fields 用嵌套列表给出每个基矢的上指标分量，例如
        --fields "[[sin(phi),cot(theta)*cos(phi)],[-cos(phi),cot(theta)*sin(phi)],[0,-1]]"
    """
    spec = opt.get("fields")
    if spec is None or spec is True:
        raise ValueError('tensor structure 需要 --fields "[[e1^0,..],[e2^0,..],..]"'
                         '（每个基矢给 n 个上指标分量）')
    raw = _parse(str(spec))
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("--fields 必须是嵌套列表：[ [..], [..], .. ]")
    fields = []
    for f in raw:
        if not isinstance(f, (list, tuple)):
            raise ValueError("--fields 的每个基矢必须是列表，收到 %r" % (f,))
        fields.append([sp.sympify(c) for c in f])

    St = _gr_structure(g, ginv, X, fields, simp)
    lines = _gr_structure_lines(St)
    if not St["indep"]:
        # 基不独立 → 结构常数不唯一：按错误上报，而不是打印一张假表
        if out.as_json:
            return out.finish(ok=False, error=St["lag_msg"],
                              extra={"indep": False, "basis_rank": St["basis_rank"]})
        print("\n".join(lines))
        _print_timing(out)
        return 1

    ok = St["anti"] and St["jacobi"]
    if out.as_json:
        return out.finish("PASS" if ok else "FAIL", note=St["lag_msg"], extra={
            "dim": St["dim"], "n": St["n"], "indep": True,
            "anti": St["anti"], "jacobi": St["jacobi"],
            "C": {"%d,%d,%d" % (k + 1, i + 1, j + 1): str(v)
                  for (k, i, j), v in St["C"].items() if v != 0}})
    print("\n".join(lines))
    _print_timing(out)
    return 0 if ok else 1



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




def _sparse_ricci(G, X, n):
    """R_sigma_nu = ∂_ρΓ^ρ_νσ − ∂_νΓ^ρ_ρσ + Γ^ρ_ρλΓ^λ_νσ − Γ^ρ_νλΓ^λ_ρσ
    直接缩并，不经过 4 阶 Riemann；不做化简。"""
    Ric = [[S.Zero] * n for _ in range(n)]
    for sig in range(n):
        for nu in range(sig, n):
            s = S.Zero
            for rho in range(n):
                s += sp.diff(G[rho][nu][sig], X[rho])
                s -= sp.diff(G[rho][rho][sig], X[nu])
                for lam in range(n):
                    s += G[rho][rho][lam] * G[lam][nu][sig]
                    s -= G[rho][nu][lam] * G[lam][rho][sig]
            Ric[sig][nu] = Ric[nu][sig] = s
    return Ric


def _sparse_trig(A, X):
    """把 sin(x)/cos(x) 提成独立符号，返回 (替换后的表达式, 符号对, 关系列表)。"""
    pairs, subs, rels = [], {}, []
    for x in X:
        sn, cs = sp.sin(x), sp.cos(x)
        if not (A.has(sn) or A.has(cs)):
            continue
        s = sp.Symbol("_mk_s_%s" % x)
        c = sp.Symbol("_mk_c_%s" % x)
        subs[sn], subs[cs] = s, c
        pairs.append((s, c))
        rels.append(s**2 + c**2 - 1)
    return (A.subs(subs) if subs else A), pairs, rels


def _sparse_reduce(A, pairs, rels):
    """对 A 的分子做理想约化。余式 0 → A ≡ 0（严格证明）；否则返回约化后的有理式。"""
    num, den = sp.fraction(sp.together(A))
    if num == 0:
        return S.Zero, True, "分子本身为 0"
    if not rels:
        v = sp.cancel(sp.together(A))
        return v, (v == 0), "无三角坐标，直接 cancel"
    gens = [q for pair in pairs for q in pair]
    try:
        # 必须显式给系数域：不指定时 SymPy 会把 s/c 也塞进域里，
        # 在含 r,a,M 的分子上抛 CoercionFailed（探针 V/VI/VII 实测）。
        others = sorted([q for q in num.free_symbols if q not in set(gens)],
                        key=str)
        domain = sp.ZZ[others] if others else sp.ZZ
        gb = sp.groebner(rels, *gens, order="lex", domain=domain)
        _, rem = gb.reduce(num)
    except Exception as e:
        return sp.cancel(sp.together(A)), False, ("Groebner 不可用(%s)，"
                         "退回 cancel；s/c 未用 s²+c²=1 约化，结果不可信" % type(e).__name__)
    if rem == 0:
        return S.Zero, True, "分子 ∈ ⟨s²+c²−1⟩，严格符号证明 R≡0"
    v = sp.cancel(sp.together(rem / den))
    return v, (v == 0), "余式非 0，返回约化后的 R"


def _gr_sparse_scalar(g, ginv, X):
    """`--sparse` 的标量曲率。返回 dict(R, proof, note, ms, nterms, ops)。"""
    t0 = time.perf_counter()
    n = len(X)
    G = _gr_christoffel2(g, ginv, X, False)
    Ric = _sparse_ricci(G, X, n)
    acc, nterms = S.Zero, 0
    for i in range(n):
        for j in range(n):
            if ginv[i, j] == 0:
                continue
            acc += sp.cancel(sp.together(ginv[i, j] * Ric[i][j]))
            nterms += 1
    ops = sp.count_ops(acc)
    A, pairs, rels = _sparse_trig(acc, X)
    R, zero, proof = _sparse_reduce(A, pairs, rels)
    return {"R": R, "zero": zero, "proof": proof, "note": "",
            "ms": (time.perf_counter() - t0) * 1000,
            "nterms": nterms, "ops": ops, "ntrig": len(pairs)}



_DBG = bool(__import__("os").environ.get("FORMS_DEBUG"))


# =====================================================================
# 可原样粘回 mathkit.py 的核心函数块
# =====================================================================

def _form_perm_sign(seq):
    """序列 seq（互异整数）排成升序所需置换的符号 (+1/-1)，即逆序数的奇偶。"""
    inv = 0
    L = len(seq)
    for a in range(L):
        for b in range(a + 1, L):
            if seq[a] > seq[b]:
                inv += 1
    return -1 if (inv % 2) else 1


def _form_complement(I, n):
    """I（严格递增元组）在 {0..n-1} 中的补集，升序 tuple。"""
    s = set(I)
    return tuple(i for i in range(n) if i not in s)


def _form_minor(M, I, J):
    """det M[I,J]：行按 I、列按 J 取子式的行列式。p=0（空 I/J）时为 1。"""
    if not I:
        return S.One
    return sp.Matrix(len(I), len(J), lambda a, b: M[I[a], J[b]]).det()


def _form_add(*forms, simp=True):
    """逐分量相加若干形式；simp=True 时对和再化简并丢掉零分量。"""
    out = {}
    for F in forms:
        for k, v in F.items():
            out[k] = out.get(k, S.Zero) + v
    if simp:
        out = {k: _gr_simp(v) for k, v in out.items()}
    return {k: v for k, v in out.items() if v != 0}


def _form_wedge(A, B, p, q, n, simp=True):
    """p-形式 A ∧ q-形式 B → (p+q)-形式 dict（严格递增元组 → 分量）。

    标准张量公式
        (A∧B)_{i_1..i_{p+q}} = 1/(p!q!) Σ_{σ∈S_{p+q}} sgn(σ) A_{...} B_{...}
    里的 1/(p!q!) 在「严格递增元组」表示下**等价于 shuffle 拆分求和**：
    把 (p+q)-指标集 I 拆成 J（给 A，|J|=p，升序）与 K=I\\J（给 B，升序），
        (A∧B)_I = Σ_{J⊂I,|J|=p} sgn(J++K) · A_J · B_K
    其中 sgn(J++K) 是把拼接 (J 后接 K) 排成升序 I 的置换符号。
    证明：对固定拆分 (J,K)，σ 在 J 的 p! 个排列与 K 的 q! 个排列上共 p!q! 项，
    每项 sgn(σ)·A_{perm J}·B_{perm K} = sgn(σ)²·A_J·B_K（A,B 全反称），
    求和后 1/(p!q!)·p!q! 恰好抵消，只剩拼接排序的符号 —— **不要再另乘 1/(p!q!)**。
    J,K 元素互异（I 无重复）；若 A_J 或 B_K 为 0 则该项自动为 0。
    p+q>n 时无合法 (p+q)-形式，返回 {}（零）。
    """
    r = p + q
    if r > n or not A or not B:
        return {}
    out = {}
    for I in itertools.combinations(range(n), r):
        v = S.Zero
        for J in itertools.combinations(I, p):
            K = tuple(i for i in I if i not in J)
            a = A.get(J, S.Zero)
            b = B.get(K, S.Zero)
            if a == 0 or b == 0:
                continue
            v += _form_perm_sign(tuple(J) + K) * a * b
        v = _gr_simp(v) if simp else v
        if v != 0:
            out[I] = v
    return out


def _form_d(A, p, X, n, simp=True):
    """外微分：p-形式 A → (p+1)-形式。

        (dA)_{i_0..i_p} = Σ_{k=0}^{p} (−1)^k ∂_{i_k} A_{i_0..î_k..i_p}

    A 的分量按严格递增元组存；从升序 I 去掉 i_k 后仍是升序，正好是 A 的键。
    （严格递增元组分量 = 全反称张量在该升序指标顺序上的分量，故无需额外因子；
     外层 (p+1)∂_{[...]} 展开正是这个 Σ(−1)^k，不含 1/(p+1) 之类系数。）
    p+1>n 时返回 {}（零）。
    """
    if p + 1 > n:
        return {}
    out = {}
    for I in itertools.combinations(range(n), p + 1):
        v = S.Zero
        for k in range(p + 1):
            J = I[:k] + I[k + 1:]
            a = A.get(J, S.Zero)
            if a == 0:
                continue
            v += (-1) ** k * sp.diff(a, X[I[k]])
        v = _gr_simp(v) if simp else v
        if v != 0:
            out[I] = v
    return out


def _form_hodge(A, p, g, ginv, X, n, simp=True):
    """Hodge 星：p-形式 → (n−p)-形式。

    ★ 约定（与 ⋆⋆ 自检一致，务必照此理解）
      · 定向：vol = √|det g| · dx^0∧dx^1∧…∧dx^{n-1} 取正（坐标顺序即正向）；
        Levi-Civita **符号** ε_{0,1,…,n-1} = +1。
      · 号差：s = g 的负特征值个数，sign(det g) = (−1)^s。
        闵可夫斯基 −+++ → s=1；全正欧氏 → s=0。
      · 分量公式（ε 为 LC 符号，α^{μ...} 为 A 把 p 个指标全升上去的分量）：
            (⋆α)_{ν_1…ν_{n-p}} = (√|det g| / p!) α^{μ_1…μ_p} ε_{μ_1…μ_p ν_1…ν_{n-p}}
        用严格递增元组可化简成「补集一行」形式（推导见交付说明）：
            (⋆A)_K = V · ε_{I,K} · A^I
              K = 输出严格递增 (n−p)-元组；I = K 在 {0..n-1} 的补集（升序 p-元组）；
              ε_{I,K} = 把拼接 (I 后接 K) 排成 (0..n-1) 的置换符号；
              V = √|det g|；
              A^I = Σ_{J 为全部升序 p-元组} det(g^{i_a j_b}) · A_J
                    （这是把 A 的 p 个指标全升上去；g 对角时只剩 J=I 那一项）。
      · 由上述约定可证 ⋆⋆A = (−1)^{p(n−p)+s} A。注意 s 只以奇偶出现，
        即 (−1)^s = sign(det g)，故预期号无需显式求特征值即可给出。

    ★ ½ 与 √|det g| 的说明：本函数保留 V=√|det g| 为符号量（对曲的/非平坦
      度规会含 Abs(...)/sqrt(...) 因子）。验收在平坦度规（V=1）上做 ⋆⋆ 逐分量
      对账；弯度规下 V 保持符号形式这一点在结尾「如实说明」里点明。
    """
    detg = sp.factor(g.det())
    V = sp.sqrt(sp.Abs(detg))
    Js = list(itertools.combinations(range(n), p))        # 全部升序 p-元组
    out = {}
    for K in itertools.combinations(range(n), n - p):
        I = _form_complement(K, n)
        eps = _form_perm_sign(tuple(I) + tuple(K))
        raised = S.Zero
        for J in Js:
            a = A.get(J, S.Zero)
            if a == 0:
                continue
            raised += _form_minor(ginv, I, J) * a
        v = V * eps * raised
        v = _gr_simp(v) if simp else v
        if v != 0:
            out[K] = v
    return out


def _form_cartan(g, ginv, X, simp=True):
    """坐标基下的 Cartan 结构方程，并与 _gr_riemann（即 `tensor riemann`）逐分量对账。

    联络 1-形式（坐标基）
        ω^μ_ν = Γ^μ_{νλ} dx^λ ,  Γ 取自 _gr_christoffel2（G[mu][nu][lam] = Γ^μ_{νλ}）。
    曲率 2-形式（嘉当第二结构方程，定理 5-7-2 / 式 5-7-8）
        Ω^μ_ν = dω^μ_ν + ω^μ_λ ∧ ω^λ_ν 。

    ★ ½ 因子怎么处理（本项最关键，写清楚）
      教材式(5-7-10)：Ω^μ_ν = ½ R^μ_{νρσ} dx^ρ ∧ dx^σ（ρ,σ 用 Einstein 求和，
      遍历**全部**有序对）。由于 Riemann 在后一对指标反称 R^μ_{νρσ}=−R^μ_{νσρ}，
      对固定的 ρ<σ：
        ½(R^μ_{νρσ} dx^ρ∧dx^σ + R^μ_{νσρ} dx^σ∧dx^ρ)
          = ½(R^μ_{νρσ} dx^ρ∧dx^σ + (−R^μ_{νρσ})(−dx^ρ∧dx^σ))
          = R^μ_{νρσ} dx^ρ∧dx^σ .
      即：**在「严格递增元组」表示里，Ω^μ_ν 的 (ρ<σ) 分量就等于 R^μ_{νρσ}，
      没有额外的 ½**。本函数直接按 dω+ω∧ω 算出 Ω，再与 _gr_riemann 的
      R[mu][nu][rho][sigma]（= R^μ_{νρσ}）逐项比较；½ 只体现在「全有序对求和」的
      写法里，不影响严格递增分量的数值。

    ★ 为什么这个对账不是恒真、但也不是假对账
      _gr_riemann 走的是张量公式 ∂_μΓ^ρ_{νσ}−∂_νΓ^ρ_{μσ}+ΓΓ−ΓΓ（直接对 Γ 求导乘积）；
      本函数走的是形式链 dω（=∂_ρ ω_σ−∂_σ ω_ρ）与 ω∧ω（=ΓΓ−ΓΓ 的 shuffle 求和）。
      两者共用同一个 Γ，但**是完全不同的代码路径**；楔积/外微分的符号与组合系数
      只要有错，逐分量就会不一致。因此它能真正检验 forms 代数实现是否正确。
      代数上可证（Γ^λ_{μν} 对下指标对称）：
        Ω^μ_{νρσ} = ∂_ρΓ^μ_{νσ} − ∂_σΓ^μ_{νρ} + Γ^μ_{ρλ}Γ^λ_{νσ} − Γ^μ_{σλ}Γ^λ_{νρ}
                   = R^μ_{νρσ} .

    返回 (Omega, recon)：
      Omega : {(mu,nu): 2-form dict}，曲率 2-形式；
      recon : 对账结果 dict，含 omega（联络 1-形式，供 Bianchi 用）、riemann（R 数组）、
              checks（逐分量比对列表）、n_total/n_pass/n_fail/all_pass、note。
    """
    n = len(X)
    G = _gr_christoffel2(g, ginv, X, simp)

    # (a) 联络 1-形式 ω^μ_ν = Γ^μ_{νλ} dx^λ
    omega = {}
    for mu in range(n):
        for nu in range(n):
            omega[(mu, nu)] = {(lam,): G[mu][nu][lam] for lam in range(n)}

    # (b) 曲率 2-形式 Ω^μ_ν = dω^μ_ν + Σ_λ ω^μ_λ ∧ ω^λ_ν
    Omega = {}
    for mu in range(n):
        for nu in range(n):
            term = _form_d(omega[(mu, nu)], 1, X, n, simp)
            wedge_terms = []
            for lam in range(n):
                wedge_terms.append(
                    _form_wedge(omega[(mu, lam)], omega[(lam, nu)], 1, 1, n, simp))
            Omega[(mu, nu)] = _form_add(term, *wedge_terms, simp=simp)

    # (c) 与 _gr_riemann 逐分量对账
    R = _gr_riemann(G, X, simp)          # R[rho][sig][mu][nu] = R^rho_{sig mu nu}
    Rflat = _gr_flat(R, n, 4)            # 与 `tensor riemann` 的 {(a,b,c,d):expr} 同形
    checks = []
    for mu in range(n):
        for nu in range(n):
            for rho, sig in itertools.combinations(range(n), 2):   # 只取 ρ<σ（独立分量）
                om = Omega[(mu, nu)].get((rho, sig), S.Zero)
                rv = R[mu][nu][rho][sig]          # = Rflat[(mu,nu,rho,sig)]
                diff = _gr_simp(om - rv) if simp else (om - rv)
                if diff != 0 and simp:            # 兜底：再试 simplify/trigsimp
                    for f in (sp.simplify, lambda z: sp.trigsimp(z.rewrite(sp.sin))):
                        try:
                            if f(om - rv) == 0:
                                diff = S.Zero
                                break
                        except Exception:
                            pass
                checks.append({
                    "mu": mu, "nu": nu, "rho": rho, "sig": sig,
                    "Omega": om, "R": rv, "diff": diff, "ok": (diff == 0),
                })
    n_pass = sum(1 for c in checks if c["ok"])
    n_fail = len(checks) - n_pass
    recon = {
        "omega": omega,
        "riemann": R,
        "riemann_flat": Rflat,
        "checks": checks,
        "n_total": len(checks),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "all_pass": (n_fail == 0),
        "note": ("½ 因子：Ω^μ_ν=½R^μ_{νρσ}dx^ρ∧dx^σ（全有序对求和）；"
                 "严格递增分量 (ρ<σ) 恰为 R^μ_{νρσ}，无额外 ½；"
                 "Ω 由 dω+ω∧ω 算出，R 由 ∂Γ+ΓΓ 算出，两条独立代码路径逐项对比"),
    }
    return Omega, recon


def _form_str(F, X, show_all=False):
    """单个 p-形式 dict → 可读表达式字符串。"""
    if not F:
        return "0"
    items = sorted(F.items())
    if not show_all:
        items = [(k, v) for k, v in items if v != 0]
    if not items:
        return "0"
    parts = []
    for idx, v in items:
        if not idx:                                   # 0-形式
            parts.append("(%s)" % v)
        else:
            basis = "∧".join("d%s" % X[i] for i in idx)
            parts.append("(%s)·%s" % (v, basis))
    return " + ".join(parts)


def _form_lines(R, X, show_all=False):
    """把形式 / 形式族 / _form_cartan 结果渲染成打印用字符串列表。

    R 可为：
      · 单个形式 dict {():f} 或 {(i,..):expr}；
      · 形式族 dict {(mu,nu): form_dict}（即 _form_cartan 的 Omega）；
      · (Omega, recon) 元组：额外打印对账汇总；
      · {'omega':..,'Omega':..,'recon':..} 形态的结果 dict。
    """
    lines = []
    if R is None:
        return ["（无结果）"]
    recon = None
    if isinstance(R, tuple) and len(R) == 2 and isinstance(R[1], dict) \
            and "checks" in R[1]:
        R, recon = R[0], R[1]
    if isinstance(R, dict) and "Omega" in R and "recon" in R:
        recon = R["recon"]
        R = R["Omega"]

    is_family = bool(R) and all(isinstance(v, dict) for v in R.values())
    if is_family:
        total_nz = 0
        total = 0
        for key in sorted(R):
            F = R[key]
            nz = sum(1 for v in F.values() if v != 0)
            total_nz += nz
            total += len(F)
            tag = ("Ω^%s_%s" % (key[0], key[1])) if len(key) == 2 else ("Ω%s" % (key,))
            lines.append("  %-8s 非零 %d/%d : %s"
                         % (tag, nz, len(F), _form_str(F, X, show_all)))
            if show_all:
                for idx in sorted(F):
                    lines.append("      [%s] = %s"
                                 % (",".join(map(str, idx)), F[idx]))
        lines.append("  合计：非零 %d / 独立分量 %d" % (total_nz, total))
    else:
        nz = sum(1 for v in R.values() if v != 0)
        lines.append("p-形式：非零 %d / %d : %s"
                     % (nz, len(R), _form_str(R, X, show_all)))
        if show_all:
            for idx in sorted(R):
                lines.append("  [%s] = %s" % (",".join(map(str, idx)), R[idx]))

    if recon is not None:
        lines.append("  对账 Cartan Ω^μ_ν  vs  tensor riemann R^μ_{νρσ}："
                     "%d/%d 项相等，%d 项不符 → %s"
                     % (recon["n_pass"], recon["n_total"], recon["n_fail"],
                        "PASS" if recon["all_pass"] else "FAIL"))
        if recon["n_fail"]:
            for c in recon["checks"]:
                if not c["ok"]:
                    lines.append("    ✗ [%d,%d|%d,%d] Ω=%s  R=%s  diff=%s"
                                 % (c["mu"], c["nu"], c["rho"], c["sig"],
                                    c["Omega"], c["R"], c["diff"]))
    return lines


# =====================================================================
# 原型专用：验收辅助（不属于「粘回 mathkit.py」的核心块）



# 符号约定（重要，交付说明以此为准）
# ----------------------------------------------------------------------------
# 类光标架：[l, n, m, mb]（四个**上指标**矢量），号差 −+++，内积用 g_ab V^a W^b
#   l·n = −1, m·mb = +1，其余为 0；四者皆类光。
# 书式编号映射（书 8-7-2）：1=m, 2=mb, 3=l, 4=n(=书的 k)。
# Ψ_i 按书式(8-7-10) 取 5 个 Weyl 分量，再乘整体符号 _NP_PSI_SIGN。
#
# _NP_PSI_SIGN 是**相对书式原样**的整体符号，用验收 1（Schwarzschild
# Ψ2 = −M/r³）标定。实跑结果（见 `python p1_np.py diag`）：
#   · 书式(8-7-10)原样 → Ψ2 = −M/r³  ⇒ 标定为 +1（**无需任何翻转**）
#   · 标准 NP 定义 Ψ2=−C_{lm mb n}（前导负号）→ +M/r³，与书式差整体负号
#   · l,n 互换 / m,mb 互换 / prime 全互换均不改变 Ψ2（boost 权 0）
# 故：mathkit._gr_riemann 的 Riemann 号差与梁灿彬书一致，书式定义本身即给出
# −M/r³；若误用「标准 NP 前导负号」定义（或 Chandrasekhar 的 Riemann 号差），
# 才需要乘 −1。详见文件末尾 CONVENTION 与交付说明。
# ============================================================================
_NP_PSI_SIGN = 1

CONVENTION = (
    "Ψ_i = _NP_PSI_SIGN · {C_4141, C_4341, (C_4343−C_4312)/2, C_3432, C_3232}，"
    "编号 1=m,2=mb,3=l,4=n（书 8-7-2/8-7-10）；Riemann 用 mathkit._gr_riemann "
    "约定 R^ρ_σμν=∂_μΓ^ρ_νσ−∂_νΓ^ρ_μσ+Γ^ρ_μλΓ^λ_νσ−Γ^ρ_νλΓ^λ_μσ，"
    "Weyl 用书 3-4-14（=mathkit._gr_weyl 降第一指标）。"
)


# ============================================================ 核心 1：_np_tetrad
def _np_tetrad(g, ginv, X, spec=None, simp=True):
    """返回类光标架 [l, n, m, mb]，每个元素是 n 个**上指标**分量（号差 −+++）。

    spec=None：只对**对角度规**自动构造。先造正交归一标架（上指标）
        ê_0 = sqrt(−g^00) ∂_0        (g(ê_0,ê_0)=−1)
        ê_i = sqrt( g^ii) ∂_i        (g(ê_i,ê_i)=+1, i=1,2,3)
    再组合（与书式 8-7-1/8-7-2 只差一个空间 SO(3) 真旋转，行列式 +1，
    故 m 仍是书的 m 而不是 m̄，ψ2 不受影响）：
        l  = (ê_0 + ê_1)/√2,   n = (ê_0 − ê_1)/√2
        m  = (ê_2 + I ê_3)/√2, mb = (ê_2 − I ê_3)/√2 = conj(m)（度规取实）
    于是 l·n=−1, m·mb=+1，其余内积为 0，四者皆类光。

    注：用 ginv 的对角元开方，等价于 1/sqrt(|g_μμ|)，避免显式倒数；
        (sqrt(g^ii))² = g^ii，故 g_ii·g^ii = 1，归一化自动成立。

    spec 非空：字符串 "l;n;m;mb"，4 行各 n 个上指标分量（逗号分隔），直接采用。
    最后逐项验证零性/归一化/正交，不满足即 ValueError，绝不静默继续。
    """
    n = len(X)
    if n != 4:
        raise ValueError("NP 形式只支持 4 维时空，收到 n=%d" % n)

    if isinstance(spec, str) and spec.strip():
        rows = [r for r in spec.split(";") if r.strip()]
        if len(rows) != 4:
            raise ValueError("--tetrad 需要 4 行（l;n;m;mb），收到 %d 行" % len(rows))
        tetrad = []
        for r in rows:
            vals = [_parse(v) for v in _split(r.strip())]
            if len(vals) != n:
                raise ValueError("标架每行需 %d 个上指标分量，收到 %d 个（行=%r）"
                                 % (n, len(vals), r))
            tetrad.append([_gr_simp(v) if simp else v for v in vals])
    elif isinstance(spec, (list, tuple)) and len(spec) == 4:
        tetrad = []
        for row in spec:
            vals = [sp.sympify(v) for v in row]
            if len(vals) != n:
                raise ValueError("标架每行需 %d 个上指标分量，收到 %d 个"
                                 % (n, len(vals)))
            tetrad.append([_gr_simp(v) if simp else v for v in vals])
    else:
        off = [(i, j) for i in range(n) for j in range(n)
               if i != j and _gr_simp(g[i, j]) != 0]
        if off:
            raise ValueError("自动标架只对**对角度规**有效；g 有非零非对角元 %s，"
                             "请用 --tetrad 显式给出 4 个类光矢量" % off[:4])
        e = []
        for mu in range(n):
            row = [S.Zero] * n
            row[mu] = sp.sqrt(-ginv[0, 0]) if mu == 0 else sp.sqrt(ginv[mu, mu])
            e.append(row)
        r2 = sp.sqrt(2)
        l = [_gr_simp((e[0][a] + e[1][a]) / r2) for a in range(n)]
        nn = [_gr_simp((e[0][a] - e[1][a]) / r2) for a in range(n)]
        mm = [_gr_simp((e[2][a] + sp.I * e[3][a]) / r2) for a in range(n)]
        mb = [_gr_simp((e[2][a] - sp.I * e[3][a]) / r2) for a in range(n)]
        tetrad = [l, nn, mm, mb]

    # ---- 验证：目标内积矩阵（行/列 = l,n,m,mb）----
    tgt = ((0, -1, 0, 0),
           (-1, 0, 0, 0),
           (0, 0, 0, 1),
           (0, 0, 1, 0))
    names = ("l", "n", "m", "mb")

    def _ip(v, w):
        raw = sum(g[a, b] * v[a] * w[b] for a in range(n) for b in range(n))
        # sqrt 场合 cancel 未必够，simplify 兜底
        return sp.simplify(_gr_simp(raw))

    bad = []
    for i in range(4):
        for j in range(4):
            val = _ip(tetrad[i], tetrad[j])
            exp = S(tgt[i][j])
            if sp.simplify(val - exp) != 0:
                bad.append((names[i], names[j], val, exp))
    if bad:
        raise ValueError("类光标架归一化/正交/零性验证失败：\n" + "\n".join(
            "  %s·%s = %s（应为 %s）" % b for b in bad))
    return tetrad


# ============================================================ 核心 2：_np_psi
def _np_psi(g, ginv, X, tetrad=None, simp=True):
    """算 5 个 Weyl 标量 Ψ0..Ψ4。

    路径（全在**坐标基底**做，便于无迹自检）：
      Γ^a_bc   = _gr_christoffel2
      R^ρ_σμν  = _gr_riemann(G,X)     # 键序 [ρ][σ][μ][ν]，第一指标在上
      R_{abcd} = g_{aρ} R^ρ_{bcd}     # 全下指标（a=α, b=σ, c=μ, d=ν）
      R_{bd}   = _gr_ricci,  R = g^{bd} R_{bd}
      Weyl（n=4，书 3-4-14 = mathkit._gr_weyl 降第一指标）：
        C_abcd = R_abcd
                 − ½[(g_ac R_db − g_ad R_cb) − (g_bc R_da − g_bd R_ca)]
                 + (R/6)(g_ac g_db − g_ad g_cb)
      利用 C_abcd=−C_bacd=−C_abdc=C_cdab 只算 21 个独立分量再对称填充。
      无迹自检：g^{ac} C_abcd = 0（16 个 (b,d) 分量逐个真算，不是空打印）。
      投影到类光标架：C_{μνρσ}=C_abcd (e_μ)^a (e_ν)^b (e_ρ)^c (e_σ)^d，
      编号书 8-7-2：1=m, 2=mb, 3=l, 4=n。
    """
    n = len(X)
    if n != 4:
        raise ValueError("NP 形式只支持 4 维时空，收到 n=%d" % n)
    t0 = time.perf_counter()
    if tetrad is None:
        tetrad = _np_tetrad(g, ginv, X, None, simp)

    def _clean(e):
        if e == 0:
            return S.Zero
        v = _gr_simp(e)
        if v == 0:
            return S.Zero
        try:
            w = sp.simplify(v)
            if w != 0 and sp.count_ops(w) < sp.count_ops(v):
                v = w
        except Exception:
            pass
        return v

    def _is0(e):
        if e == 0:
            return True
        try:
            return sp.simplify(e) == 0
        except Exception:
            return False

    # 1) Christoffel → R^ρ_σμν → 全下指标 R_abcd
    G = _gr_christoffel2(g, ginv, X, simp)
    Rup = _gr_riemann(G, X, simp)                    # R[ρ][σ][μ][ν]
    Rl = [[[[S.Zero] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    Rl[a][b][c][d] = sum(g[a, e] * Rup[e][b][c][d]
                                         for e in range(n))
    Ric = _gr_ricci(Rup, n, simp)
    Rs = _gr_simp(sum(ginv[i, j] * Ric[i][j]
                      for i in range(n) for j in range(n)))

    # 2) Weyl 全下指标
    def _rawC(a, b, c, d):
        v = Rl[a][b][c][d]
        v -= S.Half * (g[a, c] * Ric[d][b] - g[a, d] * Ric[c][b]
                       - g[b, c] * Ric[d][a] + g[b, d] * Ric[c][a])
        v += Rs / 6 * (g[a, c] * g[d, b] - g[a, d] * g[c, b])
        return v

    Cw = [[[[S.Zero] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    for i, (a, b) in enumerate(pairs):
        for (c, d) in pairs[i:]:
            v = _gr_simp(_rawC(a, b, c, d)) if simp else _rawC(a, b, c, d)
            for (aa, bb, s1) in ((a, b, S.One), (b, a, -S.One)):
                for (cc, dd, s2) in ((c, d, S.One), (d, c, -S.One)):
                    Cw[aa][bb][cc][dd] = s1 * s2 * v
                    Cw[cc][dd][aa][bb] = s1 * s2 * v

    # 3) 无迹自检：g^{ac} C_abcd = 0（真算 16 个分量）
    trace = {}
    for b in range(n):
        for d in range(n):
            t = sum(ginv[a, c] * Cw[a][b][c][d]
                    for a in range(n) for c in range(n))
            trace[(b, d)] = _gr_simp(t) if simp else t
    trace_nonzero = {k: v for k, v in trace.items() if not _is0(v)}
    traceless = not trace_nonzero

    # 4) 投影到类光标架
    def _proj(i, j, k, ell):
        s = S.Zero
        for a in range(n):
            va = tetrad[i][a]
            if va == 0:
                continue
            for b in range(n):
                vb = tetrad[j][b]
                if vb == 0:
                    continue
                for c in range(n):
                    vc = tetrad[k][c]
                    if vc == 0:
                        continue
                    for d in range(n):
                        vd = tetrad[ell][d]
                        if vd == 0:
                            continue
                        term = va * vb * vc * vd * Cw[a][b][c][d]
                        if term != 0:
                            s += term
        return _clean(s) if simp else s

    # 书 8-7-2 编号 → 本函数 tetrad 下标（0=l,1=n,2=m,3=mb）
    B = {1: 2, 2: 3, 3: 0, 4: 1}

    def _Cb(p, q, r, s):
        return _proj(B[p], B[q], B[r], B[s])

    # 书 8-7-10
    raw = {
        "Psi0": _Cb(4, 1, 4, 1),
        "Psi1": _Cb(4, 3, 4, 1),
        "Psi2": (_Cb(4, 3, 4, 3) - _Cb(4, 3, 1, 2)) / 2,
        "Psi3": _Cb(3, 4, 3, 2),
        "Psi4": _Cb(3, 2, 3, 2),
    }
    psi = {k: _clean(_NP_PSI_SIGN * v) for k, v in raw.items()}

    # 5) 最简 Petrov 判据（不伪装成完整分类器）
    nz = [k for k in ("Psi0", "Psi1", "Psi2", "Psi3", "Psi4")
          if not _is0(psi[k])]
    if not nz:
        petrov = "O（共形平直，Weyl=0）"
    elif nz == ["Psi2"]:
        petrov = "D（仅 Ψ2≠0，两个二重主类光方向）"
    else:
        petrov = ("需人工判型（本实现只给最简判据：全零→O / 仅 Ψ2≠0→D；"
                  "未实现基于 Ψ_i 零点重数的完整 Petrov 分类）")

    # 标架内积实际数值（供验收贴出）
    inner = {}
    for i in range(4):
        for j in range(4):
            inner[(i, j)] = sp.simplify(_gr_simp(sum(
                g[a, b] * tetrad[i][a] * tetrad[j][b]
                for a in range(n) for b in range(n))))

    P = dict(psi)
    P.update({
        "tetrad": tetrad,
        "traceless": traceless,
        "trace": trace,
        "trace_nonzero": trace_nonzero,
        "petrov": petrov,
        "lag_msg": ("整体符号由 Schwarzschild Ψ2=−M/r³ 标定；完整 Petrov 分类未实现"
                    if nz and nz != ["Psi2"] else
                    "整体符号由 Schwarzschild Ψ2=−M/r³ 标定"),
        "convention": CONVENTION + "  最终 _NP_PSI_SIGN = %+d" % _NP_PSI_SIGN,
        "psi_raw": raw,
        "_Cw": Cw,
        "_Rup": Rup,
        "_Ric": Ric,
        "_Rs": Rs,
        "_inner": inner,
        "ms": (time.perf_counter() - t0) * 1000,
    })
    return P


# ============================================================ 核心 3：_np_lines
def _np_lines(P):
    """打印用字符串列表。"""
    lines = ["Newman–Penrose Weyl 标量 Ψ0..Ψ4（书 §8.7 式 8-7-10）"]
    lines.append("  " + P["convention"])
    for k in ("Psi0", "Psi1", "Psi2", "Psi3", "Psi4"):
        lines.append("  %s = %s" % (k, P[k]))
    lines.append("  Petrov 型：%s" % P["petrov"])
    lines.append("  Weyl 无迹 g^{ac}C_abcd = 0：%s"
                 % ("PASS（16 个分量逐个真算全为 0）" if P["traceless"]
                    else "FAIL（%d 个非零）" % len(P["trace_nonzero"])))
    if P.get("lag_msg"):
        lines.append("  注：%s" % P["lag_msg"])
    return lines


# ============================================================ c_tensor 分支（可粘贴）
def _np_branch(out, g, ginv, X, opt, n, simp):
    """对应 c_tensor 里的 `if op == "np":` 分支体（GR_OPS 加 "np"）。"""
    ts = opt.get("tetrad")
    if ts is True:
        raise ValueError('--tetrad 需要取值，如 --tetrad '
                         '"l0,l1,l2,l3; n0,n1,n2,n3; m0,m1,m2,m3; mb0,mb1,mb2,mb3"'
                         '（4 行，每行 %d 个上指标分量）' % n)
    tetrad = _np_tetrad(g, ginv, X, ts, simp)
    P = _np_psi(g, ginv, X, tetrad, simp)
    if out.as_json:
        return out.finish("PASS" if P["traceless"] else "FAIL", extra={
            "Psi": {k: str(P[k]) for k in
                    ("Psi0", "Psi1", "Psi2", "Psi3", "Psi4")},
            "petrov": P["petrov"], "traceless": P["traceless"],
            "convention": P["convention"],
            "tetrad": [[str(e) for e in v] for v in tetrad]})
    print("\n".join(_np_lines(P)))
    _print_timing(out)
    return 0


# ---------------- 微分形式（顶层命令 forms）----------------------------------
def _form_parse(spec, p, n):
    """把 "0:a;1:b" / "0,1:t*x" / "():f" 解析成 {严格递增元组: expr}。"""
    F = {}
    for item in str(spec).replace("；", ";").split(";"):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError('形式分量要写成 "指标:表达式"，收到: %s' % item)
        k, v = item.split(":", 1)
        k = k.strip().strip("()")
        idx = tuple(int(z.strip()) for z in k.split(",")) if k.strip() else ()
        if len(idx) != p:
            raise ValueError("这是 %d-形式，但 %r 给了 %d 个指标" % (p, k, len(idx)))
        if list(idx) != sorted(idx) or len(set(idx)) != len(idx):
            raise ValueError("指标必须严格递增: %r" % (idx,))
        if idx and (idx[0] < 0 or idx[-1] >= n):
            raise ValueError("指标越界（n=%d）: %r" % (n, idx))
        F[idx] = _parse(v.strip())
    return F


def c_forms(out, pos, opt):
    """forms <wedge|d|hodge|cartan|bianchi> ... —— 书 §5.7 / §8.7。"""
    if not pos:
        raise ValueError(
            '用法: forms wedge "0:a;1:b" "0:c;1:d" --degree 1,1 "x,y"\n'
            '  或: forms d "0:x^2;1:x*y" --degree 1 "x,y"\n'
            '  或: forms hodge "0,1:t*x" --degree 2 --diag "-1,1,1,1" "t,x,y,z"\n'
            '  或: forms cartan --diag "1,sin(theta)^2" "theta,phi"\n'
            '  或: forms bianchi --diag "<g>" "coords"')
    sub = pos[0].lower()
    rest = pos[1:]
    show_all = bool(opt.get("all"))
    simp = not bool(opt.get("no-simplify"))
    deg = str(opt.get("degree") or "")
    ds = [int(z) for z in deg.split(",") if z.strip()] if deg else []

    if sub == "wedge":
        if len(rest) < 2 or len(ds) != 2:
            raise ValueError('用法: forms wedge "A" "B" --degree p,q "coords"')
        coords = rest[2] if len(rest) > 2 else "x0,x1"
        X = _gr_coords(coords)
        n = len(X)
        A, B = _form_parse(rest[0], ds[0], n), _form_parse(rest[1], ds[1], n)
        W = _form_wedge(A, B, ds[0], ds[1], n, simp)
        lines = ["楔积 A ∧ B（%d-形式 ∧ %d-形式 → %d-形式）" % (ds[0], ds[1], ds[0]+ds[1])]
        lines.append("  A = " + _form_str(A, X, True))
        lines.append("  B = " + _form_str(B, X, True))
        lines.append("  A∧B = " + _form_str(W, X, show_all))
        payload = {",".join(map(str, k)): str(v) for k, v in W.items()}
    elif sub in ("d", "exterior"):
        if len(rest) < 1 or len(ds) != 1:
            raise ValueError('用法: forms d "A" --degree p "coords"')
        X = _gr_coords(rest[1] if len(rest) > 1 else "x0,x1")
        n = len(X)
        A = _form_parse(rest[0], ds[0], n)
        D = _form_d(A, ds[0], X, n, simp)
        DD = _form_d(D, ds[0]+1, X, n, simp)
        lines = ["外微分 dA（%d-形式 → %d-形式）" % (ds[0], ds[0]+1)]
        lines.append("  A  = " + _form_str(A, X, True))
        lines.append("  dA = " + _form_str(D, X, show_all))
        nz = {k: v for k, v in DD.items() if _gr_simp(v) != 0}
        lines.append("  d(dA) = " + _form_str(DD, X, True))
        lines.append("对账 d∘d = 0 → %s" % ("PASS" if not nz else "FAIL"))
        payload = {",".join(map(str, k)): str(v) for k, v in D.items()}
        payload["dd_zero"] = not nz
    elif sub in ("cartan", "hodge", "bianchi"):
        g, ginv, X = _gr_parse(rest, opt)
        n = len(X)
        if sub == "hodge":
            if not ds:
                ds = [1]
            # 形式分量由 --form 给，避免与度规/坐标位置参数冲突
            fs = opt.get("form")
            if not fs or fs is True:
                raise ValueError('用法: forms hodge --form "0,1:t*x" --degree 2 '
                                 '--diag "<g>" "coords"')
            A = _form_parse(str(fs), ds[0], n)
            H = _form_hodge(A, ds[0], g, ginv, X, n, simp)
            lines = ["Hodge 对偶 ⋆A（%d-形式 → %d-形式）" % (ds[0], n-ds[0])]
            lines.append("  A  = " + _form_str(A, X, True))
            lines.append("  ⋆A = " + _form_str(H, X, show_all))
            payload = {",".join(map(str, k)): str(v) for k, v in H.items()}
        elif sub == "cartan":
            Omega, recon = _form_cartan(g, ginv, X, simp)
            lines = _form_lines((Omega, recon), X, show_all)
            payload = {"all_pass": recon["all_pass"], "n_total": recon["n_total"],
                       "n_pass": recon["n_pass"], "n_fail": recon["n_fail"]}
        else:  # bianchi
            Omega, recon = _form_cartan(g, ginv, X, simp)
            omega = recon["omega"]
            K3 = list(itertools.combinations(range(n), 3))
            if n < 3:
                lines = ["Bianchi DΩ = dΩ + ω∧Ω − Ω∧ω：n=%d < 3，"
                         "3-形式全为零 → 平凡成立（不具检验力）" % n]
                payload = {"trivial": True, "ok": True}
            else:
                total, passed, nontrivial = 0, 0, 0
                for mu in range(n):
                    for nu in range(n):
                        D = _form_d(Omega[(mu, nu)], 2, X, n, False)
                        WA, AW = {}, {}
                        for lam in range(n):
                            for k, v in _form_wedge(omega[(mu, lam)],
                                                    Omega[(lam, nu)], 1, 2, n, False).items():
                                WA[k] = WA.get(k, S.Zero) + v
                            for k, v in _form_wedge(Omega[(mu, lam)],
                                                    omega[(lam, nu)], 2, 1, n, False).items():
                                AW[k] = AW.get(k, S.Zero) + v
                        for K in K3:
                            d, wa, aw = (D.get(K, S.Zero), WA.get(K, S.Zero),
                                         AW.get(K, S.Zero))
                            res = d + wa - aw
                            total += 1
                            if any(v != 0 for v in (d, wa, aw)):
                                nontrivial += 1
                            if _gr_simp(res) == 0:
                                passed += 1
                ok = (passed == total)
                lines = ["矩阵形式第二 Bianchi：DΩ = dΩ + ω∧Ω − Ω∧ω"]
                lines.append("  遍历 (μ,ν)×C(%d,3)：%d/%d 项为零 → %s"
                             % (n, passed, total, "PASS" if ok else "FAIL"))
                lines.append("  其中 %d 项含非零输入（非平凡相消）" % nontrivial)
                payload = {"ok": ok, "total": total, "passed": passed}
    else:
        raise ValueError("未知 forms 子命令: %s（wedge/d/hodge/cartan/bianchi）" % sub)

    if out.as_json:
        return out.finish(payload)
    print("\n".join(lines))
    _print_timing(out)
    return 0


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
    # 物理 / 矢量扩展（2026-11-08）
    "vec": c_vec,
    "phasor": c_phasor,
    "dim": c_dim,
    "variation": c_variation,
    "gauge": c_gauge,
    "forms": c_forms,
}

# 走内置加固层 _delegate() 的命令（原 math_tool 实现，已并入本文件）
DELEGATE = {
    "integrate", "subs-integrate", "limit", "series", "summation", "product",
    "residue", "residues", "dsolve", "ode-series", "multi-integrate", "converge",
    "fourier", "orthdiag", "dist", "expect", "var", "mgf", "mle", "ci",
    "check", "evalf", "latex", "nsimplify", "gammasimp", "combsimp",
    "hyperexpand", "matrix", "matrix-eqsolve", "numeric-integrate", "subs", "coeff",
    "solve", "diff",
}


HELP = """mathkit -- SymPy + SymEngine 统一符号计算

用法: mathkit.py [--json] [--engine auto|sympy|symengine] [--sym "x:positive"] <命令> [参数...]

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
         # 表达式里可用 cross/dot/div/curl/grad/lap/conv/norm2/dyad，
         # 矢量写成 Matrix([a,b,c])；分量函数 f1(x,y,z) 等已预置
相量     phasor avg A B [--cross]   # (1/2)Re(A*·B) 或 (1/2)Re(A*×B)
         phasor check LHS RHS       # 符号对账 + 3 点随机复数抽检
         phasor rms A               # |A|/sqrt(2)
量纲     dim of EXPR | dim check EXPR1 EXPR2 [--defs "Q:0,0,1,1,0,0,0"]
         # 7 维指数向量 [kg,m,s,A,K,mol,cd]，这七个别名只用于显示结果
         # ⚠ 内置表的键是「物理量符号」不是 SI 单位名：A=矢量势(Wb/m) 而非安培、
         #   m=质量 而非米、t/T=时间；kg/s/K/mol/cd 与「米」都没有内置。
         #   表外符号默认**报错**（不再静默按无量纲算）；按单位式算用 --defs，
         #   确认无量纲则加 --assume-dimensionless 显式放行。
         # 超越函数要求参数无量纲（sin(E) 会报错）；未定义函数 h(x) 量纲未知 → 报错
变分     variation L "q(t)" "t"                  # Euler–Lagrange，有限自由度
         variation L "phi(t,x,y,z)" "t,x,y,z"    # 场论：∂L/∂φ − ∂_μ∂L/∂(∂_μφ) = 0
         # 导数写成 Derivative(q(t),t)；输出附「手写公式独立重算」的对账行
物理     wigner j1 j2 j3 m1 m2 m3 [--kind 3j|6j|9j] / cg j1 m1 j2 m2 j m / hydrogen n l [r]
Dirac    dirac EXPR [--trace]  化简 gamma^mu/gamma_mu/gamma5/pslash 串，--trace 求迹
GR张量   tensor <metric|christoffel|riemann|ricci|scalar|einstein|
         kretschmann|weyl|geodesic|covdiff|divergence|metric-compat|
         lie|bianchi|killing|adm|energy|structure|np>
         度规 坐标 [--diag] [--all] [--no-simplify] [--sparse]
         tensor covdiff "[[T..]]" "u,d" 度规 坐标   # 协变导数
         tensor divergence "[V0,V1,..]" 度规 坐标    # ∇_μV^μ
         tensor metric-compat 度规 坐标              # ∇_α g_μν ≡ 0 自检
         tensor lie --metric --along "1,0,0,0" 度规 坐标
                                                     # L_v g_μν（= Killing 方程左端）
         tensor lie "[[T..]]" "u,d" --along "v0,v1,.." 度规 坐标
         tensor killing --field "1,0,0,0" 度规 坐标  # 判定 ξ^μ 是否 Killing 场
         tensor killing 度规 坐标 [--degree 2]       # 求 Killing 场维数（拟设，非常规通解）
         tensor bianchi 度规 坐标 [--quick|--deep] [--conn-patch "1,2,2=..."]
                                                     # 三类 Bianchi 恒等式自洽校验
         tensor adm 度规 坐标                        # 3+1 分解：N、β^i、γ_ij、K_ij、³R、H、M_i
         tensor energy "[[T..]]" 度规 坐标 [--assume "rho:positive,p:positive"]
                                                     # NEC/WEC/SEC/DEC（PASS/FAIL/UNKNOWN 三值）
         tensor structure 度规 坐标 --fields "[[e1..],[e2..],..]"
                                                     # 李代数结构常数 C^k_ij + 反对称/Jacobi
         tensor np 度规 坐标 [--tetrad "l;n;m;mb"]   # Newman–Penrose Ψ0..Ψ4 + Petrov 简判
         tensor scalar --sparse 度规 坐标              # 快路径：Kerr R=0 在 60 s 内（严格符号证明）
                                                     # 只支持 scalar；不造 Riemann、不逐分量化简
         约定：默认号差 −+++，Riemann/Ricci 与 Wald(1984) 一致
微分形式 forms <wedge|d|hodge|cartan|bianchi> ...
         forms wedge "0:a;1:b" "0:c;1:d" --degree 1,1 "x,y"    # A∧B
         forms d "0:x^2;1:x*y" --degree 1 "x,y"                  # dA + d∘d=0 对账
         forms hodge --form "0,1:t*x" --degree 2 --diag "<g>" "coords"
         forms cartan --diag "<g>" "coords"                       # Ω=dω+ω∧ω 与 riemann 逐分量对账
         forms bianchi --diag "<g>" "coords"                      # DΩ=dΩ+ω∧Ω−Ω∧ω
         # 形式分量写 "指标:表达式"，分号分隔；指标严格递增、0 起；0-形式写 "():f"
规范场   gauge <field|inv|covd> A 坐标 [--structure "a,b,c:1;.."] [--lam "Λ"]
         # 阿贝尔 A 写扁平列表 [A0,A1,A2,A3]；非阿贝尔写 [[A^1_0,..],[A^2_0,..]]（外层是群指标）
         # field: F_μν=∂_μA_ν−∂_νA_μ（非阿贝尔 +f^a_bc A^b A^c）+ 反对称 + Bianchi
         # inv: A→A+∂Λ 下 F 逐分量不变；covd: D_μ
逻辑     logic <sat|simplify|dnf|cnf> "表达式" [--syms p,q,r]
输出     latex / codegen EXPR [--lang c|fortran|rust|julia|octave] / to-numpy EXPR [vars]
其它     evalf / check / matrix / solve / diff ... 走内置加固层（无需外部依赖）
"""


def main(argv):
    global ENGINE, E_MAP_ENABLED
    as_json = False
    pos, opt = [], {}
    eng_rejected = None          # --engine 后面那个「不是引擎名」的 token
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help", "help"):
            print(HELP)
            return 0
        if a == "--json":
            as_json = True
        elif a.startswith("--"):
            key = a[2:]
            if "=" in key:
                k, v = key.split("=", 1)
                opt[k] = v
            elif key in _VALUE_FLAGS:
                # 受限取值选项：只有下一个 token 命中白名单才消费它。
                # 否则不消费（那个 token 可能是命令名），记下来用于报错提示。
                allowed = _VALUE_FLAGS[key]
                if i + 1 < len(argv) and argv[i + 1].lower() in allowed:
                    opt[key] = argv[i + 1].lower()
                    i += 1
                else:
                    opt[key] = True
                    if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                        eng_rejected = argv[i + 1]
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

    if not pos:
        print(HELP)
        return 0

    cmd = pos[0].lower()
    rest = pos[1:]
    out = Out(cmd, as_json)

    # 引擎选择：--engine 缺值（裸标志）或给了非法值，都报友好错误而不是崩在 .lower()
    _eng = opt.get("engine", "auto")
    if _eng is True:
        names = " / ".join(ENGINE_NAMES)
        if eng_rejected is not None:
            if eng_rejected.lower() in TABLE or eng_rejected.lower() in DELEGATE:
                return out.finish(ok=False, error=(
                    "--engine 需要一个引擎名（%s）；%r 是命令名，不是引擎名。"
                    "若想用 SymEngine 跑 %r，请写 --engine symengine %r"
                    % (names, eng_rejected, eng_rejected, eng_rejected)))
            return out.finish(ok=False, error=(
                "--engine 需要一个引擎名（%s）；收到 %r。"
                % (names, eng_rejected)))
        return out.finish(ok=False, error="--engine 需要一个引擎名（%s）" % names)
    _eng = str(_eng).lower()
    if _eng not in ENGINE_NAMES:
        return out.finish(ok=False, error="未知引擎: %s（可选：%s）"
                          % (_eng, " / ".join(ENGINE_NAMES)))
    ENGINE = _eng

    if "sym" in opt:
        register_syms(opt["sym"])
    if opt.get("physics"):
        register_physics_syms()
    if opt.get("preserve-e"):
        E_MAP_ENABLED = False

    if cmd in DELEGATE or cmd not in TABLE:
        if cmd in DELEGATE:
            keep = []
            for k, v in opt.items():
                if k in ("engine", "json"):
                    continue
                # 路由层专有开关不往委托层传（见 _ROUTER_ONLY_OPTS 的注释）。
                # --physics 的效果已经在 main() 里通过 register_physics_syms() 落到
                # 全局 SYM_ASSUMPTIONS 上，转发与否不影响语义。
                if k in _ROUTER_ONLY_OPTS:
                    continue
                if v is True:
                    keep.append("--" + k)
                else:
                    keep.extend(["--" + k, str(v)])
            return _delegate(out, [cmd] + rest + keep)
        return out.finish(ok=False, error=f"未知命令: {cmd}（mathkit.py --help 查看清单）")

    try:
        return TABLE[cmd](out, rest, opt)
    except SystemExit:
        raise
    except Exception as e:
        msg = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        return out.finish(ok=False, error=msg)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
