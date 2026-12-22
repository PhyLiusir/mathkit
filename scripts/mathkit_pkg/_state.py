# -*- coding: utf-8 -*-
"""共享运行状态、表达式安全守卫、解析器、统一输出与 SymEngine 快路径。"""

from __future__ import annotations

import contextlib
import json
import re
import time

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    rationalize,
    standard_transformations,
)

# 模块导入耗时（由顶层入口 scripts/mathkit.py 在导入完成后调用 set_import_ms 更新）
IMPORT_MS = 0.0


def set_import_ms(t_start: float) -> float:
    """记录从进程入口起点到导入完成的总毫秒数。"""
    global IMPORT_MS
    IMPORT_MS = (time.perf_counter() - t_start) * 1000.0
    return IMPORT_MS


# ---------------------------------------------------------------- 全局状态集中管理
class RuntimeState:
    """集中管理可变的 CLI / 解析状态，并通过 scoped() 在单进程复用时自动还原。"""

    def __init__(self):
        self.engine = "auto"
        self.e_map_enabled = True
        self.rational = True
        self.sym_assumptions = {}
        # 可选常驻 WolframPool runner（由 mathkit-mcp 注入；CLI 模式下为 None）
        self.wl_runner = None

    @contextlib.contextmanager
    def scoped(self, **overrides):
        saved_engine = self.engine
        saved_emap = self.e_map_enabled
        saved_rational = self.rational
        saved_syms = dict(self.sym_assumptions)
        saved_runner = self.wl_runner
        try:
            for k, v in overrides.items():
                if k == "sym_assumptions":
                    self.sym_assumptions.clear()
                    self.sym_assumptions.update(v)
                else:
                    setattr(self, k, v)
            yield self
        finally:
            self.engine = saved_engine
            self.e_map_enabled = saved_emap
            self.rational = saved_rational
            self.wl_runner = saved_runner
            # 原地还原，保证外部已持有的 SYM_ASSUMPTIONS 引用同步恢复
            self.sym_assumptions.clear()
            self.sym_assumptions.update(saved_syms)


STATE = RuntimeState()
# 兼容旧引用：与 STATE.sym_assumptions 指向同一个 dict 对象
SYM_ASSUMPTIONS = STATE.sym_assumptions

ENGINE_NAMES = ("auto", "sympy", "symengine", "wolfram", "cross")
TRIG_METHODS = ("matching", "groebner", "combined")

TRANS = tuple(standard_transformations) + (convert_xor, rationalize)
TRANS_FLOAT = tuple(t for t in TRANS if t is not rationalize)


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

_ASSUME_MAP = {
    "real": {"real": True},
    "pos": {"positive": True}, "positive": {"positive": True},
    "nonneg": {"nonnegative": True}, "nonnegative": {"nonnegative": True},
    "int": {"integer": True}, "integer": {"integer": True},
    "nat": {"integer": True, "positive": True}, "natural": {"integer": True, "positive": True},
    "neg": {"negative": True}, "negative": {"negative": True},
    "nz": {"nonzero": True}, "nonzero": {"nonzero": True},
}

# 全局符号防劫持表（P0-1）：
#   Q      -> AssumptionKeys       `Q^2` 抛 TypeError
#   S      -> SingletonRegistry    `S*Q` 抛 SympifyError
#   Lambda -> sympy.core.function.Lambda
# 必须是无假设 Symbol，避免与 _sym() 创建的裸符号对象不一致导致求导静默为 0。
GUARD_SYMS = ("Q", "S", "Lambda")


# ---------------------------------------------------------------- 表达式安全守卫
_DUNDER_RE = re.compile(r"__[A-Za-z0-9_]+__|\.__")
_DANGEROUS_CALL_RE = re.compile(
    r"\b(?:eval|exec|compile|open|getattr|setattr|delattr|"
    r"globals|locals|vars|input|breakpoint|__import__)\s*\("
)
_IMPORT_KW_RE = re.compile(r"\bimport\b\s+")


def _guard_expr_text(s: str) -> str:
    """拦截明显的 Python 代码注入特征，不干扰正常数学表达式与单下划线符号名。"""
    if not isinstance(s, str):
        return s
    m = _DUNDER_RE.search(s)
    if m:
        raise ValueError("表达式含不允许的 Python 语法或内置调用: %r" % m.group(0))
    m = _DANGEROUS_CALL_RE.search(s)
    if m:
        raise ValueError("表达式含不允许的 Python 语法或内置调用: %r" % m.group(0).strip())
    m = _IMPORT_KW_RE.search(s)
    if m:
        raise ValueError("表达式含不允许的 Python 语法或内置调用: %r" % m.group(0).strip())
    return s


def safe_sympify(s, **kwargs):
    """对用户传入字符串做安全守卫后再交给 sympy.sympify。"""
    if isinstance(s, str):
        _guard_expr_text(s)
    return sp.sympify(s, **kwargs)


# ---------------------------------------------------------------- 基础解析与工具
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
        STATE.sym_assumptions[name] = sp.Symbol(name, **kw)


def _sym(name):
    """取积分/求和变量：若 --sym 已声明过该符号，返回带假设的那个，否则新建无假设符号。"""
    name = name.strip()
    return STATE.sym_assumptions.get(name, sp.Symbol(name))


def parse(s, rational=None):
    """把字符串解析为 sympy 表达式。

    ^ -> **；小数 -> Rational；e -> E；教材别名（ln/arcsin/...）-> sympy 函数；
    GUARD_SYMS 钉死被 SymPy 内置对象劫持的名字（Q/S/Lambda）；
    并叠加 --sym 注册的符号假设（优先级最高，可覆盖 GUARD_SYMS）。
    """
    _guard_expr_text(s)
    use_rational = STATE.rational if rational is None else rational
    ld = {}
    ld.update(ALIAS_DICT)
    if STATE.e_map_enabled:
        ld["e"] = sp.E
    for _n in GUARD_SYMS:
        ld.setdefault(_n, sp.Symbol(_n))
    ld.update(STATE.sym_assumptions)
    return parse_expr(s, transformations=(TRANS if use_rational else TRANS_FLOAT),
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


def _vars(spec: str):
    return [_sym(v) for v in split_top(spec)] if spec else []


# 兼容旧别名
_parse = parse
_split = split_top


# ---------------------------------------------------------------- 可选引擎 SymEngine
try:
    import symengine as _se
    HAS_SE = True
except Exception:
    _se = None
    HAS_SE = False


def _se_expr(text):
    """字符串直接进 SymEngine（避免先造 SymPy 对象再转换）。"""
    _guard_expr_text(text)
    return _se.sympify(text.replace("^", "**"))


def c_se(out, pos, opt):
    """全程留在 SymEngine：结果不转回 SymPy（大表达式转回会被 O(n²) 展平拖死）。"""
    if not HAS_SE:
        return out.finish(ok=False, error="未安装 symengine，先 pip install symengine")
    if len(pos) < 2:
        return out.finish(ok=False, error="用法: se <expand|diff|subs|series|eval> EXPR ...")
    op = pos[0].lower()
    e = _se_expr(pos[1])
    if op == "expand":
        r = e.expand()
    elif op == "diff":
        if len(pos) < 3:
            return out.finish(ok=False, error="用法: se diff EXPR VAR [N]")
        v = _se.Symbol(pos[2])
        n = int(pos[3]) if len(pos) > 3 else 1
        r = _se.diff(e, v, n)
    elif op == "subs":
        if len(pos) < 3:
            return out.finish(ok=False, error='用法: se subs EXPR "x=1,y=2"')
        r = e
        for kv in split_top(pos[2]):
            k, v = kv.split("=", 1)
            r = r.subs(_se.Symbol(k.strip()), _se_expr(v.strip()))
    elif op == "series":
        if len(pos) < 3:
            return out.finish(ok=False, error="用法: se series EXPR VAR [N]")
        v = _se.Symbol(pos[2])
        n = int(pos[3]) if len(pos) > 3 else 10
        r = _se.series(e, v, 0, n)
    elif op == "eval":
        if len(pos) < 3:
            return out.finish(ok=False, error='用法: se eval EXPR "x=1,y=2"')
        r = e
        for kv in split_top(pos[2]):
            k, v = kv.split("=", 1)
            r = r.subs(_se.Symbol(k.strip()), _se_expr(v.strip()))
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


# ---------------------------------------------------------------- 统一输出
class Out:
    def __init__(self, cmd, as_json=False):
        self.cmd = cmd
        self.as_json = as_json
        self.t0 = time.perf_counter()
        self.engine = "sympy"

    def finish(self, result=None, ok=True, error=None, note=None, extra=None, latex=None):
        ms = (time.perf_counter() - self.t0) * 1000
        text = "" if result is None else str(result)
        shown = text if len(text) <= 3000 else (
            text[:3000] + f"...(已截断，共 {len(text)} 字符；用 --json 取全文)")
        if latex is not None:
            out_latex = latex
        elif ok and text and len(text) < 4000 and not isinstance(result, str):
            try:
                out_latex = sp.latex(result)
            except Exception:
                out_latex = ""
        else:
            out_latex = ""
        total = IMPORT_MS + ms
        if self.as_json:
            payload = {
                "ok": ok, "cmd": self.cmd, "result": text, "latex": out_latex,
                "engine": self.engine,
                "compute_ms": round(ms, 1),
                "import_ms": round(IMPORT_MS, 1),
                "total_ms": round(total, 1),
                "ms": round(ms, 1),
                "error": error, "note": note,
            }
            if extra:
                payload.update(extra)
            print(json.dumps(payload, ensure_ascii=False))
        elif ok:
            if note:
                print(f"注: {note}")
            print(f"结果: {shown}")
            if out_latex:
                print(f"LaTeX: ${out_latex}$")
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
