# -*- coding: utf-8 -*-
"""广义相对论扩展与统一分发：ADM 3+1、能量条件、结构常数、稀疏 Kerr 标量曲率、NP、微分形式与 c_tensor。"""

from __future__ import annotations

import itertools
import time

import sympy as sp
from sympy import S

from ._state import _parse, _print_timing, _split, safe_sympify
from .gr_core import (
    GR_OPS,
    _gr_bianchi,
    _gr_bianchi_lines,
    _gr_christoffel1,
    _gr_christoffel2,
    _gr_coords,
    _gr_covdiff,
    _gr_einstein,
    _gr_field,
    _gr_flat,
    _gr_geodesic,
    _gr_killing_branch,
    _gr_kinds,
    _gr_kretschmann,
    _gr_lie,
    _gr_lower,
    _gr_parse,
    _gr_ricci,
    _gr_riemann,
    _gr_scalar,
    _gr_show,
    _gr_simp,
    _gr_weyl,
)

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
    fields = [[safe_sympify(c) for c in f] for f in fields]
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
        fields.append([safe_sympify(c) for c in f])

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
            vals = [safe_sympify(v) for v in row]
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
    raw_deg = opt.get("degree")
    if raw_deg is True:
        raise ValueError('--degree 需要取值，如 --degree 1 或 --degree 1,1')
    deg = str(raw_deg or "")
    try:
        ds = [int(z) for z in deg.split(",") if z.strip()] if deg else []
    except ValueError:
        raise ValueError("--degree 需要非负整数（或逗号分隔），收到 %r" % deg)
    if any(d < 0 for d in ds):
        raise ValueError("--degree 不能为负数，收到 %r" % deg)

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



# ============================================================ 最小 CLI


def _tensor_extract_input(op, pos, opt):
    """按 op 解析前置张量场参数，返回 (field_spec, kinds, rest)。"""
    if op == "covdiff":
        if len(pos) < 4:
            raise ValueError('用法: tensor covdiff "[[T..]]" "u,d" 度规 坐标\n'
                             '   例: tensor covdiff "[[r,0],[0,r]]" "u,d" '
                             '--diag "1,r^2" "r,phi"')
        return pos[1], _gr_kinds(pos[2]), pos[3:]
    if op == "lie":
        if opt.get("metric"):
            return None, None, pos[1:]
        if len(pos) < 4 or str(opt.get("along") or "").strip() in ("", "True"):
            raise ValueError(
                '用法: tensor lie --metric --along "1,0,0,0" --diag "<g>" "<coords>"\n'
                '   或: tensor lie "[[T..]]" "u,d" --along "v0,v1,.." 度规 坐标\n'
                '   例: tensor lie --metric --along "1,0,0,0" '
                '--diag "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2" "t,r,theta,phi"')
        return pos[1], _gr_kinds(pos[2]), pos[3:]
    if op == "divergence":
        if len(pos) < 3:
            raise ValueError('用法: tensor divergence "[V^0,V^1,..]" 度规 坐标\n'
                             '   例: tensor divergence "[r,0]" --diag "1,r^2" "r,phi"')
        return pos[1], ["u"], pos[2:]
    if op == "energy":
        if len(pos) < 3:
            raise ValueError('用法: tensor energy "[[T_00,..],..]" 度规 坐标 [--assume "rho:positive"]\n'
                             '   例: tensor energy "[[rho,0,0,0],[0,p,0,0],[0,0,p,0],[0,0,0,p]]" '
                             '--diag "-1,1,1,1" "t,x,y,z" --assume "rho:positive,p:positive"')
        return pos[1], ["d", "d"], pos[2:]
    return None, None, pos[1:]


def _tensor_op_adm(ctx):
    out, g, ginv, X, n, simp = ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"]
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


def _tensor_op_energy(ctx):
    return _gr_energy_branch(
        ctx["out"], ctx["field"], ctx["g"], ctx["ginv"], ctx["X"], ctx["opt"], ctx["n"], ctx["simp"])


def _tensor_op_structure(ctx):
    return _gr_structure_branch(
        ctx["out"], ctx["g"], ctx["ginv"], None, ctx["X"], ctx["opt"], ctx["n"], ctx["simp"])


def _tensor_op_np(ctx):
    return _np_branch(ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["opt"], ctx["n"], ctx["simp"])


def _tensor_op_sparse_scalar(ctx):
    out, g, ginv, X = ctx["out"], ctx["g"], ctx["ginv"], ctx["X"]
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


def _tensor_op_lie(ctx):
    out, g, X, n, simp, show_all, opt = (
        ctx["out"], ctx["g"], ctx["X"], ctx["n"], ctx["simp"], ctx["show_all"], ctx["opt"])
    field_spec, field, kinds = ctx["field_spec"], ctx["field"], ctx["kinds"]
    v_spec = opt.get("along")
    if v_spec is None or v_spec is True:
        raise ValueError('tensor lie 需要 --along "v^0,v^1,…"（v 的**上指标**分量）')
    v = [_parse(t) for t in _split(str(v_spec))]
    if len(v) != n:
        raise ValueError("--along 需要 %d 个分量（v 是上指标），收到 %d 个" % (n, len(v)))
    if field_spec is None:
        T, kk = {(i, j): g[i, j] for i in range(n) for j in range(n)}, ["d", "d"]
        title = "L_v g_μν（= ∇_μv_ν + ∇_νv_μ，Killing 方程左端）"
    else:
        T, kk = field, list(kinds)
        title = "L_v T^%s" % "".join(kk)
    Lu = _gr_lie(T, kk, v, X, n, simp)
    lines, nz = _gr_show(out, title, Lu, n, len(kk), show_all, X)
    lines.append("v^μ = (%s)    （上指标分量，坐标顺序同上）" % ", ".join(str(e) for e in v))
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


def _tensor_op_metric(ctx):
    out, g, ginv, n = ctx["out"], ctx["g"], ctx["ginv"], ctx["n"]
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


def _tensor_op_scalar(ctx):
    out, g, ginv, X, n, simp = ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"]
    G = _gr_christoffel2(g, ginv, X, simp)
    R = _gr_riemann(G, X, simp)
    Ric = _gr_ricci(R, n, simp)
    Rs = _gr_scalar(Ric, ginv, n, simp)
    trG = sum(ginv[i, j] * Ric[i][j] for i in range(n) for j in range(n))
    trG = sp.simplify(trG - Rs * n / 2)
    expect = sp.simplify(-Rs * (n - 2) / 2)
    chk = "PASS" if sp.simplify(trG - expect) == 0 else "FAIL"
    note = "对账 G^μ_μ = −R(n−2)/2 → %s" % chk
    return out.finish(Rs, note=note, extra={"check": chk, "dim": n})


def _tensor_op_geodesic(ctx):
    out, g, ginv, X, n, simp = ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"]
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


def _tensor_op_killing(ctx):
    G = _gr_christoffel2(ctx["g"], ctx["ginv"], ctx["X"], ctx["simp"])
    return _gr_killing_branch(
        ctx["out"], ctx["g"], ctx["ginv"], G, ctx["X"], ctx["opt"], ctx["n"], ctx["simp"])


def _tensor_resolve_conn(G, opt, n):
    _conn = opt.get("conn")
    _patch = opt.get("conn-patch")
    if _conn is True:
        raise ValueError("--conn 需要 3 阶张量分量列表")
    if _patch is True:
        raise ValueError('--conn-patch 需要取值，如 "0,1,1=0"')
    if _conn is not None:
        _raw = _gr_field(str(_conn), 3, n)
        _Gc = [[[S.Zero] * n for _ in range(n)] for _ in range(n)]
        for (_l, _m, _n2), _v in _raw.items():
            _Gc[_l][_m][_n2] = _v
        return _Gc, "外部联络（--conn）"
    if _patch is not None and _patch is not True:
        _Guse = [[[G[_l][_m][_n2] for _n2 in range(n)] for _m in range(n)] for _l in range(n)]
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
        return _Guse, "Levi-Civita + --conn-patch（覆盖 %d 处）" % _cnt
    return G, "Levi-Civita（由 g 现算）"


def _tensor_op_bianchi(ctx):
    out, g, ginv, X, n, simp, opt = (
        ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"], ctx["opt"])
    G = _gr_christoffel2(g, ginv, X, simp)
    raw_bud = opt.get("budget", 30)
    if raw_bud is True:
        raise ValueError("--budget 需要正数秒数")
    try:
        _bud = float(raw_bud)
    except (TypeError, ValueError):
        _bud = 30.0
    _Guse, _src = _tensor_resolve_conn(G, opt, n)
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


def _tensor_op_christoffel(ctx):
    out, g, ginv, X, n, simp, show_all, opt = (
        ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"], ctx["show_all"], ctx["opt"])
    first = bool(opt.get("first"))
    C = _gr_christoffel1(g, X, simp) if first else _gr_christoffel2(g, ginv, X, simp)
    title = "Christoffel 第一类 Γ_λμν" if first else "Christoffel 第二类 Γ^λ_μν"
    comps = _gr_flat(C, n, 3)
    lines, nz = _gr_show(out, title, comps, n, 3, show_all, X)
    if out.as_json:
        return out.finish({str(k): str(v) for k, v in nz},
                          extra={"nonzero": len(nz), "total": len(comps),
                                 "kind": 1 if first else 2})
    print("\n".join(lines))
    _print_timing(out)
    return 0


def _tensor_op_metric_compat(ctx):
    out, g, ginv, X, n, simp = ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"]
    G = _gr_christoffel2(g, ginv, X, simp)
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


def _tensor_op_covdiff(ctx):
    out, g, ginv, X, n, simp, show_all = (
        ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"], ctx["show_all"])
    field, kinds = ctx["field"], ctx["kinds"]
    G = _gr_christoffel2(g, ginv, X, simp)
    D = _gr_covdiff(field, kinds, G, X, n, simp)
    lines, nz = _gr_show(out, "∇_μ T^%s" % "".join(kinds), D, n, len(kinds) + 1, show_all, X)
    lines.append("约定：导数指标排在最前；上/下依指标串 %r" % "".join(kinds))
    if out.as_json:
        return out.finish({str(k): str(v) for k, v in nz},
                          extra={"nonzero": len(nz), "total": len(D),
                                 "kinds": list(kinds)})
    print("\n".join(lines))
    _print_timing(out)
    return 0


def _tensor_op_divergence(ctx):
    out, g, ginv, X, n, simp = ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"]
    G = _gr_christoffel2(g, ginv, X, simp)
    D = _gr_covdiff(ctx["field"], ["u"], G, X, n, simp)
    div = sum(D[(m, m)] for m in range(n))
    div = _gr_simp(div) if simp else div
    return out.finish(div, note="∇_μ V^μ（协变散度，标量）")


def _tensor_build_riemann(ctx):
    G = _gr_christoffel2(ctx["g"], ctx["ginv"], ctx["X"], ctx["simp"])
    return _gr_riemann(G, ctx["X"], ctx["simp"])


def _tensor_op_riemann(ctx):
    out, g, X, n, show_all, opt = ctx["out"], ctx["g"], ctx["X"], ctx["n"], ctx["show_all"], ctx["opt"]
    R = _tensor_build_riemann(ctx)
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


def _tensor_op_ricci(ctx):
    out, X, n, simp, show_all = ctx["out"], ctx["X"], ctx["n"], ctx["simp"], ctx["show_all"]
    R = _tensor_build_riemann(ctx)
    Ric = _gr_ricci(R, n, simp)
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


def _tensor_op_einstein(ctx):
    out, g, ginv, X, n, simp, show_all = (
        ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"], ctx["show_all"])
    R = _tensor_build_riemann(ctx)
    Ric = _gr_ricci(R, n, simp)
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


def _tensor_op_kretschmann(ctx):
    out, g, ginv, n, simp = ctx["out"], ctx["g"], ctx["ginv"], ctx["n"], ctx["simp"]
    R = _tensor_build_riemann(ctx)
    Rl = _gr_lower(R, g, n)
    K = _gr_kretschmann(Rl, ginv, n, simp)
    return out.finish(K, note="K = R_{ρσμν}R^{ρσμν}（曲率非零的判据：K=0 且 Riemann=0 才是平直）")


def _tensor_op_weyl(ctx):
    out, g, ginv, X, n, simp, show_all = (
        ctx["out"], ctx["g"], ctx["ginv"], ctx["X"], ctx["n"], ctx["simp"], ctx["show_all"])
    R = _tensor_build_riemann(ctx)
    Ric = _gr_ricci(R, n, simp)
    Rs = _gr_scalar(Ric, ginv, n, simp)
    C = _gr_weyl(R, Ric, g, ginv, Rs, n, simp)
    comps = _gr_flat(C, n, 4)
    lines, nz = _gr_show(out, "Weyl C^ρ_σμν", comps, n, 4, show_all, X)
    tr_ok = all(sp.simplify(sum(C[rho][sig][rho][nu] for rho in range(n))) == 0
                for sig in range(n) for nu in range(n))
    lines.append("对账 C^ρ_σρν = 0（无迹）→ %s" % ("PASS" if tr_ok else "FAIL"))
    if not nz and n >= 4:
        lines.append("  → 共形平坦（Weyl 为零）")
    if out.as_json:
        return out.finish({str(k): str(v) for k, v in nz},
                          extra={"nonzero": len(nz), "total": len(comps),
                                 "traceless": tr_ok})
    print("\n".join(lines))
    _print_timing(out)
    return 0


_TENSOR_OPS = {
    "adm": _tensor_op_adm,
    "energy": _tensor_op_energy,
    "structure": _tensor_op_structure,
    "np": _tensor_op_np,
    "lie": _tensor_op_lie,
    "metric": _tensor_op_metric,
    "scalar": _tensor_op_scalar,
    "geodesic": _tensor_op_geodesic,
    "killing": _tensor_op_killing,
    "bianchi": _tensor_op_bianchi,
    "christoffel": _tensor_op_christoffel,
    "metric-compat": _tensor_op_metric_compat,
    "covdiff": _tensor_op_covdiff,
    "divergence": _tensor_op_divergence,
    "riemann": _tensor_op_riemann,
    "ricci": _tensor_op_ricci,
    "einstein": _tensor_op_einstein,
    "kretschmann": _tensor_op_kretschmann,
    "weyl": _tensor_op_weyl,
}


def c_tensor(out, pos, opt):
    """tensor <op> METRIC|--diag COORDS —— GR 张量运算（按 _TENSOR_OPS 分发）。"""
    if not pos:
        raise ValueError("用法: tensor <%s> 度规 坐标" % "|".join(GR_OPS))
    op = pos[0].lower()
    if op not in GR_OPS:
        return out.finish(ok=False, error="未知 tensor 操作: %s（可选: %s）"
                          % (op, " / ".join(GR_OPS)))
    if opt.get("sparse") and op != "scalar":
        return out.finish(ok=False, error=(
            "--sparse 目前只支持 tensor scalar（要输出全部 16 个 Ricci 分量时"
            "没有「只化一个标量」这个捷径）。请去掉 --sparse 或改用 scalar。"))
    simp = not bool(opt.get("no-simplify"))
    show_all = bool(opt.get("all"))
    field_spec, kinds, rest = _tensor_extract_input(op, pos, opt)
    g, ginv, X = _gr_parse(rest, opt)
    n = len(X)
    field = _gr_field(field_spec, len(kinds), n) if field_spec is not None else None
    ctx = {
        "out": out, "opt": opt, "g": g, "ginv": ginv, "X": X, "n": n,
        "simp": simp, "show_all": show_all,
        "field_spec": field_spec, "kinds": kinds, "field": field,
    }
    if op == "scalar" and opt.get("sparse"):
        return _tensor_op_sparse_scalar(ctx)
    handler = _TENSOR_OPS.get(op)
    if handler is None:
        return out.finish(ok=False, error="未实现的 tensor 操作: %s" % op)
    return handler(ctx)

