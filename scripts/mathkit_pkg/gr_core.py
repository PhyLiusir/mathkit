# -*- coding: utf-8 -*-
"""广义相对论核心：度规解析、Christoffel/Riemann/Ricci/Weyl/Kretschmann、协变导数、Lie 导数、Bianchi、Killing。"""

from __future__ import annotations

import itertools
import random
import time

import sympy as sp
from sympy import S
from sympy.core.function import AppliedUndef

from ._state import _parse, _print_timing, _split, _sym, safe_sympify
from .hardened import _matrix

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
            acc[path] = safe_sympify(node)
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
        "_R": Rs,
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
                    n_checked += 1
                    worst, worst_key = S.NaN, (rho, sig, l, m, nu)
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
    R_scalar = c2.pop("_R")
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
        "R": R_scalar,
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

def _killing_lower(g, up, n):
    return [sum(g[mu, nu] * up[nu] for nu in range(n)) for mu in range(n)]


def _killing_raise(ginv, low, n):
    return [sum(ginv[mu, nu] * low[nu] for nu in range(n)) for mu in range(n)]


def _killing_residual(xi_low, G, X, n, do_simp):
    f = {(i,): xi_low[i] for i in range(n)}
    D = _gr_covdiff(f, ["d"], G, X, n, do_simp)
    out = {}
    for mu in range(n):
        for nu in range(mu, n):
            v = D[(mu, nu)] + D[(nu, mu)]
            out[(mu, nu)] = (_gr_simp(v) if do_simp else v)
    return out


def _killing_check(xi_low, G, X, n):
    R = _killing_residual([_gr_simp(e) for e in xi_low], G, X, n, True)
    return {k: v for k, v in R.items() if v != 0}, R


def _killing_check_field(g, G, X, n, maxdim, field, t_start):
    """Killing 场判定模式：降指标并精确校验 ∇_μξ_ν + ∇_νξ_μ = 0。"""
    up = ([_parse(t) for t in _split(field)] if isinstance(field, str)
          else [safe_sympify(t) for t in field])
    if len(up) != n:
        raise ValueError("--field 需要 %d 个上指标分量 ξ^μ（逗号分隔），收到 %d 个"
                         % (n, len(up)))
    low = [_gr_simp(e) for e in _killing_lower(g, up, n)]
    bad, R = _killing_check(low, G, X, n)
    ok = not bad
    note = ("ξ^μ = (%s) 满足 ∇_μξ_ν + ∇_νξ_μ = 0" % ", ".join(str(e) for e in up)
            if ok else "ξ^μ = (%s) 不满足 Killing 方程：%d/%d 个独立分量非零"
            % (", ".join(str(e) for e in up), len(bad), len(R)))
    return {"mode": "check", "pass": ok, "dim": None, "maxdim": maxdim,
            "warn": False, "residuals": R,
            "solutions": [{"up": up, "low": low}], "note": note,
            "stages": [], "ms": (time.perf_counter() - t_start) * 1000}


def _killing_trignorm(e):
    """tan/cot/sec/csc 全换成 sin/cos 再通分 —— 保证后续取样一致性。"""
    try:
        return sp.cancel(sp.expand(e.rewrite(sp.sin)))
    except Exception:
        return e


def _killing_has_bare(e, x):
    """e 里是否还有「裸」坐标 x（不算 sin(x)/cos(x) 里的那个 x）。"""
    return e.subs({sp.sin(x): sp.Symbol("_S_"), sp.cos(x): sp.Symbol("_C_")}).has(x)


def _killing_has_trig(e, x):
    return e.has(sp.sin(x)) or e.has(sp.cos(x))


def _killing_total_degree(atoms, deg):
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


def _killing_fourier(atoms, deg):
    """两个三角原子 sin/cos 的乘积里，总次数 ≤ deg 的低阶谐波。"""
    return [atoms[0] ** a * atoms[1] ** b
            for a in range(deg + 1) for b in range(deg + 1 - a)]


def _killing_dictionary(g2, G2, X, n, degree):
    """按坐标类型自动选字典，返回 (每坐标候选函数列表, 是否合法, 说明)。"""
    opts, why = [], []
    for i, x in enumerate(X):
        trig = any(_killing_has_trig(G2[l][mm][nu], x)
                   for l in range(n) for mm in range(n) for nu in range(n))
        if trig:
            if any(_killing_has_bare(G2[l][mm][nu], x)
                   for l in range(n) for mm in range(n) for nu in range(n)):
                return None, False, ("坐标 %s 同时以 sin/cos 与裸坐标形式出现，"
                                     "三角字典的取样一致性无法保证" % x)
            opts.append(_killing_fourier([sp.sin(x), sp.cos(x)], degree))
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


class _KillingBasis(object):
    """字典基：各坐标候选函数的所有乘积（每个乘积唯一，不会重复入基）。"""

    def __init__(self, opts, X):
        self.opts = opts
        self.exprs = [sp.expand(sp.prod(p)) for p in itertools.product(*opts)]
        self.trig_coords = [x for x in X
                            if any(e.has(sp.sin(x)) or e.has(sp.cos(x)) for e in self.exprs)]


def _killing_int_row(vals):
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


def _killing_sample_system(basis, kind, g2, dg2, G2, g2x, dg2x, G2x, X, n, rng):
    """在真实勾股/有理点上构造 Killing 方程的精确整数系数矩阵行。"""
    K = len(basis.exprs)
    N = n * K
    neq = n * (n + 1) // 2
    db = [[sp.diff(b, x) for b in basis.exprs] for x in X]

    tcs = set(basis.trig_coords)
    tcs |= {x for x in X
            if any(_killing_has_trig(G2[l][mm][nu], x)
                   for l in range(n) for mm in range(n) for nu in range(n))}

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

    bare_tcs = {x for x in tcs
                if any(_killing_has_bare(b, x) for b in basis.exprs)
                or any(_killing_has_bare(g2[i][j], x) for i in range(n) for j in range(n))}

    P = max(3, int(1.4 * N / neq) + 3)
    rows = []
    for _ in range(P):
        sub_trig = {}
        sub_bare = {s: sp.Rational(rng.randint(1, 19), rng.randint(1, 9))
                    for s in extra_syms}
        for x in X:
            t = sp.Rational(rng.randint(2, 37), rng.randint(1, 11))
            if x in tcs:
                sub_trig[sp.sin(x)] = 2 * t / (1 + t ** 2)
                sub_trig[sp.cos(x)] = (1 - t ** 2) / (1 + t ** 2)
                if x in bare_tcs:
                    sub_bare[x] = t
            else:
                sub_bare[x] = t

        def _val(e, _st=sub_trig, _sb=sub_bare):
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
                            gam_term = Gv[nu0][mu][nu]
                        else:
                            c_nu, c_mu = gv[nu][nu0], gv[mu][nu0]
                            dc_nu = dgv[mu][nu][nu0]
                            dc_mu = dgv[nu][mu][nu0]
                            gam_term = sum(Gv[lam][mu][nu] * gv[lam][nu0] for lam in range(n))
                        row[nu0 * K + kb] = (dc_nu * b + c_nu * dbv[mu][kb]
                                             + dc_mu * b + c_mu * dbv[nu][kb]
                                             - 2 * gam_term * b)
                rows.append(row)
    return rows, K, N, neq, P


def _killing_verify_candidates(null, basis, kind, g, ginv, G, X, n):
    """对零空间基向量做精确回代，剔除一切伪解。"""
    K = len(basis.exprs)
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
            up = _killing_raise(ginv, xi_low, n)
        else:
            up = [_gr_simp(e) for e in comp]
            xi_low = [_gr_simp(e) for e in _killing_lower(g, up, n)]
        bad, _ = _killing_check(xi_low, G, X, n)
        if bad:
            dead += 1
            continue
        sols.append({"up": [_gr_simp(e) for e in up], "low": xi_low})
    return sols, dead


def _killing_solve_cfg(basis, kind, label, g, ginv, G, g2, dg2, G2, g2x, dg2x, G2x, X, n, rng):
    rows, K, N, neq, P = _killing_sample_system(
        basis, kind, g2, dg2, G2, g2x, dg2x, G2x, X, n, rng)
    if not rows:
        return None
    A = sp.Matrix([_killing_int_row(row) for row in rows])
    t_rref = time.perf_counter()
    null = A.nullspace()
    rref_ms = (time.perf_counter() - t_rref) * 1000
    nullity = len(null)
    rank = N - nullity
    sols, dead = _killing_verify_candidates(null, basis, kind, g, ginv, G, X, n)
    return {"label": label, "kind": kind, "n_basis": K, "unknowns": N,
            "eqs": neq, "points": P, "rows": len(rows), "rank": rank,
            "nullity": nullity, "rref_ms": rref_ms, "sols": sols,
            "verified": len(sols), "rejected": dead, "skipped": False}


def _gr_killing(g, ginv, G, X, field=None, degree=2, simp=True):
    """Killing 场：判定（给 ξ^μ）或求解（字典拟设 + 精确 RREF 零空间 + 精确回代）。"""
    n = len(X)
    maxdim = n * (n + 1) // 2
    t_start = time.perf_counter()
    BUDGET = 420

    if field is not None:
        return _killing_check_field(g, G, X, n, maxdim, field, t_start)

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

    g2 = [[_killing_trignorm(g[i, j]) for j in range(n)] for i in range(n)]
    G2 = [[[_killing_trignorm(G[lam][mu][nu]) for nu in range(n)]
           for mu in range(n)] for lam in range(n)]
    dg2 = [[[_killing_trignorm(sp.diff(g2[i][j], X[sig])) for j in range(n)]
            for i in range(n)] for sig in range(n)]

    _c = sp.expand_trig
    g2x = [[_c(g2[i][j]) for j in range(n)] for i in range(n)]
    G2x = [[[_c(G2[l][mm][nu]) for nu in range(n)]
            for mm in range(n)] for l in range(n)]
    dg2x = [[[_c(dg2[sig][i][j]) for j in range(n)]
             for i in range(n)] for sig in range(n)]

    plan = [("poly/上指标 总次数≤%d" % degree, ("total", list(X), degree), "up")]
    opts, okd, why = _killing_dictionary(g2, G2, X, n, degree)
    if okd:
        b = _KillingBasis(opts, X)
        plan.append(("字典/下指标（%s）" % why, ("given", b), "low"))

    stages, best = [], []
    rng = random.Random(20261109)
    for label, spec, kind in plan:
        basis = (_KillingBasis([_killing_total_degree(spec[1], spec[2])], X)
                 if spec[0] == "total" else spec[1])
        if n * len(basis.exprs) > BUDGET:
            stages.append({"label": label, "skipped": True, "n_basis": len(basis.exprs),
                           "unknowns": n * len(basis.exprs)})
            continue
        st = _killing_solve_cfg(
            basis, kind, label, g, ginv, G, g2, dg2, G2, g2x, dg2x, G2x, X, n, rng)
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


