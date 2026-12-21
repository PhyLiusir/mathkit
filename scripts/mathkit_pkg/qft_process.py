# -*- coding: utf-8 -*-
"""标准模型粒子表、守恒律/运动学预检与微扰耦合阶解析器（纯标准库，零外部依赖）。

用于 `qft check-process` 与 `qft fc-diag`：
1. 覆盖完整 37 种 SM 粒子/反粒子（含夸克 6 味、带电轻子 3 代、中微子 3 代及 γ/g/Z/W±/H）及常见别名。
2. 毫秒级检查模型粒子集合、电荷 Q、重子数 B、轻子味数 (Le, Lmu, Ltau)、费米子数奇偶、
   色荷 triality 与单色腿禁戒、QED/QCD 严格味守恒、Furry 定理、CKM 提示及 1->n 衰变质量阈值。
3. 支持三种微扰阶数写法：
   - 精确振幅耦合阶：e^n / g_s^n / g_s^a*e^b（由 N = 2L + E - 2 换算圈数 L 并校验奇偶性）
   - 相对微扰阶：LO / NLO / NNLO（自动探测最低非零圈数 L_min，识别 h->γγ 等圈诱导过程）
   - 显式圈数：--loops L（与 --order 互斥）
"""

from __future__ import annotations

import re
from fractions import Fraction

VALID_MODELS = ("qed", "qed-all", "qcd", "ew", "sm")

QUARK_ORDER = [
    "F[3, {1}]",  # u
    "F[4, {1}]",  # d
    "F[4, {2}]",  # s
    "F[3, {2}]",  # c
    "F[4, {3}]",  # b
    "F[3, {3}]",  # t
]

# 规范粒子定义表（不包含别名）
_CANON_PARTICLES: dict[str, dict] = {
    # Quarks (up-type)
    "u": {"fa": "F[3, {1}]", "label": "u", "Q": Fraction(2, 3), "B": Fraction(1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3", "flavor": ("u", 1), "gen": (1, 1), "mass_gev": 0.00216},
    "ubar": {"fa": "-F[3, {1}]", "label": "ubar", "Q": Fraction(-2, 3), "B": Fraction(-1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3bar", "flavor": ("u", -1), "gen": (1, -1), "mass_gev": 0.00216},
    "c": {"fa": "F[3, {2}]", "label": "c", "Q": Fraction(2, 3), "B": Fraction(1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3", "flavor": ("c", 1), "gen": (2, 1), "mass_gev": 1.27},
    "cbar": {"fa": "-F[3, {2}]", "label": "cbar", "Q": Fraction(-2, 3), "B": Fraction(-1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3bar", "flavor": ("c", -1), "gen": (2, -1), "mass_gev": 1.27},
    "t": {"fa": "F[3, {3}]", "label": "t", "Q": Fraction(2, 3), "B": Fraction(1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3", "flavor": ("t", 1), "gen": (3, 1), "mass_gev": 172.76},
    "tbar": {"fa": "-F[3, {3}]", "label": "tbar", "Q": Fraction(-2, 3), "B": Fraction(-1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3bar", "flavor": ("t", -1), "gen": (3, -1), "mass_gev": 172.76},
    # Quarks (down-type)
    "d": {"fa": "F[4, {1}]", "label": "d", "Q": Fraction(-1, 3), "B": Fraction(1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3", "flavor": ("d", 1), "gen": (1, 1), "mass_gev": 0.00467},
    "dbar": {"fa": "-F[4, {1}]", "label": "dbar", "Q": Fraction(1, 3), "B": Fraction(-1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3bar", "flavor": ("d", -1), "gen": (1, -1), "mass_gev": 0.00467},
    "s": {"fa": "F[4, {2}]", "label": "s", "Q": Fraction(-1, 3), "B": Fraction(1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3", "flavor": ("s", 1), "gen": (2, 1), "mass_gev": 0.0934},
    "sbar": {"fa": "-F[4, {2}]", "label": "sbar", "Q": Fraction(1, 3), "B": Fraction(-1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3bar", "flavor": ("s", -1), "gen": (2, -1), "mass_gev": 0.0934},
    "b": {"fa": "F[4, {3}]", "label": "b", "Q": Fraction(-1, 3), "B": Fraction(1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3", "flavor": ("b", 1), "gen": (3, 1), "mass_gev": 4.18},
    "bbar": {"fa": "-F[4, {3}]", "label": "bbar", "Q": Fraction(1, 3), "B": Fraction(-1, 3), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "3bar", "flavor": ("b", -1), "gen": (3, -1), "mass_gev": 4.18},
    # Charged leptons
    "e": {"fa": "F[2, {1}]", "label": "e-", "Q": Fraction(-1), "B": Fraction(0), "Le": 1, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("e", 1), "gen": None, "mass_gev": 0.000511},
    "ebar": {"fa": "-F[2, {1}]", "label": "e+", "Q": Fraction(1), "B": Fraction(0), "Le": -1, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("e", -1), "gen": None, "mass_gev": 0.000511},
    "mu": {"fa": "F[2, {2}]", "label": "mu-", "Q": Fraction(-1), "B": Fraction(0), "Le": 0, "Lmu": 1, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("mu", 1), "gen": None, "mass_gev": 0.10566},
    "mubar": {"fa": "-F[2, {2}]", "label": "mu+", "Q": Fraction(1), "B": Fraction(0), "Le": 0, "Lmu": -1, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("mu", -1), "gen": None, "mass_gev": 0.10566},
    "tau": {"fa": "F[2, {3}]", "label": "tau-", "Q": Fraction(-1), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 1, "fermion": True, "color": "1", "flavor": ("tau", 1), "gen": None, "mass_gev": 1.77686},
    "taubar": {"fa": "-F[2, {3}]", "label": "tau+", "Q": Fraction(1), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": -1, "fermion": True, "color": "1", "flavor": ("tau", -1), "gen": None, "mass_gev": 1.77686},
    # Neutrinos
    "nue": {"fa": "F[1, {1}]", "label": "nu_e", "Q": Fraction(0), "B": Fraction(0), "Le": 1, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("nue", 1), "gen": None, "mass_gev": 0.0},
    "nuebar": {"fa": "-F[1, {1}]", "label": "nu_ebar", "Q": Fraction(0), "B": Fraction(0), "Le": -1, "Lmu": 0, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("nue", -1), "gen": None, "mass_gev": 0.0},
    "numu": {"fa": "F[1, {2}]", "label": "nu_mu", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 1, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("numu", 1), "gen": None, "mass_gev": 0.0},
    "numubar": {"fa": "-F[1, {2}]", "label": "nu_mubar", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": -1, "Ltau": 0, "fermion": True, "color": "1", "flavor": ("numu", -1), "gen": None, "mass_gev": 0.0},
    "nutau": {"fa": "F[1, {3}]", "label": "nu_tau", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 1, "fermion": True, "color": "1", "flavor": ("nutau", 1), "gen": None, "mass_gev": 0.0},
    "nutaubar": {"fa": "-F[1, {3}]", "label": "nu_taubar", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": -1, "fermion": True, "color": "1", "flavor": ("nutau", -1), "gen": None, "mass_gev": 0.0},
    # Gauge & Higgs bosons
    "g": {"fa": "V[5]", "label": "g", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": False, "color": "8", "flavor": None, "gen": None, "mass_gev": 0.0},
    "a": {"fa": "V[1]", "label": "gamma", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": False, "color": "1", "flavor": None, "gen": None, "mass_gev": 0.0},
    "z": {"fa": "V[2]", "label": "Z", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": False, "color": "1", "flavor": None, "gen": None, "mass_gev": 91.1876},
    "w-": {"fa": "V[3]", "label": "W-", "Q": Fraction(-1), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": False, "color": "1", "flavor": None, "gen": None, "mass_gev": 80.377},
    "w+": {"fa": "-V[3]", "label": "W+", "Q": Fraction(1), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": False, "color": "1", "flavor": None, "gen": None, "mass_gev": 80.377},
    "h": {"fa": "S[1]", "label": "H", "Q": Fraction(0), "B": Fraction(0), "Le": 0, "Lmu": 0, "Ltau": 0, "fermion": False, "color": "1", "flavor": None, "gen": None, "mass_gev": 125.25},
}

_ALIASES: dict[str, str] = {
    "e-": "e", "e+": "ebar",
    "mu-": "mu", "mu+": "mubar",
    "tau-": "tau", "tau+": "taubar",
    "nu_e": "nue", "nu_ebar": "nuebar",
    "nu_mu": "numu", "nu_mubar": "numubar",
    "nu_tau": "nutau", "nu_taubar": "nutaubar",
    "gamma": "a",
}

PARTICLES: dict[str, dict] = dict(_CANON_PARTICLES)
for _alias, _canon in _ALIASES.items():
    PARTICLES[_alias] = _CANON_PARTICLES[_canon]

PARTICLE_FA_MAP: dict[str, str] = {k: v["fa"] for k, v in PARTICLES.items()}

_FA_LABEL_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^-?S\[1(?:\b|,)"), "H"),
    (re.compile(r"^-?S\[2(?:\b|,)"), "G0"),
    (re.compile(r"^-?S\[3(?:\b|,)"), "G+-"),
    (re.compile(r"^-?V\[1(?:\b|,)"), "gamma"),
    (re.compile(r"^-?V\[2(?:\b|,)"), "Z"),
    (re.compile(r"^-?V\[3(?:\b|,)"), "W"),
    (re.compile(r"^-?V\[5(?:\b|,)"), "g"),
    (re.compile(r"^-?U\[1(?:\b|,)"), "gh_a"),
    (re.compile(r"^-?U\[2(?:\b|,)"), "gh_Z"),
    (re.compile(r"^-?U\[3(?:\b|,)"), "gh_W-"),
    (re.compile(r"^-?U\[4(?:\b|,)"), "gh_W+"),
    (re.compile(r"^-?U\[5(?:\b|,)"), "gh_g"),
    (re.compile(r"^-?F\[1,\s*\{1"), "nu_e"),
    (re.compile(r"^-?F\[1,\s*\{2"), "nu_mu"),
    (re.compile(r"^-?F\[1,\s*\{3"), "nu_tau"),
    (re.compile(r"^-?F\[2,\s*\{1"), "e"),
    (re.compile(r"^-?F\[2,\s*\{2"), "mu"),
    (re.compile(r"^-?F\[2,\s*\{3"), "tau"),
    (re.compile(r"^-?F\[3,\s*\{1"), "u"),
    (re.compile(r"^-?F\[3,\s*\{2"), "c"),
    (re.compile(r"^-?F\[3,\s*\{3"), "t"),
    (re.compile(r"^-?F\[4,\s*\{1"), "d"),
    (re.compile(r"^-?F\[4,\s*\{2"), "s"),
    (re.compile(r"^-?F\[4,\s*\{3"), "b"),
]


def fa_particle_label(fa_expr: str) -> str:
    """将 FeynArts 内部传播子记号（如 'V[5, {Index[Gluon, 5]}]'）转换为可读粒子名。"""
    s = str(fa_expr).strip()
    is_anti = s.startswith("-")
    for pat, name in _FA_LABEL_RULES:
        if pat.match(s):
            if is_anti and name in ("u", "d", "c", "s", "t", "b", "nu_e", "nu_mu", "nu_tau"):
                return name + "bar"
            if is_anti and name == "e":
                return "e+"
            if is_anti and name == "mu":
                return "mu+"
            if is_anti and name == "tau":
                return "tau+"
            return name
    return s


def parse_process_spec(proc_spec: str) -> tuple[list[str], list[str]]:
    if not proc_spec or "->" not in proc_spec:
        raise ValueError('过程格式错误，示例: --process "u,ubar->g,g"')
    lhs_s, rhs_s = proc_spec.split("->", 1)
    ins = [x.strip().lower() for x in lhs_s.split(",") if x.strip()]
    outs = [x.strip().lower() for x in rhs_s.split(",") if x.strip()]
    if not ins or not outs:
        raise ValueError(f"初态/末态粒子不能为空: {proc_spec!r}")
    for p in ins + outs:
        if p not in PARTICLES:
            raise ValueError(f"未知粒子记号: {p}（支持: {', '.join(sorted(PARTICLES))}）")
    return ins, outs


def format_order_str(gs_pow: int, e_pow: int) -> str:
    parts = []
    if gs_pow > 0:
        parts.append("g_s" if gs_pow == 1 else f"g_s^{gs_pow}")
    if e_pow > 0:
        parts.append("e" if e_pow == 1 else f"e^{e_pow}")
    return "*".join(parts) if parts else "1"


_COUP_FACTOR_RE = re.compile(r"^(e|g_s|gs)(?:\^(\d+))?$", re.IGNORECASE)
_REL_ORDERS = {"LO": 0, "NLO": 1, "NNLO": 2}


def parse_perturbation_order(
    order_spec: str | None,
    n_ext: int,
    model: str,
    loops_opt: int | None = None,
    *,
    force: bool = False,
    default_relative: bool = False,
) -> dict:
    """解析微扰耦合阶或显式圈数，执行 N = 2L + E - 2 拓扑与模型兼容性校验。"""
    if order_spec is not None and loops_opt is not None:
        raise ValueError("--order 与 --loops 不能同时指定")

    if loops_opt is not None:
        if loops_opt < 0:
            raise ValueError(f"--loops 必须是非负整数，收到: {loops_opt}")
        if loops_opt > 3 and not force:
            raise ValueError("圈数 L > 3 拓扑组合爆炸；如需强行尝试请加 --force")
        return {
            "kind": "loops",
            "raw": f"L={loops_opt}",
            "order_str": f"L={loops_opt}",
            "loops": int(loops_opt),
            "offset": None,
            "gs_pow": None,
            "e_pow": None,
            "total_coupling_power": 2 * int(loops_opt) + n_ext - 2,
            "possible": True,
            "reasons": [],
        }

    if order_spec is None:
        if default_relative:
            order_spec = "LO"
        else:
            return {
                "kind": "none",
                "raw": None,
                "order_str": f"N = 2L + {n_ext - 2}",
                "loops": None,
                "offset": None,
                "gs_pow": None,
                "e_pow": None,
                "total_coupling_power": None,
                "possible": True,
                "reasons": [],
            }

    raw = str(order_spec).strip()
    if not raw:
        raise ValueError("--order 不能为空")
    if "alpha" in raw.lower():
        raise ValueError(
            "请使用振幅耦合阶 e^n / g_s^n / g_s^a*e^b（截面 O(alpha^k) 对应树图振幅 O(e^k)）或相对阶 LO / NLO / NNLO"
        )

    up = raw.upper()
    if up in _REL_ORDERS:
        return {
            "kind": "relative",
            "raw": raw,
            "order_str": up,
            "loops": None,
            "offset": _REL_ORDERS[up],
            "gs_pow": None,
            "e_pow": None,
            "total_coupling_power": None,
            "possible": True,
            "reasons": [],
        }

    tokens = [t for t in re.split(r"[\s*]+", raw) if t]
    if not tokens:
        raise ValueError(f"无法解析 --order: {raw!r}")
    gs_pow = 0
    e_pow = 0
    for tok in tokens:
        m = _COUP_FACTOR_RE.match(tok)
        if not m:
            raise ValueError(
                f"无法解析微扰阶记号 {tok!r}（支持 e^n、g_s^n、g_s^a*e^b 或 LO/NLO/NNLO）"
            )
        cname = m.group(1).lower()
        pwr = int(m.group(2)) if m.group(2) is not None else 1
        if cname == "e":
            e_pow += pwr
        else:
            gs_pow += pwr

    total_n = gs_pow + e_pow
    norm_str = format_order_str(gs_pow, e_pow)
    reasons: list[str] = []

    if gs_pow > 0 and model in ("qed", "qed-all", "ew"):
        reasons.append(f"模型 {model} 不含强耦合 g_s，无法产生 {norm_str}")
    if e_pow > 0 and model == "qcd":
        reasons.append(f"模型 qcd 不含电弱耦合 e，无法产生 {norm_str}")

    if n_ext < 2:
        reasons.append(f"外线总数 E={n_ext} < 2，无法构成有效费曼图")
        return {
            "kind": "exact",
            "raw": raw,
            "order_str": norm_str,
            "loops": None,
            "offset": None,
            "gs_pow": gs_pow,
            "e_pow": e_pow,
            "total_coupling_power": total_n,
            "possible": False,
            "reasons": reasons,
        }

    diff = total_n - n_ext + 2
    if diff < 0:
        reasons.append(
            f"阶数过低：外线总数 E={n_ext} 的连通图最低振幅耦合阶为 N={n_ext - 2}（给定 N={total_n}）"
        )
        return {
            "kind": "exact",
            "raw": raw,
            "order_str": norm_str,
            "loops": None,
            "offset": None,
            "gs_pow": gs_pow,
            "e_pow": e_pow,
            "total_coupling_power": total_n,
            "possible": False,
            "reasons": reasons,
        }

    if diff % 2 != 0:
        reasons.append(
            f"耦合阶奇偶性不匹配：E={n_ext} 时连通图满足 N = 2L + {n_ext - 2}（需与 {n_ext - 2} 同奇偶，给定 {norm_str} 的 N={total_n}）"
        )
        return {
            "kind": "exact",
            "raw": raw,
            "order_str": norm_str,
            "loops": None,
            "offset": None,
            "gs_pow": gs_pow,
            "e_pow": e_pow,
            "total_coupling_power": total_n,
            "possible": False,
            "reasons": reasons,
        }

    loops = diff // 2
    if loops > 3 and not force:
        raise ValueError(f"阶数 {norm_str} 对应圈数 L={loops} > 3，拓扑组合爆炸；如需强行尝试请加 --force")

    return {
        "kind": "exact",
        "raw": raw,
        "order_str": norm_str,
        "loops": loops,
        "offset": None,
        "gs_pow": gs_pow,
        "e_pow": e_pow,
        "total_coupling_power": total_n,
        "possible": len(reasons) == 0,
        "reasons": reasons,
    }


def default_model_for_process(ins: list[str], outs: list[str]) -> str:
    """仅当用户未显式指定 --model 时，按外线粒子推断最小合理模型。"""
    ps = [PARTICLES[p] for p in ins + outs]
    if all(p["color"] != "1" for p in ps):
        return "qcd"
    if all(p["label"] == "gamma" or (p["color"] == "1" and p["Q"] != 0 and p["fermion"]) for p in ps):
        return "qed"
    return "sm"


def check_process_rules(
    proc_spec: str,
    model: str | None = None,
    order_spec: str | None = None,
    loops_opt: int | None = None,
    *,
    force: bool = False,
) -> dict:
    """纯 Python 执行模型粒子集、守恒律、Furry 定理、微扰阶与衰变阈值预检。"""
    ins, outs = parse_process_spec(proc_spec)
    m = (model or "sm").lower()
    if m not in VALID_MODELS:
        raise ValueError(f"不支持的模型: {m}（可选: {', '.join(VALID_MODELS)}）")

    in_objs = [PARTICLES[p] for p in ins]
    out_objs = [PARTICLES[p] for p in outs]
    all_objs = in_objs + out_objs
    n_in, n_out = len(ins), len(outs)
    n_ext = n_in + n_out

    checks: dict[str, str] = {}
    reasons: list[str] = []
    notes: list[str] = []

    # 1. 模型允许粒子集合
    bad_model = []
    if m in ("qed", "qed-all"):
        for p in all_objs:
            if not (p["label"] == "gamma" or (p["fermion"] and p["Q"] != 0)):
                bad_model.append(p["label"])
    elif m == "qcd":
        for p in all_objs:
            if p["color"] == "1":
                bad_model.append(p["label"])
    elif m == "ew":
        for p in all_objs:
            if p["label"] == "g":
                bad_model.append(p["label"])
    if bad_model:
        uniq = ", ".join(dict.fromkeys(bad_model))
        checks["model_particles"] = "FAIL"
        reasons.append(f"模型 {m} 不包含外线粒子: {uniq}")
    else:
        checks["model_particles"] = "PASS"

    # 2. 电荷 Q
    q_in = sum((p["Q"] for p in in_objs), Fraction(0))
    q_out = sum((p["Q"] for p in out_objs), Fraction(0))
    if q_in != q_out:
        checks["charge_Q"] = "FAIL"
        reasons.append(f"违反电荷守恒: Q_in={q_in} != Q_out={q_out}")
    else:
        checks["charge_Q"] = "PASS"

    # 3. 重子数 B
    b_in = sum((p["B"] for p in in_objs), Fraction(0))
    b_out = sum((p["B"] for p in out_objs), Fraction(0))
    if b_in != b_out:
        checks["baryon_B"] = "FAIL"
        reasons.append(f"违反重子数守恒: B_in={b_in} != B_out={b_out}")
    else:
        checks["baryon_B"] = "PASS"

    # 4. 三代轻子数
    bad_lep = []
    for key, label in (("Le", "L_e"), ("Lmu", "L_mu"), ("Ltau", "L_tau")):
        li = sum(p[key] for p in in_objs)
        lo = sum(p[key] for p in out_objs)
        if li != lo:
            bad_lep.append(f"{label}({li}->{lo})")
    if bad_lep:
        checks["lepton_flavor"] = "FAIL"
        reasons.append("违反分代轻子数守恒: " + ", ".join(bad_lep))
    else:
        checks["lepton_flavor"] = "PASS"

    # 5. 费米子数奇偶 / 角动量
    nf_tot = sum(1 for p in all_objs if p["fermion"])
    if nf_tot % 2 != 0:
        checks["fermion_parity"] = "FAIL"
        reasons.append(f"违反费米子数奇偶/角动量守恒: 外线费米子总数 {nf_tot} 为奇数")
    else:
        checks["fermion_parity"] = "PASS"

    # 6. 色荷 triality + 单色腿禁戒
    tri_in = sum((1 if p["color"] == "3" else (-1 if p["color"] == "3bar" else 0)) for p in in_objs)
    tri_out = sum((1 if p["color"] == "3" else (-1 if p["color"] == "3bar" else 0)) for p in out_objs)
    n_colored = sum(1 for p in all_objs if p["color"] != "1")
    if (tri_in - tri_out) % 3 != 0:
        checks["color_singlet"] = "FAIL"
        reasons.append(f"违反色荷 triality 守恒: (N3-N3bar)_in={tri_in} vs _out={tri_out} (mod 3 != 0)")
    elif n_colored == 1:
        checks["color_singlet"] = "FAIL"
        reasons.append("违反色单态要求: 仅有 1 条带色外线，无法与其余色单态腿构成色单态（Tr(T^a)=0）")
    else:
        checks["color_singlet"] = "PASS"

    # 7. QED/QCD 严格逐味费米子守恒；EW/SM 检查 CKM 代混合
    if m in ("qed", "qed-all", "qcd"):
        flv_in: dict[str, int] = {}
        flv_out: dict[str, int] = {}
        for p in in_objs:
            if p["flavor"] is not None:
                name, sgn = p["flavor"]
                flv_in[name] = flv_in.get(name, 0) + sgn
        for p in out_objs:
            if p["flavor"] is not None:
                name, sgn = p["flavor"]
                flv_out[name] = flv_out.get(name, 0) + sgn
        all_flvs = sorted(set(flv_in) | set(flv_out))
        bad_flv = [f"{k}({flv_in.get(k, 0)}->{flv_out.get(k, 0)})" for k in all_flvs if flv_in.get(k, 0) != flv_out.get(k, 0)]
        if bad_flv:
            checks["flavor"] = "FAIL"
            reasons.append(f"模型 {m} 严格保持各费米子味数，不守恒: " + ", ".join(bad_flv))
        else:
            checks["flavor"] = "PASS"
    else:
        checks["flavor"] = "PASS"
        if b_in == b_out:
            gen_in = {1: 0, 2: 0, 3: 0}
            gen_out = {1: 0, 2: 0, 3: 0}
            for p in in_objs:
                if p["gen"] is not None:
                    gen_in[p["gen"][0]] += p["gen"][1]
            for p in out_objs:
                if p["gen"] is not None:
                    gen_out[p["gen"][0]] += p["gen"][1]
            if gen_in != gen_out:
                checks["ckm_note"] = "WARN"
                notes.append("需要非对角 CKM 混合（FeynArts 默认 $CKM=False 时可能返回 0 图）")

    # 8. Furry 定理（QED 奇数条纯外光子线）
    if m in ("qed", "qed-all") and all(p["label"] == "gamma" for p in all_objs) and n_ext >= 3 and n_ext % 2 == 1:
        checks["furry_theorem"] = "FAIL"
        reasons.append("违反 Furry 定理（QED 中奇数条外光子线的电荷共轭 C=(-1)^E=-1 在微扰各阶精确抵消）")
    else:
        checks["furry_theorem"] = "PASS"

    lagrangian_allowed = len(reasons) == 0

    # 9. 微扰阶数解析与拓扑奇偶校验
    order_info = parse_perturbation_order(order_spec, n_ext, m, loops_opt=loops_opt, force=force)
    if not order_info["possible"]:
        checks["perturbation_order"] = "FAIL"
        reasons.extend(order_info["reasons"])
    else:
        checks["perturbation_order"] = "PASS"

    # 10. 1 -> n (n >= 2) 在壳衰变质量阈值
    onshell_decay_allowed: bool | None = None
    if n_in == 1 and n_out >= 2:
        m_in = in_objs[0]["mass_gev"]
        m_out_sum = sum(p["mass_gev"] for p in out_objs)
        if m_in == 0.0 and m_out_sum == 0.0:
            onshell_decay_allowed = False
            checks["kinematics"] = "WARN"
            notes.append("无质量 1->n 在壳衰变相空间退化（离壳顶点/子过程仍可存在）")
        elif m_in < m_out_sum:
            onshell_decay_allowed = False
            checks["kinematics"] = "WARN"
            notes.append(
                f"在壳衰变运动学禁戒（质能阈值不足: m_in={m_in:g} GeV < sum(m_out)={m_out_sum:g} GeV；离壳顶点/子过程仍可存在）"
            )
        else:
            onshell_decay_allowed = True
            checks["kinematics"] = "PASS"

    possible = lagrangian_allowed and bool(order_info["possible"])
    return {
        "ok": True,
        "process": proc_spec,
        "in_particles": [p["label"] for p in in_objs],
        "out_particles": [p["label"] for p in out_objs],
        "n_ext": n_ext,
        "model": m,
        "possible": possible,
        "lagrangian_allowed": lagrangian_allowed,
        "onshell_decay_allowed": onshell_decay_allowed,
        "order_info": order_info,
        "loops": order_info["loops"],
        "order": order_info["order_str"],
        "allowed_order_formula": f"N = 2L + {max(0, n_ext - 2)} (L >= 0)",
        "checks": checks,
        "reasons": reasons,
        "notes": notes,
    }
