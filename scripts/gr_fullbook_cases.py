# -*- coding: utf-8 -*-
"""mathkit × 全书剩余素材的补充用例（习题 / 空白章 / 长推导锚点）。

与 mathkit_gr_testbed.py 同风格，可分批跑、按 id 合并结果。
用法： python mathkit_fullbook_cases.py [--only F01,F02]
输出： mathkit_fullbook_results.json / mathkit_fullbook_report.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
PY = sys.executable
MK = str(HERE / "mathkit.py")
SCHW = "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2"
FRW0 = "-1,a(t)^2,a(t)^2*r^2,a(t)^2*r^2*sin(theta)^2"
# Kerr BL 的 Σ、Δ 直接展开（用户给全 4×4 矩阵，不用简写符号）
KERR = ("[[-(1-2*M*r/(r^2+a^2*cos(theta)^2)),0,0,"
        "-2*M*a*r*sin(theta)^2/(r^2+a^2*cos(theta)^2)],"
        "[0,(r^2+a^2*cos(theta)^2)/(r^2-2*M*r+a^2),0,0],"
        "[0,0,r^2+a^2*cos(theta)^2,0],"
        "[-2*M*a*r*sin(theta)^2/(r^2+a^2*cos(theta)^2),0,0,"
        "(r^2+a^2+2*M*a^2*r*sin(theta)^2/(r^2+a^2*cos(theta)^2))*sin(theta)^2]]")

# (id, 书中位置, 用途, 命令, 模式, 期望, 超时)
CASES = [
    ("F01", "第6章 狭义相对论 p150 洛伦兹变换", "Lorentz boost 矩阵行列式 = 1",
     ["linalg", "det", "[[1/sqrt(1-v^2),-v/sqrt(1-v^2)],[-v/sqrt(1-v^2),1/sqrt(1-v^2)]]"],
     "exact", "1", 90),
    ("F02", "第7章 GR 基础 p209", "Minkowski 度规标量曲率 = 0（平直）",
     ["tensor", "scalar", "--diag", "-1,1,1,1", "t,x,y,z"], "exact", "0", 90),
    ("F03", "第7章 GR 基础 p210", "平直时空 Ricci 全零",
     ["tensor", "ricci", "--diag", "-1,1,1,1", "t,x,y,z"],
     "contains", "全部分量为零", 90),
    ("F04", "第9章 Schwarzschild 视界", "f(r)=1−2M/r 的零点 r=2M",
     ["solve", "1-2*M/r", "r"], "contains", "2*M", 60),
    ("F05", "第9章 有效势（测地线）", "对 (1−2M/r)(1+L²/r²) 求导找圆轨道条件",
     ["diff", "(1-2*M/r)*(1+L^2/r^2)", "r"], "manual", "人工核对极值方程", 60),
    ("F06", "第14章 参考系 / 转动", "Fermi-Walker 型二阶 ODE（自带回代验证）",
     ["dsolve", "Derivative(f(t),t,2)+w^2*f(t)=0", "f(t)"],
     "contains", "PASS", 90),
    ("F07", "第16章 KN 黑洞视界", "含电荷 Q 的视界根（用 --sym 保护物理符号）",
     ["--sym", "Q:real,M:real,a:real,r:real", "solve", "r^2-2*M*r+a^2+Q^2", "r"],
     "contains", "sqrt", 60),
    ("F08", "第16章 表面引力 κ", "Kerr κ 表达式化简保留 sqrt(M²−a²)",
     ["simplify", "(M+sqrt(M^2-a^2)-(M-sqrt(M^2-a^2)))/(2*((M+sqrt(M^2-a^2))^2+a^2))"],
     "contains", "sqrt", 90),
    ("F09", "附录B 量子力学数学基础", "自伴矩阵本征值为实数（Hermitian）",
     ["linalg", "eigen", "[[1,I],[-I,1]]"], "contains", "2", 90),
    ("F10", "附录C 几何相", "复相位幺正性 e^{iθ}e^{-iθ}=1",
     ["simplify", "exp(I*theta)*exp(-I*theta)"], "exact", "1", 60),
    ("F11", "附录D 能量条件", "理想流体 T_ab 的本征值含 ρ 与 p",
     ["linalg", "eigen", "[[rho,0,0,0],[0,p,0,0],[0,0,p,0],[0,0,0,p]]"],
     "contains", "rho", 90),
    ("F12", "附录G 李群李代数", "su(2) 结构常数伴随矩阵奇异 ⇒ det=0",
     ["linalg", "det", "[[0,1,0],[-1,0,0],[0,0,0]]"], "exact", "0", 60),
    ("F13", "附录H Noether 守恒流", "∇_μJ^μ=ρ̇+3(ȧ/a)ρ",
     ["tensor", "divergence", "[rho(t),0,0,0]", "--diag", FRW0, "t,r,theta,phi"],
     "exact", "Derivative(rho(t), t) + 3*rho(t)*Derivative(a(t), t)/a(t)", 120),
    # ---- 2026-11-09：P1/P2 落地后，这四条「缺口确认」已失效，翻转为「已补」的正向断言 ----
    # 旧版都是 mode="gap"（rc≠0 或含「未知」即算过）。命令补上后 F14/F15/F18 仍会
    # 因为参数不足而 rc≠0，混过去；F16 则因 tensor np 真的跑通而 FAIL。四种都是假象。
    ("F14", "附录I 纤维丛与规范场", "已补：F_μν=∂A−∂A 由 gauge field 给出",
     ["gauge", "field", "[0,-B*y/2,B*x/2,0]", "t,x,y,z"], "contains", "[F_12] = B", 60),
    ("F15", "第15章 拉氏/哈氏形式", "已补：Euler–Lagrange 由 variation 给出（含独立重算对账）",
     ["variation", "Derivative(q(t),t)^2/2 - q(t)^2/2", "q(t)", "t"],
     "contains", "对账 全部一致 → PASS", 60),
    ("F16", "§8.7 NP 形式（选读）", "已补：Schwarzschild Ψ₂=−M/r³、其余为 0、Petrov D",
     ["tensor", "np", "--diag", SCHW, "t,r,theta,phi"], "contains", "Psi2 = -M/r**3", 120),
    ("F17", "§3.4 黎曼曲率定义（证明）", "Bianchi 恒等式自洽校验（P0-3 已补，原缺口）",
     ["tensor", "bianchi", "--diag", SCHW, "t,r,theta,phi"],
     "contains", "总计 3 项检查，PASS 3 / FAIL 0", 120),
    ("F18", "附录F Frobenius 定理", "已补：微分形式楔积 A∧B=(ad−bc)dx∧dy",
     ["forms", "wedge", "0:a;1:b", "0:c;1:d", "--degree", "1,1", "x,y"],
     "contains", "a*d - b*c", 60),
    ("F19", "P0-1 扩展验收：委托层", "修复验收：--physics 放在委托命令前不再破坏参数解析",
     ["--physics", "solve", "r^2-2*M*r+a^2+Q^2", "r"],
     "contains", "M + sqrt", 60),
    ("F20", "§13.2 稳态轴对称 / Kerr", "已补：--sparse 在 60 s 内给出 Kerr R=0（严格符号证明）",
     ["tensor", "scalar", "--sparse", KERR, "t,r,theta,phi"],
     "contains", "严格符号证明 R≡0", 120),
]


def run_case(c) -> dict:
    cid, src, topic, args, mode, expect, timeout = c
    t0 = time.time()
    try:
        r = subprocess.run([PY, MK, *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        out, err, rc = r.stdout or "", r.stderr or "", r.returncode
    except subprocess.TimeoutExpired:
        out, err, rc = "", "TIMEOUT", -9
    text = out + "\n" + err
    result = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("结果:"):
            result = s[3:].strip()
        elif s.startswith("化简:") and not result:
            result = s[3:].strip()
    if mode == "exact":
        ok = result == expect
    elif mode == "contains":
        ok = expect in text
    elif mode == "gap":
        ok = (rc != 0) or any(k in text for k in ("未知", "unrecognized", "invalid choice", "usage:"))
    else:
        ok = None
    return {"id": cid, "source": src, "topic": topic,
            "cmd": "mathkit.py " + " ".join(args), "mode": mode, "expect": expect,
            "result": result, "ok": ok, "rc": rc, "seconds": round(time.time() - t0, 1),
            "stdout": out[-2000:], "stderr": err[-600:]}


def main() -> int:
    global PY, MK
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--python", default=PY)
    ap.add_argument("--mathkit", default=MK)
    a = ap.parse_args()
    PY, MK = a.python, a.mathkit
    sel = {x.strip() for x in a.only.split(",") if x.strip()}
    out_json = HERE / "mathkit_fullbook_results.json"
    prior = {}
    if out_json.exists():
        try:
            prior = {r["id"]: r for r in json.loads(out_json.read_text(encoding="utf-8"))}
        except Exception:
            prior = {}
    fresh = []
    for c in CASES:
        if sel and c[0] not in sel:
            continue
        r = run_case(c)
        prior[r["id"]] = r
        fresh.append(r)
        mark = {True: "PASS", False: "FAIL", None: "MANUAL"}[r["ok"]]
        print(f"[{r['id']}] {mark:<6} {r['seconds']:>5.1f}s  {r['topic'][:44]:<46} → {r['result'][:56]}",
              flush=True)
    rows = [prior[k] for k in sorted(prior)]
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 全书剩余素材补充用例 · 实测结果", "",
             "| ID | 书中位置 | 用途 | 期望 | 实测 | 判定 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        mark = {True: "✅ PASS", False: "❌ FAIL", None: "⚙ MANUAL"}[r["ok"]]
        lines.append(f"| {r['id']} | {r['source']} | {r['topic']} | `{r['expect'][:30]}` | "
                     f"`{r['result'][:46]}` | {mark} |")
    (HERE / "mathkit_fullbook_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n汇总：{sum(1 for r in rows if r['ok'] is True)} PASS / "
          f"{sum(1 for r in rows if r['ok'] is False)} FAIL / "
          f"{sum(1 for r in rows if r['ok'] is None)} MANUAL")
    return 1 if any(r["ok"] is False for r in fresh) else 0


if __name__ == "__main__":
    raise SystemExit(main())
