# -*- coding: utf-8 -*-
"""mathkit × 《微分几何入门与广义相对论》测试用例集（可复现）。

用途：检验 mathkit 在 GR / 微分几何符号推导上的现有能力，并把书中内容
      映射成「已覆盖 / 半自动 / 缺口」三类。每条用例都标注 PDF 物理页码。

运行：
  python mathkit_gr_testbed.py                 # 全部
  python mathkit_gr_testbed.py --only T04,T05 # 只跑指定用例
输出：
  mathkit_gr_testbed_results.json   （完整 stdout/stderr/耗时）
  mathkit_gr_testbed_report.md      （判定摘要表）
"""
from __future__ import annotations

import argparse
import json
import re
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
DS = "-(1-L*r^2/3),1/(1-L*r^2/3),r^2,r^2*sin(theta)^2"
RN = "-(1-2*M/r+Q^2/r^2),1/(1-2*M/r+Q^2/r^2),r^2,r^2*sin(theta)^2"
FRW0 = "-1,a(t)^2,a(t)^2*r^2,a(t)^2*r^2*sin(theta)^2"
EF = ("[[-(1-2*M/r),1,0,0],[1,0,0,0],[0,0,r^2,0],"
      "[0,0,0,r^2*sin(theta)^2]]")
S = "r^2+a^2*cos(theta)^2"
D = "r^2-2*M*r+a^2"
KERR = ("[[-(1-2*M*r/(" + S + ")),0,0,-2*M*a*r*sin(theta)^2/(" + S + ")],"
        "[0,(" + S + ")/(" + D + "),0,0],"
        "[0,0,(" + S + "),0],"
        "[-2*M*a*r*sin(theta)^2/(" + S + "),0,0,"
        "(r^2+a^2+2*M*r*a^2*sin(theta)^2/(" + S + "))*sin(theta)^2]]")

# (id, 书中位置, 测试点, 命令参数, 判据类型, 期望/说明, 超时秒)
CASES = [
    ("T01", "§3.4 / 附录J J.1", "2D 球面标量曲率（基线）",
     ["tensor", "scalar", "--diag", "1,sin(theta)^2", "theta,phi"],
     "exact", "2", 90),
    ("T02", "§9.1 施瓦西度规", "真空解的 Kretschmann 标量（基线）",
     ["tensor", "kretschmann", "--diag", SCHW, "t,r,theta,phi"],
     "exact", "48*M**2/r**6", 90),
    ("T03", "§9.1 / §12.1", "Schwarzschild 的 Weyl 张量（Petrov D）",
     ["tensor", "weyl", "--diag", SCHW, "t,r,theta,phi"],
     "contains", "无迹", 120),
    ("T04", "附录J §J.1 常曲率空间 p1167", "de Sitter 静态坐标标量曲率 R=4Λ",
     ["tensor", "scalar", "--diag", DS, "t,r,theta,phi"],
     "exact", "4*L", 120),
    ("T05", "附录J §J.1", "de Sitter 的 Kretschmann K=8Λ²/3",
     ["tensor", "kretschmann", "--diag", DS, "t,r,theta,phi"],
     "exact", "8*L**2/3", 150),
    ("T06", "附录J §J.1", "de Sitter 共形平坦 ⇒ Weyl=0",
     ["tensor", "weyl", "--diag", DS, "t,r,theta,phi"],
     "contains", "全部分量为零", 150),
    ("T07", "§10.2 宇宙论 p374+", "FRW(k=0) 里奇张量含 ä/a 项",
     ["tensor", "ricci", "--diag", FRW0, "t,r,theta,phi"],
     "contains", "Derivative(a(t), t)", 180),
    ("T08", "§10.2 弗里德曼方程", "FRW(k=0) 标量曲率 R=6(ä/a+ȧ²/a²)",
     ["tensor", "scalar", "--diag", FRW0, "t,r,theta,phi"],
     "contains", "Derivative(a(t), t)", 180),
    ("T09", "§9.4 Kruskal/Eddington 坐标", "非对角度规 + 标量坐标不变性（EF 坐标 K 应不变）",
     ["tensor", "kretschmann", EF, "v,r,theta,phi"],
     "exact", "48*M**2/r**6", 240),
    ("T10", "§13.2 Kerr 度规 p574+", "非对角 4×4 度规求逆 / 行列式 Σ",
     ["tensor", "metric", KERR, "t,r,theta,phi"],
     "contains", "det", 240),
    ("T11", "§13.2 Kerr 度规", "已知缺口：默认 scalar 路径在 Kerr 上 300 s 超时（解法 --sparse，见 F20）",
     ["tensor", "scalar", KERR, "t,r,theta,phi"],
     "exact", "0", 300),
    ("T12", "§8.4 RN 解 p277 / §13.1", "带电球对称解：R=0（需 --physics 保护电荷符号 Q）",
     ["--physics", "tensor", "scalar", "--diag", RN, "t,r,theta,phi"],
     "exact", "0", 120),
    ("T13", "§4.3 Killing 场 p108-110", "Killing 判定：∂_t 是 Killing，r∂_t 不是（P0-2 已补）",
     ["tensor", "killing", "--field", "1,0,0,0",
      "--diag", SCHW, "t,r,theta,phi"],
     "contains", "→ PASS", 120),
    ("T14", "§3.4 比安基恒等式 p94", "Bianchi 三项自洽校验（P0-3 已补）",
     ["tensor", "bianchi", "--diag", SCHW, "t,r,theta,phi"],
     "contains", "总计 3 项检查，PASS 3 / FAIL 0", 120),
    # ---- 2026-11-09：命令补齐后，这三条「缺口确认」已失效，翻转为正向断言 ----
    # 旧版 mode="gap"（rc≠0 即算过）现在会因为「参数不足」而假 PASS，是假象。
    ("T15", "§4.3 Killing 矢量 p109", "已补：Killing 场拟设求解（Schwarzschild 得 2，漏解已知边界）",
     ["tensor", "killing", "--diag", SCHW, "t,r,theta,phi"],
     "contains", "Killing 场维数 = 2", 120),
    ("T16", "§4.2 李导数 p106", "已补：李导数算符 L_v g_μν（= Killing 方程左端）",
     ["tensor", "lie", "--metric", "--along", "1,0,0,0", "--diag", SCHW, "t,r,theta,phi"],
     "contains", "L_v g", 120),
    ("T17", "§5.7 Cartan 结构方程 p141", "已补：微分形式楔积 A∧B=(ad−bc)dx∧dy",
     ["forms", "wedge", "0:a;1:b", "0:c;1:d", "--degree", "1,1", "x,y"],
     "contains", "a*d - b*c", 60),
    ("T18", "附录I 纤维丛 / 旋量", "已有能力：γ 代数缩并（dirac）",
     ["dirac", "gamma^mu gamma^nu gamma_mu"],
     "exact", "-2*gamma^nu", 60),
    ("T19", "附录G 李群李代数 p732+", "已有能力：SU(2) Clebsch-Gordan",
     ["cg", "1/2", "1/2", "1", "1/2", "-1/2", "0"],
     "contains", "sqrt", 60),
    ("T20", "§2.6 抽象指标 / §3.4", "已有能力：metric-compat 恒等式（联络自检）",
     ["tensor", "metric-compat", "--diag", "1,sin(theta)^2", "theta,phi"],
     "contains", "PASS", 90),
    ("T21", "§8.4 / §13.1 RN 解", "电磁场源使 Ricci≠0（R_θθ=Q²/r²）",
     ["--physics", "tensor", "ricci", "--diag", RN, "t,r,theta,phi"],
     "contains", "Q**2", 120),
    ("T22", "§10.2 弗里德曼方程", "FRW(k=0) 的 Einstein 张量 G_00=3ȧ²/a²",
     ["tensor", "einstein", "--diag", FRW0, "t,r,theta,phi"],
     "contains", "Derivative(a(t), t)**2", 180),
    ("T23", "§9.2 施瓦西测地线", "测地线方程自动展开",
     ["tensor", "geodesic", "--diag", SCHW, "t,r,theta,phi"],
     "contains", "v_", 120),
    ("T24", "附录H Noether 守恒流", "密度守恒：∇_μJ^μ=ρ̇+3(ȧ/a)ρ",
     ["tensor", "divergence", "[rho(t),0,0,0]", "--diag", FRW0, "t,r,theta,phi"],
     "contains", "Derivative(rho(t), t)", 150),
    ("T25", "§10 宇宙论 / §12.1 共形", "FRW 共形平坦 ⇒ Weyl=0",
     ["tensor", "weyl", "--diag", FRW0, "t,r,theta,phi"],
     "contains", "全部分量为零", 180),
    ("T26", "§13.2 Kerr 视界 r±", "代数层：Δ=r²−2Mr+a²=0 的根",
     ["solve", "r^2-2*M*r+a^2", "r"],
     "contains", "sqrt", 60),
    ("T27", "附录J §J.2 反德西特", "AdS 静态坐标 R=−4l（号差与符号一致性）",
     ["tensor", "scalar", "--diag",
      "-(1+l*r^2/3),1/(1+l*r^2/3),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "exact", "-4*l", 120),
]


def run_case(case) -> dict:
    cid, src, topic, args, mode, expect, timeout = case
    t0 = time.time()
    try:
        r = subprocess.run([PY, MK, *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        out, err, rc = r.stdout or "", r.stderr or "", r.returncode
    except subprocess.TimeoutExpired:
        out, err, rc = "", "TIMEOUT", -9
    dt = time.time() - t0
    text = out + "\n" + err
    result_line = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("结果:"):
            result_line = s[3:].strip()
        elif s.startswith("化简:") and not result_line:
            result_line = s[3:].strip()
    if mode == "exact":
        ok = result_line == expect
    elif mode == "contains":
        ok = expect in text
    elif mode == "gap":
        ok = (rc != 0) or any(k in text for k in ("未知", "unrecognized", "invalid choice", "usage:"))
    else:
        ok = None
    return {"id": cid, "source": src, "topic": topic, "cmd": "mathkit.py " + " ".join(args),
            "mode": mode, "expect": expect, "result": result_line,
            "ok": ok, "rc": rc, "seconds": round(dt, 1),
            "stdout": out[-2500:], "stderr": err[-800:]}


def main() -> int:
    global PY, MK
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--python", default=PY)
    ap.add_argument("--mathkit", default=MK)
    a = ap.parse_args()
    PY, MK = a.python, a.mathkit
    sel = {x.strip() for x in a.only.split(",") if x.strip()}
    cases = [c for c in CASES if not sel or c[0] in sel]
    out_json = HERE / "mathkit_gr_testbed_results.json"
    prior = {}
    if out_json.exists():                       # 分批运行：合并已有结果，不覆盖
        try:
            prior = {r["id"]: r for r in json.loads(out_json.read_text(encoding="utf-8"))}
        except Exception:
            prior = {}
    fresh = []
    for c in cases:
        r = run_case(c)
        prior[r["id"]] = r
        fresh.append(r)
        mark = {True: "PASS", False: "FAIL", None: "MANUAL"}[r["ok"]]
        print(f"[{r['id']}] {mark:<6} {r['seconds']:>6.1f}s  {r['topic'][:42]:<44} "
              f"→ {r['result'][:60]}", flush=True)
    rows = [prior[k] for k in sorted(prior)]
    out_json.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# mathkit × 《微分几何入门与广义相对论》实测结果", "",
             "| ID | 书中位置 | 测试点 | 期望 | 实测 | 判定 | 耗时 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = {True: "✅ PASS", False: "❌ FAIL", None: "⚙ MANUAL"}[r["ok"]]
        lines.append(f"| {r['id']} | {r['source']} | {r['topic']} | `{r['expect'][:34]}` | "
                     f"`{r['result'][:44]}` | {mark} | {r['seconds']}s |")
    lines += ["", "> 判定：exact/contains 与 CLI 输出比对；gap = 期望命令不存在（缺口成立）；"
              "manual = 工具能算但需人工解释。", ""]
    (HERE / "mathkit_gr_testbed_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n结果：{sum(1 for r in rows if r['ok'] is True)} PASS / "
          f"{sum(1 for r in rows if r['ok'] is False)} FAIL / "
          f"{sum(1 for r in rows if r['ok'] is None)} MANUAL")
    return 1 if any(r["ok"] is False for r in fresh) else 0


if __name__ == "__main__":
    raise SystemExit(main())
