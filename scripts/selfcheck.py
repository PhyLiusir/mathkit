#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mathkit 自检：逐条跑命令，校验返回码与关键片段。"""
import argparse
import concurrent.futures
import os
import subprocess
import sys
import tempfile

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
TOOL = os.path.join(HERE, "mathkit.py")

CASES = [
    # (args, 期望片段)
    (["expand", "(x+1)^3"], "x**3"),
    (["factor", "x^2-1"], "(x - 1)*(x + 1)"),
    (["simplify", "sin(x)^2+cos(x)^2"], "1"),
    (["apart", "1/(x^2-1)", "x"], "x - 1"),
    (["together", "1/x+1/(x+1)"], "2*x + 1"),
    (["cancel", "(x^2-1)/(x-1)"], "x + 1"),
    (["trigsimp", "sin(x)^2+cos(x)^2"], "1"),
    (["logcombine", "log(x)+log(x+1)"], "log(x*(x + 1))"),
    (["powsimp", "x^a*x^b"], "x**(a + b)"),
    (["radsimp", "1/(sqrt(2)+1)"], "sqrt{2}"),
    (["collect", "x*y+x*z", "x"], "x*(y + z)"),
    (["rewrite", "sin(x)", "exp"], "exp"),
    (["gcd", "x^2-1", "x-1"], "x - 1"),
    (["lcm", "x^2-1", "x-1"], "x**2 - 1"),
    (["resultant", "x^2-a", "x-a", "x"], "a**2 - a"),
    (["discriminant", "x^2+1", "x"], "-4"),
    (["groebner", "x^2+y^2-1,x-y", "x,y"], "GroebnerBasis"),
    (["roots", "x^3-1", "x"], "1"),
    (["nroots", "x^5-x+1", "--n", "6"], "-1.16730"),
    (["minpoly", "sqrt(2)+sqrt(3)", "x"], "x**4 - 10*x**2 + 1"),
    (["degree", "x^3-2*x+1"], "degree=3"),
    # 委托 math_tool
    (["diff", "sin(x)*exp(x)", "x", "2"], "2 e^{x}"),
    (["integrate", "exp(-x^2)", "x", "-oo", "oo"], "\\sqrt{\\pi}"),
    (["limit", "sin(x)/x", "x", "0"], "1"),
    (["series", "exp(x)", "x", "0", "4"], "\\frac{x^{3}}{6}"),
    (["summation", "n", "1", "10", "n^2"], "385"),
    (["product", "n", "1", "5", "n"], "120"),
    (["residue", "exp(z)/(z-1)^2", "z", "1"], "结果"),
    (["solve", "x^2-1", "x"], "x = -1"),
    (["dsolve", "Derivative(y(x),x)==y(x)", "y(x)"], "C_{1} e^{x}"),
    (["matrix", "det", "[[1,2],[3,4]]"], "-2"),
    # 新增
    (["laplace", "exp(-2*t)", "t"], "1/(s + 2)"),
    (["ilaplace", "1/(s+2)", "s"], "exp(-2*t)"),
    (["ftransform", "exp(-x^2)", "x"], "exp(-pi**2*k**2)"),
    (["contour", "1/(1+x^2)", "x"], "\\pi"),
    (["contour", "1/(2+cos(x))", "x", "--trig"], "2*sqrt(3)*pi/3"),
    (["dirac", "gamma^mu gamma^nu gamma_mu"], "-2*gamma^nu"),
    (["dirac", "pslash pslash"], "p^2"),
    (["dirac", "gamma^mu gamma^nu gamma^rho gamma^sigma", "--trace"], "g(mu,sigma)*g(nu,rho)"),
    (["dirac", "gamma5 gamma^mu gamma^nu gamma^rho gamma^sigma", "--trace"], "eps"),
    (["solveset", "sin(x)-1/2", "x", "--domain", "reals"], "ImageSet"),
    (["linsolve", "x+y-1,x-y-1", "x,y"], "(1, 0)"),
    (["nonlinsolve", "x^2+y^2-5,x-y-1", "x,y"], "(2, 1)"),
    (["rsolve", "a(n+1)-2*a(n)", "a"], "2**n"),
    (["diophantine", "2*x+3*y-5"], "t_0"),
    (["ineq", "x^2-3*x+2<0", "x"], "1 < x"),
    (["nsolve", "cos(x)-x", "x", "1"], "0.739"),
    (["linalg", "eigen", "[[1,2],[2,1]]"], "3"),
    (["linalg", "jordan", "[[1,1],[0,1]]"], "J="),
    (["linalg", "qr", "[[1,2],[3,4]]"], "Q="),
    (["linalg", "svd", "[[4,2],[2,3]]"], "sqrt"),
    (["linalg", "expm", "[[0,1],[0,0]]"], "1"),
    (["nt", "factorint", "2^32-1"], "65537"),
    (["nt", "totient", "100"], "40"),
    (["nt", "crt", "2,3,2", "3,5,7"], "(23, 105)"),
    (["nt", "cf", "sqrt(2)"], "[1, [2]]"),
    (["nt", "partitions", "10"], "42"),
    (["stats", "pdf", "normal", "0", "1", "x"], "exp(-x**2/2)"),
    (["stats", "cdf", "normal", "0", "1", "0"], "1/2"),
    (["convert", "3*kilometer/hour", "meter/second"], "0.833333"),
    (["wigner", "1", "1", "0", "0", "0", "0"], "sqrt(3)"),
    (["cg", "1/2", "1/2", "1", "1/2", "-1/2", "0"], "sqrt(2)/2"),
    (["hydrogen", "1", "0"], "2*exp(-r)"),
    (["logic", "sat", "p & ~p"], "False"),
    (["logic", "simplify", "(p|q)&(p|~q)"], "p"),
    (["latex", "x^2/2"], "\\frac{x^{2}}{2}"),
    (["codegen", "sin(x)^2", "--lang", "c"], "pow(sin(x), 2)"),
    (["expand_trig", "sin(x+y)"], "cos(y)"),
    (["sqrtdenest", "sqrt(5+2*sqrt(6))"], "sqrt(3)"),
    (["ratsimp", "(x^2-1)/(x-1)"], "x + 1"),
    (["separatevars", "x*y+x*z"], "x*(y + z)"),
    # 靶向化简：simplify 够不着的那几块
    (["refine", "sqrt(x^2)", "x:real"], "Abs(x)"),
    (["refine", "Abs(x)", "x:negative"], "-x"),
    (["fu", "sin(x)^2/(1-cos(x))"], "cos(x) + 1"),
    (["fu", "sin(x)*cos(y)", "--rule", "TR8"], "sin(x + y)"),
    (["factor_terms", "x*y+x*z"], "x*(y + z)"),
    (["trigsimp", "sin(x)^4-2*sin(x)^2*cos(x)^2+cos(x)^4", "--method", "matching"], "cos(4*x)/2"),
    # combined/groebner 依赖进程哈希种子，结果在 cos 基与 sin 基之间摆动 —— 断言只锁「告警存在」，
    # 不锁具体形状，否则这条用例本身就是 flaky 的（见过 3/5 次给 cos(4x)/2+1/2）。
    (["trigsimp", "sin(x)^4-2*sin(x)^2*cos(x)^2+cos(x)^4", "--method", "combined"], "哈希种子"),
    (["simp", "sin(x)^2/(1-cos(x))"], "cos(x) + 1"),
    (["simp", "(x^2-1)/(x-1)"], "x + 1"),
    (["simp", "(x^2-1)/(x-1)"], "可去奇点"),
    (["simp", "sin(x)*cos(x)"], "sin(2*x)/2"),
    (["perm", "order", "[2,0,1]"], "3"),
    (["perm", "cycles", "[2,0,1]"], "[0, 2, 1]"),
    (["geo", "distance", "Point(0,1)", "Line(Point(0,0),Point(1,1))"], "sqrt(2)/2"),
    (["geo", "area", "Circle(Point(0,0),1)"], "pi"),
    (["geo", "intersection", "Circle(Point(0,0),1)", "Line(Point(-2,0),Point(2,0))"], "Point2D"),
    (["neval", "sin(x)*exp(-x)", "x=1.0"], "0.30955987"),
    (["linalg", "diagonalize", "[[1,2],[2,1]]"], "D=Matrix"),
    (["linalg", "lstsq", "[[1,1],[1,2],[1,3]]", "[[1],[2],[2]]"], "2/3"),
    (["linalg", "nullity", "[[1,2,3],[2,4,6]]"], "2"),
    (["linalg", "gramschmidt", "[[1,1,0],[1,0,1]]"], "Matrix"),
    (["linalg", "adjugate", "[[1,2],[3,4]]"], "4"),
    (["pretty", "x^2+1"], "x"),
    (["se", "expand", "(x+1)^20"], "x**20"),
    (["se", "diff", "sin(x)*exp(x)", "x", "2"], "2*exp(x)*cos(x)"),
    (["to-numpy", "x^2+1", "x"], "lambdify"),
    (["evalf", "pi", "30"], "3.14159265358979323846264338328"),
    (["check", "sin(x)^2+cos(x)^2==1"], "PASS"),
    # ---- GR 张量：用有解析答案的度规锁死，数值见 SKILL.md「GR 张量」节
    (["tensor", "christoffel", "--diag", "1,sin(theta)^2", "theta,phi"],
     "-sin(theta)*cos(theta)"),          # Γ^θ_φφ
    (["tensor", "christoffel", "--first", "--diag", "1,sin(theta)^2", "theta,phi"],
     "Christoffel 第一类"),
    (["tensor", "riemann", "--diag", "1,sin(theta)^2", "theta,phi"],
     "sin(theta)**2"),                   # R^θ_φθφ = sin²θ
    (["tensor", "ricci", "--diag", "1,sin(theta)^2", "theta,phi"],
     "对账 R_μν = R_νμ → PASS"),
    (["tensor", "scalar", "--diag", "1,sin(theta)^2", "theta,phi"],
     "结果: 2\n"),                        # 单位球面 R=2
    (["tensor", "kretschmann", "--diag", "1,sin(theta)^2", "theta,phi"],
     "结果: 4\n"),                        # S²: R_abcdR^abcd = R² = 4
    (["tensor", "scalar", "--diag", "1,sin(chi)^2,sin(chi)^2*sin(theta)^2",
      "chi,theta,phi"], "结果: 6\n"),    # 单位 S³: R=6
    (["tensor", "weyl", "--diag", "1,sin(chi)^2,sin(chi)^2*sin(theta)^2",
      "chi,theta,phi"], "全部分量为零"),  # 3 维 Weyl 恒为零
    (["tensor", "scalar", "--diag", "1,r^2,r^2*sin(theta)^2", "r,theta,phi"],
     "结果: 0\n"),                        # R³ 球坐标是平坦的（易误判为球面）
    (["tensor", "geodesic", "--diag", "1,r^2", "r,phi"], "r*v_phi**2"),
    (["tensor", "metric", "--diag", "1,sin(theta)^2", "theta,phi"],
     "det(g) = sin(theta)**2"),
    # Schwarzschild：真空但曲率非零，一条同时验证 Riemann/指标升降/真空性
    (["tensor", "ricci", "--diag", "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2",
      "t,r,theta,phi"], "真空解"),
    (["tensor", "kretschmann", "--diag", "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2",
      "t,r,theta,phi"], "48*M**2/r**6"),
    # 协变导数：metric-compat 是定义级恒等式，另外两条对手算答案
    (["tensor", "metric-compat", "--diag", "1,sin(theta)^2", "theta,phi"],
     "∇_α g_μν = 0 → PASS"),
    (["tensor", "divergence", "[r,0]", "--diag", "1,r^2", "r,phi"],
     "结果: 2\n"),                       # 极坐标 ∇·V = (1/r)∂_r(r²) = 2
    (["tensor", "covdiff", "[1,0]", "u", "--diag", "1,sin(theta)^2", "theta,phi"],
     "1/tan(theta)"),                    # S² 上 ∇_φ V^φ = cotθ
    # 同一套分量，声明成上/下指标结果必须不同（否则指标处理是假的）。
    # 断言带索引前缀，避免 "1/r" 被 "-1/r" 子串误匹配。
    (["tensor", "covdiff", "[[0,1],[0,0]]", "u,d", "--diag", "1,r^2", "r,phi"],
     "[0,0,1] = -1/r"),                  # ∇_r T^r_φ
    (["tensor", "covdiff", "[[0,1],[0,0]]", "d,d", "--diag", "1,r^2", "r,phi"],
     "[1,1,1] = r"),                     # ∇_φ T_φφ（全下指标时是 r，不是 1/r）
    (["--json", "expand", "x^2"], '"ok": true'),
    # 耗时拆解：compute / import / total 三个字段都要在，且文本模式要打出「导入」
    (["--json", "expand", "x^2"], '"compute_ms"'),
    (["--json", "expand", "x^2"], '"import_ms"'),
    (["--json", "expand", "x^2"], '"total_ms"'),
    (["expand", "x^2"], "导入"),
    # ---- 2026-11-08 物理/矢量扩展：验算《电动力学》第五章公式手册时补的能力 ----
    # 符号劫持：不加 --physics 时 E 会变成欧拉数、Q 会触发 AssumptionKeys 异常
    (["--physics", "simplify", "E*H"], "E*H"),
    (["--physics", "simplify", "Q^2-Q*Q"], "结果: 0"),
    (["vec", "identities"], "6/6 PASS"),
    (["vec", "check", "cross(Matrix([1,0,0]),Matrix([0,1,0]))",
      "Matrix([0,0,1])"], "PASS"),
    (["vec", "dyad", "[x1,x2,x3]", "[J1,J2,J3]", "--part", "antisym"],
     "Matrix([[0,"),
    (["vec", "curl", "[f2(x,y,z),-f1(x,y,z),0]"], "Matrix(["),
    (["phasor", "check", "exp(I*w*t)*exp(-I*w*t)", "1"], "PASS"),
    (["phasor", "rms", "A"], "sqrt(2)"),
    (["dim", "of", "mu0*eps0*c^2"], "无量纲"),
    (["dim", "check", "S/c^2", "g"], "PASS"),
    (["dim", "check", "eps0*E^2 + B^2/mu0", "w"], "PASS"),
    (["dim", "check", "mu0*omega^4*m^2/c^3", "P", "--defs",
      "m:0,2,0,1,0,0,0"], "PASS"),
    (["dim", "of", "m*c^2"], "[1, 2, -2, 0, 0, 0, 0]"),
    # 表外符号必须**拒绝**而不是「告警后按无量纲算」。内置表键是物理量符号，
    # kg/s 都不在内；曾经的静默处理会把 kg*m/s^2 算成 kg^1（错答案）。
    (["dim", "of", "kg*m/s^2"], "?无法判量纲"),
    # 同一式的正确通道：显式给定义后应得力的量纲
    (["dim", "of", "kg*m/s^2", "--defs",
      "kg:1,0,0,0,0,0,0;m:0,1,0,0,0,0,0;s:0,0,1,0,0,0,0"], "[1, 1, -2, 0, 0, 0, 0]"),
    # 超越函数要求参数无量纲：sin(E) 曾被当成「无量纲」直接放过
    (["dim", "of", "sin(E)"], "?参数必须无量纲"),
    # 未定义函数的量纲未知，同样不许默认成无量纲
    (["dim", "of", "h(x)"], "?无法判量纲"),
    # ---- 2026-11-09 P2：变分原理（Euler–Lagrange）----
    # 简谐振子：L = q̇²/2 − q²/2 → q̈ + q = 0（输出形如 −q − q̈）。对账行必须 PASS。
    (["variation", "Derivative(q(t),t)^2/2 - q(t)^2/2", "q(t)", "t"],
     "共 1 个 Euler–Lagrange 方程；对账 全部一致 → PASS"),
    # 场论版：Klein–Gordon，L = ½(∂φ)² − ½m²φ² → (□ + m²)φ = 0（号差按欧氏写法给出）
    (["variation",
      "Derivative(phi(t,x,y,z),t)^2/2 - Derivative(phi(t,x,y,z),x)^2/2"
      " - Derivative(phi(t,x,y,z),y)^2/2 - Derivative(phi(t,x,y,z),z)^2/2"
      " - m^2*phi(t,x,y,z)^2/2", "phi(t,x,y,z)", "t,x,y,z"], "-m**2*phi"),
    # 拉氏量不依赖该场时必须报错，而不是吐一个「0 = 0」
    (["variation", "x^2", "q(t)", "t"], "?Euler–Lagrange 没有给出方程"),
    # 场的自变量与给定自变量不符时要报错
    (["variation", "Derivative(q(t),t)^2/2", "q(t)", "t,x"], "?不匹配"),
    # ---- 2026-11-09 P2：ADM 3+1 分解 / 能量条件 / 结构常数 / 规范场 ----
    # Schwarzschild 的 t=const 切片内禀平坦（Flamm 抛物面），³R 必须为 0 且 K_ij=0
    (["tensor", "adm", "--diag", "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2",
      "t,r,theta,phi"], "三维 Ricci 标量 ³R = 0"),
    # FRW：哈密顿约束必须还原 Friedmann 第一式 16πρ = 6(k+ȧ²)/a²
    (["tensor", "adm", "--diag",
      "-1,a(t)^2/(1-k*r^2),a(t)^2*r^2,a(t)^2*r^2*sin(theta)^2", "t,r,theta,phi"],
     "(6*k + 6*Derivative(a(t), t)**2)/a(t)**2"),
    # 真空能 p=−ρ：经典结论是 NEC/WEC/DEC 过、SEC 破（ρ+3p=−2ρ<0）
    (["tensor", "energy", "[[rho,0,0,0],[0,-rho,0,0],[0,0,-rho,0],[0,0,0,-rho]]",
      "--diag", "-1,1,1,1", "t,x,y,z", "--assume", "rho:positive"],
     "NEC PASS | WEC PASS | SEC FAIL | DEC PASS"),
    # 理想流体：必须**显式**给出 rho-p ≥ 0 才判 DEC PASS（只给 rho>0,p>0 时正确行为是 UNKNOWN）
    (["tensor", "energy", "[[rho,0,0,0],[0,p,0,0],[0,0,p,0],[0,0,0,p]]",
      "--diag", "-1,1,1,1", "t,x,y,z", "--assume",
      "rho:positive,p:positive,rho-p:nonnegative"],
     "NEC PASS | WEC PASS | SEC PASS | DEC PASS"),
    # 同一式不给 rho-p 的符号：DEC 不许瞎判 PASS
    (["tensor", "energy", "[[rho,0,0,0],[0,p,0,0],[0,0,p,0],[0,0,0,p]]",
      "--diag", "-1,1,1,1", "t,x,y,z", "--assume", "rho:positive,p:positive"],
     "SEC PASS | DEC UNKNOWN"),
    # S² 上 SO(3)：书 eq. G-7-6 给出 [ξ1,ξ2]=ξ3，即 C^3_{12}=1
    (["tensor", "structure", "--diag", "1,sin(theta)^2", "theta,phi", "--fields",
      "[[sin(phi),cot(theta)*cos(phi)],[-cos(phi),cot(theta)*sin(phi)],[0,-1]]"],
     "C^3_{1,2} = 1"),
    # 规范场：库仑场 A_0 = −q/r → F_0i = −q x_i/r³，F_ij = 0
    (["gauge", "field", "[-q/sqrt(x^2+y^2+z^2),0,0,0]", "t,x,y,z"],
     "[F_01] = -q*x/(x**2 + y**2 + z**2)**(3/2)"),
    # 非阿贝尔 SU(2)：A^1_0=a、A^2_1=b 时 F^3_01 = f^3_12 a b = a*b（阿贝尔项为零，非阿贝尔项唯一贡献）
    (["gauge", "field", "[[a,0,0,0],[0,b,0,0],[0,0,0,0]]", "t,x,y,z",
      "--structure", "1,2,3:1;2,3,1:1;3,1,2:1"], "[F^3_01] = a*b"),
    # ---- 2026-11-09 P1：微分形式 / NP 标量 / --sparse 快路径 ----
    # 楔积：A∧B = (ad−bc)dx∧dy
    (["forms", "wedge", "0:a;1:b", "0:c;1:d", "--degree", "1,1", "x,y"],
     "a*d - b*c"),
    # 外微分：d(x²dx + xy dy) = y dx∧dy，且 d∘d=0 必须真的验
    (["forms", "d", "0:x^2;1:x*y", "--degree", "1", "x,y"],
     "对账 d∘d = 0 → PASS"),
    # Cartan 2-形式与 tensor riemann 逐分量对账（书 §5.7 定理 5-7-2）
    (["forms", "cartan", "--diag", "1,sin(theta)^2", "theta,phi"],
     "4/4 项相等，0 项不符 → PASS"),
    # 矩阵形式第二 Bianchi：Schwarzschild 上 64/64 项为零
    (["forms", "bianchi", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "64/64 项为零 → PASS"),
    # NP：Schwarzschild 是 Petrov D，仅 Ψ₂ = −M/r³ 非零（书 §8.7 式 8-7-10 约定）
    (["tensor", "np", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "Psi2 = -M/r**3"),
    # NP：Minkowski 共形平直 → 型 O
    (["tensor", "np", "--diag", "-1,1,1,1", "t,x,y,z"], "Petrov 型：O"),
    # --sparse：非真空度规不能被误判成 0
    (["tensor", "scalar", "--sparse", "--diag",
      "-(1-r^2/L^2),1/(1-r^2/L^2),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "R = 12/L**2"),
    (["tensor", "scalar", "--sparse", "--diag", "1,sin(theta)^2", "theta,phi"],
     "R = 2"),
    # --sparse 只支持 scalar，别的 op 必须明确拒绝而不是静默忽略
    (["tensor", "ricci", "--sparse", "--diag", "-1,1,1,1", "t,x,y,z"],
     "?--sparse 目前只支持 tensor scalar"),
    # ★ P1 硬指标：Kerr BL 标量曲率必须在 60 s 内得出 R=0，且是严格符号证明
    (["tensor", "scalar", "--sparse",
      "[[-(1-2*M*r/(r^2+a^2*cos(theta)^2)),0,0,"
      "-2*M*a*r*sin(theta)^2/(r^2+a^2*cos(theta)^2)],"
      "[0,(r^2+a^2*cos(theta)^2)/(r^2-2*M*r+a^2),0,0],"
      "[0,0,r^2+a^2*cos(theta)^2,0],"
      "[-2*M*a*r*sin(theta)^2/(r^2+a^2*cos(theta)^2),0,0,"
      "(r^2+a^2+2*M*a^2*r*sin(theta)^2/(r^2+a^2*cos(theta)^2))*sin(theta)^2]]",
      "t,r,theta,phi"], "严格符号证明 R≡0"),
    # ---- 2026-11-09 GR 回归：dS/AdS/FRW/RN 四个解析可算的曲率体检点 ----
    # dS₄ 静态切片：R = 4Λ = 12/L²，G_μν = −Λg_μν。期望值按实测输出锁定（不是按 4/L 的笔误）。
    (["tensor", "scalar", "--diag",
      "-(1-r^2/L^2),1/(1-r^2/L^2),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "结果: 12/L**2"),
    # 同一度规的 K = R_{ρσμν}R^{ρσμν} = 24/L⁴（非零 ⇒ 真曲率，不是坐标假象）
    (["tensor", "kretschmann", "--diag",
      "-(1-r^2/L^2),1/(1-r^2/L^2),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "结果: 24/L**4"),
    # dS 是共形平坦的：4 维 Weyl 张量恒为零，且无迹对账必须 PASS（守「Weyl 算成 0 却对账失败」）
    (["tensor", "weyl", "--diag",
      "-(1-r^2/L^2),1/(1-r^2/L^2),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "对账 C^ρ_σρν = 0（无迹）→ PASS"),
    # Schwarzschild 用 EF 静态球对称写法：K = 48M²/r⁶，与上面 Schwarzschild 用例同答案但 Diag 形式不同
    (["tensor", "kretschmann", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "结果: 48*M**2/r**6"),
    # RN：电磁场无迹 ⇒ R = 0。Q 在不加 --physics 时曾被 AssumptionKeys 劫持抛 TypeError（P0-1），
    # 本条按「修复后应通过」写；修复前预期 FAIL，不要为了全绿而删掉它。
    (["tensor", "scalar", "--diag",
      "-(1-2*M/r+Q^2/r^2),1/(1-2*M/r+Q^2/r^2),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "结果: 0\n"),
    # FRW：G_00 = 3(ȧ/a)²（第一 Friedmann 方程的几何侧）
    (["tensor", "einstein", "--diag", "-1,a(t)^2,a(t)^2,a(t)^2", "t,x,y,z"],
     "[0,0] = 3*Derivative(a(t), t)**2/a(t)**2"),
    # FRW 守恒：∇_μ(ρ,0,0,0)^μ = ρ̇ + 3ρȧ/a（连续性方程的几何侧）
    (["tensor", "divergence", "[rho(t),0,0,0]", "--diag", "-1,a(t)^2,a(t)^2,a(t)^2",
      "t,x,y,z"], "结果: Derivative(rho(t), t) + 3*rho(t)*Derivative(a(t), t)/a(t)"),
    # AdS₄ 静态切片：R = −12/l²（与 dS 的符号相反，守符号错误）
    (["tensor", "scalar", "--diag",
      "-(1+r^2/l^2),1/(1+r^2/l^2),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "结果: -12/l**2"),
    # ---- 2026-11-09 三个新 op：lie / killing / bianchi ----
    # lie：L_{∂_t} g = 0（∂_t 是 Killing 场）
    (["tensor", "lie", "--metric", "--along", "1,0,0,0", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "全零 → v 是（该度规的）Killing 场"),
    # lie 反例：L_{(r∂_t)} g ≠ 0，且分量必须与 killing 的残差一致（交叉校验两条独立代码路径）
    (["tensor", "lie", "--metric", "--along", "r,0,0,0", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "[0,1] = (2*M - r)/r"),
    # killing 判定：同一条 ξ 必须 FAIL，残差与上一行同值
    (["tensor", "killing", "--field", "r,0,0,0", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "[0,1] = (2*M - r)/r"),
    # bianchi：Schwarzschild 三项自洽校验全 PASS（纯 Levi-Civita 下是恒等式，守实现自洽）
    (["tensor", "bianchi", "--diag",
      "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2", "t,r,theta,phi"],
     "总计 3 项检查，PASS 3 / FAIL 0"),
    # ---- 2026-11-09 收尾两条：号差对偶 + dsolve 的 Eq 写法 ----
    # 号差对偶：同一 dS 度规整体取负（−+++ ↔ +−−−），R 必须翻号：+12/L² → −12/L²。
    # 这是最容易被文档写反的一处（曾写成「Riemann/Ricci 翻转、scalar 不受影响」，实为相反），
    # 用一条 2 秒的用例把它钉死：若哪天 g→−g 的指标处理被改成「全都不变」，它会立刻变红。
    (["tensor", "scalar", "--diag",
      "(1-r^2/L^2),-1/(1-r^2/L^2),-r^2,-r^2*sin(theta)^2", "t,r,theta,phi"],
     "结果: -12/L**2"),
    # dsolve 的 Eq(...) 写法：cmd_dsolve 曾无条件 sp.Eq(expr, 0)，把已是 Equality 的入参
    # 折成 False → AssertionError。现已修复（Eq 与 == 两种写法等价，均 checkodesol PASS），
    # 但任何重构 _parse_ode 的人都可能把它碰回去，故留一条 2 秒哨兵。
    (["dsolve", "Eq(Derivative(y(x),x),y(x))", "y(x)"], "C_{1} e^{x}"),
    # ode-series 点型判定：sp.limit 对「无假设符号」返回的 is_finite 是 None，曾被当成
    # 「非常点」→ f''+w²f=0 被误判成正则奇点，吐出含 1/w^10 的伪解，还附一句
    # 「回代 PASS」（残差判据对展开点类型天然不敏感，是假 PASS）。修法见
    # cmd_ode_series 里 `is_finite is not False` 那段注释。这条只钉「判常点」这一件事。
    (["ode-series", "Derivative(f(t),t,2)+w^2*f(t)", "f(t)"], "为常点"),
    # 反面：真正的正则奇点不能被上面那条放宽判据吞掉（Euler 方程 t²f''+tf'−f=0，指标根 ±1）
    (["ode-series", "t^2*Derivative(f(t),t,2)+t*Derivative(f(t),t)-f(t)", "f(t)"],
     "为正则奇点"),
    # 振荡奇异点必须踢出常点分支：p=sin(1/t) 的极限是 AccumBounds(-1,1)，而
    # is_finite 对它返回 True，只靠 `is_finite is not False` 会把它吞进常点分支。
    # 这里断言「不含『为常点』」而不写成「为正则奇点」——后半句只是当前弱判据的
    # 结果、并非正确答案，锁死它等于给错标签背书。
    (["ode-series", "Derivative(f(t),t,2)+sin(1/t)*Derivative(f(t),t)+f(t)", "f(t)"],
     "!为常点"),
    # 措辞哨兵：常点分支只能声称「在 0 有有限极限」，不能声称「在 0 解析」。
    # q=-√t 极限有限但带支点，若哪天真做了严格解析性判据、把它改判成非解析，
    # 这条会变红 —— 那时把断言换成正确的标签即可，不要删用例。
    (["ode-series", "Derivative(f(t),t,2)-sqrt(t)*f(t)", "f(t)"], "在 0 有有限极限"),
    # ---- 补齐此前零覆盖的 TABLE / DELEGATE 命令（达到 101/101 全覆盖） ----
    (["besselsimp", "x*besselj(2,x)+x*besselj(0,x)"], "besselj(1, x)"),
    (["powdenest", "(x^a)^b", "--sym", "x:positive,a:real,b:real"], "x"),
    (["signsimp", "Abs(-x)"], "Abs(x)"),
    (["subs-integrate", "1/(1+x^2)", "x", "0", "1", "x=tan(t)"], "\\frac{\\pi}{4}"),
    (["multi-integrate", "x*y", "y:0:x", "x:0:1"], "\\frac{1}{8}"),
    (["converge", "1/n^2", "n"], "绝对收敛"),
    (["fourier", "x", "x", "pi", "2"], "sin"),
    (["orthdiag", "[[2,1],[1,2]]"], "\\Lambda="),
    (["dist", "normal", "0", "1"], "Var(X)"),
    (["expect", "x^2", "normal", "0", "1"], "1"),
    (["var", "normal", "0", "1"], "1"),
    (["mgf", "exp", "2"], "\\frac{2}{t - 2}"),
    (["mle", "n*log(theta)-theta*S", "theta"], "\\frac{n}{S}"),
    (["ci", "normal", "0", "1", "16", "0.95"], "置信区间"),
    (["nsimplify", "1.414213562373095", "sqrt(2)"], "sqrt(2)"),
    (["gammasimp", "gamma(x+1)/gamma(x)"], "x"),
    (["combsimp", "factorial(n)/factorial(n-1)"], "n"),
    (["hyperexpand", "hyper([1,1],[2],-x)"], "\\log"),
    (["matrix-eqsolve", "[[1,1],[0,1]]*[[a,b],[c,d]] == [[a,b],[c,d]]*[[1,1],[0,1]]", "a,b,c,d"], "a = d"),
    (["numeric-integrate", "exp(-x^2)", "x", "0", "1"], "0.746824"),
    (["subs", "t^2+1", "t=2"], "5"),
    (["coeff", "x^4-5*x^3+2", "x", "3"], "-5"),
    (["residues", "1/(z^2+1)", "z"], "留数"),
    # ---- 回归用例：修复后的布尔标志 / JSON 透传 / 全局开关 / 安全守卫 ----
    (["tensor", "christoffel", "--first", "[[1,0],[0,sin(theta)^2]]", "theta,phi"],
     "Christoffel 第一类"),
    (["phasor", "avg", "--cross", "[E0,0,0]", "[0,H0,0]"],
     "re(H0*conjugate(E0))/2"),
    (["tensor", "ricci", "--no-simplify", "[[1,0],[0,sin(theta)^2]]", "theta,phi"],
     "Ricci R_μν"),
    (["--json", "integrate", "x^2", "x", "0", "1"], '"latex": "\\\\frac{1}{3}"'),
    (["--json", "integrate", "x^2", "x", "0", "1"], "!\\mathtt"),
    (["--physics", "solve", "r^2-2*M*r+a^2+Q^2", "r"], "M + sqrt"),
    (["--sym", "--json", "expand", "x^2"], "?--sym 需要参数"),
    (["simplify", "__import__('os').system('echo hi')"], "?不允许"),
    # ---- Phase 2: 任意维数 D 的 Dirac 代数 & QFT 单圈/正规化/重整化 ----
    (["dirac", "--dim", "4-2*eps", "gamma^mu gamma^nu gamma_mu"], "2*eps*gamma^nu - 2*gamma^nu"),
    (["dirac", "--dim", "d", "gamma^mu gamma^nu gamma^rho gamma_mu"], "d*gamma^nu*gamma^rho + 4*g(nu,rho) - 4*gamma^nu*gamma^rho"),
    (["dirac", "--dim", "d", "gamma^mu gamma^nu gamma^rho gamma^sigma gamma_mu"], "-d*gamma^nu*gamma^rho*gamma^sigma + 4*gamma^nu*gamma^rho*gamma^sigma"),
    (["dirac", "--dim", "d", "gamma^mu gamma^nu gamma^rho gamma_mu gamma_nu"], "-d**2*gamma^rho + 6*d*gamma^rho - 4*gamma^rho"),
    (["dirac", "(pslash + m) (pslash - m)"], "-m**2 + p^2"),
    (["dirac", "--dim", "4-2*eps", "gamma5 gamma^mu"], "?方案歧义"),
    (["qft", "master", "0", "2", "--expand"], "Delta_eps + log(mu**2/Delta)"),
    (["qft", "feynman", "l^2 - m^2, (l + p)^2 - m^2", "l"], "→ PASS"),
    (["qft", "pv", "A0", "m^2", "--expand"], "Delta_eps*m**2"),
    (["qft", "pv", "B0", "0", "m^2", "m^2", "--expand"], "Delta_eps + log(mu**2/m**2)"),
    (["qft", "renorm", "1/eps - EulerGamma + log(4*pi) + log(mu^2/m^2) + 2", "--scheme", "msbar"], "-> PASS"),
    (["qft", "rge", "3*lam^2/(16*pi^2)", "lam", "mu"], "-> PASS"),
    (["qft", "fc-dirac", "gamma^mu gamma^nu gamma_mu", "--dim", "D", "--emit-wls", "-"], "mkContract"),
    (["qft", "fc-uv", "FAD[{q, m}, {q + p, m}]", "q", "--emit-wls", "-"], "PaXEvaluateUVIRSplit"),
    (["qft", "fc-uv", "FAD[{q, 0}, {q + p1, 0}, {q + p1 + p2, 0}]", "q", "--kinematics", "p1^2=0, p2^2=0, p1.p2=s/2", "--scheme", "msbar", "--emit-wls", "-"], "mkSPf[p1, p2] = s/2"),
    (["qft", "fc-uv", "GAD[mu].(GSD[q]+m).GAD[nu].(GSD[q+p]+m)*FAD[{q,m},{q+p,m}]", "q", "--trace", "--scheme", "msbar", "--emit-wls", "-"], "mkDiracTrace"),
    (["qft", "fc-uv", "FAD[{q, m}, {q + p, m}]", "q", "--scheme", "msbar", "--emit-wls", "-"], "mkFinitePart"),
    (["qft", "fc-uv", "FAD[{q, m}]", "q", "--kinematics", "bad_expr", "--emit-wls", "-"], "?无法解析运动学条件"),
    (["qft", "fc-tree", "--process", "u,ubar->g,g", "--model", "qcd", "--emit-wls", "-"], "mkDoPol"),
    (["qft", "fc-tree", "--process", "u,ubar->g,g", "--model", "qcd", "--emit-wls", "-"], "mkPreFactor -> 1"),
    (["qft", "fc-tree", "--process", "u,g->u,g", "--model", "qcd", "--emit-wls", "-"], "mkDoPol[mkSq, p2, k2]"),
    (["qft", "fc-tree", "--process", "e-,e+->a,a", "--model", "qed", "--pol-sum", "covariant", "--emit-wls", "-"], "mkDoPol[mkSq, k1, 0]"),
    (["qft", "fc-tree", "--process", "u,ubar->g,g", "--model", "qcd", "--gauge", "rxi", "--emit-wls", "-"], "mkGaugeRules -> {}"),
    (["qft", "fc-1loop", "--process", "g->g", "--model", "qcd", "--nf", "1", "--gauge", "rxi", "--emit-wls", "-"], "mkGaugeRules -> {}"),
    (["qft", "fc-tree", "--process", "u,ubar->g,g", "--gauge", "bad", "--emit-wls", "-"], "?不支持的 --gauge"),
    (["qft", "pv", "A0", "m^2", "--json"], "(16*pi^2/I)"),
    (["qft", "fc-1loop", "--process", "a->a", "--model", "qed", "--emit-wls", "-"], "mkPreFactor -> 1"),
    (["qft", "fc-1loop", "--process", "g->g", "--model", "qcd", "--nf", "1", "--emit-wls", "-"], "U[1]"),
    (["qft", "fc-1loop", "--process", "u,ubar->g,g", "--model", "qcd", "--mandelstam", "s,t,u:m,m,0,0", "--diagrams", "1-2", "--emit-wls", "-"], "mkSetMandelstam"),
    (["qft", "fc-1loop", "--process", "a->a", "--mandelstam", "s,t,u", "--emit-wls", "-"], "?2->2"),
    (["qft", "check-process", "e-,e+->mu-,mu+", "--model", "qed", "--order", "e^2"], "L = 0"),
    (["qft", "check-process", "e-,e+->mu-,mu+", "--model", "qed", "--order", "e^3"], "奇偶"),
    (["qft", "check-process", "a,a->a,a,a", "--model", "qed"], "Furry"),
    (["qft", "check-process", "u,u->g,g", "--model", "qcd"], "电荷"),
    (["qft", "check-process", "e-->mu-,numubar,nue", "--model", "sm"], "运动学禁戒"),
    (["qft", "check-process", "h->a,a", "--model", "sm", "--order", "e^3"], "L = 1"),
    (["qft", "fc-diag", "--process", "u,ubar->u,ubar", "--model", "sm", "--order", "g_s^2*e^2", "--emit-wls", "-"], "FeynArts`FAGS"),
    (["qft", "fc-diag", "--process", "h->a,a", "--model", "sm", "--order", "LO", "--paint", "--out", "diag.png", "--emit-wls", "-"], "mkDiagramExtract"),
    (["qft", "fc-diag", "--process", "u,u->g,g", "--model", "qcd", "--order", "g_s^2"], "禁戒"),
    (["qft", "fc-diag", "--process", "e-,e+->mu-,mu+", "--model", "qed", "--order", "alpha^2", "--emit-wls", "-"], "?振幅耦合阶"),
    # ---- Phase 1: Wolfram 编码器 / 纯 ASCII .wls 发射 ----
    (["--physics", "--engine", "wolfram", "--emit-wls", "-", "simplify", "E*H"], "mkSymE"),
    (["--sym", "a:positive", "--engine", "wolfram", "--emit-wls", "-", "integrate", "cos(a*x)/(1+x^2)", "x", "0", "oo"], "mkAssum = a > 0"),
    # ---- Codebase audit regression tests (2026-12-22) ----
    (["orthdiag", "[[2,1,1],[1,2,1],[1,1,2]]"], r"Q^TQ=\left[\begin{matrix}1 & 0 & 0\\0 & 1 & 0\\0 & 0 & 1\end{matrix}\right]"),
    (["matrix", "eigenvals", "[[1,0,0],[0,1,0],[0,0,1]]"], "正 3 / 负 0 / 零 0"),
    (["residue", "1000/(z-1)", "z", "1"], "两通道: PASS"),
    (["limit", "sin(x)/x", "x", "0", "+/-"], "1"),
    (["product", "n", "2", "oo", "1 - 1/n^2"], "!部分和"),
    (["dim", "of", "sigma*E"], "m^-2·A^1"),
    (["--json", "variation", "Derivative(q(t),t)^2/2 - q(t)^2/2", "q(t)", "t"], '"ok": true'),
    (["dirac", "pslash + m"], "m + p/"),
    (["neval", "sin(x)", "x=pi/2"], "1.0"),
    (["tensor", "killing", "[[-(1-2*M/r),1],[1,0]]", "v,r"], "Killing 场维数 = 1"),
    (["tensor", "weyl", "--diag", "-(1-L*r^2/3),1/(1-L*r^2/3),r^2,r^2*sin(theta)^2", "t,r,theta,phi"], "共形平坦"),
    (["qft", "fc-tree", "--process", "u,ubar->g,g", "--model", "qcd", "--emit-wls", "-"], "mkSPf[k1, k1] = 0"),
    (["--engine", "wolfram", "--emit-wls", "-", "dsolve", "Derivative(y(x),x)=y(x)", "y"], "DSolve["),
]


def _run_case(item):
    args, expect = item
    cmd = [PY, TOOL] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    out = (p.stdout or "") + (p.stderr or "")
    # 期望片段以 "!" 开头 → 断言「不含」。用于守「不该出现的错标签」。
    # 以 "?" 开头 → 断言「应当失败」（rc≠0 且含该片段），用于钉住「拒绝给错答案」的行为。
    if expect.startswith("!"):
        needle, want_fail = expect[1:], False
        ok = (p.returncode == 0) and (needle not in out)
    elif expect.startswith("?"):
        needle, want_fail = expect[1:], True
        ok = (p.returncode != 0) and (needle in out)
    else:
        needle, want_fail = expect, None
        ok = (p.returncode == 0) and (expect in out)
    return ok, args, p.returncode, want_fail, needle, out


def main():
    ap = argparse.ArgumentParser(description="mathkit 自检套件")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                    help="并行子进程数（默认 min(4, CPU核数)）")
    opts = ap.parse_args()
    workers = max(1, opts.workers)

    fails = 0
    if workers == 1:
        results = [_run_case(item) for item in CASES]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_case, CASES))

    for ok, args, rc, want_fail, needle, out in results:
        if not ok:
            fails += 1
            if want_fail is True:
                verb = "失败并含"
            elif want_fail is False:
                verb = "不含"
            else:
                verb = "含"
            print(f"FAIL  {' '.join(args[:4])!r}  rc={rc}  期望{verb} {needle!r}")
            print("      got:", out.strip().replace("\n", " | ")[:220])

    extra_probes = 0

    # ---- 额外检查 1：委托层与 main() 的全局状态隔离 ----
    extra_probes += 1
    probe = subprocess.run(
        [PY, "-c",
         "import io, contextlib, importlib.util as u\n"
         "s = u.spec_from_file_location('m', %r)\n"
         "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
         "a = str(m.parse('1/4'))\n"
         "buf = io.StringIO()\n"
         "with contextlib.redirect_stdout(buf):\n"
         "    m._mt_main(['--float', 'diff', 'x^2', 'x'])\n"
         "    m.main(['--physics', '--preserve-e', '--engine', 'sympy', '--sym', 'tmp_z:positive', 'simplify', 'E*H'])\n"
         "b = str(m.parse('1/4'))\n"
         "ok = (a == b == '1/4' and m.STATE.e_map_enabled is True and m.STATE.engine == 'auto' "
         "and 'E' not in m.SYM_ASSUMPTIONS and 'tmp_z' not in m.SYM_ASSUMPTIONS)\n"
         "print('OK' if ok else 'LEAK a=%%s b=%%s emap=%%s eng=%%s E=%%s tmp=%%s' %% ("
         "a, b, m.STATE.e_map_enabled, m.STATE.engine, 'E' in m.SYM_ASSUMPTIONS, 'tmp_z' in m.SYM_ASSUMPTIONS))\n"
         % TOOL],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    verdict = (probe.stdout or "").strip()
    if verdict == "OK":
        print("global-state isolation: OK")
    else:
        fails += 1
        print("FAIL  global-state isolation:", verdict or (probe.stderr or "")[-200:])

    # ---- 额外检查 2：plot 命令（有 matplotlib 则验证出 PNG；无则验证优雅报错） ----
    extra_probes += 1
    try:
        import matplotlib  # noqa: F401
        has_mpl = True
    except ImportError:
        has_mpl = False
    with tempfile.TemporaryDirectory() as td:
        png = os.path.join(td, "test_plot.png")
        pr = subprocess.run(
            [PY, TOOL, "plot", "sin(x)", "x:0:6", "--out", png],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        pout = (pr.stdout or "") + (pr.stderr or "")
        if has_mpl:
            ok_plot = (pr.returncode == 0) and os.path.isfile(png) and os.path.getsize(png) > 0
            label = "OK (png generated)" if ok_plot else f"FAIL rc={pr.returncode} {pout[:180]}"
        else:
            ok_plot = (pr.returncode != 0) and ("matplotlib" in pout)
            label = "OK (optional matplotlib handled)" if ok_plot else f"FAIL rc={pr.returncode} {pout[:180]}"
    if ok_plot:
        print(f"plot probe: {label}")
    else:
        fails += 1
        print(f"FAIL  plot probe: {label}")

    # ---- 额外检查 3：cross_verify 三级裁决器（无需真实 Wolfram 许可证） ----
    extra_probes += 1
    cv_probe = subprocess.run(
        [PY, "-c",
         "import json, os, subprocess, sys, tempfile\n"
         "sys.path.insert(0, os.path.dirname(%r))\n"
         "import sympy as sp\n"
         "from mathkit_pkg.cross_verify import judge_cross\n"
         "from mathkit_pkg.wolfram_codec import decode_wl_to_sympy\n"
         "from mathkit_pkg.wolfram_bridge import preflight_wls\n"
         "from mathkit_pkg._state import STATE\n"
         "from mathkit_pkg.physics import register_physics_syms\n"
         "x = sp.Symbol('x')\n"
         "# 1) PROVED (via WL eq_verdict or SymPy diff)\n"
         "v1 = judge_cross(sp.pi/2, {'ok': True, 'expr_wl': 'Pi/2', 'latex': r'\\frac{\\pi}{2}', 'unevaluated': False, 'eq_verdict': 'PROVED', 'eq_detail': 'simplify'})\n"
         "# 2) LIKELY_MATCH (numeric agreement)\n"
         "v2 = judge_cross(sp.sin(x)**2 + sp.cos(x)**2, {'ok': True, 'expr_wl': '1', 'latex': '1', 'unevaluated': False, 'eq_verdict': ''})\n"
         "# 3) CONFLICT (counterexample must fail)\n"
         "v3 = judge_cross(x + 1, {'ok': True, 'expr_wl': 'x + 2', 'latex': 'x+2', 'unevaluated': False, 'eq_verdict': 'FAILED'})\n"
         "# 4) WOLFRAM_VERIFIED (SymPy unevaluated)\n"
         "v4 = judge_cross(sp.Integral(sp.exp(-x**2), (x, 0, 1)), {'ok': True, 'expr_wl': 'Sqrt[Pi]*Erf[1]/2', 'unevaluated': False, 'numeric': '0.74682413'})\n"
         "# 5) Reserved symbol decode preserves Symbol('E') under --physics\n"
         "with STATE.scoped():\n"
         "    register_physics_syms()\n"
         "    dec_eh, _ = decode_wl_to_sympy('mkSymE*H', rev_map={'mkSymE': 'E'})\n"
         "    eh_ok = (dec_eh == STATE.sym_assumptions['E'] * STATE.sym_assumptions['H'] and not dec_eh.has(sp.E))\n"
         "# 6) Precision-marked numeric scalar fallback in judge_cross\n"
         "v_num = judge_cross(sp.pi/2, {'ok': True, 'expr_wl': 'UnparseableFoo[1]', 'numeric': '1.570796326794896619231322`25.', 'unevaluated': False, 'eq_verdict': ''})\n"
         "# 7) preflight_wls rejects negative running bracket balance\n"
         "pf_bad = preflight_wls('a) + (b')\n"
         "# 8) CLI --engine cross --wl-result end-to-end conflict returns rc!=0\n"
         "with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as tf:\n"
         "    json.dump({'ok': True, 'expr_wl': 'Pi/3', 'latex': r'\\frac{\\pi}{3}', 'unevaluated': False, 'eq_verdict': 'FAILED'}, tf)\n"
         "    tp = tf.name\n"
         "try:\n"
         "    pr = subprocess.run([sys.executable, %r, '--engine', 'cross', '--wl-result', tp, 'integrate', '1/(1+x^2)', 'x', '0', 'oo'], capture_output=True, text=True, encoding='utf-8')\n"
         "finally:\n"
         "    os.unlink(tp)\n"
         "ok = (v1['verdict'] == 'PROVED' and v1['ok'] and v2['verdict'] in ('PROVED','LIKELY_MATCH') and v2['ok'] "
         "and v3['verdict'] == 'CONFLICT' and not v3['ok'] and v4['verdict'] == 'WOLFRAM_VERIFIED' and v4['ok'] "
         "and eh_ok and v_num['verdict'] == 'LIKELY_MATCH' and v_num['ok'] and pf_bad['ok'] is False "
         "and pr.returncode != 0 and 'CONFLICT' in (pr.stdout + pr.stderr))\n"
         "print('OK' if ok else f'FAIL v1={v1} v2={v2} v3={v3} v4={v4} eh_ok={eh_ok} dec_eh={dec_eh!r} v_num={v_num} pf_bad={pf_bad} rc={pr.returncode} out={pr.stdout}')\n"
         % (TOOL, TOOL)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    cv_verdict = (cv_probe.stdout or "").strip()
    if cv_verdict == "OK":
        print("cross-verify probe: OK")
    else:
        fails += 1
        print("FAIL  cross-verify probe:", cv_verdict or (cv_probe.stderr or "")[-220:])

    # ---- 额外检查 4：fc-uv / fc-1loop 离线 --wl-result 文本输出格式 ----
    extra_probes += 1
    fc_fmt_probe = subprocess.run(
        [PY, "-c",
         "import json, os, subprocess, sys, tempfile\n"
         "payload = {\n"
         "    'ok': True, 'mode': 'uvir', 'scheme': 'msbar', 'process': 'a->a', 'model': 'qed',\n"
         "    'n_diagrams': 1, 'n_diagrams_selected': 1, 'kinematics': ['p^2=0'],\n"
         "    'uv_pole': '(I/16)/Pi^2', 'ir_pole_2': '0', 'ir_pole_1': '0',\n"
         "    'finite_part': '(-I/16)*(EulerGamma - Log[4*Pi*ScaleMu^2/m^2])/Pi^2',\n"
         "    'msbar_counterterm': '-(I/16)/Pi^2*(1/EpsilonUV - EulerGamma + Log[4*Pi])',\n"
         "    'msbar_finite': '(I/16)*Log[ScaleMu^2/m^2]/Pi^2',\n"
         "    'free_of_eps_and_d': True, 'finite_check': True, 'shadow_contract': 'FeynCalc`'\n"
         "}\n"
         "with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as tf:\n"
         "    json.dump(payload, tf); tp = tf.name\n"
         "try:\n"
         "    p1 = subprocess.run([sys.executable, %r, 'qft', 'fc-uv', 'FAD[{q,m},{q+p,m}]', 'q', '--wl-result', tp], capture_output=True, text=True, encoding='utf-8')\n"
         "    p2 = subprocess.run([sys.executable, %r, 'qft', 'fc-1loop', '--process', 'a->a', '--wl-result', tp], capture_output=True, text=True, encoding='utf-8')\n"
         "finally:\n"
         "    os.unlink(tp)\n"
         "need = ['UV 1/eps', 'IR 1/eps^2', 'O(eps^0) 有限部分', 'MSbar 有限部分']\n"
         "ok = (p1.returncode == 0 and p2.returncode == 0 and all(k in p1.stdout for k in need) and all(k in p2.stdout for k in need) and 'a->a' in p2.stdout)\n"
         "print('OK' if ok else f'FAIL p1={p1.stdout!r} p2={p2.stdout!r}')\n"
         % (TOOL, TOOL)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    fc_verdict = (fc_fmt_probe.stdout or "").strip()
    if fc_verdict == "OK":
        print("fc-uv/fc-1loop text-format probe: OK")
    else:
        fails += 1
        print("FAIL  fc-uv/fc-1loop text-format probe:", fc_verdict or (fc_fmt_probe.stderr or "")[-220:])

    # ---- 额外检查 5：qft pv 与 qft master 精确归一化与展开一致性 ----
    extra_probes += 1
    pv_probe = subprocess.run(
        [PY, "-c",
         "import json, subprocess, sys, sympy as sp\n"
         "def run_j(*args):\n"
         "    p = subprocess.run([sys.executable, %r, *args, '--json'], capture_output=True, text=True, encoding='utf-8')\n"
         "    assert p.returncode == 0, (args, p.stderr)\n"
         "    return json.loads(p.stdout)\n"
         "eps = sp.Symbol('eps')\n"
         "mu = sp.Symbol('mu', positive=True)\n"
         "m = sp.Symbol('m', positive=True)\n"
         "ns = {'eps': eps, 'mu': mu, 'm': m, 'I': sp.I, 'pi': sp.pi, 'gamma': sp.gamma}\n"
         "pv_a = run_j('qft', 'pv', 'A0', 'm^2')\n"
         "ms_a = run_j('qft', 'master', '0', '1', '--delta', 'm^2')\n"
         "pv_b = run_j('qft', 'pv', 'B0', '0', 'm^2', 'm^2')\n"
         "ms_b = run_j('qft', 'master', '0', '2', '--delta', 'm^2')\n"
         "ea = sp.sympify(pv_a['exact'], locals=ns)\n"
         "ma = sp.sympify(ms_a['exact'], locals=ns) * (mu**2)**eps\n"
         "eb = sp.sympify(pv_b['exact'], locals=ns)\n"
         "mb = sp.sympify(ms_b['exact'], locals=ns) * (mu**2)**eps\n"
         "da = sp.simplify(ea * sp.I / (16 * sp.pi**2) - ma)\n"
         "db = sp.simplify(eb * sp.I / (16 * sp.pi**2) - mb)\n"
         "ser_a = sp.series(ea, eps, 0, 1).removeO()\n"
         "ref_a = m**2 * (1/eps - sp.EulerGamma + sp.log(4*sp.pi) + sp.log(mu**2/m**2) + 1)\n"
         "dser = sp.simplify(sp.expand(ser_a - ref_a))\n"
         "ok = (da == 0 and db == 0 and dser == 0)\n"
         "print('OK' if ok else f'FAIL da={da} db={db} dser={dser}')\n"
         % (TOOL,)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    pv_verdict = (pv_probe.stdout or "").strip()
    if pv_verdict == "OK":
        print("qft pv vs master consistency probe: OK")
    else:
        fails += 1
        print("FAIL  qft pv vs master consistency probe:", pv_verdict or (pv_probe.stderr or "")[-220:])

    total = len(CASES) + extra_probes
    print(f"\n{total - fails}/{total} passed (cases={len(CASES)}, probes={extra_probes}, workers={workers})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
