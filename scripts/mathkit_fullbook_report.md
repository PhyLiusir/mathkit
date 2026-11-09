# 全书剩余素材补充用例 · 实测结果

| ID | 书中位置 | 用途 | 期望 | 实测 | 判定 |
|---|---|---|---|---|---|
| F01 | 第6章 狭义相对论 p150 洛伦兹变换 | Lorentz boost 矩阵行列式 = 1 | `1` | `1` | ✅ PASS |
| F02 | 第7章 GR 基础 p209 | Minkowski 度规标量曲率 = 0（平直） | `0` | `0` | ✅ PASS |
| F03 | 第7章 GR 基础 p210 | 平直时空 Ricci 全零 | `全部分量为零` | `` | ✅ PASS |
| F04 | 第9章 Schwarzschild 视界 | f(r)=1−2M/r 的零点 r=2M | `2*M` | `r = 2*M` | ✅ PASS |
| F05 | 第9章 有效势（测地线） | 对 (1−2M/r)(1+L²/r²) 求导找圆轨道条件 | `人工核对极值方程` | `$- \frac{2 L^{2} \left(- \frac{2 M}{r} + 1\rig` | ⚙ MANUAL |
| F06 | 第14章 参考系 / 转动 | Fermi-Walker 型二阶 ODE（自带回代验证） | `PASS` | `$C_{1} e^{- i t w} + C_{2} e^{i t w}$` | ✅ PASS |
| F07 | 第16章 KN 黑洞视界 | 含电荷 Q 的视界根（用 --sym 保护物理符号） | `sqrt` | `[{r: M - sqrt(M**2 - Q**2 - a**2)}, {r: M + sq` | ✅ PASS |
| F08 | 第16章 表面引力 κ | Kerr κ 表达式化简保留 sqrt(M²−a²) | `sqrt` | `sqrt(M**2 - a**2)/(2*M*(M + sqrt(M**2 - a**2))` | ✅ PASS |
| F09 | 附录B 量子力学数学基础 | 自伴矩阵本征值为实数（Hermitian） | `2` | `{2: 1, 0: 1}` | ✅ PASS |
| F10 | 附录C 几何相 | 复相位幺正性 e^{iθ}e^{-iθ}=1 | `1` | `1` | ✅ PASS |
| F11 | 附录D 能量条件 | 理想流体 T_ab 的本征值含 ρ 与 p | `rho` | `{rho: 1, p: 3}` | ✅ PASS |
| F12 | 附录G 李群李代数 | su(2) 结构常数伴随矩阵奇异 ⇒ det=0 | `0` | `0` | ✅ PASS |
| F13 | 附录H Noether 守恒流 | ∇_μJ^μ=ρ̇+3(ȧ/a)ρ | `Derivative(rho(t), t) + 3*rho(` | `Derivative(rho(t), t) + 3*rho(t)*Derivative(a(` | ✅ PASS |
| F14 | 附录I 纤维丛与规范场 | 已补：F_μν=∂A−∂A 由 gauge field 给出 | `[F_12] = B` | `` | ✅ PASS |
| F15 | 第15章 拉氏/哈氏形式 | 已补：Euler–Lagrange 由 variation 给出（含独立重算对账） | `对账 全部一致 → PASS` | `` | ✅ PASS |
| F16 | §8.7 NP 形式（选读） | 已补：Schwarzschild Ψ₂=−M/r³、其余为 0、Petrov D | `Psi2 = -M/r**3` | `` | ✅ PASS |
| F17 | §3.4 黎曼曲率定义（证明） | Bianchi 恒等式自洽校验（P0-3 已补，原缺口） | `总计 3 项检查，PASS 3 / FAIL 0` | `` | ✅ PASS |
| F18 | 附录F Frobenius 定理 | 已补：微分形式楔积 A∧B=(ad−bc)dx∧dy | `a*d - b*c` | `` | ✅ PASS |
| F19 | P0-1 扩展验收：委托层 | 修复验收：--physics 放在委托命令前不再破坏参数解析 | `M + sqrt` | `[{r: M - sqrt(M**2 - Q**2 - a**2)}, {r: M + sq` | ✅ PASS |
| F20 | §13.2 稳态轴对称 / Kerr | 已补：--sparse 在 60 s 内给出 Kerr R=0（严格符号证明） | `严格符号证明 R≡0` | `` | ✅ PASS |
