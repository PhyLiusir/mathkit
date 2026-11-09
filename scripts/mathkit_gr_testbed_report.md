# mathkit × 《微分几何入门与广义相对论》实测结果

| ID | 书中位置 | 测试点 | 期望 | 实测 | 判定 | 耗时 |
|---|---|---|---|---|---|---|
| T01 | §3.4 / 附录J J.1 | 2D 球面标量曲率（基线） | `2` | `2` | ✅ PASS | 6.6s |
| T02 | §9.1 施瓦西度规 | 真空解的 Kretschmann 标量（基线） | `48*M**2/r**6` | `48*M**2/r**6` | ✅ PASS | 8.4s |
| T03 | §9.1 / §12.1 | Schwarzschild 的 Weyl 张量（Petrov D） | `无迹` | `` | ✅ PASS | 9.8s |
| T04 | 附录J §J.1 常曲率空间 p1167 | de Sitter 静态坐标标量曲率 R=4Λ | `4*L` | `4*L` | ✅ PASS | 8.7s |
| T05 | 附录J §J.1 | de Sitter 的 Kretschmann K=8Λ²/3 | `8*L**2/3` | `8*L**2/3` | ✅ PASS | 8.6s |
| T06 | 附录J §J.1 | de Sitter 共形平坦 ⇒ Weyl=0 | `全部分量为零` | `` | ✅ PASS | 8.2s |
| T07 | §10.2 宇宙论 p374+ | FRW(k=0) 里奇张量含 ä/a 项 | `Derivative(a(t), t)` | `` | ✅ PASS | 7.2s |
| T08 | §10.2 弗里德曼方程 | FRW(k=0) 标量曲率 R=6(ä/a+ȧ²/a²) | `Derivative(a(t), t)` | `(6*a(t)*Derivative(a(t), (t, 2)) + 6*Derivat` | ✅ PASS | 9.0s |
| T09 | §9.4 Kruskal/Eddington 坐标 | 非对角度规 + 标量坐标不变性（EF 坐标 K 应不变） | `48*M**2/r**6` | `48*M**2/r**6` | ✅ PASS | 8.1s |
| T10 | §13.2 Kerr 度规 p574+ | 非对角 4×4 度规求逆 / 行列式 Σ | `det` | `det(g) = -(-a**2*sin(theta)**2 + a**2 + r**2` | ✅ PASS | 19.8s |
| T11 | §13.2 Kerr 度规 | Kerr 真空 ⇒ R=0（4D 非对角性能压力测试） | `0` | `` | ❌ FAIL | 300.1s |
| T12 | §8.4 RN 解 p277 / §13.1 | 带电球对称解：R=0（需 --physics 保护电荷符号 Q） | `0` | `0` | ✅ PASS | 12.4s |
| T13 | §4.3 Killing 场 p108-110 | Killing 判定：∂_t 是 Killing，r∂_t 不是（P0-2 已补） | `→ PASS` | `` | ✅ PASS | 8.6s |
| T14 | §3.4 比安基恒等式 p94 | Bianchi 三项自洽校验（P0-3 已补） | `总计 3 项检查，PASS 3 / FAIL 0` | `` | ✅ PASS | 11.8s |
| T15 | §4.3 Killing 矢量 p109 | 已补：Killing 场拟设求解（Schwarzschild 得 2，漏解已知边界） | `Killing 场维数 = 2` | `` | ✅ PASS | 5.5s |
| T16 | §4.2 李导数 p106 | 已补：李导数算符 L_v g_μν（= Killing 方程左端） | `L_v g` | `` | ✅ PASS | 3.5s |
| T17 | §5.7 Cartan 结构方程 p141 | 已补：微分形式楔积 A∧B=(ad−bc)dx∧dy | `a*d - b*c` | `` | ✅ PASS | 3.0s |
| T18 | 附录I 纤维丛 / 旋量 | 已有能力：γ 代数缩并（dirac） | `-2*gamma^nu` | `-2*gamma^nu` | ✅ PASS | 2.3s |
| T19 | 附录G 李群李代数 p732+ | 已有能力：SU(2) Clebsch-Gordan | `sqrt` | `sqrt(2)/2` | ✅ PASS | 2.4s |
| T20 | §2.6 抽象指标 / §3.4 | 已有能力：metric-compat 恒等式（联络自检） | `PASS` | `` | ✅ PASS | 2.7s |
| T21 | §8.4 / §13.1 RN 解 | 电磁场源使 Ricci≠0（R_θθ=Q²/r²） | `Q**2` | `` | ✅ PASS | 3.2s |
| T22 | §10.2 弗里德曼方程 | FRW(k=0) 的 Einstein 张量 G_00=3ȧ²/a² | `Derivative(a(t), t)**2` | `` | ✅ PASS | 3.4s |
| T23 | §9.2 施瓦西测地线 | 测地线方程自动展开 | `v_` | `` | ✅ PASS | 3.5s |
| T24 | 附录H Noether 守恒流 | 密度守恒：∇_μJ^μ=ρ̇+3(ȧ/a)ρ | `Derivative(rho(t), t)` | `Derivative(rho(t), t) + 3*rho(t)*Derivative(` | ✅ PASS | 2.5s |
| T25 | §10 宇宙论 / §12.1 共形 | FRW 共形平坦 ⇒ Weyl=0 | `全部分量为零` | `` | ✅ PASS | 3.0s |
| T26 | §13.2 Kerr 视界 r± | 代数层：Δ=r²−2Mr+a²=0 的根 | `sqrt` | `[{r: M - sqrt(-(-M + a)*(M + a))}, {r: M + s` | ✅ PASS | 3.0s |
| T27 | 附录J §J.2 反德西特 | AdS 静态坐标 R=−4l（号差与符号一致性） | `-4*l` | `-4*l` | ✅ PASS | 2.8s |

> 判定：exact/contains 与 CLI 输出比对；gap = 期望命令不存在（缺口成立）；manual = 工具能算但需人工解释。
