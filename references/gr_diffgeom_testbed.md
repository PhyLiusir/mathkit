# GR / 微分几何测试语料：梁灿彬《微分几何入门与广义相对论》

> 以三册合集扫描版 OCR 成品（1221 页、353 条 PDF 书签、约 4.8 万个 LaTeX 公式）
> 为回归语料，记录 `tensor` / `dirac` / `linalg` 等命令的**实测覆盖、能力缺口与改进优先级**。
> 完整分析见工作区 `GR微分几何_mathkit测试改进分析.md`；可复现脚本见 `scripts/gr_testbed.py`
> （在工作区同名副本为 `mathkit_gr_testbed.py`）。

## 1. 约定对齐（可直接用书中度规，无需换算）

- 书「惯例与符号」p441：4 维时空度规采用 **−+++** 号差；黎曼/里奇张量惯例与 **Wald (1984)** 一致。
- mathkit 默认度规即 −+++，实测符号对齐：
  `FRW(k=0)` 给 `R_00 = −3a''/a`、`G_00 = 3a'²/a²`、`R = 6(aa''+a'²)/a²`；
  `dS` 给 `R = 4Λ`、`K = 8Λ²/3`；`AdS` 给 `R = −4l`。
- 书用**抽象指标**（§2.6 p62），mathkit 只吃坐标基分量矩阵；写用例前要人工翻译指标。

⚠ OCR 文本只用来定位取材，不能直接当公式真值：p1167 常曲率空间定义、
p441 符号表都有 OCR 符号误识。任何期望值写进 selfcheck 前必须对照原扫描页。

## 2. 实测覆盖（27 项，25 通过 / 1 性能缺口 / 1 半自动；2026-11-09 已把 T15–T17 的缺口用例翻转为正向断言）

| 层 | 能算（回归基线） | 算不了 / 要人工 |
|---|---|---|
| 曲率标量 | S² `R=2`；Schwarzschild `K=48M²/r⁶`；dS/AdS `R`、`K`；FRW `R`、`G_00`；RN `R=0` | Kerr BL 全量 `scalar` 300 s 超时 |
| 张量 | Weyl（Schwarzschild 非零 24/256；dS、FRW 全零）、Ricci、Einstein、Christoffel、Bianchi（三类恒等式自洽校验，见「已补」） | 外曲率、测地偏离 |
| 非对角 | EF 坐标非对角 K 仍 `48M²/r⁶`（坐标不变性）；Kerr `metric` 求逆/行列式 16 s | 一般非对角 4D 全曲率的性能 |
| 协变导数 | `covdiff`、`divergence`（Noether 流 `ρ'+3ρa'/a`）、`metric-compat`、`killing`（判定+求解，求解走拟设） | 一般度规的完整 Killing 代数（字典外生成元会漏） |
| 其它 | `geodesic`、`lie`（李导数，任意张量场）、`solve`（Kerr 视界 `r=M±√(M²−a²)`）、`dirac` γ 代数、`cg` SU(2) | 标量场 Lie 导数、微分形式/楔积/Cartan、NP/Ψ_i/Petrov、变分/ADM |

两个明确缺口：

1. **`tensor` 不自动启用 `--physics`**：RN/KN 度规里的 `Q` 触发
   `TypeError: 'AssumptionKeys' and 'Integer'`；显式 `--physics` 后 `R=0`、`R_θθ=Q²/r²` 均正确。
   这是既有物理符号保护没覆盖到 `tensor` 的回归漏洞（§8.4 p277、§13.1）。
2. **4D 一般非对角全曲率不可用**：Kerr BL 坐标全量 `scalar` 300 s 无输出，
   `--no-simplify` 130 s 亦无输出；与 `covdiff` 阶数爆炸同源（§13.2）。

### 已补（原缺口）

- **`lie`**：任意张量场的李导数（偏导形式，不需联络）；`--metric` 给 Killing 方程左端
  `L_v g_μν = ∇_μv_ν + ∇_νv_μ`。标量场暂不支持（指标串至少 1 个）。
- **`killing`**：判定（`--field`）+ 求解（拟设）。求解走“多项式总次数 ≤ `--degree` / 度规里
  `sin`、`cos` 单项式”的拟设，每个解精确回代——**无伪解但可能漏解**；`n(n+1)/2` 只用于报警。
  零空间用**精确 RREF**（`sp.Matrix(有理系数).nullspace()`）而非数值 SVD，所以基向量是规范形：
  Minkowski 直接给出 0/±1 系数的标准 Poincaré 基（4 平移 + 3 旋转 + 3 boost），可肉眼识别；
  早期数值路径的系数是 10¹⁸ 量级、无法辨认。精确路径在该尺度上还更快（Minkowski 440→248 ms）。
  典型漏解：S² 上只拿到 1 个（`∂_φ`），另两个生成元含 `sinθ` 负幂与 φ 的三角函数，超出字典；
  dS 静态同理。这是字典限制，不是度规没对称性。
- **`bianchi`**：`R^ρ_[σμν]=0`、`∇^aG_ab=0`、`∇_[λR_μν]σ^ρ=0` 三项自洽校验。**Γ 由 g 现算时
  三项都是恒等式**，默认模式只能抓实现错误；要能 FAIL 需 `--conn` / `--conn-patch` 换非
  Levi-Civita 联络（对称扰动只破收缩项，非对称扰动三项全破）。
- **P2 已落地（2026-11-09）**：顶层 `variation`（Euler–Lagrange，含手写公式独立重算对账）；`tensor adm`（3+1 分解，FRW 约束还原 Friedmann 方程 `6(k+ȧ²)/a²`）；`tensor energy`（NEC/WEC/SEC/DEC，**三值输出**，真空能恰好 SEC FAIL）；`tensor structure`（结构常数 + 反对称 + Jacobi，S² 给出书 eq. G-7-6 的 `C³₁₂=1` 等）；顶层 `gauge`（阿贝尔 + 非阿贝尔场强、规范不变性实算、协变导数）。
- **P1 已落地（2026-11-09）**：`tensor scalar --sparse`（Kerr `R=0` **8.7–48.3 s**，且是分子对 ⟨s²+c²−1⟩ 的 Groebner 余式为 0 的**严格符号证明**，不是数值抽检；老路径 300 s 超时）；顶层 `forms`（wedge / d / hodge / cartan / bianchi，Cartan 2-形式与 `riemann` 在 S² 4/4、Schwarzschild 96/96 逐分量相等）；`tensor np`（Schwarzschild `Ψ₂=−M/r³`、其余为 0、Petrov D）。
- 仍未补：书 §5.7 的**刚性/正交归一标架** Cartan（`ω_μν=−ω_νμ`、式 5-7-19）、完整 Petrov 分类器、Kerr `Ψ₂` 的符号证明（目前只有 3 点数值验证）；`--tetrad`（用户指定正交标架求曲率）也尚未接进 `tensor` 的曲率 op——目前 `--tetrad` 只在 `tensor np` 里用于指定类光标架。

> 下面的优先级表保留原始规划作为记录；P0 全部、P1 的 `--sparse`/`forms`/`np`、P2 全部已于 2026-11-09 落地。

## 3. 改进优先级（书中驱动页 → 验收判据）

| 级别 | 改动 | 书中出处 | 验收 |
|---|---|---|---|
| P0 | `tensor` 内置物理符号保护 | §8.4 / §13.1 | RN 不加 `--physics` 也给 `R=0` |
| P0 | `tensor killing`（covdiff → 反对称判零 → solve） | §4.3 p108–110、附录J p1168 | Schwarzschild 4 个、FRW k=0 6 个空间 Killing；不越过 `n(n+1)/2` |
| P0 | `tensor bianchi`（`∇_[aR_bc]d^e=0`、`∇^aG_ab=0`） | §3.4 p94/p96、§8.7 p291 | 任意度规 PASS；故意写错 Γ 时 FAIL |
| P0 | 新增回归项：dS/AdS、FRW、EF 坐标不变性、RN+Q、Noether 散度 | 全书 | 加入 selfcheck 后全过 |
| P0 | 文档显式声明号差与 Riemann 约定 | p441 | 切换 (+,−,−,−) 的符号行为可查 |
| P1 | 稀疏/标架法曲率路径 `--sparse` / `--tetrad` | §5.7 p141、§8.7 p286、§13.2 | Kerr `R=0` 在 60 s 内得出 —— **`--sparse` 已落地（8.7–48.3 s，严格符号证明）**；`--tetrad` 求曲率仍未接 |
| P1 | `tensor lie`、`forms`（wedge/d/Hodge/Cartan）、`tensor np` | §4.2、§5、§8.7 | Cartan 2-形式与 `riemann` 对账；Schwarzschild `Ψ₂=−M/r³`、其余为 0 —— **2026-11-09 已全部落地** |
| P2 | 变分/ADM、李代数结构常数、规范场强、能量条件 | §15、附录D/E/G/I | 各自可复现的最小用例 —— **2026-11-09 已全部落地**，见下节 |

**明确列为边界、不新增符号命令**：第1章拓扑、第11章因果结构、第12章 Penrose 图与共形紧化、
附录E 奇性定理的定性部分。这些是几何/定性推理层，应交给可视化或人工，不要伪装成待补命令。

## 4. 复现

```bash
# 在工作区或本 skill 的 scripts 目录
python mathkit_gr_testbed.py                 # 全部
python mathkit_gr_testbed.py --only T04,T05 # 指定项
```

脚本按 id 合并已有 `mathkit_gr_testbed_results.json`，可分批跑；
输出判定摘要 `mathkit_gr_testbed_report.md`。命令走托管 venv 的绝对路径，单次导入约 1.5–3 s。
