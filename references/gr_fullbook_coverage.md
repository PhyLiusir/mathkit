# 全书素材覆盖：习题 / 空白章 / 长推导（mathkit 分析与改进）

> 承接 `references/gr_diffgeom_testbed.md`。上一轮只用了全书约 40 页取材、约 30 个公式断言；
> 本轮把此前未利用的三类内容全部纳入分析与改进，详细文件在
> `C:\Users\联想\WorkBuddy\2026-11-08-22-51-59\mathkit_GR_改进包\`：
> `习题用例集.md`、`空白章最小用例.md`、`长推导与选读分析.md`、
> `extract_fullbook.py` / `_fullbook_extract.json`、`mathkit_fullbook_cases.py` /
> `mathkit_fullbook_results.json` / `mathkit_fullbook_report.md`（用例脚本已固化为
> `scripts/gr_fullbook_cases.py`）。

## 1. 三类素材的规模

| 素材 | 抽取结果 | 产物 |
|---|---:|---|
| 每章末「习题」书签 | **20 个习题区 / 255 道题**（证明型 186、可计算型 44、概念型 25） | `习题用例集.md`：逐题标注类型与「可用作哪一层」 |
| 只被点名的章/附录 | 第6/7/9/14/16章、附录B/C/D/F/G/H/I 共 11 个，另附录A 给出补用例方向 | `空白章最小用例.md`：每章 1–2 条最小 CLI 用例 |
| 长推导 / 选读 | §3.4（4 页带编号公式）、§8.7（16 页）、第15章（77 页）、第16章（79 页），共 **176 页** | `长推导与选读分析.md`：拆成可验证锚点 + 明确边界 |

合计可执行回归素材从 **27 项增加到 47 项**（新增 20 项，实测 **19 PASS / 0 FAIL / 1 MANUAL**）。
⚠️ 原来的 6 项「缺口确认」（命令不存在即预期成立）在 P1/P2 落地后已失效：
F14/F15/F16/F18 与 T15/T16/T17 会因「命令已存在但参数不足」而假 PASS，或（F16）直接 FAIL。
2026-11-09 已把它们**全部翻转为正向断言**（`contains` 真实结果片段），并新增 F20 把
`--sparse` 的 Kerr 60 s 硬指标钉进回归。**不要再用 `gap` 模式守已实现的命令。**

## 2. 新增实测结论（可直接进 selfcheck）

| 用例 | 命令要点 | 结果 |
|---|---|---|
| F01 | `linalg det` 洛伦兹 boost 矩阵 | `1` |
| F02 / F03 | Minkowski `tensor scalar` / `ricci` | `0` / 全零 |
| F04 / F05 | `solve "1-2*M/r"`、`diff` 有效势 | `r=2M`；导函数展开（人工核对极值） |
| F06 | `dsolve "Derivative(f(t),t,2)+w^2*f(t)=0"` | `C1·e^{-itw}+C2·e^{itw}`，回代 PASS |
| F07 | KN 视界根（含 Q，用 `--sym` 保护） | `M±√(M²−Q²−a²)` |
| F08 | 表面引力 κ 化简 | `√(M²−a²)/(2M(M+√(M²−a²)))` |
| F09–F12 | Hermitian 本征值 / 复相位 / 理想流体本征值 / su(2) 伴随矩阵 | 全部与预期一致 |
| F13 | `tensor divergence` Noether 守恒流 | `ρ̇+3ρȧ/a` |
| F14–F18 | `gauge` / `variation` / `tensor np` / `tensor bianchi` / `forms` | 均「未知命令/op」，缺口成立 |

## 3. 三个必须回流到改进规格的新发现

1. **物理符号劫持不限于 `tensor` 路由**：委托层 `solve "r²−2Mr+a²+Q²" r` 同样报
   `AssumptionKeys ** Integer`；`--sym "Q:real,…"` 可绕过。P0-1 必须做在**全局解析层**，
   同时覆盖 router 与 DELEGATE，只改 tensor 会留下半截修复。
2. **`--physics` 与委托命令位置冲突**：`--physics solve … r` 报 `用法: solve EQS VARS`（F19 复现）。
   P0-1 的验收要包含「全局开关不破坏委托命令参数解析」。
3. **`dsolve` 的 `Eq(...)` 写法被解析成 `False`** 并抛 `AssertionError`；
   写成 `表达式=0` 正常。P0-5 文档需补输入格式，或解析层兼容 `Eq(...)`。

## 4. 对 P0/P1/P2 的更新

- **P0-1**：保护范围从 `tensor` 扩到 `solve` / `dsolve` / `diff` 等委托命令；新增 F07、F19 两条验收。
- **P0-3**：`tensor bianchi` 的语料从 p94/p96 扩到 §3.4 全证明链与 §8.7 的 NP 比安基恒等式。
- **P1-3 / P1-4**：`forms` 与 `tensor np` 的验收锚点来自 p141 Cartan 第二结构方程、
  p288 曲率 2-形式、p291 NP 方程组（注意这些页有 OCR 指标错乱，需回原页核对）。
- **P2-1 / P2-3 / P2-4**：第15章变分与 ADM、附录I 规范场、第16章 κ 与能量条件，
  各自的最小用例已在 `空白章最小用例.md` 中给出。
- **P0-4**：selfcheck 新增回归项时，**SKILL.md / README.md 里声明的既有条数必须同步更新**，
  `audit_docs.py` 会做数字断言。

## 5. 纪律（沿用）

- 习题与长推导里的公式都来自 OCR，p100、p141、p291、p441、p941 有已知误识/错乱；
  **任何期望值写进断言前对照原扫描页**。
- 证明型习题不做「整段塞进 CLI」，转成 `killing` / `bianchi` / `forms` / `np` 的验收判据；
  概念型习题与图示、Penrose 图、因果结构走 RAG / 多模态或边界文档。
- 恒等式类命令必须有「故意写错输入 → FAIL」的反例，避免假 PASS。
