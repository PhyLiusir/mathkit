---
name: mathkit
description: 统一符号/数值数学计算工具（SymPy 1.14 + SymEngine 0.15）。当需要化简、展开、因式分解、求导/积分/极限/级数、解方程（代数、方程组、ODE、递推、丢番图、不等式）、线性代数分解、数论、概率统计、单位换算、Wigner/CG 系数、逻辑可满足性、LaTeX 排版或 C/Python 代码生成时使用；也用于对已有推导做数值复核。
agent_created: true
---

# mathkit

## 用途

把「符号推导 + 数值复核 + 格式化输出」收进一个 CLI：默认 SymPy 保证语义正确（假设、分支、特殊函数），
需要极限吞吐时用 `se` 子命令全程留在 SymEngine，输出前才做格式化。

积分/极限/留数/ODE 等重度命令走文件内**已内置的加固层**（原 `sympy-math` 的 `math_tool.py`，已并入本文件），
整个项目**不依赖任何外部代码**：clone 下来即可全功能运行。

## 调用方式（Windows 沙箱注意事项）

python 用托管 venv 的**绝对路径**、脚本用绝对路径、**直接内联，禁止 `PY=...; "$PY"` 这类变量赋值**（会触发
`sandbox-center cmd decisionRecord missing`）：

```bash
python scripts/mathkit.py <命令> [参数...]
```

全局开关：`--json`（机器可读）、`--sym "x:positive,n:integer"`（符号假设）、`--preserve-e`（关闭 e→E）。

## 命令地图

### 代数
| 命令 | 用法 | 示例 |
|---|---|---|
| `simplify` | `EXPR` | `simplify "sin(x)^2+cos(x)^2"` |
| `expand` | `EXPR` | `expand "(x+1)^6"` |
| `factor` | `EXPR [--modulus p]` | `factor "x^4-1"` |
| `apart` / `together` / `cancel` | `EXPR [VAR]` | `apart "1/(x^2-1)" x` |
| `trigsimp` | `EXPR [--method matching\|groebner\|combined] [--deep]` | `trigsimp "sin(x)*cos(x)"` |
| `refine` | `EXPR "x:positive,y:real"` | `refine "sqrt(x^2)" "x:real"` |
| `fu` | `EXPR [--rule TR8]` | `fu "sin(x)^2/(1-cos(x))"` |
| `factor_terms` | `EXPR` | `factor_terms "(x+1)^10-x^10-10*x^9"` |
| `simp` | `EXPR [--order ...] [--probe N] [--no-check]` | `simp "sin(x)^2/(1-cos(x))"` |
| `logcombine` / `powsimp` / `radsimp` | `EXPR` | `radsimp "1/(sqrt(2)+1)"` |
| `expand_trig` / `ratsimp` / `sqrtdenest` / `powdenest` / `signsimp` / `separatevars` / `besselsimp` | `EXPR` | `sqrtdenest "sqrt(5+2*sqrt(6))"` |
| `collect` | `EXPR VAR` | `collect "x*y+x*z" x` |
| `rewrite` | `EXPR TARGET` | `rewrite "sin(x)" exp` |
| `gcd` / `lcm` | `A B` | `gcd "x^2-1" "x-1"` |
| `resultant` / `discriminant` | `P Q [VAR]` | `discriminant "x^2+1" x` |
| `groebner` | `"P1,P2" "x,y" [--order lex]` | `groebner "x^2+y^2-1,x-y" "x,y"` |
| `roots` / `nroots` / `minpoly` / `degree` | 见 `--help` | `nroots "x^5-x+1" --n 6` |

### 微积分
| 命令 | 说明 |
|---|---|
| `diff EXPR VAR [N]` | 求导（委托，支持 `--at`） |
| `integrate EXPR VAR [A B]` | 积分，带符号/数值双通道对账（委托） |
| `limit EXPR VAR POINT [DIR]` | 极限，多重兜底（委托） |
| `series EXPR VAR POINT [N]` | 级数，`--coeffs` 列系数（委托） |
| `summation VAR LO HI EXPR` / `product ...` | 求和/求积（委托） |
| `residue EXPR VAR POINT` | 留数，双通道（委托） |
| `contour EXPR VAR --domain upper\|lower\|unit\|all` | **留数定理算围道积分**（本文件实现，见专节） |
| `laplace EXPR T` / `ilaplace EXPR S` / `ftransform EXPR X` | 积分变换（新增） |

### 求解
| 命令 | 用法 |
|---|---|
| `solve "EQS" "vars"` | 委托，支持方程组 |
| `solveset EQ VAR [--domain reals\|complex\|integers]` | 解集，返回 `ImageSet`/`FiniteSet` |
| `linsolve "eqs" "x,y"` / `nonlinsolve ...` | 线性/非线性方程组 |
| `dsolve "EQ" "y(x)"` | ODE（委托，自动回代验证） |
| `rsolve "EQ" a` / `diophantine EQ` | 递推 / 丢番图 |
| `ineq EXPR VAR` / `nsolve EQ VAR --x0 1.0` | 不等式 / 数值根 |

### 线性代数
`linalg <op> "[[..],[..]]" [arg]`，op ∈ `det inv rank rref trace transpose nullspace columnspace
rowspace charpoly eigen eigenvects jordan qr cholesky svd pinv expm norm cond solve pow
diagonalize lstsq hstack vstack conjugate nullity gramschmidt adjugate`。
旧接口 `matrix <op> MAT` 仍然可用（委托）。

### 数论 / 统计
- `nt <factorint|isprime|primes|totient|divisors|nextprime|primepi|crt|cf|binomial|partitions> ...`
- `stats <pdf|cdf|quantile|sample> <normal|uniform|exp|poisson|binomial|geom|gamma|chi2|t|beta|f|lognormal> ...`
  例：`stats pdf normal 0 1 x`、`stats cdf normal 0 1 0`、`stats sample normal 0 1 --n 5`
- `dist/expect/var/mgf/mle/ci` 走委托。

### 物理 / 单位 / 逻辑 / 输出
```bash
convert "3*kilometer/hour" "meter/second"     # 单位换算
wigner 1 1 0 0 0 0                            # 3j 符号（--kind 6j/9j）
cg 1/2 1/2 1 1/2 -1/2 0                       # Clebsch-Gordan
hydrogen 1 0                                  # 氢原子径向函数与能级
dirac "gamma^mu gamma^nu gamma_mu" --dim "4-2*eps"     # 任意维数 D 缩并（保留 O(D-4) 项）
dirac "(pslash + m) (pslash - m)"                      # 线性组合展开
qft master 0 2 --expand                                # d 维单圈主积分 + MSbar 展开
qft feynman "l^2 - m^2, (l + p)^2 - m^2" l             # 费曼参数化与配方对账
qft pv B0 "0" "m^2" "m^2" --expand                     # Passarino–Veltman A0/B0
qft renorm "1/eps - EulerGamma + log(4*pi) + 2" --scheme msbar
qft rge "3*lam^2/(16*pi^2)" lam mu                     # 求解并回代验证 RGE
qft check-process "e-,e+->mu-,mu+" --model qed --order "e^2"  # 纯 Python 守恒律/Furry/微扰阶/衰变阈值预检
qft fc-diag --process "u,ubar->u,ubar" --model sm --order "g_s^2*e^2" --paint --out diag.png  # 按微扰耦合阶筛图并导出 PNG/PDF/SVG/TeX
qft fc-uv "FAD[{q, m}, {q + p, m}]" q --kinematics "p^2=0" --scheme msbar --emit-wls -  # 纯 ASCII FeynCalc/Package-X 单圈极点与有限部分
qft fc-1loop --process "a->a" --model qed --emit-wls -  # FeynArts+FeynCalc+Package-X 端到端单圈（支持 qed/qed-all/qcd/sm、--nf、--mandelstam、--diagrams）
mathkit.py --engine cross --sym "a:positive" integrate "cos(a*x)/(1+x^2)" x 0 oo
dirac "gamma^mu gamma^nu" --trace             # gamma 矩阵求迹
tensor ricci --diag "1,r^2,r^2*sin(theta)^2" "r,theta,phi"   # GR 张量（见专节）
tensor kretschmann --diag "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2" "t,r,theta,phi"
logic sat "p & ~p"                            # SAT
logic simplify "(p|q)&(p|~q)"                 # 布尔化简
latex "x^2/2"                                 # LaTeX
codegen "sin(x)^2" --lang c                   # c/fortran/rust/julia/octave
to-numpy "x^2+1" x                            # 打印 lambdify 代码
```

### 几何 / 置换 / 数值 / 绘图
```bash
geo distance "Point(0,1)" "Line(Point(0,0),Point(1,1))"   # 点到直线
geo intersection "Circle(Point(0,0),1)" "Line(Point(-2,0),Point(2,0))"
geo area "Circle(Point(0,0),1)"                            # 也支持 Polygon/Triangle
perm order "[2,0,1]"          # 置换阶；sign/cycles/inverse/array/power
perm group "[[1,0,2],[0,2,1]]"  # 置换群：order / 交换性 / 循环性
neval "sin(x)*exp(-x)" "x=1.0"   # lambdify 数值求值
plot "sin(x)/x" "x:-10:10" --out fig.png   # 存 PNG（matplotlib Agg）
pretty "x^2+1"                   # 终端二维排版
```

## 物理 / 矢量 / 相量 / 量纲（2026-11-08 新增）

### 起因：一次真实的验算事故

用本 skill 验算郭硕鸿《电动力学》第五章公式手册时，撞上两个*静默错误*：

```bash
mathkit.py simplify "E*H"          # → e*H        （E 被当成欧拉数 2.718…）
mathkit.py simplify "Q^2*..."      # → TypeError: AssumptionKeys ** Integer
```
`sympy_parser.parse_expr` 的全局命名空间里 `E=sp.E`、`Q=sp.Q`、`S=sp.S`、`N=sp.N`、
`O=sp.O`，而 **E**（电场）、$Q$（电荷）、$S$（坡印廷矢量）正是电磁学主符号。
`--sym "E:real,Q:real"` 能绕过，但用户不会预先知道要绕——所以做成显式开关 + 新命令内置保护。

### `--physics`：全局符号保护

```bash
mathkit.py --physics simplify "E*H"              # → E*H
mathkit.py --physics simplify "Q^2 - Q*Q"        # → 0
```
把 `E B H D A J S Q P m p rho mu0 eps0 c k lam omega R r a b l x y z t I0 V w g j T f v u n`
注册为**实数**符号，压过 SymPy 内置对象；`vec/phasor/dim` 内部自动走同一套受保护解析器，
不需要显式加开关。**故意不覆盖** `I`（虚数单位，物理里常用作电流——请写 `I0` 或自行
`--sym I:real`）、`e`（欧拉数）、`N`、`O`、`gamma`、`beta`。

✅ `--physics`、`--preserve-e`、`--engine`、`--sym` 现在统一由 `RuntimeState.scoped()`
隔离：同一 Python 进程里反复调 `main()` 不会再互相泄漏状态。

### `vec`：3D 矢量代数 / 微积分恒等式

显式分量实现（不依赖 `sympy.vector` 的坐标系对象），坐标默认 `x,y,z`，可 `--coords "r,theta,phi"`。
矢量写成 `Matrix([a,b,c])`（支持加减）；也可用 `[a,b,c]` 作为算子参数。

```bash
mathkit.py vec cross "[1,0,0]" "[0,1,0]"          # → Matrix([[0],[0],[1]])
mathkit.py vec curl "[f2(x,y,z),-f1(x,y,z),0]"
mathkit.py vec dyad "[x1,x2,x3]" "[J1,J2,J3]" --part antisym
mathkit.py vec check "curl(curl(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)])))" \
                     "grad(div(Matrix([f1(x,y,z),f2(x,y,z),f3(x,y,z)]))) - lap(Matrix([...]))"
mathkit.py vec identities                          # 一次性对账，输出 6/6 PASS
```
表达式内可用 `cross/dot/div/curl/grad/lap/conv/norm2/dyad/dyad_a`；
`f1,f2,f3,g1,g2,g3,Ax,Ay,Az,Ex,Ey,Ez,Bx,By,Bz` 已预置为任意 `Function`，
否则恒等式会在常数分量上平凡成立（那等于没验）。

`vec identities` 内置的 6 条（都针对一般函数，不是特例）：
`curl(grad f)=0`、`div(curl V)=0`、`curl(curl V)=grad(div V)-lap V`、
`(curl V)×V=(V·∇)V-½∇|V|²`、`a×(b×c)=b(a·c)-c(a·b)`、
`(e·x)J-(e·J)x=-e×(x×J)`。后四条正是达朗贝尔方程、麦克斯韦应力张量、
多极展开并矢分解的代数骨架。

### `phasor`：复振幅时间平均

```bash
mathkit.py phasor avg "[E0,0,0]" "[0,H0,0]" --cross   # ½Re(E*×H)
mathkit.py phasor check "exp(I*w*t)*exp(-I*w*t)" "1"  # 符号 + 3 点随机复数抽检
mathkit.py phasor rms "A"                             # |A|/√2
```
`--cross` 给矢量叉积，否则点积；`check` 同时做符号相减与随机复数数值对账
（防 `re()/conjugate()` 在假设不足时静默给 0，这是本 skill 一贯的「静默错误要数值兜底」原则）。

### `dim`：七维量纲核对

把每个符号映射成 `[kg, m, s, A, K, mol, cd]` 的指数向量，对 `Add/Mul/Pow` 递归传播；
加法各项量纲不同会直接报「量纲不齐」。超越函数要求参数无量纲（`sin(E)` 报错），
未定义函数（`h(x)`）量纲未知也报错。

```bash
mathkit.py dim of "mu0*eps0*c^2"                 # → [0,0,0,0,0,0,0] 无量纲
mathkit.py dim of "m*c^2"                        # → [1,2,-2,...] 能量
mathkit.py dim check "S/c^2" "g"                 # → PASS（动量密度 = 坡印廷/c²）
mathkit.py dim check "eps0*E^2 + B^2/mu0" "w"    # → PASS（加法齐性）
mathkit.py dim check "mu0*omega^4*m^2/c^3" "P" \
                    --defs "m:0,2,0,1,0,0,0"     # 把 m 从质量改声明为磁矩 A·m²
```

> ⚠️ **内置表的键是「物理量符号」，不是 SI 单位名。** 这是最容易踩的一处：
> `A` 是**矢量势**（Wb/m）而不是安培，`m` 是**质量**而不是米，`t`/`T` 都是时间；
> `kg`、`s`、`K`、`mol`、`cd` 以及「米」**都没有内置**。
> 表外符号现在会**直接报错**并提示 `--defs` 写法，不再「告警后按无量纲算」——
> 旧行为会把 `kg*m/s^2` 静默算成 `kg^1`，是错答案。
>
> 内置 `E B H D A J S Q P p g j w mu0 eps0 c rho k omega lam l a b R r x y z t I0 V` 等常见量。
> 磁矩 `m` 默认被当成质量，必须用 `--defs` 覆盖。
> `--defs` 用 `;` 分隔多条，向量是七维指数：`"m:0,2,0,1,0,0,0;D:0,-2,1,1,0,0,0"`。
> 确知某符号无量纲、只是想跳过检查，才加 `--assume-dimensionless`（输出会标注该开关生效）。

```bash
# 按单位式算力，必须自己给单位定义
mathkit.py dim of "kg*m/s^2" --defs "kg:1,0,0,0,0,0,0;m:0,1,0,0,0,0,0;s:0,0,1,0,0,0,0"
# → [1,1,-2,0,0,0,0]  kg^1·m^1·s^-2
```

> 另一个坑：`f` 在物理符号层已被预置为频率符号，所以 `f(x)` 会在解析期报
> `'Symbol' object is not callable`。写未定义函数请换名（`h(x)`、`q(t)`）。

### 本次验算暴露的能力缺口与处置

| 缺口 | 表现 | 处置 |
|---|---|---|
| 物理符号被 SymPy 内置对象劫持 | `E*H→e*H`；`Q**2` 抛 `AssumptionKeys` | **已补**：`--physics` + 新命令内置保护 |
| 无矢量算子 / 无法验证矢量恒等式 | `div()` 缺参数报错；并矢缩并只能手拆分量 | **已补**：`vec` 的 8 个算子 + `check` + `identities` |
| 无复振幅时间平均 | `Re(conjugate(E)*H)/2` 停在符号形式且 E 被劫持 | **已补**：`phasor` |
| 无公式级量纲核对 | `convert` 只能换算单位；`tesla`↔`weber/meter` 曾被我误当成等价（真值是 `weber/meter²`） | **已补**：`dim` |
| 带符号上下限的定积分数值锚点失败 | `integrate ... -a a` 报 `could not convert '-a' to float` | **仍存在**：符号结果可信，锚点通道跳过；用 `subs` 给数值再核 |
| 端点可去奇点被误报 | `∫₀^π cos²(π/2 cosθ)/sinθ dθ` 提示「奇点 [0]，结果可能不可信」，但 `limit` 证明 θ→0 时被积函数→0，数值 1.2188267 完全可信 | **仍存在**：用 `limit` 手工复核后再采信数值积分 |
| `∇²(1/r)=-4πδ(r)` 一类分布恒等式 | `simplify` 不做分布导数 | **仍存在**：属符号分析的边界，需在 `sympy.physics.vector`/分布理论层另做 |
| 球坐标 / 曲线坐标的矢量算子 | `vec` 只按直角坐标分量求导 | **仍存在**：`--coords` 只换变量名，不换度规；曲线坐标请用 `tensor covdiff` |
| `--physics` 同进程泄漏 | 批量脚本里一次注册影响后续所有命令 | **已修复**：由 `RuntimeState.scoped()` 在 `main()` 退出时自动还原 |

> 一句话：**新命令补的是「公式手册验算」这一层的静态检查**，
> 动态/分布/曲线坐标的计算仍要回 SymPy 原语或 `tensor` 命令。
> 别把「工具没报错」当成「物理正确」：量纲齐、恒等式成立，仍不等于规范条件、
> 边界条件与近似适用范围都对。

## 化简：`simplify` 够不着的地方

`simplify` 是启发式：把 `factor/trigsimp/besselsimp/powsimp/...` 挨个试一遍，最后按
`count_ops` 挑最短的。两个后果——它**没有 assumptions 参数**，也**经常原地打转**：

```bash
mathkit.py simplify "sin(x)^2/(1-cos(x))"                      # -sin(x)**2/(cos(x) - 1)  只翻了分母符号
mathkit.py fu       "sin(x)^2/(1-cos(x))"                      # cos(x) + 1
mathkit.py trigsimp "sin(x)^2/(1-cos(x))" --method groebner     # cos(x) + 1
```

按目标选工具，别一律 `simplify`：

| 想得到什么 | 用 | 关键点 |
|---|---|---|
| 带假设化简 | `refine EXPR "x:positive,y:real"` | `simplify` 无此参数；多谓词内部用 `And` 合并 |
| 三角恒等形 | `trigsimp --method matching\|groebner\|combined`、`fu [--rule TR8]` | 三种 method **结果形状不同**，不是精度差异 |
| 提公因子但别展开 | `factor_terms` | `factor` 会先把式子摊平：`(x+1)^10-x^10-10x^9` 被展成 10 项 |
| 有理式 | `cancel` / `apart` / `together` / `ratsimp` | `cancel` 会填洞，见下 |
| 不挑方法，只要更短 | `simp EXPR` | 见下节 |

`refine` 的可用属性：`positive negative nonzero nonnegative nonpositive real complex
imaginary nonreal rational irrational integer prime even odd finite infinite hermitian`。

**`--method groebner|combined` 的结果跨进程不可复现**：同一输入在多次运行间会在
「cos 基」与「sin 基」之间摆动（实测 5 次里 3 次给 `cos(4*x)/2 + 1/2`、2 次给
`cos(2*x)**2`，两者数学等价）。原因是内部依赖集合迭代顺序，受 `PYTHONHASHSEED` 影响。
需要可复现的产物就留在 `matching`；`groebner` 只用于人眼看结果，别写进自动化断言。

### `simp`：自动流水线 + 数值抽检

按 `cancel → trigsimp → fu → factor_terms` 顺序试，每步必须**同时**满足两个条件才采纳：

1. `count_ops` 严格变小（持平时比字符长度：`sin(x)*cos(x)` 与 `sin(2*x)/2` 的 ops 都是 3）；
2. 在 3 个随机实点上数值一致（`--probe` 改点数，`--no-check` 关掉抽检）。

```bash
mathkit.py simp "sin(x)^2/(1-cos(x))"
# 原式: …   ops=5
#   cancel             ops 5 → 6   ✗ 回退（ops 未变小，数值一致）
#   trigsimp           无变化
#   fu                 ops 5 → 2   ✓ 采纳（已数值抽检）  cos(x) + 1
# 结果: cos(x) + 1
```

`--order "simplify,factor"` 可换流水线，全部可用步骤见 `--order` 写错时的报错列表。

**随机抽检抓不到孤立奇点**，所以 `cancel` 之后单独做一次定义域检查：枚举原式分母的零点，
凡是「原式无定义、化简后有值」的点都会打 ⚠️。

```bash
mathkit.py simp "(x^2-1)/(x-1)"      # 结果 x + 1，同时告警：cancel 填掉了可去奇点 x=1
```

## 留数定理算积分：`contour`

`residues` 只给极点和留数，**不会**替你乘 2πi，也不会替你判断哪个极点在围道内。`contour` 把这一整套串起来：

```bash
mathkit.py contour "1/(1+x^2)" x                    # 默认 --domain upper
mathkit.py contour "1/(2+cos(x))" x --trig          # ∫₀^{2π}，自动 z=e^{iθ}
mathkit.py contour "1/(x^4+1)" x --domain lower     # 下半平面
```

五步：枚举极点 → 按围道筛选 → 逐点 `sp.residue` → 乘 2πi → **三通道对账**。

`--domain` 的语义（决定 2πi 前有没有负号）：

| `--domain` | 围道 | 结果 | 对应的积分 |
|---|---|---|---|
| `upper`（默认） | 上半平面半圆，逆时针 | `2πi·Σ_{Im>0} Res` | `∫_{-∞}^{∞} f dx`（需大圆弧趋于 0） |
| `lower` | 下半平面半圆，顺时针 | `-2πi·Σ_{Im<0} Res` | `∫_{-∞}^{∞} f dx` |
| `unit` | `\|z\|=1` 逆时针 | `2πi·Σ_{\|p\|<1} Res` | `∮_{\|z\|=1} f dz` |
| `all` | — | `2πi·Σ_all Res = -Res_∞` | 无实积分含义，仅核对用 |

**三通道对账**（任一 FAIL 都会打 ⚠️）：

1. 直接 `sp.integrate` 符号积分，与围道结果比对；
2. 围道内每个极点逐一做**小圆数值围道**（半径取到最近邻极点距离的 0.3 倍，避免大围道振荡让 `quad` 失准），数值 ΣRes 与符号 ΣRes 比对；
3. `Σ_all Res + Res_∞ = 0`，检查**极点是否漏枚举**（`exp(I x)` 这类 ∞ 处本质奇点的函数会自动跳过此项）。

### `--trig`：三角积分

`∫₀^{2π} F(θ)dθ` 手做换元极易出错，交给工具：

```bash
mathkit.py contour "1/(2+cos(x))" x --trig
# expand_trig → cos θ=(z+1/z)/2, sin θ=(z-1/z)/(2i) → 乘 dz/(iz) → domain 自动切到 unit
```

代换后会打印实际被积函数，**务必肉眼核一眼**：`∫₀^{2π}dθ/(2+cosθ)` 应变成 `-2i/(z²+4z+1)`。

### 仍然要你自己负责的四件事

`contour` 只算「2πi·ΣRes」，围道本身合不合法它不管：

1. **大圆弧是否趋于 0**（Jordan 引理）——有理函数分母次数比分子高 ≥2 时成立，其余自己证；
2. **支点 / 多值函数**（`√z`、`log z`、`z^a`）——分母解不出极点时会报错，需换键孔或扇形围道手算；
3. **无穷族极点**（`1/sin z`）——会打警告，枚举只覆盖解出的有限个，结果不可引用；
4. **实轴上有极点**——`sin(x)/x` 这类会输出 `结果: 0 ← 不可用`，正解是缩进绕行后取极限，`contour` 不代劳。

最后一条是刻意设计：工具宁可给一个带红字标注的 `0`，也不会静默返回看起来像答案的东西。

## Dirac 代数：`dirac`

SymPy 自带的 `physics.hep.gamma_matrices` 只会算**完整缩并后的迹**——保留自由指标的化简它不做
（`simplify(gamma^mu gamma^nu gamma_mu)` 原样返回），也不支持 γ5。`dirac` 补的就是这一块：

```bash
dirac "gamma^mu gamma^nu gamma_mu"                       # -2*gamma^nu
dirac "gamma^mu gamma^nu gamma^rho gamma_mu"             # 4*g(nu,rho)
dirac "gamma^mu gamma^nu gamma^rho gamma^sigma" --trace  # 4(g g - g g + g g)
dirac "gamma5 gamma^mu gamma^nu gamma^rho gamma^sigma" --trace   # -4i eps
dirac "pslash pslash"                                    # p^2
```

### 记号

| 写法 | 含义 |
|---|---|
| `gamma^mu` / `g^mu` / `γ^mu` | γ^μ |
| `gamma_mu` / `g_mu` | γ_μ |
| `gamma5` / `g5` | γ5 |
| `pslash` / `qslash` | p̸ = γ^μ p_μ |
| `mu nu rho sigma lam tau alpha beta`（或 `μ ν ρ σ λ τ α β`） | 指标名 |

分隔用空格或 `*` 都行。`--trace` 是纯布尔开关，位置随意（`dirac --trace EXPR` 也行）；
早版本里它会吞掉后面的表达式，现在由解析层的 `_BOOL_FLAGS` 兜住了。

### 算法

闭式公式 + 递归，不是规则表：

- 一对缩并指标夹 k 个 γ：**k 奇 → −2·(反转序)**，**k 偶 → 4·Σ(±g·g 全完美匹配)**。
  k=1 给 −2γ^ν，k=2 给 4g^{νρ}，k=4 自动生成与迹同结构的三个 g 项。
- 多层缩并：反复取**最内层**配对（保证中间段是纯 γ 串），替换后继续。
- 迹：`tr(γ^{a1}…γ^{an}) = Σ_{j≥2} (−1)^j g^{a1 aj} tr(rest)`，`tr(1)=4`，奇数个 γ 为 0。
- γ5：先整体推到末尾（每个穿过 n 个 γ 给 (−1)^n），两两相消；
  `tr(γ5 γ^a γ^b γ^c γ^d) = −4i ε^{abcd}`，少于 4 个 γ 为 0。
- slash：把 `p̸` 当"指标 p"，`g^{pq}→p·q`、`g^{pν}→p^ν`、`g^{pp}→p²`。

### 验证方式

不是"看着像对"。用显式 4×4 Dirac 矩阵交叉验证：4 类迹（2γ / 4γ / 6γ / γ5+4γ）
与 4 类缩并（k=1…4），各 12 组随机指标，共 **96 次矩阵级比对全过**。
改了引擎先跑 `python scripts/verify_dirac.py`（退出码非 0 就是退化）。

### 边界

1. **`tr(γ5 × 6 个以上 γ)` 未实现**——直接报错，不给半截答案；
2. **形式不唯一**：k 偶给的是展开的 g 组合，中间指标重合时不会自动合并同类项；
3. **约定**：`tr I = 4`、`ε^{0123}=+1`、`tr(γ5 γ^a γ^b γ^c γ^d) = −4iε^{abcd}`（Peskin）；
   换约定（如 West）符号要自己翻；
4. 只认**上/下配对**；`gamma^mu gamma^mu`（同号重复）不缩并，原样保留。

## GR 张量：`tensor`

SymPy 自带 `sympy.diffgeom`，但这个模块有两个坑，所以本文件**自实现**（矩阵求逆 + 显式公式），
只借它的 `twoform_to_matrix` 做交叉核对：

1. **符号一致性（静默错误）**：`metric_to_*` 要求坐标符号必须与 `cs.coord_functions()` 返回的
   是**同一个对象**。传自己造的 `Symbol("theta", real=True)`（同名、只是假设不同）会被判为
   无关变量，求导**静默返回 0** —— 张量全零且不报错。实测对照：
   ```
   用自己 Symbol 构造   : [[[0,0],[0,0]],[[0,0],[0,0]]]        ← 全 0，无报错
   用 cs.coord_functions: [[[0,0],[0,-sinθcosθ]],[[0,1/tanθ],[1/tanθ,0]]]  ← 正确
   ```
2. **API 不稳定**：`metric_to_*` 的返回值在 SymPy 1.x 之间从 `dict` 改成了 `NDimArray`。

### 用法

```bash
# 矩阵形式：任意对称度规，支持非对角（Kerr 的 g_tφ 这类）
mathkit.py tensor ricci "[[1,0],[0,sin(theta)^2]]" "theta,phi"

# --diag 简写：只给对角元
mathkit.py tensor ricci --diag "1,sin(theta)^2" "theta,phi"

# Schwarzschild 全套
G='-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2'
mathkit.py tensor kretschmann --diag "$G" "t,r,theta,phi"
mathkit.py tensor weyl        --diag "$G" "t,r,theta,phi"
```

### 操作表

| op | 输出 | 阶 | 说明 |
|---|---|---|---|
| `metric` | `g_μν`、`g^μν`、`det g` | 2 | 顺带给出逆度规 |
| `christoffel` | `Γ^λ_μν` | 3 | `--first` 给第一类 `Γ_λμν` |
| `riemann` | `R^ρ_σμν` | 4 | `--lower` 给全下指标 `R_ρσμν` |
| `ricci` | `R_μν` | 2 | 自动对账对称性 |
| `scalar` | `R` | 0 | 自动对账 `G^μ_μ = −R(n−2)/2` |
| `einstein` | `G_μν = R_μν − ½R g_μν` | 2 | |
| `kretschmann` | `K = R_ρσμνR^ρσμν` | 0 | 判断"真曲率"而不只是"非真空" |
| `weyl` | `C^ρ_σμν` | 4 | 仅 n≥3；自动对账无迹性 |
| `geodesic` | `d²x^λ/dλ² = −Γ^λ_μν v^μv^ν` | — | 速度记作 `v_<坐标名>` |
| `covdiff` | `∇_μ T^{a…}_{b…}` | 阶+1 | 需给分量与指标串 `"u,d"` |
| `divergence` | `∇_μV^μ` | 0 | 矢量的协变散度 |
| `metric-compat` | `∇_α g_μν` | 3 | 恒为零，用来验联络是否正确 |
| `lie` | `L_v T^{a…}_{b…}` | 同阶 | 李导数；`--metric` 算 `L_v g_μν`；需 `--along "v^0,…"`（上指标） |
| `killing` | 判定 / 求解 | — | `--field` 判定；省略则按拟设求维数 |
| `bianchi` | 三类恒等式自洽校验 | — | `R^ρ_[σμν]=0`、`∇^aG_ab=0`、`∇_[λR_μν]σ^ρ=0` |
| `adm` | 3+1 分解 | — | `N`、`β^i`、`γ_ij`、`K_ij`、`³R`、约束 `H`/`M_i` |
| `energy` | 能量条件判定 | — | `NEC`/`WEC`/`SEC`/`DEC`，三值（PASS/FAIL/UNKNOWN） |
| `structure` | 李代数结构常数 | — | `[e_i,e_j]=Σ_k C^k_ij e_k` + 反对称/Jacobi 自检 |
| `np` | Newman–Penrose Weyl 标量 | — | `Ψ₀..Ψ₄` + Weyl 无迹自检 + Petrov 简判；`--tetrad` 可给类光标架 |

全局开关：`--all`（连零分量一起列）、`--no-simplify`（跳过化简，快但难看）、`--json`、
**`--sparse`**（仅 `scalar`：不造 256 分量 Riemann 的快路径，见下）。

### 协变导数：怎么传一个张量场

`metric` … `geodesic` 这些 op 的输入只须度规，指标位置固定；`covdiff` / `lie` 不一样，它们需要
一个**张量场**（`lie` 还需 `--along`），所以要多给分量（坐标的函数）和**每个指标是上还是下**。

```bash
# 矢量 V=(1,0) 在单位球面上求 ∇_μ V^ν     "u" = 一个上指标
mathkit.py tensor covdiff "[1,0]" "u" --diag "1,sin(theta)^2" "theta,phi"
#   → [1,1] = 1/tan(theta)   即 ∇_φV^φ = cotθ

# (1,1) 型 T^r_φ = 1，极坐标            "u,d" = 第一个上、第二个下
mathkit.py tensor covdiff "[[0,1],[0,0]]" "u,d" --diag "1,r^2" "r,phi"
#   → [0,0,1] = -1/r          即 ∇_r T^r_φ

# 同一套分量声明成全下指标，答案必须不同（否则指标处理就是假的）
mathkit.py tensor covdiff "[[0,1],[0,0]]" "d,d" --diag "1,r^2" "r,phi"
#   → [1,1,1] = r             全下指标时是 r，不是 1/r
```

**输出约定**：阶数 +1，**导数指标排在最前**。`[0,0,1]` 读作 `(∇的指标, 第1指标, 第2指标)`。

```bash
# 散度：∇_μV^μ，标量
mathkit.py tensor divergence "[r,0]" --diag "1,r^2" "r,phi"      # → 2

# 度量相容性自检：∇_α g_μν ≡ 0（Levi-Civita 联络的定义性质）
mathkit.py tensor metric-compat --diag "1,sin(theta)^2" "theta,phi"
#   → 全部为零，对账 PASS
```

`metric-compat` 值得单独说一句：它是**不需要输入张量场、直接验证联络实现**的最快检查
（`bianchi` 也能端到端校验，但更重）。
如果你怀疑联络算错了（比如度规里有个符号写反），先跑它 —— 恒等式不成立就说明 Γ 有问题，
不用等 Ricci 算出来才发现。

### 李导数、Killing 与 Bianchi

**`lie`（李导数，偏导形式，不需要联络）** 是唯一需要 `--along` 的 op；`--along` 给的是**上指标**
分量 `v^μ`，逗号分隔，个数必须等于坐标数。

```bash
# Killing 方程左端：L_v g_μν = ∇_μv_ν + ∇_νv_μ
mathkit.py tensor lie --metric --along "1,0,0,0" --diag "$G" "t,r,theta,phi"
#   → 全零，∂_t 是 Schwarzschild 的 Killing 场
mathkit.py tensor lie --metric --along "r,0,0,0" --diag "$G" "t,r,theta,phi"
#   → [0,1]=[1,0]=(2M−r)/r，r∂_r 不是 Killing 场

# 任意张量场：L_{r∂_r}(dr)=dr、L_{r∂_r}(∂_r)=−∂_r
mathkit.py tensor lie "[1,0]" "d" --along "r,0" --diag "1,r^2" "r,phi"   # → [0]=1
mathkit.py tensor lie "[1,0]" "u" --along "r,0" --diag "1,r^2" "r,phi"   # → [0]=−1
```

指标串至少 1 个——**标量场暂不支持**（`L_v f = v^μ∂_μ f`，可手工用 `diff` 求和）。

**`killing`（判定 + 求解）**：

```bash
# 判定 ξ^μ 是否 Killing
mathkit.py tensor killing --field "1,0,0,0" --diag "$G" "t,r,theta,phi"   # PASS（∂_t）
mathkit.py tensor killing --field "r,0,0,0" --diag "$G" "t,r,theta,phi"   # FAIL，[0,1]=(2M−r)/r
mathkit.py tensor killing --field "0,0,0,1" --diag "$G" "t,r,theta,phi"   # PASS（∂_φ）

# 求解：按拟设解 Killing 方程，报维数
mathkit.py tensor killing --diag "-1,1,1,1" "t,x,y,z"          # Minkowski → 10（上限 10）
mathkit.py tensor killing --diag "1,sin(theta)^2" "theta,phi"  # S² → 1（上限 3）
```

求解模式是**拟设**（多项式总次数 ≤ `--degree`，默认 2；度规里的 `sin/cos` 只按单项式处理），
每个解都精确回代过：**无伪解，但可能漏解**。维数上限 `n(n+1)/2` 只用于报警，不是"解全了"的证明。

基向量来自**精确 RREF 零空间**（有理系数矩阵直接 `nullspace()`，不是数值 SVD），
所以是**规范形**而不是任意组合——Minkowski 会直接吐出差 `0/±1` 系数的标准 Poincaré 基：

```text
ξ_(1)^μ = (1, 0, 0, 0)        ξ_(3)^μ = (x, t, 0, 0)      ξ_(5)^μ = (0, -y, x, 0)
                            ↑ boost(t,x)                ↑ 旋转(xy)
```

即 4 个平移 + 3 个旋转 + 3 个 boost，可肉眼识别。（早期版本用「取样 + 数值秩 + 数值零空间」，
基向量系数是 10¹⁸ 量级、无法辨认；换成精确 RREF 后不仅可读，Minkowski 还从 440 ms 降到 248 ms。）

实测能拿到多少（2026-11-09，默认 `--degree 2`）：

| 度规 | 求解得 | 真值 | 说明 |
|---|---|---|---|
| Minkowski 笛卡尔 | **10** | 10 | 饱和 `n(n+1)/2`，唯一满分项，系数全为 0/±1 |
| Schwarzschild | 2 | 4 | 缺 2 个含 `sinφ/cosφ` 的转动生成元 |
| S² | 1 | 3 | 缺 `sinφ∂_θ+cotθcosφ∂_φ`（需 `sinθ` 负幂 + φ 的三角函数） |
| dS 静态 | 2 | 10 | 缺含 `√(L²−r²)` 的 boost 类生成元 |
| FRW k=0 | **不支持** | 6 | 度规含未定义函数 `a(t)`，拟设不闭合，直接报错并提示改判定模式 |

`--degree` 的成本（Minkowski，精确 RREF 占多少）：

| `--degree` | 未知数 / 行数 | 耗时 | 其中 `nullspace()` |
|---|---:|---:|---:|
| 2（默认） | 60 / 110 | 248 ms | 2 ms |
| 3 | 140 / 220 | 764 ms | 44 ms |
| 4 | 280 / 420 | **16.7 s** | **10.2 s** |

`BUDGET = 420` 是行数上限，deg4 正好顶到；再高会直接报超预算。收益极小而代价陡增，**不建议超过 2**。

结论用法：**求解模式只在「验证已知 ξ」与「Minkowski 类平坦度规」上可靠**，一般度规请用判定模式
（`--field` 是精确的：给定 ξ 一定给出 PASS/FAIL）。基向量是规范形但**只保证张成解空间，
不保证是问题里最"物理"的那组**（比如旋转与 boost 可能带符号差异），**维数才是可靠结论**。

**`bianchi`（三类恒等式自洽校验）**：

```bash
mathkit.py tensor bianchi --diag "1,sin(theta)^2" "theta,phi"
mathkit.py tensor bianchi --diag "$G" "t,r,theta,phi" --quick    # 只跑 1)+2)
mathkit.py tensor bianchi --diag "$G" "t,r,theta,phi" --deep     # 强制跑完 3)，忽略预算
mathkit.py tensor bianchi --diag "$G" "t,r,theta,phi" --budget 60
```

验三件：`R^ρ_[σμν]=0`（代数循环）、`∇^aG_ab=0`（收缩 Bianchi）、`∇_[λR_μν]σ^ρ=0`（微分 Bianchi）。
**必须理解的边界**：当 Γ 由 g 现算（Levi-Civita）时，这三条**全是恒等式**——第 1 条只需 Γ 对 μν
对称，第 3 条只需无挠，第 2 条由 `∇g≡0` 推出，数学上不可能 FAIL。默认模式的价值是**端到端自洽
校验**，抓 Γ/Riemann/covdiff 的指标或符号实现错误；要让它真能 FAIL，必须换联络：

```bash
# 在 Levi-Civita 上覆盖一处 Γ^r_θθ：收缩 Bianchi FAIL，另两项 PASS
mathkit.py tensor bianchi --diag "$G" "t,r,theta,phi" --conn-patch "1,2,2=1.1*(2*M-r)"
# 破坏 μν 对称（只设 Γ^r_θφ、不设 Γ^r_φθ）：三项全 FAIL
mathkit.py tensor bianchi --diag "$G" "t,r,theta,phi" --conn-patch "1,2,3=1"
```

`--conn "完整 Γ 数组"` 可直接喂外部联络（Palatini / Einstein–Cartan / 手算核对）。输出末尾的
`R = <值>（真空解）` 只是信息行，不参与 PASS/FAIL。

### 3+1 分解、能量条件、结构常数（P2，2026-11-09）

这三项加上顶层的 `variation`、`gauge`，是把书里「几何 → 物理」那一段打通的最小工具集。

**`tensor adm`：ADM 3+1 分解与约束**。约定**第 0 个坐标是时间**：

```
g_tt = −N² + β_iβ^i,   g_ti = β_i,   g_ij = γ_ij
K_ij = (1/2N)(∂_t γ_ij − D_iβ_j − D_jβ_i),   D_iβ_j = ∂_iβ_j − Γ⁽³⁾k_ij β_k
H    = ³R + K² − K_ij K^ij          （真空约束应 = 0）
M_i  = D_j(K^j_i − δ^j_i K)         （真空约束应 = 0）
```

```bash
G='-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2'
mathkit.py tensor adm --diag "$G" "t,r,theta,phi"
mathkit.py tensor adm --diag "-1,a(t)^2/(1-k*r^2),a(t)^2*r^2,a(t)^2*r^2*sin(theta)^2" "t,r,theta,phi"
```

两个实测判据（都对上了已知答案）：

| 度规 | `³R` | `K` | `H` |
|---|---|---|---|
| Schwarzschild | **0** | 0 | 0 |
| FRW（`k` 任意） | `6k/a²` | `3ȧ/a` | **`6(k+ȧ²)/a²`** |

FRW 那一行就是 Friedmann 方程第一式：`H_constraint = 16πρ`，即 `6(k+ȧ²)/a² = 16πρ`。
**能从约束还原出 Friedmann 方程，是这套 3+1 分解正确的直接证据。**

实现上有一个必须踩对的点：三维 Christoffel 要用 **3×3 的 `γ_ij` 单独求逆**，
不能拿四维 `g^{ij}` 空间块替代——两者差 β 的二次项。

**`tensor energy`：四条能量条件（三值输出）**

| 条件 | 定义（书附录 D） | Type I 下的判据 |
|---|---|---|
| `NEC` | `T_ab k^a k^b ≥ 0`，∀ 类光 k | `ρ + p_i ≥ 0` |
| `WEC` | `T_ab u^a u^b ≥ 0`，∀ 类时 u | `ρ ≥ 0` 且 `ρ + p_i ≥ 0` |
| `SEC` | `T_ab Z^a Z^b ≥ −T/2`，∀ 单位类时 Z | `ρ + Σp_i ≥ 0` 且 `ρ + p_i ≥ 0` |
| `DEC` | `W^a = −T^a_b Z^b` 为未来指向因果矢量 | `ρ ≥ 0` 且 `|p_i| ≤ ρ` |

```bash
mathkit.py tensor energy "[[rho,0,0,0],[0,p,0,0],[0,0,p,0],[0,0,0,p]]" \
    --diag "-1,1,1,1" "t,x,y,z" --assume "rho:positive,p:positive"
```

做法是 `T^a_b = g^{aσ}T_σb` 的主值分解，先判类型再套公式。三条纪律：

1. **每条判据只给 `PASS` / `FAIL` / `UNKNOWN` 三值**，用 `sp.ask` 判；
   判不出来就是 `UNKNOWN` 并打印待定表达式，**绝不把「未知」当「否」**——那是本项目历史上的假 PASS 来源。
2. 不是 Type I（特征值非实、或特征向量不完备）时四条直接 `UNKNOWN` 并说明原因，**不硬套公式**。
3. 因此 `--assume` 很关键：理想流体只给 `rho>0,p>0` 时，`DEC` 的 `ρ−p ≥ 0` 判不出来 → `UNKNOWN`。
   这是**正确行为**（ρ=1、p=2 就是反例），不是缺陷。要它判 PASS 得加上 `rho-p:nonnegative`。

实测：真空能 `T = diag(ρ,−ρ,−ρ,−ρ)`（即 `p=−ρ`）→ `NEC` PASS（取等号）、`WEC` PASS、
**`SEC` FAIL（`−2ρ < 0`）**、`DEC` PASS。这是「宇宙学常数违反强能量条件」的经典结论。

**`tensor structure`：李代数结构常数**（书附录 G.6）

```bash
# S² 上 SO(3) 的三个 Killing 场（书 §G.7 例 1 原式）
mathkit.py tensor structure --diag "1,sin(theta)^2" "theta,phi" \
    --fields "[[sin(phi),cot(theta)*cos(phi)],[-cos(phi),cot(theta)*sin(phi)],[0,-1]]"
```

输出 `C^k_ij`（约定 `[e_i,e_j] = Σ_k C^k_ij e_k`）并**逐项**核反对称与 Jacobi。
上例给出 `C³₁₂ = 1`、`C¹₂₃ = 1`、`C²₃₁ = 1`，与书 eq. G-7-6 逐项一致。
基不独立时会**报错并给出线性关系**（如 `e_1 + e_2 − e_3 = 0`），拒绝输出不唯一的常数表。

`--fields` 里每个基矢给 `n` 个**上指标**分量；也可以直接把 `tensor killing` 的解喂进来
（Minkowski 的 10 个基给出 24 个非零常数 = 6 个旋转/boost × 4 个平移）。

### 约定

```
Γ^λ_μν  = ½ g^{λσ}(∂_μ g_νσ + ∂_ν g_μσ − ∂_σ g_μν)
Γ_λμν   = ½(∂_μ g_νλ + ∂_ν g_μλ − ∂_λ g_μν)
R^ρ_σμν = ∂_μ Γ^ρ_νσ − ∂_ν Γ^ρ_μσ + Γ^ρ_μλΓ^λ_νσ − Γ^ρ_νλΓ^λ_μσ
R_σν    = R^ρ_σρν,   R = g^{σν}R_σν,   G_μν = R_μν − ½R g_μν
C^ρ_σμν = R^ρ_σμν − (δ^ρ_μR_νσ − δ^ρ_νR_μσ + g_νσR^ρ_μ − g_μσR^ρ_ν)/(n−2)
                  + R(δ^ρ_μg_νσ − δ^ρ_νg_μσ)/((n−1)(n−2))
```

**号差**：指标升降只按矩阵行列取 `g` 与 `g^{-1}` 的元素，不预设号差——你给什么度规就算什么度规。
整体换号差 `g → −g`（`−+++` ↔ `+−−−`）**不是**让所有曲率量一起翻号。以 dS 静态度规
`diag(−(1−r²/L²), 1/(1−r²/L²), r², r²sin²θ)` 与其负定版本逐项实测：

| 量 | g（−+++） | −g（+−−−） | 关系 |
|---|---|---|---|
| `Γ^λ_μν`（`christoffel`） | 13 个非零分量 | 完全相同 | **不变** |
| `Γ_λμν`（`christoffel --first`） | 13 个非零分量 | 每个分量取反 | **翻号** |
| `R^ρ_σμν`（`riemann`） | 24 个非零分量 | 完全相同 | **不变** |
| `R_ρσμν`（`riemann --lower`） | 24 个非零分量 | 每个分量取反 | **翻号** |
| `R_μν`（`ricci`） | `R_00=3(r²−L²)/L⁴`、`R_11=−3/(r²−L²)`、`R_22=3r²/L²`、`R_33=3r²sin²θ/L²` | 完全相同 | **不变** |
| `R`（`scalar`） | `12/L²` | `−12/L²` | **翻号** |
| `G_μν`（`einstein`） | 4 个非零分量 | 分量完全相同 | **不变**（额外打印的 `R = …` 行会翻号） |
| `K`（`kretschmann`） | `24/L⁴` | `24/L⁴` | **不变** |
| `C^ρ_σμν`（`weyl`） | dS 全零（0/256） | 全零 | **不变**（dS 共形平直，退化；Schwarzschild 的 24 个非零分量逐字符相同） |

判据只有一条：**数这个量里显式出现了几个度规因子**。`Γ^λ_μν = ½g^{λσ}(∂g+∂g−∂g)` 里
`g^{λσ}` 与 `∂g` 各翻一次相消；`R^ρ_σμν` 只含 `Γ` 与 `∂Γ`；`R_μν` 是其缩并；`R_ρσμν` 多一个 `g`；
`R = g^{μν}R_μν` 多一个逆度规；`G_μν = R_μν − ½Rg_μν` 两项各翻偶数次；`K` 有 4 个度规因子；
`C` 的度规因子成对。因此 `R_μν`、`G_μν`、`R^ρ_σμν`、`K`、`C` 可跨号差直接对表，**`R` 不行**：
报 `R` 必须带号差，把 `+−−−` 文献的 `R` 搬到 `−+++` 要整体乘 `−1`（dS 的 `R = 4Λ` 在
`+−−−` 下应写成 `R = −4Λ`）。

**与书的对应**：梁灿彬《微分几何入门与广义相对论》p441 用 `−+++`（书中称"号差 `+2`"，
p56 注 3 即 `(−1,1,1,1)`），并声明黎曼/里奇惯例与 Wald(1984) 一致；p93 定义
`(∇_a∇_b − ∇_b∇_a)ω_c = R_{abc}^d ω_d`，p95 取 `R_ac = R_{abc}^b`——上指标与第二个下指标缩并，
在 mathkit 的打印顺序里就是 `R_σν = R^ρ_σρν`（第 1、3 位置缩并），**不是** `R^ρ_σνρ`
（上指标与第三个下指标，等于 `−R_σν`）。书写顺序上，书把上指标写在最末 `R_{abc}^d`，
mathkit 打印在最前 `R^ρ_σμν`，这是同一张量的指标排列差异；逐分量对表按指标语义对应，
不要按位置硬套。（OCR 原文，可能与扫描页有出入。）

### 内置对账

| 检查 | 何时跑 | 不做会怎样 |
|---|---|---|
| `R_μν = R_νμ` | 每次 `ricci` | 指标写错时通常破坏对称性 |
| `G^μ_μ = −R(n−2)/2` | 每次 `scalar` | 这是 Einstein 张量迹的恒等式，能抓"R 算错但看起来像个数" |
| `C^ρ_σρν = 0` | 每次 `weyl` | Weyl 无迹是定义级性质，前系数写错立马暴露 |
| 真空解提示 | `ricci` 全零时 | 提醒"真空 ≠ 平直"，别把 R_μν=0 当成 Riemann=0 |

### 化简：为什么默认要化简、又为什么快

GR 里大量分量本该是 0，但 SymPy 的通用化简器对这类分式/三角混合式子很吃力：

| 方法 | Schwarzschild 的 Ricci 残项 | `sin(2θ)/(2tanθ) − cos(2θ)` |
|---|---|---|
| `simplify` | 113 ms → 0 | 990 ms → **原样返回** |
| `trigsimp` | 不动 | 154 ms → **原样返回** |
| `cancel` | **9 ms → 0** | 变形但不化简 |
| `trigsimp ∘ rewrite(sin)` | — | **183 ms → sin²θ** |

所以按 `cancel → trigsimp → trigsimp∘rewrite(sin)` 顺序试，取 `count_ops` 最小者，
任一步得到精确 0 就立即返回。

### 实测（全部有解析解，已写进 selfcheck）

| 度规 | 检查 | 理论值 | 实测 |
|---|---|---|---|
| `diag(1, sin²θ)` = 单位 S² | `R` | 2 | ✅ 2 |
| 同上 | `R^θ_φθφ` | sin²θ | ✅ sin²θ |
| 同上 | `K` | 4（=R²） | ✅ 4 |
| `diag(1, sin²χ, sin²χsin²θ)` = 单位 S³ | `R` | 6 | ✅ 6 |
| 同上 | `Weyl` | 0（3 维恒零） | ✅ 全零 + 无迹 PASS |
| `diag(1, r², r²sin²θ)` = **R³ 球坐标** | `R` | **0（平坦）** | ✅ 0 |
| Schwarzschild | `R_μν` | 0（真空） | ✅ 全零 |
| Schwarzschild | `G_μν`、`R` | 0 | ✅ 全零 |
| Schwarzschild | `K` | 48M²/r⁶ | ✅ 48M²/r⁶ |
| Schwarzschild | `Weyl` | ≠0（Petrov D） | ✅ 24 分量，无迹 PASS |
| `diag(1, r²)` 极坐标 | 测地线 | `d²r/dλ² = r v_φ²` | ✅ |
| 任意度规 | `∇_α g_μν`（metric-compat） | 0（定义级恒等式） | ✅ 全零 + PASS |
| `diag(1, r²)` | `∇_μV^μ`，V=(r,0) | 2 | ✅ 2 |
| `diag(1, sin²θ)` | `∇_φV^φ`，V=(1,0) | cotθ | ✅ 1/tanθ |
| 同上 | 同一分量改声明为全下指标 | 结果必须变 | ✅ r ≠ 1/r |

### 三个容易踩的坑（都亲自踩过）

1. **`diag(1, r², r²sin²θ)` 不是 3D 球面**，是 **R³ 的球坐标**（平坦，`R=0`）。
   真 3D 球面要用 `diag(1, sin²χ, sin²χsin²θ)`。我第一次就拿前者当球面，差点误判实现有 bug。
2. **`Kretschmann` 必须升满四个指标**。只写 `Σ R_ρσμν·(g^{-1}Rg^{-1})_{ρσ}` 得到的是
   `R_ρσμνR^ρσ_μν`（后两指标没升），不是标量 —— Schwarzschild 下会吐出含 `sin²θ` 的怪式子
   而不是 `48M²/r⁶`。
3. **`R_μν = 0` 不等于平直**。Schwarzschild 是真空解但 `K = 48M²/r⁶ ≠ 0`。
   判平直要 `Riemann = 0`（或 `K = 0` 且 `Riemann = 0`）。

### 边界

1. `weyl` 在 `n=2` 直接报错（公式分母 `n−2=0`）；
2. 只给**坐标基分量**，不做正交标架（tetrad）与抽象指标；NP 形式（`tensor np`）仅覆盖 `Ψ₀..Ψ₄` 与最简 Petrov 判型（O / D），其余型别需人工判型；
3. 协变导数有了，但**仍没有**：测地偏离、Einstein 方程反解、Killing 的完整代数（求解受拟设字典限制）；
4. `covdiff` 的复杂度随阶数爆炸：4D 的 (1,1) 张量是 64 个分量尚可，但拿它去算 `∇Riemann`
   就是 1024 项、每项还要化简，实际不可用 —— 这类需求请换 xAct；
5. 4D Riemann 有 256 个分量，Schwarzschild 全套约 3 秒；6 维以上建议 `--no-simplify`。
6. **`tensor` 不继承 `--physics` 保护**：RN/KN 度规里的 `Q` 会触发
   `TypeError: 'AssumptionKeys' and 'Integer'`（2026-11-09 实测）。`vec/phasor/dim`
   内部自带物理符号保护，`tensor` 没有，必须显式 `--physics`；建议后续内置化。
7. **一般非对角 4D 全曲率性能不可用**：Eddington-Finkelstein 坐标（仅一个非对角元）的
   Kretschmann 6 秒仍给 `48M²/r⁶`（坐标不变性成立），但 Kerr–Boyer–Lindquist
   全量 `scalar` 300 秒超时，`--no-simplify` 同样超时。现阶段 Kerr 只做 `metric`
   与视界代数，别跑全曲率。
8. **全局解析层（2026-11-09 全书素材实测）**：委托层 `solve "r^2-2*M*r+a^2+Q^2" r`
   仍会被 `Q` 劫持（`AssumptionKeys ** Integer`）——`--sym "Q:real,…"` 可绕过，
   `--physics` 放在 `solve` 前反而报 `用法: solve EQS VARS`。物理符号保护必须落在
   **全局解析层**并覆盖 DELEGATE，别只改 `tensor` 路由。
   `dsolve` 的三种写法现已等价：`Eq(lhs, rhs)`、`lhs=rhs`（`==` 同义）、裸表达式（缺省 `=0`）。
   根因备忘：`cmd_dsolve` 曾无条件 `sp.Eq(eq_expr, 0)`，把 `Eq(...)` 解析出的 `Equality`
   二次包裹成 `Eq(Equality, 0)`，SymPy 折叠为 `False` 并抛 `AssertionError`；`ode-series`
   共用 `_parse_ode`，曾报 `'Equality' object has no attribute 'coeff'`。现已在 `_parse_ode`
   统一把 `Equality` 还原为 `lhs − rhs`，两处一并修好。
9. **`ode-series` 的点型判定（已知边界，措辞已降级）**：判常点的判据是「`p`、`q` 在 0 处的
   **极限有限**」，因此输出写的是「在 0 有有限极限」而**不是**「在 0 解析」——
   「极限有限」推不出「解析」，实测 `q=-√t`（支点）、`q=-|t|`（不可导）、`q=-t²log t`（极点）
   都会被判成常点。这种越界只影响标签不影响结果：常点法失效时会如实报
   「残差不是 z 的多项式」并自动兜底到 Frobenius，**不产伪解**。
   判定实现是「只有 `is_finite is False` 才算非常点」（`None` = 判不了，不能当非常点，
   否则 `f''+w²f=0` 会被误判成正则奇点，吐出含 `1/w^10` 的伪解还给出假的「回代 PASS」），
   并额外排除 `AccumBounds`（`sin(1/t)` 这种振荡使 `is_finite` 返回 `True`），
   否则振荡项会被吞进常点分支。
   **仍存的弱点**：判「正则奇点」用的还是弱判据 `zp=z·p`、`zq=z²·q` 的极限有限，
   所以 `f''+sin(1/t)f'+f=0` 这类振荡型奇异点会被标成「正则奇点」（`zq` 的极限是 0）。
   此时 Frobenius 的幂次收集会失败、不产出解，**不会给出错答案，只是措辞不准**。
   真做解析性判据要分别处理支割/不可导/极点/本性奇点，成本远高于收益，故不做。
   另外：方程含与展开点无关的参数（如 `w`）时，输出会提示「仍有未定系数 {w}，建议增大 n」——
   那是参数不是待定级数系数，属措辞噪声，忽略即可。
10. **P2 五项的已知边界（2026-11-09 实测，别把「跑完了」当「算对了」）**：

    | 能力 | 边界 |
    |---|---|
    | `tensor adm` | 只做 4 维、第 0 坐标为时间。输出里的 `自检 … → PASS` **只是代数自检**（反解 g、γ⁻¹γ=1、K 对称），**不代表物理正确**；物理正确性靠 FRW 还原 Friedmann 方程这类与已知答案的比对。Kerr–BL 下 `N`、`β^φ`、`K_ij` 能算（`K=0`，即 BL 切片是最大切片），但 `³R`/`H`/`M_i` 的 `sp.cancel` **超过 240 s 未返回**，属已知缺口，别等。`--no-simplify` 可让三维联络从 90 s 降到 0.4 s。 |
    | `tensor energy` | 只对 **Type I** 能动张量套 `ρ,p_i` 公式；特征值非实、或特征向量不完备（Type II/III/IV，如零尘埃 `k⊗k`）时四条一律 `UNKNOWN` 并说明原因。`--assume` 必须显式给足符号条件：`rho>0,p>0` **推不出** `DEC` 所需的 `ρ ≥ |p|`（反例 ρ=1,p=2），此时 `UNKNOWN` 是正确结果而非缺陷。 |
    | `tensor structure` | 只支持**常数**结构常数（这是定义）。基独立性判的是「常数域秩」而非逐点秩——`m>n` 时（SO(3) on S²、Poincaré on Minkowski）逐点必然相关，按逐点秩判会把合法基全误杀。若 `[e_i,e_j]` 的展开系数本身是函数（非坐标基），程序会在回代处拒绝，不硬凑常数表。 |
    | `gauge` | 只给**下指标** `F_μν`；升指标 `F^{μν}` 未实现（需自行用 g^{μα}g^{νβ} 收缩）。非阿贝尔的有限规范变换 `F→UFU⁻¹` 未做，`gauge inv` 在非阿贝尔下明确返回「不适用」而不是假装通过。阿贝尔 `D_μ` 固定单位电荷、无 `i` 因子。 |
    | `variation` | 导数必须写 `Derivative(q(t),t)`；只给一阶导数的拉氏量（即标准 EL 形式），高阶导数拉氏量未做 Ostrogradsky 推广。 |

11. **P1 三项的已知边界（2026-11-09 实测）**：

    | 能力 | 边界 |
    |---|---|
    | `--sparse` | 只对 `tensor scalar` 开放；`ricci`/`einstein` 等要输出全部分量，没有「只化一个标量」的捷径。Groebner 的系数域必须**显式**指定为 `ZZ[其余符号]`，否则会抛 `CoercionFailed`；此时输出标注「不可信」，不会假装归零。 |
    | `forms` | 只做**坐标基**的 Cartan（`ω^μ_ν=Γ^μ_{νλ}dx^λ`）；书 §5.7 的刚性/正交归一标架法（`ω_μν=−ω_νμ`、式 5-7-19 `Λ_μνρ`）**未实现**。Hodge 在弯曲度规上 `V=√|det g|` 保留 `Abs/sqrt`，未做 `⋆⋆` 复核。n=2 时 Bianchi 的 3-形式全零、平凡成立，**输出会明确标注「不具检验力」**。 |
    | `tensor np` | 自动类光标架只对对角度规有效。Kerr 的 `Ψ₂` 只有 3 点数值验证（符号化简 >120 s 未收敛）；Petrov 只判 O / D 两型。 |

> 以梁灿彬《微分几何入门与广义相对论》（1221 页 / 353 书签）为回归语料的
> 27 项实测、号差对账与 P0/P1/P2 改进清单，见 `references/gr_diffgeom_testbed.md`。

## SymEngine 怎么用：只有一种情况真的更快

实测（i5-13500H，SymPy 1.14 / SymEngine 0.15）：

| 路径 | `expand((1+x)^2000)` 耗时 |
|---|---:|
| 纯 SymPy | ~1.0 s |
| SymEngine 内部展开 | **2.4 ms** |
| SymEngine 展开后再 `sympify` 回 SymPy | **153 s**（对 2001 项做 O(n²) 展平） |

所以 **不要**把 SymPy 表达式送进 SymEngine 再转回来——转换开销吃掉全部收益，还会爆炸。
正确用法是 `se` 子命令：字符串进、字符串出，全程留在 SymEngine。

```bash
mathkit.py se expand "(x+1)^2000"      # 2 ms 级，输出字符串
mathkit.py se diff "sin(x)*exp(x)" x 2
mathkit.py se subs "x^2+y" "x=2,y=3"
mathkit.py se series "sin(x)" x 10
mathkit.py se eval "exp(-x^2)" "x=0.5"
```

`--engine symengine expand EXPR` 等价于 `se expand EXPR`（方便记忆）。其余命令一律 SymPy：
SymEngine 没有假设系统（`Symbol(..., positive=True)` 的 `is_positive` 返回 `None`），
也没有 `integrate/factor/solve`。

## 变分原理：`variation`

从拉氏量得 Euler–Lagrange 方程。单自变量是有限自由度，多自变量是场论（书 §15.1 / §15.4）。

```bash
# 简谐振子：L = q̇²/2 − q²/2  →  q̈ + q = 0
mathkit.py variation "Derivative(q(t),t)^2/2 - q(t)^2/2" "q(t)" "t"

# 场论：Klein–Gordon
mathkit.py variation "Derivative(phi(t,x,y,z),t)^2/2 - Derivative(phi(t,x,y,z),x)^2/2 - Derivative(phi(t,x,y,z),y)^2/2 - Derivative(phi(t,x,y,z),z)^2/2 - m^2*phi(t,x,y,z)^2/2" "phi(t,x,y,z)" "t,x,y,z"
```

输出形如：

```
拉氏量: $...$
变分对象: q(t)    自变量: t
模式: 有限自由度（1 个自变量）
  [q(t)]  -q(t) - Derivative(q(t), (t, 2))  = 0
        对账 ∂L/∂φ − ∂_μ∂L/∂(∂_μφ) 独立重算 → PASS
        常微分方程阶数: 2
共 1 个 Euler–Lagrange 方程；对账 全部一致 → PASS
```

三点要注意：

- 导数**必须**写成 `Derivative(q(t),t)`，不能写 `q'`。
- 主路径用 SymPy 的 `euler_equations`，同时用**手写公式** `∂L/∂φ − ∂_μ(∂L/∂(∂_μφ))` 独立再算一遍做对账
  —— 两条路径必须给出同一个左端，否则报 FAIL。这是防「某个 SymPy 版本悄悄改了 `Derivative` 的行为」。
- 拉氏量不依赖该场时报错（不会吐一个 `0 = 0`）。

## 规范场强：`gauge`

```bash
# 阿贝尔（电磁场）：F_μν = ∂_μA_ν − ∂_νA_μ
mathkit.py gauge field "[-q/sqrt(x^2+y^2+z^2),0,0,0]" "t,x,y,z"
#   → F_01 = -q*x/(x^2+y^2+z^2)^(3/2)，F_02、F_03 同理，F_ij = 0（库仑场）

mathkit.py gauge field "[0,-B*y/2,B*x/2,0]" "t,x,y,z"
#   → F_12 = B（均匀磁场）

# 规范不变性：A → A + ∂Λ 后重算 F，逐分量差分必须全为 0
mathkit.py gauge inv "[-q/sqrt(x^2+y^2+z^2),0,0,0]" "t,x,y,z"

# 协变导数 D_μ
mathkit.py gauge covd "[-q/sqrt(x^2+y^2+z^2),0,0,0]" "t,x,y,z" "phi"
```

`A` 的形状：**阿贝尔给扁平列表** `[A_0,A_1,A_2,A_3]`；
**非阿贝尔给嵌套列表，外层是群指标** `[[A^1_0,..],[A^2_0,..]]`（下标从 1 起）。

非阿贝尔（Yang–Mills）要加 `--structure`：

```bash
# F^a_μν = ∂_μA^a_ν − ∂_νA^a_μ + f^a_bc A^b_μ A^c_ν（书附录 I §I.8）
mathkit.py gauge field "[[a,0,0,0],[0,b,0,0],[0,0,0,0]]" "t,x,y,z" \
    --structure "1,2,3:1;2,3,1:1;3,1,2:1"
#   → F^3_01 = a*b，其余为 0
```

`A` 的第 `a` 个元素是 `A^a_μ` 的四个分量（即 `[[A^1_0,A^1_1,..],[A^2_0,..]]`），下标从 1 开始。

| 子命令 | 检查项 |
|---|---|
| `field` | 反对称 `F_μν+F_νμ=0`；Bianchi `∂_[λF_μν]=0`（非阿贝尔为 `D_[λF^a_μν]=0`） |
| `inv` | `A→A+∂Λ` 下 `F` 逐分量不变；非阿贝尔返回 `None` 并说明（`F→UFU⁻¹` 未实现，不假装通过） |
| `covd` | 阿贝尔 `D_μφ=∂_μφ+A_μφ`；非阿贝尔伴随表示 `(D_μφ)^a=∂_μφ^a+f^a_bc A^b_μφ^c` |

**未实现**：升指标 `F^{μν}`（本实现不引入度规，需要时自己用 `g^{μα}g^{νβ}` 收缩）；
非阿贝尔有限规范变换 `F→UFU⁻¹` 的验证。

## 快路径：`tensor scalar --sparse`

老路径在 **Kerr BL 全量 `scalar` 上 300 s 超时**，瓶颈不在联络（`g.inv()` 3.8 s、
Christoffel 不化简 0.2 s）而在 `_gr_simp` 逐分量化简 Ricci。硬指标是「Kerr `R=0` 在 60 s 内」。

```bash
G='[[-(1-2*M*r/(r^2+a^2*cos(theta)^2)),0,0,-2*M*a*r*sin(theta)^2/(r^2+a^2*cos(theta)^2)],
    [0,(r^2+a^2*cos(theta)^2)/(r^2-2*M*r+a^2),0,0],
    [0,0,r^2+a^2*cos(theta)^2,0],
    [-2*M*a*r*sin(theta)^2/(r^2+a^2*cos(theta)^2),0,0,
     (r^2+a^2+2*M*a^2*r*sin(theta)^2/(r^2+a^2*cos(theta)^2))*sin(theta)^2]]'
mathkit.py tensor scalar --sparse "$G" "t,r,theta,phi"
# → R = 0；判据：分子 ∈ ⟨s²+c²−1⟩，严格符号证明 R≡0；端到端 8.7–48.3 s（随负载）
```

五步（缺一不可，实测每一步的耗时都量过）：

| 步 | 做法 | 为什么 |
|---|---|---|
| ① | `Γ` 用 `simp=False` | 逐分量化简在这一步就开始爆炸 |
| ② | **直算 Ricci**，不造 4 阶 Riemann | `scalar` 只要 16 个 Ricci 分量，不需要 256 个 `R^ρ_σμν` |
| ③ | 16 项各自 `cancel/together` 再求和 | 整体 `together` 会造出巨大的公分母 |
| ④ | 把 `sin x`、`cos x` 提成独立符号 `s,c` | 把三角恒等式变成代数关系 |
| ⑤ | 分子对 `⟨s²+c²−1⟩` 做 **Groebner 约化** | 余式为 0 ⇒ **严格符号证明**，不是数值抽检 |

实测对比（同一台机器）：老路径 300 s 超时；`--sparse` 端到端 **8.7–48.3 s**（空载/有负载，
内部计算 5.2–34.2 s，均低于 60 s 硬指标）；纯 `simplify` 73 s 才归零；
`cse` 提公共子式虽把 ops 压到 995，但引入的符号彼此有代数关系，`cancel` 当独立变量时归不到 0 —— **不能用**；
显式 gens 的 `cancel` 反而被 220 s 超时砍掉。最终是「逐项 cancel + s/c 提符号 + Groebner」这条路赢。

> ⚠️ `--sparse` **只支持 `scalar`**，其它 op 会明确报错而不是静默忽略。
> 若 Groebner 因系数域问题失败，输出会标注「结果不可信」并给出未化简形式，**不会假装算出了 0**。
> 非真空度规也走同一条路（dS 给 `12/L²`、S² 给 `2`），不是只针对 Kerr 的特判。

## 微分形式：`forms`（书 §5.7）

```bash
mathkit.py forms wedge "0:a;1:b" "0:c;1:d" --degree 1,1 "x,y"   # → (a*d−b*c) dx∧dy
mathkit.py forms d "0:x^2;1:x*y" --degree 1 "x,y"                 # 附 d∘d=0 对账
mathkit.py forms hodge --form "0,1:t*x" --degree 2 --diag "-1,1,1,1" "t,x,y,z"
mathkit.py forms cartan --diag "1,sin(theta)^2" "theta,phi"
mathkit.py forms bianchi --diag "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2" "t,r,theta,phi"
```

形式写成 `"指标:表达式"`，分号分隔，指标**严格递增、从 0 起**，0-形式写 `"():f"`。

- **Cartan 对账**（`cartan`）是本项的核心：`Ω^μ_ν = dω^μ_ν + ω^μ_λ ∧ ω^λ_ν`（书定理 5-7-2），
  与 `tensor riemann` 的 `R^μ_{νρσ}` 逐分量比。S² **4/4**、Schwarzschild **96/96** 全等。
  两条是独立代码路径（形式链 `dω+ω∧ω` vs 张量公式 `∂Γ+ΓΓ`），楔积或外微分符号错了立刻对不上。
  **½ 因子**：书式 `Ω=½R_{ρσ}dx^ρ∧dx^σ` 是全有序对求和；在严格递增元组表示里
  `(ρ<σ)` 分量恰好就是 `R^μ_{νρσ}`，没有额外 ½。
- `bianchi` 做的是**矩阵形式**第二 Bianchi `DΩ=dΩ+ω∧Ω−Ω∧ω`（不是偷懒的偏导版），
  Schwarzschild 上 64/64 项为零，其中 8 项含非零输入（非平凡相消）。
- `wedge` 的组合系数：`1/(p!q!)Σ_σ` 在严格递增表示下等价于对 `(J,K)` 拆分求和带符号，**不另乘因子**。
- Hodge：`⋆⋆A = (−1)^{p(n−p)+s}A`，`s` 是负特征值个数；定向取 `vol=√|det g| dx⁰∧…∧dx^{n−1}`。
  平坦度规上 p=1,2,3 逐分量验过；**弯曲度规**因坐标符号无 `positive` 假设，
  `√|sin²θ|` 化不掉，只保留符号形式，未在弯曲度规做 `⋆⋆` 数值复核。

## Newman–Penrose：`tensor np`（书 §8.7）

```bash
mathkit.py tensor np --diag "-(1-2*M/r),1/(1-2*M/r),r^2,r^2*sin(theta)^2" "t,r,theta,phi"
# → Ψ0=Ψ1=Ψ3=Ψ4=0, Ψ2 = −M/r³, Petrov 型 D
mathkit.py tensor np --diag "-1,1,1,1" "t,x,y,z"                 # → 型 O（共形平直）
```

采用**书式 (8-7-10) 原样**：`Ψ₀=C₄₁₄₁, Ψ₁=C₄₃₄₁, Ψ₂=½(C₄₃₄₃−C₄₃₁₂), Ψ₃=C₃₄₃₂, Ψ₄=C₃₂₃₂`，
编号 `1=m, 2=m̄, 3=l, 4=n`。这个约定直接给出 `−M/r³`，**无需整体符号翻转**
（若误用标准 NP 的前导负号定义 `Ψ₂=−C_{lm m̄ n}`，才会得到 `+M/r³`）。

- 自动类光标架只对**对角度规**有效；非对角度规用 `--tetrad "l;n;m;mb"` 显式给 4 个上指标矢量。
  标架会逐项验 `l·n=−1`、`m·m̄=+1`、其余内积为 0，不满足直接报错。
- Weyl 张量与 `mathkit._gr_weyl` 降指标逐 256 分量交叉验证过；`g^{ac}C_abcd=0` 的 16 个分量**真算**。
- **Petrov 只做最简判据**：五个 Ψ 全零 → O、仅 Ψ₂ 非零 → D，其余输出「需人工判型」，
  没有伪装成完整分类器。Kerr 的 `Ψ₂=−M/(r−i a cosθ)³` 只做了 **3 点数值验证**
  （通用符号化简 >120 s 未收敛），不是符号证明。

## 三条硬规则

1. **结果里残留 `Integral`/`Sum`/`Integrate` 就是没算完**——不要当答案用（尤其 ginac 的 `integrate`，见
   `references/symengine_notes.md`）。
2. **假设决定答案**：不给 `positive=True`，`sqrt(x**2)` 不会化简；分支切割错误九成源于缺假设。用 `--sym`。
3. **静默错误要用数值兜底**：`limit`/`integrate`/`residue` 都出现过返回 0 或错值；委托命令自带对账，
   自己写的推导用 `check "LHS==RHS"` 或 `evalf` 复核。

## 两层结构：router + 内置加固层

`mathkit.py` 一个文件里有两层：

| 层 | 命令数 | 说明 |
|---|---:|---|
| router / 原生 handler | 68 | 命令表 `TABLE`，按域拆入 `scripts/mathkit_pkg/` |
| 内置加固层（原 math_tool） | 34 | 命令集 `DELEGATE`，带数值对账 |

加固层覆盖：`integrate subs-integrate limit series summation product residue residues dsolve
ode-series multi-integrate converge fourier orthdiag dist expect var mgf mle ci check evalf latex
nsimplify gammasimp combsimp hyperexpand matrix matrix-eqsolve numeric-integrate subs coeff solve diff`。

**这两层现在在同一个文件里**，通过 `_delegate()` 在进程内转发，输出格式保持原样。
不再有 `MATH_TOOL_PATH`、不再有 `MATHKIT_NO_CORE`、也不存在"找不到 math_tool.py"这种故障模式。

### 合并时处理掉的一个隐患

原 `math_tool.main()` 里有 `global parse` + 重定义 `parse`，且**从不恢复**。
独立进程跑一条命令无所谓；但合并后，一次 `--float` 委托会把全局 `parse` 永久换成
`rational=False`，之后所有命令的 `1/4` 都会悄悄变成 `0.25`。
现在由 `_mt_main()` 包装：进入时保存 `parse` 与 `E_MAP_ENABLED`，退出时恢复，
副作用被限制在单次调用内（有自检用例守着）。

## 耗时怎么读：慢在启动，不在算法

`--json` 把耗时拆成三段，文本模式也会在末尾打出同样的信息：

| 字段 | 含义 |
|---|---|
| `compute_ms` | 这条命令真正花在计算上的时间（旧字段 `ms` 与它相同，保留兼容） |
| `import_ms` | 解释器加载 SymPy / 内置加固层 / SymEngine 的固定成本，**每次进程启动都要付** |
| `total_ms` | 上两者之和（仍不含 Python 解释器自身启动，约 0.6 s） |

实测 15 条命令（wall 合计 39.2 s）：**`compute` 只占 4.1 s（11%）**，
`import` 稳定在 1.5–1.9 s/次，剩下的 0.6–1.0 s 是解释器启动。

几个具体数字（同机）：

| 命令 | wall | import | compute |
|---|---:|---:|---:|
| `expand x^2` | 2197 ms | 1535 ms | **1 ms** |
| `tensor ricci`（S²） | 2389 ms | 1540 ms | 193 ms |
| `tensor scalar`（S³） | 3002 ms | 1666 ms | 656 ms |
| `tensor weyl`（Schwarzschild） | 4207 ms | 1933 ms | **1232 ms** |
| `contour 1/(1+x²)` | 2586 ms | 1598 ms | 307 ms |

所以「这条命令跑了 2.6 秒」不等于「算法慢」，绝大多数是启动开销。
真要反复算同一个东西，**别在循环里反复起进程** —— 在一次 Python 会话里
`import mathkit` 后直接调 `main()`，能省掉九成时间。

## QFT 统一约定

纯 SymPy 层（`dirac` / `qft master` / `qft pv` / `qft renorm`）与 Wolfram 层（`fc-dirac` / `fc-uv` / `fc-tree` / `fc-1loop` / `fc-diag`）严格共享同一套约定：

- **度规与 Dirac/色代数**：mostly-minus 度规 `(+,-,-,-)`，Denner 1993 / `SM.mod`+`SMQCD.mod` 协变导数 `D_μ = ∂_μ + i e Q_f A_μ + i g_s T^a G_μ^a`，`Tr(γ^5 γ^μ γ^ν γ^ρ γ^σ) = -4 i ε^{μνρσ}`（FeynCalc `$LeviCivitaSign = -1`）。
- **振幅相位统一为 `iM`**：`fc-tree`、`fc-1loop`、`fc-diag` 均显式设 `PreFactor -> 1`，且统一 `UndoChiralSplittings -> True`、`DropSumOver -> True`、`SMP -> True`（树图平方 `|iM|^2 = |M|^2` 不变，可直接用于树图–单圈干涉项）。
- **内线规范与外线极化求和**：
  - 内线规范：`--gauge feynman`（默认，显式 `GaugeRules -> {_FeynArts`FAGaugeXi -> 1}`）或 `--gauge rxi`（保留符号 `GaugeXi[...]` 供规范无关性核验）。
  - 外线极化求和（`fc-tree`）：覆盖**所有入射与出射**矢量玻色子；无质量规范玻色子（`γ, g`）默认 `--pol-sum physical`（非零参考矢量），可选 `--pol-sum covariant`（`-g^{μν}`，外线胶子数 ≥ 2 时附未扣外线鬼场警告）；有质量 `Z / W±` 统一用 `DoPolarizationSums[sq, mom]`。
- **单圈测度与 PV 归一化**：维数正规化 `D = 4 - 2ε`，测度 `μ^{4-D} ∫ d^D q/(2π)^D`，`Δ_ε = 1/ε - γ_E + ln(4π)`。`qft pv` 采用 LoopTools/Denner/MSbar 归一化 `((2πμ)^{4-d}/(iπ²)) ∫ d^d l = (16π²/i) μ^{4-d} ∫ d^d l/(2π)^d`，因此严格有 `qft pv * i/(16π²) == qft master == fc-uv == fc-1loop`（注意裸 FeynCalc/Package-X `A0/B0` 使用不含 `(4π)^ε` 的 `1/(iπ²)` 定义）。

## 自检与排错

```bash
python scripts/selfcheck.py   # 265 条用例，全过才算健康
python scripts/verify_mcp.py  # 常驻混合 MCP Server 协议回归（JSONL + Content-Length）
```

## 统一混合 MCP Server（`mathkit-mcp`）

零第三方依赖的 stdio MCP 服务，常驻 SymPy/SymEngine 消除 ~1.5 s 导入开销，并按需托管 Wolfram 主核与域隔离 subkernel 池（`general` / `hep` / `xact`）：

```bash
python scripts/mathkit_mcp.py --wolfram auto   # 默认：主槽位被占（ExitCode 63）时自动降级为 .wls 发射
python scripts/mathkit_mcp.py --wolfram pool   # 独占托管 Wolfram 主核与 subkernel 池
python scripts/mathkit_mcp.py --wolfram off    # 纯 SymPy/SymEngine 热服务
```

对外暴露 5 个工具：`mathkit_run`、`mathkit_qft`、`mathkit_cross_verify`、`mathkit_wolfram_eval`、`mathkit_status`。

常见报错：
- `ModuleNotFoundError: sympy` → 装依赖：`pip install "sympy==1.14.0"`（SymEngine 可选）。
- 中文乱码 → 终端需 UTF-8；脚本已 `reconfigure(encoding="utf-8")`。
- 结果被截断 → 超过 3000 字符只显示前 3000；用 `--json` 或重定向取全文。

## 参考文件

- `references/sympy_api_map.md` — 能力 → SymPy API → mathkit 命令对照，含官方文档章节定位。
- `references/symengine_notes.md` — SymEngine 能力边界、转换开销实测、与 ginac/Symbolica 的对比结论。
- `references/kdense_gap.md` — 与 K-Dense `sympy` skill 逐条对照的差异清单（补了什么、故意不做什么）。
- `references/gr_diffgeom_testbed.md` — 以《微分几何入门与广义相对论》为语料的 GR/微分几何回归测试集、号差对账、能力缺口与改进清单（脚本 `scripts/gr_testbed.py`）。
- `references/gr_fullbook_coverage.md` — 全书素材覆盖：20 个习题区 / 255 道习题、11 个空白章与附录的最小用例、4 段长推导的可验证锚点，以及全局解析层的新坑（脚本在改进包 `mathkit_fullbook_cases.py`）。
