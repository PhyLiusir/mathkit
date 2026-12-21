# mathkit

[![ci](https://github.com/PhyLiusir/mathkit/actions/workflows/ci.yml/badge.svg)](https://github.com/PhyLiusir/mathkit/actions/workflows/ci.yml)
[![version](https://img.shields.io/github/v/release/PhyLiusir/mathkit?label=version)](https://github.com/PhyLiusir/mathkit/releases)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/PhyLiusir/mathkit/blob/main/.github/workflows/ci.yml)
[![license](https://img.shields.io/github/license/PhyLiusir/mathkit)](LICENSE)

A math **Agent Skill** (SKILL.md + CLI) for exact symbolic computation, built on **SymPy 1.14** and **SymEngine 0.15**.

One entry point for algebra, calculus, equation solving, linear algebra, number theory, statistics, units, physics, logic, LaTeX and code generation — with a self-check suite that actually runs.

```
68 built-in commands · 34 hardened commands (inlined) · 252 self-check cases
```

## Why another SymPy wrapper

- **Executable, not just advice.** Most SymPy "skills" are prompt-engineering documents; the model still has to write code. `mathkit.py` runs the computation and returns a result, LaTeX and timing.
- **Hardened core, inlined.** `integrate / limit / residue / dsolve / multi-integrate / converge`
  cross-check symbolic results against high-precision numerics. That layer used to live in a
  separate `sympy-math` skill; it now ships inside `mathkit.py`, so the repo has **no external
  code dependency** — clone it and every command works.
- **SymEngine where it actually helps.** `se` commands keep everything inside SymEngine and return strings.
  Round-tripping a big result back to SymPy is a trap — see [benchmarks](#benchmarks).
- **Regression-tested.** 252 cases in `scripts/selfcheck.py`, run in CI on Linux / Windows / macOS.
- **Physics-safe symbols.** `--physics` keeps `E`, `Q`, `S` as field / charge / Poynting
  symbols instead of SymPy's Euler number, `AssumptionKeys` and sympify singleton.
  `vec` checks 3D vector identities, `phasor` does complex time averages, `dim` verifies
  dimensional consistency of **physics quantity symbols** (`A` = vector potential, `m` = mass,
  `t` = time — not SI unit names) — added while auditing an electrodynamics formula handbook.

## Install

```bash
git clone https://github.com/PhyLiusir/mathkit.git
cp -r mathkit ~/.workbuddy/skills/      # or ~/.claude/skills/
pip install "sympy==1.14.0" symengine numpy
# or install as a local package (exposes `mathkit` CLI):
pip install -e ".[all]"
```

Optional: `matplotlib` for `plot` only. No other skill or repo is required — the formerly
external `math_tool.py` layer is inlined in `scripts/mathkit.py`.

## Quick start

```bash
MK="python $HOME/.workbuddy/skills/mathkit/scripts/mathkit.py"

$MK expand "(x+1)^6"
$MK integrate "exp(-x^2)" x -oo oo
$MK linalg eigen "[[1,2],[2,1]]"
$MK solveset "sin(x)-1/2" x --domain reals
$MK --sym "x:positive" simplify "sqrt(x^2)"
$MK --json stats pdf normal 0 1 x
```

## Command map

| Area | Commands |
|---|---|
| Algebra | `simplify expand factor apart together cancel trigsimp logcombine powsimp radsimp collect rewrite expand_trig ratsimp sqrtdenest powdenest signsimp separatevars besselsimp` |
| Polynomials | `gcd lcm resultant discriminant groebner roots nroots minpoly degree` |
| Calculus | `diff integrate limit series summation product residue contour laplace ilaplace ftransform` |
| Solving | `solve solveset linsolve nonlinsolve dsolve rsolve diophantine ineq nsolve` |
| Linear algebra | `linalg <det inv rank rref trace transpose nullspace columnspace rowspace charpoly eigen eigenvects jordan qr cholesky svd pinv expm norm cond solve pow diagonalize lstsq hstack vstack conjugate nullity gramschmidt adjugate>` |
| Number theory | `nt <factorint isprime primes totient divisors nextprime primepi crt cf binomial partitions>` |
| Statistics | `stats <pdf cdf quantile sample> <distribution>`, plus `dist expect var mgf mle ci` |
| Geometry / combinatorics | `geo <distance intersection area equation contains centroid>`, `perm <order sign cycles inverse array power group>` |
| Physics / units | `convert`, `wigner`, `cg`, `hydrogen`, `dirac [--dim D]`, `qft <master\|feynman\|pv\|renorm\|rge\|check-process\|fc-dirac\|fc-uv\|fc-tree\|fc-1loop\|fc-diag>`, `vec`, `phasor`, `dim` |
| Variational / gauge | `variation L "q(t)" "t"`, `gauge <field inv covd> A COORDS [--structure ...]` |
| GR tensors | `tensor <metric christoffel riemann ricci scalar einstein kretschmann weyl geodesic covdiff divergence metric-compat lie killing bianchi adm energy structure np>` |
| Differential forms | `forms <wedge d hodge cartan bianchi> ... [--degree p,q] [--form "i,j:expr"] --diag "<g>" "coords"` |
| Fast curvature path | `tensor scalar --sparse "<g>" "coords"` — Kerr `R=0` in 9–48 s with a symbolic Groebner proof |
| Logic / output | `logic <sat simplify dnf cnf>`, `latex`, `codegen`, `to-numpy`, `pretty` |
| Numeric | `neval`, `evalf`, `nsolve` |
| SymEngine fast path | `se <expand diff subs series eval>` |

Global flags: `--json`, `--sym "x:positive"`, `--preserve-e`, `--physics`, `--engine auto|sympy|symengine|wolfram|cross`.

## Design

```
router  →  own handlers (68 commands)
       →  inline math_tool layer (34 commands, output preserved)
       →  se: SymEngine in, string out
       →  wolfram / cross: optional Wolfram Engine 15.0 bridge + dual-engine verdict
```

`mathkit.py` routes input through the inlined `parse`, so `^ → **`, `ln → log`, `arcsin → asin`,
exact rationals and `--sym` assumptions behave identically across both layers.

## Benchmarks

`expand((1+x)^n)` on an i5-13500H (SymPy 1.14 / SymEngine 0.15):

| Path | n = 200 | n = 1000 | n = 2000 |
|---|---:|---:|---:|
| Pure SymPy | 108 ms | 424 ms | 993 ms |
| SymEngine internal | 0.3 ms | 0.9 ms | 2.4 ms |
| SymEngine → `sympify` back | +84 ms | +1805 ms | **+152 s** |

That last column is why `se` returns strings and why mathkit does **not** auto-switch engines:
converting a large SymEngine result back into SymPy triggers an O(n²) flatten.

## Tests

```bash
python scripts/selfcheck.py     # 252 cases; no skips. 两条 `se` 用例需要可选引擎 symengine
python scripts/verify_dirac.py  # 17 cases: 96 4D checks + D->4 + explicit 2D Clifford checks
python scripts/verify_mcp.py    # stdio MCP server regression (JSONL & Content-Length framing)
python scripts/audit_docs.py    # asserts the command / case counts quoted in the docs match the code
```

### Unified Hybrid MCP Server (`mathkit-mcp`)

Zero-dependency stdlib JSON-RPC 2.0 over stdio server keeping SymPy / SymEngine warm in memory (eliminating ~1.5 s import overhead) with an optional managed Wolfram Engine controlling kernel + domain-isolated subkernel pool (`general` / `hep` / `xact`; `hep` stays warm with FeynCalc + FeynArts + Package-X loaded for fast repeated `fc-uv` / `fc-1loop` calls):

```json
{
  "mcpServers": {
    "mathkit": {
      "command": "python",
      "args": ["scripts/mathkit_mcp.py", "--wolfram", "auto"]
    }
  }
}
```

Tools: `mathkit_run`, `mathkit_qft`, `mathkit_cross_verify`, `mathkit_wolfram_eval`, `mathkit_status`.
Use `--wolfram auto` (gracefully falls back to pure-ASCII `.wls` emit if another MCP holds the single Wolfram license slot), `--wolfram pool` (dedicated Wolfram pool), or `--wolfram off` (SymPy/SymEngine only).

Both run in CI on every push, across ubuntu / windows / macos × Python 3.11 / 3.12 / 3.13.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).

---

## 中文速览

`mathkit` 是一个「可执行的数学 Agent Skill」：`SKILL.md` 负责告诉模型何时用、怎么用，
`scripts/mathkit.py` 负责真的算。覆盖代数、微积分、方程、线代、数论、统计、几何、单位、物理、
逻辑、LaTeX 与代码生成；积分/极限/留数/ODE 等走已内置的加固层（带数值对账）；
SymEngine 只走「字符串进、字符串出」的快路径。252 条自检用例，GitHub Actions 三平台跑。

GR 约定：`tensor` 不预设号差，`−+++` 与 `+−−−` 只差 `g → −g`。实测 `Γ^λ_μν`、`R^ρ_σμν`、
`R_μν`、`G_μν`、`K`、`C` 在两种号差下完全相同，只有标量曲率 `R`（以及 `R_ρσμν`、`Γ_λμν`）翻号——
所以 `R` 的正负必须连号差一起报。约定与梁灿彬《微分几何入门与广义相对论》一致（`−+++`，
黎曼/里奇取 Wald(1984)，`R_σν = R^ρ_σρν`）。
