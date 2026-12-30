<div align="center">

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/mathbridge-hero-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/mathbridge-hero-light.svg">
<img src="docs/assets/mathbridge-hero.svg" width="100%" alt="MathBridge: Verified Mathematical Intelligence. Symbolic mathematics in Python, with answers checked independently and doubt stated openly. The drawing shows the straight lines that solve the differential equation y = x·y′ − (y′)², and the parabola they touch, which is also a solution.">
</picture>

**[Quick start](#quick-start)** · **[Verified examples](#verified-examples)** · **[Architecture](#architecture)** · **[Security](#security-status)** · **[Mission May 2027](#mission-may-2027)** · **[Contributing](#contributing)**

Created and led by **Priyansh Tiwari** · developed with **Jaivardhan Singh** · [project leadership](#project-leadership--contributors)

</div>

MathBridge is a mathematics project in Python: an equation solver for algebra, calculus, matrices and differential
equations that explains its method step by step. It uses [SymPy](https://www.sympy.org/) for symbolic computation
and accepts typed commands, with a translator for LaTeX.

Its direction is **verified mathematical intelligence**. A new engine, built next to the application, parses input
without executing it, solves each problem in its own process and checks the answer with a separate exact method. When a check
cannot decide, the result says so. It can also explain a verified answer in steps that are certified one by one. The long-term aim is dependable mathematical reasoning for scientific computing and
engineering mathematics, on any device.

## At a glance

| Part | Status |
| :--- | :--- |
| **Application** | **Working.** A terminal program that solves, explains, checks and plots. |
| **New engine** | **Built, not connected to the application.** Safe parser, isolated solver, exact verification and structured reasoning, callable from Python. |
| **Handwriting** | **Partly built.** Image clean-up and LaTeX translation exist. There is no recognition model. |
| **API, browser and mobile apps** | **Planned.** Nothing is deployed. |

> [!WARNING]
> The application still parses input with SymPy's `parse_expr`, which is not safe for untrusted input. Run it
> locally and do not expose it as a network service. See [Security status](#security-status).

## Quick start

```bash
git clone https://github.com/MathBridgeAI/MathBridgeAI.git
cd MathBridgeAI
python3 -m venv .venv && source .venv/bin/activate    # Windows: see below
pip install -r requirements.txt
python -m mathbridge.main                             # MathBridge > integrate x*cos(x)
```

Type `exit` to leave. These steps were tested in a fresh clone on macOS with Python 3.13.

**The new engine from Python** (macOS and Linux). Save this as `try_engine.py` in the repository root and run
`python try_engine.py`:

```python
import json

from mathbridge.execution.executor import run_job

if __name__ == "__main__":
    result = run_job("solve_text", "integrate x*cos(x) dx")
    print(result.status.value, "|", result.output["answer"])
    print(json.loads(result.output["verification"])["status"])
```

```text
ok | x*sin(x) + cos(x)
verified
```

`run_job` accepts four jobs:

| Job | Input | Result |
| :--- | :--- | :--- |
| `solve_text` | typed mathematics | answer, conditions, domain restrictions and verdict |
| `solve_latex` | LaTeX | the same, and how the LaTeX was read |
| `explain_text` | typed mathematics | the same as `solve_text`, plus [structured reasoning](#structured-reasoning) |
| `explain_latex` | LaTeX | the same as `solve_latex`, plus structured reasoning |

<details>
<summary><b>Windows (PowerShell)</b>, tests and environment variables</summary>

<br>

The Windows commands apply to the application. They were not retested for this version, and the new engine needs
macOS or Linux.

```powershell
git clone https://github.com/MathBridgeAI/MathBridgeAI.git
cd MathBridgeAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m mathbridge.main
```

```bash
python -m pytest tests/test_parser_*.py -q    # parser suites (seconds)
python -m pytest                              # full regression suite (several minutes)
```

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `MATHBRIDGE_GRAPH_DIR` | `graphs/` | Folder for generated PNG plots (`graphs/` is git-ignored) |
| `MATHBRIDGE_AUTO_PLOT` | `1` | Set to `0` for text-only output from `solve_text()`, without integral plots |

To keep generated plots out of the working tree while testing:
`MATHBRIDGE_GRAPH_DIR="$(mktemp -d)" python -m pytest` (macOS / Linux) or
`$env:MATHBRIDGE_GRAPH_DIR = "$env:TEMP\mathbridge-graphs"; python -m pytest` (PowerShell).

</details>

---

## Engineering status

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/engineering-dashboard-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/engineering-dashboard-light.svg">
<img src="docs/assets/engineering-dashboard.svg" width="100%" alt="Engineering status, collected test cases on 31 December 2026. Original baseline: 2,812. Independently reviewed: 8,965, approved with no remaining findings; the inventory consists of 2,812 application, 4,503 safe parser and 1,650 execution, verification and reasoning tests, 6,153 more than the baseline, a growth of 218.8%. Exact checks exist for equations and systems, matrix operations, antiderivatives, definite integrals, limits and ODE solutions, not yet for derivatives. On macOS the application and parser tests passed, and 1,636 execution tests passed with 14 skipped. On hardened Linux ARM64 all 1,650 execution tests passed.">
</picture>

- **Inventory:** 8,965 tests, 6,153 more than the original 2,812 (growth of 218.8%).
- **macOS:** 8,951 passed and 14 were skipped. The skipped ones need Linux.
- **Hardened Linux ARM64:** all 1,650 execution, verification and reasoning tests passed, none skipped. The complete
  repository was not run there.
- **Reviewed:** an independent review by a separate AI model (Gemini) approved the latest engine changes, with no
  remaining findings. The planned [full audit](#mission-may-2027) is still to come.

Test counts describe the size of the regression suite. They are not a measure of mathematical accuracy or code
coverage. No CI pipeline, coverage report or performance benchmark is published yet.

---

## Mathematical capabilities

● supported ◐ partial ○ not yet — not applicable

| Capability | Example input | Application | New engine | Exact check |
| :--- | :--- | :---: | :---: | :---: |
| Equality of two expressions | `3^2 + 4^2 = 5^2` | ● | ● | ● |
| Polynomial equations | `x^2 - 5x + 6 = 0` | ● | ● | ● |
| Linear and nonlinear systems | `xy = 6, x + y = 6` | ● | ● | ● |
| Differentiation, partial derivatives | `diff x^3 * sin(x)` · `partial x^3*y^2 wrt x, y` | ● | ● | ○ |
| Indefinite integrals, single and multiple | `integrate x*cos(x) dx` · `double integrate x*y dx dy` | ● | ● | ● |
| Definite integrals, single and multiple | `integrate sin(x) from 0 to pi` | ● | ◐ <sup>1</sup> | ● |
| Limits | `limit sin(x)/x as x -> 0` | ● | ● | ● |
| Ordinary differential equations | `y'' + y = 0, y(0) = 1, y'(0) = 0` | ● | ◐ <sup>2</sup> | ● |
| Matrices and linear algebra | `det [[1, 2], [3, 4]]` · `eigenvalues [[2, 1], [1, 2]]` | ● | ◐ <sup>3</sup> | ● |
| Taylor and Maclaurin series | `taylor ln(x) around x = 1 order 4` | ● | ○ | ○ |
| 2D and 3D graphs | `plot sin(x), cos(x)` · `plot3d sin(x)*cos(y)` | ● | ○ | — |
| LaTeX input | `\frac{d}{dx} x^{3}` | ◐ <sup>4</sup> | ◐ <sup>5</sup> | — |
| Step-by-step explanations | every solve command | ● | ◐ <sup>6</sup> | ● |

<sup>1</sup> Named bounds (`from x = 0 to 1`) work for multiple integrals, not for single ones.<br>
<sup>2</sup> Single ODEs with initial conditions; not yet ODE systems, `dy/dx(0)` or the form `dy = x dx`.<br>
<sup>3</sup> Not `A^-1` (use `inv`) or implicit products such as `2[[1]]`.<br>
<sup>4</sup> Library function `latex_to_mathbridge`; not a command-line input mode.<br>
<sup>5</sup> Includes `\iint` and repeated `\int`; not yet `\text`, `\pm`, inequalities or `cases`.<br>
<sup>6</sup> With `explain_text` and `explain_latex`, for verified answers; not every method has a derivation yet.

A filled circle under *Exact check* means that a check exists for this kind of answer. It can still be inconclusive
for a particular problem. The application has its own verifier, which is partly numerical.

<details>
<summary><b>Command cheatsheet</b></summary>

- **Equations:** `2x + 4 = 10` · `x^2 + 5x + 6 = 0` · `x^3 + 3x^2 + 5x = 86`
- **Systems:** `xy = 6, x + y = 6` · `2x + y = 10, x - y = 2`
- **Equality checks:** `3^2 + 4^2 = 5^2`
- **Differentiation:** `diff x^3 * sin(x)` · `d/dx (x^2 + 1)^4` · `diff t^2 wrt t`
- **Partial differentiation:** `partial x^2*y + y^3` · `del/del x sin(xy)` · `partial x^3*y^2 wrt x, y`
- **Integration:** `integrate x*cos(x)` · `integrate 2x * cos(x^2) dx` · `integrate sin(x) from 0 to pi`
- **Double integration:** `double integrate x*y` · `integrate x*sin(y) dx dy` · `double integrate 1 from x = 0 to 1, y = 0 to sqrt(1 - x^2)`
- **Triple and multiple integration:** `triple integrate x*y*z` · `triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y` · `quadruple integrate x*y*z*w`
- **Limits and series:** `limit sin(x)/x as x -> 0` · `limit 1/x as x -> 0+` · `taylor sin(x) order 6` · `taylor ln(x) around x = 1 order 4`
- **ODEs:** `y' + 2y = 0, y(0) = 3` · `y'' + y = 0, y(0) = 1, y'(0) = 0` · `dy/dx = 3*x^2`
- **Matrices:** `det [[1, 2], [3, 4]]` · `inv [4, 7; 2, 6]` · `rref [[1, 2, 3], [2, 4, 6]]` · `eigenvalues [[2, 1], [1, 2]]` · `solve [[2, 1], [1, 3]] * x = [[5], [5]]`
- **2D and 3D graphing:** `plot sin(x)` · `plot sin(x), cos(x) from -pi to pi` · `plot3d sin(x)*cos(y) from -pi to pi` · `plot z = x^2 - y^2 from x = -3 to 3, y = -3 to 3`
- **Output:** readable Unicode (`√`, `∛`, `²`, `³`) with decimal approximations (`≈`) for radical and complex roots

</details>

---

## Verified examples

Each row was run through the new engine for this document; the answers are copied from its output, in SymPy notation.
`I` is the imaginary unit and `**` is a power. Integration constants are omitted for antiderivatives.

**Equations and systems**

| Problem | Input | Answer returned | Check |
| :--- | :--- | :--- | :--- |
| $`x^2 - 5x + 6 = 0`$ | `solve x^2 - 5*x + 6 = 0` | `x = 2; x = 3` | verified, complete |
| $`x^2 + 1 = 0`$ | `solve x^2 + 1 = 0` | `x = -I; x = I` | verified, complete |
| $`x + y = 5,\ x - y = 1`$ | `solve x + y = 5, x - y = 1` | `x = 3, y = 2` | verified, complete |
| $`xy = 6,\ x + y = 5`$ | `solve x*y = 6, x + y = 5` | `x = 2, y = 3; x = 3, y = 2` | verified, completeness not guaranteed |

**Matrices**

```math
A = \begin{pmatrix}1&2\\3&4\end{pmatrix},\quad B = \begin{pmatrix}0&1\\1&0\end{pmatrix},\quad C = \begin{pmatrix}2&1\\1&1\end{pmatrix},\quad D = \begin{pmatrix}1&2&3\\4&5&6\\7&8&10\end{pmatrix}
```

```math
E = \begin{pmatrix}1&2\\2&4\end{pmatrix},\quad F = \begin{pmatrix}2&1\\1&2\end{pmatrix},\quad G = \begin{pmatrix}a&1\\1&1\end{pmatrix}
```

| Problem | Input | Answer returned | Check |
| :--- | :--- | :--- | :--- |
| $`AB`$ | `[[1, 2], [3, 4]] * [[0, 1], [1, 0]]` | `[[2, 1], [4, 3]]` | verified |
| $`C^{-1}`$ | `inv [[2, 1], [1, 1]]` | `[[1, -1], [-1, 2]]` | verified |
| $`\det D`$ | `det [[1, 2, 3], [4, 5, 6], [7, 8, 10]]` | `-3` | verified |
| rank of $`E`$ | `rank [[1, 2], [2, 4]]` | `1` | verified |
| eigenvalues of $`F`$ | `eigenvalues [[2, 1], [1, 2]]` | `3 (multiplicity 1); 1 (multiplicity 1)` | verified |

**Integrals**

| Problem | Input | Answer returned | Check |
| :--- | :--- | :--- | :--- |
| $`\int x\cos x\,dx`$ | `integrate x*cos(x) dx` | `x*sin(x) + cos(x)` | verified |
| $`\int e^{-x^2}\,dx`$ | `integrate exp(-x^2) dx` | `sqrt(pi)*erf(x)/2` | verified |
| $`\iint xy\,dx\,dy`$ | `double integrate x*y dx dy` | `x**2*y**2/4` | verified |
| $`\int_0^2\int_0^1 xy\,dx\,dy`$ | `double integrate x*y dx dy from 0 to 1, 0 to 2` | `1` | verified |
| $`\int_0^1\int_0^{1-x}\int_0^{1-x-y} xyz\,dz\,dy\,dx`$ | `triple integrate x*y*z from z = 0 to 1 - x - y, y = 0 to 1 - x, x = 0 to 1` | `1/720` | verified |
| $`\int_0^\infty e^{-x}\,dx`$ | `integrate exp(-x) dx from 0 to oo` | `1` | verified |
| $`\int_{-1}^{1} \frac{1}{x}\,dx`$ | `integrate 1/x dx from -1 to 1` | `the integral does not converge` | verified |

**Limits and derivatives**

| Problem | Input | Answer returned | Check |
| :--- | :--- | :--- | :--- |
| $`\lim_{x \to 0} \frac{\sin x}{x}`$ | `limit sin(x)/x as x -> 0` | `1` | verified |
| $`\lim_{x \to \infty} x\sin x`$ | `limit x*sin(x) as x -> oo` | `no reliable answer` | disproven, the solver's answer was withheld |
| $`\frac{d}{dx} x^3`$ | `diff x^3` | `3*x**2` | unsupported |

**Differential equations**

| Problem | Input | Answer returned | Check |
| :--- | :--- | :--- | :--- |
| $`y'' + y = 0`$ | `y'' + y = 0` | `y(x) = C1*sin(x) + C2*cos(x)` | verified, complete |
| $`y'' + y = 0,\ y(0) = 1,\ y'(0) = 0`$ | `y'' + y = 0, y(0) = 1, y'(0) = 0` | `y(x) = cos(x)` | verified, complete |

**Conditions and doubt**

| Problem | Input | Answer returned | Check |
| :--- | :--- | :--- | :--- |
| $`ax = b`$ for $`x`$ | `solve a*x = b for x` | `x = b/a` | verified, complete, if `a != 0` |
| $`G^{-1}`$ | `inv [[a, 1], [1, 1]]` | `[[1/(a - 1), -1/(a - 1)], [-1/(a - 1), a/(a - 1)]]` | verified, if `a - 1 != 0` |
| $`y' = y^2`$ | `y' = y^2` | `y(x) = -1/(C1 + x)` | verified, completeness not guaranteed, if `C1 + x != 0` |
| $`y' = \sqrt{y},\ y(0) = 0`$ | `y' = sqrt(y), y(0) = 0` | `y(x) = x**2/4` | inconclusive |
| $`\sqrt{x} = -1`$ | `solve sqrt(x) = -1` | `no solution found` | inconclusive |

**How to read the check**

- *verified*: substitution, differentiation, recomputation or a local expansion confirmed the answer exactly.
- *complete*: a separate certificate also shows that no solution is missing.
- *inconclusive*: the check could not decide. For $`y' = \sqrt{y}`$, $`y(0) = 0`$ the returned solution is not the only
  one, since $`y = 0`$ solves the problem too, and the engine does not claim otherwise.
- *disproven*: the check showed that the answer was wrong. It is withheld.
- *unsupported*: no check exists yet for this operation, for example derivatives. The answer comes from the solver alone.

**A wrong answer is rejected.** The example below hands the verifier a correct antiderivative and one with a wrong
sign. In a real job, a disproven answer is withheld and the status is `rejected`.

```python
import signal

from mathbridge.execution.verdict import Claim
from mathbridge.execution.verification import verify
from mathbridge.parser.builder import parse_safe_expression
from mathbridge.parser.commands import parse_safe_command

signal.signal(signal.SIGALRM, signal.SIG_IGN)  # the check needs its own timer; a worker prepares this itself

problem = parse_safe_command("integrate x*cos(x) dx")
for text in ("x*sin(x) + cos(x)", "x*sin(x) - cos(x)"):
    claim = Claim("indefinite_integral", problem, (parse_safe_expression(text),), domain_known=True)
    print(text, "→", verify(claim).status.value)
```

```text
x*sin(x) + cos(x) → verified
x*sin(x) - cos(x) → disproven
```

---

## Application sessions

Output of the terminal application, reproduced verbatim. `Verified` refers to the application's own verifier.

```text
MathBridge > integrate x*cos(x)
Detected : Indefinite Integration
Method   : Integration by Parts
Steps    :
  1. Set up indefinite integral: ∫ (x · cos(x)) dx
  2. Apply Integration by Parts (LIATE): let u = x, dv = cos(x) dx
  3. Compute du = (1) dx and v = sin(x)
  4. Use ∫ u dv = u·v - ∫ v du
  5. Result: x · sin(x) + cos(x) + C
Answer   : ∫ (x · cos(x)) dx = x · sin(x) + cos(x) + C
Verified : True
```

<details>
<summary><b>Calculus sessions</b>: exponential cancellation · product rule · double integral · limit · Maclaurin series</summary>

<br>

**Exponential cancellation**: $`\int e^{x}(\tan x + \sec^2 x)\,dx = e^{x}\tan x + C`$, via
$`\int e^{kx}(k f + f')\,dx = e^{kx} f + C`$.

```text
MathBridge > integrate e^x * (tan(x) + sec(x)^2)
Detected : Indefinite Integration
Method   : Exponential Cancellation Rule
Steps    :
  1. Set up indefinite integral: ∫ ((tan(x) + sec(x)²)·exp(x)) dx
  2. Recognize textbook pattern ∫ e^(kx)·(k·f(x) + f'(x)) dx = e^(kx)·f(x) + C
  3. Here e^(kx) = exp(x) and f(x) = tan(x)
  4. Result: exp(x)·tan(x) + C
Answer   : ∫ ((tan(x) + sec(x)²)·exp(x)) dx = exp(x)·tan(x) + C
Verified : True
```

**Product rule**: $`\frac{d}{dx}[x^3 \sin x] = x^2(x\cos x + 3\sin x)`$, checked against finite differences.

```text
MathBridge > diff x^3 * sin(x)
Detected : Differentiation
Method   : Product Rule
Steps    :
  1. Differentiate x³ · sin(x) with respect to x: d/dx[x³ · sin(x)]
  2. Identify Product Rule: u = x³, v = sin(x)
  3. Compute derivatives: u' = 3x², v' = cos(x)
  4. Apply u'·v + u·v' = (3x²)·(sin(x)) + (x³)·(cos(x))
  5. Simplify: x² · (x · cos(x) + 3sin(x))
Answer   : d/dx[x³ · sin(x)] = x² · (x · cos(x) + 3sin(x))
Verified : True
```

**Double integral** over the quarter disc; inner integral $`y(1 - y^2)/2`$, outer integral $`1/8`$.

```text
MathBridge > double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1
Detected : Definite Double Integration
Method   : Iterated Definite Double Integration
Steps    :
  1. Set up iterated definite double integral: ∫[0..1] ∫[0..√(1 - y²)] (x · y) dx dy
  2. Step 1 (Inner integral wrt x from 0 to √(1 - y²)): y · (1 - y²) / 2
  3. Step 2 (Outer integral wrt y from 0 to 1): 1 / 8
Answer   : ∫[0..1] ∫[0..√(1 - y²)] (x · y) dx dy = 1 / 8
Verified : True
```

**Limit**: $`\lim_{x \to 0} \frac{\sin x}{x} = 1`$ from both sides, checked numerically near the point.

```text
MathBridge > limit sin(x)/x as x -> 0
Detected : Limit Evaluation
Method   : Algebraic / L'Hôpital Limit Evaluation
Steps    :
  1. Evaluate limit: lim[x → 0] (sin(x) / x)
  2. Left-hand limit (x → 0⁻): 1
  3. Right-hand limit (x → 0⁺): 1
  4. Result: 1
Answer   : lim[x → 0] (sin(x) / x) = 1
Verified : True
```

**Maclaurin series**: $`\cos x = 1 - \frac{x^2}{2} + \frac{x^4}{24} + O(x^5)`$, checked by matching derivatives at 0.

```text
MathBridge > taylor cos(x) degree 4
Detected : Maclaurin Series Expansion
Method   : Maclaurin Series Expansion
Steps    :
  1. Expand cos(x) around x = 0 up to O(x^5) using Σ f^(k)(0)/k! · x^k
  2. Order k=0: f^(0)(0) = 1
  3. Order k=2: f^(2)(0) = -1
  4. Order k=4: f^(4)(0) = 1
  5. Polynomial: x^4 / 24 - x² / 2 + 1
Answer   : x^4 / 24 - x² / 2 + 1 + O(x^5)
Verified : True
```

</details>

<details>
<summary><b>Algebra, ODE and linear-algebra sessions</b>: nonlinear system · quadratic · initial-value problem · eigenvalues</summary>

<br>

```text
MathBridge > xy = 6 , x + y = 6
Detected : Nonlinear System of Equations
Method   : Simultaneous Nonlinear System (Substitution)
Steps    :
  1. Equation 1: x · y = 6
  2. Equation 2: x + y = 6
  3. Identify variables to solve for: x, y
  4. Use substitution between equations to reduce to a single-variable equation, then solve.
  5. Solution 1: x = 3 - √3, y = √3 + 3
  6. Solution 2: x = √3 + 3, y = 3 - √3
Answer 1 : x = 3 - √3 (≈ 1.2680),  y = √3 + 3 (≈ 4.7320)
Answer 2 : x = √3 + 3 (≈ 4.7320),  y = 3 - √3 (≈ 1.2680)
Verified : True
```

```text
MathBridge > x^2 + 5x + 6 = 0
Detected : Quadratic Equation
Method   : Quadratic Factoring
Steps    :
  1. Start with the equation: x² + 5x + 6 = 0
  2. Write in standard form (ax² + bx + c = 0): x² + 5x + 6 = 0  (a=1, b=5, c=6)
  3. Factor the quadratic expression: (x + 2)(x + 3) = 0
  4. Set each factor equal to 0 and solve for x
  5. Roots: x = -3, -2
Factored : (x + 2)(x + 3) = 0
Answers  :
  1. x = -3
  2. x = -2
Verified : True
```

```text
MathBridge > y'' + y = 0, y(0) = 1, y'(0) = 0
Detected : 2nd-Order Differential Equation (IVP)
Method   : ODE Solver (Nth Linear Constant Coeff Homogeneous)
Steps    :
  1. Differential equation (order 2): y(x) + Derivative(y(x), (x, 2)) = 0
  2. Recognized ODE type: Nth Linear Constant Coeff Homogeneous
  3. Apply initial condition(s): y(0) = 1, y'(0) = 0
  4. Solution: y(x) = cos(x)
Answer   : y(x) = cos(x)
Verified : True
```

```text
MathBridge > eigenvalues [[2, 1], [1, 2]]
Detected : Matrix Eigenvalues
Method   : Characteristic Polynomial Eigenvalues
Steps    :
  1. Input matrix (2×2): [2, 1; 1, 2]
  2. Form characteristic polynomial det(A - λI) = λ² - 4 · λ + 3 = 0
  3. Solve for λ: 3 (mult 1), 1 (mult 1)
Answer   : λ = 3 (mult 1),  λ = 1 (mult 1)
Verified : True
```

</details>

---

## Visualization gallery

Real output of the application's Matplotlib graphing module, stored in [`docs/graphs/`](docs/graphs/). Each
caption gives the command that produced the image.

#### Multivariable and three-dimensional

<table>
<tr>
<td colspan="2" align="center">
<img src="docs/graphs/10_double_integral_region_3d.png" width="100%" alt="Left: the quarter-disc integration region in the xy-plane. Right: the surface z = x·y above it. Title: the double integral of x·y equals 1/8.">
<br><b>Double-integral region and surface</b> · auto-plot<br><sub><code>double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1</code></sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<img src="docs/graphs/12_surface_3d_sin_cos.png" width="100%" alt="3D surface mesh of z = sin(x)·cos(y) over x and y from −π to π, with contour lines projected beneath it">
<br><b>Three-dimensional surface</b><br><sub><code>plot3d sin(x)*cos(y) from -pi to pi</code></sub>
</td>
<td width="50%" align="center" valign="top">
<img src="docs/graphs/11_triple_integral_volume.png" width="100%" alt="3D tetrahedral integration volume bounded by x = 0, y = 0, z = 0 and x + y + z = 1">
<br><b>Triple-integral volume</b> · auto-plot<br><sub><code>triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y</code></sub>
</td>
</tr>
</table>

#### Calculus and approximation

<table>
<tr>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/09_definite_integral_area.png" width="100%" alt="Shaded area under sin(x) from 0 to π">
<br><b>Definite-integral area</b><br><sub><code>integrate sin(x) from 0 to pi</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/03_taylor_approximation.png" width="100%" alt="sin(x) and its cubic Taylor approximation x − x³/6 on [−3, 3]">
<br><b>Taylor approximation</b><br><sub><code>plot sin(x), x - x^3/6 from -3 to 3</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/04_damped_oscillation.png" width="100%" alt="Damped oscillation e^(−0.2x)·cos(4x) on [0, 10]">
<br><b>Damped oscillation</b><br><sub><code>plot exp(-0.2*x)*cos(4*x) from 0 to 10</code></sub>
</td>
</tr>
</table>

#### Asymptotic and singular behaviour

<table>
<tr>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/05_rational_asymptotes.png" width="100%" alt="Rational function 1/(x² − 1) with vertical asymptotes at x = −1 and x = 1">
<br><b>Rational asymptotes</b><br><sub><code>plot 1/(x^2 - 1) from -4 to 4</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/06_rapid_singularity.png" width="100%" alt="sin(1/(x − 2)) oscillating rapidly near the singularity at x = 2">
<br><b>Essential singularity</b><br><sub><code>plot sin((x - 2)^(-1))</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/01_steep_polynomial.png" width="100%" alt="Degree-six polynomial x⁶ − 5x⁴ + 4x² framed around its roots">
<br><b>Steep polynomial</b><br><sub><code>plot x^6 - 5x^4 + 4x^2</code></sub>
</td>
</tr>
</table>

#### Elementary function families

<table>
<tr>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/02_trig_multi_curve.png" width="100%" alt="sin(x) and cos(x) on [−2π, 2π]">
<br><b>Trigonometric functions</b><br><sub><code>plot sin(x), cos(x) from -2*pi to 2*pi</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/07_circle_radicals.png" width="100%" alt="Upper and lower semicircles ±√(25 − x²) forming a circle of radius 5">
<br><b>Radical curves</b><br><sub><code>plot sqrt(25 - x^2), -sqrt(25 - x^2) from -5 to 5</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/08_exp_and_ln.png" width="100%" alt="e^x and ln(x) on [0.1, 4], reflections of each other in y = x">
<br><b>Exponential and logarithm</b><br><sub><code>plot e^x, ln(x) from 0.1 to 4</code></sub>
</td>
</tr>
</table>

---

## Architecture

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/architecture-current-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-current-light.svg">
<img src="docs/assets/architecture-current.svg" width="100%" alt="What runs today. The application takes a typed command through the legacy parser based on parse_expr, the classifier, the SymPy solver, the step generator and the verifier to an answer with text and PNG graphs. Image clean-up and the LaTeX translator are library modules outside the command loop. The new engine is a separate path, callable from Python: safe parser, isolated solver, verification, reasoning, bounded result.">
</picture>

The new engine follows one path: **input → safe parser → isolated solver → mathematical verification → (optional) structured
reasoning → bounded result**. The application does not use it yet.

<details>
<summary><b>Implementation map: current application</b></summary>

| Stage | Module | Entry point |
| :--- | :--- | :--- |
| CLI | `mathbridge/main.py` | `main()`, `solve_text(user_input)` |
| Legacy parser | `parser/expression_parser.py`, `parser/matrix_parser.py` | `parse_math_input` |
| Classifier | `classifier/problem_classifier.py` | `classify_problem` |
| Solver | `solver/basic_solver.py`, `solver/matrix_solver.py` | `solve_basic_problem` |
| Steps | `steps/step_generator.py`, `steps/formatter.py` | `generate_steps` |
| Verifier | `verification/verifier.py` | `verify_solution` |
| Graphing | `graphing/plotter.py`, `graphing/integral_plotter.py` | `plot_expressions`, `plot_surface_3d`, `plot_integral` |
| Library only | `preprocessing/image_cleaner.py`, `recognition/latex_translator.py` | `clean_math_image`, `latex_to_mathbridge` |

</details>

<details>
<summary><b>Implementation map: execution, verification and reasoning</b></summary>

| Concern | Module | Entry point |
| :--- | :--- | :--- |
| Supervision of worker processes | `execution/executor.py`, `execution/worker.py` | `run_job` |
| Request and response format | `execution/protocol.py`, `execution/response_budget.py` | `ExecutionLimits`, `ExecutionResult` |
| Fixed solver jobs | `execution/solver_jobs.py` and `solver_equations.py`, `solver_integrals.py`, `solver_matrices.py` | `solve_text`, `solve_latex`, `explain_text`, `explain_latex` |
| Verdicts and their rules | `execution/verdict.py`, `execution/verification.py` | `Claim`, `Verdict`, `verify` |
| Exact checks | `execution/equation_check.py`, `matrix_check.py`, `calculus_check.py`, `integral_check.py`, `limit_check.py`, `expansion.py` | one check per operation |
| Structured reasoning | `execution/reasoning.py`, `execution/derivation.py` | `Reasoning`, `explain` |
| Exact zero test and conditions | `execution/exact_zero.py`, `execution/exact_check.py` | used by every check |

</details>

### Safe parser

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/architecture-safe-parser-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-safe-parser-light.svg">
<img src="docs/assets/architecture-safe-parser.svg" width="100%" alt="Safe mathematical parser. Expressions, commands, ODEs, matrices and LaTeX each have an entry point. Every input passes the same pipeline: tokenizer, Pratt grammar, immutable syntax tree, size limits, builder, typed object. Every stage can refuse the input with a syntax error, an ambiguity error, a limit error or an undefined-value error. User text is never executed and there is no fallback to the legacy parser.">
</picture>

The legacy parser passes user text to `parse_expr`, which interprets Python syntax. An audit found it on all 27 input
paths of the application. The replacement never interprets user text as code. It can only produce mathematical
objects from a fixed vocabulary.

<details>
<summary><b>Stages, input layers and limits</b></summary>

<br>

**Five stages, each stricter than the last**

1. **Tokenizer**: every character is matched against fixed tables of functions (`sin`, `ln`, `sqrt`, …),
   constants, Greek letters and operators. Unicode forms (`π`, `·`, `²`, `√`) are normalised through the same
   tables. Unknown words are rejected with a hint, never split silently.
2. **Pratt grammar**: precedence climbing with explicit binding powers and a depth limit. Ambiguous notation
   (`e^2x`, `x^2y`, `1/2x`, `sin x/2`) is rejected with a suggested rewrite rather than guessed.
3. **Immutable AST**: frozen node types (`Number`, `Symbol`, `Constant`, `Sum`, `Product`, `Power`,
   `Factorial`, `Call`). All analysis happens on data that cannot execute.
4. **Static guards**: sizes are estimated from the tree *before* anything is computed, so `9^9^9` is
   rejected without arithmetic.
5. **Builder**: each node type maps to one allowlisted SymPy constructor, and results are re-checked. There is
   no `eval`, `exec`, `parse_expr`, string `sympify`, attribute access or indexing on user data.

**Input layers.** The *command layer* splits clauses (`from`, `to`, `as`, `wrt`, `dx`) at bracket depth 0 and
parses every part safely. The *ODE layer* turns `y'`, `y''` and `dy/dx` into placeholder tokens before parsing.
The *matrix layer* checks shape before entries and estimates the cost of every matrix operation before running
it. The *LaTeX guard* checks raw LaTeX, translates it, then cross-checks the translation against the original
(bounds, differentials, derivative order and partial-derivative order). Each request gets its own parser
objects, with no shared mutable state.

| Resource guard | Default (provisional, `ParserLimits`) |
| :--- | :--- |
| Input length · tokens · nesting depth | 1,000 characters · 300 tokens · depth 30 |
| Number literals · exponents · exact results | ≤ 50 digits · ≤ 100 · ≤ 1,000 digits |
| Matrices | numeric ≤ 8×8, symbolic ≤ 4×4, ≤ 10 per input, `A^n` with 0 ≤ n ≤ 10 |
| Integration order | ≤ 6 integrals, checked before the integrand is parsed |
| Commands and ODEs | ≤ 10 equations, ≤ 10 variables, derivative and ODE order ≤ 10 |
| LaTeX | ≤ 2,000 characters, ASCII only, nesting ≤ 20, ≤ 100 commands, command allowlist |

**Shared token budgets** are implemented for matrix inputs (entries and outer text share one budget) and for
multiple integrals (integrand, bounds and variables share one budget). Single integrals keep per-part limits.

</details>

<details>
<summary><b>Implementation map: safe parser</b></summary>

| Layer | Module | Entry point | Result |
| :--- | :--- | :--- | :--- |
| Expressions, equations | `parser/builder.py` | `parse_safe_expression`, `parse_safe_equation` | SymPy expression(s) |
| Commands | `parser/commands.py` | `parse_safe_command` | `SafeCommand` |
| ODEs | `parser/ode.py` | `parse_safe_ode` | `SafeODE` |
| Matrices | `parser/matrices.py` | `parse_safe_matrix_command`, `parse_safe_matrix` | `SafeMatrixCommand`, matrix |
| LaTeX | `parser/latex.py` | `parse_safe_latex` | `SafeLatexResult` |
| Core | `parser/tokenizer.py`, `grammar.py`, `limits.py`, `builder.py` | used by every layer | — |

</details>

<details>
<summary><b>Real safe-parser responses</b></summary>

```text
parse_safe_command("double integrate x*y")
→ AmbiguousNotationError: Say the integration variables in order, innermost first,
  e.g. '... dx dy' or '... wrt x, y'

parse_safe_command("integrate x from 0 to 9^9^9")
→ LimitExceededError: Exponent is too large (limit is 100).

parse_safe_expression("x^2y")
→ AmbiguousNotationError: A power followed directly by a letter is ambiguous (e.g. e^2x or x^2y):
  write e^(2x) or (e^2)x (at position 4)

parse_safe_expression("velocity")
→ MathSyntaxError: Unknown word 'velocity'. Use single-letter variables and write products
  with '*' (e.g. x*y*z*w) (at position 1)
```

</details>

### Isolated execution

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/architecture-execution-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-execution-light.svg">
<img src="docs/assets/architecture-execution.svg" width="100%" alt="Isolated solver execution. The calling process accepts a request of up to 4 KiB, admits at most two workers per process, and starts a new process with a clean environment. The worker sets limits of 8 seconds CPU and, on Linux only, 512 MiB of memory, then runs the safe parser, one of four fixed solver jobs, verification for up to 2 seconds and, for the explain jobs, reasoning for up to 1 second. The caller reads at most 256 KiB within a 10 second deadline, validates the response and returns a result or a typed error. It is not a complete sandbox.">
</picture>

A parser can bound the size of an input, not the cost of solving it. Every job therefore runs in a new process with
limits on time, processor use and response size, and on memory under Linux. The caller always gets a result or a
typed error, never a traceback.

### Verification

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/architecture-verification-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-verification-light.svg">
<img src="docs/assets/architecture-verification.svg" width="100%" alt="Mathematical verification. The solver claims an answer to the problem as written, with its conditions. Without the solver, the check examines the domain, computes an exact residual and tries to certify that all solutions were found. The report is one of: verified with assumptions, inconclusive with a reason, disproven with the answer withheld, or unsupported. For a verified answer the explain jobs add steps that are certified one by one, end at the same answer, and show recorded evidence only if the verifier reproduces it.">
</picture>

The check starts from the problem as it was written, before SymPy can cancel a restriction such as $`x \ne 1`$. It
does not call the solver again. Agreement at sample points never counts as proof. "Exact" means exact symbolic arithmetic in
SymPy; it is not a machine-checked formal proof.

### Structured reasoning

`explain_text` and `explain_latex` return the same answer as the solve jobs and add `reasoning`, a JSON record of steps.
This is a derivation of its own, not a log of what SymPy did inside. The following output was produced by the code
above it:

```python
import json

from mathbridge.execution.executor import run_job

if __name__ == "__main__":
    result = run_job("explain_text", "solve (x^2 - 1)/(x - 1) = 0")
    reasoning = json.loads(result.output["reasoning"])
    print(result.output["answer"], "|", reasoning["verification"], "| derivation:", reasoning["derivation"])
    print("domain:", reasoning["domain_restrictions"], "| completeness:", reasoning["completeness"])
    for step in reasoning["steps"]:
        print(step["id"], step["rule"], "|", step["relation"], "|", f" {step['join']} ".join(line["text"] for line in step["lines"]))
```

```text
x = -1 | verified | derivation: complete
domain: ['x - 1 != 0'] | completeness: proven
s1 problem | given | (x**2 - 1)/(x - 1) = 0
s2 standard_form | equivalent | x**2 - 1 = 0
s3 factor | equivalent | (x - 1)*(x + 1) = 0
s4 zero_product | equivalent | x = 1 or x = -1
s5 excluded_values | follows | x != 1
s6 all_solutions | equivalent | x = -1
s7 substituted | established | Subs((x**2 - 1)/(x - 1), x, -1) = 0
```

Clearing the denominator brings in `x = 1`, where the original problem is undefined. The reasoning keeps that restriction
and excludes the value.

- **Certified steps.** SymPy may propose a transformation; a separate exact check has to confirm it. A complete derivation
  must end at the verified answer, otherwise its steps are not shown.
- **Relations.** Each step says whether it is equivalent, only follows, or is an equality. Evidence is kept apart from the
  derivation: it shows that an answer is right, not how it was found.
- **Assumptions and domain.** `assumptions` lists what the answer needs, such as `a != 0`. `domain_restrictions` lists where
  the original input is undefined. Each step names the ones it uses.
- **Completeness.** "All solutions" appears only with a separate certificate. Otherwise the record says that solutions may
  be missing.
- **Defensive trace verification.** For definite integrals and limits, the verifier records its computation. The record is
  shown only if the verifier arrives at exactly the same one again; a corrupted record is left out.
- **Honest gaps.** A derivation is `complete`, `partial` or `unavailable`, with a reason. An unverified answer shows only the
  problem, and a disproven one has no reasoning.
- **Conservative fallbacks.** Reasoning is limited to 12 steps, 32 KiB and one second. If it does not fit, the derivation is
  left out first, then everything but the assumptions, then the whole field. Expressions are never cut off, and the answer
  is not affected.

### Target architecture

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/architecture-target-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-target-light.svg">
<img src="docs/assets/architecture-target.svg" width="100%" alt="Target architecture for V1.0. Planned inputs: maths keyboard, handwriting, notebook camera and image upload. Recognition: existing image clean-up, planned recognition model and planned editable preview. Core: the existing safe parser, isolated solver, verification and structured reasoning. Planned delivery: API, browser workspace and native apps.">
</picture>

---

## Security status

The isolated execution layer was reviewed and approved for **trusted internal use only**. MathBridge is not production-ready, not completely sandboxed
and has no security certification. A full engineering and security audit of the repository is still to be done.

| Topic | Status |
| :--- | :--- |
| **Legacy parser** | All 27 input paths of the application still reach `parse_expr`. Text from strangers must not be passed to it, including through `solve_text` in `mathbridge/main.py`. |
| **Escaped processes** | Clean-up works on a process group. A process that calls `setsid` leaves the group and can survive its job. |
| **Memory** | The memory limit is enforced on Linux only. |
| **Admission** | At most two workers run per Python process. With several server processes, nothing limits the total. |

**Before any public API**

1. Move the application to the safe parser, with tests for each input path and no fallback.
2. Give each worker its own PID namespace or cgroup, so that nothing outlives a job.
3. Run in a hardened container: no network, read-only file system, unprivileged user, limits on memory, CPU and processes.
4. Add authentication, quotas and admission control across all server processes.
5. Have the complete deployment reviewed independently.

The repository has no `SECURITY.md` yet, so there is no documented private channel for reporting vulnerabilities.

---

## Testing

```bash
python -m pytest tests/test_parser_*.py -q       # safe parser
python -m pytest tests/test_execution_*.py -q    # execution, verification and reasoning
python -m pytest                                 # everything
```

- **Expected values** are derived independently of the code under test, for example by hand or from textbook results.
- **Wrong answers** are tested as well: the checks must reject them, and must not claim more than they can show.
- **Limits** are tested at and around their thresholds.
- **Hostile input** uses harmless payloads. Inputs that could hang run in a separate process with a timeout.

Passing tests do not prove correctness for inputs that the suite does not contain.

<details>
<summary><b>Test inventory</b> (31 December 2026): 8,965</summary>

<br>

**Application: 2,812**

| Test file | Scope | Cases |
| :--- | :--- | ---: |
| `tests/test_200_equations.py` | Linear, quadratic, systems, squares and equality checks | 201 |
| `tests/test_500_differentiation.py` | 10 progressive difficulty levels (constants to nested chains) | 501 |
| `tests/test_200_partial_differentiation.py` | Single partials, 2D/3D gradients, trig/exp/log and mixed partials | 201 |
| `tests/test_600_integration.py` | 12 textbook calculus families (indefinite and definite) | 601 |
| `tests/test_integration.py` | Core, special-function, definite and 100 user benchmark integration cases | 114 |
| `tests/test_500_double_integration.py` | 10 tiers of indefinite, rectangular and variable-bound double integrals | 501 |
| `tests/test_double_integration.py` | Core indefinite, rectangular, circular and float-quadrature double integrals | 11 |
| `tests/test_multi_integration.py` | Triple, quadruple, 5-fold, tetrahedral and spherical-octant volumes | 211 |
| `tests/test_matrix.py` | Random float and symbolic matrix tests (`det`, `inv`, `rref`, eigen, `Ax = b`) | 213 |
| `tests/test_graphing.py` | 2D single/multi-curve plots, domain gaps, asymptotes, validation and PNG output | 112 |
| `tests/test_3d_graphing.py` | 3D surface mesh and contour plots (`plot3d`, `graph3d`, `plot z = ...`) | 16 |
| `tests/test_integral_plotting.py` | Auto-generated area, 2D region / 3D surface and 3D volume plots | 9 |
| `tests/test_limits_and_series.py` | Two-sided, one-sided, infinite and DNE limits; Taylor/Maclaurin expansions | 25 |
| `tests/test_ode.py` | 1st/2nd/higher-order ODEs, IVPs and `checkodesol` verification | 16 |
| `tests/test_preprocessing.py` | OpenCV clean-up (dark-mode inversion, RGBA on white, dust trim, padding) | 5 |
| `tests/test_latex_translator.py` | End-to-end LaTeX translation and solve verification | 33 |
| `test_basic_platform.py`, `test_steps.py`, `test_system_equations.py`, `test_formatting_and_cubic.py`, `test_differentiation.py`, `test_partial_differentiation.py`, `test_setup.py` | Core unit, formatting, validation and edge cases | 42 |

**Safe parser: 4,503**

| Test file | Scope | Cases |
| :--- | :--- | ---: |
| `tests/test_parser_golden.py` | Compatibility with recorded legacy-parser results | 1,592 |
| `tests/test_parser_latex_multi_integral.py` | `\iint`, `\iiint` and repeated `\int` | 586 |
| `tests/test_parser_matrix.py` | Matrix literals, commands, guards, fuzz inputs | 370 |
| `tests/test_parser_multi_integral.py` | Indefinite multiple integrals, budgets, fuzz inputs | 356 |
| `tests/test_parser_latex.py` | LaTeX checks, translation cross-checks, routing | 337 |
| `tests/test_parser_latex_semantics.py` | Meaning preserved from LaTeX to command | 277 |
| `tests/test_parser_definite_multi_integral.py` | Bounds and their order | 246 |
| `tests/test_parser_grammar.py` | Tokenizer, grammar, ambiguity rules | 200 |
| `tests/test_parser_ode.py` | Derivative notation, initial conditions | 177 |
| `tests/test_parser_commands.py` | solve, integrate, differentiate, limit | 164 |
| `tests/test_parser_security.py` | Code-execution and attribute-access payloads (harmless) | 75 |
| `tests/test_parser_hardening.py` | Expensive inputs in a subprocess with timeout | 51 |
| `tests/test_parser_limits.py` | `ParserLimits` thresholds | 46 |
| `tests/test_parser_decimal_zero.py` | Decimal zero in size checks | 26 |

**Execution, verification and reasoning: 1,650**

| Test file | Scope | Cases |
| :--- | :--- | ---: |
| `tests/test_execution_protocol.py` | Request and response format | 199 |
| `tests/test_execution_reasoning.py` | Structured reasoning, corrupted traces, budgets | 197 |
| `tests/test_execution_verification.py` | Verdict rules, zero test, time limits | 166 |
| `tests/test_execution_integral_check.py` | Definite integrals | 163 |
| `tests/test_execution_calculus_check.py` | Antiderivatives and ODE solutions | 153 |
| `tests/test_execution_solver_jobs.py` | Jobs through real workers | 153 |
| `tests/test_execution_limit_check.py` | Limits | 141 |
| `tests/test_execution_matrix_check.py` | Matrix operations | 139 |
| `tests/test_execution_equation_check.py` | Equations, systems, completeness | 104 |
| `tests/test_execution_solver_semantics.py` | Mathematical meaning of solver results | 102 |
| `tests/test_execution_worker.py` | Limits and start-up of a worker | 69 |
| `tests/test_execution_executor.py` | Supervision, time-outs, clean-up | 64 |

</details>

---

## Mathematics on any device

MathBridge should not depend on owning a particular device. Today it runs in a terminal; everything marked *planned* below
has not been built.

| Way to enter mathematics | Status |
| :--- | :--- |
| Typed commands on a laptop or desktop | **Works today** |
| LaTeX | **Library function**, not a command-line mode |
| Browser workspace for phones, tablets and computers | Planned |
| Mathematics keyboard for touch screens | Planned |
| Notebook pages scanned with an Android or iPhone camera | Planned; the image clean-up module exists |
| Image upload with an editable preview, confirmed before solving | Planned |
| Handwriting with a finger, a stylus or Apple Pencil on iPad | Planned |
| Native apps and supported sharing workflows, including Apple Notes | Planned, after the browser workspace |

Recognition can misread a symbol, so the recognised formula is always to be shown for correction before anything is solved.

---

## Mission May 2027

The goal is **MathBridge V1.0 by 31 May 2027**. A showcase of the controlled MVP for trusted
users is targeted for 4 January 2027. Both dates are targets, not promises.

> [!IMPORTANT]
> **Task 03A-8, Full Repository Engineering & Security Audit, is mandatory before the MVP showcase.** It covers the
> original and the new modules. It has not started.

<picture>
<source media="(max-width: 600px)" srcset="docs/assets/roadmap-mobile.svg">
<source media="(prefers-color-scheme: light)" srcset="docs/assets/roadmap-light.svg">
<img src="docs/assets/roadmap.svg" width="100%" alt="Mission May 2027. Built: application, safe parser, isolated execution, verification of equations, matrices, integrals, limits and ODEs, and structured reasoning. January 2027, controlled MVP as a target: a mandatory full engineering and security audit, integration of the application with the new engine, controlled access. After the MVP, in planned order: more reasoning, constants and units, engineering fields one at a time, handwriting recognition, applications in the browser and then native. 31 May 2027, V1.0 as a target: hardening, published benchmarks, public release.">
</picture>

| Stage | Work |
| :--- | :--- |
| **Next** | Task 03A-8, the full engineering and security audit (mandatory before the MVP showcase); the application on the new engine; remaining parser features |
| **Reasoning** | A check for derivatives, derivations for more methods, display of the original expression; symbolic computation combined with AI for reading and explaining, never as the source of an answer |
| **Reference knowledge** | Physical constants, formulas and units with dimension checks |
| **Engineering mathematics** | Transforms, vector calculus and numerical methods; then selected topics from civil, mechanical, electrical, electronics and chemical engineering |
| **Computer science** | Algorithm complexity and recurrence relations |
| **Recognition** | Handwriting to LaTeX with an editable preview; accuracy measured before release |
| **Applications** | Browser workspace first, native apps later |
| **Release** | Security hardening, deployment, benchmarks published by topic |
| **After V1.0** | A hosted service, if the released version proves dependable |

This is a large scope for a small team. Engineering fields will start with selected, tested topics rather than full
coverage, and a stage moves if its verification is not ready.

<details>
<summary><b>Completed milestones</b></summary>

| Milestone | Reference |
| :--- | :--- |
| Symbolic mathematics platform, 2D and 3D graphs, image clean-up, LaTeX translation | Milestone 1 and later commits |
| Audit of 27 input paths; safe parser, commands, ODEs, matrices, LaTeX | PRs #1–#5 |
| Multiple integrals in text and LaTeX, semantic checks of LaTeX | PRs #6, #8, #9, #10 |
| Isolated solver execution | PR #11 |
| Exact verification of equations, matrices, antiderivatives and ODE solutions | PR #12 |
| Exact verification of definite integrals and limits; structured reasoning (Tasks 03A-6 and 03A-7) | Independently approved, no pull request yet |

</details>

---

## Research and development

> [!NOTE]
> The **Mathematical Reasoning Engine**, with its own algorithms, is a research objective and has not been built. Today
> symbolic results come from SymPy; MathBridge adds safe parsing, isolation, verification and certified reasoning.

The principle is a separation of concerns: **results are computed and checked deterministically, and AI is used for
perception and language, never as the source of an answer.**

| Concern | Responsibility | Today | Target |
| :--- | :--- | :--- | :--- |
| **Deterministic computation** | Produce results | SymPy solver | Reasoning engine with SymPy as reference and fallback |
| **Rule-based reasoning** | Choose and justify methods | Application: rule names emitted as steps. New engine: certified steps for selected methods | Rewrite rules as first-class objects, applied and recorded |
| **Symbolic verification** | Check a result exactly | Application: re-derivation, substitution, `checkodesol`. New engine: exact residuals and certificates, and a check of every derivation step shown | Derivations for all supported methods |
| **Numerical verification** | Independent cross-check | Finite differences, quadrature, limit sampling | Error-bounded numerical methods |
| **OCR recognition** | Read handwriting into LaTeX | Preprocessing only | Evaluated and fine-tuned model, confirmed by the user |
| **Personalised explanations** | Adapt wording to the learner | Fixed step text | Language-model wording over a verified trace |

<details>
<summary><b>Engine v1.0 research objectives</b></summary>

| Area | Implemented today | Research objective |
| :--- | :--- | :--- |
| Custom algorithms | Pattern rules for selected integrals and derivatives | Own implementations of core algorithms with explicit preconditions |
| Algebraic transformations | SymPy simplification, factoring, expansion | Step-wise transformations with a justification per rewrite |
| Equation solving | SymPy solving with degree-aware explanations | Method selection (factoring, formula, substitution, elimination) by the engine |
| Matrix and vector operations | SymPy matrices with residual verification | Exact and numerical linear algebra with stability-aware method choice |
| Calculus and numerical methods | SymPy calculus; numerical checks for verification | Own differentiation and integration strategies; numerical methods with error estimates |
| Intelligent solver selection | Rule-based classifier picks the problem type | Choose between engine methods and the SymPy reference per problem |
| Structured solution traces | JSON steps with rule, relation, sources and conditions, for selected methods | Traces that a separate program can check |
| Benchmark evaluation | Regression suites only | Curated benchmark with accuracy reported by topic |

</details>

No recognition model has been trained and no recognition accuracy has been measured.

---

## Current limitations

- **Computation relies on SymPy.** A check with exact arithmetic also relies on SymPy's basic operations.
- **The application and the new engine are separate.** The application is not protected by the safe parser, the isolated
  solver or the exact checks.
- **Derivatives have no exact check yet** in the new engine.
- **Verified is not the same as complete.** Read the completeness, conditions and scope that come with an answer.
- **Some derivations are partial or missing**, for example for radical and transcendental equations, nonlinear systems, most
  matrices with parameters, limits that need series expansions, ODE solutions, and integration by parts or substitution.
- **The original expression is not displayed yet.** Reasoning shows the problem after SymPy's automatic simplification, so
  `x/x` appears as `1`. The restriction `x != 0` is still listed.
- **Three inputs are known to end in an internal error** instead of a clear message: `integrate 1/x dx from 1 to I`,
  `integrate 1/(x + I) dx from 0 to -2*I` and `integrate floor(x) dx from 0 to 2`. No wrong answer is shown. They are
  tracked for Task 03A-8.
- **The new engine does not cover series or graphs.**

Security limitations are listed under [Security status](#security-status).

---

## Developer guide

<details>
<summary><b>Repository structure</b></summary>

```text
MathBridgeAI/
├── docs/
│   ├── HANDOFF.md               # Setup on macOS and interfaces of the application
│   ├── assets/                  # Generated README visuals and social preview
│   ├── tools/                   # generate_readme_assets.py
│   └── graphs/                  # Sample plots
├── mathbridge/
│   ├── main.py                  # Command line and solve_text()
│   ├── parser/                  # Legacy parsers (expression_parser, matrix_parser)
│   │                            # and safe parser (tokenizer, grammar, limits, builder,
│   │                            # commands, ode, matrices, latex)
│   ├── execution/               # New engine: worker processes, solver jobs, exact checks,
│   │                            # structured reasoning
│   ├── classifier/              # Problem type detection
│   ├── solver/                  # Solvers of the application (SymPy)
│   ├── steps/                   # Explanations and formatting
│   ├── verification/            # Verifier of the application
│   ├── graphing/                # 2D, 3D and integral plots (Matplotlib)
│   ├── preprocessing/           # Image clean-up (OpenCV)
│   └── recognition/             # LaTeX translator
├── tests/
└── requirements.txt
```

</details>

**Interfaces.** The functions of the application are described in [`docs/HANDOFF.md`](docs/HANDOFF.md). That guide
predates the new engine: its suggested web endpoints must not be built on the legacy parser. The new engine is called
with `run_job` and one of its [four jobs](#quick-start).

**Visuals.** The files in `docs/assets/` are generated with the Python standard library.

```bash
python docs/tools/generate_readme_assets.py                  # write the SVG files
python docs/tools/generate_readme_assets.py --check          # confirm that they are up to date
python docs/tools/generate_readme_assets.py --check-tests    # compare the test counts with the repository
```

The option `--png` renders `social-preview.png` and needs a Chrome or Chromium binary. Each `*-mobile.svg` contains
both colour schemes; the wide versions are separate files.

<details>
<summary><b>Repository page settings</b> (for maintainers)</summary>

<br>

- **Description:** Python equation solver for algebra, calculus, matrices and ODEs, with step-by-step explanations and
  an exact verification engine in development. Built on SymPy.
- **Topics:** `mathematics`, `python`, `sympy`, `symbolic-computation`, `equation-solver`, `calculus`,
  `linear-algebra`, `differential-equations`, `latex`, `scientific-computing`, `engineering-mathematics`,
  `computer-algebra`
- **Where to set them:** on the repository page, select the gear next to *About*.
- **Social preview:** open *Settings → General → Social preview*, select *Edit → Upload an image* and choose
  [`docs/assets/social-preview.png`](docs/assets/social-preview.png) (1280×640).

</details>

**Technology.** Python (developed on 3.13), SymPy ≥ 1.14, Matplotlib ≥ 3.10, OpenCV ≥ 4.10, Pillow ≥ 11.0, pytest ≥ 9.0.

---

## Contributing

Good contributions are small and testable. Useful starting points:

- **Mathematics:** a problem that is answered wrongly, or a check that is inconclusive although it could decide.
- **Parsing:** clearer error messages, or a notation that is still missing in the table above.
- **Documentation:** testing the quick start on Windows or Linux.

**Your first change**

1. Run the quick start and `python -m pytest tests/test_parser_*.py -q`.
2. For anything larger than a small fix, open an [issue](https://github.com/MathBridgeAI/MathBridgeAI/issues)
   first and describe the input, the result and what you expected.
3. Work on a feature branch and open a pull request into `main`. Nothing is merged without review.

**Rules**

- Never use `eval`, `exec`, `parse_expr` or string `sympify` on user input. Use allowlists, put a limit on every
  computation, and never fall back to the legacy parser.
- Derive expected values independently, and never weaken an existing test.
- Run focused tests for each change and the full suite before a pull request.
- Use Conventional Commit messages (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`).
- Do not commit `.venv/`, generated `graphs/`, caches, credentials or private data.

**License.** The repository does not contain a license yet, so no general permission to use, change or distribute the
code has been granted. If you plan to contribute or reuse it, please ask the maintainers first.

If you would like to follow the work towards V1.0, watch the repository for releases or give it a star.

---

## Project leadership & contributors

<table>
<tr>
<td width="50%" valign="top">
<img src="https://github.com/Priyansh2006-pt.png?size=96" width="64" height="64" alt="GitHub avatar of Priyansh Tiwari" align="left">
&nbsp;<b>Priyansh Tiwari</b><br>
&nbsp;<sub>Project Creator, Project Lead & Lead Developer</sub><br>
&nbsp;<sub><a href="https://github.com/Priyansh2006-pt">@Priyansh2006-pt</a></sub>
<br clear="left">

**Concept and direction.** Originated the MathBridge AI concept and vision; leads the project's direction and
technical roadmap.

**Completed work.** Parser security audit of the application's 27 input paths. Safe-parser architecture:
tokenizer, Pratt grammar, immutable AST, resource validation and explicit builder. Safe command, ODE, matrix,
LaTeX and multiple-integral layers. Isolated solver execution. Exact verification of equations, matrices,
integrals, limits and ODE solutions. Certified structured reasoning. Security engineering, adversarial testing and the regression tests of the new
engine. Pull requests #1–#12.

**Current and planned.** Leads the Mathematical Reasoning Engine v1.0 research (not built yet) and the
direction of the planned recognition and cross-platform work.
</td>
<td width="50%" valign="top">
<img src="https://github.com/jaivardhansingh0502.png?size=96" width="64" height="64" alt="GitHub avatar of Jaivardhan Singh" align="left">
&nbsp;<b>Jaivardhan Singh</b><br>
&nbsp;<sub>Core Developer & Project Collaborator</sub><br>
&nbsp;<sub><a href="https://github.com/jaivardhansingh0502">@jaivardhansingh0502</a></sub>
<br clear="left">

**Completed work.** The foundational symbolic mathematics platform (Milestone 1): algebra and calculus,
multiple integration, linear algebra and differential equations; step generation and answer verification;
2D/3D mathematical visualization and integral plots; OpenCV image preprocessing; the LaTeX translator; the
original 2,812-test suite; and the partner handoff guide.
</td>
</tr>
</table>

<sub>Completed work is taken from the repository's commit history and the current development branch. Concept, leadership and future
responsibilities are as stated by the project lead.</sub>

---

<div align="center">

<img src="docs/assets/mathbridge-mark.svg" width="48" alt="MathBridge monogram">

<sub><b>MathBridge</b> · Verified Mathematical Intelligence</sub>

</div>
