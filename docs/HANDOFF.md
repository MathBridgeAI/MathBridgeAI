# MathBridge AI — Partner Handoff Guide (macOS / Apple M1)

This guide summarizes what is already built and verified in **MathBridge AI**, plus the exact Python entry points ready for **Milestone 2 (OCR Model)**, **Milestone 4 (FastAPI)**, and **Milestone 5–6 (iPad & Apple Notes Shortcuts)**.

> **Security:** sections 2 and 4 describe the original application, whose parser uses `parse_expr` and is not safe for untrusted input. Do not build a web endpoint on it. Use the isolated engine in section 5, and first resolve the open deployment items listed under *Security status* in the [README](../README.md#security-status).

---

## 1. Quick Setup on macOS (M1)

```bash
git clone https://github.com/MathBridgeAI/MathBridgeAI.git
cd MathBridgeAI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

Dependencies in `requirements.txt`: `sympy>=1.14`, `pytest>=9.0`, `matplotlib>=3.10`, `opencv-python>=4.10`, `pillow>=11.0`.

---

## 2. Ready-to-Use Python Interfaces

| Stage | Module / Symbol | Signature / Input | Returns / Behavior |
| :--- | :--- | :--- | :--- |
| **1. Image Cleanup** | `mathbridge.preprocessing.clean_math_image` | `(image_path, output_path=None, padding=24)` | Auto-composites RGBA onto white, auto-inverts Dark Mode screenshots, adaptive thresholds, removes corner noise dots, crops & pads → `CleanImageResult` |
| **2. OCR Plug-in Slot** | `mathbridge/recognition/` *(to add)* | Raw or cleaned image → LaTeX string | Plug in lightweight OCR (e.g. ONNX math OCR / `rapid-latex-ocr` / VLM) returning a LaTeX string |
| **3. LaTeX → Solver** | `mathbridge.recognition.latex_to_mathbridge` | `latex: str` | Translates fractions, roots, integrals (1D/2D/3D), derivatives, limits, matrices, ODEs, logs, `\|...\|` & Greek letters into solver input; raises `ValueError` on empty/unsupported LaTeX |
| **4. Solver Pipeline** | `mathbridge.parser.parse_math_input`, `classify_problem`, `solve_basic_problem`, `generate_steps`, `verify_solution` | Solver command string | Returns structured `SolveResult`, `StepExplanation`, and `bool` verification (`True`/`False`) |
| **5. Formatted Output / CLI** | `mathbridge.main.solve_text` | `user_input: str` | Full human-readable steps, answer, auto-generated integral plot path (when enabled), and verification |
| **6. Plotting** | `mathbridge.graphing.plot_expressions`, `plot_surface_3d`, `plot_integral` | SymPy exprs + bounds (`MATHBRIDGE_GRAPH_DIR`) | Renders 150-dpi PNGs cleanly using Matplotlib `Agg` backend (safe for headless FastAPI servers) |

---

## 3. Useful Environment Variables

- `MATHBRIDGE_GRAPH_DIR`: Directory where generated plot PNGs are saved (defaults to `graphs/`).
- `MATHBRIDGE_AUTO_PLOT`: Set to `"0"` inside `solve_text()` if you only want text steps/answers without generating integral PNG files (`"1"` by default).

---

## 4. Suggested Next Steps for Mac / iPad Integration

1. **Milestone 2.3 (OCR Engine):** Add `mathbridge/recognition/ocr_engine.py` converting `CleanImageResult.image` (or `output_path`) into a LaTeX string, then pipe through `latex_to_mathbridge(...)`.
2. **Milestone 3–4 (FastAPI Backend):** Add `mathbridge/api/app.py` with:
   - `POST /solve` (`{"query": "..."}`) calling the isolated engine (section 5), not the legacy `parse_math_input` pipeline
   - `POST /solve-image` (uploaded PNG/JPEG from iPad) calling `clean_math_image → OCR → confirmation by the user → run_job("explain_latex", …)`
3. **Milestone 5 (Apple Notes Shortcut):** Crop handwritten Apple Pencil math on iPad → Share Sheet Shortcut → `Get Contents of URL` (`POST /solve-image`) → Copy formatted solution/steps to clipboard or Quick Look PNG graph.

---

## 5. Isolated Engine (macOS and Linux)

`mathbridge.execution.executor.run_job(job, text)` parses safely, solves in a separate process with limits, and verifies the answer. It is approved for trusted internal use only and is not connected to the application yet.

| Job | Input | Output |
| :--- | :--- | :--- |
| `solve_text` | Typed mathematics | Answer, LaTeX, conditions, domain restrictions, `verification` (JSON) |
| `solve_latex` | LaTeX | The same, plus `interpreted`: how the LaTeX was read |
| `explain_text` | Typed mathematics | Like `solve_text`, plus `reasoning` (JSON) when it fits |
| `explain_latex` | LaTeX | Like `solve_latex`, plus `reasoning` (JSON) when it fits |

- Check `result.status` first, then the `status` inside `verification`: `verified`, `inconclusive`, `unsupported` or `disproven`. A disproven answer is withheld and has no `reasoning`.
- Always show `assumptions`, `domain_restrictions` and `completeness` with an answer.
- `reasoning` shows the problem after SymPy's automatic simplification. A user interface should show the original input next to it, as escaped text that is never parsed again.
- Tasks 03A-6 (definite integrals, limits) and 03A-7 (structured reasoning) are independently approved. **Task 03A-8, Full Repository Engineering & Security Audit, is mandatory before the controlled MVP showcase on 4 January 2027.** V1.0 remains targeted for 31 May 2027.

A tested example is in the [README](../README.md#structured-reasoning).
