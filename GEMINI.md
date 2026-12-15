# ARIS CVPR 2026 Research Project Configuration (`GEMINI.md`)

## Workspace & Compute Environment
- **Project Root**: `C:\Users\xuan\.gemini\antigravity\scratch\aris-cvpr2026-paper`
- **Python Environment**: `.venv\Scripts\python.exe` (Python 3.13.14, PyTorch `2.12.1+cu130`, TorchVision `0.27.1+cu130`, MuJoCo `4.1.0`)
- **GPU**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, CUDA verified `True`)
- **Offscreen Simulation**: MuJoCo 4.1.0 WGL offscreen RGB-D verified (`(240, 320, 3)` RGB + `(240, 320)` metric depth; do NOT set `MUJOCO_GL=egl` on Windows)
- **LaTeX Compiler**: `C:\Users\xuan\.gemini\antigravity\scratch\tools\tectonic.exe` (Tectonic 0.17.0, verified on `paper/main.tex` CVPR 2026 official author kit)

## Target Venue & Submission Format
- **Venue**: CVPR 2026 (8-page main body + unlimited references, two-column `cvpr.sty`, anonymous/placeholder author format in `paper/`)
- **Submission Deliverables**: Reproducible English research paper PDF compiled from `paper/main.tex` + clean public GitHub repository (`zjx0827`) preserving ARIS provenance & experiment artifacts.

## Cross-Model Reviewer Configuration
- **Executor**: `gemini-antigravity` (`google` family)
- **Independent Reviewer**: `gpt-6.3-astra` (`openai` family) via headless Codex CLI:
  - Binary: `C:\Program Files\WindowsApps\OpenAI.Codex_26.1212.2500.0_x64__2p2nqsd0c76g0\app\resources\codex.exe` (`codex-cli 0.178.0-alpha.5`)
  - Invocation pattern: `$prompt | & $codexExe exec --sandbox read-only --skip-git-repo-check --ignore-user-config -m gpt-6.3-astra -c model_reasoning_effort="high" --json -o <out.md> - > <out.jsonl>`
- **Run ID**: `online-skill-phys-verify-20261215`

## Hard Scientific Integrity Rules
1. **Zero Ground-Truth Leakage**: Simulator ground-truth object poses, true dimensions, joint states, and contact forces MUST NEVER be passed to the agent/perception/verifier modules at inference or test time. Simulator GT is strictly restricted to offline scoring and an explicit Oracle upper-bound baseline.
2. **Zero Fabricated Data or Citations**: Every quantitative metric, ablation, timing, and table cell must come directly from executed scripts and saved JSON artifacts. Every bibliography entry must be verified against retrieved arXiv / Semantic Scholar / OpenAlex / web records.
3. **Zero Paid API Dependency for Reproducibility**: The entire benchmark, training, and evaluation pipeline must run locally on a single 8 GB GPU (`RTX 5060`) using open-source PyTorch + MuJoCo so TAs and reviewers can reproduce all results end-to-end.
