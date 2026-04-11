# VisionTriage — Project Instructions

## Overview

VisionTriage investigates whether adding screenshots to software bug reports improves automated severity triage. Core model: **Qwen2.5-VL-7B-Instruct**, fine-tuned with QLoRA across five configurations (A–E) to ablate text vs. image contributions.

**Research question:** Does multimodal input (screenshot + text) yield statistically significant severity classification gains over text-only input?

**Headline metric:** Delta(D − B) — accuracy gain from adding screenshots to text.

## Hardware & Environment

| Item | Detail |
|------|--------|
| Machine | simurghnobackup (openSUSE Leap 16.0) |
| GPUs | 2× NVIDIA H100 NVL (95,830 MiB each) |
| CUDA | 13.0 (driver 580.142) |
| Python | 3.13.12 (system) |
| Default GPU | `CUDA_VISIBLE_DEVICES=1` |
| Project root | `/home/simurghnobackup/tdebnath/vision_triage` |
| Virtual env | `/home/simurghnobackup/tdebnath/vision_triage/.venv` |
| HF cache | `/home/simurghnobackup/tdebnath/.temp/huggingface` |
| Pip cache | `/home/simurghnobackup/tdebnath/.temp/pip` |
| Git bare repo | `/home/grad22/tdebnath/git/visiontriage.git` |

**Disk rules:**
- `/home/grad22/tdebnath/` has a **33 GB hard quota** — keep usage minimal (only git bare repo + config)
- `/home/simurghnobackup/tdebnath/` — all large files go here (126 GB free)
- Always set `HF_HOME` and `PIP_CACHE_DIR` to simurghnobackup paths

## Rules

### Git
- **Never** add `Co-Authored-By` lines referencing Claude in commit messages
- Commit after each major step with descriptive messages
- Prefixes: `feat:`, `fix:`, `data:`, `train:`, `eval:`, `docs:`, `chore:`

### GPU Discipline
- Always `CUDA_VISIBLE_DEVICES=1`
- Every GPU task must fully release memory before the next begins
- Use `scripts/run_phase.sh` wrapper for all GPU tasks
- Never background GPU processes

### Code Style
- Type hints on all function signatures
- `pathlib.Path` for all file paths
- Config via YAML in `configs/`
- `logging` module, not `print()`
- All metrics saved as JSON to `results/`

## Implementation Plan (13 steps, 4 phases)

### Phase 1: Text-Only Baseline (Steps 0–4)
- Step 0: Project scaffold & environment
- Step 1: Eclipse/Mozilla data prep (CPU)
- Step 2: Zero-shot text baseline (~6 GB)
- Step 3: BERT sanity check (~4 GB)
- Step 4: QLoRA text-only fine-tune / Config A (~30 GB)

### Phase 2: Multimodal Dataset Construction (Steps 5–7)
- Step 5: Rico download & filtering (CPU)
- Step 6: Bug injection pipeline (CPU)
- Step 7: Synthetic report generation + Config E (~6 GB)

### Phase 3: Multimodal Fine-Tuning (Steps 8–11)
- Step 8: Config B text-only on synthetic (~30 GB)
- Step 9: Config C image-only (~30 GB)
- Step 10: Config D full multimodal (~30 GB)
- Step 11: Optional DPO refinement (~35 GB)

### Phase 4: Evaluation & Packaging (Steps 12–13)
- Step 12: Unified evaluation & ablation
- Step 13: README, model cards, Gradio demo
