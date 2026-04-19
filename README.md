# VisionTriage

**Automated bug-severity triage from UI screenshots and bug reports, using Qwen2.5-VL-7B + QLoRA.**

Part of the Software Quality AI Trilogy: **CodeQ → VisionTriage**.

---

## Key Finding

**Image-only fine-tuning significantly outperforms text-only for multiclass severity triage** on the 555-sample synthetic test split (McNemar p<0.01). Adding the synthetic bug report on top of the screenshot (full multimodal) gives only a marginal further gain because the synthetic text is largely redundant with the visual signal — **the screenshot alone is the load-bearing modality**.

| Comparison                 | Binary p-value | Multiclass p-value |
|----------------------------|----------------|--------------------|
| Config C (image) vs B (text) | 0.233 (ns)   | **0.00807**        |
| Config D (mm) vs B (text)    | 0.256 (ns)   | **0.00509**        |

McNemar test with continuity correction on paired per-sample predictions; see `results/mcnemar.json`.

---

## Results

### Full ablation (5 configs)

| Config | Description                          | Test set         | N    | Binary Acc | Binary F1 | MCC    | Multiclass Acc |
|--------|--------------------------------------|------------------|------|------------|-----------|--------|----------------|
| **A**  | Text-only, Eclipse/Mozilla QLoRA     | eclipse_mozilla  | 3303 | 0.886      | 0.918     | 0.733  | 0.691          |
| **B**  | Text-only, synthetic QLoRA           | synthetic        | 555  | 0.674      | 0.782     | 0.184  | 0.562          |
| **C**  | **Image-only, synthetic QLoRA**      | synthetic        | 555  | **0.695**  | **0.801** | **0.232** | **0.618**   |
| **D**  | Multimodal (image + text), synthetic | synthetic        | 555  | 0.683      | 0.784     | 0.220  | 0.595          |
| **E**  | Zero-shot multimodal (no fine-tune)  | synthetic        | 555  | 0.672      | 0.800     | 0.104  | 0.353          |

Config A is reported for reference only — it is evaluated on Eclipse/Mozilla (no injected bug types), so it is not directly comparable to B/C/D/E. The controlled ablation lives in B/C/D/E on the shared 555-sample synthetic test split.

![Ablation metrics](results/figures/ablation_metrics.png)

### Per-bug-type accuracy (= per-severity recall)

Each synthetic bug type maps to exactly one severity, so per-bug-type accuracy equals per-severity recall.

| Bug type          | Severity | B (text) | C (image)   | D (multimodal) | E (zero-shot) |
|-------------------|----------|----------|-------------|----------------|---------------|
| crash_dialog      | blocker  | 1.000    | **1.000**   | 1.000          | 0.802         |
| occlude_element   | critical | 0.810    | **0.905**   | 0.878          | 0.136         |
| overlap_siblings  | major    | 0.633    | 0.760       | 0.640          | **0.903**     |
| wrong_color       | minor    | 0.287    | 0.243       | **0.322**      | 0.008         |
| subtle_offset     | trivial  | 0.014    | 0.000       | 0.014          | 0.003         |

![Per-bug-type accuracy](results/figures/per_bug_type_accuracy.png)

### Ablation findings

1. **Visual-first bugs dominate the gap.** C beats B mostly on `occlude_element` (+9.5 pp) and `overlap_siblings` (+12.7 pp) — bugs that are unambiguous in the screenshot but under-described in the synthetic report.
2. **Multimodal ≈ image-only.** D slightly underperforms C on multiclass (0.595 vs 0.618). Fusing synthetic text with image does not recover additional signal; the text describes what the image already shows.
3. **Subtle visual bugs remain hard.** `subtle_offset` (trivial) is near-zero across all configs — a hard ceiling on fine-grained visual severity discrimination with a 7B VLM.
4. **Fine-tuning is essential.** Zero-shot Qwen2.5-VL-7B (E) collapses to `major` as a default prediction; multiclass accuracy drops to 0.353 vs. 0.618 fine-tuned.

---

## Architecture

**Base model:** `Qwen/Qwen2.5-VL-7B-Instruct` (vision-language transformer).

**Adapter:** QLoRA with 4-bit NF4 base weights, LoRA rank **r=32**, α=64, applied to attention + MLP projections. 3 epochs per config. ~30 GB peak VRAM (single H100).

**5-config ablation design** isolates the contribution of each modality:

| Config | Image | Text | Fine-tuned? | Purpose                                     |
|--------|-------|------|-------------|---------------------------------------------|
| A      | —     | Yes  | Yes         | Real-world text-only baseline (Eclipse/Mozilla) |
| B      | —     | Yes  | Yes         | Text-only on synthetic (controlled baseline) |
| C      | Yes   | —    | Yes         | Image-only (isolate visual signal)           |
| D      | Yes   | Yes  | Yes         | Full multimodal (fusion)                     |
| E      | Yes   | Yes  | No          | Zero-shot Qwen2.5-VL (no-training floor)     |

Training uses HuggingFace `trl.SFTTrainer` with `bitsandbytes` 4-bit quantization; see `src/models/qlora_sft.py`.

---

## Dataset

### Text-only baseline (Config A)
Eclipse/Mozilla bug reports with human-labeled severities, drawn from the SevPredict corpus; BERT sanity-check confirms preprocessing parity. See `configs/data_eclipse.yaml`.

### Multimodal synthetic (Configs B / C / D / E)
- **Source screenshots:** 3k Android UI screenshots filtered from [Rico](http://www.interactionmining.org/rico.html) (view-hierarchy-aware filter).
- **Bug injection:** 5 mutators render a localized visual defect into each screenshot:

  | Mutator          | Visual effect                           | Severity label |
  |------------------|-----------------------------------------|----------------|
  | `crash_dialog`   | ANR / fatal crash dialog overlay        | blocker        |
  | `occlude_element`| Opaque rectangle obscures a UI control  | critical       |
  | `overlap_siblings`| Two siblings rendered at the same bbox | major          |
  | `wrong_color`    | Button/background miscolored            | minor          |
  | `subtle_offset`  | Element translated a few pixels         | trivial        |

- **Synthetic bug reports:** Generated by a separate VLM pass (Qwen2.5-VL zero-shot; see `src/data/generate_reports.py`) paired with each buggy screenshot.
- **Final dataset:** **5,551 image/report/severity triples** (80/10/10 train/val/test split: 4441 / 555 / 555). Test set of 555 samples is shared across B/C/D/E.

See `configs/data_rico.yaml`, `configs/inject_bugs.yaml`, `configs/generate_reports.yaml`.

---

## Reproduction

### 1. Install

```bash
git clone https://github.com/tathadn/visiontriage.git
cd visiontriage
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires CUDA 12+ and ~80 GB VRAM for training, ~8 GB for inference.

### 2. Download data

```bash
# Eclipse/Mozilla bug reports (Config A)
python -m src.data.fetch_eclipse_mozilla --config configs/data_eclipse.yaml

# Rico screenshots (Configs B–E source)
python -m src.data.fetch_rico --config configs/data_rico.yaml

# Inject synthetic bugs + generate reports (builds 5,551-pair dataset)
python -m src.data.inject_bugs      --config configs/inject_bugs.yaml
python -m src.data.generate_reports --config configs/generate_reports.yaml
```

### 3. Train (one per config)

```bash
scripts/run_phase.sh -m src.models.qlora_sft --config configs/sft_text_baseline.yaml  # Config A
scripts/run_phase.sh -m src.models.qlora_sft --config configs/sft_config_b.yaml       # Config B
scripts/run_phase.sh -m src.models.qlora_sft --config configs/sft_config_c.yaml       # Config C
scripts/run_phase.sh -m src.models.qlora_sft --config configs/sft_config_d.yaml       # Config D
```

Each config writes an adapter to `models/<config_name>/` and a metrics JSON to `results/<config_name>.json`.

### 4. Evaluate & reproduce figures

```bash
# Dump per-sample predictions for B/C/D/E on the shared 555-sample test split
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/dump_predictions.py

# McNemar paired test, confusion matrices, ablation chart
.venv/bin/python scripts/mcnemar_test.py
.venv/bin/python scripts/plot_confusion.py
.venv/bin/python scripts/plot_ablation.py
.venv/bin/python scripts/plot_per_bug_type.py
```

Outputs land in `results/` (JSON) and `results/figures/` (PNG).

### 5. Demo

```bash
python demo/app.py   # Gradio UI — upload a screenshot, get a severity prediction
```

---

## Released Artifacts

- **Model (best performer, Config C, image-only):** [huggingface.co/tathadbn/visiontriage-config-c](https://huggingface.co/tathadbn/visiontriage-config-c)
- **Dataset (5,551 multimodal pairs):** [huggingface.co/datasets/tathadbn/visiontriage-multimodal](https://huggingface.co/datasets/tathadbn/visiontriage-multimodal)
- **Code:** [github.com/tathadn/visiontriage](https://github.com/tathadn/visiontriage)

---

## Project Structure

```
configs/        YAML configs for every data-prep and training step
data/           eclipse_mozilla/, rico_screenshots/, injected/, multimodal/
src/data/       data loaders, Rico filter, bug injection, report generation
src/models/     qlora_sft.py (training), generate.py (inference)
scripts/        dump_predictions.py, mcnemar_test.py, plot_*.py, run_phase.sh
results/        per-config metrics JSONs, mcnemar.json, predictions/, figures/
demo/           Gradio app
```

---

## Citation

If you use this work, please cite:

```bibtex
@misc{visiontriage2026,
  title  = {VisionTriage: Multimodal Severity Prediction for UI Bug Reports},
  author = {Debnath, Tathagata},
  year   = {2026},
  url    = {https://github.com/tathadn/visiontriage}
}
```
