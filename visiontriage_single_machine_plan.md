# VisionTriage: Single-Machine Implementation Plan

## Hardware Assumption

One machine with a single H100 (80 GB VRAM). All tasks — inference, data generation, training, evaluation — run sequentially on the same GPU. No scp transfers, no cross-machine coordination.

**Key constraint:** You cannot run 4-bit inference and bf16 training simultaneously. Every phase must fully release GPU memory before the next begins.

---

## VRAM Budget by Phase

| Phase | Mode | Estimated VRAM | Notes |
|-------|------|----------------|-------|
| Zero-shot eval | 4-bit inference | ~6 GB | Qwen2.5-VL-7B quantized |
| Synthetic data gen | 4-bit inference | ~6 GB | Same model, generation mode |
| BERT sanity check | bf16 fine-tune | ~4 GB | BERT-base is tiny |
| QLoRA SFT | bf16 + LoRA | ~30 GB | Rank 32, all attn+MLP |
| QLoRA DPO (optional) | bf16 + LoRA | ~35 GB | Same as CodeQ DPO |
| Final eval (merged) | 4-bit inference | ~6 GB | Merged LoRA adapter |
| Gradio demo | 4-bit inference | ~6 GB | Lightweight serve |

No phase exceeds 35 GB → single H100 is never memory-bottlenecked.

---

## Revised Timeline (18 days → same total, sequential)

### Phase 1: Text-Only Baseline (Days 1–5)

**Day 1 — Data prep (CPU-only)**
- Download Eclipse/Mozilla from HuggingFace (`AliArshad/Bugzilla_Eclipse_Bug_Reports_Dataset`)
- Parse into unified format: `{bug_id, summary, description, severity, component, product}`
- Apply standard binary grouping: Severe = {blocker, critical, major}, Non-Severe = {minor, trivial}
- Exclude "normal" and "enhancement"
- Replicate exact SevPredict preprocessing and train/test split
- Save as HuggingFace Dataset to `data/eclipse_mozilla/`

**Day 2 — Zero-shot baseline (4-bit, ~6 GB)**
- Load Qwen2.5-VL-7B-Instruct in 4-bit (bitsandbytes)
- Run zero-shot severity classification on Eclipse/Mozilla test set (text-only mode)
- Log: accuracy, precision, recall, F1, MCC → `results/zeroshot_text.json`
- **Kill process, free GPU** before next step

**Day 3 — BERT sanity check (bf16, ~4 GB)**
- Fine-tune BERT-base on same Eclipse/Mozilla binary task (3 epochs, lr 2e-5)
- Compare to published BERT-SBR numbers to validate preprocessing
- If numbers match within ~1% → preprocessing is correct
- **Kill process, free GPU**

**Days 4–5 — QLoRA text-only fine-tune (bf16 + LoRA, ~30 GB)**
- Fine-tune Qwen2.5-VL text encoder with QLoRA on Eclipse/Mozilla severity task
- Config: rank=32, alpha=64, target=all attn+MLP, lr=2e-5, 3 epochs, effective batch 8
- Pin TRL to 0.29.1, use Fp32LogitsDPOTrainer pattern if NaN appears
- Evaluate on held-out test set → `results/textonly_baseline.json`
- **Save adapter** to `models/text_baseline_lora/`
- **Target:** Match or beat SevPredict on binary accuracy and MCC
- **Kill process, free GPU**

**Deliverable:** Text-only results table directly comparable to published literature.

---

### Phase 2: Multimodal Dataset Construction (Days 6–10)

**Day 6 — Rico download & filtering (CPU-only)**
- Download Rico from HuggingFace (`Voxel51/rico`)
- Filter for screenshots with >5 interactive elements (forms, lists, nav bars)
- Target: 2,000–3,000 base screenshots → `data/rico_screenshots/`

**Days 7–8 — Bug injection pipeline (CPU-only)**
- Build `src/data/inject_bugs.py`:
  - Input: clean Rico screenshot + view hierarchy JSON
  - Randomly select bug type from taxonomy
  - Apply Pillow/PIL manipulation at element boundaries (not random pixels)
  - Assign deterministic severity from bug type mapping:

    | Bug Type | Severity |
    |----------|----------|
    | Crash dialog / stack trace overlay | blocker |
    | Element fully occluded / data loss | critical |
    | Overlapping text / misaligned layout / broken nav | major |
    | Wrong color / font inconsistency / minor spacing | minor |
    | Cosmetic only (subtle shadow, 1px off) | trivial |

  - Output per sample: `original.png`, `buggy.png`, `metadata.json`
- Target: 5,000–8,000 injected screenshots
- Manual review 150–200 samples as gold standard

**Days 9–10 — Synthetic text generation (4-bit, ~6 GB)**
- Load Qwen2.5-VL-7B in 4-bit
- For each buggy screenshot, generate Bugzilla-style report:
  - Prompt: "You are a QA engineer. Given this screenshot of a buggy mobile app, write a Bugzilla-style bug report with: summary (1 line), steps to reproduce, actual behavior, expected behavior."
- Also generate zero-shot severity predictions (Config E baseline)
- Save: `data/multimodal/{train,val,test}/` with 80/10/10 stratified split
- **Enforce app-level split:** no Rico app in both train and test
- **Kill process, free GPU**

**Deliverable:** 5K–8K multimodal pairs (screenshot + text + severity + component + bug type) in HuggingFace Dataset format.

---

### Phase 3: Multimodal Fine-Tuning & Ablation (Days 11–15)

All training runs are sequential on the same GPU. Each run: load → train → save adapter → kill process.

**Day 11 — Config B: Text-only on synthetic data (~30 GB)**
- QLoRA fine-tune Qwen2.5-VL (text-only input) on multimodal dataset text descriptions
- Same hyperparams as Day 4–5
- Save adapter → `models/config_b_text_synthetic/`

**Day 12 — Config C: Image-only (~30 GB)**
- QLoRA fine-tune Qwen2.5-VL (image-only input) on multimodal dataset screenshots
- Save adapter → `models/config_c_image_only/`

**Days 13–14 — Config D: Full multimodal (~30 GB)**
- QLoRA fine-tune Qwen2.5-VL (screenshot + text input) on multimodal dataset
- This is the main model — give it extra care:
  - Monitor loss curves on W&B
  - Early stopping on val loss (patience=3)
  - Save best checkpoint
- Save adapter → `models/config_d_multimodal/`

**Day 15 (optional) — DPO refinement (~35 GB)**
- If Config D results justify it, collect preference pairs (same MCTS+DPO paradigm as CodeQ)
- Otherwise skip and move to evaluation

**Deliverable:** 4 trained adapters (Configs A–D) + zero-shot results (Config E).

---

### Phase 4: Evaluation & Packaging (Days 16–18)

**Day 16 — Unified evaluation (4-bit inference, ~6 GB per run)**

Run each config sequentially: merge LoRA → load 4-bit → evaluate → kill → next.

```
for config in [A, B, C, D, E]:
    merge_lora(config)          # if applicable
    load_4bit(merged_model)
    evaluate(test_set)          # appropriate test set per config
    save_results(config)
    torch.cuda.empty_cache()
    gc.collect()
```

Metrics per config:

| Metric | Configs | Purpose |
|--------|---------|---------|
| Accuracy (binary) | A vs. SevPredict | Standard benchmark |
| Accuracy (multi-class) | B, C, D, E | Ablation |
| Precision / Recall / F1 | All | Per-class |
| MCC | A vs. SevPredict | Published comparison |
| Composite Triage Score | D, E | 0.3×sev + 0.25×comp + 0.2×bugtype + 0.15×rootcause + 0.1×fix |
| BERTScore | D, E | Semantic quality |
| **Delta (D − B)** | D vs. B | **Headline: marginal gain from screenshots** |

Generate:
- Severity confusion matrices (binary + multi-class)
- Per-bug-type accuracy breakdown
- Ablation bar chart (text-only vs. image-only vs. multimodal)
- Error analysis: 20 worst failures categorized
- McNemar's test: text-only vs. multimodal statistical significance

**Days 17–18 — Packaging**
- Comprehensive README with architecture diagram and results tables
- HuggingFace model card (adapter) + dataset card (multimodal bug triage dataset)
- Gradio demo: upload screenshot + paste description → structured triage JSON
- W&B experiment links
- `git push` to `github.com/tathadn/visiontriage`
- LinkedIn post draft

---

## Single-Machine Workflow Discipline

Since everything shares one GPU, follow these rules strictly:

1. **Always kill the previous process before starting the next.** Never leave a model loaded in background.
2. **Explicit memory cleanup between phases:**
   ```python
   del model, tokenizer
   torch.cuda.empty_cache()
   gc.collect()
   # Verify: torch.cuda.memory_allocated() should be ~0
   ```
3. **Use a launcher script** (`scripts/run_phase.sh`) that wraps each phase with cleanup:
   ```bash
   #!/bin/bash
   set -e
   echo "=== Starting: $1 ==="
   python "$@"
   echo "=== Completed: $1 ==="
   # Python process exits → GPU memory auto-released
   ```
4. **Never use `&` or background processes** for GPU tasks. Strictly sequential.
5. **Checkpoint aggressively.** If a training run crashes at epoch 2/3, you should be able to resume from the epoch-2 checkpoint without restarting from scratch.

---

## Directory Structure (unchanged)

```
visiontriage/
├── configs/
│   ├── sft_config.yaml
│   ├── dpo_config.yaml
│   └── eval_config.yaml
├── src/
│   ├── data/
│   │   ├── download_eclipse.py
│   │   ├── preprocess_text.py
│   │   ├── inject_bugs.py
│   │   ├── generate_reports.py
│   │   └── build_dataset.py
│   ├── models/
│   │   ├── text_baseline.py
│   │   ├── multimodal_sft.py
│   │   └── merge_lora.py
│   ├── evaluate.py
│   ├── ablation.py
│   └── utils.py
├── scripts/
│   ├── run_phase.sh            # Generic phase launcher with cleanup
│   ├── train_text_baseline.sh
│   ├── train_multimodal.sh
│   └── evaluate_all.sh
├── data/
│   ├── eclipse_mozilla/
│   ├── rico_screenshots/
│   ├── multimodal/
│   └── preferences/
├── models/                      # Adapters + merged weights (NOT in git)
├── results/
├── demo/
│   └── app.py
├── content/
│   └── linkedin_visiontriage.md
├── tests/
├── CLAUDE.md
└── README.md
```

---

## Key Differences from Two-Machine Plan

| Aspect | Two-Machine | Single-Machine |
|--------|-------------|----------------|
| Parallelism | Inference on A while training on B | Strictly sequential |
| Transfer | scp adapters between machines | Local filesystem, no transfer |
| VRAM contention | None (separate GPUs) | Must fully release between phases |
| Timeline | Some overlap possible | Same 18 days, no overlap |
| Complexity | Coordination overhead (sync scripts) | Simpler — one machine, one process |
| Risk | Network/scp failures | Single point of failure — checkpoint often |

---

## Risk Mitigation (Single-Machine Additions)

| Risk | Mitigation |
|------|------------|
| OOM during training | Peak is ~35 GB (DPO). Single H100 has 80 GB — large margin. If issues: reduce batch size. |
| Forgetting to free GPU | Use `run_phase.sh` wrapper so each Python process fully exits. |
| Long sequential wall time | CPU tasks (data prep, bug injection) don't need GPU — interleave them if needed. |
| Training crash mid-epoch | Save checkpoints every epoch + `resume_from_checkpoint` flag in trainer. |
| All other risks | Same as original plan — see Section 7 of original document. |
