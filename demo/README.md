---
title: VisionTriage
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
hardware: t4-medium
license: apache-2.0
models:
  - tathadn/visiontriage-config-c
datasets:
  - tathadn/visiontriage-multimodal
short_description: UI bug severity triage from a screenshot (QLoRA on Qwen2.5-VL-7B)
---

# VisionTriage — Demo

Upload a UI screenshot; get a predicted bug severity from `{blocker, critical, major, minor, trivial}` with confidence.

The model is **Config C** from the [VisionTriage](https://github.com/tathadn/visiontriage) ablation — the image-only QLoRA adapter on Qwen2.5-VL-7B. Config C is the best performer on the held-out synthetic test split: multiclass accuracy 0.618 vs. text-only baseline 0.562 (McNemar p=0.00807). Adding bug-report text on top of the screenshot (Config D) gives no measurable gain, so the demo uses image-only for speed and clarity.

- **Model:** [tathadn/visiontriage-config-c](https://huggingface.co/tathadn/visiontriage-config-c)
- **Dataset:** [tathadn/visiontriage-multimodal](https://huggingface.co/datasets/tathadn/visiontriage-multimodal)
- **Code:** [github.com/tathadn/visiontriage](https://github.com/tathadn/visiontriage)

## Run locally

```bash
pip install -r requirements.txt
python app.py              # local UI on http://localhost:7860
python app.py --share      # public Gradio tunnel
python app.py --eager-load # load the model before launching (avoids a slow first request)
```

First load pulls the 7B base model from the Hub (~15 GB download) and then applies the LoRA adapter from [tathadn/visiontriage-config-c](https://huggingface.co/tathadn/visiontriage-config-c). Expect ~5 GB VRAM usage with 4-bit NF4 quantization.

## How inference works

For each input screenshot, the app runs five forward passes — one per candidate severity word — and softmax-normalizes the sequence log-probabilities. This gives calibrated probabilities across the 5 classes without the ambiguity of free-form generation.

## Limitations

Training distribution is synthetic: 5 deterministic bug mutators applied to Rico Android UI screenshots, with a fixed `bug_type → severity` map. The model is strong on bugs that look like the training distribution (clear visual defects) and weak on subtle ones (pixel-level offsets, nuanced cosmetic issues). See the model card for the full limitation discussion.
