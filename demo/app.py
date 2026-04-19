"""VisionTriage — Gradio demo for Config C (image-only QLoRA on Qwen2.5-VL-7B).

Loads the LoRA adapter directly from the Hugging Face Hub so the same file
runs locally and on Hugging Face Spaces.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import gradio as gr
import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
ADAPTER = "tathadn/visiontriage-config-c"
SEVERITIES = ["blocker", "critical", "major", "minor", "trivial"]

PROMPT = (
    "What is the severity of the bug shown in this screenshot? "
    "Answer with one of: blocker, critical, major, minor, trivial."
)

SEVERITY_NOTES: dict[str, str] = {
    "blocker":  "App-breaking defect (e.g., crash dialog or fatal overlay). The user cannot continue — must be fixed immediately.",
    "critical": "Interactive controls obscured or inaccessible (e.g., opaque overlay over a button). Blocks the primary user flow without crashing.",
    "major":    "Notable rendering defect (e.g., overlapping sibling views at the same position). Usable with friction; the UI is visibly broken.",
    "minor":    "Cosmetic defect (e.g., wrong button/background color). The interface is fully usable; the issue is visible but non-functional.",
    "trivial":  "Subtle visual issue (e.g., element offset by a few pixels). Low user impact; polish item.",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("visiontriage.demo")

_model: PeftModel | None = None
_processor: AutoProcessor | None = None


def load_model() -> tuple[PeftModel, AutoProcessor]:
    global _model, _processor
    if _model is not None and _processor is not None:
        return _model, _processor

    logger.info("Loading processor: %s", BASE_MODEL)
    _processor = AutoProcessor.from_pretrained(BASE_MODEL)

    logger.info("Loading 4-bit base model: %s", BASE_MODEL)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    logger.info("Attaching LoRA adapter: %s", ADAPTER)
    _model = PeftModel.from_pretrained(base, ADAPTER)
    _model.eval()
    logger.info("Model ready on device: %s", next(_model.parameters()).device)
    return _model, _processor


@torch.inference_mode()
def score_severities(image: Image.Image) -> dict[str, float]:
    """Score each of the 5 severity words as a continuation of the prompt and softmax-normalize."""
    model, processor = load_model()
    tokenizer = processor.tokenizer

    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}],
    }]
    prefix_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix_inputs = processor(text=[prefix_text], images=[image], return_tensors="pt").to(model.device)
    prefix_len = prefix_inputs.input_ids.shape[1]

    image_kwargs = {k: v for k, v in prefix_inputs.items() if k not in ("input_ids", "attention_mask")}

    logprobs: list[float] = []
    for sev in SEVERITIES:
        sev_ids = tokenizer(sev, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        input_ids = torch.cat([prefix_inputs.input_ids, sev_ids], dim=1)
        attention_mask = torch.cat([prefix_inputs.attention_mask, torch.ones_like(sev_ids)], dim=1)

        out = model(input_ids=input_ids, attention_mask=attention_mask, **image_kwargs)
        logits = out.logits[0]

        target = sev_ids[0]
        pred_logits = logits[prefix_len - 1 : input_ids.shape[1] - 1]
        token_logprobs = torch.log_softmax(pred_logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        logprobs.append(token_logprobs.sum().item())

    probs = torch.softmax(torch.tensor(logprobs), dim=0).tolist()
    return dict(zip(SEVERITIES, probs))


def predict(image: Image.Image | None, description: str | None) -> tuple[dict[str, float], str]:
    if image is None:
        return {}, "Please upload a screenshot to predict severity."

    if image.mode != "RGB":
        image = image.convert("RGB")

    probs = score_severities(image)
    top_sev, top_conf = max(probs.items(), key=lambda kv: kv[1])

    explanation = (
        f"**Predicted severity: `{top_sev}`**  \n"
        f"Confidence: {top_conf:.1%}\n\n"
        f"{SEVERITY_NOTES[top_sev]}"
    )
    if description and description.strip():
        explanation += (
            "\n\n*Note: Config C is image-only — the bug-report text you provided is not used. "
            "Use the Config D multimodal variant for text fusion.*"
        )
    return probs, explanation


def build_interface(examples: list[list]) -> gr.Blocks:
    with gr.Blocks(title="VisionTriage — UI Bug Severity Triage", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# VisionTriage\n"
            "Upload a UI screenshot and get a predicted bug severity "
            "(`blocker` / `critical` / `major` / `minor` / `trivial`) with confidence.\n\n"
            "Model: QLoRA adapter on **Qwen2.5-VL-7B**, fine-tuned on 5,551 synthetic UI-bug screenshots — "
            "the image-only **Config C**, the best performer in the 5-config ablation.\n\n"
            "- Model card: [tathadn/visiontriage-config-c](https://huggingface.co/tathadn/visiontriage-config-c)  \n"
            "- Dataset: [tathadn/visiontriage-multimodal](https://huggingface.co/datasets/tathadn/visiontriage-multimodal)  \n"
            "- Code: [github.com/tathadn/visiontriage](https://github.com/tathadn/visiontriage)"
        )
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="Screenshot", type="pil", sources=["upload", "clipboard"], height=480)
                description = gr.Textbox(
                    label="Bug description (optional — ignored by Config C)",
                    placeholder="Optional free-text description. Config C is image-only; for text fusion use Config D.",
                    lines=3,
                )
                submit = gr.Button("Predict severity", variant="primary")
            with gr.Column(scale=1):
                probs = gr.Label(label="Severity probabilities", num_top_classes=5)
                explanation = gr.Markdown()

        submit.click(fn=predict, inputs=[image, description], outputs=[probs, explanation])

        if examples:
            gr.Examples(examples=examples, inputs=[image, description], label="Example screenshots")

        gr.Markdown(
            "---\n"
            "Built on [Rico](http://www.interactionmining.org/rico.html) Android UI screenshots with "
            "5 deterministic bug mutators (crash_dialog, occlude_element, overlap_siblings, wrong_color, "
            "subtle_offset) mapped to the 5 severity classes. See the repo for the full ablation and "
            "McNemar significance results."
        )
    return demo


def gather_examples() -> list[list]:
    examples_dir = Path(__file__).parent / "examples"
    wanted = ["crash_dialog.png", "overlap_siblings.png", "wrong_color.png"]
    return [[str(examples_dir / name), ""] for name in wanted if (examples_dir / name).exists()]


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionTriage Gradio demo.")
    parser.add_argument("--share", action="store_true", help="Expose a public Gradio link.")
    parser.add_argument("--server-name", default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=int(os.environ.get("PORT", "7860")))
    parser.add_argument("--eager-load", action="store_true",
                        help="Load the model before launching (default: lazy on first request).")
    args = parser.parse_args()

    if args.eager_load or os.environ.get("SPACE_ID"):
        load_model()

    demo = build_interface(gather_examples())
    demo.queue(max_size=8).launch(
        share=args.share,
        server_name=args.server_name,
        server_port=args.server_port,
    )


if __name__ == "__main__":
    main()
