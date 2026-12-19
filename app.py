"""Interactive Gradio demo comparing Base Qwen2.5-1.5B vs. EdgeTool-1.5B (QLoRA)."""

from __future__ import annotations

import json
import os
import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dataset import SYSTEM_PROMPT, build_user_prompt
from src.evaluate import parse_tool_calls

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_REPO = os.environ.get("ADAPTER_REPO", "./edgetool-1.5b-lora")

EXAMPLE_TOOLS = json.dumps(
    [
        {
            "name": "get_stock_price",
            "description": "Get the current stock price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker, e.g. AAPL"},
                    "currency": {"type": "string", "description": "Currency code, e.g. USD"},
                },
                "required": ["ticker"],
            },
        },
        {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    ],
    indent=2,
)

_STATE: dict[str, object] = {}


def load_models():
    """Lazy-load tokenizer, base model, and optional LoRA adapter."""
    if "tokenizer" in _STATE:
        return _STATE["tokenizer"], _STATE["model"], _STATE["has_adapter"]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    has_adapter = False
    model = base_model
    if os.path.exists(ADAPTER_REPO) or "/" in ADAPTER_REPO:
        try:
            model = PeftModel.from_pretrained(base_model, ADAPTER_REPO)
            has_adapter = True
        except Exception:
            model = base_model

    model.eval()
    _STATE["tokenizer"] = tokenizer
    _STATE["model"] = model
    _STATE["has_adapter"] = has_adapter
    return tokenizer, model, has_adapter


def _generate(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int = 256) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def run_comparison(query: str, tools_json: str):
    """Run both Base and EdgeTool-1.5B (if adapter loaded) and validate JSON output."""
    try:
        tools_obj = json.loads(tools_json)
    except json.JSONDecodeError as exc:
        return f"Invalid tools JSON: {exc}", "", "Invalid input JSON"

    tokenizer, model, has_adapter = load_models()
    user_prompt = build_user_prompt(query, tools_obj)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    if has_adapter and isinstance(model, PeftModel):
        with model.disable_adapter():
            base_out = _generate(model, tokenizer, messages)
        ft_out = _generate(model, tokenizer, messages)
    else:
        base_out = _generate(model, tokenizer, messages)
        ft_out = "Adapter not found at ADAPTER_REPO. Set ADAPTER_REPO to your HF repo or local adapter folder."

    strict_ok, valid_ok, parsed = parse_tool_calls(ft_out if has_adapter else base_out)
    status = f"Strict JSON: {strict_ok} | Valid Tool Call Schema: {valid_ok}"
    if parsed is not None:
        status += f" | Calls: {len(parsed)}"
    return base_out, ft_out, status


with gr.Blocks(title="EdgeTool-1.5B Demo") as demo:
    gr.Markdown("# EdgeTool-1.5B: Adaptive On-Device Function-Calling Model")
    gr.Markdown("Compare zero-shot **Qwen2.5-1.5B-Instruct** against **EdgeTool-1.5B (QLoRA)**.")

    with gr.Row():
        query_in = gr.Textbox(
            label="User Request",
            value="Check the stock price of NVDA in USD and convert 500 USD to INR.",
            lines=3,
        )
    tools_in = gr.Code(label="Available Tools (JSON)", language="json", value=EXAMPLE_TOOLS)
    run_btn = gr.Button("Run Comparison", variant="primary")

    with gr.Row():
        base_box = gr.Textbox(label="Base Qwen2.5-1.5B Output", lines=8)
        ft_box = gr.Textbox(label="EdgeTool-1.5B (QLoRA) Output", lines=8)
    status_box = gr.Textbox(label="Schema Validation Status", interactive=False)

    run_btn.click(run_comparison, inputs=[query_in, tools_in], outputs=[base_box, ft_box, status_box])


if __name__ == "__main__":
    demo.launch()
