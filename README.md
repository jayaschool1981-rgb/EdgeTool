# EdgeTool-1.5B: Adaptive On-Device Function-Calling Model

Built for **HackCulture — Adaptive Intelligence: Build, Customize & Release Your Model**.

**EdgeTool-1.5B** adapts `Qwen/Qwen2.5-1.5B-Instruct` with **4-bit QLoRA** on `argilla/apigen-function-calling` so a compact 1.5B open-weights model reliably emits strict, schema-validated JSON tool calls suitable for edge and consumer hardware.

## Why EdgeTool-1.5B?
Small 1B–3B models frequently wrap JSON in markdown fences, hallucinate parameter names, or add conversational filler that breaks downstream agent parsers. By adapting all attention and MLP projections with QLoRA (`r=16, alpha=32`) on structured tool-use demonstrations, EdgeTool-1.5B turns a lightweight general model into a reliable function-calling engine.

## Benchmark Results (100 Held-Out Examples from `argilla/apigen-function-calling`)

| Metric | Base `Qwen2.5-1.5B-Instruct` | `EdgeTool-1.5B` (QLoRA) |
|---|---|---|
| **Strict JSON (%)** | 56.0% | **98.0%** |
| **Valid Tool-Call JSON (%)** | 1.0% | **98.0%** |
| **Tool Name Accuracy (%)** | 0.0% | **92.0%** |
| **Exact Argument Match (%)** | 0.0% | **59.0%** |

- **Hugging Face Model**: https://huggingface.co/Ombarvekar/EdgeTool-1.5B-LoRA
- **Kaggle Notebook**: https://www.kaggle.com/code/ombarvekar/edgetool-1-5b-qlora-function-calling

## Repository Structure
- [`notebooks/EdgeTool_1_5B_Kaggle_Train_Eval.ipynb`](notebooks/EdgeTool_1_5B_Kaggle_Train_Eval.ipynb) — End-to-end Kaggle/Colab notebook: data prep, zero-shot baseline eval, QLoRA training, post-training eval, comparison chart, and Hugging Face Hub upload.
- [`src/dataset.py`](src/dataset.py) — ChatML prompt builder and dataset loader/splitter.
- [`src/evaluate.py`](src/evaluate.py) — Strict JSON, valid JSON, tool-name accuracy, and exact-match evaluator.
- [`app.py`](app.py) — Gradio side-by-side demo comparing Base vs. EdgeTool-1.5B.
- [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md) — Step-by-step launch checklist and submission copy.

## Quickstart (Kaggle / Colab)
1. Upload `notebooks/EdgeTool_1_5B_Kaggle_Train_Eval.ipynb` to **Kaggle Notebooks** (enable **GPU T4 x2** or **P100** and **Internet On**) or **Google Colab** (T4 GPU).
2. Set `HF_REPO_ID = "<your-hf-username>/EdgeTool-1.5B-LoRA"` in Section 1 and add `HF_TOKEN` to Kaggle/Colab Secrets.
3. **Run All** (~15–20 minutes end-to-end).

## Local Demo
```bash
pip install -r requirements.txt
ADAPTER_REPO="<your-hf-username>/EdgeTool-1.5B-LoRA" python app.py
```
