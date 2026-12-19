# HackCulture Submission Guide (Fast-Track Checklist)

## 1. Execution Plan (~45–60 mins total)
1. **GitHub (~5 mins)**
   - Create a new public GitHub repo named `EdgeTool-1.5B`.
   - Push this folder (`git init`, `git add .`, `git commit -m "Initial EdgeTool-1.5B release"`, `git push`).
2. **Kaggle Notebook (~25 mins)**
   - Go to Kaggle -> **Create -> New Notebook** -> **File -> Import Notebook** -> upload `notebooks/EdgeTool_1_5B_Kaggle_Train_Eval.ipynb`.
   - In **Notebook Settings**:
     - Accelerator: **GPU T4 x2** (or **GPU P100**)
     - Internet: **On**
   - In **Add-ons -> Secrets**: add `HF_TOKEN` (a Hugging Face **Write** token from https://huggingface.co/settings/tokens).
   - Edit `HF_REPO_ID` in Section 1 to `"<your-hf-username>/EdgeTool-1.5B-LoRA"`.
   - Click **Run All** (or **Save Version -> Save & Run All** so Kaggle generates a public, reproducible run!).
   - Once done, set the Kaggle Notebook visibility to **Public** and copy its URL for **Kaggle Link \***.
3. **Hugging Face (~2 mins)**
   - Verify your model is live at `https://huggingface.co/<your-hf-username>/EdgeTool-1.5B-LoRA`.
   - Copy the URL for **Hugging Face Link \***.
4. **Social Posts (~5 mins)**
   - Post on **LinkedIn** (required) and **X** (optional) using the templates below, and paste the post URLs into the HackCulture form.

---

## 2. Ready-to-Paste HackCulture Form Copy

### Project Title *
`EdgeTool-1.5B: Adaptive On-Device Function-Calling Model (QLoRA)`

### Briefly describe your idea *
EdgeTool-1.5B is a lightweight, 1.5B-parameter open-weights model adapted with 4-bit QLoRA (`Qwen/Qwen2.5-1.5B-Instruct` fine-tuned on `argilla/apigen-function-calling`) to reliably emit strict, schema-validated JSON tool calls on consumer and edge hardware. Small language models often fail in agentic workflows due to conversational filler, markdown wrappers, or hallucinated argument keys. EdgeTool-1.5B solves this with parameter-efficient adaptation across all attention and MLP layers, plus an automated before-vs-after benchmark measuring Strict JSON rate, Valid JSON rate, Tool Name accuracy, and Exact Argument Match.

---

## 3. Social Media Post Templates

### LinkedIn Post (Required)
> Just built and released **EdgeTool-1.5B** for the HackCulture Adaptive Intelligence challenge!
>
> Small 1.5B models are great for on-device and edge AI, but out of the box they often struggle with strict JSON tool calling—adding conversational filler or breaking schemas.
>
> By fine-tuning `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit QLoRA on `argilla/apigen-function-calling` on a free Kaggle GPU, I adapted it into a fast, schema-reliable function-calling assistant—and benchmarked Before vs. After accuracy on Strict JSON, Tool Name Accuracy, and Exact Argument Match.
>
> Check out the open-source release:
> - Hugging Face Model: <YOUR_HF_LINK>
> - Kaggle Notebook: <YOUR_KAGGLE_LINK>
> - GitHub Repo: <YOUR_GITHUB_LINK>
>
> #AI #OpenSource #QLoRA #FunctionCalling #EdgeAI #HackCulture #MachineLearning

### X (Twitter) Post (Optional)
> Built & released EdgeTool-1.5B for @HackCulture — a 4-bit QLoRA fine-tuned Qwen2.5-1.5B model for strict, schema-validated on-device JSON tool calling.
>
> HF Model: <YOUR_HF_LINK>
> Kaggle Notebook: <YOUR_KAGGLE_LINK>
> GitHub: <YOUR_GITHUB_LINK>
>
> #OpenSourceAI #QLoRA #EdgeAI
