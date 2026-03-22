# PromptForge: Fine-Tuned GPT-2 Text Generator

This project trains a GPT-2 language model on your own text data and exposes a minimal web UI that is ready to deploy on Vercel.

The workflow is split intentionally:

1. Fine-tune GPT-2 locally or in Google Colab.
2. Push the trained checkpoint to Hugging Face Hub.
3. Deploy the static UI plus serverless API on Vercel.

That separation matters because Vercel is a good place to host the frontend and an API proxy, but it is not the right place to fine-tune or directly serve a full GPT-2 checkpoint from scratch.

## References

- Hugging Face text generation guide: https://huggingface.co/blog/how-to-generate
- Colab reference notebook: https://colab.research.google.com/drive/15qBZx5y9rdaQSyWpsreMDnTiZ5IlN0zD?usp=sharing
- Hugging Face causal language modeling docs: https://huggingface.co/docs/transformers/tasks/language_modeling

## Project Structure

- `training/train.py`: fine-tunes `gpt2` on a custom text or JSONL dataset.
- `training/generate.py`: runs local generation from a saved checkpoint or Hugging Face model id.
- `training/data/sample_prompts.jsonl`: example prompt/completion dataset.
- `index.html`, `styles.css`, `script.js`: minimal frontend UI.
- `api/generate.js`: Vercel serverless function that calls Hugging Face Inference API.
- `.env.example`: required deployment environment variables.

## 1. Install Dependencies

Use Python 3.10+ if possible.

```bash
pip install -r training/requirements.txt
```

## 2. Prepare a Dataset

You can train on either:

- Plain text: one example per paragraph, separated by blank lines.
- JSONL or JSON: each item should have either a `text` field or a `prompt` + `completion` pair.

Example JSONL record:

```json
{"prompt":"Prompt: Write a moody city intro.\nCompletion:","completion":" Neon rain painted the sidewalks before the first train arrived."}
```

Use the included sample file at `training/data/sample_prompts.jsonl` as a template.

## 3. Fine-Tune GPT-2

Basic run:

```bash
python training/train.py --dataset training/data/sample_prompts.jsonl --output-dir model_output
```

Typical Colab or GPU run:

```bash
python training/train.py ^
  --dataset training/data/sample_prompts.jsonl ^
  --output-dir model_output ^
  --epochs 4 ^
  --batch-size 2 ^
  --grad-accum 8 ^
  --block-size 256
```

What the training script does:

- Loads `gpt2` and its tokenizer.
- Converts your dataset into causal language modeling examples.
- Fine-tunes with the Hugging Face `Trainer`.
- Saves the model and tokenizer to `model_output/`.

## 4. Test Generation Locally

```bash
python training/generate.py --model model_output --prompt "Prompt: Write a cinematic opening line.\nCompletion:"
```

You can also point `--model` to a Hugging Face repo id after upload.

## 5. Push the Model to Hugging Face Hub

Login first:

```bash
huggingface-cli login
```

Then train and push in one step:

```bash
python training/train.py ^
  --dataset training/data/sample_prompts.jsonl ^
  --output-dir model_output ^
  --push-to-hub ^
  --hub-model-id your-username/your-gpt2-model
```

## 6. Deploy to Vercel

Create Vercel environment variables from `.env.example`:

- `HF_API_TOKEN`: a Hugging Face access token with permission to read your model.
- `HF_MODEL_ID`: your fine-tuned model id, for example `your-username/your-gpt2-model`.

Then deploy:

```bash
vercel
```

The frontend will call `/api/generate`, and the serverless function will forward prompt requests to Hugging Face Inference API.

## Vercel Deploy Structure

- Root files are deployment-safe: static frontend plus Node serverless API.
- Training code is isolated inside `training/` and is not part of the runtime path.
- `vercel.json` explicitly tells Vercel to build only static assets and `api/*.js`.

## Notes on Vercel Readiness

- Training does not happen on Vercel.
- The deployed app does not bundle GPT-2 weights directly.
- This keeps the app small, fast to ship, and practical for serverless hosting.

## Example Prompts

- `Prompt: Write a short horror intro.\nCompletion:`
- `Prompt: Describe an old library in a poetic voice.\nCompletion:`
- `Prompt: Draft a startup tagline for a solar bicycle.\nCompletion:`
