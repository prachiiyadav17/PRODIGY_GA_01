import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate text from a local or Hub-hosted GPT-2 checkpoint."
    )
    parser.add_argument(
        "--model",
        default="model_output",
        help="Local checkpoint path or Hugging Face model id.",
    )
    parser.add_argument("--prompt", required=True, help="Prompt used for generation.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=120,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature. Lower is more conservative.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling threshold.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling threshold.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Penalty applied to repeated tokens.",
    )
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=3,
        help="Prevents repeating n-grams of this size.",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Disable sampling and use greedy decoding.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_name = args.model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
    }

    if args.greedy:
        generation_kwargs["do_sample"] = False
    else:
        generation_kwargs.update(
            {
                "do_sample": True,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "repetition_penalty": args.repetition_penalty,
            }
        )

    with torch.no_grad():
        output = model.generate(**inputs, **generation_kwargs)

    text = tokenizer.decode(output[0], skip_special_tokens=True)
    print("\nGenerated text:\n")
    print(text)


if __name__ == "__main__":
    main()
