import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_val_data(val_path: Path):
    with val_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Validation data should be a list")
    return data


def generate(model, tokenizer, prompt, max_new_tokens=256, temperature=0.7, top_p=0.9, device="cpu"):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "assistant" in response:
        response = response.split("assistant\n")[-1].strip()
    else:
        response = response.replace(text, "").strip()
    return response


def main():
    parser = argparse.ArgumentParser(description="Validate LoRA adapter on Qwen2.5-7B (WriterQwen)")
    parser.add_argument("--model-dir", default="./Qwen/Qwen2.5-7B")
    parser.add_argument("--adapter-dir", default="./LoRA-WriterQwen/output/lora_adapter")
    parser.add_argument("--val-data", default="./LoRA-WriterQwen/output/val_data.json")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0, help="Limit number of samples (0 means all)")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    val_path = Path(args.val_data)
    if not val_path.exists():
        raise FileNotFoundError(f"Validation file not found: {val_path}")

    val_data = load_val_data(val_path)
    if args.limit and args.limit > 0:
        val_data = val_data[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if device in ["mps", "cuda"] else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map=device if device in ["mps", "cuda"] else None,
    )
    if device == "cpu":
        base = base.to(device)

    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()

    for i, sample in enumerate(val_data, start=1):
        prompt = sample["input"]
        expected = sample["output"]
        output = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
        )

        print("=" * 70)
        print(f"Sample {i}")
        print("[Input]")
        print(prompt)
        print("\n[Expected]")
        print(expected)
        print("\n[Model Output]")
        print(output)
        print()


if __name__ == "__main__":
    main()
