import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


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
    parser = argparse.ArgumentParser(description="Generate text using Qwen2.5-7B + LoRA adapter (WriterQwen)")
    parser.add_argument("--model-dir", default="./Qwen/Qwen2.5-7B")
    parser.add_argument("--adapter-dir", default="./LoRA-WriterQwen/output/lora_adapter")
    parser.add_argument("--prompt", default="", help="Prompt text (if empty, interactive mode)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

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

    if args.prompt:
        output = generate(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
        )
        print(output)
        return

    print("=" * 70)
    print("WriterQwen LoRA interactive mode")
    print("Type 'quit' or 'q' to exit")
    print("=" * 70)

    while True:
        try:
            prompt = input("You: ").strip()
            if prompt.lower() in ["quit", "q", "exit"]:
                print("Bye.")
                break
            if not prompt:
                continue
            output = generate(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                device=device,
            )
            print(f"\nQwen: {output}\n")
        except KeyboardInterrupt:
            print("\nInterrupted. Bye.")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
