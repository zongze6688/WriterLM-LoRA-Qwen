import argparse
import json
import math
import random
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_json_list(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}")
    return data


def load_all_data(data_dir: Path) -> List[Dict[str, str]]:
    all_data: List[Dict[str, str]] = []
    for name in ["d1.json", "d2.json"]:
        file_path = data_dir / name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing data file: {file_path}")
        all_data.extend(load_json_list(file_path))
    return all_data


def train_val_split(data: List[Dict[str, str]], val_ratio: float, seed: int):
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    val_size = max(1, int(len(indices) * val_ratio))
    val_idx = set(indices[:val_size])
    train_data = [d for i, d in enumerate(data) if i not in val_idx]
    val_data = [d for i, d in enumerate(data) if i in val_idx]
    return train_data, val_data


class ChatSFTDataset(Dataset):
    def __init__(self, data: List[Dict[str, str]], tokenizer, max_length: int = 2048):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        user = sample["input"]
        assistant = sample["output"]

        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        user_only_text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )

        full = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )
        user_only = self.tokenizer(
            user_only_text,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )

        input_ids = full["input_ids"]
        labels = input_ids.copy()

        user_len = len(user_only["input_ids"])
        labels[:user_len] = [-100] * user_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_fn(batch, pad_token_id: int):
    input_ids = [b["input_ids"] for b in batch]
    labels = [b["labels"] for b in batch]

    max_len = max(x.size(0) for x in input_ids)
    padded_inputs = []
    padded_labels = []
    attention_masks = []

    for inp, lab in zip(input_ids, labels):
        pad_len = max_len - inp.size(0)
        padded_inputs.append(
            torch.cat([inp, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        )
        padded_labels.append(
            torch.cat([lab, torch.full((pad_len,), -100, dtype=torch.long)])
        )
        attention_masks.append(
            torch.cat([torch.ones_like(inp), torch.zeros(pad_len, dtype=torch.long)])
        )

    return {
        "input_ids": torch.stack(padded_inputs),
        "labels": torch.stack(padded_labels),
        "attention_mask": torch.stack(attention_masks),
    }


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Qwen2.5-7B (WriterQwen)")
    parser.add_argument("--model-dir", default="./Qwen/Qwen2.5-7B")
    parser.add_argument("--data-dir", default="./LoRA-WriterQwen/data")
    parser.add_argument("--output-dir", default="./LoRA-WriterQwen/output")
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-every", type=int, default=0, help="Save every N steps (0 to disable)")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_all_data(data_dir)
    train_data, val_data = train_val_split(data, args.val_ratio, args.seed)

    val_path = output_dir / "val_data.json"
    with val_path.open("w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if device in ["mps", "cuda"] else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map=device if device in ["mps", "cuda"] else None,
    )
    if device == "cpu":
        model = model.to(device)

    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = ChatSFTDataset(train_data, tokenizer, max_length=args.max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_data)}")
    print(f"Total steps: {total_steps}")

    model.train()
    global_step = 0
    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss = loss / args.grad_accum
            loss.backward()

            running_loss += loss.item()

            if step % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    print(f"  step {global_step} | loss {running_loss:.4f}")
                    running_loss = 0.0

                if args.save_every and global_step % args.save_every == 0:
                    ckpt_dir = output_dir / f"checkpoint-step-{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(ckpt_dir)

        epoch_dir = output_dir / f"epoch-{epoch + 1}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)

    final_dir = output_dir / "lora_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    print("Training complete.")
    print(f"Adapter saved to: {final_dir}")
    print(f"Validation set saved to: {val_path}")


if __name__ == "__main__":
    main()
