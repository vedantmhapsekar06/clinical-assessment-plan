"""LoRA fine-tuning of BioGPT. A plain loop, so it does not depend on Trainer versions."""
import json
import math
import os
import random
import time

import torch

from textprep import MAX_TARGET, encode_prompt

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])


def encode_example(tokenizer, ex):
    target = tokenizer.encode(ex["target"], add_special_tokens=False)
    # A cut-off target gets no end token, so the model never learns to stop mid-sentence.
    target = target + [tokenizer.eos_token_id] if len(target) < MAX_TARGET else target[:MAX_TARGET]
    prompt = encode_prompt(tokenizer, ex["note"])
    return {"ids": prompt + target, "labels": [-100] * len(prompt) + target}


def collate(batch, pad_id):
    width = max(len(b["ids"]) for b in batch)
    pad = lambda seq, value: seq + [value] * (width - len(seq))
    return {
        "input_ids": torch.tensor([pad(b["ids"], pad_id) for b in batch]),
        "attention_mask": torch.tensor([pad([1] * len(b["ids"]), 0) for b in batch]),
        "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
    }


def loss_sum(model, batch, device):
    """Summed next-token loss and token count, over the plan only."""
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    gold = batch["labels"][:, 1:]
    keep = gold != -100
    return torch.nn.functional.cross_entropy(logits[:, :-1][keep].float(), gold[keep], reduction="sum"), keep.sum()


@torch.no_grad()
def valid_loss(model, data, pad_id, device, batch_size):
    model.eval()
    total = count = 0
    for i in range(0, len(data), batch_size):
        loss, n = loss_sum(model, collate(data[i:i + batch_size], pad_id), device)
        total, count = total + loss.item(), count + n.item()
    return total / count


def fit(model, tokenizer, train, valid, out_dir, epochs=10, batch_size=4, accumulate=2,
        lr=2e-4, patience=2, seed=13, device=None):
    """Train the adapter and keep the epoch with the lowest validation loss."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)
    pad_id = tokenizer.pad_token_id
    train = [encode_example(tokenizer, e) for e in train]
    valid = [encode_example(tokenizer, e) for e in valid]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(train) / (batch_size * accumulate))
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    history, best, stale = [], float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        began, total, count = time.time(), 0.0, 0
        # Group similar lengths to waste less padding, then shuffle the batches.
        order = sorted(range(len(train)), key=lambda i: len(train[i]["ids"]) + random.random() * 100)
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        random.shuffle(batches)
        for start in range(0, len(batches), accumulate):
            group = [collate([train[i] for i in b], pad_id) for b in batches[start:start + accumulate]]
            tokens = sum((g["labels"][:, 1:] != -100).sum().item() for g in group)
            for g in group:
                loss, _ = loss_sum(model, g, device)
                scaler.scale(loss / tokens).backward()
                total += loss.item()
            count += tokens
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
        val = valid_loss(model, valid, pad_id, device, batch_size)
        history.append({"epoch": epoch, "train_loss": round(total / count, 4), "valid_loss": round(val, 4),
                        "seconds": round(time.time() - began)})
        print(history[-1], flush=True)
        if val < best:
            best, stale = val, 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        else:
            stale += 1
            if stale >= patience:
                print("Validation loss stopped improving; keeping the best epoch.")
                break
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    return history


@torch.no_grad()
def generate(model, tokenizer, notes, batch_size=4, max_new_tokens=MAX_TARGET):
    model.eval()
    device = next(model.parameters()).device
    prompts = [encode_prompt(tokenizer, n) for n in notes]
    order, out = sorted(range(len(notes)), key=lambda i: len(prompts[i])), [""] * len(notes)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in idx])
        mask = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx])
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            result = model.generate(
                input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=max_new_tokens,
                num_beams=1, do_sample=False, no_repeat_ngram_size=5,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        for i, seq in zip(idx, result):
            out[i] = tokenizer.decode(seq[width:], skip_special_tokens=True).strip()
    return out
