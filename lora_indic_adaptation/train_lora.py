import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import math
import time
import json
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from data_module import SubtitleInstructionDataset, collate_fn

def train():
    model_path = '/Users/pranavthobhani/.cache/huggingface/hub/models--NAKSTStudio--chess-gemma-commentary/snapshots/213c50a408d640c1c20abc8d298c8929534487f6'
    output_dir = '/Users/pranavthobhani/Research/lora_indic_adaptation/outputs/gemma3_lora_indic'
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"--- Training LoRA Adapter on Gemma 3 ---")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    
    print("Loading datasets (max_length=64)...")
    train_dataset = SubtitleInstructionDataset(
        split='train',
        max_samples=1000,
        max_length=64,
        tokenizer_path=model_path
    )
    val_dataset = SubtitleInstructionDataset(
        split='validation',
        max_samples=100,
        max_length=64,
        tokenizer_path=model_path
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id=pad_id)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_token_id=pad_id)
    )

    print("Loading base model in bfloat16...")
    base_model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device)
    
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=['q_proj', 'v_proj']
    )
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()

    max_steps = 120
    grad_accum_steps = 4
    learning_rate = 5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=10,
        num_training_steps=max_steps
    )

    history = []
    accum_loss = 0.0
    valid_step_count = 0
    start_time = time.time()

    def evaluate():
        model.eval()
        total_val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss_val = outputs.loss.item()
                if not math.isnan(loss_val) and not math.isinf(loss_val):
                    total_val_loss += loss_val
                    val_count += 1
                if val_count >= 20:
                    break
        model.train()
        avg_loss = total_val_loss / max(1, val_count) if val_count > 0 else 0.0
        ppl = math.exp(min(avg_loss, 20))
        return avg_loss, ppl

    val_loss, val_ppl = evaluate()
    print(f"Step 0 (Zero-shot baseline) | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")
    history.append({'step': 0, 'train_loss': None, 'val_loss': val_loss, 'val_ppl': val_ppl})

    optimizer.zero_grad()
    data_iter = iter(train_loader)

    print(f"Starting training: {max_steps} steps...")
    
    for step in range(1, max_steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / grad_accum_steps
        loss.backward()
        
        cur_loss = outputs.loss.item()
        if not math.isnan(cur_loss) and not math.isinf(cur_loss):
            accum_loss += cur_loss
            valid_step_count += 1

        if step % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            if device.type == 'mps':
                torch.mps.empty_cache()

        if step % 20 == 0:
            avg_train_loss = accum_loss / max(1, valid_step_count)
            accum_loss = 0.0
            valid_step_count = 0
            val_loss, val_ppl = evaluate()
            elapsed = time.time() - start_time
            print(f"Step {step:3d}/{max_steps} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} | Time: {elapsed:.1f}s")
            history.append({
                'step': step,
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'val_ppl': val_ppl,
                'elapsed_s': elapsed
            })

    print(f"Saving fine-tuned LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print("LoRA training successfully finished!")
    return history

if __name__ == '__main__':
    train()
