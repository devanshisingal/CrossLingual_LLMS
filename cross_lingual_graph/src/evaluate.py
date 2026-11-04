"""
Perplexity Evaluation for Cross-Lingual Modeling (Gujarati and English).
"""
import math
import torch
import torch.nn as nn

def compute_ppl(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            logits, loss = model(input_ids, labels=labels)
            if loss is not None and not math.isnan(loss.item()):
                num_valid = (labels != -100).sum().item()
                total_loss += loss.item() * num_valid
                total_tokens += num_valid

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20))
    return avg_loss, ppl
