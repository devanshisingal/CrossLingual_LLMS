import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer

class SubtitleInstructionDataset(Dataset):
    """
    Constructs clean few-shot instruction samples for English <-> Gujarati subtitle translation.
    Labels are masked (-100) for prompt tokens so loss is strictly computed on target tokens.
    """
    def __init__(self, split='train', max_samples=1500, max_length=64, tokenizer_path=None):
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        raw_ds = load_dataset('Helsinki-NLP/opus-100', 'en-gu', split=split)
        
        self.samples = []
        count = 0
        for item in raw_ds:
            en = item['translation'].get('en', '').strip()
            gu = item['translation'].get('gu', '').strip()
            
            # Short dialogue / subtitle lines (3 to 20 words)
            if 3 <= len(en.split()) <= 20 and 3 <= len(gu.split()) <= 20:
                prompt_en2gu = f"English: {en} -> Gujarati:"
                target_gu = f" {gu}"
                self.samples.append((prompt_en2gu, target_gu))
                count += 1
                
                prompt_gu2en = f"Gujarati: {gu} -> English:"
                target_en = f" {en}"
                self.samples.append((prompt_gu2en, target_en))
                count += 1
                
                if count >= max_samples:
                    break

        print(f"Prepared {len(self.samples)} valid subtitle dialogue samples for {split} split.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        prompt, target = self.samples[idx]
        
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        target_ids = self.tokenizer.encode(target, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        
        # Ensure target is not fully truncated
        total_len = len(prompt_ids) + len(target_ids)
        if total_len > self.max_length:
            excess = total_len - self.max_length
            if excess < len(prompt_ids) - 4:
                prompt_ids = prompt_ids[:-excess]
            else:
                prompt_ids = prompt_ids[:10]
                target_ids = target_ids[:self.max_length - 10]
                
        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        attention_mask = [1] * len(input_ids)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }

def collate_fn(batch, pad_token_id=0):
    max_len = max(x['input_ids'].size(0) for x in batch)
    
    batch_input_ids = []
    batch_attention_mask = []
    batch_labels = []
    
    for x in batch:
        pad_len = max_len - x['input_ids'].size(0)
        
        input_ids = torch.cat([x['input_ids'], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        attention_mask = torch.cat([x['attention_mask'], torch.zeros(pad_len, dtype=torch.long)])
        labels = torch.cat([x['labels'], torch.full((pad_len,), -100, dtype=torch.long)])
        
        batch_input_ids.append(input_ids)
        batch_attention_mask.append(attention_mask)
        batch_labels.append(labels)
        
    return {
        'input_ids': torch.stack(batch_input_ids),
        'attention_mask': torch.stack(batch_attention_mask),
        'labels': torch.stack(batch_labels)
    }
