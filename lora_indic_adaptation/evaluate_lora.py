import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset

def evaluate_generation():
    base_model_path = '/Users/pranavthobhani/.cache/huggingface/hub/models--NAKSTStudio--chess-gemma-commentary/snapshots/213c50a408d640c1c20abc8d298c8929534487f6'
    lora_adapter_path = '/Users/pranavthobhani/Research/lora_indic_adaptation/outputs/gemma3_lora_indic'
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    print("--- Evaluating Base Model vs. LoRA-Adapted Model on Indic Subtitles ---")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    raw_ds = load_dataset('Helsinki-NLP/opus-100', 'en-gu', split='test')
    test_pairs = []
    for item in raw_ds:
        en = item['translation'].get('en', '').strip()
        gu = item['translation'].get('gu', '').strip()
        if 4 <= len(en.split()) <= 15 and 4 <= len(gu.split()) <= 15:
            test_pairs.append({'en': en, 'gu': gu})
            if len(test_pairs) >= 5:
                break
                
    print(f"Selected {len(test_pairs)} test subtitle dialogue pairs.")

    print("\n[1/2] Generating with Zero-Shot Base Model...")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=torch.bfloat16).to(device)
    base_model.eval()

    base_results = []
    for pair in test_pairs:
        prompt = f"English: {pair['en']} -> Gujarati:"
        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = base_model.generate(
                **inputs,
                max_new_tokens=25,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        base_results.append(generated)

    print("\n[2/2] Generating with LoRA Fine-Tuned Model...")
    lora_model = PeftModel.from_pretrained(base_model, lora_adapter_path).to(device)
    lora_model.eval()

    lora_results = []
    for pair in test_pairs:
        prompt = f"English: {pair['en']} -> Gujarati:"
        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = lora_model.generate(
                **inputs,
                max_new_tokens=25,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        lora_results.append(generated)

    eval_summary = []
    print("\n" + "="*60)
    print("=== QUALITATIVE EVALUATION: SUBTITLE DIALOGUE TRANSLATION ===")
    print("="*60)
    for i in range(len(test_pairs)):
        item = {
            'source_en': test_pairs[i]['en'],
            'ground_truth_gu': test_pairs[i]['gu'],
            'zero_shot_base': base_results[i],
            'lora_adapted': lora_results[i]
        }
        eval_summary.append(item)
        print(f"\n[Example {i+1}]")
        print(f"  English Source : {item['source_en']}")
        print(f"  Ground Truth   : {item['ground_truth_gu']}")
        print(f"  Zero-Shot Base : {item['zero_shot_base']}")
        print(f"  LoRA Adapted   : {item['lora_adapted']}")

    report_path = os.path.join(lora_adapter_path, 'evaluation_comparison.json')
    with open(report_path, 'w') as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)
        
    print(f"\nResults successfully saved to {report_path}")

if __name__ == '__main__':
    evaluate_generation()
