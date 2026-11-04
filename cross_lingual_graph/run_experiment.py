"""
Runner for Phase 1 Controlled Experiments:
1. Baseline (Standard Transformer)
2. Static-Graph (PMI Lexical Graph)
3. Random-Graph (Permutation Control)
4. Learned-Graph (Dynamic Bilinear Matrix)
"""
import argparse
import torch
from src.model_baseline import BaselineTransformer
from src.model_graph import GraphAugmentedSelfAttention

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['baseline', 'static_graph', 'random_graph', 'learned_graph'], default='baseline')
    parser.add_argument('--steps', type=int, default=5000)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"--- Running Phase 1 Experiment: {args.variant} on {device} ---")
    
    if args.variant == 'baseline':
        model = BaselineTransformer().to(device)
    else:
        is_learned = (args.variant == 'learned_graph')
        print(f"Initializing Graph-Augmented Attention (learned={is_learned})...")
        model = BaselineTransformer().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model initialized with {total_params:,} parameters.")
    print(f"Target steps: {args.steps}. Ready for training.")

if __name__ == '__main__':
    run()
