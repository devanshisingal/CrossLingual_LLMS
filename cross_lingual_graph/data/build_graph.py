"""
Builds statistical bilingual dictionary and token-level graph from parallel data using Fast Pointwise Mutual Information (PMI).
"""
import os
import math
import json
from collections import defaultdict, Counter

def build_statistical_pmi_graph(parallel_corpus, min_cooccurrence=2, pmi_threshold=2.0):
    gu_counts = Counter()
    en_counts = Counter()
    co_counts = Counter()
    total_pairs = len(parallel_corpus)

    for gu_tokens, en_tokens in parallel_corpus:
        gu_set = set(gu_tokens)
        en_set = set(en_tokens)
        for g in gu_set:
            gu_counts[g] += 1
        for e in en_set:
            en_counts[e] += 1
        for g in gu_set:
            for e in en_set:
                co_counts[(g, e)] += 1

    graph_mapping = defaultdict(list)
    word_pairs = []

    for (g, e), count in co_counts.items():
        if count < min_cooccurrence:
            continue
        p_co = count / total_pairs
        p_g = gu_counts[g] / total_pairs
        p_e = en_counts[e] / total_pairs
        pmi = math.log(p_co / (p_g * p_e))
        if pmi >= pmi_threshold:
            word_pairs.append((g, e, pmi))
            graph_mapping[g].append(e)

    print(f"Extracted {len(word_pairs)} robust bilingual pairs with PMI >= {pmi_threshold}.")
    return graph_mapping, word_pairs

if __name__ == '__main__':
    dummy_corpus = [
        (["નમસ્તે", "મિત્ર"], ["hello", "friend"]),
        (["આભાર"], ["thank", "you"]),
        (["પાણી"], ["water"])
    ]
    mapping, pairs = build_statistical_pmi_graph(dummy_corpus, min_cooccurrence=1, pmi_threshold=0.0)
    print("Sample Graph Mapping:", mapping)
