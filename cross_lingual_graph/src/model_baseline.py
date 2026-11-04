"""
Standard Causal Transformer Decoder Baseline (~15M parameters).
"""
import torch
import torch.nn as nn
import math

class BaselineTransformer(nn.Module):
    def __init__(self, vocab_size=8000, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024, max_seq_len=128):
        super().__init__()
        self.d_model = d_model
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.pos_embeddings = nn.Embedding(max_seq_len, d_model)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embeddings.weight # Weight tying

    def forward(self, input_ids, labels=None):
        B, S = input_ids.size()
        pos = torch.arange(0, S, device=input_ids.device).unsqueeze(0)
        x = self.token_embeddings(input_ids) * math.sqrt(self.d_model) + self.pos_embeddings(pos)
        
        causal_mask = nn.Transformer.generate_square_subsequent_mask(S, device=input_ids.device)
        memory = torch.zeros(B, 1, self.d_model, device=input_ids.device)
        out = self.decoder(tgt=x, memory=memory, tgt_mask=causal_mask)
        logits = self.lm_head(out)
        
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
            
        return logits, loss
