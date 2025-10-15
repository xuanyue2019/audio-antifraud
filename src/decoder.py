import torch
import torch.nn as nn
import torch.nn.functional as F

class ListGenerator(nn.Module):
    """自回归列表生成器，可扩展 MoE"""

    def __init__(self, hidden_dim: int, item_vocab_size: int):
        super().__init__()
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.output_proj = nn.Linear(hidden_dim, item_vocab_size)
        self.item_embed = nn.Embedding(item_vocab_size, hidden_dim)

    def forward(self, tgt_seq, memory):
        # tgt_seq: [batch, t]  已生成序列
        tgt_emb = self.item_embed(tgt_seq)
        out = self.decoder(tgt_emb, memory)
        return self.output_proj(out[:, -1, :])  # 只返回最后一步 logits
