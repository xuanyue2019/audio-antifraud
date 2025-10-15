import torch
import torch.nn as nn

class UserBehaviorEncoder(nn.Module):
    """简化版 Transformer 编码器"""

    def __init__(self, item_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(item_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, item_seq):
        # item_seq shape: [batch, seq_len]
        emb = self.embedding(item_seq)
        return self.transformer(emb)[:, -1, :]  # 取最后一个 token 作为 pooled
