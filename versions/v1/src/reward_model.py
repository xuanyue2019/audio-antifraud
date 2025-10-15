import torch
import torch.nn as nn

class RewardModel(nn.Module):
    """比较两组推荐列表偏好得分"""

    def __init__(self, item_vocab_size: int, hidden_dim: int):
        super().__init__()
        self.embed = nn.Embedding(item_vocab_size, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, rec_list):
        # rec_list: [batch, list_len]
        x = self.embed(rec_list)
        pooled = self.encoder(x).mean(dim=1)
        return self.classifier(pooled)  # [batch, 1]
