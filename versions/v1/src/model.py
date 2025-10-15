import torch
import torch.nn as nn


class AudioTower(nn.Module):
    def __init__(self, n_mels: int, conv_channels, dropout: float):
        super().__init__()
        layers = []
        in_ch = 1
        for ch in conv_channels:
            layers.extend(
                [
                    nn.Conv2d(in_ch, ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 2)),
                ]
            )
            in_ch = ch
        self.feature_extractor = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: [B, 1, n_mels, frames]
        x = self.feature_extractor(audio)
        x = self.pool(x)
        return self.projector(x)


class TextTower(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.encoder = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # tokens: [B, L], mask: [B, L]
        emb = self.embedding(tokens)
        emb = emb * mask.unsqueeze(-1).float()
        enc, _ = self.encoder(emb)
        masked_enc = enc * mask.unsqueeze(-1).float()
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pooled = masked_enc.sum(dim=1) / lengths
        return self.proj(pooled)


class MetadataTower(nn.Module):
    def __init__(self, metadata_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(metadata_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.layers(metadata)


class TelecomAntiFraudModel(nn.Module):
    def __init__(
        self,
        audio_mels: int,
        audio_channels,
        text_vocab: int,
        text_emb_dim: int,
        text_hidden: int,
        metadata_dim: int,
        fusion_hidden: int,
        dropout: float,
    ):
        super().__init__()
        self.audio_tower = AudioTower(audio_mels, audio_channels, dropout)
        self.text_tower = TextTower(text_vocab, text_emb_dim, text_hidden, dropout)
        self.metadata_tower = MetadataTower(metadata_dim, text_hidden, dropout)

        fusion_dim = 128 + text_hidden * 2
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(fusion_hidden, 2)
        self.risk_head = nn.Linear(fusion_hidden, 1)

    def forward(self, audio, tokens, mask, metadata):
        audio_vec = self.audio_tower(audio)
        text_vec = self.text_tower(tokens, mask)
        metadata_vec = self.metadata_tower(metadata)

        fused = torch.cat([audio_vec, text_vec, metadata_vec], dim=-1)
        fused = self.fusion(fused)
        logits = self.classifier(fused)
        risk = self.risk_head(fused).squeeze(-1)
        return logits, risk

    def predict_proba(self, audio, tokens, mask, metadata):
        logits, risk = self.forward(audio, tokens, mask, metadata)
        probs = torch.softmax(logits, dim=-1)
        return probs, risk
