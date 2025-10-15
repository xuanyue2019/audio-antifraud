from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .generator_vocab import TOKEN_TO_ID, ID_TO_TOKEN


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError("Sequence length exceeds positional encoding size.")
        return x + self.pe[:, : x.size(1)]


class ContextBuilder(nn.Module):
    def __init__(self, audio_feat_dim: int, hidden_dim: int, text_vocab_size: int, metadata_dim: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.text_embedding = nn.Embedding(text_vocab_size, hidden_dim)
        self.audio_proj = nn.Linear(audio_feat_dim, hidden_dim)
        self.audio_pos = PositionalEncoding(hidden_dim, max_len=2048)
        self.text_pos = PositionalEncoding(hidden_dim, max_len=512)
        self.metadata_proj = nn.Linear(metadata_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        audio_tokens: torch.Tensor,
        audio_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        metadata_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio_tokens: [B, frames, hidden_dim], audio_mask: [B, frames]
        audio_emb = self.audio_proj(audio_tokens)
        audio_emb = self.audio_pos(audio_emb)
        audio_emb = self.dropout(audio_emb)

        text_emb = self.text_embedding(text_tokens)
        text_emb = text_emb * text_mask.unsqueeze(-1).float()
        text_emb = self.text_pos(text_emb)
        text_emb = self.dropout(text_emb)

        metadata_token = self.metadata_proj(metadata_vec).unsqueeze(1)
        metadata_token = self.dropout(metadata_token)

        context = torch.cat([audio_emb, text_emb, metadata_token], dim=1)
        audio_mask_bool = audio_mask.bool()
        text_mask_bool = text_mask.bool()
        metadata_mask = torch.ones(metadata_token.size(0), 1, dtype=torch.bool, device=context.device)
        memory_mask = torch.cat([audio_mask_bool, text_mask_bool, metadata_mask], dim=1)
        return context, ~memory_mask  # invert for key padding mask (True => pad)


class TelecomAntiFraudV2(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        n_heads: int,
        dropout: float,
        text_vocab_size: int,
        metadata_dim: int,
        max_target_len: int,
        audio_feat_dim: int,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_builder = ContextBuilder(
            audio_feat_dim=audio_feat_dim,
            hidden_dim=hidden_dim,
            text_vocab_size=text_vocab_size,
            metadata_dim=metadata_dim,
            dropout=dropout,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.target_embedding = nn.Embedding(len(TOKEN_TO_ID), hidden_dim)
        self.target_pos = PositionalEncoding(hidden_dim, max_len=max_target_len + 2)
        self.lm_head = nn.Linear(hidden_dim, len(TOKEN_TO_ID))
        self.risk_head = nn.Linear(hidden_dim, 1)
        self.cls_head = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(dropout)

        self.max_target_len = max_target_len

    def encode_context(
        self,
        audio_mel: torch.Tensor,
        audio_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        metadata_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # audio_mel: [B, 1, n_mels, frames]
        mel = audio_mel.squeeze(1).transpose(1, 2)  # [B, frames, n_mels]
        context, memory_pad_mask = self.context_builder(mel, audio_mask, text_tokens, text_mask, metadata_vec)
        return context, memory_pad_mask

    def decode(self, context: torch.Tensor, memory_pad_mask: torch.Tensor, target_seq: torch.Tensor):
        tgt_inp = target_seq[:, :-1]
        tgt_out = target_seq[:, 1:]
        tgt_emb = self.target_embedding(tgt_inp)
        tgt_emb = self.target_pos(tgt_emb)
        tgt_emb = self.dropout(tgt_emb)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_emb.size(1)).to(tgt_emb.device)
        decoded = self.decoder(
            tgt_emb,
            context,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        logits = self.lm_head(decoded)
        risk = self.risk_head(decoded[:, -1, :]).squeeze(-1)
        cls_logits = self.cls_head(decoded[:, -1, :])
        return logits, tgt_out, risk, cls_logits

    def forward(
        self,
        audio_mel: torch.Tensor,
        audio_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        metadata_vec: torch.Tensor,
        target_seq: torch.Tensor,
    ):
        context, memory_pad_mask = self.encode_context(audio_mel, audio_mask, text_tokens, text_mask, metadata_vec)
        return self.decode(context, memory_pad_mask, target_seq)

    @torch.no_grad()
    def generate(
        self,
        audio_mel: torch.Tensor,
        audio_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        metadata_vec: torch.Tensor,
        max_len: int,
    ):
        context, memory_pad_mask = self.encode_context(audio_mel, audio_mask, text_tokens, text_mask, metadata_vec)
        batch_size = audio_mel.size(0)
        bos = torch.full((batch_size, 1), TOKEN_TO_ID["<bos>"], dtype=torch.long, device=audio_mel.device)
        generated = bos

        eos_token = torch.full((batch_size, 1), TOKEN_TO_ID["<eos>"], dtype=torch.long, device=audio_mel.device)
        risk = torch.zeros(batch_size, device=audio_mel.device)

        cls_logits = torch.zeros(batch_size, 2, device=audio_mel.device)

        for _ in range(max_len):
            target_seq = torch.cat([generated, eos_token], dim=1)
            logits, _, risk, cls_logits = self.decode(context, memory_pad_mask, target_seq)
            step_logits = logits[:, -1, :]
            next_token = step_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if torch.all(next_token.squeeze(-1) == TOKEN_TO_ID["<eos>"]):
                break
        return generated, risk, cls_logits

    @staticmethod
    def decode_tokens(sequence: torch.Tensor):
        return [ID_TO_TOKEN.get(int(tok), "<unk>") for tok in sequence]
