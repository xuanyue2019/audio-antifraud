from __future__ import annotations

from typing import Dict, Optional

import torch

from .audio_features import AudioConfig, AudioFeatureExtractor
from .generator_vocab import ID_TO_TOKEN, TOKEN_TO_ID
from .metadata import MetadataProcessor
from .model import TelecomAntiFraudV2
from .tokenizer import HashedTokenizer


class CallFraudInspectorV2:
    """Inference helper for the lazy decoder telecom anti-fraud model."""

    def __init__(self, checkpoint_path: str, config_path: Optional[str] = None, device: Optional[str] = None):
        ckpt = torch.load(checkpoint_path, map_location="cpu")

        if config_path:
            import yaml

            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f)
        else:
            if "config" not in ckpt:
                raise ValueError("Checkpoint missing config. Provide config_path explicitly.")
            self.cfg = ckpt["config"]

        tok_info = ckpt.get("tokenizer", {})
        vocab_size = tok_info.get("vocab_size", self.cfg["model"]["text"]["vocab_size"])
        max_tokens = tok_info.get("max_tokens", self.cfg["model"]["text"]["max_tokens"])

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        audio_cfg_dict = {
            key: self.cfg["model"]["audio"][key]
            for key in ("sample_rate", "n_mels", "n_fft", "hop_length", "max_duration")
        }
        self.audio_cfg = AudioConfig(**audio_cfg_dict)
        self.audio_extractor = AudioFeatureExtractor(self.audio_cfg)
        self.tokenizer = HashedTokenizer(vocab_size=vocab_size, max_tokens=max_tokens)
        self.metadata_processor = MetadataProcessor()

        model_cfg = self.cfg["model"]
        text_cfg = model_cfg["text"]
        self.model = TelecomAntiFraudV2(
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            n_heads=model_cfg["n_heads"],
            dropout=model_cfg["dropout"],
            text_vocab_size=text_cfg["vocab_size"],
            metadata_dim=model_cfg["metadata_dim"],
            max_target_len=model_cfg["max_target_len"],
            audio_feat_dim=self.audio_cfg.n_mels,
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()

        self.max_decode_len = self.cfg["training"].get("max_decode_len", 6)

    @torch.no_grad()
    def predict(self, audio_path: str, transcript: str, metadata: Optional[Dict] = None) -> Dict[str, object]:
        audio, audio_mask = self.audio_extractor(audio_path)
        audio = audio.unsqueeze(0).to(self.device)
        audio_mask = audio_mask.unsqueeze(0).to(self.device)

        tokens, mask = self.tokenizer.encode(transcript)
        tokens = tokens.unsqueeze(0).to(self.device)
        mask = mask.unsqueeze(0).to(self.device)

        metadata_vec = self.metadata_processor.vectorize(metadata or {})
        metadata_tensor = metadata_vec.unsqueeze(0).to(self.device)

        generated, risk, cls_logits = self.model.generate(
            audio,
            audio_mask,
            tokens,
            mask,
            metadata_tensor,
            max_len=self.max_decode_len,
        )

        token_sequence = [ID_TO_TOKEN.get(int(t), "<unk>") for t in generated[0]]
        reward = self.metadata_processor.compute_reward(metadata or {}, precomputed_vec=metadata_vec)

        cls_probs = torch.softmax(cls_logits, dim=-1)
        fraud_prob = float(cls_probs[0, 1].cpu())

        heuristic_prob = 0.0
        if TOKEN_TO_ID.get("<fraud>") in generated[0]:
            heuristic_prob = 0.9 if TOKEN_TO_ID.get("<escalate>") in generated[0] else 0.7
        elif TOKEN_TO_ID.get("<legit>") in generated[0]:
            heuristic_prob = 0.1

        return {
            "generated_tokens": token_sequence,
            "fraud_probability": fraud_prob,
            "heuristic_probability": float(heuristic_prob),
            "risk_score": float(risk.cpu()),
            "policy_reward_target": float(reward),
        }
