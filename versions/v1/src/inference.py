from pathlib import Path
from typing import Dict, Optional

import torch

from .audio_features import AudioConfig, AudioFeatureExtractor
from .metadata import MetadataProcessor
from .model import TelecomAntiFraudModel
from .tokenizer import HashedTokenizer


class CallFraudInspector:
    """Lightweight inference wrapper for telecom anti-fraud detection."""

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

        text_cfg = self.cfg["model"]["text"]
        self.model = TelecomAntiFraudModel(
            audio_mels=self.audio_cfg.n_mels,
            audio_channels=self.cfg["model"]["audio"]["conv_channels"],
            text_vocab=text_cfg["vocab_size"],
            text_emb_dim=text_cfg["embedding_dim"],
            text_hidden=text_cfg["hidden_dim"],
            metadata_dim=self.cfg["model"]["metadata_dim"],
            fusion_hidden=self.cfg["model"]["fusion_hidden"],
            dropout=self.cfg["model"]["dropout"],
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, audio_path: str, transcript: str, metadata: Optional[Dict] = None) -> Dict[str, float]:
        tensor_audio = self.audio_extractor(audio_path).unsqueeze(0).to(self.device)
        tokens, mask = self.tokenizer.encode(transcript)
        tensor_tokens = tokens.unsqueeze(0).to(self.device)
        tensor_mask = mask.unsqueeze(0).to(self.device)

        metadata_vec = self.metadata_processor.vectorize(metadata or {})
        tensor_metadata = metadata_vec.unsqueeze(0).to(self.device)

        probs, risk = self.model.predict_proba(tensor_audio, tensor_tokens, tensor_mask, tensor_metadata)
        reward = self.metadata_processor.compute_reward(metadata or {}, precomputed_vec=metadata_vec)

        return {
            "fraud_probability": float(probs[0, 1].cpu()),
            "legit_probability": float(probs[0, 0].cpu()),
            "risk_score": float(risk.cpu()),
            "policy_reward_target": float(reward),
        }
