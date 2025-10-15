import os
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import yaml

from .audio_features import AudioConfig, AudioFeatureExtractor
from .dataset import FraudCallDataset
from .metadata import MetadataProcessor
from .model import TelecomAntiFraudModel
from .tokenizer import HashedTokenizer


class TelecomAntiFraudTrainer:
    """Train the multimodal telecom anti-fraud detector."""

    def __init__(self, cfg_path: str):
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.reward_weight = self.cfg["training"]["reward_weight"]
        self.grad_clip = self.cfg["training"].get("grad_clip", 0.0)

        audio_cfg_dict = {
            key: self.cfg["model"]["audio"][key]
            for key in ("sample_rate", "n_mels", "n_fft", "hop_length", "max_duration")
        }
        self.audio_cfg = AudioConfig(**audio_cfg_dict)
        self.tokenizer = HashedTokenizer(
            vocab_size=self.cfg["model"]["text"]["vocab_size"],
            max_tokens=self.cfg["model"]["text"]["max_tokens"],
        )
        self.metadata_processor = MetadataProcessor()
        self.audio_extractor = AudioFeatureExtractor(self.audio_cfg)

        dataset = FraudCallDataset(
            jsonl_path=self.cfg["paths"]["train_data"],
            audio_extractor=self.audio_extractor,
            tokenizer=self.tokenizer,
            metadata_processor=self.metadata_processor,
        )
        self.train_loader, self.val_loader = self._split_dataset(dataset)

        model_cfg = self.cfg["model"]
        text_cfg = model_cfg["text"]
        self.model = TelecomAntiFraudModel(
            audio_mels=self.audio_cfg.n_mels,
            audio_channels=model_cfg["audio"]["conv_channels"],
            text_vocab=text_cfg["vocab_size"],
            text_emb_dim=text_cfg["embedding_dim"],
            text_hidden=text_cfg["hidden_dim"],
            metadata_dim=model_cfg["metadata_dim"],
            fusion_hidden=model_cfg["fusion_hidden"],
            dropout=model_cfg["dropout"],
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg["training"]["learning_rate"],
            weight_decay=self.cfg["training"]["weight_decay"],
        )
        self.cls_loss = nn.CrossEntropyLoss()
        self.reg_loss = nn.SmoothL1Loss()

    def _split_dataset(self, dataset: FraudCallDataset):
        val_ratio = self.cfg["training"]["val_split"]
        val_size = max(1, int(len(dataset) * val_ratio))
        if val_size >= len(dataset):
            val_size = len(dataset) // 2 or 1
        train_size = len(dataset) - val_size
        train_set, val_set = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        batch_size = self.cfg["training"]["batch_size"]
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    def train(self):
        best_val = None
        best_state = None

        for epoch in range(1, self.cfg["training"]["num_epochs"] + 1):
            train_metrics = self._run_epoch(self.train_loader, train=True)
            val_metrics = self._run_epoch(self.val_loader, train=False)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.3f} "
                f"val_loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.3f} "
                f"precision={val_metrics['precision']:.3f} recall={val_metrics['recall']:.3f} "
                f"f1={val_metrics['f1']:.3f}"
            )

            if best_val is None or val_metrics["f1"] > best_val:
                best_val = val_metrics["f1"]
                best_state = {
                    "model_state": self.model.state_dict(),
                    "tokenizer": {
                        "vocab_size": self.tokenizer.vocab_size,
                        "max_tokens": self.tokenizer.max_tokens,
                    },
                    "config": self.cfg,
                }

        if best_state is None:
            best_state = {
                "model_state": self.model.state_dict(),
                "tokenizer": {
                    "vocab_size": self.tokenizer.vocab_size,
                    "max_tokens": self.tokenizer.max_tokens,
                },
                "config": self.cfg,
            }

        save_dir = Path(self.cfg["paths"]["save_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_dir / "telecom_antifraud.pt")
        print(f"Saved checkpoint to {save_dir / 'telecom_antifraud.pt'}")

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0
        tp = fp = fn = 0

        for batch in loader:
            audio = batch["audio"].to(self.device)
            tokens = batch["tokens"].to(self.device)
            mask = batch["mask"].to(self.device)
            metadata = batch["metadata"].to(self.device)
            labels = batch["label"].to(self.device)
            rewards = batch["reward"].to(self.device)

            if train:
                self.optimizer.zero_grad()

            logits, risk = self.model(audio, tokens, mask, metadata)
            cls_loss = self.cls_loss(logits, labels)
            reward_loss = self.reg_loss(risk, rewards)
            loss = cls_loss + self.reward_weight * reward_loss

            if train:
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            tp += int(((preds == 1) & (labels == 1)).sum().item())
            fp += int(((preds == 1) & (labels == 0)).sum().item())
            fn += int(((preds == 0) & (labels == 1)).sum().item())

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return {
            "loss": loss,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
