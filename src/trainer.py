from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, random_split
import yaml

from .audio_features import AudioConfig, AudioFeatureExtractor
from .dataset import FraudCallDataset
from .generator_vocab import TOKEN_TO_ID
from .metadata import MetadataProcessor
from .model import TelecomAntiFraudV2
from .tokenizer import HashedTokenizer


class TelecomAntiFraudV2Trainer:
    """SFT + DPO training pipeline for lazy decoder telecom anti-fraud model."""

    def __init__(self, cfg_path: str):
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.reward_weight = self.cfg["training"]["reward_weight"]
        self.grad_clip = self.cfg["training"]["grad_clip"]
        self.beta = self.cfg["training"]["beta"]
        self.reward_margin = self.cfg["training"]["reward_margin"]
        self.label_smoothing = self.cfg["training"]["label_smoothing"]
        self.max_decode_len = self.cfg["training"]["max_decode_len"]
        self.cls_weight = self.cfg["training"].get("classification_weight", 1.0)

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
        self.model = TelecomAntiFraudV2(
            hidden_dim=model_cfg["hidden_dim"],
            num_layers=model_cfg["num_layers"],
            n_heads=model_cfg["n_heads"],
            dropout=model_cfg["dropout"],
            text_vocab_size=text_cfg["vocab_size"],
            metadata_dim=model_cfg["metadata_dim"],
            max_target_len=model_cfg["max_target_len"],
            audio_feat_dim=self.audio_cfg.n_mels,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg["training"]["learning_rate"],
            weight_decay=self.cfg["training"]["weight_decay"],
        )

    def _split_dataset(self, dataset: FraudCallDataset):
        val_ratio = self.cfg["training"]["val_split"]
        val_size = max(1, int(len(dataset) * val_ratio))
        if val_size >= len(dataset):
            val_size = max(1, len(dataset) // 2)
        train_size = len(dataset) - val_size
        train_set, val_set = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        batch_size = self.cfg["training"]["batch_size"]
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=self._collate_fn)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=self._collate_fn)
        return train_loader, val_loader

    def _collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        def pad_bool(seqs: List[torch.Tensor]) -> torch.Tensor:
            stack = torch.stack(seqs, dim=0)
            return stack

        def pad_targets(seqs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
            padded = pad_sequence(seqs, batch_first=True, padding_value=TOKEN_TO_ID["<pad>"])
            mask = torch.zeros_like(padded, dtype=torch.bool)
            for i, seq in enumerate(seqs):
                mask[i, : seq.size(0)] = True
            return padded, mask

        audio = torch.stack([item["audio"] for item in batch], dim=0)
        audio_mask = pad_bool([item["audio_mask"] for item in batch])
        tokens = torch.stack([item["tokens"] for item in batch], dim=0)
        mask = torch.stack([item["mask"] for item in batch], dim=0)
        metadata = torch.stack([item["metadata"] for item in batch], dim=0)
        label = torch.stack([item["label"] for item in batch], dim=0)
        reward_pos = torch.stack([item["reward_pos"] for item in batch], dim=0)
        reward_neg = torch.stack([item["reward_neg"] for item in batch], dim=0)
        target_pos, target_pos_mask = pad_targets([item["target_pos"] for item in batch])
        target_neg, target_neg_mask = pad_targets([item["target_neg"] for item in batch])

        return {
            "audio": audio,
            "audio_mask": audio_mask,
            "tokens": tokens,
            "mask": mask,
            "metadata": metadata,
            "label": label,
            "reward_pos": reward_pos,
            "reward_neg": reward_neg,
            "target_pos": target_pos,
            "target_neg": target_neg,
            "target_pos_mask": target_pos_mask,
            "target_neg_mask": target_neg_mask,
        }

    def _lm_loss(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        vocab = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        targets = targets.clamp(min=0)
        nll = F.nll_loss(
            log_probs.transpose(1, 2),
            targets,
            reduction="none",
        )
        if self.label_smoothing > 0.0:
            smooth_loss = -log_probs.mean(dim=-1)
            loss = (1 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        else:
            loss = nll
        loss = loss * mask.float()
        return loss.sum() / mask.float().sum().clamp(min=1.0)

    def _log_prob(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        return (gathered * mask.float()).sum(dim=1)

    def _run_sft_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_reward_loss = 0.0
        total_items = 0
        total_cls_loss = 0.0
        correct = 0

        for batch in loader:
            audio = batch["audio"].to(self.device)
            audio_mask = batch["audio_mask"].to(self.device)
            tokens = batch["tokens"].to(self.device)
            mask = batch["mask"].to(self.device)
            metadata = batch["metadata"].to(self.device)
            target_pos = batch["target_pos"].to(self.device)
            target_pos_mask = batch["target_pos_mask"].to(self.device)
            reward_pos = batch["reward_pos"].to(self.device)
            labels = batch["label"].to(self.device)

            if train:
                self.optimizer.zero_grad()

            logits, targets, risk, cls_logits = self.model(audio, audio_mask, tokens, mask, metadata, target_pos)
            loss_lm = self._lm_loss(logits, targets, target_pos_mask[:, 1:])
            loss_reward = F.smooth_l1_loss(risk, reward_pos)
            loss_cls = F.cross_entropy(cls_logits, labels)
            loss = loss_lm + self.reward_weight * loss_reward + self.cls_weight * loss_cls

            if train:
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            total_loss += loss_lm.item() * audio.size(0)
            total_reward_loss += loss_reward.item() * audio.size(0)
            total_cls_loss += loss_cls.item() * audio.size(0)
            total_items += audio.size(0)
            preds = cls_logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()

        return {
            "lm_loss": total_loss / max(1, total_items),
            "reward_loss": total_reward_loss / max(1, total_items),
            "cls_loss": total_cls_loss / max(1, total_items),
            "cls_acc": correct / max(1, total_items),
        }

    def _run_dpo_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_items = 0

        for batch in loader:
            audio = batch["audio"].to(self.device)
            audio_mask = batch["audio_mask"].to(self.device)
            tokens = batch["tokens"].to(self.device)
            mask = batch["mask"].to(self.device)
            metadata = batch["metadata"].to(self.device)
            target_pos = batch["target_pos"].to(self.device)
            target_neg = batch["target_neg"].to(self.device)
            target_pos_mask = batch["target_pos_mask"].to(self.device)
            target_neg_mask = batch["target_neg_mask"].to(self.device)
            reward_pos = batch["reward_pos"].to(self.device)
            reward_neg = batch["reward_neg"].to(self.device)

            self.optimizer.zero_grad()

            context, memory_mask = self.model.encode_context(audio, audio_mask, tokens, mask, metadata)
            logits_pos, _, _, _ = self.model.decode(context, memory_mask, target_pos)
            logits_neg, _, _, _ = self.model.decode(context, memory_mask, target_neg)

            log_p_pos = self._log_prob(logits_pos, target_pos[:, 1:], target_pos_mask[:, 1:])
            log_p_neg = self._log_prob(logits_neg, target_neg[:, 1:], target_neg_mask[:, 1:])
            reward_diff = reward_pos - reward_neg

            losses = -F.logsigmoid(self.beta * (log_p_pos - log_p_neg) - self.reward_margin * reward_diff)
            loss = losses.mean()

            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item() * audio.size(0)
            total_items += audio.size(0)

        return {"dpo_loss": total_loss / max(1, total_items)}

    def _evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total = 0
        correct = 0

        with torch.no_grad():
            for batch in loader:
                audio = batch["audio"].to(self.device)
                audio_mask = batch["audio_mask"].to(self.device)
                tokens = batch["tokens"].to(self.device)
                mask = batch["mask"].to(self.device)
                metadata = batch["metadata"].to(self.device)
                target_pos = batch["target_pos"].to(self.device)
                target_pos_mask = batch["target_pos_mask"].to(self.device)
                reward_pos = batch["reward_pos"].to(self.device)
                labels = batch["label"].to(self.device)

                logits, targets, risk, cls_logits = self.model(audio, audio_mask, tokens, mask, metadata, target_pos)
                loss_lm = self._lm_loss(logits, targets, target_pos_mask[:, 1:])
                loss_reward = F.smooth_l1_loss(risk, reward_pos)
                loss_cls = F.cross_entropy(cls_logits, labels)
                total_loss += (loss_lm + self.reward_weight * loss_reward + self.cls_weight * loss_cls).item() * audio.size(0)
                total += audio.size(0)
                preds = cls_logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()

        return {
            "val_loss": total_loss / max(1, total),
            "val_cls_acc": correct / max(1, total),
        }

    def train(self):
        best_val = None
        best_state = None

        for epoch in range(1, self.cfg["training"]["sft_epochs"] + 1):
            train_stats = self._run_sft_epoch(self.train_loader, train=True)
            val_stats = self._evaluate(self.val_loader)
            print(
                f"[SFT] Epoch {epoch:03d} | lm_loss={train_stats['lm_loss']:.4f} "
                f"reward_loss={train_stats['reward_loss']:.4f} cls_loss={train_stats['cls_loss']:.4f} "
                f"cls_acc={train_stats['cls_acc']:.3f} val_loss={val_stats['val_loss']:.4f} "
                f"val_cls_acc={val_stats['val_cls_acc']:.3f}"
            )
            if best_val is None or val_stats["val_loss"] < best_val:
                best_val = val_stats["val_loss"]
                best_state = self._checkpoint_state()

        for epoch in range(1, self.cfg["training"]["dpo_epochs"] + 1):
            dpo_stats = self._run_dpo_epoch(self.train_loader)
            val_stats = self._evaluate(self.val_loader)
            print(
                f"[DPO] Epoch {epoch:03d} | dpo_loss={dpo_stats['dpo_loss']:.4f} "
                f"val_loss={val_stats['val_loss']:.4f} val_cls_acc={val_stats['val_cls_acc']:.3f}"
            )
            if best_val is None or val_stats["val_loss"] < best_val:
                best_val = val_stats["val_loss"]
                best_state = self._checkpoint_state()

        if best_state is None:
            best_state = self._checkpoint_state()

        save_dir = Path(self.cfg["paths"]["save_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_dir / "telecom_antifraud_v2.pt")
        print(f"Saved checkpoint to {save_dir / 'telecom_antifraud_v2.pt'}")

    def _checkpoint_state(self):
        return {
            "model_state": self.model.state_dict(),
            "tokenizer": {
                "vocab_size": self.tokenizer.vocab_size,
                "max_tokens": self.tokenizer.max_tokens,
            },
            "config": self.cfg,
        }
