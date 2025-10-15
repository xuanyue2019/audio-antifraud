import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from .audio_features import AudioFeatureExtractor
from .generator_vocab import build_target_tokens, synthesize_counterfactual
from .metadata import MetadataProcessor
from .tokenizer import HashedTokenizer


class FraudCallDataset(Dataset):
    """Dataset producing multimodal context and preference pairs for anti-fraud."""

    def __init__(
        self,
        jsonl_path: str,
        audio_extractor: AudioFeatureExtractor,
        tokenizer: HashedTokenizer,
        metadata_processor: MetadataProcessor,
    ):
        self.audio_extractor = audio_extractor
        self.tokenizer = tokenizer
        self.metadata_processor = metadata_processor
        self.samples = self._read_jsonl(jsonl_path)

    def _read_jsonl(self, path: str) -> List[Dict]:
        records: List[Dict] = []
        root = Path(path).expanduser()
        with root.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                audio_path = record.get("audio_path")
                if audio_path:
                    ap = Path(audio_path)
                    if not ap.is_absolute():
                        ap = root.parent / ap
                    record["audio_path"] = str(ap)
                records.append(record)
        if not records:
            raise ValueError(f"No records found in {path}.")
        return records

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        transcript = sample.get("transcript", "")
        label = int(sample.get("label", 0))
        metadata_raw = sample.get("metadata", {}) or {}

        audio, audio_mask = self.audio_extractor(sample["audio_path"])
        tokens, mask = self.tokenizer.encode(transcript)
        metadata_vec = self.metadata_processor.vectorize(metadata_raw)
        reward_pos = self.metadata_processor.compute_reward(metadata_raw, label=label, precomputed_vec=metadata_vec)

        target_pos = build_target_tokens(metadata_raw, label)

        cf_metadata, cf_label = synthesize_counterfactual(metadata_raw, label)
        target_neg = build_target_tokens(cf_metadata, cf_label)
        reward_neg = self.metadata_processor.compute_reward(cf_metadata, label=cf_label)

        return {
            "audio": audio,
            "audio_mask": audio_mask,
            "tokens": tokens,
            "mask": mask,
            "metadata": metadata_vec,
            "metadata_raw": metadata_raw,
            "label": torch.tensor(label, dtype=torch.long),
            "reward_pos": reward_pos,
            "reward_neg": reward_neg,
            "target_pos": target_pos,
            "target_neg": target_neg,
            "call_id": sample.get("call_id", f"call_{idx:04d}"),
            "transcript": transcript,
        }

