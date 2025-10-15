import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from .audio_features import AudioFeatureExtractor
from .metadata import MetadataProcessor
from .tokenizer import HashedTokenizer


class FraudCallDataset(Dataset):
    """Loads telecom fraud phone-call samples with audio + transcript features."""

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

        audio = self.audio_extractor(sample["audio_path"])
        tokens, mask = self.tokenizer.encode(transcript)
        metadata_vec = self.metadata_processor.vectorize(sample.get("metadata", {}))
        reward = self.metadata_processor.compute_reward(
            sample.get("metadata", {}), label=sample.get("label"), precomputed_vec=metadata_vec
        )

        return {
            "audio": audio,
            "tokens": tokens,
            "mask": mask,
            "metadata": metadata_vec,
            "label": torch.tensor(sample.get("label", 0), dtype=torch.long),
            "reward": reward,
            "call_id": sample.get("call_id", f"call_{idx:04d}"),
            "transcript": transcript,
        }

