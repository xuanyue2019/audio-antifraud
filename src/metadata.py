from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class MetadataProcessor:
    """Normalize structured metadata into numeric features and rewards."""

    duration_cap: float = 120.0  # seconds

    def vectorize(self, metadata: Dict) -> torch.Tensor:
        meta = metadata or {}
        duration = float(meta.get("duration_sec", 0.0))
        duration_norm = min(duration / self.duration_cap, 1.5)

        asr_conf = float(meta.get("asr_confidence", 0.5))
        asr_conf = max(0.0, min(1.0, asr_conf))

        user_reported = 1.0 if meta.get("user_reported") else 0.0

        emotion = meta.get("emotion_scores", {})
        anger = float(emotion.get("anger", 0.0))
        fear = float(emotion.get("fear", 0.0))
        calm = float(emotion.get("calm", 0.0))

        keyword_flags = meta.get("keyword_flags", {})
        threat = float(keyword_flags.get("threat", 0.0))
        money = float(keyword_flags.get("money", 0.0))
        urgent = float(keyword_flags.get("urgent", 0.0))

        prior = float(meta.get("prior_history_fraud", 0.0))

        vec = torch.tensor(
            [
                duration_norm,
                asr_conf,
                user_reported,
                anger,
                fear,
                calm,
                threat,
                money,
                urgent,
                prior,
            ],
            dtype=torch.float32,
        )
        return vec

    def compute_reward(
        self,
        metadata: Dict,
        label: Optional[int] = None,
        precomputed_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        vec = precomputed_vec if precomputed_vec is not None else self.vectorize(metadata)
        duration_norm, asr_conf, user_reported, anger, fear, calm, threat, money, urgent, prior = vec.tolist()

        reward = 0.3 * user_reported
        reward += 0.2 * (threat + money)
        reward += 0.1 * urgent
        reward += 0.1 * (anger + fear)
        reward += 0.05 * prior
        reward -= 0.05 * calm
        reward -= 0.05 * (1.0 - asr_conf)
        reward += 0.05 * min(duration_norm, 1.0)

        if label is not None:
            reward += 0.4 if label == 1 else -0.2

        reward = max(-1.0, min(1.0, reward))
        return torch.tensor(reward, dtype=torch.float32)
