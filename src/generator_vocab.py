from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import copy
import torch

GENERATOR_TOKENS: List[str] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<fraud>",
    "<legit>",
    "<escalate>",
    "<monitor>",
    "<human>",
]

TOKEN_TO_ID: Dict[str, int] = {token: idx for idx, token in enumerate(GENERATOR_TOKENS)}
ID_TO_TOKEN: Dict[int, str] = {idx: token for token, idx in TOKEN_TO_ID.items()}


def _risk_intensity(metadata: Dict) -> float:
    meta = metadata or {}
    emotion = meta.get("emotion_scores", {})
    keyword = meta.get("keyword_flags", {})
    duration = float(meta.get("duration_sec", 0))
    anger = float(emotion.get("anger", 0.0))
    fear = float(emotion.get("fear", 0.0))
    threat = float(keyword.get("threat", 0.0))
    urgent = float(keyword.get("urgent", 0.0))
    money = float(keyword.get("money", 0.0))
    return (
        0.3 * urgent
        + 0.2 * threat
        + 0.2 * money
        + 0.15 * anger
        + 0.15 * fear
        + min(duration / 120.0, 0.1)
    )


def build_target_tokens(metadata: Dict, label: int) -> torch.Tensor:
    tokens: List[int] = [TOKEN_TO_ID["<bos>"]]
    intensity = _risk_intensity(metadata)
    asr_conf = float(metadata.get("asr_confidence", 0.5)) if metadata else 0.5
    user_reported = 1.0 if metadata and metadata.get("user_reported") else 0.0

    if label == 1:
        tokens.append(TOKEN_TO_ID["<fraud>"])
        if intensity >= 0.5 or user_reported:
            tokens.append(TOKEN_TO_ID["<escalate>"])
        else:
            tokens.append(TOKEN_TO_ID["<monitor>"])
        if asr_conf < 0.5:
            tokens.append(TOKEN_TO_ID["<human>"])
    else:
        tokens.append(TOKEN_TO_ID["<legit>"])
        if intensity >= 0.4:
            tokens.append(TOKEN_TO_ID["<monitor>"])
        if asr_conf < 0.5:
            tokens.append(TOKEN_TO_ID["<human>"])

    tokens.append(TOKEN_TO_ID["<eos>"])
    return torch.tensor(tokens, dtype=torch.long)


def synthesize_counterfactual(metadata: Dict, label: int) -> Tuple[Dict, int]:
    """Generate a counterfactual metadata/label pair for preference learning."""
    new_label = 1 - int(label)
    altered = copy.deepcopy(metadata) if metadata else {}

    keyword = altered.setdefault("keyword_flags", {})
    emotion = altered.setdefault("emotion_scores", {})

    if new_label == 0:
        keyword["threat"] = 0.0
        keyword["urgent"] = 0.0
        keyword["money"] = min(keyword.get("money", 0.0), 0.2)
        emotion["anger"] = min(emotion.get("anger", 0.0), 0.1)
        emotion["fear"] = min(emotion.get("fear", 0.0), 0.1)
        altered["user_reported"] = 0
        altered["asr_confidence"] = max(altered.get("asr_confidence", 0.6), 0.8)
    else:
        keyword["threat"] = max(keyword.get("threat", 0.0), 1.0)
        keyword["urgent"] = max(keyword.get("urgent", 0.0), 1.0)
        keyword["money"] = max(keyword.get("money", 0.0), 1.0)
        emotion["anger"] = max(emotion.get("anger", 0.0), 0.7)
        emotion["fear"] = max(emotion.get("fear", 0.0), 0.6)
        altered["user_reported"] = 1
        altered["asr_confidence"] = min(altered.get("asr_confidence", 0.4), 0.4)
        altered["duration_sec"] = max(altered.get("duration_sec", 60.0), 80.0)

    return altered, new_label

