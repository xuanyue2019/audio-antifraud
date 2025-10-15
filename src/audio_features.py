from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import soundfile as sf
import torch


@dataclass
class AudioConfig:
    sample_rate: int
    n_mels: int
    n_fft: int
    hop_length: int
    max_duration: float

    @property
    def max_samples(self) -> int:
        return int(self.sample_rate * self.max_duration)

    @property
    def max_frames(self) -> int:
        return int(math.ceil(self.max_samples / self.hop_length)) + 1


class AudioFeatureExtractor:
    """Compute log-mel spectrograms using pure torch ops to avoid heavy deps."""

    def __init__(self, cfg: AudioConfig, fmin: float = 30.0, fmax: Optional[float] = None):
        self.cfg = cfg
        self.fmin = fmin
        self.fmax = fmax or cfg.sample_rate / 2
        self.window = torch.hann_window(cfg.n_fft)
        self.mel_filter = self._create_mel_filter()

    def __call__(self, audio_path: str):
        audio, sr = sf.read(audio_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != self.cfg.sample_rate:
            audio = self._resample(audio, sr, self.cfg.sample_rate)
        audio = self._trim_or_pad(audio)
        audio_tensor = torch.from_numpy(audio).float()

        stft = torch.stft(
            audio_tensor,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power_spectrogram = stft.abs() ** 2  # [freq, frames]
        mel_filter = self.mel_filter.to(power_spectrogram.device, dtype=power_spectrogram.dtype)
        mel_spec = torch.matmul(mel_filter, power_spectrogram)
        mel_spec = torch.log(mel_spec + 1e-6)
        mel_spec = self._normalize(mel_spec)
        frames = mel_spec.shape[1]
        mel_spec = self._pad_frames(mel_spec)
        frame_mask = torch.zeros(self.cfg.max_frames, dtype=torch.bool)
        frame_mask[: min(frames, self.cfg.max_frames)] = True
        return mel_spec.unsqueeze(0), frame_mask  # [1, n_mels, frames], [frames]

    def _trim_or_pad(self, audio: np.ndarray) -> np.ndarray:
        max_samples = self.cfg.max_samples
        if audio.shape[0] > max_samples:
            return audio[:max_samples]
        if audio.shape[0] < max_samples:
            padded = np.zeros(max_samples, dtype=audio.dtype)
            padded[: audio.shape[0]] = audio
            return padded
        return audio

    def _pad_frames(self, mel: torch.Tensor) -> torch.Tensor:
        max_frames = self.cfg.max_frames
        if mel.shape[1] > max_frames:
            return mel[:, :max_frames]
        if mel.shape[1] < max_frames:
            pad = torch.zeros(
                mel.size(0),
                max_frames - mel.shape[1],
                device=mel.device,
                dtype=mel.dtype,
            )
            return torch.cat([mel, pad], dim=1)
        return mel

    def _normalize(self, mel: torch.Tensor) -> torch.Tensor:
        mean = mel.mean()
        std = mel.std().clamp_min(1e-6)
        return (mel - mean) / std

    def _create_mel_filter(self) -> torch.Tensor:
        n_fft = self.cfg.n_fft
        n_mels = self.cfg.n_mels
        sample_rate = self.cfg.sample_rate

        def hz_to_mel(hz):
            return 2595.0 * math.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel):
            return 700.0 * (10 ** (mel / 2595.0) - 1.0)

        mel_min = hz_to_mel(self.fmin)
        mel_max = hz_to_mel(self.fmax)
        mels = torch.linspace(mel_min, mel_max, n_mels + 2)
        hzs = torch.tensor([mel_to_hz(m) for m in mels])
        bins = torch.floor((n_fft + 1) * hzs / sample_rate).long()
        bins = bins.clamp(min=0, max=n_fft // 2)

        filter_bank = torch.zeros(n_mels, n_fft // 2 + 1)
        for m in range(1, n_mels + 1):
            left = bins[m - 1].item()
            center = bins[m].item()
            right = bins[m + 1].item()
            if center == left:
                center += 1
            if right == center:
                right += 1

            for k in range(left, center):
                filter_bank[m - 1, k] = (k - left) / (center - left)
            for k in range(center, right):
                filter_bank[m - 1, k] = (right - k) / (right - center)
        return filter_bank

    def _resample(self, audio: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
        duration = audio.shape[0] / original_sr
        target_length = int(duration * target_sr)
        return np.interp(
            np.linspace(0.0, duration, target_length, endpoint=False),
            np.linspace(0.0, duration, audio.shape[0], endpoint=False),
            audio,
        )
