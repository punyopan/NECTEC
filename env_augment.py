"""
Environment Augmentation.

Adds realistic acoustic environments to audio during training,
including RIR (Room Impulse Response) convolution, additive noise,
and telephone band-pass filtering.

HYDRA-GUARD Phase 6.
"""
import random
from typing import Optional

import numpy as np
import scipy.signal as signal
import torch
import torchaudio


class EnvironmentAugmentor:
    """Apply environmental augmentations to audio.
    
    For full functionality, this requires MUSAN (noise) and 
    RIR datasets. For smoke testing, it generates synthetic noise.
    """
    
    def __init__(
        self, 
        rir_dir: Optional[str] = None, 
        noise_dir: Optional[str] = None,
        prob: float = 0.5,
        is_mock: bool = False
    ):
        self.rir_dir = rir_dir
        self.noise_dir = noise_dir
        self.prob = prob
        self.is_mock = is_mock
        
        if not is_mock and (rir_dir is None or noise_dir is None):
            print("Warning: RIR or Noise dir not provided. Falling back to mock environment augmentation.")
            self.is_mock = True

    def augment(self, waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Apply random environmental augmentation."""
        if random.random() > self.prob:
            return waveform
            
        aug_type = random.choice(["noise", "rir", "telephone", "combined"])
        
        if aug_type in ["noise", "combined"]:
            waveform = self._add_noise(waveform, sr)
            
        if aug_type in ["rir", "combined"]:
            waveform = self._apply_rir(waveform, sr)
            
        if aug_type == "telephone":
            waveform = self._apply_telephone_filter(waveform, sr)
            
        return waveform

    def _add_noise(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        """Add background noise."""
        if self.is_mock:
            # Add synthetic white noise
            snr_db = random.uniform(10, 20)
            signal_power = np.mean(waveform ** 2)
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.random.normal(0, np.sqrt(noise_power), len(waveform))
            return np.clip(waveform + noise, -1.0, 1.0).astype(np.float32)
        
        # Real implementation would load from self.noise_dir
        return waveform

    def _apply_rir(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        """Apply Room Impulse Response (reverberation)."""
        if self.is_mock:
            # Synthetic simple exponential decay RIR
            rir_len = int(sr * 0.3) # 300ms
            t = np.linspace(0, 0.3, rir_len)
            rir = np.exp(-15 * t) * np.random.randn(rir_len)
            # Normalize
            rir = rir / np.max(np.abs(rir))
            # Convolve
            reverb = signal.fftconvolve(waveform, rir, mode='full')[:len(waveform)]
            # Mix with original
            mix = 0.7 * waveform + 0.3 * reverb
            return np.clip(mix, -1.0, 1.0).astype(np.float32)
            
        # Real implementation would load from self.rir_dir
        return waveform

    def _apply_telephone_filter(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        """Apply bandpass filter simulating telephone channel (300-3400 Hz)."""
        nyquist = sr / 2
        low = 300 / nyquist
        high = 3400 / nyquist
        b, a = signal.butter(5, [low, high], btype='band')
        filtered = signal.lfilter(b, a, waveform)
        return np.clip(filtered, -1.0, 1.0).astype(np.float32)
