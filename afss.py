"""
Artifact-Focused Self-Synthesis (AFSS).

Generates 'pseudo-spoofs' by running bonafide speech through a vocoder
(BigVGAN or HiFi-GAN) to force the model to learn vocoder artifacts
instead of relying on semantic or environmental shortcuts.

HYDRA-GUARD Phase 6.
"""
import os
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch


class AFSSVocoder:
    """Wrapper for BigVGAN/HiFi-GAN vocoders for AFSS.
    
    In a real scenario, this loads a pretrained BigVGAN model.
    For smoke testing, it applies a simple DSP distortion.
    """
    
    def __init__(self, vocoder_type: str = "bigvgan", is_mock: bool = False):
        self.vocoder_type = vocoder_type
        self.is_mock = is_mock
        
        if not is_mock:
            # Here you would initialize the actual BigVGAN or HiFi-GAN model
            # e.g., self.model = load_bigvgan(...)
            print(f"Warning: Real {vocoder_type} loading not implemented. Using mock.")
            self.is_mock = True

    def synthesize(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Process audio through the vocoder to add synthesis artifacts."""
        if self.is_mock:
            # Mock artifact: Add slight harmonic distortion and phase shift
            # to simulate vocoder imperfections without a real model.
            distortion = np.sin(2 * np.pi * 50 * np.linspace(0, len(audio)/sr, len(audio))) * 0.05
            pseudo_spoof = audio + distortion
            return np.clip(pseudo_spoof, -1.0, 1.0).astype(np.float32)
        
        # Real vocoder logic would go here:
        # mel = extract_mel(audio)
        # pseudo_spoof = self.model(mel)
        # return pseudo_spoof
        pass


def precompute_afss(
    dataset_dir: str, 
    protocol_path: str,
    output_dir: str,
    vocoder_type: str = "bigvgan",
    is_mock: bool = False
):
    """Precompute AFSS pseudo-spoofs for the training set.
    
    Reads the protocol, finds bonafide utterances, passes them through
    the vocoder, saves them to output_dir, and generates a new protocol
    file containing both original data and the new pseudo-spoofs.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    afss_audio_dir = output_dir / "flac"
    afss_audio_dir.mkdir(parents=True, exist_ok=True)
    
    vocoder = AFSSVocoder(vocoder_type, is_mock=is_mock)
    
    new_protocol_lines = []
    
    with open(protocol_path, "r") as f:
        lines = f.readlines()
        
    for line in lines:
        parts = line.strip().split(" ")
        if len(parts) != 5:
            continue
            
        spk_id, utt_id, _, attack, label = parts
        
        # Keep original line
        new_protocol_lines.append(line.strip())
        
        # If bonafide, generate pseudo-spoof
        if label == "bonafide":
            audio_path = dataset_dir / "flac" / f"{utt_id}.flac"
            if not audio_path.exists():
                print(f"Skipping missing file: {audio_path}")
                continue
                
            audio, sr = sf.read(audio_path)
            
            # Synthesize pseudo-spoof
            pseudo_audio = vocoder.synthesize(audio, sr)
            
            pseudo_utt_id = f"{utt_id}_AFSS"
            pseudo_path = afss_audio_dir / f"{pseudo_utt_id}.flac"
            sf.write(pseudo_path, pseudo_audio, sr)
            
            # Add to protocol as a spoof attack (using a special AFSS tag)
            new_line = f"{spk_id} {pseudo_utt_id} - AFSS spoof"
            new_protocol_lines.append(new_line)
            
    # Save new protocol
    new_protocol_path = output_dir / "afss_protocol.txt"
    with open(new_protocol_path, "w") as f:
        f.write("\n".join(new_protocol_lines) + "\n")
        
    print(f"AFSS precomputation complete. Saved to {output_dir}")
    print(f"New protocol: {new_protocol_path}")


class AFSSAugmentor:
    """On-the-fly AFSS augmentor (less efficient than precomputing)."""
    
    def __init__(self, vocoder_type: str = "bigvgan", prob: float = 0.5, is_mock: bool = False):
        self.vocoder = AFSSVocoder(vocoder_type, is_mock=is_mock)
        self.prob = prob
        
    def augment(self, audio: np.ndarray, sr: int = 16000) -> Tuple[np.ndarray, bool]:
        """Returns augmented audio and a boolean indicating if it was spoofed."""
        if random.random() < self.prob:
            return self.vocoder.synthesize(audio, sr), True
        return audio, False
