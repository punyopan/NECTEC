"""
Codec Augmentation for voice anti-spoofing training.

Randomly encodes/decodes audio through lossy codecs (MP3, Opus)
to teach the model invariance to compression artifacts.

HYDRA-GUARD Phase 1.
"""
import io
import os
import random
import subprocess
import tempfile
from typing import List, Optional

import numpy as np
import soundfile as sf


class CodecAugmentor:
    """Apply random lossy codec compression to audio during training.

    Supported codecs:
        - mp3: MPEG-1 Audio Layer III via ffmpeg
        - opus: Opus via ffmpeg

    Args:
        codecs: List of codec names to randomly choose from.
        prob: Probability of applying augmentation per sample.
        mp3_bitrates: List of MP3 bitrate options (kbps).
        opus_bitrates: List of Opus bitrate options (kbps).
    """

    # Default bitrate options for each codec
    DEFAULT_MP3_BITRATES = [64, 96, 128, 192, 256, 320]
    DEFAULT_OPUS_BITRATES = [16, 32, 48, 64, 96, 128]

    def __init__(
        self,
        codecs: Optional[List[str]] = None,
        prob: float = 0.5,
        mp3_bitrates: Optional[List[int]] = None,
        opus_bitrates: Optional[List[int]] = None,
    ):
        self.codecs = codecs or ["mp3", "opus"]
        self.prob = prob
        self.mp3_bitrates = mp3_bitrates or self.DEFAULT_MP3_BITRATES
        self.opus_bitrates = opus_bitrates or self.DEFAULT_OPUS_BITRATES

        # Validate codec names
        valid_codecs = {"mp3", "opus"}
        for c in self.codecs:
            if c not in valid_codecs:
                raise ValueError(
                    f"Unknown codec '{c}'. Supported: {valid_codecs}"
                )

        # Check ffmpeg availability
        self._ffmpeg_available = self._check_ffmpeg()

    @staticmethod
    def _check_ffmpeg() -> bool:
        """Check if ffmpeg is available on the system."""
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                check=True,
                timeout=3,
            )
            return True
        except (subprocess.CalledProcessError, FileNotFoundError,
                subprocess.TimeoutExpired):
            return False

    def augment(self, waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Apply random codec augmentation to a waveform.

        Args:
            waveform: 1D numpy array of audio samples (float32).
            sr: Sample rate in Hz.

        Returns:
            Augmented waveform (same shape as input).
        """
        # Randomly skip augmentation
        if random.random() > self.prob:
            return waveform

        if not self._ffmpeg_available:
            # Fallback: simple quantization noise if ffmpeg not available
            return self._fallback_quantize(waveform)

        codec = random.choice(self.codecs)

        if codec == "mp3":
            return self._apply_mp3(waveform, sr)
        elif codec == "opus":
            return self._apply_opus(waveform, sr)

        return waveform

    def _apply_mp3(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        """Encode/decode through MP3."""
        bitrate = random.choice(self.mp3_bitrates)
        return self._ffmpeg_roundtrip(
            waveform, sr,
            encode_fmt="mp3",
            encode_args=["-b:a", f"{bitrate}k", "-ar", str(sr)],
        )

    def _apply_opus(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        """Encode/decode through Opus."""
        bitrate = random.choice(self.opus_bitrates)
        return self._ffmpeg_roundtrip(
            waveform, sr,
            encode_fmt="opus",
            encode_args=["-b:a", f"{bitrate}k", "-ar", str(sr)],
        )

    def _ffmpeg_roundtrip(
        self,
        waveform: np.ndarray,
        sr: int,
        encode_fmt: str,
        encode_args: List[str],
    ) -> np.ndarray:
        """Encode audio to a lossy format and decode it back via ffmpeg.

        Uses temporary files to avoid pipe complexity.
        """
        original_len = len(waveform)

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Write input as WAV
                input_path = os.path.join(tmpdir, "input.wav")
                sf.write(input_path, waveform, sr)

                # Determine output extension
                ext = "ogg" if encode_fmt == "opus" else encode_fmt
                encoded_path = os.path.join(tmpdir, f"encoded.{ext}")
                decoded_path = os.path.join(tmpdir, "decoded.wav")

                # Encode: WAV -> lossy format
                cmd_encode = [
                    "ffmpeg", "-y", "-i", input_path,
                    "-acodec", encode_fmt,
                ] + encode_args + [encoded_path]

                subprocess.run(
                    cmd_encode,
                    capture_output=True,
                    check=True,
                    timeout=10,
                )

                # Decode: lossy format -> WAV
                cmd_decode = [
                    "ffmpeg", "-y", "-i", encoded_path,
                    "-acodec", "pcm_s16le",
                    "-ar", str(sr),
                    "-ac", "1",
                    decoded_path,
                ]

                subprocess.run(
                    cmd_decode,
                    capture_output=True,
                    check=True,
                    timeout=10,
                )

                # Read decoded audio
                decoded, _ = sf.read(decoded_path, dtype="float32")

                # Ensure same length as input
                if len(decoded) >= original_len:
                    return decoded[:original_len]
                else:
                    # Pad if codec changed length slightly
                    padded = np.zeros(original_len, dtype=np.float32)
                    padded[:len(decoded)] = decoded
                    return padded

        except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
                Exception):
            # On any failure, return original audio unchanged
            return waveform

    @staticmethod
    def _fallback_quantize(
        waveform: np.ndarray,
        bits: int = 8,
    ) -> np.ndarray:
        """Fallback: simulate lossy compression via bit-depth quantization.

        Used when ffmpeg is not available (e.g., smoke tests).
        """
        # Randomly choose a low bit depth
        bits = random.choice([6, 8, 10, 12])
        levels = 2 ** bits
        # Quantize and de-quantize
        max_val = np.max(np.abs(waveform)) + 1e-8
        normalized = waveform / max_val
        quantized = np.round(normalized * (levels / 2)) / (levels / 2)
        return (quantized * max_val).astype(np.float32)
