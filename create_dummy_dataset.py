"""
Create a tiny dummy ASVspoof2019 LA dataset for smoke-testing.

This generates:
- Fake .flac audio files (~4 sec of random noise each)
- Protocol files in the exact format expected by AASIST
- Fake ASV scores file

Usage:
    python create_dummy_dataset.py [--num_samples 20] [--output_dir ./LA]
"""
import argparse
import os
import numpy as np
import soundfile as sf


def create_dummy_dataset(output_dir: str = "./LA", num_samples: int = 20):
    """
    Create a minimal fake ASVspoof2019 LA dataset.

    Args:
        output_dir: Root directory for the dataset (default: ./LA)
        num_samples: Number of dummy utterances per split (train/dev/eval)
    """
    sr = 16000        # sample rate
    duration = 4.0    # seconds per clip
    n_samples = int(sr * duration)
    track = "LA"

    # Spoof attack types
    attack_types = ["A01", "A02", "A03", "A04", "A05", "A06"]

    splits = {
        "train": {
            "audio_dir": f"ASVspoof2019_{track}_train/flac",
            "protocol_name": f"ASVspoof2019.{track}.cm.train.trn.txt",
            "is_eval": False,
        },
        "dev": {
            "audio_dir": f"ASVspoof2019_{track}_dev/flac",
            "protocol_name": f"ASVspoof2019.{track}.cm.dev.trl.txt",
            "is_eval": False,
        },
        "eval": {
            "audio_dir": f"ASVspoof2019_{track}_eval/flac",
            "protocol_name": f"ASVspoof2019.{track}.cm.eval.trl.txt",
            "is_eval": True,
        },
    }

    protocol_dir = os.path.join(output_dir, f"ASVspoof2019_{track}_cm_protocols")
    os.makedirs(protocol_dir, exist_ok=True)

    for split_name, split_info in splits.items():
        audio_dir = os.path.join(output_dir, split_info["audio_dir"])
        os.makedirs(audio_dir, exist_ok=True)

        protocol_path = os.path.join(protocol_dir, split_info["protocol_name"])
        lines = []

        for i in range(num_samples):
            utt_id = f"{track}_D_{split_name}_{i:04d}"
            # Half bonafide, half spoof
            if i < num_samples // 2:
                label = "bonafide"
                attack = "-"
            else:
                label = "spoof"
                attack = attack_types[i % len(attack_types)]

            # Generate random audio (white noise)
            audio = np.random.randn(n_samples).astype(np.float32) * 0.01
            flac_path = os.path.join(audio_dir, f"{utt_id}.flac")
            sf.write(flac_path, audio, sr)

            # Protocol line format: SPEAKER_ID UTTERANCE_ID - ATTACK_TYPE LABEL
            speaker_id = f"{track}_{i:04d}"
            line = f"{speaker_id} {utt_id} - {attack} {label}"
            lines.append(line)

        with open(protocol_path, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"[{split_name}] Created {num_samples} dummy files in {audio_dir}")
        print(f"[{split_name}] Protocol: {protocol_path}")

    # Create fake ASV scores file
    asv_score_dir = os.path.join(output_dir, f"ASVspoof2019_{track}_asv_scores")
    os.makedirs(asv_score_dir, exist_ok=True)
    asv_score_path = os.path.join(
        asv_score_dir,
        f"ASVspoof2019.{track}.asv.eval.gi.trl.scores.txt"
    )

    # ASV score format: SPEAKER_ID UTTERANCE_ID ATTACK_TYPE LABEL SCORE
    # We need entries for the eval split utterances
    asv_lines = []
    for i in range(num_samples):
        utt_id = f"{track}_D_eval_{i:04d}"
        speaker_id = f"{track}_{i:04d}"
        if i < num_samples // 2:
            label = "target"
            attack = "-"
            score = np.random.uniform(0.5, 1.0)
        else:
            label = "nontarget"
            attack = attack_types[i % len(attack_types)]
            score = np.random.uniform(-1.0, 0.0)
        asv_lines.append(f"{speaker_id} {utt_id} {attack} {label} {score:.4f}")

    with open(asv_score_path, "w") as f:
        f.write("\n".join(asv_lines) + "\n")
    print(f"[asv_scores] Created: {asv_score_path}")

    print(f"\n✅ Dummy dataset created at: {output_dir}")
    print(f"   Total files: {num_samples * 3} audio + 3 protocols + 1 ASV scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create a dummy ASVspoof2019 LA dataset for smoke testing"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of dummy utterances per split (default: 20)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./LA",
        help="Output directory for dataset (default: ./LA)"
    )
    args = parser.parse_args()
    create_dummy_dataset(args.output_dir, args.num_samples)
