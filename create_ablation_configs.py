import json
import os
import copy

BASE_CONFIG = {
    "database_path": "./LA/",
    "asv_score_path": "ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt",
    "model_path": "",
    "batch_size": 24,
    "num_epochs": 100,
    "loss": "CCE",
    "track": "LA",
    "eval_all_best": "True",
    "eval_output": "eval_scores_using_best_dev_model.txt",
    "cudnn_deterministic_toggle": "True",
    "cudnn_benchmark_toggle": "False",
    "freq_aug": "False",
    "optim_config": {
        "optimizer": "adam",
        "amsgrad": "False",
        "base_lr": 0.0001,
        "lr_min": 0.000005,
        "betas": [0.9, 0.999],
        "weight_decay": 0.0001,
        "scheduler": "cosine"
    }
}

ablations = {
    "S0_baseline.conf": {
        "codec_augment": "False",
        "model_config": {
            "architecture": "AASIST",
            "nb_samp": 64600,
            "first_conv": 128,
            "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.7, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        }
    },
    "S1_codec.conf": {
        "codec_augment": "True",
        "codec_config": {"codecs": ["mp3", "opus"], "prob": 0.5},
        "model_config": {
            "architecture": "AASIST",
            "nb_samp": 64600,
            "first_conv": 128,
            "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.7, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        }
    },
    "S2_ssl.conf": {
        "codec_augment": "True",
        "codec_config": {"codecs": ["mp3", "opus"], "prob": 0.5},
        "model_config": {
            "architecture": "AASIST_SSL",
            "ssl_mode": "single",
            "ssl_model": "microsoft/wavlm-large",
            "ssl_freeze": "full",
            "ssl_output_dim": 128,
            "spectral_nodes": 23,
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.7, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        }
    },
    "S3_afss.conf": {
        "codec_augment": "True",
        "codec_config": {
            "codecs": ["mp3", "opus"], 
            "prob": 0.5,
            "env_augment": True,
            "env_prob": 0.5,
            "is_mock": False
        },
        "model_config": {
            "architecture": "AASIST_SSL",
            "ssl_mode": "single",
            "ssl_model": "microsoft/wavlm-large",
            "ssl_freeze": "full",
            "ssl_output_dim": 128,
            "spectral_nodes": 23,
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.7, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        }
    },
    "S9_hydra.conf": {
        "codec_augment": "True",
        "adv_augment": "True",
        "adv_epsilon": 0.001,
        "adv_prob": 0.5,
        "codec_config": {
            "codecs": ["mp3", "opus"], 
            "prob": 0.5,
            "env_augment": True,
            "env_prob": 0.5,
            "is_mock": False
        },
        "model_config": {
            "architecture": "HYDRA_GUARD",
            "ssl_mode": "multi",
            "ssl_output_dim": 128,
            "backbone": "mamba_attn",
            "backbone_blocks": 6,
            "backbone_heads": 4,
            "backbone_window": 128,
            "use_native_mamba": True,
            "spectral_nodes": 23,
            "kan_config": {"grid_size": 5, "spline_order": 3},
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.7, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0],
            "multi_task": True,
            "loc_weight": 0.3,
            "sv_weight": 0.2
        }
    }
}

os.makedirs("config/ablation", exist_ok=True)

for filename, specific_config in ablations.items():
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg.update(specific_config)
    with open(f"config/ablation/{filename}", "w") as f:
        json.dump(cfg, f, indent=4)
        
print("Ablation configs generated.")
