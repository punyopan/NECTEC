"""
HYDRA-GUARD: Hybrid Dynamic Reasoning Architecture for
Generalized Universal Artifact Recognition & Defense.

The full assembled model combining:
- Multi-View SSL Frontend (Phase 2-3)
- Mamba-Attention Hybrid Backbone (Phase 4)
- KAN-Enhanced Graph Reasoning (Phase 5)
- Multi-Task Heads (Phase 7)

HYDRA-GUARD Phase 8.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ssl_frontend import SSLFrontend, MockSSLFrontend
from models.mamba_attn_backbone import MambaAttnBackbone
from models.kan_gat import KANGraphAttentionLayer, KANHtrgGraphAttentionLayer
from models.AASIST import GraphPool
from models.multi_task_head import MultiTaskHead


class Model(nn.Module):
    """HYDRA-GUARD full model.

    Config keys:
        ssl_mode: 'single' | 'multi' | 'mock'
        ssl_model: HuggingFace model name (for 'single')
        ssl_freeze: 'full' | 'partial' | 'none'
        ssl_output_dim: SSL output feature dimension
        ssl_cache_dir: path to pre-staged models on Lanta
        mock_ssl_dim: hidden dim for mock mode

        backbone: 'mamba_attn' | 'none'
        backbone_blocks: number of Mamba-Attn blocks
        backbone_heads: attention heads
        backbone_window: sparse attention window size

        kan_config: {"grid_size": int, "spline_order": int}
        gat_dims, pool_ratios, temperatures: graph params

        multi_task: true/false
        loc_weight, sv_weight: loss weights
    """

    def __init__(self, d_args: dict):
        super().__init__()
        self.d_args = d_args

        ssl_mode = d_args.get("ssl_mode", "mock")
        ssl_output_dim = d_args.get("ssl_output_dim", 128)
        kan_config = d_args.get("kan_config", {})
        gat_dims = d_args["gat_dims"]
        pool_ratios = d_args["pool_ratios"]
        temperatures = d_args["temperatures"]

        # ============================================================
        # 1. SSL Frontend
        # ============================================================
        if ssl_mode == "mock":
            mock_dim = d_args.get("mock_ssl_dim", 64)
            nb_samp = d_args.get("nb_samp", 64600)
            self.ssl_frontend = MockSSLFrontend(
                input_samples=nb_samp,
                output_dim=ssl_output_dim,
                mock_dim=mock_dim,
            )
        elif ssl_mode == "single":
            self.ssl_frontend = SSLFrontend(
                ssl_model_name=d_args.get("ssl_model", "microsoft/wavlm-large"),
                output_dim=ssl_output_dim,
                freeze_mode=d_args.get("ssl_freeze", "full"),
                unfreeze_top_n=d_args.get("ssl_unfreeze_top_n", 4),
                ssl_cache_dir=d_args.get("ssl_cache_dir", None),
            )
        elif ssl_mode == "multi":
            from models.multi_ssl_frontend import MultiSSLFrontend
            self.ssl_frontend = MultiSSLFrontend(
                output_dim=ssl_output_dim,
                ssl_cache_dir=d_args.get("ssl_cache_dir", None),
                freeze_mode=d_args.get("ssl_freeze", "full"),
            )
        else:
            raise ValueError(f"Unknown ssl_mode: {ssl_mode}")

        # ============================================================
        # 2. Mamba-Attention Backbone (optional)
        # ============================================================
        use_backbone = d_args.get("backbone", "none") != "none"
        if use_backbone:
            self.backbone = MambaAttnBackbone(
                d_model=ssl_output_dim,
                n_blocks=d_args.get("backbone_blocks", 6),
                n_heads=d_args.get("backbone_heads", 4),
                window_size=d_args.get("backbone_window", 128),
                use_native_mamba=d_args.get("use_native_mamba", False),
            )
        else:
            self.backbone = nn.Identity()

        # ============================================================
        # 3. KAN-Enhanced Graph Reasoning
        # ============================================================
        self.spectral_nodes = d_args.get("spectral_nodes", 23)
        feat_per_node = ssl_output_dim // self.spectral_nodes
        self.feat_per_node = feat_per_node

        self.proj_S = nn.Linear(feat_per_node, gat_dims[0])
        self.proj_T = nn.Linear(ssl_output_dim, gat_dims[0])

        self.pos_S = nn.Parameter(
            torch.randn(1, self.spectral_nodes, gat_dims[0])
        )
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        # KAN-GAT layers
        self.GAT_layer_S = KANGraphAttentionLayer(
            gat_dims[0], gat_dims[0],
            kan_config=kan_config, temperature=temperatures[0],
        )
        self.GAT_layer_T = KANGraphAttentionLayer(
            gat_dims[0], gat_dims[0],
            kan_config=kan_config, temperature=temperatures[1],
        )

        self.HtrgGAT_layer_ST11 = KANHtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1],
            kan_config=kan_config, temperature=temperatures[2],
        )
        self.HtrgGAT_layer_ST12 = KANHtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1],
            kan_config=kan_config, temperature=temperatures[2],
        )
        self.HtrgGAT_layer_ST21 = KANHtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1],
            kan_config=kan_config, temperature=temperatures[2],
        )
        self.HtrgGAT_layer_ST22 = KANHtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1],
            kan_config=kan_config, temperature=temperatures[2],
        )

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        # ============================================================
        # 4. Output Head (Multi-task or simple)
        # ============================================================
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)

        hidden_dim = 5 * gat_dims[1]
        self.use_multi_task = d_args.get("multi_task", False)

        if self.use_multi_task:
            self.head = MultiTaskHead(
                input_dim=hidden_dim,
                frame_dim=ssl_output_dim,
            )
            # Compatibility: also expose out_layer for TTA
            self.out_layer = self.head.cm_head
        else:
            self.out_layer = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor, Freq_aug: bool = False):
        """
        Args:
            x: Raw waveform (batch, samples).
            Freq_aug: Unused (API compatibility).

        Returns:
            last_hidden: Embedding (batch, 5*gat_dims[1]).
            output: Classification logits (batch, 2).
        """
        # ---- SSL Features ----
        ssl_out = self.ssl_frontend(x)  # (B, T, D)

        # ---- Mamba-Attention Backbone ----
        backbone_out = self.backbone(ssl_out)  # (B, T, D)

        # ---- Build Graph Nodes ----
        B, T, D = backbone_out.shape

        # Spectral nodes: max-pool over time
        e_S_raw, _ = torch.max(backbone_out, dim=1)  # (B, D)
        trim_D = self.spectral_nodes * self.feat_per_node
        e_S_raw = e_S_raw[:, :trim_D]
        e_S = e_S_raw.view(B, self.spectral_nodes, self.feat_per_node)
        e_S = self.proj_S(e_S) + self.pos_S

        # Temporal nodes: SSL frame-level features
        e_T = self.proj_T(backbone_out)

        # ---- GAT Processing ----
        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)
        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        # ---- Dual-branch Heterogeneous Cross-Attention ----
        # Branch 1
        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(
            out_T, out_S, master=self.master1
        )
        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)
        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(
            out_T1, out_S1, master=master1
        )
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        # Branch 2
        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(
            out_T, out_S, master=self.master2
        )
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)
        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(
            out_T2, out_S2, master=master2
        )
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        # ---- Dropout + Max Fusion ----
        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        # ---- Readout ----
        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1
        )
        last_hidden = self.drop(last_hidden)

        # ---- Classification ----
        if self.use_multi_task:
            result = self.head(last_hidden, frame_features=backbone_out)
            output = result["cm_out"]
        else:
            output = self.out_layer(last_hidden)

        return last_hidden, output
