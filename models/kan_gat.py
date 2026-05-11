"""
KAN-Enhanced Graph Attention Layers.

Drop-in replacements for AASIST's GraphAttentionLayer and
HtrgGraphAttentionLayer, using KANLinear instead of nn.Linear.

HYDRA-GUARD Phase 5.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.kan_layers import KANLinear


class KANGraphAttentionLayer(nn.Module):
    """Graph Attention Layer with KAN projections.

    Same API as AASIST's GraphAttentionLayer, but all linear
    projections are replaced with KANLinear for non-linear
    edge functions.
    """

    def __init__(self, in_dim, out_dim, kan_config=None, **kwargs):
        super().__init__()

        cfg = kan_config or {}
        grid_size = cfg.get("grid_size", 5)
        spline_order = cfg.get("spline_order", 3)

        # KAN projections (replacing nn.Linear)
        self.att_proj = KANLinear(in_dim, out_dim, grid_size, spline_order)
        self.att_weight = self._init_new_params(out_dim, 1)

        self.proj_with_att = KANLinear(in_dim, out_dim, grid_size, spline_order)
        self.proj_without_att = KANLinear(
            in_dim, out_dim, grid_size, spline_order
        )

        # Batch norm, dropout, activation (same as AASIST)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)

        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x):
        """x: (#bs, #node, #dim)"""
        x = self.input_drop(x)
        att_map = self._derive_att_map(x)
        x = self._project(x, att_map)
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map(self, x):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_map = torch.matmul(att_map, self.att_weight)
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class KANHtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous Graph Attention Layer with KAN projections.

    Same API as AASIST's HtrgGraphAttentionLayer, with KANLinear
    replacing all linear projections.
    """

    def __init__(self, in_dim, out_dim, kan_config=None, **kwargs):
        super().__init__()

        cfg = kan_config or {}
        grid_size = cfg.get("grid_size", 5)
        spline_order = cfg.get("spline_order", 3)

        # Type projections
        self.proj_type1 = KANLinear(in_dim, in_dim, grid_size, spline_order)
        self.proj_type2 = KANLinear(in_dim, in_dim, grid_size, spline_order)

        # Attention projections
        self.att_proj = KANLinear(in_dim, out_dim, grid_size, spline_order)
        self.att_projM = KANLinear(in_dim, out_dim, grid_size, spline_order)

        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)

        # Projection layers
        self.proj_with_att = KANLinear(in_dim, out_dim, grid_size, spline_order)
        self.proj_without_att = KANLinear(
            in_dim, out_dim, grid_size, spline_order
        )
        self.proj_with_attM = KANLinear(
            in_dim, out_dim, grid_size, spline_order
        )
        self.proj_without_attM = KANLinear(
            in_dim, out_dim, grid_size, spline_order
        )

        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = kwargs.get("temperature", 1.0)

    def forward(self, x1, x2, master=None):
        """
        x1: (#bs, #node, #dim) — e.g., temporal nodes
        x2: (#bs, #node, #dim) — e.g., spectral nodes
        """
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)

        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = torch.cat([x1, x2], dim=1)

        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)

        x = self.input_drop(x)
        att_map = self._derive_att_map(x, num_type1, num_type2)
        master = self._update_master(x, master)
        x = self._project(x, att_map)
        x = self._apply_BN(x)
        x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)

        return x1, x2, master

    def _update_master(self, x, master):
        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)
        return master

    def _pairwise_mul_nodes(self, x):
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)
        return x * x_mirror

    def _derive_att_map_master(self, x, master):
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))
        att_map = torch.matmul(att_map, self.att_weightM)
        att_map = att_map / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))

        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)
        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11
        )
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22
        )
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12
        )
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12
        )

        att_map = att_board / self.temp
        att_map = F.softmax(att_map, dim=-2)
        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _project_master(self, x, master, att_map):
        x1 = self.proj_with_attM(
            torch.matmul(att_map.squeeze(-1).unsqueeze(1), x)
        )
        x2 = self.proj_without_attM(master)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out
