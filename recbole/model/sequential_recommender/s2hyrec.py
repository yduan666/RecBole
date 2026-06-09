# -*- coding: utf-8 -*-
# @Time   : 2026/6/9
# @Author : OpenAI
# @Email  : support@openai.com

"""
S2HyRec
################################################

Reference:
    Shuheng Zhou et al. "S2HyRec: Self-Supervised Hypergraph Learning for
    Sequential Recommendation."

Reference code:
    https://github.com/yduan666/S2HyRec
"""

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.init import xavier_uniform_initialization
from recbole.model.loss import BPRLoss, EmbLoss
from recbole.utils import InputType


class S2HyRec(SequentialRecommender):
    r"""S2HyRec is a sequential recommender with three components:

    * time-sliced user-item graph convolution for temporal collaborative signals;
    * hypergraph propagation for global user/item representations;
    * a sequence-dependency branch for the current user's historical items.

    The implementation follows RecBole's PyTorch model interface and intentionally
    avoids the TensorFlow 1.x runtime used by the original repository.
    """

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super(S2HyRec, self).__init__(config, dataset)

        self.n_users = dataset.num(self.USER_ID)
        self.TIME_FIELD = config["TIME_FIELD"]
        self.time_seq_field = (
            self.TIME_FIELD + config["LIST_SUFFIX"]
            if self.TIME_FIELD is not None
            else None
        )

        self.embedding_size = config["embedding_size"]
        self.graph_num = config["graph_num"]
        self.gnn_layer = config["gnn_layer"]
        self.att_layer = config["att_layer"]
        self.num_attention_heads = config["num_attention_heads"]
        self.hyper_num = config["hyper_num"]
        self.alpha = config["alpha"]
        self.ssl_weight = config["ssl_weight"]
        self.ssl_tau = config["ssl_tau"]
        self.dropout_prob = config["dropout_prob"]
        self.reg_weight = config["reg_weight"]
        self.loss_type = config["loss_type"]
        self.initializer_range = config["initializer_range"]
        self.seq_mode = config["seq_mode"]

        if self.embedding_size % self.num_attention_heads != 0:
            raise ValueError(
                "embedding_size must be divisible by num_attention_heads for S2HyRec."
            )
        if self.seq_mode not in ["sum", "transformer"]:
            raise ValueError("seq_mode must be either 'sum' or 'transformer'.")
        if self.loss_type not in ["HINGE", "BPR"]:
            raise ValueError("loss_type must be either 'HINGE' or 'BPR'.")

        self.user_slice_embedding = nn.Parameter(
            torch.empty(self.graph_num, self.n_users, self.embedding_size)
        )
        self.item_slice_embedding = nn.Parameter(
            torch.empty(self.graph_num, self.n_items, self.embedding_size)
        )
        self.position_embedding = nn.Embedding(
            self.max_seq_length, self.embedding_size, padding_idx=0
        )

        self.user_hyper = nn.Parameter(torch.empty(self.embedding_size, self.hyper_num))
        self.item_hyper = nn.Parameter(torch.empty(self.embedding_size, self.hyper_num))
        self.user_hyper_layers = nn.ModuleList(
            [
                nn.Linear(self.embedding_size, self.embedding_size)
                for _ in range(self.gnn_layer)
            ]
        )
        self.item_hyper_layers = nn.ModuleList(
            [
                nn.Linear(self.embedding_size, self.embedding_size)
                for _ in range(self.gnn_layer)
            ]
        )

        self.temporal_user_attention = nn.MultiheadAttention(
            self.embedding_size,
            self.num_attention_heads,
            dropout=self.dropout_prob,
            batch_first=True,
        )
        self.temporal_item_attention = nn.MultiheadAttention(
            self.embedding_size,
            self.num_attention_heads,
            dropout=self.dropout_prob,
            batch_first=True,
        )
        self.sequence_attention = nn.MultiheadAttention(
            self.embedding_size,
            self.num_attention_heads,
            dropout=self.dropout_prob,
            batch_first=True,
        )

        self.temporal_user_norm = nn.LayerNorm(self.embedding_size)
        self.temporal_item_norm = nn.LayerNorm(self.embedding_size)
        self.sequence_norm = nn.LayerNorm(self.embedding_size)
        self.position_norm = nn.LayerNorm(self.embedding_size)
        self.output_norm = nn.LayerNorm(self.embedding_size)
        self.dropout = nn.Dropout(self.dropout_prob)

        self.bpr_loss = BPRLoss()
        self.reg_loss = EmbLoss()

        self.apply(xavier_uniform_initialization)
        self._reset_parameters()

        user_adj_list, item_adj_list = self._build_time_slice_graphs(dataset)
        for graph_idx, (user_adj, item_adj) in enumerate(
            zip(user_adj_list, item_adj_list)
        ):
            self.register_buffer(f"user_adj_{graph_idx}", user_adj.coalesce())
            self.register_buffer(f"item_adj_{graph_idx}", item_adj.coalesce())

    def _reset_parameters(self):
        nn.init.normal_(self.user_slice_embedding, mean=0.0, std=self.initializer_range)
        nn.init.normal_(self.item_slice_embedding, mean=0.0, std=self.initializer_range)
        nn.init.normal_(self.user_hyper, mean=0.0, std=self.initializer_range)
        nn.init.normal_(self.item_hyper, mean=0.0, std=self.initializer_range)
        nn.init.normal_(
            self.position_embedding.weight, mean=0.0, std=self.initializer_range
        )
        with torch.no_grad():
            self.position_embedding.weight[0].fill_(0)

    def _collect_edges_with_time(self, dataset):
        inter_feat = dataset.inter_feat.interaction
        users = inter_feat[self.USER_ID].cpu().numpy()
        items = inter_feat[self.ITEM_ID].cpu().numpy()
        if self.TIME_FIELD is not None and self.TIME_FIELD in inter_feat:
            times = inter_feat[self.TIME_FIELD].cpu().numpy()
        else:
            times = np.arange(len(users), dtype=np.float64)

        edge_user = [users]
        edge_item = [items]
        edge_time = [times]

        if self.time_seq_field is not None and self.time_seq_field in inter_feat:
            item_seq = inter_feat[self.ITEM_SEQ].cpu().numpy()
            time_seq = inter_feat[self.time_seq_field].cpu().numpy()
            item_seq_len = inter_feat[self.ITEM_SEQ_LEN].cpu().numpy()
            seq_users, seq_items, seq_times = [], [], []
            for row, length in enumerate(item_seq_len):
                length = int(length)
                if length <= 0:
                    continue
                seq_users.append(np.full(length, users[row], dtype=users.dtype))
                seq_items.append(item_seq[row, :length])
                seq_times.append(time_seq[row, :length])
            if seq_users:
                edge_user.append(np.concatenate(seq_users))
                edge_item.append(np.concatenate(seq_items))
                edge_time.append(np.concatenate(seq_times))

        edge_user = np.concatenate(edge_user).astype(np.int64)
        edge_item = np.concatenate(edge_item).astype(np.int64)
        edge_time = np.concatenate(edge_time).astype(np.float64)
        valid = (edge_user > 0) & (edge_item > 0)
        edge_user = edge_user[valid]
        edge_item = edge_item[valid]
        edge_time = edge_time[valid]

        if edge_user.size == 0:
            matrix = dataset.inter_matrix(form="coo")
            edge_user = matrix.row.astype(np.int64)
            edge_item = matrix.col.astype(np.int64)
            edge_time = np.arange(edge_user.size, dtype=np.float64)

        stacked = np.stack([edge_user, edge_item, edge_time], axis=1)
        stacked = np.unique(stacked, axis=0)
        return (
            stacked[:, 0].astype(np.int64),
            stacked[:, 1].astype(np.int64),
            stacked[:, 2],
        )

    def _build_time_slice_graphs(self, dataset):
        users, items, times = self._collect_edges_with_time(dataset)
        if users.size == 0:
            empty = sp.coo_matrix((self.n_users, self.n_items), dtype=np.float32)
            return (
                [self._scipy_to_torch_sparse(empty) for _ in range(self.graph_num)],
                [self._scipy_to_torch_sparse(empty.T) for _ in range(self.graph_num)],
            )

        min_time = times.min()
        max_time = times.max()
        if max_time <= min_time:
            graph_ids = np.zeros_like(users, dtype=np.int64)
        else:
            graph_ids = np.floor(
                (times - min_time) / ((max_time - min_time) / self.graph_num + 1e-12)
            ).astype(np.int64)
            graph_ids = np.clip(graph_ids, 0, self.graph_num - 1)

        user_adj_list = []
        item_adj_list = []
        for graph_idx in range(self.graph_num):
            mask = graph_ids == graph_idx
            if not np.any(mask):
                matrix = sp.coo_matrix((self.n_users, self.n_items), dtype=np.float32)
            else:
                data = np.ones(np.sum(mask), dtype=np.float32)
                matrix = sp.coo_matrix(
                    (data, (users[mask], items[mask])),
                    shape=(self.n_users, self.n_items),
                    dtype=np.float32,
                )
                matrix.sum_duplicates()
                matrix.data[:] = 1.0
            norm_matrix = self._normalize_bipartite_matrix(matrix)
            user_adj_list.append(self._scipy_to_torch_sparse(norm_matrix))
            item_adj_list.append(self._scipy_to_torch_sparse(norm_matrix.T))
        return user_adj_list, item_adj_list

    def _normalize_bipartite_matrix(self, matrix):
        matrix = matrix.tocsr().astype(np.float32)
        user_degree = np.asarray(matrix.sum(axis=1)).flatten()
        item_degree = np.asarray(matrix.sum(axis=0)).flatten()
        user_degree = np.power(user_degree + 1e-7, -0.5)
        item_degree = np.power(item_degree + 1e-7, -0.5)
        return sp.diags(user_degree).dot(matrix).dot(sp.diags(item_degree)).tocoo()

    def _scipy_to_torch_sparse(self, matrix):
        matrix = matrix.tocoo().astype(np.float32)
        indices = torch.LongTensor(np.vstack([matrix.row, matrix.col]))
        values = torch.FloatTensor(matrix.data)
        return torch.sparse_coo_tensor(indices, values, matrix.shape)

    def _get_user_adj(self, graph_idx):
        return getattr(self, f"user_adj_{graph_idx}")

    def _get_item_adj(self, graph_idx):
        return getattr(self, f"item_adj_{graph_idx}")

    def _edge_dropout(self, sparse_tensor):
        if not self.training or self.dropout_prob <= 0:
            return sparse_tensor
        keep_prob = 1.0 - self.dropout_prob
        sparse_tensor = sparse_tensor.coalesce()
        values = sparse_tensor.values()
        if values.numel() == 0:
            return sparse_tensor
        keep_mask = torch.rand(values.shape, device=values.device) < keep_prob
        if keep_mask.sum() == 0:
            return sparse_tensor
        indices = sparse_tensor.indices()[:, keep_mask]
        values = values[keep_mask] / keep_prob
        return torch.sparse_coo_tensor(
            indices, values, sparse_tensor.shape, device=values.device
        ).coalesce()

    def _temporal_graph_encode(self):
        user_outputs, item_outputs = [], []
        for graph_idx in range(self.graph_num):
            user_adj = self._edge_dropout(self._get_user_adj(graph_idx))
            item_adj = self._edge_dropout(self._get_item_adj(graph_idx))
            user_ego = self.user_slice_embedding[graph_idx]
            item_ego = self.item_slice_embedding[graph_idx]
            user_layer_outputs = [user_ego]
            item_layer_outputs = [item_ego]
            for _ in range(self.gnn_layer):
                user_ego = torch.sparse.mm(user_adj, item_ego)
                item_ego = torch.sparse.mm(item_adj, user_layer_outputs[-1])
                user_layer_outputs.append(user_ego)
                item_layer_outputs.append(item_ego)
            user_outputs.append(torch.stack(user_layer_outputs, dim=0).mean(dim=0))
            item_outputs.append(torch.stack(item_layer_outputs, dim=0).mean(dim=0))

        user_seq = torch.stack(user_outputs, dim=1)
        item_seq = torch.stack(item_outputs, dim=1)
        user_seq = self.temporal_user_norm(user_seq)
        item_seq = self.temporal_item_norm(item_seq)
        user_attn, _ = self.temporal_user_attention(user_seq, user_seq, user_seq)
        item_attn, _ = self.temporal_item_attention(item_seq, item_seq, item_seq)
        temporal_user = self.output_norm(user_seq + self.dropout(user_attn)).mean(dim=1)
        temporal_item = self.output_norm(item_seq + self.dropout(item_attn)).mean(dim=1)
        return temporal_user, temporal_item

    def _hyper_graph_encode(self):
        user_base = self.user_slice_embedding.mean(dim=0)
        item_base = self.item_slice_embedding.mean(dim=0)
        user_incidence = F.dropout(
            torch.matmul(user_base, self.user_hyper),
            p=self.dropout_prob,
            training=self.training,
        )
        item_incidence = F.dropout(
            torch.matmul(item_base, self.item_hyper),
            p=self.dropout_prob,
            training=self.training,
        )

        user_hyper_emb = torch.matmul(user_incidence.transpose(0, 1), user_base)
        item_hyper_emb = torch.matmul(item_incidence.transpose(0, 1), item_base)
        for user_layer, item_layer in zip(self.user_hyper_layers, self.item_hyper_layers):
            user_hyper_emb = F.leaky_relu(user_layer(user_hyper_emb)) + user_hyper_emb
            item_hyper_emb = F.leaky_relu(item_layer(item_hyper_emb)) + item_hyper_emb

        global_user = F.leaky_relu(torch.matmul(user_incidence, user_hyper_emb))
        global_item = F.leaky_relu(torch.matmul(item_incidence, item_hyper_emb))
        return global_user, global_item

    def _compute_all_embeddings(self):
        temporal_user, temporal_item = self._temporal_graph_encode()
        global_user, global_item = self._hyper_graph_encode()
        user_all = (1.0 - self.alpha) * temporal_user + self.alpha * global_user
        item_all = (1.0 - self.alpha) * temporal_item + self.alpha * global_item
        return user_all, item_all, temporal_user, temporal_item, global_user, global_item

    def _sequence_context(self, item_seq, item_seq_len, item_all):
        position_ids = torch.arange(
            item_seq.size(1), dtype=torch.long, device=item_seq.device
        ).unsqueeze(0).expand_as(item_seq)
        position_emb = self.position_embedding(position_ids)
        seq_item_emb = item_all[item_seq]
        mask = (item_seq != 0).float().unsqueeze(-1)

        if self.seq_mode == "sum":
            seq_context = torch.sum(seq_item_emb * mask, dim=1, keepdim=True)
            pos_context = torch.sum(position_emb * mask, dim=1, keepdim=True)
            seq_context = self.sequence_norm(seq_context) + self.position_norm(pos_context)
            for _ in range(self.att_layer):
                attn_output, _ = self.sequence_attention(seq_context, seq_context, seq_context)
                seq_context = self.sequence_norm(seq_context + self.dropout(attn_output))
            return seq_context.squeeze(1)

        seq_context = self.sequence_norm(seq_item_emb + position_emb)
        key_padding_mask = item_seq == 0
        for _ in range(self.att_layer):
            attn_output, _ = self.sequence_attention(
                seq_context,
                seq_context,
                seq_context,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            seq_context = self.sequence_norm(seq_context + self.dropout(attn_output))
        return self.gather_indexes(seq_context, item_seq_len - 1)

    def _score(self, user_emb, seq_context, item_emb):
        return torch.sum(user_emb * item_emb, dim=-1) + torch.sum(seq_context * item_emb, dim=-1)

    def _ssl_loss(self, temporal_emb, global_emb, index):
        unique_index = torch.unique(index)
        if unique_index.numel() == 0:
            return torch.zeros((), device=temporal_emb.device)
        temporal = F.normalize(temporal_emb[unique_index], dim=-1)
        global_ = F.normalize(global_emb[unique_index], dim=-1)
        logits = torch.matmul(temporal, global_.transpose(0, 1)) / self.ssl_tau
        labels = torch.arange(unique_index.size(0), device=temporal_emb.device)
        return F.cross_entropy(logits, labels)

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        neg_items = interaction[self.NEG_ITEM_ID]

        user_all, item_all, temporal_user, temporal_item, global_user, global_item = (
            self._compute_all_embeddings()
        )
        seq_context = F.leaky_relu(
            self._sequence_context(item_seq, item_seq_len, item_all)
        )
        user_emb = user_all[user]
        pos_item_emb = item_all[pos_items]
        neg_item_emb = item_all[neg_items]
        pos_score = self._score(user_emb, seq_context, pos_item_emb)
        neg_score = self._score(user_emb, seq_context, neg_item_emb)

        if self.loss_type == "BPR":
            loss = self.bpr_loss(pos_score, neg_score)
        else:
            loss = torch.clamp(1.0 - (pos_score - neg_score), min=0.0).mean()

        if self.reg_weight > 0:
            loss = loss + self.reg_weight * self.reg_loss(
                user_emb, pos_item_emb, neg_item_emb, require_pow=True
            )
        if self.ssl_weight > 0:
            item_index = torch.cat([pos_items, neg_items], dim=0)
            ssl_loss = self._ssl_loss(temporal_user, global_user, user)
            ssl_loss = ssl_loss + self._ssl_loss(temporal_item, global_item, item_index)
            loss = loss + self.ssl_weight * ssl_loss
        return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        user_all, item_all, _, _, _, _ = self._compute_all_embeddings()
        seq_context = F.leaky_relu(
            self._sequence_context(item_seq, item_seq_len, item_all)
        )
        return self._score(user_all[user], seq_context, item_all[test_item])

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        user_all, item_all, _, _, _, _ = self._compute_all_embeddings()
        seq_context = F.leaky_relu(
            self._sequence_context(item_seq, item_seq_len, item_all)
        )
        user_emb = user_all[user]
        scores = torch.matmul(user_emb + seq_context, item_all.transpose(0, 1))
        return scores
