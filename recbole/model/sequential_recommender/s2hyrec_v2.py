# -*- coding: utf-8 -*-
# @Time   : 2026/6/9
# @Author : OpenAI
# @Email  : support@openai.com

"""
S2HyRecV2
################################################

A compatibility-oriented PyTorch migration of the TensorFlow implementation in
https://github.com/yduan666/S2HyRec.  Compared with ``s2hyrec.py``, this version
keeps the RecBole model interface while restoring the original implementation's
message aggregation, hypergraph propagation, sequence residual block, and SSL
loss as closely as possible.
"""

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F

from recbole.data.interaction import Interaction
from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss
from recbole.utils import InputType


class S2HyRecV2SelfAttention(nn.Module):
    """Multi-head self-attention used to mimic S2HyRec's TF attention layer.

    The original code projects Q/K/V with dense layers, computes dot-product
    attention with a softmax over keys, concatenates heads, and then applies the
    surrounding residual connection in the caller.
    """

    def __init__(self, hidden_size, n_heads):
        super().__init__()
        if hidden_size % n_heads != 0:
            raise ValueError("hidden_size must be divisible by n_heads")
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def _transpose_for_scores(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.n_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        query = self._transpose_for_scores(self.query(hidden_states))
        key = self._transpose_for_scores(self.key(hidden_states))
        value = self._transpose_for_scores(self.value(hidden_states))
        attention_scores = torch.matmul(query, key.transpose(-1, -2))
        attention_probs = torch.softmax(attention_scores, dim=-1)
        context = torch.matmul(attention_probs, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        return context.view(hidden_states.size(0), hidden_states.size(1), -1)


class S2HyRecV2(SequentialRecommender):
    r"""S2HyRec with TensorFlow-compatible behavior.

    The model still receives RecBole ``Interaction`` batches, but the internal
    math follows the original S2HyRec source rather than the earlier RecBole-like
    rewrite:

    * temporal graph messages use index-based segment-sum aggregation;
    * graph edge dropout is intentionally not applied to message indices, matching
      the original code path where dropped sparse values were not consumed by
      ``messagePropagate``;
    * hypergraph propagation uses three FC residual blocks over the hyperedge
      dimension;
    * sequence dependency uses ``activate(attention(layer_norm(x))) + x``;
    * cross-view SSL uses the original projection matrix and sum-reduced InfoNCE.
    """

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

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
        self.hyper_layer = config["hyper_layer"]
        self.alpha = config["alpha"]
        self.ssl_weight = config["ssl_weight"]
        self.ssl_tau = config["ssl_tau"]
        self.reg_weight = config["reg_weight"]
        self.leaky = config["leaky"]
        self.initializer_range = config["initializer_range"]
        self.left_pad_sequence = config["left_pad_sequence"]
        self.loss_type = config["loss_type"]
        self.pred_num = config["pred_num"]
        self.original_sample_num = config["s2hyrec_train_sample_num"]

        if self.loss_type not in ["HINGE", "BPR"]:
            raise ValueError("S2HyRecV2 supports loss_type in ['HINGE', 'BPR'].")

        self.user_slice_embedding = nn.Parameter(
            torch.empty(self.graph_num, self.n_users, self.embedding_size)
        )
        self.item_slice_embedding = nn.Parameter(
            torch.empty(self.graph_num, self.n_items, self.embedding_size)
        )
        self.user_hyper = nn.Parameter(torch.empty(self.embedding_size, self.hyper_num))
        self.item_hyper = nn.Parameter(torch.empty(self.embedding_size, self.hyper_num))
        self.ssl_projection = nn.Parameter(
            torch.empty(self.embedding_size, self.embedding_size)
        )
        self.position_embedding = nn.Embedding(self.max_seq_length, self.embedding_size)

        self.user_hyper_layers = nn.ModuleList(
            [nn.Linear(self.hyper_num, self.hyper_num) for _ in range(self.hyper_layer)]
        )
        self.item_hyper_layers = nn.ModuleList(
            [nn.Linear(self.hyper_num, self.hyper_num) for _ in range(self.hyper_layer)]
        )
        self.temporal_user_attention = S2HyRecV2SelfAttention(
            self.embedding_size, self.num_attention_heads
        )
        self.temporal_item_attention = S2HyRecV2SelfAttention(
            self.embedding_size, self.num_attention_heads
        )
        self.sequence_attention_layers = nn.ModuleList(
            [
                S2HyRecV2SelfAttention(self.embedding_size, self.num_attention_heads)
                for _ in range(self.att_layer)
            ]
        )
        self.temporal_user_norm = nn.LayerNorm(self.embedding_size)
        self.temporal_item_norm = nn.LayerNorm(self.embedding_size)
        self.sequence_norm = nn.LayerNorm(self.embedding_size)
        self.position_norm = nn.LayerNorm(self.embedding_size)
        self.bpr_loss = BPRLoss()

        self._reset_parameters()
        user_edges, item_edges = self._build_time_slice_edges(dataset)
        for graph_idx, (u_edges, i_edges) in enumerate(zip(user_edges, item_edges)):
            self.register_buffer(f"user_edge_row_{graph_idx}", u_edges[0])
            self.register_buffer(f"user_edge_col_{graph_idx}", u_edges[1])
            self.register_buffer(f"item_edge_row_{graph_idx}", i_edges[0])
            self.register_buffer(f"item_edge_col_{graph_idx}", i_edges[1])

    def _reset_parameters(self):
        for parameter in [
            self.user_slice_embedding,
            self.item_slice_embedding,
            self.user_hyper,
            self.item_hyper,
            self.ssl_projection,
        ]:
            nn.init.normal_(parameter, mean=0.0, std=self.initializer_range)
        nn.init.normal_(
            self.position_embedding.weight, mean=0.0, std=self.initializer_range
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _activate(self, tensor):
        return F.leaky_relu(tensor, negative_slope=self.leaky)

    def _align_sequence_to_original_padding(self, item_seq):
        if not self.left_pad_sequence:
            return item_seq
        aligned = torch.zeros_like(item_seq)
        lengths = (item_seq != 0).sum(dim=1)
        for row, length in enumerate(lengths.tolist()):
            if length > 0:
                aligned[row, -length:] = item_seq[row, :length]
        return aligned

    def _collect_edges_with_time(self, dataset):
        inter_feat = dataset.inter_feat.interaction
        users = inter_feat[self.USER_ID].cpu().numpy()
        items = inter_feat[self.ITEM_ID].cpu().numpy()
        if self.TIME_FIELD is not None and self.TIME_FIELD in inter_feat:
            times = inter_feat[self.TIME_FIELD].cpu().numpy()
        else:
            times = np.arange(len(users), dtype=np.float64)

        edge_user, edge_item, edge_time = [users], [items], [times]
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
        edge_user, edge_item, edge_time = edge_user[valid], edge_item[valid], edge_time[valid]
        if edge_user.size == 0:
            matrix = dataset.inter_matrix(form="coo")
            edge_user = matrix.row.astype(np.int64)
            edge_item = matrix.col.astype(np.int64)
            edge_time = np.arange(edge_user.size, dtype=np.float64)
        stacked = np.stack([edge_user, edge_item, edge_time], axis=1)
        stacked = np.unique(stacked, axis=0)
        users = stacked[:, 0].astype(np.int64)
        items = stacked[:, 1].astype(np.int64)
        times = stacked[:, 2]
        self._set_original_user_sequences(users, items, times)
        return users, items, times

    def _set_original_user_sequences(self, users, items, times):
        order = np.lexsort((times, users))
        sequences = [[] for _ in range(self.n_users)]
        sequence_sets = [set() for _ in range(self.n_users)]
        for idx in order:
            user = int(users[idx])
            item = int(items[idx])
            if user <= 0 or item <= 0:
                continue
            sequences[user].append(item)
            sequence_sets[user].add(item)
        self.original_user_sequences = sequences
        self.original_user_item_sets = sequence_sets
        self.original_train_users = [
            user for user, seq in enumerate(sequences) if len(seq) > 3
        ]

    def _build_time_slice_edges(self, dataset):
        users, items, times = self._collect_edges_with_time(dataset)
        if users.size == 0:
            empty = torch.empty(0, dtype=torch.long)
            return [(empty, empty) for _ in range(self.graph_num)], [
                (empty, empty) for _ in range(self.graph_num)
            ]

        min_time, max_time = times.min(), times.max()
        if max_time <= min_time:
            graph_ids = np.zeros_like(users, dtype=np.int64)
        else:
            interval = (max_time - min_time) / self.graph_num
            graph_ids = ((times - min_time) / (interval + 1e-12)).astype(np.int64)
            graph_ids = np.clip(graph_ids, 0, self.graph_num - 1)

        user_edges, item_edges = [], []
        for graph_idx in range(self.graph_num):
            mask = graph_ids == graph_idx
            matrix = sp.coo_matrix(
                (
                    np.ones(np.sum(mask), dtype=np.float32),
                    (users[mask], items[mask]),
                ),
                shape=(self.n_users, self.n_items),
                dtype=np.float32,
            )
            matrix.sum_duplicates()
            matrix.data[:] = 1.0
            coo = matrix.tocoo()
            user_edges.append(
                (torch.LongTensor(coo.row), torch.LongTensor(coo.col))
            )
            item_edges.append(
                (torch.LongTensor(coo.col), torch.LongTensor(coo.row))
            )
        return user_edges, item_edges

    def _segment_message_propagate(self, src_embedding, tgt_index, src_index, tgt_size):
        output = torch.zeros(
            tgt_size,
            src_embedding.size(1),
            dtype=src_embedding.dtype,
            device=src_embedding.device,
        )
        if src_index.numel() == 0:
            return output
        messages = src_embedding[src_index]
        output.index_add_(0, tgt_index, messages)
        return self._activate(output)

    def _temporal_graph_encode(self):
        user_outputs, item_outputs = [], []
        for graph_idx in range(self.graph_num):
            user_row = getattr(self, f"user_edge_row_{graph_idx}")
            user_col = getattr(self, f"user_edge_col_{graph_idx}")
            item_row = getattr(self, f"item_edge_row_{graph_idx}")
            item_col = getattr(self, f"item_edge_col_{graph_idx}")
            prev_user = self.user_slice_embedding[graph_idx]
            prev_item = self.item_slice_embedding[graph_idx]
            user_layers, item_layers = [], []
            for _ in range(self.gnn_layer):
                next_user = self._segment_message_propagate(
                    prev_item, user_row, user_col, self.n_users
                )
                next_item = self._segment_message_propagate(
                    prev_user, item_row, item_col, self.n_items
                )
                user_layers.append(next_user)
                item_layers.append(next_item)
                prev_user, prev_item = next_user, next_item
            if user_layers:
                user_outputs.append(torch.stack(user_layers, dim=0).mean(dim=0))
                item_outputs.append(torch.stack(item_layers, dim=0).mean(dim=0))
            else:
                user_outputs.append(prev_user)
                item_outputs.append(prev_item)

        user_sequence = torch.stack(user_outputs, dim=1)
        item_sequence = torch.stack(item_outputs, dim=1)
        user_hidden = self.temporal_user_norm(user_sequence)
        item_hidden = self.temporal_item_norm(item_sequence)
        user_attn = self.temporal_user_attention(user_hidden)
        item_attn = self.temporal_item_attention(item_hidden)
        return user_attn.mean(dim=1), item_attn.mean(dim=1)

    def _hyper_propagate(self, node_embedding, incidence, layers):
        hyper_embedding = self._activate(torch.matmul(incidence.transpose(0, 1), node_embedding))
        for layer in layers:
            residual = layer(hyper_embedding.transpose(0, 1)).transpose(0, 1)
            hyper_embedding = self._activate(residual) + hyper_embedding
        return self._activate(torch.matmul(incidence, hyper_embedding))

    def _global_hypergraph_encode(self):
        user_base = self.user_slice_embedding.mean(dim=0)
        item_base = self.item_slice_embedding.mean(dim=0)
        user_incidence = torch.matmul(user_base, self.user_hyper)
        item_incidence = torch.matmul(item_base, self.item_hyper)
        global_user = self._hyper_propagate(
            user_base, user_incidence, self.user_hyper_layers
        )
        global_item = self._hyper_propagate(
            item_base, item_incidence, self.item_hyper_layers
        )
        return global_user, global_item

    def _compute_all_embeddings(self):
        temporal_user, temporal_item = self._temporal_graph_encode()
        global_user, global_item = self._global_hypergraph_encode()
        final_user = self.alpha * global_user + (1.0 - self.alpha) * temporal_user
        final_item = self.alpha * global_item + (1.0 - self.alpha) * temporal_item
        return final_user, final_item, temporal_user, temporal_item, global_user, global_item

    def _sequence_dependency(self, item_seq, item_all):
        item_seq = self._align_sequence_to_original_padding(item_seq)
        batch_size, seq_len = item_seq.size()
        mask = (item_seq != 0).float().unsqueeze(1)
        position_ids = torch.arange(seq_len, device=item_seq.device).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, seq_len)
        item_hidden = item_all[item_seq]
        position_hidden = self.position_embedding(position_ids)
        item_context = torch.matmul(mask, item_hidden)
        position_context = torch.matmul(mask, position_hidden)
        sequence_dependency = self.sequence_norm(item_context)
        sequence_dependency = sequence_dependency + self.position_norm(position_context)
        for attention in self.sequence_attention_layers:
            attention_input = self.sequence_norm(sequence_dependency)
            attention_output = attention(attention_input)
            sequence_dependency = self._activate(attention_output) + sequence_dependency
        return sequence_dependency.sum(dim=1)

    def _pair_score(self, user_embedding, sequence_embedding, item_embedding):
        return torch.sum(user_embedding * item_embedding, dim=-1) + torch.sum(
            sequence_embedding * item_embedding, dim=-1
        )

    def _original_ssl_loss(self, global_embedding, temporal_embedding, index):
        unique_index = torch.unique(index)
        if unique_index.numel() == 0:
            return torch.zeros((), dtype=global_embedding.dtype, device=global_embedding.device)
        global_view = F.normalize(global_embedding[unique_index], dim=-1)
        temporal_view = torch.matmul(temporal_embedding[unique_index], self.ssl_projection)
        temporal_view = F.normalize(temporal_view, dim=-1)
        pos_score = torch.exp(
            torch.sum(global_view * temporal_view, dim=-1) / self.ssl_tau
        )
        neg_score = torch.exp(
            torch.matmul(temporal_view, global_view.transpose(0, 1)) / self.ssl_tau
        ).sum(dim=1)
        return torch.sum(-torch.log(pos_score / (neg_score + 1e-8) + 1e-8))

    def _regularization_loss(self):
        reg_loss = torch.zeros((), device=self.user_slice_embedding.device)
        for parameter in [
            self.user_slice_embedding,
            self.item_slice_embedding,
            self.user_hyper,
            self.item_hyper,
            self.ssl_projection,
            self.position_embedding.weight,
        ]:
            reg_loss = reg_loss + torch.sum(parameter * parameter) / 2
        for module in list(self.user_hyper_layers) + list(self.item_hyper_layers):
            reg_loss = reg_loss + torch.sum(module.weight * module.weight) / 2
            if module.bias is not None:
                reg_loss = reg_loss + torch.sum(module.bias * module.bias) / 2
        return reg_loss

    def _make_sequence_tensor_from_history(self, history):
        history = list(history)[-self.max_seq_length :]
        item_seq = torch.zeros(self.max_seq_length, dtype=torch.long)
        if history:
            item_seq[: len(history)] = torch.LongTensor(history)
        return item_seq, len(history)

    def _sample_negative_item(self, user):
        interacted_items = self.original_user_item_sets[user]
        while True:
            item = np.random.randint(1, self.n_items)
            if item not in interacted_items:
                return item

    def sample_original_interaction(self, batch_user_num=None, sample_num=None):
        if not self.original_train_users:
            raise ValueError(
                "S2HyRecV2 original training mode requires users with at least "
                "four training interactions."
            )
        batch_user_num = batch_user_num or len(self.original_train_users)
        sample_num = sample_num or self.original_sample_num
        replace = batch_user_num > len(self.original_train_users)
        users = np.random.choice(self.original_train_users, batch_user_num, replace=replace)
        batch_users, batch_pos, batch_neg, batch_seq, batch_len = [], [], [], [], []
        for user in users:
            seq = self.original_user_sequences[int(user)]
            posset = list(seq[:-1])
            if len(posset) <= 1:
                continue
            upper = max(min(self.pred_num + 1, len(posset) - 3), 1)
            choose = np.random.randint(1, upper + 1)
            positive = posset[-choose]
            history = posset[:-choose]
            item_seq, item_len = self._make_sequence_tensor_from_history(history)
            for _ in range(sample_num):
                batch_users.append(int(user))
                batch_pos.append(int(positive))
                batch_neg.append(int(self._sample_negative_item(int(user))))
                batch_seq.append(item_seq)
                batch_len.append(item_len)
        if not batch_users:
            return self.sample_original_interaction(batch_user_num, sample_num)
        return Interaction(
            {
                self.USER_ID: torch.LongTensor(batch_users),
                self.ITEM_SEQ: torch.stack(batch_seq, dim=0),
                self.ITEM_SEQ_LEN: torch.LongTensor(batch_len),
                self.POS_ITEM_ID: torch.LongTensor(batch_pos),
                self.NEG_ITEM_ID: torch.LongTensor(batch_neg),
            }
        )

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        pos_items = interaction[self.POS_ITEM_ID]
        neg_items = interaction[self.NEG_ITEM_ID]
        final_user, final_item, temporal_user, temporal_item, global_user, global_item = (
            self._compute_all_embeddings()
        )
        sequence_embedding = self._sequence_dependency(item_seq, final_item)
        user_embedding = final_user[user]
        pos_score = self._pair_score(
            user_embedding, sequence_embedding, final_item[pos_items]
        )
        neg_score = self._pair_score(
            user_embedding, sequence_embedding, final_item[neg_items]
        )
        if self.loss_type == "BPR":
            loss = self.bpr_loss(pos_score, neg_score)
        else:
            loss = torch.clamp(1.0 - (pos_score - neg_score), min=0.0).mean()
        if self.reg_weight > 0:
            loss = loss + self.reg_weight * self._regularization_loss()
        if self.ssl_weight > 0:
            item_index = torch.cat([pos_items, neg_items], dim=0)
            ssl_loss = self._original_ssl_loss(global_user, temporal_user, user)
            ssl_loss = ssl_loss + self._original_ssl_loss(
                global_item, temporal_item, item_index
            )
            loss = loss + self.ssl_weight * ssl_loss
        return loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        test_item = interaction[self.ITEM_ID]
        final_user, final_item, _, _, _, _ = self._compute_all_embeddings()
        sequence_embedding = self._sequence_dependency(item_seq, final_item)
        return self._pair_score(
            final_user[user], sequence_embedding, final_item[test_item]
        )

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        final_user, final_item, _, _, _, _ = self._compute_all_embeddings()
        sequence_embedding = self._sequence_dependency(item_seq, final_item)
        return torch.matmul(final_user[user] + sequence_embedding, final_item.transpose(0, 1))
