# -*- coding: utf-8 -*-
# @Time   : 2026/6/9
# @Author : OpenAI
# @Email  : support@openai.com

"""Trainer extensions for S2HyRecV2."""

import json
import pickle
from collections import OrderedDict

import numpy as np
import torch
import torch.cuda.amp as amp
from tqdm import tqdm

from recbole.data.interaction import Interaction
from recbole.trainer.trainer import Trainer
from recbole.utils import get_gpu_usage, set_color


class S2HyRecV2Trainer(Trainer):
    """Trainer with optional original S2HyRec sampled-ranking evaluation.

    Normal RecBole training/evaluation is used unless ``s2hyrec_eval_mode`` is set
    to ``original``.  Original mode expects preprocessed S2HyRec files whose ids
    already match the RecBole ids:

    * ``s2hyrec_sequence_path``: user -> training sequence;
    * ``s2hyrec_tst_int_path``: user -> held-out positive item;
    * ``s2hyrec_test_dict_path``: user -> fixed negative candidates.
    """


    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        if self.config["s2hyrec_train_mode"] != "original":
            return super()._train_epoch(
                train_data,
                epoch_idx,
                loss_func=loss_func,
                show_progress=show_progress,
            )

        self.model.train()
        total_loss = 0.0
        sampled_user_num = self.config["s2hyrec_train_user_num"]
        batch_user_num = max(1, self.config["train_batch_size"] // max(self.config["s2hyrec_train_sample_num"], 1))
        total_step = max((sampled_user_num + batch_user_num - 1) // batch_user_num, 1)
        iter_data = tqdm(
            range(total_step),
            total=total_step,
            ncols=100,
            desc=set_color(f"Train {epoch_idx:>5}", "pink"),
        ) if show_progress else range(total_step)
        scaler = amp.GradScaler(enabled=self.enable_scaler)
        for _ in iter_data:
            interaction = self.model.sample_original_interaction(
                batch_user_num=batch_user_num,
                sample_num=self.config["s2hyrec_train_sample_num"],
            ).to(self.device)
            self.optimizer.zero_grad()
            with torch.autocast(device_type=self.device.type, enabled=self.enable_amp):
                loss = self.model.calculate_loss(interaction)
            self._check_nan(loss)
            scaler.scale(loss).backward()
            if self.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), **self.clip_grad_norm
                )
            scaler.step(self.optimizer)
            scaler.update()
            total_loss += loss.item()
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(
                    set_color("GPU RAM: " + get_gpu_usage(self.device), "yellow")
                )
        return total_loss

    def evaluate(
        self, eval_data, load_best_model=True, model_file=None, show_progress=False
    ):
        if self.config["s2hyrec_eval_mode"] != "original":
            return super().evaluate(
                eval_data,
                load_best_model=load_best_model,
                model_file=model_file,
                show_progress=show_progress,
            )
        return self._evaluate_original_sampled(
            load_best_model=load_best_model,
            model_file=model_file,
            show_progress=show_progress,
        )

    def _load_mapping_file(self, path):
        if path is None:
            raise ValueError("Original S2HyRec evaluation requires all data paths.")
        path = str(path)
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
        else:
            with open(path, "rb") as file:
                data = pickle.load(file)
        if isinstance(data, dict):
            return {int(key): value for key, value in data.items()}
        return {idx: value for idx, value in enumerate(data)}

    def _load_original_eval_data(self):
        sequence = self._load_mapping_file(self.config["s2hyrec_sequence_path"])
        tst_int = self._load_mapping_file(self.config["s2hyrec_tst_int_path"])
        test_dict = self._load_mapping_file(self.config["s2hyrec_test_dict_path"])
        return sequence, tst_int, test_dict

    def _build_sequence_tensor(self, seq):
        max_len = self.config["MAX_ITEM_LIST_LENGTH"]
        seq = list(seq)[-max_len:]
        item_seq = torch.zeros(max_len, dtype=torch.long)
        if seq:
            values = torch.LongTensor(seq)
            item_seq[-len(seq) :] = values
        return item_seq

    @torch.no_grad()
    def _evaluate_original_sampled(
        self, load_best_model=True, model_file=None, show_progress=False
    ):
        if load_best_model:
            checkpoint_file = model_file or self.saved_model_file
            checkpoint = torch.load(checkpoint_file, map_location=self.device)
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.load_other_parameter(checkpoint.get("other_parameter"))
            self.logger.info(
                "Loading model structure and parameters from {}".format(
                    checkpoint_file
                )
            )

        sequence, tst_int, test_dict = self._load_original_eval_data()
        self.model.eval()
        topk = sorted(self.config["topk"])
        test_size = self.config["s2hyrec_test_size"]
        users = [user for user in tst_int if user in sequence and user in test_dict]
        hr_sum = {k: 0.0 for k in topk}
        ndcg_sum = {k: 0.0 for k in topk}

        iterator = tqdm(
            users,
            ncols=100,
            desc=set_color("S2HyRecEval", "pink"),
        ) if show_progress else users

        for user in iterator:
            positive = int(tst_int[user])
            negatives = list(test_dict[user])[: max(test_size - 1, 0)]
            candidates = negatives + [positive]
            item_seq = self._build_sequence_tensor(sequence[user])
            interaction = Interaction(
                {
                    self.config["USER_ID_FIELD"]: torch.full(
                        (len(candidates),), int(user), dtype=torch.long
                    ),
                    self.config["ITEM_ID_FIELD"]: torch.LongTensor(candidates),
                    self.model.ITEM_SEQ: item_seq.unsqueeze(0).repeat(
                        len(candidates), 1
                    ),
                    self.model.ITEM_SEQ_LEN: torch.full(
                        (len(candidates),),
                        min(len(sequence[user]), self.config["MAX_ITEM_LIST_LENGTH"]),
                        dtype=torch.long,
                    ),
                }
            ).to(self.device)
            scores = self.model.predict(interaction).detach().cpu().numpy()
            rank = int(np.where(np.argsort(-scores) == len(candidates) - 1)[0][0])
            for k in topk:
                if rank < k:
                    hr_sum[k] += 1.0
                    ndcg_sum[k] += 1.0 / np.log2(rank + 2)

        user_count = max(len(users), 1)
        result = OrderedDict()
        for k in topk:
            result[f"hit@{k}"] = round(hr_sum[k] / user_count, self.config["metric_decimal_place"])
            result[f"ndcg@{k}"] = round(ndcg_sum[k] / user_count, self.config["metric_decimal_place"])
        self.wandblogger.log_eval_metrics(result, head="eval")
        return result
