# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EAGLE-3 Llama heads on Spyre (vllm/model_executor/models/llama_eagle3.py).

Upstream's head, with three changes for the V2 runner's SpyreEagleSpeculator:

- ``d2t`` stays on the host. move_model_to_spyre moves every parameter to the card, and
  SpyreLogitsProcessor returns the logits on the host, so upstream's ``arange + d2t``
  would mix devices.
- compute_logits builds the full-vocabulary logits on the host for probabilistic
  drafting, and with ``draft_vocab=True`` returns the draft-vocabulary logits that
  greedy drafting argmaxes, so no step pays a vocabulary-wide scatter.
- combine_hidden_states (the optional norms, then fc) compiles as one graph, so the
  fused target state is made on the card from the auxiliary states already there.
"""

from collections.abc import Iterable
from typing import cast

import torch
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM, LlamaDecoderLayer

from spyre_inference.v1.spec_decode.draft_vocab import (
    check_draft_to_target_table,
    draft_to_target_table,
    expand_to_target_vocab,
    greedy_target_ids,
)
from spyre_inference.v1.worker import compile_guard


class SpyreEagle3LlamaForCausalLM(Eagle3LlamaForCausalLM):
    # The target id of every draft id, on the host; None for a full-vocabulary head.
    draft_to_target: torch.Tensor | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loaded = super().load_weights(weights)
        self._keep_draft_to_target_on_host()
        return loaded

    def _keep_draft_to_target_on_host(self) -> None:
        offsets = self._parameters.get("draft_id_to_target_id")
        if offsets is None:
            return
        table = draft_to_target_table(offsets)
        check_draft_to_target_table(table, self.config.vocab_size)
        # Unregistered, so move_model_to_spyre's model.to() leaves it on the host.
        del self.draft_id_to_target_id
        self.draft_id_to_target_id = None
        self.draft_to_target = table

    @property
    def draft_vocab_size(self) -> int:
        return self.config.draft_vocab_size

    def compute_logits(self, hidden_states: torch.Tensor, draft_vocab: bool = False):
        """The head's logits on the host: the draft vocabulary's with ``draft_vocab``,
        else the target's, ``-inf`` outside the draft vocabulary.

        Inside ``device_greedy.activated()`` the processor returns ``[rows]`` draft ids
        instead, which only the ``draft_vocab`` path can use."""
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None or draft_vocab:
            return logits
        if logits.ndim == 1:
            raise RuntimeError(
                "device-greedy draft ids reached the full-vocabulary path; only "
                "compute_logits(draft_vocab=True) may run inside device_greedy.activated()"
            )
        return expand_to_target_vocab(logits, self.draft_to_target, self.config.vocab_size)

    def greedy_draft_ids(self, draft_logits: torch.Tensor) -> torch.Tensor:
        """Target ids of the draft-vocabulary argmax; only the chosen ids are mapped.

        ``draft_logits`` is ``[rows, draft_vocab]`` on the host path, or the ``[rows]``
        draft ids the card already argmaxed on the device-greedy path."""
        if draft_logits.ndim == 1:
            ids = draft_logits.to(device="cpu", dtype=torch.int64)
            return ids if self.draft_to_target is None else self.draft_to_target[ids]
        return greedy_target_ids(draft_logits, self.draft_to_target)

    def prepare_for_spyre(self) -> None:
        """Compile the target-state fusion as one graph, before the per-block compile."""
        self._combine = torch.compile(super().combine_hidden_states, fullgraph=True, dynamic=False)
        compile_guard.watch(self._combine, "EAGLE-3 combine_hidden_states")

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        combine = self.__dict__.get("_combine")
        if combine is None:
            return super().combine_hidden_states(hidden_states)
        return combine(hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        """The draft's own attention layers, whose attention warmup records."""
        layers = cast("Iterable[LlamaDecoderLayer]", self.model.layers)
        return [layer.self_attn.attn.layer_name for layer in layers]

    def get_draft_attn_causal(self) -> list[bool]:
        return [True] * len(self.model.layers)
