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

"""An EAGLE-3 head's reduced draft vocabulary, mapped onto the target's on the host.

The head predicts over a draft vocabulary (32k ids for a 128k Llama-3 target) and ships a
``d2t`` table of per-id offsets: draft id ``i`` is target id ``i + d2t[i]``. Upstream's
compute_logits scatters the draft logits into a full-vocabulary ``-inf`` tensor on every
draft step. Greedy drafting needs only the argmax, so it maps just the chosen ids; the
full-vocabulary logits are built only for probabilistic drafting's rejection sampler.

Kept free of vLLM and Spyre imports so the mapping can be tested on any host.
"""

import torch


def draft_to_target_table(offsets: torch.Tensor) -> torch.Tensor:
    """The target id of every draft id, as a host int64 tensor: ``arange + d2t``."""
    if offsets.ndim != 1:
        raise ValueError(f"d2t must hold one offset per draft id, got shape {tuple(offsets.shape)}")
    offsets = offsets.detach().to(device="cpu", dtype=torch.int64)
    return torch.arange(offsets.numel(), dtype=torch.int64) + offsets


def check_draft_to_target_table(table: torch.Tensor, vocab_size: int) -> None:
    """Refuse a table that sends a draft id outside the target vocabulary or merges two.

    Either would make verification compare against the wrong target token, silently.
    """
    if table.numel() > vocab_size:
        raise ValueError(
            f"The draft vocabulary ({table.numel()}) is larger than the target's ({vocab_size})"
        )
    if table.numel() and (int(table.min()) < 0 or int(table.max()) >= vocab_size):
        raise ValueError(
            f"d2t maps draft ids outside the target vocabulary [0, {vocab_size}): "
            f"min {int(table.min())}, max {int(table.max())}"
        )
    if torch.unique(table).numel() != table.numel():
        raise ValueError("d2t maps two draft ids to the same target id")


def greedy_target_ids(
    draft_logits: torch.Tensor, draft_to_target: torch.Tensor | None
) -> torch.Tensor:
    """Greedy drafts in target ids: the argmax over the draft vocabulary, then only the
    chosen ids through the table."""
    ids = draft_logits.argmax(dim=-1).to(device="cpu", dtype=torch.int64)
    if draft_to_target is None:
        return ids
    return draft_to_target[ids]


def expand_to_target_vocab(
    draft_logits: torch.Tensor, draft_to_target: torch.Tensor | None, vocab_size: int
) -> torch.Tensor:
    """Full-vocabulary logits, ``-inf`` outside the draft vocabulary: upstream's scatter,
    done on the host where Spyre's logits already are."""
    if draft_to_target is None:
        return draft_logits
    full = draft_logits.new_full((draft_logits.shape[0], vocab_size), float("-inf"))
    full[:, draft_to_target.to(draft_logits.device)] = draft_logits
    return full
