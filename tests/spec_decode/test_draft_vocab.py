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

"""draft_vocab.py: an EAGLE-3 head's reduced vocabulary, mapped onto the target's."""

import pytest
import torch

from spyre_inference.v1.spec_decode.draft_vocab import (
    check_draft_to_target_table,
    draft_to_target_table,
    expand_to_target_vocab,
    greedy_target_ids,
)

TARGET_VOCAB = 10
# Draft ids 0..3 are target ids 1, 4, 5, 9.
OFFSETS = torch.tensor([1, 3, 3, 6])
TABLE = [1, 4, 5, 9]


def _upstream_compute_logits(draft_logits, offsets, vocab_size):
    """llama_eagle3.Eagle3LlamaForCausalLM.compute_logits's scatter, verbatim."""
    base = torch.arange(draft_logits.shape[1], device=draft_logits.device)
    targets = base + offsets
    logits_new = draft_logits.new_full((draft_logits.shape[0], vocab_size), float("-inf"))
    logits_new[:, targets] = draft_logits
    return logits_new


def test_the_table_is_each_draft_ids_target_id():
    table = draft_to_target_table(OFFSETS)
    assert table.tolist() == TABLE
    assert table.dtype == torch.int64 and table.device.type == "cpu"


def test_the_table_comes_off_a_parameter_without_its_grad():
    table = draft_to_target_table(torch.nn.Parameter(OFFSETS.clone(), requires_grad=False))
    assert type(table) is torch.Tensor and table.tolist() == TABLE


def test_a_checkpoint_without_d2t_maps_each_id_to_itself():
    # Upstream leaves the parameter zero when the checkpoint has no d2t.
    assert draft_to_target_table(torch.zeros(4, dtype=torch.int64)).tolist() == [0, 1, 2, 3]


def test_the_table_must_be_one_offset_per_draft_id():
    with pytest.raises(ValueError, match="one offset per draft id"):
        draft_to_target_table(OFFSETS.view(2, 2))


def test_a_valid_table_passes_the_check():
    check_draft_to_target_table(draft_to_target_table(OFFSETS), TARGET_VOCAB)


@pytest.mark.parametrize(
    ("table", "match"),
    [
        (torch.tensor([1, 4, 5, 10]), "outside the target vocabulary"),
        (torch.tensor([-1, 4, 5, 9]), "outside the target vocabulary"),
        (torch.tensor([1, 4, 4, 9]), "same target id"),
        (torch.arange(TARGET_VOCAB + 1), "larger than the target's"),
    ],
)
def test_a_table_that_would_verify_the_wrong_token_is_refused(table, match):
    with pytest.raises(ValueError, match=match):
        check_draft_to_target_table(table, TARGET_VOCAB)


def test_greedy_maps_only_the_chosen_draft_ids():
    logits = torch.tensor([[0.0, 3.0, 1.0, 2.0], [5.0, 0.0, 0.0, 9.0]])
    assert greedy_target_ids(logits, draft_to_target_table(OFFSETS)).tolist() == [4, 9]


def test_a_full_vocabulary_head_is_its_own_argmax():
    logits = torch.tensor([[0.0, 3.0, 1.0], [5.0, 0.0, 0.0]])
    ids = greedy_target_ids(logits, None)
    assert ids.tolist() == [1, 0] and ids.dtype == torch.int64


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_greedy_matches_upstreams_scatter_then_argmax(dtype):
    """Mapping the argmax is what upstream's full-vocabulary scatter argmaxes to."""
    generator = torch.Generator().manual_seed(0)
    offsets = torch.tensor([0, 2, 2, 5, 7, 7, 7, 9])  # draft ids 0..7 -> 0,3,4,8,11,12,13,16
    logits = torch.randn(16, offsets.numel(), generator=generator).to(dtype)
    upstream = _upstream_compute_logits(logits, offsets, vocab_size=20).argmax(dim=-1)
    assert torch.equal(greedy_target_ids(logits, draft_to_target_table(offsets)), upstream)


def test_the_full_vocabulary_logits_are_upstreams():
    logits = torch.tensor([[0.5, 3.0, 1.0, 2.0]])
    full = expand_to_target_vocab(logits, draft_to_target_table(OFFSETS), TARGET_VOCAB)
    assert torch.equal(full, _upstream_compute_logits(logits, OFFSETS, TARGET_VOCAB))
    assert full.shape == (1, TARGET_VOCAB)
    outside = [i for i in range(TARGET_VOCAB) if i not in TABLE]
    assert torch.isinf(full[0, outside]).all() and (full[0, outside] < 0).all()


def test_a_full_vocabulary_head_needs_no_expansion():
    logits = torch.randn(2, TARGET_VOCAB)
    assert expand_to_target_vocab(logits, None, TARGET_VOCAB) is logits
