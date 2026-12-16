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

"""The device-greedy reduction has to agree with a plain host argmax, exactly.

These run on the host: they check the arithmetic of the vocabulary-parallel reduction
(mask the pad columns, take each shard's best, gather the pairs, pick the winner), not
the Spyre lowering of it. The card's own argmax is checked against the host's at runtime
by ``warm_and_check``.
"""

import pytest
import torch

from spyre_inference.v1.sample import device_greedy

DRAFT_VOCAB = 32_000
TP = 4
SHARD = 8_192  # 32768 padded / 4 ranks


def _shard(logits: torch.Tensor, rank: int) -> torch.Tensor:
    return logits[:, rank * SHARD : (rank + 1) * SHARD]


def _reduce(logits: torch.Tensor, tp_size: int = TP) -> torch.Tensor:
    """What the TP path computes: per-rank (value, global index), gathered, then picked."""
    pairs = [
        device_greedy.local_argmax(
            _shard(logits, r), device_greedy.valid_width(SHARD, DRAFT_VOCAB, r), r
        )
        for r in range(tp_size)
    ]
    return device_greedy.pick_global(torch.cat(pairs, dim=-1), tp_size)


def _host_argmax(logits: torch.Tensor) -> torch.Tensor:
    masked = logits.clone()
    masked[:, DRAFT_VOCAB:] = float("-inf")
    return masked.float().argmax(dim=-1).to(torch.int64)


def test_valid_width_keeps_exactly_the_real_columns():
    widths = [device_greedy.valid_width(SHARD, DRAFT_VOCAB, r) for r in range(TP)]
    assert sum(widths) == DRAFT_VOCAB
    # 32768 padded - 32000 real = 768 columns dropped, all on the last rank.
    assert widths == [SHARD, SHARD, SHARD, SHARD - 768]


def test_valid_width_is_zero_for_a_rank_that_is_all_padding():
    assert device_greedy.valid_width(SHARD, org_vocab_size=SHARD, rank=1) == 0


def test_an_all_padding_rank_never_wins_the_gather():
    """valid_width 0 must report -inf, not crash on an empty max."""
    rows = 4
    pairs = device_greedy.local_argmax(torch.zeros(rows, SHARD), 0, rank=3)
    assert pairs.shape == (rows, 2)
    assert torch.isneginf(pairs[:, 0]).all()


@pytest.mark.parametrize("rows", [1, 4, 5, 32])
@pytest.mark.parametrize("seed", range(25))
def test_tp_reduction_matches_host_argmax(rows: int, seed: int):
    torch.manual_seed(seed)
    logits = torch.randn(rows, SHARD * TP, dtype=torch.float16)
    assert torch.equal(_reduce(logits), _host_argmax(logits))


def test_all_negative_rows_still_pick_a_real_token():
    """A pad column holds logit 0 and would win an argmax over an all-negative row."""
    torch.manual_seed(0)
    logits = -torch.rand(8, SHARD * TP, dtype=torch.float16) - 1.0
    logits[:, DRAFT_VOCAB:] = 0.0
    ids = _reduce(logits)
    assert (ids < DRAFT_VOCAB).all()
    assert torch.equal(ids, _host_argmax(logits))


def test_cross_shard_tie_takes_the_lowest_index():
    """CPU argmax breaks a tie on the lowest index, and rank order is vocabulary order."""
    logits = torch.full((3, SHARD * TP), -5.0, dtype=torch.float16)
    for row, cols in enumerate([(10, SHARD + 10), (SHARD + 1, 3 * SHARD + 1), (0, 7, 9)]):
        for c in cols:
            logits[row, c] = 4.0
    ids = _reduce(logits)
    assert ids.tolist() == [10, SHARD + 1, 0]
    assert torch.equal(ids, _host_argmax(logits))


def test_single_card_path_matches_host_argmax():
    torch.manual_seed(1)
    logits = torch.randn(6, DRAFT_VOCAB + 768, dtype=torch.float16)
    ids = device_greedy.greedy_token_ids(logits, DRAFT_VOCAB).to(torch.int64)
    assert torch.equal(ids, _host_argmax(logits))


def test_the_slice_drops_a_winning_pad_column():
    """A pad column holds logit 0; over an all-negative row it would win if kept."""
    logits = torch.full((2, DRAFT_VOCAB + 768), -3.0, dtype=torch.float16)
    logits[:, DRAFT_VOCAB:] = 0.0
    logits[:, 11] = -1.0
    assert device_greedy.greedy_token_ids(logits, DRAFT_VOCAB).tolist() == [11, 11]


def test_local_argmax_indices_survive_float32_exactly():
    """The (value, index) pair travels as float32; an index must come back unrounded."""
    logits = torch.full((1, SHARD), -9.0, dtype=torch.float16)
    logits[0, SHARD - 1] = 1.0
    pair = device_greedy.local_argmax(logits, SHARD, TP - 1)
    assert int(pair[0, 1].item()) == (TP - 1) * SHARD + SHARD - 1


def test_sampling_active_is_scoped():
    assert not device_greedy.sampling_active()
    with device_greedy.activated():
        assert device_greedy.sampling_active()
    assert not device_greedy.sampling_active()


def test_warm_and_check_disarms_when_the_head_returns_logits():
    """A torch-spyre without the device argmax leaves full logits; that must not arm."""
    logits = torch.randn(4, DRAFT_VOCAB, dtype=torch.float16)
    assert device_greedy.warm_and_check(lambda _h: logits, torch.zeros(4, 8)) is False


def test_warm_and_check_disarms_when_the_device_op_raises():
    def boom(_h):
        raise RuntimeError("aten.argmax.default is not implemented for spyre")

    assert device_greedy.warm_and_check(boom, torch.zeros(4, 8)) is False


def test_warm_and_check_arms_when_the_ids_agree():
    torch.manual_seed(3)
    logits = torch.randn(5, DRAFT_VOCAB, dtype=torch.float16)
    ids = logits.float().argmax(dim=-1).to(torch.int64)
    calls = iter([ids, logits])
    assert device_greedy.warm_and_check(lambda _h: next(calls), torch.zeros(5, 8)) is True


def test_warm_and_check_disarms_when_the_ids_disagree():
    torch.manual_seed(4)
    logits = torch.randn(5, DRAFT_VOCAB, dtype=torch.float16)
    wrong = logits.float().argmax(dim=-1).to(torch.int64)
    wrong[2] = (wrong[2] + 1) % DRAFT_VOCAB
    calls = iter([wrong, logits])
    assert device_greedy.warm_and_check(lambda _h: next(calls), torch.zeros(5, 8)) is False


# `_reduce` above fakes the all-gather with `torch.cat`, which accepts any shape; the
# card refuses a shard whose element count is not a multiple of 64.


def _gather_under_the_card_rule(per_rank: list[torch.Tensor]) -> torch.Tensor:
    """`torch.cat`, but refusing exactly what the compiled all_gather refuses."""
    for pairs in per_rank:
        if pairs.numel() % device_greedy.GATHER_SHARD_ELEMS:
            raise ValueError(
                "compiled all_gather needs a shard numel divisible by "
                f"{device_greedy.GATHER_SHARD_ELEMS} (got {pairs.numel()}); "
                "pad the vocab-parallel layer to a 64 multiple."
            )
    return torch.cat(per_rank, dim=-1)


def _reduce_padded(logits: torch.Tensor, tp_size: int = TP) -> torch.Tensor:
    """The real path: pad each shard, gather under the card's rule, slice, pick."""
    rows = logits.shape[0]
    per_rank = [
        device_greedy.pad_for_gather(
            device_greedy.local_argmax(
                _shard(logits, r), device_greedy.valid_width(SHARD, DRAFT_VOCAB, r), r
            )
        )
        for r in range(tp_size)
    ]
    return device_greedy.pick_global(_gather_under_the_card_rule(per_rank)[:rows], tp_size)


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 8, 16, 20, 31, 32, 33, 64])
def test_every_draft_row_width_survives_the_gather_rule(rows: int):
    torch.manual_seed(rows)
    logits = torch.randn(rows, SHARD * TP)
    assert torch.equal(_reduce_padded(logits), _host_argmax(logits))


def test_the_unpadded_shard_is_what_the_card_refused():
    """16 rows x 2 columns = 32 elements, and 32 % 64 != 0."""
    pairs = device_greedy.local_argmax(torch.randn(16, SHARD), SHARD, rank=0)
    assert pairs.numel() == 32
    with pytest.raises(ValueError, match="divisible by 64"):
        _gather_under_the_card_rule([pairs])


@pytest.mark.parametrize("rows", [32, 64, 96])
def test_pad_for_gather_leaves_an_aligned_width_alone(rows: int):
    pairs = device_greedy.local_argmax(torch.randn(rows, SHARD), SHARD, rank=0)
    assert device_greedy.pad_for_gather(pairs) is pairs


def test_padded_rows_could_not_win_even_unsliced():
    """Belt and braces: the filler is -inf, so a missing slice cannot corrupt an id."""
    pairs = device_greedy.local_argmax(torch.randn(5, SHARD), SHARD, rank=0)
    padded = device_greedy.pad_for_gather(pairs)
    assert padded.shape[0] == 32
    assert torch.isinf(padded[5:, 0]).all() and (padded[5:, 0] < 0).all()
