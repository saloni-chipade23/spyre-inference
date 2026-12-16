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

"""Greedy argmax on the Spyre card, for EAGLE-3's draft head.

Ported from the target-sampler version in torch-spyre/spyre-inference#1476
(``feat(sampling): turn device greedy on by default, checked in warmup``), which
deliberately excludes speculative decoding and TP>1. Both exclusions are about the
*target's* sampler: it needs the full ``[B, V]`` logits for rejection sampling, and
its vocabulary-parallel head is gathered on the host.

Neither applies to the **draft** head under greedy drafting. ``_draft`` wants one id
per row and nothing else -- ``draft_vocab.py`` says as much: "Greedy drafting needs
only the argmax, so it maps just the chosen ids". Today we still ship the whole
``[rows, 32000]`` fp16 block to the host to take that argmax there. On the card the
argmax turns that into ``rows`` int32s.

What that is worth, fitted over rows 1..32 of a TP4 trace: ``draft_logits`` costs
**3.16 ms fixed + 0.145 ms a row**. The transfer this removes is therefore 2.2 ms a
decode step at 5 rows (three draft passes) and 13.9 ms at 32 rows -- worth having at a
full batch, nearly nothing at a small one. The 3.16 ms is per call and stays: it is the
collective and the graph dispatch, which a ``[rows, 2]`` gather pays as well.

So the reason to take the argmax on the card is not the bytes. It is that the host
argmax is what forces the draft loop to synchronise -- pass, D2H logits, host argmax,
``d2t``, H2D input ids, next pass, three round trips a step -- and a draft pass measures
7.2 ms to do 0.12 ms of arithmetic. Keeping the ids on the card is the prerequisite for
closing that loop on-device. Doing that also needs ``draft_to_target`` on the card,
which ``_keep_draft_to_target_on_host`` deliberately prevents today, so this change on
its own collects only the per-row transfer above.

At TP>1 the draft head is vocabulary-parallel, so a device argmax after an all-gather
would save nothing. ``local_argmax`` instead reduces each rank's shard to a
``(value, global index)`` pair and gathers only those: 2 numbers a row instead of
32,000. That is what ``use_local_argmax_reduction`` means upstream, and why
``validate_eagle3_config``'s refusal of it ("only reduces TP traffic, which
SpyreLogitsProcessor already gathers on the host") stops applying once the argmax
moves off the host.

**This is inert without torch-spyre #5901** (device argmax matching CPU
``torch.argmax``: lowest index on a tie, NaN's index when a row has NaN) **and #6848**
(the host copy of the small index tensor). ``warm_and_check`` compares the device ids
against the host argmax at every draft row width during warmup and arms the path only
if all of them match, so a torch-spyre without those ops keeps the host path and logs
why. Set ``SPYRE_DRAFT_DEVICE_GREEDY=0`` to force the host path.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_active: ContextVar[bool] = ContextVar("spyre_draft_device_greedy", default=False)


def sampling_active() -> bool:
    """True inside ``activated()``: the logits processor should return ids, not logits."""
    return _active.get()


@contextmanager
def activated() -> Generator[None]:
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


def valid_width(local_vocab: int, org_vocab_size: int, rank: int) -> int:
    """How many of this rank's columns are real vocabulary rather than lm_head padding.

    Rank ``r`` holds global columns ``[r*local_vocab, (r+1)*local_vocab)`` and the pad
    columns are everything from ``org_vocab_size`` up, so they land on the last rank(s)
    only. Slicing them off beats masking them to ``-inf``: upstream's ``_get_logits``
    drops them the same way, and the fill cost two extra passes over the block plus a
    cached mask. Zero means this rank holds nothing but padding.
    """
    return max(0, min(local_vocab, org_vocab_size - rank * local_vocab))


def greedy_token_ids(logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """``[rows, V_padded]`` logits to ``[rows]`` ids, over the real columns only.

    The pad columns hold logit 0 and would win an argmax over a row whose real logits
    are all negative, picking a draft id with no ``d2t`` entry.
    """
    return torch.argmax(logits[:, :vocab_size], dim=-1)


def local_argmax(logits: torch.Tensor, valid: int, rank: int) -> torch.Tensor:
    """This rank's best real column as ``[rows, 2]`` float32 of ``(value, global index)``.

    float32 because the two travel in one all-gather and fp16 cannot hold a vocabulary
    index exactly past 2048; float32 is exact to 2^24, far above any draft vocabulary.
    ``valid`` comes from ``valid_width``; a rank that is all padding reports ``-inf`` so
    it can never win the gather.
    """
    local_vocab = logits.shape[-1]
    if valid <= 0:
        rows = logits.shape[0]
        return torch.stack(
            [
                torch.full((rows,), float("-inf"), dtype=torch.float32, device=logits.device),
                torch.zeros(rows, dtype=torch.float32, device=logits.device),
            ],
            dim=-1,
        )
    values, indices = logits[:, :valid].max(dim=-1)
    return torch.stack(
        [values.to(torch.float32), (indices + rank * local_vocab).to(torch.float32)], dim=-1
    )


GATHER_SHARD_ELEMS = 64
"""The compiled all_gather refuses a shard whose element count is not a multiple of 64.

A ``[rows, 2]`` block of winners holds ``2 * rows`` elements, so every width below 32
rows trips it -- which is every width drafting submits, one row a sequence.
"""


def pad_for_gather(pairs: torch.Tensor) -> torch.Tensor:
    """``[rows, cols]`` padded up to a shard the compiled all_gather will accept.

    The filler is ``-inf`` so a padded row cannot win ``pick_global``.
    """
    rows, cols = pairs.shape[0], pairs.shape[-1]
    pad = -rows % (GATHER_SHARD_ELEMS // cols)
    if not pad:
        return pairs
    filler = torch.full((pad, cols), float("-inf"), dtype=pairs.dtype, device=pairs.device)
    return torch.cat([pairs, filler], dim=0)


def pick_global(gathered: torch.Tensor, tp_size: int) -> torch.Tensor:
    """``[rows]`` int64 ids from the all-gathered ``[rows, 2*tp]`` of ``(value, index)``.

    ``tensor_model_parallel_all_gather`` concatenates the per-rank ``[rows, 2]`` blocks
    along the last dim in rank order, so the reshape below recovers rank as a dim. Ties
    take the lowest rank, and rank order is vocabulary order, which is what CPU
    ``argmax`` does with a tie.
    """
    pairs = gathered.reshape(gathered.shape[0], tp_size, 2)
    winner = pairs[..., 0].argmax(dim=-1)
    rows = torch.arange(pairs.shape[0], device=pairs.device)
    return pairs[rows, winner, 1].to(torch.int64)


def warm_and_check(
    compute_logits: Callable[[torch.Tensor], torch.Tensor],
    hidden_states: torch.Tensor,
    draft_to_target: torch.Tensor | None = None,
) -> bool:
    """Compile the device argmax for one draft row width and check it against the host.

    False keeps the host path: the device op raised (a torch-spyre without #5901 or
    #6848), the processor handed back full logits anyway, or the ids disagree with the
    host argmax. Checked per width because each one compiles its own graph.
    """
    rows = hidden_states.shape[0]
    # Random rows, not the caller's: a dummy batch repeats one token, so its rows share
    # one argmax and a mixed-up or dropped row would not show.
    hidden_states = torch.randn_like(hidden_states)
    try:
        with activated():
            ids = compute_logits(hidden_states)
        if not isinstance(ids, torch.Tensor) or ids.ndim != 1:
            logger.info(
                "Draft device greedy unavailable at %d rows: the head returned logits, "
                "not ids (soft-cap, a non-positive scale, or a full-vocabulary head).",
                rows,
            )
            return False
        logits = compute_logits(hidden_states)
        expected = logits.float().argmax(dim=-1).to(torch.int64)
        if draft_to_target is not None:
            expected = draft_to_target[expected.cpu()]
        if torch.equal(ids.cpu().to(torch.int64), expected.cpu()):
            return True
        disagree = int((ids.cpu().to(torch.int64) != expected.cpu()).sum())
        logger.warning(
            "Draft device greedy disabled: the device argmax differs from the host "
            "argmax on %d of %d rows.",
            disagree,
            rows,
        )
    except Exception:
        logger.warning(
            "Draft device greedy disabled: the device argmax failed in warmup at %d rows.",
            rows,
            exc_info=True,
        )
    return False
