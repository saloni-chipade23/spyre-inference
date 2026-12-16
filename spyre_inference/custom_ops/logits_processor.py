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

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from spyre_inference import envs
from spyre_inference.v1.sample import device_greedy

from .lazy_compile import CompileOutermost, maybe_compile
from .utils import convert
from .vocab_parallel_embedding import promote_tied_lm_head


@LogitsProcessor.register_oot(name="LogitsProcessor")
class SpyreLogitsProcessor(CompileOutermost, LogitsProcessor):
    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        """Inside ``device_greedy.activated()``, return ``[rows]`` ids from the card.

        Only EAGLE-3's greedy draft steps activate it, and only once warmup has checked
        the device argmax against the host's. Everything else takes the normal path and
        gets full logits. Soft-cap is not monotonic so it must see the logits; a
        positive scale is monotonic and cannot move the argmax, so it is skipped here,
        but a zero or negative one stays on the host.
        """
        if (
            device_greedy.sampling_active()
            and not skip_gather
            and not self.logits_as_input
            and self.soft_cap is None
            and self.scale > 0
        ):
            ids = self._device_greedy_ids(lm_head, hidden_states, embedding_bias)
            if ids is not None:
                return ids
        return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)

    def _device_greedy_ids(self, lm_head, hidden_states, embedding_bias):
        """``[rows]`` int64 ids on the host, or None to fall back to full logits."""
        promote_tied_lm_head(lm_head)
        # The base projection, not ours: ours D2Hs the logits at tp_size <= 1, which is
        # exactly the copy this path exists to avoid.
        logits = LogitsProcessor._apply_head(self, lm_head, hidden_states, embedding_bias)
        if logits is None:
            return None
        tp = get_tp_group()
        tp_size = lm_head.tp_size
        rank = tp.rank_in_group if tp_size > 1 else 0
        if tp_size <= 1:
            return convert(self._greedy_argmax(logits), device="cpu").to(torch.int64)
        # Vocabulary-parallel: reduce each shard to (value, global index) and gather only
        # those, instead of all-gathering [rows, 32000] to argmax it on the host.
        valid = device_greedy.valid_width(logits.shape[-1], self.org_vocab_size, rank)
        pairs = self._all_gather_pairs(self._greedy_local_argmax(logits, valid, rank))
        return device_greedy.pick_global(convert(pairs, device="cpu"), tp_size)

    @maybe_compile
    def _all_gather_pairs(self, pairs: torch.Tensor) -> torch.Tensor:
        """Gather the ``[rows, 2]`` per-rank winners into ``[rows, 2*tp]``, rank-major.

        Separate from ``_all_gather_logits`` only to keep the two compiled graphs apart:
        this one carries 2 float32 columns a row, that one a whole vocabulary shard.

        ``pad_for_gather`` widens the shard to the element count the compiled all_gather
        insists on; the slice takes the real rows back out.
        """
        rows = pairs.shape[0]
        gathered = tensor_model_parallel_all_gather(device_greedy.pad_for_gather(pairs))
        return gathered[:rows]

    @maybe_compile
    def _greedy_argmax(self, logits: torch.Tensor) -> torch.Tensor:
        return device_greedy.greedy_token_ids(logits, self.org_vocab_size)

    @maybe_compile
    def _greedy_local_argmax(self, logits: torch.Tensor, valid: int, rank: int) -> torch.Tensor:
        return device_greedy.local_argmax(logits, valid, rank)

    def _apply_head(self, lm_head, hidden_states, embedding_bias=None):
        """Project through the lm_head, then D2H the logits on the single-card path.

        The head's ``SpyreUnquantizedLMHeadMethod.apply`` returns logits on Spyre so the
        TP all_gather in ``_gather_logits`` (which also D2Hs) can run on-device.
        Upstream only calls ``_gather_logits`` when ``tp_size > 1``, so with a
        single card the logits would otherwise stay on Spyre and the sampler's
        ``logits.to(torch.float32)`` crashes torch-spyre's ``copy_from_d2d``.
        Move them to CPU here so downstream sampling always gets CPU logits.
        """
        # A model may hand us its embedding table as the head; give it a padded `Wᵀ`
        # on the first call, where the head's identity is finally unambiguous.
        promote_tied_lm_head(lm_head)

        logits = super()._apply_head(lm_head, hidden_states, embedding_bias)
        if lm_head.tp_size <= 1:
            logits = convert(logits, device="cpu")
        return logits

    @maybe_compile
    def _all_gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(logits)

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        # `Platform.use_all_gather()` is constant-True on Spyre, so the gather is always the
        # all-gather form; compiled it lowers to `spyre::all_gather_async`, then D2H for sampling.
        if envs.SPYRE_LOGITS_CPU_GATHER:
            return self._cpu_all_gather_logits(logits)
        return convert(self._all_gather_logits(logits), device="cpu")

    @staticmethod
    def _cpu_all_gather_logits(logits: torch.Tensor) -> torch.Tensor:
        # The device-to-host copy converts every fp16 element on the host, so copying one
        # vocab shard per rank is cheaper than a full-vocab copy on every rank.
        tp = get_tp_group()
        shard = convert(logits, device="cpu").contiguous()
        shards = [torch.empty_like(shard) for _ in range(tp.world_size)]
        dist.all_gather(shards, shard, group=tp.cpu_group)  # ty: ignore[possibly-missing-attribute]
        return torch.cat(shards, dim=-1)
