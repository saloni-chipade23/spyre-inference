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

"""spec_decode: SpyreEagleSpeculator's propose() and load, against a recording head, and
the Spyre EAGLE-3 head's vocabulary and device handling."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

from spyre_inference.models.eagle3 import SpyreEagle3LlamaForCausalLM
from spyre_inference.v1.spec_decode.draft_vocab import greedy_target_ids
from spyre_inference.v1.worker.spyre import spec_decode
from spyre_inference.v1.worker.spyre.spec_decode import SpyreEagleSpeculator

DRAFT_LAYER = "model.layers.32.self_attn.attn"
HIDDEN = 2
STEPS = 3
BUCKETS = [1, 2, 4, 8, 16]
# Draft ids 0..3 are target ids 1, 4, 5, 9.
TABLE = torch.tensor([1, 4, 5, 9])
NUM_REQS = 3
# One verify step of 1 + STEPS rows per request, 12 tokens padded onto the 16 bucket.
NUM_TOKENS = NUM_REQS * (1 + STEPS)
PADDED_TOKENS = 16
# Each request's last accepted row: all of request 0's drafts, two rejected of request 1.
LAST_ROWS = [3, 5, 11]
TARGET_POSITION = 100


def _bucket(n: int) -> int:
    return next(b for b in BUCKETS if b >= n)


class _Builder:
    def __init__(self) -> None:
        self.published: list[list[int]] = []

    def publish_slot_mapping(self, slots: torch.Tensor) -> None:
        self.published.append(slots.tolist())


class _Head:
    """SpyreDraftModelWrapper's surface over a head whose outputs are its input plus one."""

    def __init__(self, builder: _Builder) -> None:
        self.builder = builder
        self.forwards: list[dict] = []
        self.projected: list[tuple[int, bool]] = []

    def padded_rows(self, num_tokens: int) -> int:
        return _bucket(num_tokens)

    def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        # Three taps of HIDDEN each, summed: row i of the fixture fuses to i.
        return features.view(features.shape[0], 3, HIDDEN).sum(dim=1)

    def __call__(self, *, input_ids, positions, hidden_states):
        self.forwards.append(
            dict(
                num_tokens=input_ids.shape[0],
                positions=positions.tolist(),
                hidden_rows=hidden_states.shape[0],
                slots=self.builder.published[-1] if self.builder.published else None,
            )
        )
        rows = hidden_states[: input_ids.shape[0]]
        return rows + 1, rows + 1

    def compute_logits(self, hidden_states: torch.Tensor, draft_vocab: bool = False):
        self.projected.append((hidden_states.shape[0], draft_vocab))
        # One-hot at draft id (first feature mod the draft vocabulary).
        ids = hidden_states[:, 0].long() % TABLE.numel()
        return torch.nn.functional.one_hot(ids, TABLE.numel()).float()

    def greedy_draft_ids(self, logits: torch.Tensor) -> torch.Tensor:
        return greedy_target_ids(logits, TABLE)


def _fake_prepare_prefill(last_token_indices, step, buffers, batch, *args):
    last_token_indices[: batch.num_reqs] = torch.tensor(batch.last_rows)
    buffers.input_ids[:PADDED_TOKENS] = torch.arange(PADDED_TOKENS)
    buffers.positions[:PADDED_TOKENS] = torch.arange(PADDED_TOKENS) + TARGET_POSITION
    step.fill_(0)


def _fake_prepare_decode(self, input_batch, num_rejected, num_reqs, skip_attn, batch_desc):
    """Upstream's _prepare_decode_inputs: it reads the first draft and the buffers off self."""
    n = self.draft_tokens[:num_reqs, 0].shape[0]
    self.input_buffers.input_ids[:n] = self.draft_tokens[:num_reqs, 0]
    self.sample_src_positions[:n] += 1
    self.input_buffers.query_start_loc[: n + 1] = torch.arange(n + 1)
    if self.advance_draft_positions:
        self.input_buffers.positions[:n] += 1


def _fake_update(
    tokens, step, hidden, out, next_hidden, buffers, sample_src, n, max_len, steps,
    advance_draft_positions,
):  # fmt: skip
    k = int(step)
    out[:n, k] = tokens
    if k >= steps - 1:
        return
    sample_src[:n] += 1
    buffers.input_ids[:n] = tokens
    next_hidden[:n] = hidden
    if advance_draft_positions:
        buffers.positions[:n] += 1


@pytest.fixture
def speculator(monkeypatch):
    contexts: list = []

    def set_forward_context(metadata, vllm_config, num_tokens, slot_mapping):
        contexts.append((metadata, num_tokens))
        return nullcontext()

    monkeypatch.setattr(spec_decode, "set_forward_context", set_forward_context)
    monkeypatch.setattr(spec_decode, "prepare_prefill_inputs", _fake_prepare_prefill)
    monkeypatch.setattr(
        spec_decode.SpyreEagleSpeculator, "_prepare_decode_inputs", _fake_prepare_decode
    )
    monkeypatch.setattr(spec_decode, "update_draft_inputs", _fake_update)

    s = SpyreEagleSpeculator.__new__(SpyreEagleSpeculator)
    builder = _Builder()
    s.builder = builder
    s.contexts = contexts
    s.model = _Head(builder)
    s.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096))
    s.max_model_len_gpu = torch.tensor(4096, dtype=torch.int32)
    s.num_speculative_steps = STEPS
    s.max_num_reqs = 4
    s.draft_logits = None
    s.draft_attn_layer_names = {DRAFT_LAYER}
    s.temperature = torch.zeros(4)
    s.seeds = torch.zeros(4, dtype=torch.int64)
    s.idx_mapping = torch.zeros(4, dtype=torch.int64)
    s.last_token_indices = torch.zeros(4, dtype=torch.int64)
    s.current_draft_step = torch.tensor(0)
    s.sample_src_positions = torch.zeros(4, dtype=torch.int64)
    s.draft_tokens = torch.full((4, STEPS), -7, dtype=torch.int64)
    s.hidden_states = torch.zeros(64, HIDDEN)
    s.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(64, dtype=torch.int32),
        positions=torch.zeros(64, dtype=torch.int64),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
    )
    s.attn_groups = [
        [
            SimpleNamespace(
                layer_names=[DRAFT_LAYER], kv_cache_group_id=0, get_metadata_builder=lambda: builder
            )
        ]
    ]
    s.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=[DRAFT_LAYER])]
    )
    s.slot_calls = []

    def compute_slot_mappings(idx_mapping, query_start_loc, positions, num_tokens):
        # A slot per position, so a step one position further on gets the next slot.
        s.slot_calls.append(num_tokens)
        return (positions[:num_tokens] + 1000).view(1, -1)

    s.block_tables = SimpleNamespace(compute_slot_mappings=compute_slot_mappings)
    s.metadata_steps = []

    def build_uniform_attn_metadata(*, batch_desc, num_reqs, num_query_per_req, step, **kwargs):
        s.metadata_steps.append((step, num_reqs, num_query_per_req))
        return {DRAFT_LAYER: f"draft step {step}"}

    s._build_uniform_attn_metadata = build_uniform_attn_metadata
    return s


def _aux() -> list[torch.Tensor]:
    """Three taps over the padded target batch; row i fuses to i in _Head."""
    rows = torch.arange(PADDED_TOKENS, dtype=torch.float32).view(-1, 1).expand(-1, HIDDEN)
    return [rows.clone(), torch.zeros(PADDED_TOKENS, HIDDEN), torch.zeros(PADDED_TOKENS, HIDDEN)]


def _propose(s, *, num_speculative_tokens=None, dummy_run=False, skip_attn=False, metadata=None):
    batch = SimpleNamespace(
        num_reqs=NUM_REQS,
        last_rows=LAST_ROWS,
        idx_mapping=torch.arange(NUM_REQS),
        seq_lens=torch.tensor([200, 200, 200]),
        seq_lens_cpu_upper_bound=torch.tensor([200, 200, 200]),
    )
    # The target's slots for this step, real tokens only: 12 of the 16-token bucket.
    target_slots = {DRAFT_LAYER: torch.arange(NUM_TOKENS) + 500}
    return s.propose(
        batch,
        {DRAFT_LAYER: "target step"} if metadata is None else metadata,
        target_slots,
        None,
        _aux(),
        torch.ones(NUM_REQS, dtype=torch.int32),
        torch.tensor([0, 2, 0]),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4),
        torch.zeros(4, dtype=torch.int64),
        dummy_run=dummy_run,
        skip_attn_for_dummy_run=skip_attn,
        num_speculative_tokens=num_speculative_tokens,
    )


def test_the_first_pass_runs_the_target_batch_on_the_targets_metadata(speculator):
    _propose(speculator)
    first = speculator.model.forwards[0]
    # The fused state is on the target's padded width, and the pass runs there whole.
    assert (first["num_tokens"], first["hidden_rows"]) == (PADDED_TOKENS, PADDED_TOKENS)
    assert speculator.contexts[0] == ({DRAFT_LAYER: "target step"}, PADDED_TOKENS)


def test_the_first_pass_writes_the_heads_kv_at_the_target_steps_slots(speculator):
    """The head reads its own builders' slots, which set_attn installs after the
    target's; without republishing, it would write where the last draft step pointed."""
    _propose(speculator)
    first = speculator.model.forwards[0]
    expected = list(range(500, 500 + NUM_TOKENS)) + [-1] * (PADDED_TOKENS - NUM_TOKENS)
    assert first["slots"] == expected


def test_each_draft_step_rebuilds_its_slots_one_position_further_on(speculator):
    """EAGLE writes new KV every step (advance_draft_positions): one metadata build per
    step, unlike Gemma-4 MTP's single build."""
    _propose(speculator)
    decodes = speculator.model.forwards[1:]
    assert len(decodes) == STEPS - 1
    assert speculator.slot_calls == [NUM_REQS] * (STEPS - 1)
    assert speculator.metadata_steps == [(1, NUM_REQS, 1), (2, NUM_REQS, 1)]
    assert [c[0] for c in speculator.contexts[1:]] == [
        {DRAFT_LAYER: "draft step 1"},
        {DRAFT_LAYER: "draft step 2"},
    ]
    last = [TARGET_POSITION + r for r in LAST_ROWS]
    for step, forward in enumerate(decodes, start=1):
        positions = [p + step for p in last]
        assert forward["positions"] == positions
        # Three requests run on the 4-row bucket; the padding row writes the null block.
        assert forward["slots"] == [1000 + p for p in positions] + [-1]


def test_greedy_drafts_are_target_ids_through_d2t(speculator):
    tokens = _propose(speculator)
    # The head adds one per pass; rows 3, 5 and 11 are the requests' last accepted ones.
    # First pass: 4, 6, 12 -> draft ids 0, 2, 0; then 5, 7, 13 and 6, 8, 14.
    assert tokens.tolist() == [[1, 4, 5], [5, 9, 1], [1, 4, 5]]
    # Every projection is over the draft vocabulary, one row per request.
    assert speculator.model.projected == [(NUM_REQS, True)] * STEPS


def test_probabilistic_drafts_go_through_upstreams_sampler(speculator):
    speculator.draft_logits = SimpleNamespace(values=torch.zeros(4, STEPS, 10), row_mapping=None)
    sampled = []

    def sample_draft(hidden_states, sample_src_positions, idx_mapping, *args):
        sampled.append(hidden_states.shape[0])
        return torch.full((hidden_states.shape[0],), 7, dtype=torch.int64)

    speculator.sample_draft = sample_draft
    tokens = _propose(speculator)
    assert tokens.tolist() == [[7] * STEPS] * NUM_REQS
    assert sampled == [NUM_REQS] * STEPS and speculator.model.projected == []


def test_no_drafts_still_keeps_the_heads_kv_in_step(speculator):
    tokens = _propose(speculator, num_speculative_tokens=0)
    assert len(speculator.model.forwards) == 1 and speculator.model.projected == []
    assert tokens.tolist() == [[-1] * STEPS] * NUM_REQS


def test_one_draft_skips_the_decode_passes(speculator):
    tokens = _propose(speculator, num_speculative_tokens=1)
    assert len(speculator.model.forwards) == 1 and speculator.slot_calls == []
    assert tokens[:, 0].tolist() == [1, 5, 1]


def test_a_dummy_run_without_attention_writes_only_the_null_block(speculator):
    _propose(speculator, dummy_run=True, skip_attn=True)
    assert speculator.slot_calls == [] and speculator.metadata_steps == []
    assert [c[0] for c in speculator.contexts] == [None] * STEPS
    widths = [len(f["slots"]) for f in speculator.model.forwards]
    assert widths == [PADDED_TOKENS, 4, 4]
    assert all(slot == -1 for f in speculator.model.forwards for slot in f["slots"])


def test_target_metadata_without_the_draft_layer_is_refused(speculator):
    with pytest.raises(RuntimeError, match=DRAFT_LAYER):
        _propose(speculator, metadata={"model.layers.0.self_attn.attn": "target step"})


def test_a_declared_copy_is_kept_and_a_missing_one_shared():
    assert spec_decode._keep_declared_copy(SimpleNamespace(), "has_own_lm_head", None, None)
    own = SimpleNamespace(has_own_embed_tokens=True)
    assert not spec_decode._keep_declared_copy(own, "has_own_embed_tokens", object(), object())


def test_the_sharing_swap_reaches_upstreams_embedding_share(monkeypatch):
    monkeypatch.setattr(eagle_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    original = eagle_utils._should_share
    own, target = torch.nn.Embedding(4, 2), torch.nn.Embedding(4, 2)

    def share(has_own: bool) -> torch.nn.Module:
        draft_inner = torch.nn.Module()
        draft_inner.embed_tokens = own
        target_inner = torch.nn.Module()
        target_inner.embed_tokens = target
        draft = SimpleNamespace(has_own_embed_tokens=has_own)
        with spec_decode._keep_declared_draft_copies():
            eagle_utils.maybe_share_target_embed(draft, draft_inner, target_inner)
        return draft_inner.embed_tokens

    # Upstream would compare the weights; Spyre keeps the drafter's own.
    assert share(has_own=True) is own
    assert share(has_own=False) is target
    assert eagle_utils._should_share is original


class _LoadedHead:
    def __init__(self, reduced: bool, own_head: bool) -> None:
        self.draft_to_target = TABLE if reduced else None
        self.has_own_lm_head = own_head
        self.prepared = False

    def prepare_for_spyre(self) -> None:
        self.prepared = True


@pytest.fixture
def loader(monkeypatch):
    head = {}

    def upstream_load(self, target_model, target_attn_layer_names):
        assert eagle_utils._should_share is spec_decode._keep_declared_copy
        return head["model"]

    monkeypatch.setattr(EagleSpeculator, "load_draft_model", upstream_load)
    monkeypatch.setattr(spec_decode, "check_spyre_model", lambda model, arch: None)
    s = SpyreEagleSpeculator.__new__(SpyreEagleSpeculator)
    s.draft_model_config = SimpleNamespace(architecture="Eagle3LlamaForCausalLM")
    s._place_on_spyre = lambda model: ("on spyre", model)

    def load(model):
        head["model"] = model
        return s.load_draft_model(None, set())

    return load


@pytest.mark.parametrize(("reduced", "own_head"), [(True, True), (False, False), (False, True)])
def test_the_head_is_prepared_and_placed_on_spyre(loader, reduced, own_head):
    model = _LoadedHead(reduced, own_head)
    assert loader(model) == ("on spyre", model) and model.prepared


def test_placing_the_head_moves_it_then_returns_what_compile_for_spyre_returns(monkeypatch):
    """compile_for_spyre returns the model alone, not a (model, count) pair."""
    calls = []
    compiled = object()
    monkeypatch.setattr(spec_decode, "move_model_to_spyre", lambda m, d: calls.append(("move", d)))
    monkeypatch.setattr(
        spec_decode, "compile_for_spyre", lambda m, c: calls.append("compile") or compiled
    )
    s = SpyreEagleSpeculator.__new__(SpyreEagleSpeculator)
    s.spyre_device = "spyre:0"
    s.vllm_config = None
    assert s._place_on_spyre(object()) is compiled
    assert calls == [("move", "spyre:0"), "compile"]


def test_a_reduced_vocabulary_head_without_its_own_lm_head_is_refused(loader):
    with pytest.raises(ValueError, match="must carry its own lm_head"):
        loader(_LoadedHead(reduced=True, own_head=False))


def _head(offsets: torch.Tensor | None) -> SpyreEagle3LlamaForCausalLM:
    """The head's vocabulary state alone: building the layers needs a vLLM config."""
    head = SpyreEagle3LlamaForCausalLM.__new__(SpyreEagle3LlamaForCausalLM)
    torch.nn.Module.__init__(head)
    head.config = SimpleNamespace(vocab_size=10, draft_vocab_size=4)
    head.draft_id_to_target_id = (
        None if offsets is None else torch.nn.Parameter(offsets, requires_grad=False)
    )
    head.lm_head = None
    head.logits_processor = lambda lm_head, hidden: hidden
    return head


def test_d2t_leaves_the_parameters_and_survives_the_move_to_the_device():
    head = _head(torch.tensor([1, 3, 3, 6]))
    head._keep_draft_to_target_on_host()
    assert "draft_id_to_target_id" not in dict(head.named_parameters())
    assert head.draft_id_to_target_id is None
    head.to("meta")  # move_model_to_spyre is model.to(device)
    assert head.draft_to_target is not None and head.draft_to_target.device.type == "cpu"
    assert head.draft_to_target.tolist() == TABLE.tolist()


def test_a_full_vocabulary_head_has_no_table():
    head = _head(None)
    head._keep_draft_to_target_on_host()
    assert head.draft_to_target is None


def test_a_d2t_outside_the_target_vocabulary_fails_at_load():
    with pytest.raises(ValueError, match="outside the target vocabulary"):
        _head(torch.tensor([1, 3, 3, 9]))._keep_draft_to_target_on_host()


def test_the_head_projects_the_draft_vocabulary_or_expands_to_the_targets():
    head = _head(torch.tensor([1, 3, 3, 6]))
    head._keep_draft_to_target_on_host()
    logits = torch.tensor([[0.5, 3.0, 1.0, 2.0]])
    assert head.compute_logits(logits, draft_vocab=True) is logits
    full = head.compute_logits(logits)
    assert full.shape == (1, 10) and full[0, TABLE].tolist() == logits[0].tolist()
    assert head.greedy_draft_ids(logits).tolist() == [4]


def test_the_heads_own_kv_layers_are_all_causal():
    head = _head(None)
    layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=DRAFT_LAYER)))
    head.model = SimpleNamespace(layers=[layer])
    assert head.get_draft_kv_cache_layer_names() == [DRAFT_LAYER]
    assert head.get_draft_attn_causal() == [True]
