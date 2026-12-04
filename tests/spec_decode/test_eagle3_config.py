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

"""config.py's EAGLE-3 gate: which configs reach SpyreEagleSpeculator, and why not."""

from types import SimpleNamespace as NS

import pytest
import torch

from spyre_inference.v1.spec_decode.config import (
    normalize_speculative_config,
    uses_eagle,
    validate_eagle3_config,
    verifies_on_batched_decode,
)


def _spec(method: str, gemma4_mtp: bool = False) -> NS:
    return NS(method=method, use_gemma4_mtp=lambda: gemma4_mtp)


@pytest.mark.parametrize(
    ("method", "expected"),
    [("eagle3", True), ("eagle", True), ("mtp", False), ("dflash", False), ("dspark", False)],
)
def test_uses_eagle_is_narrower_than_upstreams_use_eagle(method, expected):
    """Upstream's use_eagle() also covers mtp, dflash and dspark, which other speculators
    serve here."""
    assert uses_eagle(_spec(method)) is expected


def test_uses_eagle_tolerates_no_spec_and_no_method():
    assert not uses_eagle(None)
    assert not uses_eagle(NS(use_gemma4_mtp=lambda: False))


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (None, False),
        (_spec("mtp", gemma4_mtp=True), True),
        (_spec("eagle3"), True),
        (_spec("dflash"), False),
        # The fakes other tests build carry no method.
        (NS(use_gemma4_mtp=lambda: False), False),
    ],
)
def test_the_target_dependent_drafters_verify_on_the_batched_decode_kernel(spec, expected):
    assert verifies_on_batched_decode(spec) is expected


@pytest.mark.parametrize("prefix_cache", [None, False, True])
def test_eagle3_defaults_prefix_caching_off_and_keeps_its_spec(prefix_cache):
    original = dict(method="eagle3", model="head", num_speculative_tokens=3)
    args = NS(speculative_config=original, enable_prefix_caching=prefix_cache)
    normalize_speculative_config(args)
    assert args.speculative_config is original
    assert original == dict(method="eagle3", model="head", num_speculative_tokens=3)
    # An explicit opt-in survives here, and validate_eagle3_config refuses it with a reason.
    assert args.enable_prefix_caching is (prefix_cache is True)


@pytest.fixture
def config():
    spec = NS(
        method="eagle3",
        use_gemma4_mtp=lambda: False,
        draft_model_config=NS(
            architecture="Eagle3LlamaForCausalLM",
            # A speculators-format head leaves use_aux_hidden_state unset: it is on.
            hf_config=NS(eagle_config={}),
            dtype=torch.float16,
            quantization=None,
        ),
        draft_lm_head_quantization=None,
        draft_sample_method="greedy",
        use_local_argmax_reduction=False,
        enable_adaptive_verification=False,
        parallel_drafting=False,
    )
    return NS(
        speculative_config=spec,
        model_config=NS(is_multimodal_model=False, dtype=torch.float16),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=NS(enable_prefix_caching=False),
    )


def test_the_llama_head_on_a_text_target_passes(config):
    validate_eagle3_config(config)


@pytest.mark.parametrize("tp", [1, 4])
def test_tensor_parallel_sizes_pass(config, tp):
    config.parallel_config.tensor_parallel_size = tp
    validate_eagle3_config(config)


@pytest.mark.parametrize("architecture", ["Eagle3LlamaForCausalLM", "LlamaForCausalLMEagle3"])
@pytest.mark.parametrize("sampling", ["greedy", "probabilistic"])
def test_both_llama_head_names_and_both_draft_samplers_pass(config, architecture, sampling):
    config.speculative_config.draft_model_config.architecture = architecture
    config.speculative_config.draft_sample_method = sampling
    validate_eagle3_config(config)


def test_other_methods_are_not_this_gates_concern(config):
    validate_eagle3_config(NS(speculative_config=None))
    config.speculative_config.method = "dflash"
    # The DFlash fields this fake lacks would raise if the gate read them.
    validate_eagle3_config(config)


def _set(path: str, value):
    def apply(config):
        *parents, leaf = path.split(".")
        target = config
        for name in parents:
            target = getattr(target, name)
        setattr(target, leaf, value)

    return apply


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_set("speculative_config.method", "eagle"), "EAGLE-1 heads are not adapted"),
        (
            _set("speculative_config.draft_model_config.architecture", "Eagle3Qwen3ForCausalLM"),
            "Unsupported Spyre EAGLE-3 draft architecture: Eagle3Qwen3ForCausalLM",
        ),
        (
            _set(
                "speculative_config.draft_model_config.hf_config.eagle_config",
                {"use_aux_hidden_state": False},
            ),
            "auxiliary hidden states",
        ),
        (_set("model_config.is_multimodal_model", True), "text targets"),
        (_set("model_config.dtype", torch.bfloat16), "float16"),
        (_set("speculative_config.draft_model_config.dtype", torch.bfloat16), "float16"),
        (_set("speculative_config.draft_model_config.quantization", "fp8"), "unquantized"),
        (_set("speculative_config.draft_lm_head_quantization", "fp8"), "unquantized"),
        (_set("parallel_config.pipeline_parallel_size", 2), "PP=1"),
        (_set("cache_config.enable_prefix_caching", True), "Disable prefix caching"),
        (_set("speculative_config.draft_sample_method", "synthetic"), "'synthetic'"),
        (_set("speculative_config.use_local_argmax_reduction", True), "local_argmax"),
        (_set("speculative_config.enable_adaptive_verification", True), "adaptive"),
        (_set("speculative_config.parallel_drafting", True), "parallel drafting"),
    ],
)
def test_unsupported_configs_fail_before_the_model_loads(config, change, match):
    change(config)
    with pytest.raises(ValueError, match=match):
        validate_eagle3_config(config)
