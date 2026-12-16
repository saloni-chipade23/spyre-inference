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

"""EAGLE-3 on the V2 runner: greedy output matches the target alone, with no compile after
warmup and no CPU fallback. TP=1 is exact; TP=4 is checked to a prefix, as the TP=4 baseline is."""

import json
import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.model_quality, pytest.mark.uses_subprocess]

PROMPTS = [
    "Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,",
    "What are the main businesses of IBM? Answer in one sentence.",
    "Read the following context. "
    + "IBM develops computers, software, and consulting services. " * 16
    + "\nName the company described above:",
    "2, 4, 6, 8,",
]
# Different lengths, so the active draft batch shrinks as requests finish.
MAX_TOKENS = [48, 40, 24, 32]

# The default target is gated; EAGLE3_TARGET points the test at another copy of the same weights.
TARGET = os.environ.get("EAGLE3_TARGET", "meta-llama/Llama-3.1-8B-Instruct")
DRAFT = "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3"
ENGINE = dict(
    max_model_len=512,
    max_num_seqs=4,
    max_num_batched_tokens=128,
    compilation_config={"compile_sizes": [1, 16, 32, 64, 128]},
)
ENV = {"SPYRE_ATTN_QUERY_BUCKETS": "1,16,64,128", "SPYRE_MAX_NUM_PARTIAL_PREFILLS": "4"}
# fp16 reduction order differs across TP shards, so the target alone and the speculative run
# can part ways late under TP>1 (measured: one prompt at token 27 of 40, with no EAGLE code
# involved). Every sequence must still agree on at least this many leading tokens.
TP_MIN_COMMON_PREFIX = 16


def _engine_outputs(speculative: bool, tp: int) -> dict:
    from vllm import LLM, SamplingParams

    spec = dict(method="eagle3", model=DRAFT, num_speculative_tokens=3)
    llm = LLM(
        model=TARGET,
        dtype="float16",
        enable_prefix_caching=False,
        disable_log_stats=False,
        speculative_config=spec if speculative else None,
        tensor_parallel_size=tp,
        **ENGINE,
    )
    params = [SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True) for n in MAX_TOKENS]
    results = llm.generate(PROMPTS, params)
    outputs = {"batch": [list(r.outputs[0].token_ids) for r in results]}
    metrics = {m.name: getattr(m, "value", None) for m in llm.get_metrics()}
    outputs["drafted"] = metrics.get("vllm:spec_decode_num_draft_tokens")
    outputs["accepted"] = metrics.get("vllm:spec_decode_num_accepted_tokens")
    # Frees the card for the next engine in this process.
    llm.llm_engine.engine_core.shutdown()
    return outputs


def _both_engines(tp: int) -> dict:
    """Runs in the child: the Triton gate binds the runner at vLLM import."""
    import warnings

    import torch  # noqa: F401  (autoloads torch_spyre)
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)
    reference = _engine_outputs(speculative=False, tp=tp)
    return {"reference": reference, "spec": _engine_outputs(speculative=True, tp=tp)}


def _generate(tp: int) -> dict:
    env = {
        **os.environ,
        "SPYRE_MODEL_RUNNER": "v2",
        "SPYRE_ATTN_KV_LAYOUT": "head_major",
        "SPYRE_COMPILE_GUARD": "error",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "36000",
        **ENV,
    }
    result = subprocess.run(
        [sys.executable, __file__, str(tp)],
        env=env,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert result.returncode == 0 and lines, result.stdout[-4000:] + result.stderr[-6000:]
    return json.loads(lines[-1].removeprefix("RESULT "))


def _common_prefix(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("tp", [1, pytest.param(4, marks=pytest.mark.distributed_tp4)])
def test_eagle3_on_v2_matches_the_target_alone(tp):
    from spyre_testing_plugin.pytest_plugin import spyre_device_count, spyre_hardware_present

    if not spyre_hardware_present():
        pytest.skip("Requires a Spyre accelerator")
    if spyre_device_count() < tp:
        pytest.skip(f"Needs {tp} Spyre cards")
    result = _generate(tp)
    reference, speculative = result["reference"], result["spec"]
    drafted, accepted = speculative["drafted"], speculative["accepted"]
    print(f"EAGLE-3 tp={tp} drafted={drafted} accepted={accepted}")
    if tp == 1:
        assert speculative["batch"] == reference["batch"]
    else:
        assert [len(s) for s in speculative["batch"]] == [len(r) for r in reference["batch"]]
        prefixes = [_common_prefix(s, r) for s, r in zip(speculative["batch"], reference["batch"])]
        assert min(prefixes) >= TP_MIN_COMMON_PREFIX, prefixes
    assert drafted and accepted > 0, speculative


if __name__ == "__main__":
    print("RESULT " + json.dumps(_both_engines(int(sys.argv[1]) if len(sys.argv) > 1 else 1)))
