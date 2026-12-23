# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import (
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget

from ..models.utils import build_model_context

pytestmark = pytest.mark.cpu_test

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


@pytest.mark.parametrize(
    ("image_limit", "max_num_seqs", "num_profile_items"),
    [
        ({"count": 1, "width": 540, "height": 960}, 256, 25),
        ({"count": 1, "width": 540, "height": 960}, 1, 1),
        (1, 256, 1),
    ],
)
def test_profile_items_follow_processed_dummy(
    image_limit: dict[str, int] | int, max_num_seqs: int, num_profile_items: int
):
    ctx = build_model_context(
        MODEL,
        model_config_kwargs={"max_model_len": 32768},
        limit_mm_per_prompt={"image": image_limit, "video": 0},
    )
    vllm_config = VllmConfig(
        model_config=ctx.model_config,
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=8192,
            max_num_seqs=max_num_seqs,
            max_model_len=32768,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    assert budget.mm_max_toks_per_item["image"] == 16384
    assert len(budget.get_dummy_encoder_profile_inputs()) == num_profile_items


def test_kv_consumer_embed_only_modality_does_not_inflate_encoder_budget():
    """KV consumers enable mm_embeds, turning zero-limit modalities into
    embedding-only modalities. Those must still size encoder_cache_size, but
    must not inflate encoder_compute_budget or encoder profiling items."""

    def make_budget(kv_transfer_config: KVTransferConfig | None) -> MultiModalBudget:
        ctx = build_model_context(
            MODEL,
            model_config_kwargs={"max_model_len": 65536},
            limit_mm_per_prompt={"image": 8, "video": 0},
        )
        vllm_config = VllmConfig(
            model_config=ctx.model_config,
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=8192,
                max_num_seqs=8,
                max_model_len=65536,
                is_encoder_decoder=False,
            ),
            device_config=DeviceConfig(device="cpu"),
            kv_transfer_config=kv_transfer_config,
        )
        return MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    baseline = make_budget(None)
    kv_both = make_budget(
        KVTransferConfig(kv_connector="OffloadingConnector", kv_role="kv_both")
    )

    assert kv_both.model_config.get_multimodal_config().enable_mm_embeds is True
    assert kv_both.embed_only_modalities == frozenset({"video"})
    assert kv_both.encoder_compute_budget == baseline.encoder_compute_budget == 16384
    assert kv_both.get_encoder_budget() == baseline.get_encoder_budget() == 16384
    assert (
        len(kv_both.get_dummy_encoder_profile_inputs())
        == len(baseline.get_dummy_encoder_profile_inputs())
        == 1
    )
    assert kv_both.encoder_cache_size > baseline.encoder_cache_size


def test_pure_embed_only_budget_has_zero_compute_and_nonzero_cache():
    model_config = ModelConfig(
        MODEL,
        max_model_len=32768,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_mm_embeds=True,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=8192,
            max_num_seqs=8,
            max_model_len=32768,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    assert budget.encoder_compute_budget == 0
    assert budget.get_encoder_budget() == 0
    assert budget.encoder_cache_size >= 16384
    assert budget.mm_max_toks_per_item == {}
    assert budget.embed_only_modalities == frozenset({"image", "video"})
    assert budget.get_dummy_encoder_profile_inputs() == []
