import sys
from itertools import accumulate

import pytest
import torch

from sglang.kernels.ops.kvcache.zigzag_reorder_kv import (
    split_zigzag_gathered_kv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _make_segmented_input(dtype, num_heads, k_dim, v_dim, segment_lengths):
    num_tokens = sum(segment_lengths)
    natural = torch.arange(
        num_tokens * num_heads * (k_dim + v_dim),
        dtype=torch.float32,
        device="cuda",
    ).to(dtype)
    natural = natural.view(num_tokens, num_heads, k_dim + v_dim)
    natural_chunks = natural.split(segment_lengths, dim=0)

    gathered_order = list(range(len(segment_lengths)))
    gathered_order = gathered_order[::2] + gathered_order[1::2]
    gathered = torch.cat([natural_chunks[index] for index in gathered_order], dim=0)

    natural_offsets = [0] + list(accumulate(segment_lengths))
    gathered_offsets = [0] + list(
        accumulate(segment_lengths[index] for index in gathered_order)
    )
    gathered_position = {
        natural_index: gathered_index
        for gathered_index, natural_index in enumerate(gathered_order)
    }
    source_offsets = [
        gathered_offsets[gathered_position[natural_index]]
        for natural_index in range(len(segment_lengths))
    ]
    return (
        natural,
        gathered,
        torch.tensor(natural_offsets, dtype=torch.int32, device="cuda"),
        torch.tensor(source_offsets, dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "num_heads,k_dim,v_dim",
    [
        (1, 3, 5),
        (2, 16, 16),
        (8, 64, 64),
    ],
)
@pytest.mark.parametrize(
    "segment_lengths",
    [
        [2, 1, 3, 2],
        [17, 19, 23, 29, 31, 37, 41, 43],
    ],
)
def test_split_zigzag_gathered_kv(
    dtype,
    num_heads,
    k_dim,
    v_dim,
    segment_lengths,
):
    natural, gathered, natural_offsets, source_offsets = _make_segmented_input(
        dtype,
        num_heads,
        k_dim,
        v_dim,
        segment_lengths,
    )

    key, value = split_zigzag_gathered_kv(
        gathered,
        natural_offsets,
        source_offsets,
        k_dim=k_dim,
        v_dim=v_dim,
    )

    torch.testing.assert_close(key, natural[..., :k_dim], rtol=0, atol=0)
    torch.testing.assert_close(value, natural[..., k_dim:], rtol=0, atol=0)
    assert key.is_contiguous()
    assert value.is_contiguous()


def test_split_zigzag_gathered_kv_large_gpt_oss_shape():
    segment_lengths = [512] * 8
    natural, gathered, natural_offsets, source_offsets = _make_segmented_input(
        torch.bfloat16,
        num_heads=8,
        k_dim=64,
        v_dim=64,
        segment_lengths=segment_lengths,
    )

    key, value = split_zigzag_gathered_kv(
        gathered,
        natural_offsets,
        source_offsets,
        k_dim=64,
        v_dim=64,
    )

    torch.testing.assert_close(key, natural[..., :64], rtol=0, atol=0)
    torch.testing.assert_close(value, natural[..., 64:], rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
