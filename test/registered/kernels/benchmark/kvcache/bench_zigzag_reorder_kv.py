from itertools import accumulate

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.kvcache.zigzag_reorder_kv import (
    split_zigzag_gathered_kv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=12,
    stage="base-b-kernel-benchmark",
    runner_config="1-gpu-large",
)


NUM_HEADS = 8
K_DIM = 64
V_DIM = 64
NUM_SEGMENTS = 8
GATHERED_ORDER = [0, 7, 1, 6, 2, 5, 3, 4]


def _torch_reorder_and_split(
    gathered_kv: torch.Tensor,
    gathered_segment_lengths,
    natural_to_gathered,
):
    chunks = torch.split(gathered_kv, gathered_segment_lengths, dim=0)
    natural_kv = torch.cat(
        [chunks[index] for index in natural_to_gathered],
        dim=0,
    )
    key, value = natural_kv.split([K_DIM, V_DIM], dim=-1)
    return key.contiguous(), value.contiguous()


def _jit_reorder_and_split(
    gathered_kv: torch.Tensor,
    natural_offsets: torch.Tensor,
    source_offsets: torch.Tensor,
):
    return split_zigzag_gathered_kv(
        gathered_kv,
        natural_offsets,
        source_offsets,
        k_dim=K_DIM,
        v_dim=V_DIM,
    )


@marker.parametrize("num_tokens", [4096, 131072], [4096])
@marker.benchmark("impl", ["torch", "jit"])
def benchmark(num_tokens: int, impl: str):
    torch.manual_seed(42)
    segment_lengths = [num_tokens // NUM_SEGMENTS] * NUM_SEGMENTS
    gathered_segment_lengths = [segment_lengths[index] for index in GATHERED_ORDER]
    gathered_offsets = [0] + list(accumulate(gathered_segment_lengths))
    natural_offsets = torch.tensor(
        [0] + list(accumulate(segment_lengths)),
        dtype=torch.int32,
        device="cuda",
    )
    gathered_position = {
        natural_index: gathered_index
        for gathered_index, natural_index in enumerate(GATHERED_ORDER)
    }
    natural_to_gathered = [
        gathered_position[natural_index] for natural_index in range(NUM_SEGMENTS)
    ]
    source_offsets = torch.tensor(
        [
            gathered_offsets[gathered_position[natural_index]]
            for natural_index in range(NUM_SEGMENTS)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    gathered_kv = torch.randn(
        num_tokens,
        NUM_HEADS,
        K_DIM + V_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )

    if impl == "torch":
        fn = _torch_reorder_and_split
        args = (
            gathered_kv,
            gathered_segment_lengths,
            natural_to_gathered,
        )
    else:
        fn = _jit_reorder_and_split
        args = (gathered_kv, natural_offsets, source_offsets)

    return marker.do_bench(
        fn,
        input_args=args,
        graph_clone_args=(0,),
        memory_args=(gathered_kv,),
    )


if __name__ == "__main__":
    benchmark.run()
