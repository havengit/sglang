#include <sgl_kernel/tensor.h>  // For TensorMatcher and symbolic tensor metadata
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel and PDL helpers

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

namespace {

struct ZigzagReorderKvParams {
  const void* __restrict__ gathered_kv;
  void* __restrict__ key;
  void* __restrict__ value;
  const int32_t* __restrict__ natural_offsets;
  const int32_t* __restrict__ source_offsets;
  uint32_t num_tokens;
  uint32_t num_segments;
  uint32_t num_heads;
  uint32_t k_dim;
  uint32_t v_dim;
};

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kTokensPerBlock = 8;

template <typename T, bool kUsePDL>
__global__ void split_zigzag_gathered_kv_kernel(const __grid_constant__ ZigzagReorderKvParams params) {
  const uint32_t token_begin = blockIdx.x * kTokensPerBlock;
  if (token_begin >= params.num_tokens) {
    return;
  }
  const uint32_t token_count = min(kTokensPerBlock, params.num_tokens - token_begin);

  device::PDLWaitPrimary<kUsePDL>();

  __shared__ int32_t source_tokens[kTokensPerBlock];
  if (threadIdx.x < token_count) {
    const uint32_t token = token_begin + threadIdx.x;
    uint32_t left = 0;
    uint32_t right = params.num_segments;
    while (left + 1 < right) {
      const uint32_t mid = (left + right) / 2;
      if (static_cast<uint32_t>(params.natural_offsets[mid]) <= token) {
        left = mid;
      } else {
        right = mid;
      }
    }
    source_tokens[threadIdx.x] =
        params.source_offsets[left] + static_cast<int32_t>(token - static_cast<uint32_t>(params.natural_offsets[left]));
  }
  __syncthreads();

  const uint32_t head_stride = params.k_dim + params.v_dim;
  const uint32_t gathered_row_stride = params.num_heads * head_stride;
  const uint32_t key_row_stride = params.num_heads * params.k_dim;
  const uint32_t value_row_stride = params.num_heads * params.v_dim;
  for (uint32_t row_inner = threadIdx.x; row_inner < gathered_row_stride; row_inner += blockDim.x) {
    const uint32_t head = row_inner / head_stride;
    const uint32_t inner = row_inner - head * head_stride;
    for (uint32_t token_offset = 0; token_offset < token_count; ++token_offset) {
      const uint32_t token = token_begin + token_offset;
      const T* src = static_cast<const T*>(params.gathered_kv) +
                     static_cast<size_t>(source_tokens[token_offset]) * gathered_row_stride;
      if (inner < params.k_dim) {
        T* key = static_cast<T*>(params.key) + static_cast<size_t>(token) * key_row_stride;
        key[head * params.k_dim + inner] = src[row_inner];
      } else {
        T* value = static_cast<T*>(params.value) + static_cast<size_t>(token) * value_row_stride;
        value[head * params.v_dim + inner - params.k_dim] = src[row_inner];
      }
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL>
struct SplitZigzagGatheredKv {
  static void
  run(const tvm::ffi::TensorView gathered_kv,
      const tvm::ffi::TensorView key,
      const tvm::ffi::TensorView value,
      const tvm::ffi::TensorView natural_offsets,
      const tvm::ffi::TensorView source_offsets,
      int64_t num_heads,
      int64_t k_dim,
      int64_t v_dim) {
    using namespace host;

    auto Ng = SymbolicSize{"num_gathered_tokens"};
    auto Dg = SymbolicSize{"gathered_dim"};
    auto N = SymbolicSize{"num_tokens"};
    auto Dk = SymbolicSize{"key_dim"};
    auto Dv = SymbolicSize{"value_dim"};
    auto Sn = SymbolicSize{"natural_offset_count"};
    auto Ss = SymbolicSize{"source_offset_count"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({Ng, Dg}).with_dtype<T>().with_device(device).verify(gathered_kv);
    TensorMatcher({N, Dk}).with_dtype<T>().with_device(device).verify(key);
    TensorMatcher({N, Dv}).with_dtype<T>().with_device(device).verify(value);
    TensorMatcher({Sn}).with_dtype<int32_t>().with_device(device).verify(natural_offsets);
    TensorMatcher({Ss}).with_dtype<int32_t>().with_device(device).verify(source_offsets);

    RuntimeCheck(num_heads > 0, "split_zigzag_gathered_kv: num_heads must be positive");
    RuntimeCheck(k_dim > 0, "split_zigzag_gathered_kv: k_dim must be positive");
    RuntimeCheck(v_dim > 0, "split_zigzag_gathered_kv: v_dim must be positive");
    RuntimeCheck(
        Sn.unwrap() == Ss.unwrap() + 1,
        "split_zigzag_gathered_kv: natural_offsets must have one more entry than source_offsets");
    RuntimeCheck(Ng.unwrap() == N.unwrap(), "split_zigzag_gathered_kv: gathered and output token counts must match");
    RuntimeCheck(Dg.unwrap() == num_heads * (k_dim + v_dim), "split_zigzag_gathered_kv: invalid gathered row width");
    RuntimeCheck(Dk.unwrap() == num_heads * k_dim, "split_zigzag_gathered_kv: invalid key row width");
    RuntimeCheck(Dv.unwrap() == num_heads * v_dim, "split_zigzag_gathered_kv: invalid value row width");

    const auto params = ZigzagReorderKvParams{
        .gathered_kv = gathered_kv.data_ptr(),
        .key = key.data_ptr(),
        .value = value.data_ptr(),
        .natural_offsets = static_cast<const int32_t*>(natural_offsets.data_ptr()),
        .source_offsets = static_cast<const int32_t*>(source_offsets.data_ptr()),
        .num_tokens = static_cast<uint32_t>(N.unwrap()),
        .num_segments = static_cast<uint32_t>(Ss.unwrap()),
        .num_heads = static_cast<uint32_t>(num_heads),
        .k_dim = static_cast<uint32_t>(k_dim),
        .v_dim = static_cast<uint32_t>(v_dim),
    };

    LaunchKernel((params.num_tokens + kTokensPerBlock - 1) / kTokensPerBlock, kBlockSize, device.unwrap())
        .enable_pdl(kUsePDL)(split_zigzag_gathered_kv_kernel<T, kUsePDL>, params);
  }
};

}  // namespace
