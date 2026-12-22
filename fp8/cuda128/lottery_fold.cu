// SPDX-License-Identifier: ISC
// Pearl V4 B200 4x128 lottery-message extraction for CUDA 12.8 / sm_120.
// The input is the FP32 FP8 GEMM accumulator BEFORE peel and unscale. This
// module does not perform the GEMM, keyed BLAKE3, target check, or proof.
// Protocol: zk-pow/src/v4/api/utils.rs::xor_fold_extract at e43a8ff42.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
constexpr int kTileRows = 4;
constexpr int kTileCols = 128;
constexpr int kLanes = 16;
constexpr int kCellsPerLane = kTileRows * kTileCols / kLanes;

__global__ void fold_kernel(const float* __restrict__ accumulator,
                            std::uint32_t* __restrict__ messages,
                            int m, int n) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= kLanes) return;

    std::uint32_t folded = 0;
    #pragma unroll
    for (int step = 0; step < kCellsPerLane; ++step) {
        const int flat = lane * kCellsPerLane + step;
        const int row = tile_row * kTileRows + flat / kTileCols;
        const int col = tile_col * kTileCols + flat % kTileCols;
        const std::uint32_t word = __float_as_uint(accumulator[static_cast<std::size_t>(row) * n + col]);
        folded = folded * 0x9E3779B1u + word;
        folded = (folded << 13) | (folded >> 19);
    }
    const std::size_t tile = static_cast<std::size_t>(tile_row) * (n / kTileCols) + tile_col;
    messages[tile * kLanes + lane] = folded;
}
}  // namespace

// All pointers are CUDA device pointers. Output has (m/4)*(n/128)*16 u32
// entries in row-major tile order. The caller owns allocations and stream.
extern "C" int tominer_fp8_fold_cuda128(const void* accumulator,
                                         void* messages,
                                         int m, int n,
                                         void* cuda_stream) {
    if (!accumulator || !messages || m <= 0 || n <= 0 ||
        m % kTileRows || n % kTileCols || !cuda_stream) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    fold_kernel<<<dim3(n / kTileCols, m / kTileRows), kLanes, 0,
                  static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const float*>(accumulator),
        static_cast<std::uint32_t*>(messages), m, n);
    return static_cast<int>(cudaPeekAtLastError());
}
