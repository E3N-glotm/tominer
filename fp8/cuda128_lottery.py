"""CUDA 12.8 lottery fold and a CPU oracle for the V4 4x128 layout.

This is one kernel of the SM120 port, not a miner backend. Input values must
be the FP32 *pre-peel* accumulator; feeding post-peel output changes proof
bytes. GPU imports and library loading occur only inside fold_gpu().
"""
import ctypes
import struct
from pathlib import Path

ROWS, COLS, LANES = 4, 128, 16
MUL = 0x9E3779B1
MASK = 0xFFFFFFFF


def fold_cpu(matrix, tile_rows=ROWS, tile_cols=COLS):
    """Return 64-byte messages in row-major tile order, as the Rust verifier does.

    Optional geometry permits the upstream 8x8 reference vector; the CUDA
    kernel itself is intentionally restricted to the production 4x128 layout.
    """
    m = len(matrix)
    n = len(matrix[0]) if m else 0
    if (not m or not n or type(tile_rows) is not int or type(tile_cols) is not int
            or tile_rows <= 0 or tile_cols <= 0 or tile_rows * tile_cols % LANES
            or m % tile_rows or n % tile_cols or any(len(row) != n for row in matrix)):
        raise ValueError("expected rectangular matrix divisible by a 16-lane tile")
    result = []
    for tr in range(m // tile_rows):
        for tc in range(n // tile_cols):
            words = []
            for lane in range(LANES):
                acc = 0
                for i in range(tile_rows * tile_cols // LANES):
                    flat = lane * (tile_rows * tile_cols // LANES) + i
                    value = matrix[tr * tile_rows + flat // tile_cols][tc * tile_cols + flat % tile_cols]
                    bits = struct.unpack("<I", struct.pack("<f", value))[0]
                    acc = (acc * MUL + bits) & MASK
                    acc = ((acc << 13) | (acc >> 19)) & MASK
                words.append(acc)
            result.append(struct.pack("<16I", *words))
    return result


def fold_gpu(pre_peel_accumulator, library=None):
    """Run the sm_120 kernel on the caller's current PyTorch CUDA stream."""
    import torch

    data = pre_peel_accumulator
    if (data.ndim != 2 or data.dtype != torch.float32 or not data.is_cuda
            or not data.is_contiguous() or not data.shape[0] or not data.shape[1]
            or data.shape[0] % ROWS or data.shape[1] % COLS):
        raise ValueError("expected contiguous CUDA FP32 matrix with m%4=n%128=0")
    if torch.cuda.get_device_capability(data.device) != (12, 0):
        raise ValueError("CUDA 12.8 fold kernel is restricted to sm_120")
    path = Path(library) if library else Path(__file__).with_name("cuda128") / "libtominer_fp8_fold.so"
    dll = ctypes.CDLL(str(path))
    fn = dll.tominer_fp8_fold_cuda128
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                   ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    m, n = data.shape
    output = torch.empty((m // ROWS, n // COLS, LANES), device=data.device, dtype=torch.int32)
    stream = torch.cuda.current_stream(data.device)
    code = fn(data.data_ptr(), output.data_ptr(), m, n, stream.cuda_stream)
    if code:
        raise RuntimeError(f"CUDA lottery fold launch failed (cudaError {code})")
    return output


def lottery_hits(messages, tiles_per_row, pow_key, bound, hash_message=None):
    """Hash folded messages and return (tile_row, tile_col) below the LE bound.

    GPU output can be converted with ``output.cpu().numpy().tobytes()`` and
    split into 64-byte messages. This CPU handoff is a correctness-first
    implementation; it avoids claiming that the fold kernel is a full miner.
    """
    if (type(tiles_per_row) is not int or tiles_per_row <= 0
            or len(pow_key) != 32 or len(bound) != 32
            or not 0 < int.from_bytes(bound, "little") < 1 << 256):
        raise ValueError("invalid lottery geometry, key, or target")
    if hash_message is None:
        from blake3 import blake3
        hash_message = lambda data: blake3(data, key=pow_key).digest()
    hits = []
    for idx, message in enumerate(messages):
        if len(message) != 64:
            raise ValueError("V4 lottery message must contain 16 u32 words")
        digest = hash_message(message)
        if len(digest) != 32:
            raise ValueError("keyed BLAKE3 digest must have 32 bytes")
        if int.from_bytes(digest, "little") <= int.from_bytes(bound, "little"):
            hits.append(divmod(idx, tiles_per_row))
    return hits
