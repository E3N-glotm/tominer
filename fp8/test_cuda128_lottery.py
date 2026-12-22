"""CPU-only contract tests; no CUDA module or driver is loaded."""
import struct
import unittest

import cuda128_lottery as fold


class LotteryFold(unittest.TestCase):
    def test_upstream_rust_fixed_vector(self):
        # zk-pow/src/v4/api/utils.rs::xor_fold_extract_matches_python_reference_vector
        base = [1.0, -2.5, 0.0, 3.14159, 1e-3, -0.0, 448.0, 2.0, 0.5, -1.0]
        matrix = [[base[(row * 8 + col) % len(base)] for col in range(8)]
                  for row in range(8)]
        expected = (
            "c02dd5dc7d74465fa2507ad4e868dae4de2ebea3"
            "c02dd5dc7d74465fa2507ad4e868dae4de2ebea3"
            "c02dd5dc7d74465fa2507ad4e868dae4de2ebea3"
            "c02dd5dc"
        )
        self.assertEqual(fold.fold_cpu(matrix, 8, 8), [bytes.fromhex(expected)])

    def test_flat_row_major_chunks_and_float_bits(self):
        matrix = [[0.0] * 256 for _ in range(8)]
        matrix[0][0] = -0.0
        matrix[0][31] = 1.0
        matrix[0][32] = -2.0
        matrix[3][127] = 3.0
        matrix[4][128] = 4.0
        out = fold.fold_cpu(matrix)
        self.assertEqual(len(out), 4)
        self.assertTrue(all(len(message) == 64 for message in out))
        # Independently check the first word, including negative zero's sign.
        v = 0
        for bit in [0x80000000] + [0] * 30 + [0x3F800000]:
            v = (v * 0x9E3779B1 + bit) & 0xFFFFFFFF
            v = ((v << 13) | (v >> 19)) & 0xFFFFFFFF
        self.assertEqual(struct.unpack_from("<I", out[0])[0], v)
        self.assertNotEqual(out[0], out[1])
        self.assertNotEqual(out[0], out[2])
        self.assertNotEqual(out[2], out[3])

    def test_reject_bad_geometry(self):
        for matrix in ([], [[0.] * 128] * 3, [[0.] * 127] * 4,
                       [[0.] * 128] * 3 + [[0.] * 129]):
            with self.subTest(matrix=matrix[:1]), self.assertRaises(ValueError):
                fold.fold_cpu(matrix)

    def test_keyed_digest_handoff_uses_little_endian_target(self):
        messages = [bytes([i]) * 64 for i in range(4)]
        seen = []

        def keyed_digest(message):
            seen.append(message)
            value = message[0]
            return value.to_bytes(32, "little")

        hits = fold.lottery_hits(messages, 2, bytes(32), (2).to_bytes(32, "little"), keyed_digest)
        self.assertEqual(hits, [(0, 0), (0, 1), (1, 0)])
        self.assertEqual(seen, messages)
        with self.assertRaises(ValueError):
            fold.lottery_hits([bytes(63)], 2, bytes(32), bytes([1]) + bytes(31), keyed_digest)


if __name__ == "__main__":
    unittest.main()
