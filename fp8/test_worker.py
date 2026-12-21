"""Offline protocol and scheduling tests. No Pearl installation, GPUs or pool."""
import base64
import hashlib
import json
import io
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import worker as w


class Protocol(unittest.TestCase):
    def setUp(self):
        self.job = w.synthetic()

    def test_valid_parent_and_grandparent(self):
        parent = bytes(4) + hashlib.sha256(hashlib.sha256(bytes(108)).digest()).digest() + bytes(72)
        child = bytearray(w.validate(self.job))
        child[4:36] = hashlib.sha256(hashlib.sha256(parent).digest()).digest()
        self.job["incomplete_header_bytes"] = base64.b64encode(child).decode()
        self.job["ancestor_headers"].insert(0, base64.b64encode(parent).decode())
        self.assertEqual(w.validate(self.job), child)
        self.job["ancestor_headers"].reverse()
        with self.assertRaises(ValueError):
            w.validate(self.job)

    def test_wrong_version_and_shape(self):
        for field, values in [("cert_version", [None, 3, 5, "4", 4.0]),
                              ("ancestor_headers", [[], ["AAAA"], ["?"]]),
                              ("target", [0, -1, True, 1.0, 1 << 256]),
                              ("incomplete_header_bytes", ["AA==", "invalid"])]:
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    w.validate(dict(self.job, **{field: value}))

    def test_compact_and_share_rounding(self):
        for bits in [0x1d00ffff, 0x1e0fffff, 0x207fffff, 0x01010000, 0x02008000]:
            self.assertEqual(w.compact(w.expand(bits)), bits)
        for i in range(256):
            target = (2 << i) - 1
            self.assertLessEqual(w.expand(w.compact(target)), target)
        for bits in [0, 0x1d80ffff, 0x23010000]:
            with self.assertRaises(ValueError):
                w.expand(bits)

    def test_snapshot(self):
        hit = dict(m=4096, n=4096, k=4096, ltile_rows=4, ltile_cols=128, group_id=0,
                   valid=True, layer_id=0, tile_row=1023, tile_column=31, target=b"T",
                   commitment_hash_B=b"B", codes=1, scales=1)
        rows, cols = w.check_hit(SimpleNamespace(**hit), b"B", b"T")
        self.assertEqual((rows[-1], cols[-1]), (4095, 4095))
        for key, value in dict(valid=False, tile_row=-1, tile_column=32, target=b"X",
                               codes=None, scales=None, commitment_hash_B=b"other", k=16).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                w.check_hit(SimpleNamespace(**dict(hit, **{key: value})), b"B", b"T")

    def test_stale_difficulty(self):
        client = w.Gateway("")
        client.rpc = Mock(return_value=dict(self.job, target=5))
        proof = Mock()
        self.assertFalse(client.submit(self.job, proof))
        client.rpc.assert_called_once_with("getMiningInfo")
        proof.to_base64.assert_not_called()

    def test_stale_and_new_jobs_refresh(self):
        client, engine = Mock(), Mock()
        second = dict(self.job, target=7)
        client.work.side_effect = [self.job, second]
        engine.step.side_effect = [None, "valid-proof", None]
        w.live(client, engine, 3, clock=lambda: 1)
        self.assertEqual(engine.prepare.call_count, 2)
        engine.prepare.assert_called_with(second)
        client.submit.assert_called_once_with(self.job, "valid-proof")

    def test_invalid_proof_never_submitted(self):
        engine, client = Mock(), Mock()
        engine.step.side_effect = ValueError("verifier rejected proof")
        with self.assertRaises(ValueError):
            w.live(client, engine, 1)
        client.submit.assert_not_called()

    def test_replay_uses_the_share_target(self):
        pm = Mock()
        pm.verify_plain_proof_v4.return_value = False, "rejected"
        with patch.dict("sys.modules", pearl_mining=pm), self.assertRaises(ValueError):
            w.verify_saved(dict(mining_job=dict(self.job, target=1), plain_proof="AA=="))
        self.assertEqual(pm.verify_plain_proof_v4.call_args.kwargs["nbits_override"], 0x01010000)

    def test_wire_roundtrip(self):
        # Exercise framing with byte streams on hosts that forbid local sockets.
        received = []

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def settimeout(self, timeout):
                pass

            def connect(self, path):
                assert path == "/mock.sock"

            def sendall(self, data):
                assert data.endswith(b"\n")
                received.append(json.loads(data))

            def makefile(self, mode):
                i = len(received)
                reply = dict(jsonrpc="2.0", id=i if i < 4 else 0,
                             result="submitted" if i == 3 else job)
                return io.BytesIO(json.dumps(reply).encode() + b"\n")

        job = self.job
        with patch.object(socket, "AF_UNIX", 1, create=True), patch.object(
                socket, "socket", return_value=Stream()):
            client = w.Gateway("/mock.sock")
            proof = Mock()
            proof.to_base64.return_value = "AA=="
            self.assertTrue(client.submit(client.work(), proof))
            with self.assertRaises(ValueError):
                client.work()
            self.assertEqual(received[2], dict(jsonrpc="2.0", id=3, method="submitPlainProof",
                                params=dict(plain_proof="AA==", mining_job=self.job)))


if __name__ == "__main__":
    unittest.main()
