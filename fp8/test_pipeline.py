"""Check the dense launch sequence and both dispatches without initializing CUDA."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import worker as w


class Pipeline(unittest.TestCase):
    def test_both_dispatches_and_verified_handoff(self):
        for major, family in ((9, "HOPPER"), (12, "BLACKWELL")):
            with self.subTest(major=major):
                self.run_engine(major, family)

    def run_engine(self, major, family):
        t, g, p, pm = (MagicMock() for _ in range(4))
        t.cuda.get_device_capability.return_value = (major, 0)
        g.R = 32
        g.default_mixed_gemm_config.return_value = NS(ltile_rows=4, ltile_cols=128)
        g.pre_quant_output_shapes.return_value = ((4096, 4096), (4096, 512))
        g.noisy_quant_workspace_shapes.return_value = ((4, 4096, 32), (128,))
        g.noisy_quant_b_workspace_shapes.return_value = ((4, 4096, 32), (128,), (32, 32))
        p.local_device.return_value = NS(name=family)
        p.default_mining_config.return_value.device.name = family
        p.commitment_keys.return_value = b"A"*32, b"B"*32
        p.noise_seed_b.return_value = b"S"*32
        p.a_keys.return_value.jackpot_key = b"K"*32
        job = w.synthetic()
        header = w.validate(job)
        mining = MagicMock()
        mining.from_dict.return_value = NS(incomplete_header_bytes=header,
                                           parent_header=bytes(108), target=job["target"])
        submit = MagicMock()
        hit = NS(group_id=0, layer_id=0, valid=True, m=4096, n=4096, k=4096, ltile_rows=4,
                 ltile_cols=128, target=b"\xff"*32, commitment_hash_A=b"K"*32,
                 commitment_hash_B=b"S"*32, codes=1, scales=2, tile_row=0, tile_column=0)
        g.HitSignal.return_value.take_owned_hit.side_effect = [None, hit, hit]
        pm.verify_plain_proof_v4.side_effect = [(True, "ok"), (False, "wrong proof")]
        with patch.dict(sys.modules, {"torch": t, "pearl_gemm": g, "pearl_mining": pm,
                "miner_base": NS(protocol=p), "miner_base.block_submission": submit,
                "miner_base.commitment": MagicMock(),
                "pearl_gateway.comm.dataclasses": NS(MiningJob=mining)}):
            engine = w.DenseFP8(2)
            engine.prepare(job)
            p.commitment_keys.assert_called_once_with(header, bytes(108))
            self.assertIsNone(engine.step())
            self.assertIs(engine.step(), submit.create_proof.return_value)
            with self.assertRaisesRegex(ValueError, "wrong proof"):
                engine.step()
            self.assertEqual(g.noisy_quant_b.call_count, 1)
            self.assertEqual(g.noisy_quant.call_count, 3)
            self.assertEqual(g.mixed_gemm.call_count, 3)
            g.noisy_quant_workspace_shapes.assert_called_once_with(4096, 4096)
            g.noisy_quant_b_workspace_shapes.assert_called_once_with(4096, 4096)
            a_args = g.noisy_quant.call_args.args
            b_args = g.noisy_quant_b.call_args.args
            self.assertEqual(len(a_args), 13)
            self.assertEqual(len(b_args), 14)
            self.assertIs(a_args[11], engine.a_partials)
            self.assertIs(a_args[12], engine.a_counters)
            self.assertIs(b_args[11], engine.b_partials)
            self.assertIs(b_args[12], engine.b_counters)
            self.assertIs(b_args[13], engine.b_gram)
            self.assertTrue(any(call.args == ((4, 4096, 32),)
                                and call.kwargs["dtype"] is t.float32
                                for call in t.zeros.call_args_list))
            self.assertTrue(any(call.args == ((128,),)
                                and call.kwargs["dtype"] is t.int32
                                for call in t.zeros.call_args_list))
            self.assertEqual(pm.verify_plain_proof_v4.call_count, 2)
            self.assertEqual(p.default_mining_config.call_args.kwargs["device"].name, family)
            t.cuda.set_device.assert_called_once_with(2)


if __name__ == "__main__":
    unittest.main()
