"""Pearl V4 dense FP8 worker. Importing this file performs no I/O or GPU discovery."""
import argparse
import base64
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

PEARL_REV = "e43a8ff42a2d87c1f97eb5a18dc78b4d483e00d2"
DIM = 4096
ROWS, COLS = 4, 128
MAX_TARGET = (1 << 256) - 1


def decode(value, length):
    if not isinstance(value, str):
        raise ValueError("expected base64 string")
    raw = base64.b64decode(value, validate=True)
    if len(raw) != length:
        raise ValueError(f"expected {length} bytes")
    return raw


def compact(target):
    """The Gateway verifies pool shares with a compact target override."""
    if type(target) is not int or not 0 < target <= MAX_TARGET:
        raise ValueError("invalid share target")
    size = (target.bit_length() + 7) // 8
    mantissa = (target << 24) >> (8 * size)
    if mantissa & 0x800000:
        size += 1
        mantissa >>= 8
    return (size << 24) | mantissa


def expand(bits):
    size, mantissa = bits >> 24, bits & 0xffffff
    value = (mantissa << (8 * size)) >> 24
    if mantissa & 0x800000 or not 0 < value <= MAX_TARGET:
        raise ValueError("invalid header nBits")
    return value


def validate(job):
    if type(job.get("cert_version")) is not int or job["cert_version"] != 4:
        raise ValueError("expected cert_version 4; use the legacy command for V2/V3")
    header = decode(job["incomplete_header_bytes"], 76)
    expand(int.from_bytes(header[72:], "little"))
    compact(job["target"])
    ancestors = job["ancestor_headers"]
    if not isinstance(ancestors, list) or not 1 <= len(ancestors) <= 4:
        raise ValueError("expected 1 to 4 full ancestor headers")
    child = header
    for item in ancestors:
        parent = decode(item, 108)
        if hashlib.sha256(hashlib.sha256(parent).digest()).digest() != child[4:36]:
            raise ValueError("broken V4 parent link")
        child = parent
    return header


def synthetic():
    parent = bytes(108)
    link = hashlib.sha256(hashlib.sha256(parent).digest()).digest()
    header = b"\x01\0\0\0" + link + bytes(36) + bytes.fromhex("ffff7f20")
    return dict(cert_version=4, target=expand(0x207fffff),
                incomplete_header_bytes=base64.b64encode(header).decode(),
                ancestor_headers=[base64.b64encode(parent).decode()])


def verify_saved(payload):
    import pearl_mining as pm
    job = payload["mining_job"]
    header = pm.IncompleteBlockHeader.from_bytes(validate(job))
    proof = pm.PlainProofV4.from_base64(payload["plain_proof"])
    ok, detail = pm.verify_plain_proof_v4(header, proof, nbits_override=compact(job["target"]))
    if not ok:
        raise ValueError(f"V4 verification failed: {detail}")
    print("V4 plain proof verified on CPU for the supplied share target")


class Gateway:
    """Local UDS only. Do not replay ambiguous submissions after a lost reply."""
    def __init__(self, path):
        self.path = path
        self.sequence = 0

    def rpc(self, method, **params):
        self.sequence += 1
        req = dict(jsonrpc="2.0", id=self.sequence, method=method, params=params)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(10)
            conn.connect(self.path)
            conn.sendall(json.dumps(req).encode() + b"\n")
            with conn.makefile("rb") as stream:
                line = stream.readline(65537)
        if len(line) > 65536 or not line.endswith(b"\n"):
            raise ConnectionError("truncated or oversized gateway response")
        response = json.loads(line)
        if response.get("jsonrpc") != "2.0" or response.get("id") != self.sequence:
            raise ValueError("gateway response mismatch")
        if response.get("error") is not None:
            raise RuntimeError(f"gateway {method} error: {response['error']}")
        return response["result"]

    def work(self):
        job = self.rpc("getMiningInfo")
        validate(job)
        return job

    def submit(self, job, proof):
        if job != self.work():
            print("Dropped stale V4 candidate")
            return False
        result = self.rpc("submitPlainProof", mining_job=job, plain_proof=proof.to_base64())
        if result != "submitted":
            raise RuntimeError(f"unexpected gateway response: {result!r}")
        print("V4 proof queued at Gateway; pool acceptance is pending")
        return True


def tile(index, width):
    if type(index) is not int or not 0 <= index < DIM // width:
        raise ValueError("hit outside committed matrix")
    return tuple(range(index * width, (index + 1) * width))


def check_hit(hit, seed, threshold):
    if (not hit.valid or hit.group_id or hit.layer_id
            or (hit.m, hit.n, hit.k) != (DIM, DIM, DIM)
            or (hit.ltile_rows, hit.ltile_cols) != (ROWS, COLS)
            or hit.target != threshold or hit.commitment_hash_B != seed
            or hit.codes is None or hit.scales is None):
        raise ValueError("invalid or mismatched V4 hit snapshot")
    return tile(hit.tile_row, ROWS), tile(hit.tile_column, COLS)


class DenseFP8:
    """One CUDA device, one in-flight launch. Keep the committed planes until verification."""
    def __init__(self, gpu):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check PyTorch and driver compatibility")
        torch.cuda.set_device(gpu)
        self.device = torch.device("cuda", gpu)
        cc = torch.cuda.get_device_capability(self.device)
        if cc not in ((9, 0), (12, 0)):
            raise ValueError(f"expected SM90 or SM120, got {cc}")
        import pearl_gemm as gemm
        from miner_base import protocol
        self.t, self.g, self.p = torch, gemm, protocol
        self.gemm_config = gemm.default_mixed_gemm_config()
        if (self.gemm_config.ltile_rows, self.gemm_config.ltile_cols) != (ROWS, COLS):
            raise ValueError("unexpected kernel lottery layout")
        self.cfg = protocol.default_mining_config(DIM, gemm.R, device=protocol.local_device())
        self.hash_cfg = gemm.TensorHashConfig(chunk_size=self.cfg.chunk_size)
        self.signal = gemm.HitSignal(gemm.HitSignalConfig(max_m=DIM, max_k=DIM), device=self.device)
        self.roots = [self.alloc(32, torch.uint8) for _ in range(2)]
        self.scratch = self.alloc(gemm.tensor_hash_workspace_bytes(DIM, DIM, self.hash_cfg), torch.uint8)
        self.stats = self.alloc(2 * DIM * DIM // 512, torch.float32)
        self.keys = self.alloc(96, torch.uint8)
        self.input = self.alloc((DIM, DIM), torch.bfloat16)
        self.out = torch.empty_like(self.input)
        self.a, self.b = self.operand(), self.operand()
        # The newer fused A/B noising kernels require caller-owned split-K
        # partials and counters. Allocate their architecture-specific shapes
        # once, together with B's Gram workspace.
        a_partial, a_counter = gemm.noisy_quant_workspace_shapes(DIM, DIM)
        b_partial, b_counter, b_gram = gemm.noisy_quant_b_workspace_shapes(DIM, DIM)
        self.a_partials = self.alloc(a_partial, torch.float32)
        self.a_counters = self.alloc(a_counter, torch.int32)
        self.b_partials = self.alloc(b_partial, torch.float32)
        self.b_counters = self.alloc(b_counter, torch.int32)
        self.b_gram = self.alloc(b_gram, torch.float32)
        print(f"FP8 SM{cc[0]}{cc[1]} logical device {gpu}, {self.cfg.device.name} arithmetic")

    def alloc(self, shape, dtype):
        return self.t.zeros(shape, device=self.device, dtype=dtype)

    def upload(self, raw):
        return self.t.tensor(list(raw), dtype=self.t.uint8, device=self.device)

    def operand(self):
        from types import SimpleNamespace
        t, r = self.t, self.g.R
        a, s = self.g.pre_quant_output_shapes(DIM, DIM)
        return SimpleNamespace(codes=self.alloc(a, t.int8), scales=self.alloc(s, t.bfloat16),
            alpha=self.alloc(DIM, t.bfloat16), beta=self.alloc(DIM, t.bfloat16),
            noise=self.alloc((DIM, r), t.float8_e4m3fn),
            fp8=self.alloc(a, t.float8_e4m3fn), peel=self.alloc((DIM, 2*r), t.bfloat16))

    def prepare(self, job):
        from pearl_gateway.comm.dataclasses import MiningJob
        header = validate(job)
        self.job = MiningJob.from_dict(job)
        t, g, p, b = self.t, self.g, self.p, self.b
        self.key_a, key_b = p.commitment_keys(header, self.job.parent_header)
        self.key = self.upload(self.key_a)
        # Prepare weights once per job. Use the actual parent, never a synthetic
        # ancestor, even if the network target and pool share target differ.
        g.pre_quant(self.input.normal_(), b.codes, b.scales)
        g.tensor_hash_plus_stats_b(b.codes, b.scales, self.upload(key_b), *self.roots,
                                   self.scratch, self.stats, config=self.hash_cfg)
        digest = p.operand_digest([bytes(x.tolist()) for x in self.roots], key_b)
        self.seed = p.noise_seed_b(digest, key_b, self.cfg.p_b(DIM))
        self.seed_gpu = self.upload(self.seed)
        noise_key = self.upload(p.noise_line_key(self.seed))
        def factor(label):
            lines = self.alloc((DIM, g.R), t.float8_e4m3fn)
            g.noise_lines(noise_key, label, lines)
            return lines.t().contiguous()
        f1, self.f2 = factor(g.LABEL_F1), factor(g.LABEL_F2)
        self.packed = g.pack_noise_factor(f1)
        g.noisy_quant_b(b.codes, b.scales, noise_key, self.stats,
                        g.pack_noise_factor(self.f2), f1, b.alpha, b.beta, b.noise,
                        b.fp8, b.peel, self.b_partials, self.b_counters, self.b_gram)
        self.inv_b = t.reciprocal(b.alpha.float()).contiguous()
        target = expand(compact(job["target"]))
        self.limit = min(MAX_TARGET, target * ROWS * COLS * DIM).to_bytes(32, "little")
        self.threshold = self.upload(self.limit)
        t.cuda.synchronize(self.device)

    def step(self):
        g, a, b = self.g, self.a, self.b
        g.pre_quant(self.input.normal_(), a.codes, a.scales)
        g.tensor_hash_plus_stats(a.codes, a.scales, self.key, self.seed_gpu, *self.roots,
                                 self.scratch, self.keys, self.stats,
                                 p_a=self.cfg.p_a(DIM), config=self.hash_cfg)
        g.noisy_quant(a.codes, a.scales, self.keys[32:64], self.stats, self.packed,
                      self.f2, a.alpha, a.beta, a.noise, a.fp8, a.peel,
                      self.a_partials, self.a_counters)
        g.mixed_gemm(a.fp8, b.fp8, a.peel, b.peel, a.alpha, self.inv_b,
                     self.keys[64:], self.threshold, self.out, self.signal,
                     a.codes, a.scales, self.seed_gpu, config=self.gemm_config)
        self.t.cuda.synchronize(self.device)
        hit = self.signal.take_owned_hit()
        return None if hit is None else self.open(hit)

    def open(self, hit):
        from miner_base.block_submission import OpenedBlockInfo, PrebuiltCommitment, create_proof
        from miner_base.commitment import commit_planes
        from pearl_mining import IncompleteBlockHeader, verify_plain_proof_v4
        rows, cols = check_hit(hit, self.seed, self.limit)
        comm = commit_planes([hit.codes, hit.scales], self.key_a, self.cfg.a_hash_id)
        expected = self.p.a_keys(comm.digest, self.seed, self.key_a, self.cfg.p_a(DIM))
        if expected.jackpot_key != hit.commitment_hash_A:
            raise ValueError("hit belongs to another activation/header")
        opened = OpenedBlockInfo(
            a_row_indices=rows, b_column_indices=cols,
            a_codes=hit.codes, a_scales=hit.scales,
            b_codes=self.b.codes.cpu(), b_scales=self.b.scales.cpu(),
            mining_config=self.cfg, a_commitment=PrebuiltCommitment(comm, self.key_a))
        header = IncompleteBlockHeader.from_bytes(self.job.incomplete_header_bytes)
        proof = create_proof(opened, header, self.job.parent_header)
        valid, reason = verify_plain_proof_v4(header, proof, nbits_override=compact(self.job.target))
        if not valid:
            if reason.startswith("The jackpot is not admissible"):
                print("V4 candidate excluded by jackpot policy")
                return None
            raise ValueError(f"local V4 proof failed: {reason}")
        return proof


def live(client, engine, steps, clock=time.monotonic):
    job, count, poll = None, 0, 0
    started = clock()
    while steps is None or count < steps:
        if job is None or clock() >= poll:
            latest = client.work()
            if job != latest:
                engine.prepare(latest)
                job = latest
            poll = clock() + 0.25
        proof = engine.step()
        count += 1
        if proof is not None:
            client.submit(job, proof)
            poll = 0
        if count % 1000 == 0:
            print(f"V4 products={count} elapsed={clock()-started:.2f}s")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gateway-socket")
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--verify", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.steps is not None and (args.steps < 1 or not args.gateway_socket):
        parser.error("--steps requires a positive count and --gateway-socket")
    if args.gpu < 0:
        parser.error("GPU index must be non-negative")
    if args.verify:
        if args.verify.stat().st_size > 8 << 20:
            raise ValueError("oversized replay")
        verify_saved(json.loads(args.verify.read_bytes()))
    elif args.self_test:
        engine = DenseFP8(args.gpu)
        job = synthetic()
        engine.prepare(job)
        for _ in range(16):
            proof = engine.step()
            if proof is not None:
                verify_saved(dict(mining_job=job, plain_proof=proof.to_base64()))
                return
        raise RuntimeError("no admissible V4 proof in 16 launches")
    elif args.gateway_socket is not None:
        if not Path(args.gateway_socket).is_absolute():
            parser.error("use an absolute Unix socket path")
        client = Gateway(args.gateway_socket)
        client.work()  # Reject wrong versions before CUDA initialization.
        live(client, DenseFP8(args.gpu), args.steps)
    else:
        validate(synthetic())
        print(f"Offline V4 wire check passed. No CUDA or RPC. Pearl revision {PEARL_REV}")


if __name__ == "__main__":
    main()
