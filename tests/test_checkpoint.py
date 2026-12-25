import unittest

import torch as th

from guided_diffusion.nn import checkpoint


class TestCheckpoint(unittest.TestCase):
    def check_dropout(self, device):
        def run(enabled):
            th.random.default_generator.manual_seed(42)
            if device == "cuda":
                th.cuda.manual_seed(42)
            x = th.randn(64, device=device, requires_grad=True)
            weight = th.randn_like(x, requires_grad=True)

            def block(t):
                return th.nn.functional.dropout(t * weight, p=0.5)

            out = checkpoint(block, (x,), (weight,), enabled)
            th.rand(13, device=device)  # Other layers consume randomness.
            out.sum().backward()
            return out, x.grad, weight.grad, th.rand(16, device=device), th.rand(16)

        with th.random.fork_rng(devices=[th.cuda.current_device()] if device == "cuda" else []):
            for expected, actual in zip(run(False), run(True)):
                self.assertTrue(th.equal(expected, actual))

    def test_dropout_cpu(self):
        self.check_dropout("cpu")

    @unittest.skipUnless(th.cuda.is_available(), "requires CUDA")
    def test_dropout_cuda(self):
        self.check_dropout("cuda")
