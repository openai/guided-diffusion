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

    def test_sequential_checkpoints_replay_independent_masks(self):
        def run(enabled):
            th.random.default_generator.manual_seed(42)
            x = th.ones(128, requires_grad=True)
            masks = []

            def block(t):
                mask = th.nn.functional.dropout(th.ones_like(t), p=0.5)
                masks.append(mask)
                return t * mask

            y = checkpoint(block, (x,), (), enabled)
            z = checkpoint(block, (y,), (), enabled)
            th.rand(13)
            z.sum().backward()
            return masks, x.grad, th.get_rng_state()

        with th.random.fork_rng(devices=[]):
            forward, grad, state = run(False)
            replay, actual_grad, actual_state = run(True)
        # Backward visits the second block first. A shared snapshot would
        # incorrectly replay its mask for both blocks.
        self.assertFalse(th.equal(forward[0], forward[1]))
        self.assertEqual(len(replay), 4)
        for actual, expected in zip(replay, forward + forward[::-1]):
            self.assertTrue(th.equal(actual, expected))
        self.assertTrue(th.equal(actual_grad, grad))
        self.assertTrue(th.equal(actual_state, state))

    def test_dropout_cpu(self):
        self.check_dropout("cpu")

    @unittest.skipUnless(th.cuda.is_available(), "requires CUDA")
    def test_dropout_cuda(self):
        self.check_dropout("cuda")
