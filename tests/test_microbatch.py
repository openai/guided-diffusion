import unittest
from unittest.mock import Mock

import torch as th

from guided_diffusion import dist_util
from guided_diffusion.train_util import TrainLoop


class MicrobatchTest(unittest.TestCase):
    def test_accumulated_gradient_matches_full_batch(self):
        model = th.nn.Linear(1, 1, bias=False).to(dist_util.dev())
        th.nn.init.ones_(model.weight)
        batch = th.arange(1, 7, dtype=th.float32).view(-1, 1)
        target = batch / 2

        def losses(model, x, t, model_kwargs):
            error = model(x) - model_kwargs["target"]
            return {"loss": error.square().flatten()}

        loop = TrainLoop.__new__(TrainLoop)
        loop.ddp_model = model
        loop.use_ddp = False
        loop.diffusion = Mock(num_timesteps=1, training_losses=losses)
        loop.schedule_sampler = Mock()
        loop.schedule_sampler.sample.side_effect = lambda n, device: (
            th.zeros(n, dtype=th.long, device=device),
            th.full((n,), 2.0, device=device),
        )
        loop.mp_trainer = Mock(zero_grad=model.zero_grad, backward=th.Tensor.backward)

        expected = 2 * batch.square().mean().item()
        for size in (6, 3, 4, 1):
            with self.subTest(microbatch=size):
                loop.microbatch = size
                loop.forward_backward(batch, {"target": target})
                self.assertAlmostEqual(model.weight.grad.item(), expected, places=5)
