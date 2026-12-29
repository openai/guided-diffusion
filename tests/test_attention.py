import unittest
from unittest.mock import patch

import torch as th

from guided_diffusion.unet import AttentionBlock


class AttentionCheckpointTest(unittest.TestCase):
    def test_checkpoint_controls_recomputation(self):
        block = AttentionBlock(32)
        for enabled in (False, True):
            with self.subTest(use_checkpoint=enabled):
                block.use_checkpoint = enabled
                x = th.randn(2, 32, 4, 4, requires_grad=True)
                with patch.object(block, "_forward", wraps=block._forward) as forward:
                    block(x).sum().backward()
                self.assertEqual(forward.call_count, 2 if enabled else 1)
                self.assertIsNotNone(x.grad)


if __name__ == "__main__":
    unittest.main()
