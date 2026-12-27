import unittest

import numpy as np

from guided_diffusion.gaussian_diffusion import get_named_beta_schedule


class LinearScheduleTest(unittest.TestCase):
    def test_too_few_steps(self):
        for steps in (0, 1, 10, 19, 20):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(ValueError, "at least 21"):
                    get_named_beta_schedule("linear", steps)

    def test_valid_schedules_are_unchanged(self):
        for steps in (21, 100, 1000):
            with self.subTest(steps=steps):
                scale = 1000 / steps
                expected = np.linspace(scale * 0.0001, scale * 0.02, steps)
                np.testing.assert_array_equal(
                    get_named_beta_schedule("linear", steps), expected
                )

    def test_short_cosine_schedule(self):
        betas = get_named_beta_schedule("cosine", 10)
        self.assertEqual(len(betas), 10)
        self.assertTrue(np.all((betas > 0) & (betas < 1)))
