import unittest

import numpy as np
import tensorflow.compat.v1 as tf

from evaluator import Evaluator


class InceptionScoreTest(unittest.TestCase):
    def test_class_order(self):
        first = np.tile([4.0, 0.0], (5000, 1))
        second = first[:, ::-1]
        grouped = np.concatenate([first, second])
        mixed = np.stack([first, second], axis=1).reshape(-1, 2)

        with tf.Graph().as_default(), tf.Session() as session:
            evaluator = Evaluator.__new__(Evaluator)
            evaluator.sess = session
            evaluator.softmax_input = tf.placeholder(tf.float64, shape=[None, 2])
            evaluator.softmax = tf.nn.softmax(evaluator.softmax_input)
            evaluator.softmax_batch_size = 512

            self.assertAlmostEqual(evaluator.compute_inception_score(grouped), 1.0)
            expected = evaluator.compute_inception_score(mixed)
            self.assertGreater(expected, 1.8)
            for samples in (grouped, mixed):
                score = evaluator.compute_inception_score(samples, split_size=None)
                self.assertAlmostEqual(score, expected)
