import unittest
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from algorithms import METHODS, decode, solve
from problem import QAP, reference


class Checks(unittest.TestCase):
    def test_reference(self):
        q = QAP()
        self.assertEqual(reference(q), 169755)
        batch = np.array([np.random.default_rng(s).permutation(q.n) for s in range(25)])
        np.testing.assert_array_equal(q.evaluate(batch), list(map(q.direct, batch)))

    def test_small(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "small"
            path.write_text("3 0 2 1 0 0 1 3 0 0 0 4 5 2 0 3 1 6 0")
            q = QAP(path)
            batch = np.array(list(permutations(range(3))))
            self.assertEqual(q.direct(batch[0]), 19)
            np.testing.assert_array_equal(q.evaluate(batch), list(map(q.direct, batch)))
            for invalid in ("", "2 1", "3 a"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    QAP(path)
            with self.assertRaises(ValueError):
                q.evaluate(np.array([[0, 1, 1]]))
            np.testing.assert_array_equal(decode(np.array([[0, 1, 1]])), [[1, 2, 0]])

    def test_search(self):
        q = QAP()
        for method in METHODS:
            before = q.calls
            cost, order, log = solve(q, method, 23, 16, 512)
            self.assertEqual(q.calls - before, 512)
            self.assertEqual(q.direct(order), cost)
            self.assertEqual(log[-1][2], cost)
            self.assertTrue(all(a[2] >= b[2] for a, b in zip(log, log[1:])))
            self.assertEqual(log, solve(q, method, 23, 16, 512)[2])
        with self.assertRaises(ValueError):
            solve(q, "GA", 0, 16, 25)
