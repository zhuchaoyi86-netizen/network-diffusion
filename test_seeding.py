import unittest
import numpy as np
from scripts import seeding, sis


class SeedingTest(unittest.TestCase):
    edges = np.array([[0, 1], [0, 2], [0, 3]])

    def test_hub_spreads_to_all_neighbors(self):
        for node, expected in [(0, 4), (3, 2)]:
            counts, _ = sis.sis_run(4, self.edges, 1, 0, 1, 2, 42, initial=[node])
            self.assertEqual(counts.tolist(), [1, expected])

    def test_invalid_initial_set(self):
        for nodes in [[0, 0], [-1, 1], [0, 4], [0], [.1, 1]]:
            with self.assertRaises(ValueError):
                sis.sis_run(4, self.edges, .1, .2, 2, 5, 42, initial=nodes)

    def test_ties_and_reproducibility(self):
        degree = np.array([3, 1, 1, 1])
        first = seeding.select(degree, 1, 22)
        second = seeding.select(degree, 1, 22)
        self.assertEqual(first["hub"].tolist(), [0])
        self.assertNotEqual(first["leaf"].tolist(), [0])
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
