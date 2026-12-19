import unittest
import numpy as np
from scripts import sis


class SimulationTest(unittest.TestCase):
    edge = np.array([[0, 1]])

    def test_extinction(self):
        counts, step = sis.sis_run(2, self.edge, 0, 1, 1, 4, 42)
        self.assertEqual((counts.tolist(), step), ([1, 0, 0, 0], 1))

    def test_synchronous_exchange(self):
        counts, step = sis.sis_run(2, self.edge, 1, 1, 1, 4, 42)
        self.assertEqual((counts.tolist(), step), ([1] * 4, -1))

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            sis.sis_run(2, self.edge, .1, 8.5, 1, 4, 42)

    def test_graph(self):
        edges, n = sis.load_real_lcc()
        self.assertEqual((n, len(edges)), (2407, 2549))
        self.assertEqual(sis.largest_component_share(n, edges), 1)
