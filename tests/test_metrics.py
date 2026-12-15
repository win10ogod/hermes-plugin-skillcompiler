import unittest

from skillcompiler.metrics import paths, repeated, resources, reuse, score, similarity


class Metrics(unittest.TestCase):
    def test_success_and_repetition(self):
        self.assertEqual(score([1, .5, 0]), 50)
        self.assertEqual(repeated([[1, 1], [1, 0]]), dict(RSR=.5, EIR=.5, mean=.75))
        with self.assertRaises(ValueError):
            repeated([[1, .6]])

    def test_action_metrics_exclude_unobserved_paths(self):
        self.assertEqual(similarity(["a", "b"], ["a"]), .5)
        stats = paths([[[], []], [["a"], ["b"]], [["a"], ["a"]]], [[0, 1], [1, 0], [1, 1]])
        self.assertEqual(stats, dict(tasks=2, EPR=.5, APS=.5, success_APS=1))

    def test_resource_coverage(self):
        self.assertEqual(resources([[0, 0, 0], [1, 2, 3], [None, None, None]]),
                         dict(CV=25, mean=1, tasks=2, missing=3, all_zero=1))

    def test_reuse_denominators(self):
        calls = [dict(program="p", skeleton="s", successful=True, consumed=True, indices=[0, 1]),
                 dict(program="p", skeleton="t", successful=False, indices=[1])]
        self.assertEqual(reuse([dict(calls=calls, action_count=4, nontrivial_skeleton=True, model_requests=0)],
                               {"p"}), dict(PPC=1, CPO=.5, CSR=1, PIS=.5, PAS=.5, GCC=1, llm_free=1))
