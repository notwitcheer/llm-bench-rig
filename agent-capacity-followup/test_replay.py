import unittest

from replay import paired


class Pairing(unittest.TestCase):
    def test_strict_intersection_and_conditional_denominator(self):
        a = {k: (1, 10, True) for k in 'abcd'}
        b = {'d': (1, 7, True), 'c': (2, 10, True),
             'b': (2, 6, False), 'a': (2, 8, True)}
        result = paired(a, b)
        self.assertEqual(result['all'], 2)
        self.assertEqual(result['both'], 1)
        self.assertEqual(result[True, True], 3)
        self.assertEqual(result[True, False], 1)

    def test_mismatched_ids(self):
        with self.assertRaises(AssertionError):
            paired({'job1': (1, 2, True)}, {'job2': (1, 2, True)})


if __name__ == '__main__':
    unittest.main()
