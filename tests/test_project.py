import tempfile
import unittest
from pathlib import Path
import numpy as np
from sms_spam_project import (ExperimentTests, build, group_key, load, metrics,
                              perturb, predict, redact, split, bootstrap)


class AdditionalTests(unittest.TestCase):
    def test_internal_edit_preserves_boundaries(self):
        for word in ['message', 'urgent', 'prize', 'collection']:
            edited = perturb(word)
            self.assertNotEqual(word, edited)
            self.assertEqual(sorted(word), sorted(edited))
            self.assertEqual((word[0], word[-1]), (edited[0], edited[-1]))

    def test_multiple_words_and_punctuation(self):
        self.assertEqual(perturb('hello, world! 123'), 'hlelo, wrold! 123')

    def test_invalid_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.tsv'
            path.write_text('unknown\tmessage\n')
            with self.assertRaises(ValueError):
                load(path)

    def test_line_identifiers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.tsv'
            path.write_text('ham\thello\n\nspam\tclaim prize\n')
            self.assertEqual([r['id'] for r in load(path)], [1, 3])

    def test_split_reproducibility(self):
        rows = [{'label': ['ham', 'spam'][i % 2], 'group': str(i // 2)} for i in range(100)]
        first, second = split(rows), split(rows)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])

    def test_controlled_representation(self):
        word, char = build('word'), build('char')
        self.assertEqual(word[1].get_params(), char[1].get_params())
        self.assertEqual(word[0].min_df, char[0].min_df)
        self.assertEqual(word[0].ngram_range, (1, 2))
        self.assertEqual(char[0].ngram_range, (3, 5))
        self.assertEqual(char[0].analyzer, 'char_wb')

    def test_confusion_matrix_order(self):
        result = metrics(['ham', 'ham', 'spam'], ['ham', 'spam', 'spam'])
        self.assertEqual(result['confusion_matrix'], [[1, 1], [0, 1]])
        self.assertAlmostEqual(result['spam_precision'], .5)
        self.assertAlmostEqual(result['spam_recall'], 1.)

    def test_bootstrap_direction(self):
        y = np.array(['ham', 'spam'] * 4)
        low, high = bootstrap(y, y[::-1], y, ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd'])
        self.assertEqual((low, high), (1., 1.))

    def test_redaction(self):
        value = redact('Call 12345 or email a@example.com https://example.com')
        for sensitive in ['12345', 'a@example.com', 'https://example.com']:
            self.assertNotIn(sensitive, value)


if __name__ == '__main__':
    unittest.main()
