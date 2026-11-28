"""Checks for follow-up selection, writing features, and transformed duplicates."""

import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from experiments.followup import feature_pairs, select, style_features, variant_split
from experiments.text_variants import EMPTY_DESCRIPTION, mask_people, remove_boilerplate
from experiments.encode import encode_overviews


class FollowupTests(unittest.TestCase):
    def test_standardization_uses_training_films_only(self):
        train = pd.DataFrame(dict(revenue=[1., 2.], value=[0., 2.]))
        test = pd.DataFrame(dict(revenue=[3.], value=[100.]))
        _, outer = feature_pairs(train, test, [], lambda frame: frame[['value']].to_numpy(), True)
        np.testing.assert_allclose(outer[0].ravel(), [-1, 1])
        np.testing.assert_allclose(outer[1].ravel(), [99])

    def test_selection_pools_films_instead_of_averaging_fold_means(self):
        folds = [(np.zeros((2, 1)), np.zeros((1, 1)), np.zeros(2), np.array([10.])),
                 (np.zeros((2, 1)), np.zeros((3, 1)), np.zeros(2), np.zeros(3))]
        best, scores = select(folds, [dict(constant=0), dict(constant=10)],
                              lambda c: DummyRegressor(strategy='constant', constant=c['constant']))
        self.assertEqual(best['constant'], 0)
        self.assertEqual(best['validation_mae'], 2.5)
        self.assertEqual(scores[1]['validation_mae'], 7.5)

    def test_style_features_are_finite_without_using_labels(self):
        values = style_features(['', '!!!', 'A short story. Another story!'])
        self.assertEqual(values.shape, (3, 8))
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values[0, 0], 0)
        self.assertEqual(values[2, 2], 2)
        np.testing.assert_array_equal(values[2], style_features(['A short story. Another story!'])[0])

    def test_masked_duplicates_are_excluded_without_dropping_evaluation_films(self):
        train = pd.DataFrame(dict(movie_id=[1, 2, 3]))
        test = pd.DataFrame(dict(movie_id=[4, 5]))
        texts = pd.Series({1: 'A PERSON travels.', 2: 'another story', 3: 'unrelated',
                           4: 'a  person travels.', 5: 'last story'})
        earlier, later = variant_split(train, test, texts)
        self.assertEqual(earlier.movie_id.tolist(), [2, 3])
        pd.testing.assert_frame_equal(later, test)

    def test_person_masking_preserves_surrounding_text_and_offsets(self):
        text = 'Jane Doe meets John in Paris.'
        self.assertEqual(mask_people(text, [(0, 8), (15, 19)]), 'someone meets someone in Paris.')
        with self.assertRaises(ValueError):
            mask_people(text, [(0, 8), (5, 12)])

    def test_boilerplate_rule_and_empty_fallback_are_explicit(self):
        text = 'Directed by Jane. A family travels.'
        spans = [(0, 17), (18, len(text))]
        cleaned, removed = remove_boilerplate(text, spans)
        self.assertEqual(cleaned, 'A family travels.')
        self.assertEqual(removed, ['Directed by Jane.'])
        cleaned, _ = remove_boilerplate('A documentary.', [(0, 14)])
        self.assertEqual(cleaned, EMPTY_DESCRIPTION)

    def test_long_text_pooling_weights_windows_by_token_count(self):
        class Tokenizer:
            def num_special_tokens_to_add(self, pair):
                return 2

            def encode(self, text, **kwargs):
                return [int(word) for word in text.split()]

            def decode(self, tokens):
                return ' '.join(map(str, tokens))

        class Encoder:
            tokenizer = Tokenizer()
            max_seq_length = 4

            def encode(self, chunks, **kwargs):
                raw = np.array([[sum(map(int, text.split())), 1.] for text in chunks])
                return raw / np.linalg.norm(raw, axis=1, keepdims=True)

        encoded = encode_overviews(Encoder(), ['1 2 5', '4'])
        first = np.array([3., 1.]) / np.sqrt(10)
        last = np.array([5., 1.]) / np.sqrt(26)
        expected = (2 * first + last) / np.linalg.norm(2 * first + last)
        np.testing.assert_allclose(encoded[0], expected)
        np.testing.assert_allclose(encoded[1], np.array([4., 1.]) / np.sqrt(17))


if __name__ == '__main__':
    unittest.main()
