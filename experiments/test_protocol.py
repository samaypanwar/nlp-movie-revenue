"""Regression checks for chronological separation and paired comparisons."""

import unittest

import numpy as np
import pandas as pd

from experiments.features import controls, text_features
from experiments.run import paired_summary, split


class ProtocolTests(unittest.TestCase):
    def test_split_uses_only_earlier_films_and_excludes_matching_plots(self):
        frame = pd.DataFrame({
            'movie_id': [1, 2, 3, 4, 5, 6],
            'release_year': [2000, 2001, 2005, 2006, 2008, 2009],
            'normalized_plot': ['same', 'earlier', 'same', 'test', 'last', 'future'],
        })
        train, validation = split(frame, 2005, 2008)
        self.assertEqual(train.movie_id.tolist(), [2])
        self.assertEqual(validation.movie_id.tolist(), [3, 4, 5])
        self.assertTrue(train.release_year.lt(2005).all())
        self.assertFalse(train.normalized_plot.isin(validation.normalized_plot).any())

    def test_unseen_categories_do_not_change_training_features(self):
        train = pd.DataFrame({
            'release_year': np.arange(1990, 1996), 'runtime': [80, 90, 100, 110, 120, 130],
            'release_month': [1, 2, 3, 4, 5, 6], 'collection_id': [None] * 6,
            'genres': [['Drama']] * 6, 'production_companies': [[1]] * 6,
            'overview': ['family adventures family story'] * 6,
        })
        before = train.copy(deep=True)
        seen = train.iloc[:1].copy(deep=True)
        unseen = seen.copy(deep=True)
        unseen['genres'] = [['New genre']]
        unseen['production_companies'] = [[99999]]
        unseen['runtime'] = [10000]
        c_seen, ct_seen = controls(train, seen)
        c_unseen, ct_unseen = controls(train, unseen)
        np.testing.assert_array_equal(c_seen.toarray(), c_unseen.toarray())
        self.assertEqual(ct_seen.shape, ct_unseen.shape)
        self.assertLess(ct_unseen.nnz, ct_seen.nnz)
        pd.testing.assert_frame_equal(train, before)
        unseen['overview'] = ['newvocabulary newvocabulary']
        x_seen, _, v_seen = text_features(train, seen)
        x_unseen, xt_unseen, v_unseen = text_features(train, unseen)
        np.testing.assert_array_equal(x_seen.toarray(), x_unseen.toarray())
        self.assertEqual(v_seen.vocabulary_, v_unseen.vocabulary_)
        self.assertEqual(xt_unseen.nnz, 0)

    def test_paired_summary_aligns_films_after_row_shuffle(self):
        rows = []
        for movie, year, error in [(1, 2005, 1.0), (2, 2005, 3.0), (3, 2006, 5.0)]:
            rows.extend([
                dict(movie_id=movie, release_year=year, window='2005-2008',
                     model='Tuned controls', absolute_error=error),
                dict(movie_id=movie, release_year=year, window='2005-2008',
                     model='Text', absolute_error=error + 2),
            ])
        summary = paired_summary(pd.DataFrame(rows).sample(frac=1, random_state=13))
        text = summary.loc[summary.model.eq('Text')]
        self.assertEqual(len(text), 2)
        np.testing.assert_allclose(text.delta_mae, 2)
        np.testing.assert_allclose(text.mae, 5)
        np.testing.assert_allclose(text.lower_95, 2)
        np.testing.assert_allclose(text.upper_95, 2)
        self.assertTrue(text.films.eq(3).all())

    def test_incomplete_pairing_is_rejected(self):
        frame = pd.DataFrame([
            dict(movie_id=1, release_year=2005, window='2005-2008', model='Tuned controls', absolute_error=1.),
            dict(movie_id=2, release_year=2005, window='2005-2008', model='Tuned controls', absolute_error=1.),
            dict(movie_id=1, release_year=2005, window='2005-2008', model='Text', absolute_error=1.),
        ])
        with self.assertRaises(ValueError):
            paired_summary(frame)


if __name__ == '__main__':
    unittest.main()
