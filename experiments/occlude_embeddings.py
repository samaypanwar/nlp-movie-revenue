"""Local word-deletion prediction sensitivity for selected embedding examples."""

import re
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from notebooks.corpus import CLEAN_PATH

from .text_only import cohort_from
from .run import split
from .ridge_track import fit_ridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--embeddings', default='outputs/minilm_embeddings.npz')
    args = parser.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    output = Path('outputs/embedding_interpretation')
    examples = pd.read_csv(output / 'extreme_examples.csv')
    titles = ["Glen Campbell: I'll Be Me", 'Eden', 'The Nice Guys', "Don't Breathe", 'Jimmy Carter Man from Plains', 'Magic Mike', 'Miral']
    examples = examples.loc[examples.title.isin(titles)]
    corpus = cohort_from(pd.read_csv(args.corpus))
    cache = np.load(args.embeddings)
    vectors = pd.DataFrame(cache['vectors'], index=cache['movie_ids'])
    settings = json.loads(Path('outputs/text_only_ridge/selection.json').read_text())
    models = {}
    for row in settings:
        if row['model'] != 'Embedding':
            continue
        start, end = map(int, row['window'].split('-'))
        train, _ = split(corpus, start, end)
        models[row['window']] = fit_ridge(vectors.loc[train.movie_id].to_numpy(), np.log(train.revenue.to_numpy()), alpha=row['alpha'])
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                                  revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', device='cpu', local_files_only=True)
    texts = []
    records = []
    for row in examples.itertuples():
        tokens = encoder.tokenizer.encode(row.overview, add_special_tokens=False)
        if len(tokens) > encoder.max_seq_length - 2:
            raise ValueError('Example needs original long-text pooling')
        texts.append(row.overview)
        records.append(dict(title=row.title, movie_id=row.movie_id, window=row.window, removed_word='[none]', original=True))
        for match in re.finditer(r'\b[A-Za-z]{3,}\b', row.overview):
            if match.group().lower() in {'the', 'and', 'with', 'his', 'her', 'into', 'from', 'for', 'who', 'him', 'she', 'they', 'their', 'this', 'that', 'are', 'was', 'has'}:
                continue
            variant = row.overview[:match.start()] + row.overview[match.end():]
            texts.append(variant)
            records.append(dict(title=row.title, movie_id=row.movie_id, window=row.window, removed_word=match.group(), original=False))
    embeddings = encoder.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    for record, vector in zip(records, embeddings):
        record['prediction'] = float(models[record['window']].predict(vector[None, :])[0])
    frame = pd.DataFrame(records)
    originals = frame.loc[frame.original].set_index('movie_id').prediction
    frame['change_when_deleted'] = frame.prediction - frame.movie_id.map(originals)
    reference = examples.set_index('movie_id').prediction
    check = frame.loc[frame.original]
    if not np.allclose(check.prediction, check.movie_id.map(reference), atol=1e-5):
        raise RuntimeError('Reencoded original predictions differ from cached evaluation')
    frame.to_csv(output / 'word_deletion_sensitivity.csv', index=False)
    for title, group in frame.loc[~frame.original].groupby('title'):
        selected = group.loc[group.change_when_deleted.abs().nlargest(4).index]
        print(title, selected[['removed_word', 'change_when_deleted']].to_dict('records'), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
