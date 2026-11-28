"""Cache pinned frozen embeddings with the original notebook's window pooling."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def encode_overviews(encoder, overviews, batch_size=64):
    tokenizer = encoder.tokenizer
    window_size = encoder.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    chunks, owners, weights = [], [], []
    for row, overview in enumerate(overviews):
        tokens = tokenizer.encode(overview, add_special_tokens=False, verbose=False)
        if len(tokens) <= window_size:
            chunks.append(overview)
            owners.append(row)
            weights.append(max(1, len(tokens)))
        else:
            for start in range(0, len(tokens), window_size):
                window = tokens[start:start + window_size]
                chunks.append(tokenizer.decode(window))
                owners.append(row)
                weights.append(len(window))
    vectors = encoder.encode(chunks, normalize_embeddings=True, show_progress_bar=True, batch_size=batch_size)
    pooled = np.zeros((len(overviews), vectors.shape[1]))
    np.add.at(pooled, owners, vectors * np.asarray(weights)[:, None])
    pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    return pooled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    movies = pd.read_csv(args.corpus)
    films = movies.dropna(subset=['revenue', 'release_year'])
    encoder = SentenceTransformer(ENCODER, revision=REVISION, device='cpu')
    pooled = encode_overviews(encoder, films.overview.tolist())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, movie_ids=films.movie_id.to_numpy(), vectors=pooled,
                        revision=REVISION)
    print(f'Saved {len(films)} film embeddings', flush=True)


if __name__ == '__main__':
    main()
