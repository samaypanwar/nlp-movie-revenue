"""Prepare and encode fixed person-name and production-boilerplate ablations."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from notebooks.corpus import CLEAN_PATH
from .encode import ENCODER, REVISION, encode_overviews
from .followup import fingerprint, read_vectors, save_json
from .text_only import cohort_from

BOILERPLATE = re.compile(r'\b(?:directed\s+by|produced\s+by|starring|documentar(?:y|ies)|based\s+on)\b', re.I)
EMPTY_DESCRIPTION = '[description removed]'


def mask_people(text, spans):
    result = []
    previous = 0
    for begin, end in sorted(spans):
        if not (previous <= begin < end <= len(text)):
            raise ValueError('Person spans must be nonoverlapping character offsets')
        result.extend([text[previous:begin], 'someone'])
        previous = end
    result.append(text[previous:])
    return ''.join(result)


def remove_boilerplate(text, sentence_spans, person_spans=()):
    retained = []
    removed = []
    for begin, end in sentence_spans:
        sentence = text[begin:end]
        if BOILERPLATE.search(sentence):
            removed.append(sentence)
        else:
            people = [(a - begin, b - begin) for a, b in person_spans if begin <= a < b <= end]
            retained.append(mask_people(sentence, people))
    return ' '.join(retained).strip() or EMPTY_DESCRIPTION, removed


def person_spans(text, sentence_tokenizer, word_tokenizer, tagger, chunker):
    result = []
    for begin, end in sentence_tokenizer.span_tokenize(text):
        sentence = text[begin:end]
        offsets = list(word_tokenizer.span_tokenize(sentence))
        words = [sentence[a:b] for a, b in offsets]
        tree = chunker.parse(tagger.tag(words))
        index = 0
        for node in tree:
            if hasattr(node, 'label'):
                count = len(node.leaves())
                if node.label() == 'PERSON':
                    result.append((begin + offsets[index][0], begin + offsets[index + count - 1][1]))
                index += count
            else:
                index += 1
    return result


def prepare(args):
    import nltk
    from nltk.chunk.named_entity import Maxent_NE_Chunker
    from nltk.tag import PerceptronTagger
    from nltk.tokenize import PunktTokenizer, TreebankWordTokenizer

    if args.nltk_data:
        nltk.data.path.insert(0, str(Path(args.nltk_data).resolve()))
    output = Path(args.output) / 'text_variants'
    output.mkdir(parents=True, exist_ok=True)
    cohort = cohort_from(pd.read_csv(args.corpus))
    manifest_path = output / 'preparation_manifest.json'
    manifest = dict(corpus_sha256=fingerprint(args.corpus), nltk=nltk.__version__,
                    recognizer='NLTK Maxent_NE_Chunker multiclass; PERSON only',
                    tokenizer='Punkt English sentence spans; Treebank word spans; English averaged perceptron POS tags',
                    boilerplate_pattern=BOILERPLATE.pattern, person_replacement='someone',
                    empty_description=EMPTY_DESCRIPTION,
                    resource_hashes={})
    if args.nltk_data:
        for path in sorted(Path(args.nltk_data).rglob('*.zip')):
            manifest['resource_hashes'][path.name] = fingerprint(path)
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Preparation settings changed; use a new output directory')
    save_json(manifest_path, manifest)
    cache = output / 'person_spans.jsonl'
    spans_by_id = {}
    if cache.exists():
        spans_by_id = {row['movie_id']: row['spans'] for row in
                       [json.loads(line) for line in cache.read_text(encoding='utf-8').splitlines()]}
    sentence_tokenizer, word_tokenizer = PunktTokenizer('english'), TreebankWordTokenizer()
    tagger, chunker = PerceptronTagger(lang='eng'), Maxent_NE_Chunker(fmt='multiclass')
    with cache.open('a', encoding='utf-8') as stream:
        for index, row in enumerate(cohort.itertuples()):
            if row.movie_id not in spans_by_id:
                spans = person_spans(row.overview, sentence_tokenizer, word_tokenizer, tagger, chunker)
                spans_by_id[row.movie_id] = spans
                stream.write(json.dumps(dict(movie_id=row.movie_id, spans=spans)) + '\n')
                stream.flush()
            if (index + 1) % 500 == 0:
                print(f'NER: {index + 1}/{len(cohort)} descriptions', flush=True)
    records = []
    for row in cohort.itertuples():
        spans = spans_by_id[row.movie_id]
        sentences = list(sentence_tokenizer.span_tokenize(row.overview))
        cleaned, removed = remove_boilerplate(row.overview, sentences)
        combined, _ = remove_boilerplate(row.overview, sentences, spans)
        records.append(dict(movie_id=row.movie_id, overview=row.overview,
                            person_masked=mask_people(row.overview, spans), boilerplate_removed=cleaned,
                            both=combined, person_count=len(spans), removed_sentences=len(removed),
                            detected_people=json.dumps([row.overview[a:b] for a, b in spans]),
                            removed_text=json.dumps(removed)))
    frame = pd.DataFrame(records)
    frame.to_csv(output / 'descriptions.csv', index=False)
    changed = frame.loc[frame.person_count.gt(0) | frame.removed_sentences.gt(0)]
    changed.sample(min(60, len(changed)), random_state=42).to_csv(output / 'inspection_sample.csv', index=False)
    print(frame[['person_count', 'removed_sentences']].describe().to_string(), flush=True)


def encode(args):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    output = Path(args.output) / 'text_variants'
    frame = pd.read_csv(output / 'descriptions.csv')
    cohort = cohort_from(pd.read_csv(args.corpus))
    if not np.array_equal(frame.movie_id.to_numpy(), cohort.movie_id.to_numpy()):
        raise ValueError('Transformed descriptions do not match the corpus order')
    original = read_vectors(args.embeddings, cohort)
    encoder = SentenceTransformer(ENCODER, revision=REVISION, device='cpu', local_files_only=True)
    # Check both short and long original overviews before reusing unchanged cached vectors.
    longest = frame.overview.str.len().nlargest(4).index.tolist()
    checks = list(dict.fromkeys([*longest, *frame.sample(12, random_state=42).index.tolist()]))
    reproduced = encode_overviews(encoder, frame.loc[checks, 'overview'].tolist())
    expected = original.loc[frame.loc[checks, 'movie_id']].to_numpy()
    difference = float(np.max(abs(reproduced - expected)))
    if not np.allclose(reproduced, expected, atol=2e-6, rtol=1e-5):
        raise ValueError(f'Original embedding cache did not reproduce: max difference {difference}')
    texts = list(dict.fromkeys(text for name in ['person_masked', 'boilerplate_removed', 'both']
                              for text, source in zip(frame[name], frame.overview) if text != source))
    print(f'Encoding {len(texts)} unique changed descriptions; original cache max difference {difference:g}', flush=True)
    vectors = encode_overviews(encoder, texts)
    lookup = {text: vector for text, vector in zip(texts, vectors)}
    details = {}
    for name in ['person_masked', 'boilerplate_removed', 'both']:
        pooled = original.loc[frame.movie_id].to_numpy().copy()
        changed = frame[name].ne(frame.overview).to_numpy()
        pooled[changed] = np.array([lookup[text] for text in frame.loc[changed, name]])
        np.savez_compressed(output / f'{name}.npz', movie_ids=frame.movie_id.to_numpy(), vectors=pooled, revision=REVISION)
        details[name] = dict(changed=int(changed.sum()), fallback=int(frame[name].eq(EMPTY_DESCRIPTION).sum()))
    save_json(output / 'encoding_manifest.json', dict(
        encoder=ENCODER, revision=REVISION, descriptions_sha256=fingerprint(output / 'descriptions.csv'),
        source_embeddings_sha256=fingerprint(args.embeddings), source_cache_check_max_difference=difference,
        source_cache_check_movie_ids=frame.loc[checks, 'movie_id'].tolist(), unique_changed_texts=len(texts),
        variants=details, torch=torch.__version__, sentence_transformers=version('sentence-transformers'),
        transformers=version('transformers'), numpy=np.__version__, pandas=pd.__version__, device='cpu', threads=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'encode'], required=True)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--embeddings', default='outputs/minilm_embeddings.npz')
    parser.add_argument('--output', default='outputs/followup_2026_11_28')
    parser.add_argument('--nltk-data', help='Directory containing the downloaded NLTK resources')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args)
    else:
        encode(args)
