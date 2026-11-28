"""Build the concise project write-up as matching PDF and LaTeX documents."""

import argparse
from html import escape
import json
from pathlib import Path

import pandas as pd

TITLE = 'Predicting Movie Revenue from Plot Overviews'
ABSTRACT = (
    'We test whether movie descriptions predict recorded box-office revenue and whether they add '
    'information beyond metadata. We describe 32,105 overviews with unsupervised topics and evaluate '
    'text models on 2,806 later films. Frozen sentence embeddings with median regression achieve '
    'log mean absolute error of 2.276, versus 2.433 for a constant baseline, a 6.47% reduction. '
    'The improvement over embedding ridge is 0.061 (95% paired interval 0.034 to 0.087). '
    'Supervised topics yield a smaller gain; masking names or removing boilerplate has no clear '
    'pooled effect. A separate ridge comparison finds little incremental value beyond metadata. '
    'The reused evaluation windows make these results exploratory.'
)
SECTIONS = [
    ('Introduction', [
        'Film revenue matters for financing and distribution decisions, but short plot descriptions '
        'omit budgets, marketing, and release strategy. We ask whether their language nevertheless '
        'contains useful predictive information. We compare lexical features, topics, and contextual '
        'embeddings, then test alternative regression heads and text perturbations. Embeddings with '
        'median regression perform best among the tested configurations; the absolute errors remain large.',
    ]),
    ('Methods', [
        'Data. Each document is one overview from the public Kaggle movie metadata dataset [1]. '
        'We retain English-original-language records, normalize whitespace, remove empty and placeholder '
        'descriptions, collapse equivalent rows, and exclude conflicting movie IDs. This leaves 32,105 '
        'overviews from 45,466 source rows. Prediction uses the 6,348 films with positive recorded '
        'revenue and valid release dates. The response is natural log revenue. Zero financial values '
        'are treated as missing; currency, geographic gross scope, and receipt timing are not documented.',
        'Unsupervised task. Nonnegative matrix factorization (NMF) represents TF-IDF as nonnegative '
        'movie-topic and topic-word matrices [2]. A separate five-topic fit describes the overview '
        'corpus; predictive NMF searches 5, 10, and 20 topics within training folds. Topics provide '
        'interpretable themes and a low-dimensional alternative to word features.',
        'Supervised task. Word TF-IDF uses alphabetic tokens of at least two letters and min_df=2. '
        'The lexical extension compares unigrams with unigrams/bigrams, English stop-word filtering, '
        'and sublinear term frequency. Ridge alpha is selected by validation MAE. The contextual '
        'representation is the frozen 384-dimensional all-MiniLM-L6-v2 encoder [3,4], with pinned '
        'weights and token-count pooling for long overviews. We compare original embedding ridge, '
        'training-standardized ridge, and median regression [6]. Median regression minimizes '
        'absolute-error-equivalent loss with an L1 penalty; its alpha grid is 0.001, 0.01, 0.1, 1. '
        'It changes both loss and regularization, so their effects cannot be isolated.',
        'Additional comparisons. Continuous semi-supervised NMF (CSSNMF) jointly fits topics and '
        'a signed revenue regression [5]. Its alternating nonnegative least-squares solver searches '
        'the same topic counts and supervision weights 0, 0.0001, 0.001, 0.01, 0.1, 1, with no '
        'metadata or coefficient penalty. Its warm NMF initialization differs from the paper. '
        'Only converged validation fits compete; 11 of 72 configurations exceed the recorded '
        'compute budget. Prediction always infers topic weights without revenue labels. '
        'We also fit shallow boosted trees on embeddings (absolute-error loss; 200 iterations), '
        'and a baseline using eight description length/style features.',
        'Text checks. A fixed NLTK recognizer [7] replaces PERSON spans with someone. A separate '
        'rule removes sentences mentioning directed by, produced by, starring, documentary, or '
        'based on. We test each change and their combination, retaining an explicit fallback for '
        'empty descriptions. Each transformed model has an original-text comparator using exactly '
        'the same permitted training films. A 50-span audit finds false positives and partial names; '
        'these are imperfect perturbations, not a complete anonymity or memorization test.',
        'Validation. Evaluation windows are 2005-2008, 2009-2011, 2012-2013, and 2014-2016 '
        '(868, 729, 481, and 728 films). Each uses earlier films for training and the two preceding '
        'three-year windows for hyperparameter selection. Selection minimizes pooled validation-film '
        'MAE. Vocabularies, topics, and scalers are fitted on training films only. Exact matching '
        'overviews, including transformed duplicates for the ablations, are excluded from training. '
        'The reference predicts median training log revenue. Paired intervals use 2,000 film '
        'bootstraps within release year, conditional on fitted models and observed years.',
    ]),
    ('Results', [
        'Unsupervised NMF recovers family/life, film/documentary, romance, war, and New York/city '
        'themes. Some components reflect synopsis conventions rather than distinct narrative content. '
        'In the latest 20-topic fit, science-fiction/mission language has the largest positive '
        'contribution per weight standard deviation; film/documentary language has the largest '
        'negative contribution. These are conditional regression associations, not revenue effects.',
        'Table 1 compares the same evaluation films. Median regression improves on original '
        'embedding ridge by 0.0606 log MAE (95% interval 0.0342 to 0.0873), and on standardized '
        'ridge by 0.0511 (0.0240 to 0.0784). It beats the constant baseline in every release window. '
        'Standardized ridge selects the largest searched penalty, and median regression selects '
        'the smallest penalty in the last two windows; neither search establishes a fully tuned optimum.',
    ]),
    ('Discussion', [
        'Descriptions carry modest predictive information. Frozen embeddings with median regression '
        'are the strongest tested description-only procedure. Topic models provide interpretable '
        'summaries but smaller predictive gains. More complex supervision does not automatically '
        'improve generalization, and the choice of regression objective matters alongside representation.',
        'The analysis is retrospective and conditional on observed positive revenue. The release '
        'windows were already inspected; intervals omit model-selection uncertainty, repeated '
        'comparisons, and dependence among related films. Chronological splitting does not date '
        'encoder pretraining or establish that overviews were available before release. Revenue '
        'provenance and imperfect text perturbations further limit interpretation. A future study '
        'should use dated pre-release descriptions and a new release cohort, then test the improved '
        'regression head with metadata on identical films. These results do not establish investment '
        'returns, causal narrative effects, or accurate prospective box-office forecasts.',
    ]),
]
REFERENCES = [
    ('sibamsamanta07. Movies Dataset 45K Films with Budget and Revenue. Kaggle dataset.',
     'https://www.kaggle.com/datasets/sibamsamanta07/movies-dataset-45k-films-with-budget-and-revenue'),
    ('Lee, D. D., and Seung, H. S. (1999). Learning the parts of objects by non-negative matrix '
     'factorization. Nature, 401, 788-791.', 'https://doi.org/10.1038/44565'),
    ('Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese '
     'BERT-Networks. EMNLP-IJCNLP, 3982-3992.', 'https://aclanthology.org/D19-1410/'),
    ('Sentence Transformers. all-MiniLM-L6-v2 model card.',
     'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2'),
    ('Lindstrom, M. R., Ding, X., Liu, F., Somayajula, A., and Needell, D. (2023). Continuous '
     'Semi-Supervised Nonnegative Matrix Factorization. Algorithms, 16(4), 187.', 'https://doi.org/10.3390/a16040187'),
    ('scikit-learn contributors. QuantileRegressor documentation. Accessed November 28, 2026.',
     'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html'),
    ('NLTK Project. Named entity chunker documentation. Accessed November 28, 2026.',
     'https://www.nltk.org/api/nltk.chunk.named_entity.html'),
]


def evidence(root):
    from .run import paired_summary
    predictions = pd.read_csv(root / 'followup_2026_11_28/combined_predictions.csv')
    topics = pd.read_csv(root / 'text_interpretation/predictions.csv')
    topics = topics.loc[topics.model.isin(['ANLS CSSNMF', 'Unsupervised NMF ridge'])]
    summary = paired_summary(pd.concat([predictions, topics], ignore_index=True), 'Training median')
    pooled = summary.loc[summary.window.eq('Pooled')].set_index('model')
    labels = [('Training median', 'Constant training median'), ('Original TF-IDF ridge', 'Unigram TF-IDF ridge'),
              ('Selected lexical', 'Selected lexical ridge'), ('Unsupervised NMF ridge', 'Unsupervised NMF ridge'),
              ('ANLS CSSNMF', 'ANLS CSSNMF'), ('Original embedding ridge', 'Embedding ridge'),
              ('Standardized embedding ridge', 'Standardized embedding ridge'),
              ('Embedding median regression', 'Embedding median regression'),
              ('Embedding boosted trees', 'Embedding boosted trees'), ('Description style', 'Description style')]
    table = [['Model', 'MAE', 'Change', '95% paired interval']]
    for name, label in labels:
        row = pooled.loc[name]
        table.append([label, f'{row.mae:.3f}', f'{row.delta_mae:+.3f}', f'[{row.lower_95:+.3f}, {row.upper_95:+.3f}]'])
    ablations = [['Text change', 'MAE', 'Change', '95% paired interval']]
    for name, label in [('person_masked', 'Person names masked'), ('boilerplate_removed', 'Boilerplate removed'),
                        ('both', 'Both changes')]:
        original, transformed = f'Original embedding matched {name}', f'Embedding {name}'
        matched = paired_summary(predictions.loc[predictions.model.isin([original, transformed])], original)
        row = matched.loc[matched.window.eq('Pooled') & matched.model.eq(transformed)].iloc[0]
        ablations.append([label, f'{row.mae:.3f}', f'{row.delta_mae:+.3f}', f'[{row.lower_95:+.3f}, {row.upper_95:+.3f}]'])
    return table, ablations


def paragraphs_after_tables():
    return [
        'Supervised NMF improves on its unsupervised ANLS comparator by 0.0226 log MAE '
        '(95% interval 0.0134 to 0.0323), but the selected latest dictionaries are almost identical '
        '(mean matched cosine 0.9998). Strong supervision can fit label-guided training weights '
        'that text-only inference cannot reproduce. Earlier unconverged projected-solver fits '
        'are therefore excluded from the main comparison.',
        'The selected lexical extension improves numerically on unigram TF-IDF by 0.0162, '
        'but its paired interval crosses zero. Boosted trees do not clearly improve on original '
        'embedding ridge in the pooled paired comparison. Length/style features perform worse '
        'than the constant baseline. None of the text perturbations has a clear pooled effect '
        'against its matched comparator (Table 2); this does not prove that names, format cues, '
        'or pretrained knowledge are irrelevant.',
        'In the separate company-listed, CPI-covered cohort (2,660 evaluation films), tuned '
        'metadata ridge scores 1.651346 and metadata plus embeddings scores 1.651339 '
        '(change -0.000007; interval -0.011826 to 0.012397). Controls include release timing, '
        'runtime, genre, collection membership, and pooled production companies. The different '
        'cohorts prevent direct comparison of these absolute errors with Table 1. This ridge '
        'experiment does not test the new median-regression head beyond metadata.',
    ]


def tex_escape(text):
    special = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(special.get(character, character) for character in text)


def main(args):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak, KeepTogether, Spacer

    authors = json.loads(Path(args.authors).read_text(encoding='utf-8')) if args.authors else []
    author_lines = [f'{row["name"]} | {row["andrew_id"]} | {row["campus"]}' for row in authors]
    if not author_lines:
        author_lines = ['Team names, Andrew IDs and campuses pending']
    table, ablations = evidence(Path(args.outputs))
    body = []
    for section, paragraphs in SECTIONS:
        body.append(('heading', section))
        body.extend(('paragraph', text) for text in paragraphs)
        if section == 'Results':
            body.append(('table', ('Table 1. Description-only prediction on 2,806 films. Changes use the constant baseline; lower MAE is better.', table)))
            body.extend(('paragraph', text) for text in paragraphs_after_tables())
            body.append(('table', ('Table 2. Text perturbations versus original-text controls fitted to the same training films. Negative changes favor the perturbation.', ablations)))

    tex = [r'\documentclass[12pt]{article}', r'\usepackage[margin=1in]{geometry}',
           r'\usepackage[T1]{fontenc}', r'\usepackage{newtxtext,booktabs,hyperref}',
           r'\hypersetup{hidelinks}', r'\title{' + tex_escape(TITLE) + '}',
           r'\author{' + r' \\ '.join(tex_escape(line) for line in author_lines) + '}',
           r'\date{46-924 Natural Language Processing}', r'\begin{document}', r'\maketitle',
           r'\begin{abstract}', tex_escape(ABSTRACT), r'\end{abstract}']
    for kind, content in body:
        if kind == 'heading':
            tex.append(r'\section{' + content + '}')
        elif kind == 'paragraph':
            tex.extend([tex_escape(content), ''])
        else:
            caption, rows = content
            tex.extend([r'\begin{table}[htbp]\centering', r'\caption*{' + tex_escape(caption) + '}',
                        r'\begin{tabular}{@{}lrrl@{}}\toprule'])
            tex.extend(' & '.join(tex_escape(cell) for cell in row) + r' \\' + (r'\midrule' if index == 0 else '')
                       for index, row in enumerate(rows))
            tex.extend([r'\bottomrule\end{tabular}', r'\end{table}'])
    tex.append(r'\section*{References}')
    for index, (reference, url) in enumerate(REFERENCES, 1):
        tex.extend([f'[{index}] ' + tex_escape(reference) + r' \url{' + url + r'}\par', ''])
    appendix = ('The repository contains the corpus builder, two notebooks, experiment scripts, tests, '
                'and reproduction instructions. The README gives data links and checksums; raw data, '
                'per-film outputs, model caches, and local task prompts are excluded from Git. '
                'The recorded follow-up used Python 3.11.9; the original Poetry environment specifies '
                'Python 3.14. Manifests record the actual library versions and complete candidate scores. '
                'Run python -m unittest discover -s experiments to execute the checks (27 passed).')
    tex.extend([r'\clearpage\appendix\section{Code and reproducibility}', tex_escape(appendix),
                r'\par Code: \url{' + args.code_url + '}', r'\end{document}'])
    # caption* is provided by caption; retain article's default body size throughout.
    tex[3] = r'\usepackage{newtxtext,booktabs,hyperref,caption}'
    Path('latex/main.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')

    font_dir = Path(args.font_dir)
    fonts = [('ReportTimes', 'times.ttf', 'Times-Roman'), ('ReportTimesBold', 'timesbd.ttf', 'Times-Bold'),
             ('ReportTimesItalic', 'timesi.ttf', 'Times-Italic'), ('ReportTimesBoldItalic', 'timesbi.ttf', 'Times-BoldItalic')]
    for name, filename, fallback in fonts:
        if (font_dir / filename).exists():
            pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
        else:
            pdfmetrics.registerFont(pdfmetrics.Font(name, fallback, 'WinAnsiEncoding'))
    pdfmetrics.registerFontFamily('ReportTimes', normal='ReportTimes', bold='ReportTimesBold',
                                  italic='ReportTimesItalic', boldItalic='ReportTimesBoldItalic')
    normal = ParagraphStyle('body', fontName='ReportTimes', fontSize=12, leading=14.5, spaceAfter=7)
    title = ParagraphStyle('title', parent=normal, fontName='ReportTimesBold', fontSize=17, leading=20,
                           alignment=TA_CENTER, spaceAfter=8)
    centered = ParagraphStyle('centered', parent=normal, alignment=TA_CENTER, spaceAfter=5)
    heading = ParagraphStyle('heading', parent=normal, fontName='ReportTimesBold', spaceBefore=9,
                             spaceAfter=5, keepWithNext=True)
    caption = ParagraphStyle('caption', parent=normal, fontName='ReportTimesItalic', spaceBefore=5,
                             spaceAfter=6, keepWithNext=True)
    cell = ParagraphStyle('cell', parent=normal, leading=14, spaceAfter=0)
    story = [Paragraph(escape(TITLE), title)]
    story.extend(Paragraph(escape(line), centered) for line in author_lines)
    story.extend([Paragraph('46-924 Natural Language Processing', centered),
                  Paragraph('Abstract', heading), Paragraph(escape(ABSTRACT), normal)])
    for kind, content in body:
        if kind == 'heading':
            story.append(Paragraph(content, heading))
        elif kind == 'paragraph':
            story.append(Paragraph(escape(content), normal))
        else:
            label, rows = content
            rendered = [[Paragraph(escape(value), cell) for value in row] for row in rows]
            item = Table(rendered, colWidths=[197, 49, 65, 157], repeatRows=1, hAlign='LEFT')
            item.setStyle(TableStyle([('LINEABOVE', (0, 0), (-1, 0), .7, colors.black),
                                      ('LINEBELOW', (0, 0), (-1, 0), .5, colors.black),
                                      ('LINEBELOW', (0, -1), (-1, -1), .7, colors.black),
                                      ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                      ('LEFTPADDING', (0, 0), (-1, -1), 3),
                                      ('RIGHTPADDING', (0, 0), (-1, -1), 3),
                                      ('TOPPADDING', (0, 0), (-1, -1), 3),
                                      ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
            story.append(KeepTogether([Paragraph(escape(label), caption), item]))
            story.append(Spacer(1, 6))
    story.append(Paragraph('References', heading))
    for index, (reference, url) in enumerate(REFERENCES, 1):
        story.append(Paragraph(f'[{index}] {escape(reference)} <link href="{escape(url, quote=True)}" color="black">Source</link>.', normal))
    story.extend([PageBreak(), Paragraph('Code appendix', heading), Paragraph(escape(appendix), normal),
                  Paragraph(f'<link href="{escape(args.code_url, quote=True)}" color="black">{escape(args.code_url)}</link>', normal)])
    output = Path('reports/movie_revenue_report.pdf')
    doc = SimpleDocTemplate(str(output), pagesize=(8.5 * inch, 11 * inch),
                            leftMargin=inch, rightMargin=inch, topMargin=.7 * inch,
                            bottomMargin=.7 * inch, title=TITLE, author='; '.join(row['name'] for row in authors))
    def footer(canvas, document):
        canvas.setFont('ReportTimes', 12)
        canvas.drawCentredString(4.25 * inch, .36 * inch, str(document.page))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f'Saved {output} and latex/main.tex; {len(table) - 1} model rows, two tables.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', default='outputs')
    parser.add_argument('--authors', help='JSON list containing name, andrew_id, and campus')
    parser.add_argument('--font-dir', default='C:/Windows/Fonts')
    parser.add_argument('--code-url', default='https://github.com/samaypanwar/nlp-movie-revenue/tree/project-writeup-2026-11-28')
    main(parser.parse_args())
