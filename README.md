# Jacobian-lens rotation on CPU

Can J-lens word vectors from independently trained language models be mapped with a semi-orthogonal rotation and steer a second model toward held-out words? This is a small CPU test of [Murphy and Brostow's paper](https://arxiv.org/abs/2611.33304), not an implementation of the separate [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) hidden-state experiment. The [AI Search video](https://www.youtube.com/watch?v=aeN8TrR-kdw) links both and discloses Higgsfield sponsorship.

## Results

| Vectors | Map | Top-1 | Top-5 | Matched cosine |
|---|---|---:|---:|---:|
| J-lens | Rotation | 99.9% ± 0.2% | 100.0% ± 0.0% | 0.727 ± 0.001 |
| J-lens | Ridge | 100.0% ± 0.0% | 100.0% ± 0.0% | 0.788 ± 0.002 |
| J-lens | Random rotation | 0.9% ± 0.7% | 2.9% ± 1.0% | 0.002 ± 0.005 |
| J-lens | Coordinate padding | 1.1% ± 0.8% | 3.6% ± 1.5% | -0.001 ± 0.003 |
| Unembedding | Rotation | 100.0% ± 0.0% | 100.0% ± 0.0% | 0.620 ± 0.010 |
| Unembedding | Ridge | 100.0% ± 0.0% | 100.0% ± 0.0% | 0.655 ± 0.010 |
| Unembedding | Random rotation | 0.5% ± 0.5% | 2.6% ± 0.9% | 0.000 ± 0.003 |
| Unembedding | Coordinate padding | 0.5% ± 0.6% | 3.5% ± 0.5% | 0.004 ± 0.001 |

| Scale | Direction | Median rank improvement | Mean probability change | Cases with improved rank |
|---:|---|---:|---:|---:|
| 0.5 | Rotated J-lens | 2999.5 | +0.054762 | 100.0% |
| 0.5 | Random direction | -20.5 | -0.000001 | 48.0% |
| 1.0 | Rotated J-lens | 3017.0 | +0.413360 | 100.0% |
| 1.0 | Random direction | -52.0 | -0.000002 | 46.7% |

![Held-out retrieval](results/retrieval.png)

![Depth sweep](results/layers.png)

![Steering rank changes](results/steering.png)

The depth sweep uses the first 300 selected words, with 240 for fitting and 60 held out per split; all three depths use the same subsets.

## Setup and metrics

I used [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, Apache-2.0, middle block index 15); [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) (revision `50f5173d932e8e61f858120bcb800b97af589f46`, Apache-2.0, middle block index 6). I selected 1,000 common English words from [wordfreq](https://github.com/rspeer/wordfreq), retaining words that are a single leading-space token in both tokenizers. Wordfreq's data is CC BY-SA 4.0; its code is Apache-2.0. Its sources include [Google Books Ngrams](https://books.google.com/ngrams), [OpenSubtitles](https://www.opensubtitles.org/), and the freely available [SUBTLEX lists](http://crr.ugent.be/programs-data/subtitle-frequencies) by Brysbaert and colleagues. The contexts and neutral prompts were written for this run. The shared CPU host reported 8 logical CPUs (Intel(R) Xeon(R) Processor); the run used at most 4 threads.

For each model, I averaged the Jacobian pullback over 2 short contexts, following equations 1 and 2 of the paper, including the linear part of the final normalization. I centered and normalized word vectors using the training words, then fitted a semi-orthogonal Procrustes map. I repeated the 800/200 word split 5 times. The candidate pool contains the held-out words only. Top-1 and top-5 are the shares whose matching target vector ranks in the first one or five cosine neighbors; matched cosine measures directional agreement. Table uncertainty is sample standard deviation across splits. Ridge uses a fixed penalty of 0.1. Coordinate padding copies shared coordinates and pads the rest with zeros because model widths differ.

For steering, I used 50 held-out words from the first split on 3 neutral prompts, or 150 word-prompt cases per condition. At the recipient's last prompt position I added a normalized transferred direction, scaled by the local hidden-state norm. The random control used equal-norm random directions. Rank improvement is the original target-token rank minus its intervened rank, so positive is better. Probability change is the intervened probability minus the original probability.

The model revisions are pinned. The per-item outputs in `results/` use word indices; regenerate the vocabulary locally with `prepare.py` to recover the corresponding words. `results/summary.json` contains the full precision results, and `results/checks.json` records sanity checks.

## Run end to end

Use Python 3.13 and a CPU machine. The dependency file pins the versions used and selects a CPU PyTorch build. Model and package downloads require internet access.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python prepare.py
python pilot.py
python run.py
python analyze.py
python steer.py
python summarize_steering.py
python add_setup.py
MAX_WORDS=300 LAYER_FRACTION=0.25 python run.py
MAX_WORDS=300 LAYER_FRACTION=0.75 python run.py
python layers.py
python check_results.py
```

The scripts save model-derived arrays locally. The generated word list and intermediate arrays are not committed.

## Caveats

The context sample is much smaller than the paper's, the word list includes function words, the word splits are not stem-disjoint, and the models are smaller. The steering test uses a single split and a few prompts, with repeated words and prompts, so its cases are not independent. The layer comparison samples only a few depths. A last-position intervention and a small held-out candidate pool differ from the paper's broader protocol. The coordinate-padding baseline is basis-dependent, not an intrinsic distance between models. These observations do not establish that J-space is uniquely transferable, particularly because the unembedding baseline is strong.

## Licences

The code in this repository is MIT. The models are Apache-2.0. The wordfreq frequency data is CC BY-SA 4.0 and the library is Apache-2.0; see its [licence and source credits](https://github.com/rspeer/wordfreq#license). The original paper is CC BY 4.0. The locally generated vocabulary is not redistributed here.

Write-up: [Tech in General](https://nandigamharikrishna.substack.com) (link to the post will be added)
