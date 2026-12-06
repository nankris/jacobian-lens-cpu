import json
s=json.load(open('results/summary.json')); setup=s['setup']; url='https://github.com/nankris/jacobian-lens-cpu'
def pc(x): return f'{100*x:.1f}%'
def retrieval():
 out=['| Vectors | Map | Top-1 | Top-5 | Matched cosine |','|---|---|---:|---:|---:|']
 for typ,label in [('j','J-lens'),('unembed','Unembedding')]:
  for method,name in [('rotation','Rotation'),('ridge','Ridge'),('random','Random rotation'),('no_rotation','Coordinate padding')]:
   v=s[typ][method];out.append(f"| {label} | {name} | {pc(v['top1_mean'])} ± {pc(v['top1_sd'])} | {pc(v['top5_mean'])} ± {pc(v['top5_sd'])} | {v['cosine_mean']:.3f} ± {v['cosine_sd']:.3f} |")
 return '\n'.join(out)
def steering():
 out=['| Scale | Direction | Median rank improvement | Mean probability change | Cases with improved rank |','|---:|---|---:|---:|---:|']
 for scale in [0.5,1.0]:
  for method,name in [('rotation','Rotated J-lens'),('random','Random direction')]:
   v=s['steering'][f'{method}_{scale}'];out.append(f"| {scale} | {name} | {v['median_rank_improvement']:.1f} | {v['mean_probability_change']:+.6f} | {pc(v['fraction_rank_improved'])} |")
 return '\n'.join(out)
models=setup['models']; modeltext='; '.join(f"[{m['id']}](https://huggingface.co/{m['id']}) (revision `{m['revision']}`, {m['licence']}, middle block index {m['middle_layer']})" for m in models)
methods=f"I used {modeltext}. I selected {setup['n_words']:,} common English words from [wordfreq](https://github.com/rspeer/wordfreq), retaining words that are a single leading-space token in both tokenizers. Wordfreq's data is CC BY-SA 4.0; its code is Apache-2.0. Its sources include [Google Books Ngrams](https://books.google.com/ngrams), [OpenSubtitles](https://www.opensubtitles.org/), and the freely available [SUBTLEX lists](http://crr.ugent.be/programs-data/subtitle-frequencies) by Brysbaert and colleagues. The contexts and neutral prompts were written for this run. The shared CPU host reported {setup['logical_cpus']} logical CPUs ({setup['cpu_model']}); the run used at most {setup['threads']} threads."
protocol=f"For each model, I averaged the Jacobian pullback over {setup['n_contexts']} short contexts, following equations 1 and 2 of the paper, including the linear part of the final normalization. I centered and normalized word vectors using the training words, then fitted a semi-orthogonal Procrustes map. I repeated the {setup['training_words_per_split']}/{setup['test_words_per_split']} word split {setup['n_splits']} times. The candidate pool contains the held-out words only. Top-1 and top-5 are the shares whose matching target vector ranks in the first one or five cosine neighbors; matched cosine measures directional agreement. Table uncertainty is sample standard deviation across splits. Ridge uses a fixed penalty of {setup['ridge_lambda']}. Coordinate padding copies shared coordinates and pads the rest with zeros because model widths differ."
steertext=f"For steering, I used {setup['n_steering_words']} held-out words from the first split on {setup['n_steering_prompts']} neutral prompts, or {s['steering']['rotation_0.5']['n']} word-prompt cases per condition. At the recipient's last prompt position I added a normalized transferred direction, scaled by the local hidden-state norm. The random control used equal-norm random directions. Rank improvement is the original target-token rank minus its intervened rank, so positive is better. Probability change is the intervened probability minus the original probability."
layer_note = f"The depth sweep uses the first {s['layers'][0]['n_words']} selected words, with {s['layers'][0]['train_words']} for fitting and {s['layers'][0]['test_words']} held out per split; all three depths use the same subsets." if 'layers' in s else ''
limitations="The context sample is much smaller than the paper's, the word list includes function words, the word splits are not stem-disjoint, and the models are smaller. The steering test uses a single split and a few prompts, with repeated words and prompts, so its cases are not independent. The layer comparison samples only a few depths. A last-position intervention and a small held-out candidate pool differ from the paper's broader protocol. The coordinate-padding baseline is basis-dependent, not an intrinsic distance between models. These observations do not establish that J-space is uniquely transferable, particularly because the unembedding baseline is strong."
charts='![Held-out retrieval](results/retrieval.png)\n\n![Depth sweep](results/layers.png)\n\n![Steering rank changes](results/steering.png)'
draft=f'''# Can a rotation carry a word between small language models?

A CPU test of Jacobian-lens vectors, with an unembedding control

I wanted to see whether a direction learned from one language model could be rotated into another and still point toward the same word. In this small test, the rotation retrieved nearly all held-out words. The unembedding-only control was just as strong on top-1 retrieval, which limits what I can conclude about the Jacobian lens itself.

The [AI Search video](https://www.youtube.com/watch?v=aeN8TrR-kdw) links two distinct works. [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) describes rotating factual-recall hidden states. [Murphy and Brostow's paper](https://arxiv.org/abs/2611.33304) instead studies Jacobian-lens directions and reports that rotations transfer them across models. The video discloses a Higgsfield sponsorship. These are the researchers' reported claims; the run below is my own much smaller test.

## Setup

{methods}

{protocol}

{steertext}

## Results

{retrieval()}

{steering()}

{charts}

{layer_note}

## What I take away

- The fitted J-lens rotation performs well on this held-out retrieval task; the random map and coordinate-padding control provide reference points.
- Unembedding vectors also retrieve extremely well here. This experiment does not isolate a J-lens-specific retrieval advantage.
- The rotated J-lens direction improves the target rank in these prompts, while the equal-norm random direction is much less consistent. Probability shifts depend on intervention strength.
- Ridge is a useful comparison because a less constrained map can also fit the paired word vectors.

## Caveats and next steps

{limitations} I would next use a larger and more varied context sample, group word stems before splitting, expand the test vocabulary, and repeat the steering comparison across splits and prompts.

## Reproduce

The [repository]({url}) contains the scripts, per-item outputs, charts, setup, and licence details.
'''
open('draft.pre_humanize.md','w').write(draft)
readme=f'''# Jacobian-lens rotation on CPU

Can J-lens word vectors from independently trained language models be mapped with a semi-orthogonal rotation and steer a second model toward held-out words? This is a small CPU test of [Murphy and Brostow's paper](https://arxiv.org/abs/2611.33304), not an implementation of the separate [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) hidden-state experiment. The [AI Search video](https://www.youtube.com/watch?v=aeN8TrR-kdw) links both and discloses Higgsfield sponsorship.

## Results

{retrieval()}

{steering()}

{charts}

{layer_note}

## Setup and metrics

{methods}

{protocol}

{steertext}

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

{limitations}

## Licences

The code in this repository is MIT. The models are Apache-2.0. The wordfreq frequency data is CC BY-SA 4.0 and the library is Apache-2.0; see its [licence and source credits](https://github.com/rspeer/wordfreq#license). The original paper is CC BY 4.0. The locally generated vocabulary is not redistributed here.

Write-up: [Tech in General](https://nandigamharikrishna.substack.com) (link to the post will be added)
'''
open('README.md','w').write(readme)
