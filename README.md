# ai-science-audit-data

Audit harness, injection-corpus generator, and all measurements for the paper
*"Why Do Estimates of AI-Written Science Span 10% to 57%? An Adversarial Audit
of Population-Level Prevalence Estimators."*

Three families of population-level estimators of LLM-written scientific text
(excess vocabulary, distributional MLE, focal-word counting) are reimplemented
behind one interface, run on an identical 58,907-abstract corpus, scored
against injection corpora with known ground truth, and stress-tested with
placebo and vocabulary-drift analyses.

## Layout

```
pipeline/            the audit harness (Python 3.10+, stdlib only)
  fetch_corpus.py    shared evaluation corpus: PubMed + arXiv abstracts,
                     2010-2025, resumable per (source, year) cell
  estimators.py      the three estimator families behind one interface;
                     swappable vocabulary / baseline-window / form components
  make_kobak_vocab.py  export the published excess-vocabulary word list
  inject.py          --make-jobs: sample guaranteed-human pre-2020 abstracts
                     into edit jobs; --mix: build evaluation mixtures at
                     target prevalence 1/5/10/25/50% from returned edits
  kaggle_roundtrip.py  push edit jobs to a Kaggle T4 kernel and retrieve
                     edits.jsonl (free GPU tier; set your username first)
  kaggle_scale_roundtrip.py  the same 500 light-copyediting jobs through a
                     provider's 1.5B and 3B models -> edits_scale.jsonl,
                     which is the editor-size ladder in the limitations
  marker_loo.py      drop each of the 34 markers in turn and rescore all
                     three families, which bounds the Table 1 agreement
  vocab_size_sweep.py  flag rate against vocabulary length, random subsets
                     of the 900-word list at five sizes, seed 20260830
  placebo_ci.py      resample each placebo year, seed 20260830, and report
                     the endpoint gap and the full-ordering replicate count
  inversion.py       fit each family's affine response on the injection grid
                     and invert it at that family's own 2024 reading, with a
                     2000-replicate grid bootstrap, seed 20260830
  splithalf_calibration.py  build the LLM reference profile from one half of
                     the source abstracts and rescore the held-out half under
                     both calibrations, which bounds the reference overlap
  analyze.py         all analyses: spread table, component ablation, bias
                     curves, placebos, marker drift -> data/out/
  oneshot.py         every stage in order, resumable; one command = paper
  supervise.sh       rerun oneshot.py until clean exit
  await_kernel.sh    poll a running Kaggle kernel, download output only
kaggle_kernel/       the GPU edit kernel (Qwen2.5-7B, Mistral-7B-v0.3,
                     Phi-3.5-mini; light / rewrite / generate intensities)
data/kobak/          excess_words.txt, exported from the published
                     excess-vocabulary list (see Attribution)
results/             every measurement reported in the paper (see below)
```

## Reproduce

```
python3 pipeline/oneshot.py
```

That runs, in order, skipping any stage whose output already exists:

1. `fetch_corpus.py` harvests the shared corpus into `data/corpus/`
   (network-bound; NCBI at 3 req/s, arXiv at 1 req/3s; interrupt and rerun
   freely). Set `NCBI_API_KEY` for the faster PubMed rate.
2. `make_kobak_vocab.py` exports the 900-word published vocabulary
   (optional; the builtin 34-marker list works without it).
3. `inject.py --make-jobs` writes `data/inject/jobs.jsonl` from pre-2020
   abstracts.
4. `kaggle_roundtrip.py` runs the edit jobs on a free Kaggle T4. Replace
   `YOUR_KAGGLE_USERNAME` in `kaggle_roundtrip.py`, `await_kernel.sh`, and
   `kaggle_kernel/kernel-metadata.json`, and have the Kaggle CLI + API token
   installed. Any other route that appends
   `{"job_id", "model", "edited"}` records to `data/inject/edits.jsonl`
   works identically; the kernel needs no Kaggle-specific machinery.
5. `inject.py --mix` builds the evaluation mixtures and
   `data/llm_reference.jsonl` (the LLM reference profile used by the
   excess and distributional families).
6. `analyze.py` writes every number and CSV to `data/out/`.

CPU stages take minutes on the full corpus; the GPU stage is hours on a
Kaggle T4. Everything except the GPU stage is deterministic given the corpus;
job sampling and mixture construction are seeded.

## Results

`results/` holds the completed run backing the paper:

| file | paper element |
|---|---|
| `results_fill.json` | every number in the text, keyed by section |
| `spread.csv` | Table 1: three families x three strata, identical corpus |
| `ablation.csv` | Fig. 1: component swaps, degenerate cells marked |
| `bias_curves.csv` | Fig. 2: estimated vs true prevalence per family, model, intensity. 55 mixtures, being the primary 45 plus the ten-cell scale ladder, which every primary aggregate and Fig. 2 exclude |
| `placebo.csv` | false-positive floors on guaranteed-human pre-2020 text |
| `placebo_ci.json` | bootstrap on the placebo climb, endpoint gap and full-ordering count |
| `vocab_size_sweep.json` | focal flag rate at 34, 100, 228, 400 and 900 vocabulary words |
| `marker_loo.json` | leave-one-marker-out readings and spreads for all three families |
| `drift.csv` | Fig. 3: per-marker 2022-2025 trajectories, receding flags |
| `audit_results.{json,md}` | full machine- and human-readable audit report |

Headline checks: the three families read the identical 2024 cohort at 24.0%,
25.0%, and 24.7% (spread 1.0pp); light copyediting is recovered at 0.30 of
its true prevalence on average; the focal placebo floor runs 5.8% to 7.2% on
pre-2020 text; 12 of 34 builtin markers recede during 2025.

## Attribution

`data/kobak/excess_words.txt` is exported from the excess-vocabulary word
list released by Kobak, González-Márquez, Horvát, and Lause (MIT license,
https://github.com/berenslab/llm-excess-vocab), whose estimator this audit
reimplements as one of the three families.

## License

MIT. See `LICENSE`.
