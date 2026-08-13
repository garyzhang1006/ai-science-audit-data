# AIScience-AUDIT — estimator audit results

Run of 2026-08-13. Every value below is read from `data/out/` and is the
output of the corrected `analyze.py` on the complete three-model injection grid.
Companion files: `audit_results.xlsx` (same tables as sheets), `audit_results.json`
(machine-readable), and the five source CSVs.

---

## 1. Run scope

| quantity | value |
|---|---|
| Corpus abstracts | 58,907 |
| — PubMed | 32,000 |
| — arXiv (cs.LG, cs.CL) | 26,907 |
| Year range | 2010–2025 |
| 2024 evaluation cohort | 4,000 |
| Injection edits | 4,500 (3 models × 3 intensities × 500 abstracts) |
| Models | Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Phi-3.5-mini-instruct |
| Providers | 3 (Alibaba, Mistral AI, Microsoft) |
| Mixtures | 45 |
| LLM reference profile | 1,500 full-generation abstracts |

Llama-3.1-8B-Instruct is absent: gated Hugging Face repo, no token available in the
Kaggle kernel. Phi-3.5-mini-instruct was substituted so that the three-model and
multi-provider requirements are met by ungated weights.

**Corpus caveat.** arXiv cells fall short of the 2,000/cell target in early years
(2010: 413, 2011: 578, 2012: 1,218, 2013: 1,330, 2014: 1,544, 2015: 1,824; full 2,000
from 2016). PubMed reaches 2,000 in all 16 cells. The pre-2020 human baseline is
therefore PubMed-weighted in exactly the years every ablation baseline window fits its
counterfactual on.

---

## 2. Cross-family spread — Table 1, abstract \TK{spread}

Prevalence estimates for the identical 2024 evaluation corpus.

| Stratum | excess | distmle | focal | spread (pp) |
|---|---|---|---|---|
| All fields | 24.02% | 25.00% | 24.73% | 0.98 |
| Computer science | 35.40% | 36.50% | 31.45% | 5.05 |
| Biomedicine | 15.85% | 14.50% | 18.00% | 3.50 |

`spread_pp_all` = **1.0 pp**

Paper line 36 `\TK{est A/B/C}`: excess **24.0%**, distmle **25.0%**, focal **24.7%**.
Line 86 `\TK{pp}`: **1.0** overall, **5.1** within computer science.

> **Interpretation.** On identical corpora the three families agree to within one
> percentage point. The published 47 pp spread is not a property of the estimators;
> it is a property of running them on different corpora with different vocabularies.
> The draft's pre-registered branch fires (spread < 5 pp): Section 4 leads with bias
> curves. Consider leading the abstract with the agreement result.

> **Sensitivity.** This value fell from 2.78 pp to 0.98 pp when the third model entered
> `llm_reference.jsonl`. `excess` and `distmle` calibrate against that reference
> (Phi marker rate 0.00497 vs Mistral 0.00370, +34%); `focal` uses no reference and did
> not move. The all-fields spread is sensitive to reference composition at ~2 pp.

---

## 3. Component-swap ablation — Section 4.1, Figure 1

| family | vocabulary | 2013-2021 | 2015-2019 | 2010-2021 |
|---|---|---|---|---|
| excess | builtin | 0.2402 | 0.2505 | 0.2455 |
| excess | kobak | 0.1672 | 0.2319 | 0.1835 |
| distmle | builtin | 0.2500 | 0.2500 | 0.2575 |
| distmle | kobak | 0.2625 | 0.2775 | 0.2725 |
| focal | builtin | 0.2472 | 0.2472 | 0.2472 |
| focal | kobak | 0.9992 † | 0.9992 † | 0.9992 † |

† `degenerate = True`. focal + kobak returns 0.99925 at every baseline: focal flags any
document containing ≥ 1 marker and the 900-word Kobak list matches 3,997 of 4,000 2024
documents. Saturated configuration, not a measurement.

**Variance attribution** (share of pi-variance explained by each swapped axis):

| cells used | family | vocabulary | baseline |
|---|---|---|---|
| all 18 (as-run) | 0.408 | 0.179 | 0.0 |
| 15 non-degenerate | 0.369 | 0.077 | 0.066 |

> **The draft's claim fails.** Line 36 states vocabulary choice alone accounts for more
> of the spread than baseline window and functional form combined. On the non-degenerate
> cells vocabulary is **0.077**, far below family at **0.369**. In the earlier two-model
> run the clean-cell vocabulary share was 0.45 and the claim held, so this is a reversal
> driven by better data. Section 4.1 needs rewriting around functional form as the
> dominant axis.

---

## 4. Injection bias curves — Section 4.2, Figure 2

Mean estimated prevalence across the three models, by true prevalence.

| intensity | family | 0.0143 | 0.0500 | 0.1000 | 0.2500 | 0.5000 |
|---|---|---|---|---|---|---|
| light | focal | 0.0547 | 0.0608 | 0.0711 | 0.0950 | 0.1453 |
| light | distmle | 0.0008 | 0.0075 | 0.0167 | 0.0458 | 0.1108 |
| light | excess | 0.0094 | 0.0153 | 0.0242 | 0.0596 | 0.1385 |
| rewrite | focal | 0.0573 | 0.0693 | 0.0871 | 0.1420 | 0.2303 |
| rewrite | distmle | 0.0067 | 0.0267 | 0.0592 | 0.1600 | 0.3467 |
| rewrite | excess | 0.0134 | 0.0298 | 0.0616 | 0.1628 | 0.3490 |
| generate | focal | 0.0590 | 0.0757 | 0.1025 | 0.1685 | 0.2877 |
| generate | distmle | 0.0117 | 0.0467 | 0.0958 | 0.2425 | 0.4792 |
| generate | excess | 0.0152 | 0.0387 | 0.0745 | 0.2017 | 0.4181 |

**Recovery ratios** (estimated / true, averaged over grid points with true prevalence ≥ 10%):

| intensity | focal | distmle | excess |
|---|---|---|---|
| light | 0.461 | 0.191 | 0.252 |
| rewrite | 0.633 | 0.642 | 0.655 |
| generate | 0.758 | 0.962 | 0.796 |

`light_recovery_share` = **0.301** (mean across families).
Line 104 `\TK{share}`: best family **0.46** (focal), worst **0.19** (distmle).
Abstract `\TK{recovery rate}`: **~30%** of true prevalence for light copyediting.

Per-model light recovery (focal): Mistral 0.601, Qwen 0.397, Phi 0.383 — the
under-recovery is consistent across providers, not an artifact of one model.

> **Direction of bias depends on prevalence range.** focal never reports below
> **5.38%** anywhere in the 135-row grid, in any intensity: that is the
> share of held-out human abstracts containing at least one builtin marker. focal
> therefore reads *above* the truth at low prevalence and *below* it at high, crossing
> the diagonal near pi = 0.064 (light). The calibrated families start near zero and track
> prevalence more steeply. Any Section 4.2 sentence generalizing a direction of bias for
> focal must name the prevalence range.

At the lowest grid point (true 1.43%), full generation: focal reads 5.90% (**4.1×**),
excess 1.52% (1.07×), distmle 1.17% (0.82×). Abstract `\TK{factor}` and line 100:
**4.1×** — and note it is specifically *focal* that over-attributes. Line 104 currently
attributes this to the excess estimator, which these data contradict.

> **x-axis caveat.** The labeled pi = 0.01 grid point is really **pi = 0.0143**:
> `inject.py` caps the human side at the held-out pool size (34,395 docs), so 500 edits
> cannot be diluted below ~1.4%. `bias_curves.csv` carries both `labeled_pi` and the
> realized `true_pi`; Figure 2 plots the latter.

---

## 5. Zero-prevalence placebo — Section 4.2

All three families on guaranteed-human pre-2020 text, baseline held below each target year.

| year | focal | distmle | excess |
|---|---|---|---|
| 2016 | 5.78% | 0.75% | 1.46% |
| 2017 | 6.42% | 1.00% | 1.84% |
| 2018 | 6.68% | 0.00% | 1.20% |
| 2019 | 7.15% | 0.50% | 1.24% |

Line 104's three `\TK{x}\%` values, reading 2019: focal **7.15%**, distmle **0.50%**,
excess **1.24%**. focal's false-positive floor is 6–7% and rising monotonically on text
no LLM touched; the two calibrated families sit near zero. This is the cleanest
quantitative result in the run and it directly supports the identification argument.

---

## 6. Marker-vocabulary drift — Section 4.3, Figure 3

`drift_receding_k` = **12**, `drift_total_m` = **34**.
Lines 63 and 109: **12 of 34** markers recede
(peak before 2025, 2025 value below 70% of peak).

**Receding (12):** adeptly, boasts, delve, delved, delves, delving, groundbreaking, intricacies, intricate, noteworthy, realm, seamlessly

**Not receding (22):** commendable, crucial, crucially, elucidate, elucidates, fostering, garnered, landscape, leverage, leveraging, meticulous, meticulously, multifaceted, notably, pivotal, showcases, showcasing, surpassing, tapestry, underscore, underscores, underscoring

The delve family receding as a block is the cleanest instance of the signature
instability Section 4.3 argues for.

---

## 7. TK markers this run cannot fill

| marker | line | why |
|---|---|---|
| `\TK{pp}` divergence, `\TK{tolerance}` | 109 | Simulated constant-prevalence trajectories behind Figure 3 are not implemented in `analyze.py`. |
| `\TK{low}` / `\TK{high}` bands | 120 | No band-construction stage exists. The bias curves now supply the correction factors it would need. |
| `\TK{check}` | 128 | No retroactive-editing verification is implemented. |
| `\TK{repository URL}`, `\TK{ref}`, bibliography | various | Editorial. |

---

## 8. Corrections applied to `analyze.py`

The first run of this pipeline produced unusable injection outputs. Four defects were
found and fixed; results above are post-fix.

1. `bias()` overwrote every mixture document's year to 2024 and then called the
   estimators with `baseline=(2015,2019)`, so the human profile was fit on **zero**
   documents and all 30 distmle rows pinned at `est_pi = 1.0`. Fixed by appending a
   scaffold of held-out pre-2020 human documents at their real years.
2. `bias()` looped over `("focal","distmle")` only, so the excess family never entered
   Figure 2 despite the caption promising three lines.
3. `placebo()` looped over `("focal",)` only, so Section 4.2's three per-family values
   could not be filled.
4. Ablation attribution was inverted by three saturated focal+kobak cells; these are now
   flagged in a `degenerate` column and the decomposition is reported both ways.

A corpus census was added (`corpus_n` and friends) for the paper's `\TK{N}` markers.

---

## 9. Environment notes for reproduction

- The sandbox sets `PYTHONSAFEPATH=1`, which strips a script's own directory from
  `sys.path`, so `analyze.py` cannot import its sibling `estimators.py`. Worked around
  with a `.pth` file in the environment's site-packages — **outside the repo**, so it is
  lost if the environment is rebuilt.
- Kaggle's T4 image ships a `bitsandbytes` too old for 4-bit quantization; the kernel
  now installs `bitsandbytes>=0.46.1` before importing torch/transformers.
- Pushing a kernel while its dataset version is still being created silently drops the
  attachment; `kaggle_roundtrip.py` now waits for `dataset status: ready` first.
- Kaggle reports the previous kernel version's terminal status for several minutes after
  a push; the post-push settle was raised from 60 s to 600 s.
- The 12-hour session cap truncates a full three-model run. The kernel is resumable:
  re-uploading partial `edits.jsonl` with the dataset lets it skip completed jobs.
