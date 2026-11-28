# Group 1: For Real? Identifying markers of sarcasm through explainable machine learning

Building models for sarcasm detection on Reddit comments

**Start with [`docs/SUMMARY.md`](docs/SUMMARY.md)** for a summary on the whole project.

---

## Repository layout

```
pipeline/       data download script (00) and preprocessing notebooks (pipeline/notebooks/ 01-05)
modelling/      team baselines: NB/LR, SVM/SGD, GBDT, trees, EBM, ensembles
experiments/    training code for feature engineering, EBM, from-scratch NNs, ensembles, ablations
notebooks/      step-by-step notebooks 01-10 (read these)
docs/           SUMMARY.md, step write-ups (docs/steps/), data docs
figures/        figures produced by the notebooks
results/        small machine-readable result files
data/           manifest, catalogue, CSV previews (bulk data is git-ignored)
```

| Step | Notebook | Write-up |
|---|---|---|
| 1 Data, cleaning, splits, EDA | `notebooks/01_data_and_eda.ipynb` | `docs/steps/01_data_and_eda.md` |
| 2 Team baselines | `notebooks/02_baseline_models.ipynb` | `docs/steps/02_baseline_models.md` |
| 3 Feature engineering | `notebooks/03_feature_engineering.ipynb` | `docs/steps/03_feature_engineering.md` |
| 4 Interpretable EBM | `notebooks/04_interpretable_ebm.ipynb` | `docs/steps/04_interpretable_ebm.md` |
| 5 From-scratch neural networks | `notebooks/05_scratch_neural_networks.ipynb` | `docs/steps/05_scratch_neural_networks.md` |
| 6 Pretrained reference (not submitted) | `notebooks/06_pretrained_reference.ipynb` | `docs/steps/06_pretrained_reference.md` |
| 7 Ensembles | `notebooks/07_ensembles.ipynb` | `docs/steps/07_ensembles.md` |
| 8 Model comparison | `notebooks/08_model_comparison.ipynb` | `docs/steps/08_model_comparison.md` |
| 9 Ablations | `notebooks/09_ablations.ipynb` | `docs/steps/09_ablations.md` |
| 10 Final checks | `notebooks/10_final_checks.ipynb` | `docs/steps/10_final_checks.md` |

---

## How to run

1. Install requirements 

```bash
pip install -r requirements.txt
```

2. Download data files  into local repository (saved in data/raw/primary)

```bash 
python pipeline/00_download_datasets.py    # ~278 MB, no Kaggle token needed
```

3. Run these notebooks in pipeline/notebooks in order.

- `01_clean_primary_combined.ipynb`  - cleaned main reddit sarcasm data , saved clean data in data/processed
- `02_clean_supplementary_pipeline.ipynb` - cleaned supplementary data, saved cleaned data in data/processed
- `03_eda.ipynb` - exploratory analysis of data with figures 
- `04_build_splits.ipynb` - split data into test train validation, saved split data in data/splits
- `05_verify_splits.ipynb` - verify if split data is usable for modelling 

Then follow the step-by-step notebooks in `notebooks/` (table above). They recompute every number from saved predictions; the training code for steps 3–9 is in `experiments/` (see `experiments/README.md`). The team baseline
notebooks are in `modelling/`.

---

## The data

| Split set | train | val | test | Role |
|---|---:|---:|---:|---|
| **`sarc_random`** | 639,638 | 137,066 | 137,065 | Default: base models and tuning |
| `sarc_temporal` | 484,447 | 182,441 | 242,091 | Stress test: across time |
| `sarc_subreddit` | 639,838 | 135,123 | 135,534 | Stress test: across communities |
| `news_headlines` | 19,862 | 4,256 | 4,257 | Cross-domain |
| `tweeteval_irony` | 2,853 | 950 | 780 | Cross-platform test set |
| `figlang_reddit` | 3,729 | 659 | 1,756 | Multi-turn context ablation |
| `figlang_twitter` | 4,028 | 711 | 1,715 | Multi-turn context ablation |

The primary corpus is SARC (Khodak et al., 2018), cleaned from 1,010,826 to
913,769 rows. Details: [`docs/datasets.md`](docs/datasets.md),
[`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/split_card.md`](docs/split_card.md).

---

## Main findings

- The bottleneck is the representation, not the classifier. LightGBM and logistic
  regression baselines are within 0.005 AUC.
- Context helps only with models that compare reply and parent: +0.003 for
  hand-made contrast features, +0.006 for a from-scratch ESIM, +0.012 for RoBERTa.
- Stacking gains come from members that err differently, not from the combiner.
- Results hold on unseen communities and unseen authors. About 0.01 AUC depends on
  how Reddit replies end.
- The distinctive vocabulary is mock-agreement language (*yeah, obviously,
  totally, clearly, sure, wow*). Exclamation marks (2.81x) and interjections (1.97x)
  carry signal; ALL-CAPS and ellipses do not.
- Cross-platform transfer is weak: news headlines are near 0.5 AUC for every model.

---

## Headline results

All numbers are ROC-AUC on the `sarc_random` test split.

| Model | AUC |
|---|---:|
| LightGBM baseline | 0.8074 |
| Interpretable EBM (fully additive) | 0.8229 |
| Best compliant single model (LightGBM + char n-gram LR score + cues + contrast) | 0.8296 |
| **Compliant stacking of 24 models (our final model)** | **0.8420** |
| RoBERTa, reply + parent (pretrained, reference only, not submitted) | 0.8809 |

The full leaderboard is in `results/ensemble/leaderboard_all_models.csv`.

## References

- Khodak, Saunshi & Vodrahalli (2018). *A Large Self-Annotated Corpus for Sarcasm.* LREC.
- Misra & Arora (2023). *Sarcasm Detection using News Headline Dataset.* AI Open.
- Hutto & Gilbert (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.* ICWSM.
- Mohammad & Turney (2013). *Crowdsourcing a Word–Emotion Association Lexicon.* Computational Intelligence.
- Van Hee, Lefever & Hoste (2018). *SemEval-2018 Task 3: Irony Detection in English Tweets.*
- Ghosh, Vajpayee & Muresan (2020). *A Report on the 2020 Sarcasm Detection Shared Task.* FigLang @ ACL.
- Monroe, Colaresi & Quinn (2008). *Fightin' Words.* Political Analysis.
