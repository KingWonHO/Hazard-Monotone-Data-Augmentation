# Hazard-Monotone Data Augmentation

Code for *Hazard-Monotone Data Augmentation for Early Warning of Thermal Runaway in Lithium-Ion Batteries*.

Hazard-monotone augmentation (HMA) makes additional training data for a thermal-runaway warning model from
measured surface-temperature records. Its cell transformation has two stages. The temperature shift moves
runaway records down and hot non-runaway records up in temperature. The rate transfer then changes the time
that a runaway record spends per degree, following the heating-rate shape of another training cell, within
bounds that keep the hazard-monotone condition: the hazard index of a transformed runaway record never falls
below that of its original. The onset moves to the new time axis and the target of every window is
recomputed. T-SMOTE oversampling adds positive windows as the last step.

This repository holds the proposed method only: the augmentation, the gradient-boosted tree that is trained
on it, and the evaluation.

## Data corpus

The records come from the harmonized thermal-runaway corpus on Zenodo, version 1.1.0
([10.5281/zenodo.23181869](https://doi.org/10.5281/zenodo.23181869), CC BY 4.0). This work uses six of its public
source datasets: accelerating rate calorimetry (ARC), oven heating, overcharge, heating pads, heating of
fresh and aged specimens, and mechanical indentation. The
code that prepares the corpus is at [KingWonHO/tr-corpus](https://github.com/KingWonHO/tr-corpus).

Download `windows.zip` from the Zenodo record and unpack it so that
`data/tr-corpus/windows/W60_native/train.npz` exists (see `data/README.md`). This repository holds no data.

The cohort is fixed in `configs/records.csv`: 324 records with their outcome, trigger time, onset time and
role.

| Domain | Records | Runaway | Non-runaway | Development / held-out |
|---|---|---|---|---|
| ARC | 48 | 35 | 13 | 38 / 10 |
| Other sources | 276 | 101 | 175 | 248 / 28 |

## Setup

```bash
uv sync        # Python 3.11, NumPy 2.3, pandas 2.3, scikit-learn 1.8, XGBoost 3.2, PyYAML 6.0, pinned in uv.lock
```

No GPU is needed.

## Experimental settings

Every step runs through `main.py` and reads its hyperparameters from `configs/hma.yaml`.

```bash
uv run python main.py --exp preprocess      # corpus to 1 Hz records and decision windows
uv run python main.py --exp augment         # transformed records and their checks (--save writes the data)
uv run python main.py --exp train           # warning model without and with HMA, for every seed, fold and domain
uv run python main.py --exp evaluate        # detection rates and the paired difference
```

`--config`, `--data` and `--results` choose another yaml file, corpus folder or output root. `augment` and
`train` take `--seeds 20,21` and `--folds 0` to run part of the splits. Outputs go to `results/<step>`.

The yaml file also decides which classes are built. `domains.<name>.stages` lists the stages of the cell
transformation by name, `oversampler` names the generator of positive windows and `model.name` names the
warning model. A class registered under a new name can be used by naming it there.

| Setting | Value in the article | Key in `configs/hma.yaml` |
|---|---|---|
| Input | highest surface temperature, 60 s and 300 s windows, one decision every 10 s | `data`, `windows` |
| Positive window | after the trigger and within 300 s of onset | `windows.positive_lead_s` |
| Domains | ARC and the other sources, trained and evaluated separately | `domains` |
| Splits | 10 seeds, 4 folds over cell designs for ARC and over experimental units elsewhere | `split` |
| Transformed records | 4 for each runaway or hot non-runaway training record | `augmentation.per_record` |
| Temperature shift | 5 to 25 °C, none up to 60 °C and full from 140 °C | `augmentation.temperature_shift` |
| Rate transfer, ARC only | strength 0.5 to 1.5, donor among the 5 cells nearest in maximum temperature, speed-up at most 2, hazard-monotone condition from 80 °C | `augmentation.rate_transfer` |
| T-SMOTE, ARC only | 4,000 generated windows per split, share 0.5 of the augmented positive windows | `augmentation.tsmote` |
| Amount of augmentation | one augmented window per measured window, in each of four strata of 16 windows per step | `augmentation.ratio`, `training.per_stratum` |
| Training steps | 200 on measured windows, then 2,000 | `training` |
| Warning model | XGBoost on 30 summary features, 300 trees, depth 6, learning rate 0.05 | `model` |
| Detection rate | alarm at least 300 s or 120 s before onset and none before the trigger, averaged over false-alarm caps of 5, 10, 15 and 20% of hot non-runaway records | `evaluation` |
| Uncertainty | 2,000 paired bootstrap draws over experimental units and seeds | `evaluation.bootstrap` |

## Results

Detection rate in %, mean of the 300 s and 120 s leads, from `results/evaluate` of this code. The overall
value is the mean of the two domains.

| Training data | ARC | Other sources | Overall |
|---|---|---|---|
| Measured records only | 61.5 | 82.4 | 71.9 |
| HMA | **76.6** | **84.1** | **80.3** |
| Difference, 95% interval | +15.1 [5.6, 22.7] | +1.7 [-1.1, 5.9] | +8.4 [3.4, 12.5] |

| Lead | ARC, measured | ARC, HMA | Other sources, measured | Other sources, HMA |
|---|---|---|---|---|
| 300 s | 46.3 | 72.8 | 95.0 | 97.7 |
| 120 s | 76.7 | 80.4 | 69.7 | 70.4 |

The article reports 61.4, 82.3 and 71.8 for measured records and 76.9, 83.5 and 80.2 for HMA. Its fits
computed the window features on a GPU, and this code computes them with NumPy. The two agree up to rounding
of the features, at most 1.5e-4, which moves some tree splits. In the two splits compared in detail, the
training records, transformed records, generated windows and training targets are identical, and `evaluate`
returns the values of the article when it reads the scores stored for the article.

Checks of the ARC training transformations, from `results/augment/summary.json`. They equal the values of
the article.

| Check | Value |
|---|---|
| Transformed runaway records across the 40 splits | 3,240 |
| Temperature coordinates checked | 400,440 |
| Coordinates violating the hazard-monotone condition | 0 |
| Lowest activation energy applied to a rate transfer, kJ/mol | 84.45 |
| Hot non-runaway records meeting the onset rule after the largest shift | 0 / 13 |

Fits are deterministic: fixed seeds and single-thread trees. A repeated run returned the same scores. One
fit takes 4 to 8 s on one core of an Intel Xeon W-3225, and the 160 fits of the table about 20 minutes of
CPU time.

## Licence

MIT (`LICENSE`). The corpus on Zenodo is CC BY 4.0; the original source datasets keep their own licences.
