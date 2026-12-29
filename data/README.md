# Data

Nothing in this folder is tracked by git. Download the corpus and place it as below.

```
data/
└── tr-corpus/                  # harmonized corpus, Zenodo 10.5281/zenodo.23181869 (CC BY 4.0)
    └── windows/W60_native/     # causal 60 s windows: train.npz, val.npz, test.npz, test_zeroshot.npz
```

Only `windows.zip` of the Zenodo record is needed. Unpack it so that
`data/tr-corpus/windows/W60_native/train.npz` exists. Another location can be passed with `--data`.

The four files hold 60 s windows at 1 Hz with a 10 s stride for every record of the corpus. The code reads the
channel `T_surface_max` (highest surface temperature of the cell), its valid flag and the age of its last
observation, and joins the windows of a record into one 1 Hz trace.

## Cohort

The records, their outcome and their role are fixed in `configs/`:

| File | Content |
|---|---|
| `configs/records.csv` | 324 records: source dataset, group (cell design for ARC, experimental unit elsewhere), unit, outcome label, trigger and onset times, end of the record, eligibility at the 300 s and 120 s leads, role (`development` or `held_out`) |
| `configs/folds.csv` | fold of every group in five assignments; seed `s` uses assignment `s mod 5` |

## Preprocessing

```bash
uv run python main.py --exp preprocess
```

writes `results/preprocess/records.csv` (the cohort with the hot non-runaway flag) and
`results/preprocess/traces.npz` (1 Hz traces and decision windows), which every later step reads.
