# CLEAR-IDS: Potential Intrusion and Anomaly Detection

**A Two-Stage Hybrid Framework with Contamination-Aware Online Conformal Thresholds**

B.Sc. thesis (Final Year Design Project), Department of CSE, Daffodil International University — defended December 2026

**Authors:** Md. Jihadul Islam · Alvhi Hasan
**Supervisor:** Abdullah Al-Amin, Lecturer, Dept. of CSE, DIU · **Co-supervisor:** Md. Ashraful Islam Talukder, Lecturer, Dept. of CSE, DIU

A network intrusion detector has to find attacks it was trained on **and** attacks it has never seen, while keeping false alarms within what a security team can handle. After deployment, traffic changes, so its thresholds must be refreshed from recent traffic, which is unlabeled and may already contain attacks. CLEAR-IDS is designed for exactly that situation.

![CLEAR-IDS pipeline](figures/CLEAR-IDS_pipeline.png)

## How it works

1. **Stage 1, known attacks:** a LightGBM multiclass classifier trained on benign traffic and every known attack family.
2. **Stage 2, unfamiliar behavior:** an Isolation Forest scores the behavior of each **source host over five-minute buckets**, exposing scans and floods whose single flows look normal.
3. **One false-alarm budget:** both thresholds are set by **split-conformal calibration**, so the two stages together spend a single benign false-positive budget α (1% in all experiments).
4. **Contamination-aware refresh:** thresholds are refreshed window by window only after a **time-limited analyst review** (30 minutes per window) of evidence groups ranked by their influence on the thresholds. Confirmed attacks are removed, a bounded correction covers unreviewed ones, and a surge check guards against attack bursts.

The work runs in three phases: **A** offline build (train and calibrate), **B** online detection on replayed traffic, and **C** threshold recalibration after each window.

## Results

Time-ordered splits of CIC-IDS2017, UNSW-NB15 and CSE-CIC-IDS2018, α = 1%, three seeds.

| | CIC-IDS2017 | UNSW-NB15 | CSE-CIC-IDS2018 |
|---|---|---|---|
| Macro recall, initial thresholds | **100.0%** | **99.98%** | 57.5% |
| F1 score, initial thresholds | **99.4%** | **98.9%** | 40.4% |
| Macro recall after **naive** threshold refresh | 71.9% | 16.8% | 36.5% |
| Macro recall after **CLEAR-IDS** refresh (30 analyst min/window) | **99.4%** | **100.0%** | **53.7%** |

- The test attacks of CIC-IDS2017 and CSE-CIC-IDS2018 all belonged to families **absent from training**.
- The host-level stage detected every held-out port scan and flood at a 1% benign false-positive rate, and **95.7% of held-out NMAP scans, where a flow-level stage found 2.4%**.
- On CSE-CIC-IDS2018 the host-level stage lifted macro recall from 16.1% (supervised stage alone) to 57.5%.
- On CIC-IDS2017, CLEAR-IDS refreshing **halved the false-positive rate** of the fixed thresholds (1.41% against 2.81%).

![Macro recall](figures/macro_recall_pct.png)

**Limitations:** refreshing did not raise recall above the fixed thresholds, botnet traffic remained hard to detect, and wrong analyst verdicts on large evidence groups are the main weakness.

## Repository layout

```
src/
  phase_a.py    Phase A: data loading, time-ordered splits, LightGBM + Isolation Forest, conformal calibration
  phase_bc.py   Phases B and C: window replay, analyst-review simulation, contamination-aware refresh
notebooks/
  01_CLEAR_IDS_Three_Dataset_Comparison.ipynb        final comparison across all three datasets
  02_CLEAR_IDS_Full_Experiments_CIC2017_UNSW.ipynb    full experiments and ablations on CIC-IDS2017 and UNSW-NB15
  03_CLEAR_IDS_IDS2018_Standalone.ipynb              CSE-CIC-IDS2018 under the same protocol
  03b_..._executed.ipynb                             the same IDS2018 notebook with its saved outputs
  04_CLEAR_IDS_Library_Runner.ipynb                  writes src/ as a library on Kaggle and runs it
  development/                                       earlier versions (Phase A v1/v2, Phase B+C, merged notebooks)
results/      mean ± SD and per-seed comparison tables, per-family recall, split audits, family counts
figures/      pipeline diagram, macro recall, raw and clean FPR, confusion matrices
```

## How to run

The notebooks run on a free **Kaggle CPU** session (about 30 GB RAM).

1. Attach the corrected CIC data ([improved CIC-IDS2017 and CSE-CIC-IDS2018](https://www.kaggle.com/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018)) and the original `UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` files.
2. Upload `notebooks/01_CLEAR_IDS_Three_Dataset_Comparison.ipynb` and choose **Run All**. The first cells let you pick a subset of datasets or a one-seed smoke run.

Main libraries: Python, pandas, NumPy, LightGBM, scikit-learn, Matplotlib.

Datasets are public and are not included in this repository.
