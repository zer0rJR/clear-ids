"""
CLEAR-IDS  -  Phase A: offline build (steps A1-A7)
====================================================

A1  Load flows, sort by time, split chronologically: Train | C1 | C2 | Val | Test
A2  Leakage-safe preprocessing (everything fitted on Train only)
A3  Stage 1: supervised multiclass model  ->  s1(x) = 1 - P(benign | x)
A4  Stage 2: benign-trained anomaly model ->  s2(x) = how unusual x is
A5  Gate: split the false-positive budget alpha into alpha1 + alpha2 (alpha2 may be 0)
A6  Conformal thresholds: t1 on C1, t2 on the C2 flows that pass stage 1
A7  Group key for evidence groups + a purity check on validation

Usage:
    python phase_a.py --dataset cic2017 --out runs/cic2017 --alpha 0.01

The Test slice is never scored here. Phase B and C use it later.
"""
import argparse, gc, glob, json, math, os, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=UserWarning)
BENIGN = "BENIGN"

# Column names differ between datasets and versions; everything is mapped to one standard set.
ALIASES = {
    "flow id": "flow_id", "id": "row_id",
    "src ip": "src_ip", "source ip": "src_ip", "srcip": "src_ip",
    "dst ip": "dst_ip", "destination ip": "dst_ip", "dstip": "dst_ip",
    "src port": "src_port", "source port": "src_port", "sport": "src_port",
    "dst port": "dst_port", "destination port": "dst_port", "dsport": "dst_port",
    "protocol": "protocol", "proto": "protocol", "timestamp": "timestamp", "label": "label",
    "attempted category": "attempted_category",
}
ID_COLS = {"flow_id", "row_id", "src_ip", "dst_ip", "src_port", "timestamp", "label",
           "family", "is_attempt", "attempted_category", "stime", "ltime", "attack_cat", "binary_label"}

# UNSW-NB15_1..4.csv have no header row; these are the 49 names from UNSW-NB15_features.csv.
UNSW_COLS = ["srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl",
             "sloss", "dloss", "service", "Sload", "Dload", "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb",
             "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "Sjit", "Djit", "Stime", "Ltime", "Sintpkt",
             "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
             "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
             "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "binary_label"]

# Where each dataset lives (Kaggle input or a local folder) and how much benign traffic to keep.
DATASETS = {
    "cic2017": {"globs": ["/kaggle/input/**/CICIDS2017_improved/*.csv", "data/cic2017/*.csv"], "benign_frac": 1.0},
    "cic2018": {"globs": ["/kaggle/input/**/CSECICIDS2018_improved/*.csv", "data/cic2018/*.csv"], "benign_frac": 1.0,
                "sample_frac": 0.1},
    "unsw":    {"globs": ["/kaggle/input/**/UNSW-NB15_[1-4].csv", "/kaggle/input/**/UNSW-NB15_[1-4]*.csv",
                          "data/unsw/UNSW-NB15_[1-4].csv"], "benign_frac": 1.0},
}


def find_files(dataset, override=None):
    pats = [override] if override else DATASETS[dataset]["globs"]
    for p in pats:
        files = sorted(set(glob.glob(p, recursive=True)))
        if files:
            return files
    raise SystemExit(f"No files for '{dataset}'. Tried: {pats}. Add the dataset as input or pass --data.")


def _read_one(path, dataset):
    """Read one CSV in chunks, standardise columns, keep only the needed rows."""
    if dataset == "unsw":
        first = open(path, encoding="latin-1").readline().lower()
        kw = {} if first.startswith("srcip") else {"header": None, "names": UNSW_COLS}
    else:
        kw = {}
    for ch in pd.read_csv(path, low_memory=False, encoding="latin-1", chunksize=500_000, **kw):
        ch.columns = [c.strip() for c in ch.columns]
        if dataset == "unsw":
            ch = ch.rename(columns={c: c.lower() for c in ch.columns})
            ch["timestamp"] = pd.to_datetime(pd.to_numeric(ch["stime"], errors="coerce"), unit="s")
            cat = ch["attack_cat"].astype(str).str.strip()
            cat = cat.where(~cat.isin(["", "nan", "None"]), "BENIGN").replace({"Backdoors": "Backdoor"})
            ch["label"] = np.where(pd.to_numeric(ch["binary_label"], errors="coerce") == 0, "BENIGN", cat)
        ch.columns = [ALIASES.get(c.strip().lower(), c.strip()) for c in ch.columns]
        yield ch


def load_flows(dataset="cic2017", files=None, time_format=None, attempted="attack",
               benign_frac=None, max_rows=None, seed=0, sample_frac=None):
    """A1: load every file of a dataset, map labels to families, sort by time.
    sample_frac < 1 keeps that share of ALL rows (benign and attack alike, so the attack share of every
    time window stays real; used for the very large CSE-CIC-IDS2018).
    benign_frac < 1 keeps that share of benign rows only (all attack rows kept)."""
    files = files or find_files(dataset)
    bf = DATASETS.get(dataset, {}).get("benign_frac", 1.0) if benign_frac is None else benign_frac
    sf = DATASETS.get(dataset, {}).get("sample_frac", 1.0) if sample_frac is None else sample_frac
    rng = np.random.default_rng(seed)
    parts = []
    for f in files:
        n_in = 0
        for ch in _read_one(f, dataset):
            n_in += len(ch)
            if "timestamp" not in ch.columns or "label" not in ch.columns:
                raise SystemExit(f"{os.path.basename(f)}: need 'timestamp' and 'label'. Columns: {list(ch.columns)[:12]}")
            lab = ch["label"].astype(str).str.strip()
            lab = lab.where(~lab.str.lower().isin(["benign", "normal"]), BENIGN)
            ch["is_attempt"] = lab.str.contains("attempted", case=False)
            ch["family"] = lab.str.replace(r"\s*-\s*attempted\s*$", "", regex=True, case=False).str.strip()
            if sf < 1:
                ch = ch[rng.random(len(ch)) < sf]
            if bf < 1:
                keep = (ch["family"] != BENIGN).to_numpy() | (rng.random(len(ch)) < bf)
                ch = ch[keep]
            ch = _shrink(ch.drop(columns=["label"]))     # own copy (no SettingWithCopyWarning), float32: ~half the RAM
            if dataset != "unsw":
                ts = ch["timestamp"].astype(str)
                dayfirst = time_format is None and ts.str.contains("/", regex=False).any()
                ch["timestamp"] = pd.to_datetime(ts, format=time_format, errors="coerce", dayfirst=dayfirst)
            parts.append(ch)
        print(f"  loaded {os.path.basename(f)}: {n_in:,} rows" + (f" (kept {sf:.0%})" if sf < 1 else ""))
    df = pd.concat(parts, ignore_index=True); del parts; gc.collect()
    bad = df["timestamp"].isna().sum()
    if bad:
        print(f"  dropped {bad:,} rows with unreadable timestamps")
        df = df[df["timestamp"].notna()]
    if attempted == "benign":
        df.loc[df["is_attempt"], "family"] = BENIGN
    elif attempted == "drop":
        df = df[~df["is_attempt"]]
    if max_rows and len(df) > max_rows:   # keep every attack row, subsample benign
        att = df[df["family"] != BENIGN]
        ben = df[df["family"] == BENIGN].sample(max(max_rows - len(att), 1), random_state=seed)
        df = pd.concat([att, ben])
    print(f"  total {len(df):,} rows; families: {df['family'].nunique()}; {df.memory_usage(deep=True).sum() / 2**30:.1f} GB in RAM")
    order = np.argsort(df["timestamp"].to_numpy(), kind="mergesort")
    df = df.take(order); df.reset_index(drop=True, inplace=True); gc.collect()
    return df


def _shrink(ch):
    """float64 -> float32 and int64 -> int32 where the values fit; IDs and timestamps stay as they are."""
    ch = ch.copy()
    for c in ch.columns:
        if c in ID_COLS or c in ("timestamp", "family", "is_attempt"):
            continue
        k = ch[c].dtype.kind
        if k == "f":
            ch[c] = ch[c].astype(np.float32)
        elif k in "iu" and len(ch) and ch[c].min() >= -2**31 and ch[c].max() < 2**31:
            ch[c] = ch[c].astype(np.int32)
    return ch


def attack_pair_benign(part):
    """BENIGN rows between two hosts that also form a labelled attack pair (either direction) in the SAME slice,
    e.g. a victim's DNS replies to the attacker. Used only to clean Train / C1 / C2 (labelled data);
    Test is never cleaned (it is only reported separately as 'FPR clean')."""
    fam = part["family"].to_numpy(); att = fam != BENIGN
    if not att.any() or "src_ip" not in part:
        return np.zeros(len(part), bool)
    src, dst = part["src_ip"].astype(str).to_numpy(), part["dst_ip"].astype(str).to_numpy()
    pairs = set(zip(src[att], dst[att])) | set(zip(dst[att], src[att]))
    return (~att) & np.fromiter(((a, b) in pairs for a, b in zip(src, dst)), bool, len(part))


def _clean_train(out):
    m = attack_pair_benign(out["train"])
    if m.any():
        out["train"] = out["train"][~m]
        print(f"  train: removed {int(m.sum()):,} BENIGN rows on attack host pairs (Train-only cleaning)")
    return out


def chrono_split(df, fracs):
    """Split by time order. fracs = (train, c1, c2, val, test), must sum to 1."""
    assert abs(sum(fracs) - 1) < 1e-9
    n, edges, out = len(df), np.cumsum([0] + list(fracs)), {}
    for name, a, b in zip(["train", "c1", "c2", "val", "test"], edges[:-1], edges[1:]):
        out[name] = df.iloc[int(a * n): int(b * n)]
    # Calibration sets must be benign only (Phase A assumes labelled past data).
    for c in ("c1", "c2"):
        dropped = (out[c]["family"] != BENIGN).sum()
        npair = attack_pair_benign(out[c])
        out[c] = out[c][(out[c]["family"] == BENIGN) & ~npair]
        if npair.any():
            print(f"  {c}: removed {int(npair.sum()):,} BENIGN rows on attack host pairs (replies / mislabels)")
        if dropped:
            print(f"  {c}: removed {dropped:,} attack rows (calibration must be benign)")
    return _clean_train(out)


def anchored_split(df, train_end="auto", test_families=("Portscan", "DDoS"), cal_frac=0.25):
    """Time split that keeps attack days together (recommended for CICIDS2017).
    Train      = everything before train_end ("auto" = midnight before the last day).
    Test       = from the first flow of any test family onward.
    C1, C2     = the first cal_frac and next cal_frac of the rows between them (benign only).
    Val        = the remaining rows before Test."""
    ts = df["timestamp"]
    t_end = ts.max().normalize() if train_end == "auto" else pd.Timestamp(train_end)
    rest = df[ts >= t_end]
    tf = rest["family"].isin(list(test_families))
    if not tf.any():
        raise SystemExit(f"No flows of {test_families} after {t_end}. Change TEST_FAMILIES or TRAIN_END.")
    t_test = rest.loc[tf, "timestamp"].min()
    mid = rest[rest["timestamp"] < t_test]
    n1, n2 = int(cal_frac * len(mid)), int(2 * cal_frac * len(mid))
    out = {"train": df[ts < t_end], "c1": mid.iloc[:n1], "c2": mid.iloc[n1:n2], "val": mid.iloc[n2:],
           "test": rest[rest["timestamp"] >= t_test]}
    for c in ("c1", "c2"):
        dropped = (out[c]["family"] != BENIGN).sum()
        npair = attack_pair_benign(out[c])
        out[c] = out[c][(out[c]["family"] == BENIGN) & ~npair]
        if npair.any():
            print(f"  {c}: removed {int(npair.sum()):,} BENIGN rows on attack host pairs (replies / mislabels)")
        if dropped:
            print(f"  {c}: removed {dropped:,} attack rows (calibration must be benign)")
    print(f"  train_end = {t_end}   test starts at first {list(test_families)} flow = {t_test}")
    return _clean_train(out)


def days_split(df, train_days=5, cal_frac=0.05):
    """Split for multi-day data (CSE-CIC-IDS2018): Train = the first train_days calendar days that have data;
    then C1 = next cal_frac of the remaining rows, C2 = the next cal_frac (benign only), Test = all the rest.
    No Val slice: the experiments use a fixed stage-2 share."""
    days = sorted(df["timestamp"].dt.normalize().unique())
    if len(days) <= train_days:
        raise SystemExit(f"Only {len(days)} days of data; lower train_days.")
    t_end = pd.Timestamp(days[train_days])
    rest = df[df["timestamp"] >= t_end]
    n1, n2 = int(cal_frac * len(rest)), int(2 * cal_frac * len(rest))
    out = {"train": df[df["timestamp"] < t_end], "c1": rest.iloc[:n1], "c2": rest.iloc[n1:n2],
           "val": rest.iloc[:0], "test": rest.iloc[n2:]}
    for c in ("c1", "c2"):
        dropped = (out[c]["family"] != BENIGN).sum()
        npair = attack_pair_benign(out[c])
        out[c] = out[c][(out[c]["family"] == BENIGN) & ~npair]
        if npair.any():
            print(f"  {c}: removed {int(npair.sum()):,} BENIGN rows on attack host pairs (replies / mislabels)")
        if dropped:
            print(f"  {c}: removed {dropped:,} attack rows (calibration must be benign)")
    print(f"  train days: {[str(d.date()) for d in days[:train_days]]}")
    print(f"  test days:  {sorted({str(d.date()) for d in out['test']['timestamp'].dt.normalize().unique()})}")
    return _clean_train(out)


def gap_split(df, cal_frac=0.05, min_gap_hours=12):
    """Split at the largest time gap (UNSW-NB15: two capture periods ~4 weeks apart).
    Train = before the gap; C1 / C2 = first cal_frac and next cal_frac after it (benign only); Test = the rest."""
    ts = df["timestamp"].to_numpy()
    gaps = np.diff(ts).astype("timedelta64[s]").astype(float)
    g = int(np.argmax(gaps))
    if gaps[g] < min_gap_hours * 3600:
        raise SystemExit(f"Largest gap is only {gaps[g] / 3600:.1f} h; use another split.")
    rest = df.iloc[g + 1:]
    n1, n2 = int(cal_frac * len(rest)), int(2 * cal_frac * len(rest))
    out = {"train": df.iloc[:g + 1], "c1": rest.iloc[:n1], "c2": rest.iloc[n1:n2], "val": rest.iloc[:0],
           "test": rest.iloc[n2:]}
    for c in ("c1", "c2"):
        dropped = (out[c]["family"] != BENIGN).sum()
        npair = attack_pair_benign(out[c])
        out[c] = out[c][(out[c]["family"] == BENIGN) & ~npair]
        if npair.any():
            print(f"  {c}: removed {int(npair.sum()):,} BENIGN rows on attack host pairs (replies / mislabels)")
        if dropped:
            print(f"  {c}: removed {dropped:,} attack rows (calibration must be benign)")
    print(f"  gap of {gaps[g] / 86400:.1f} days between {pd.Timestamp(ts[g])} and {pd.Timestamp(ts[g + 1])}")
    return _clean_train(out)


def timeline(df, freq="1h"):
    """Flows per family per hour: use it to check where attacks sit before choosing a split."""
    t = df["timestamp"].dt.floor(freq)
    tab = pd.crosstab(t, df["family"])
    return tab.loc[:, tab.sum().sort_values(ascending=False).index]


# ----------------------------------------------------------------------------- A2
class Preprocessor:
    """Fitted on Train only, then applied unchanged to every later slice."""
    def __init__(self, include_dst_port=False, log=True):
        self.include_dst_port, self.log = include_dst_port, log

    @staticmethod
    def _slog(X):
        """Signed log1p: tames heavy-tailed counts (bytes, durations) for distance-based models."""
        return np.sign(X) * np.log1p(np.abs(X))

    def fit(self, df, max_categories=1000):
        drop = set(ID_COLS) | ({"dst_port"} if not self.include_dst_port else set())
        cand = [c for c in df.columns if c not in drop]
        X = df[cand].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        keep = [c for c in cand if X[c].notna().mean() > 0.5 and X[c].nunique(dropna=True) > 1]
        # text columns (e.g. UNSW proto / state / service) -> frequency of the category in Train
        self.cat_maps = {}
        for c in cand:
            if c in keep or X[c].notna().mean() > 0.5:
                continue
            v = df[c].astype(str).str.strip()
            if 1 < v.nunique() <= max_categories:
                self.cat_maps[c] = v.value_counts(normalize=True)
        self.features = keep
        self.medians = X[keep].median()
        Xf = self._frame(df, X[keep].fillna(self.medians).clip(-1e12, 1e12))
        self.scaler = StandardScaler().fit(self._slog(Xf) if self.log else Xf)
        return self

    def _frame(self, df, Xnum):
        for c, freq in getattr(self, "cat_maps", {}).items():
            Xnum[f"freq:{c}"] = df[c].astype(str).str.strip().map(freq).fillna(0.0).to_numpy()
        return Xnum

    @property
    def n_features(self):
        return len(self.features) + len(getattr(self, "cat_maps", {}))

    def transform(self, df, scaled=False):
        X = df[self.features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X = self._frame(df, X.fillna(self.medians).clip(-1e12, 1e12))
        if not scaled:
            return X.to_numpy(np.float32)
        Z = self.scaler.transform(self._slog(X) if getattr(self, "log", False) else X)
        return np.clip(Z, -20, 20).astype(np.float32)


def drop_conflicts(X, y):
    """Train-only cleaning: rows whose exact feature vector also appears with a different label
    carry no learnable signal (label noise). Returns a keep-mask."""
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    n_lab = pd.Series(y).groupby(h).nunique()
    bad = set(n_lab.index[n_lab > 1])
    return ~np.isin(h, list(bad)) if bad else np.ones(len(y), bool)


def _smote(Xc, n_new, k, rng):
    """Plain SMOTE inside ONE class: new = x_i + u * (x_nn - x_i). Neighbours found in signed-log space."""
    from sklearn.neighbors import NearestNeighbors
    base = Xc if len(Xc) <= 50_000 else Xc[rng.choice(len(Xc), 50_000, replace=False)]
    L = np.sign(base) * np.log1p(np.abs(base))
    kk = min(k, len(base) - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(L).kneighbors(L, return_distance=False)[:, 1:]
    i = rng.integers(0, len(base), n_new)
    j = nn[i, rng.integers(0, kk, n_new)]
    u = rng.random((n_new, 1)).astype(np.float32)
    return (base[i] + u * (base[j] - base[i])).astype(Xc.dtype)


def resample_train(X, yi, benign_idx, mode="none", seed=0, cap=20_000, floor=1_000, max_factor=10, k=5):
    """Leakage-free class balancing, applied ONLY to the Stage-1 fit part of Train (after the time split and
    after the early-stopping hold-out). Benign is never touched.
      cap_floor     attack classes above `cap` are undersampled to `cap`; classes below `floor` are copied
                    (with 1% multiplicative jitter) up to min(floor, max_factor * n)
      smote_capped  attack classes below the attack median get SMOTE samples up to min(median, max_factor * n)"""
    if mode == "none":
        return X, yi
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(yi, return_counts=True)
    att = [n for c, n in zip(cls, cnt) if c != benign_idx]
    med = int(np.median(att)) if att else 0
    keep_idx, extra_X, extra_y = [], [], []
    for c, n in zip(cls, cnt):
        idx = np.where(yi == c)[0]
        if c == benign_idx:
            keep_idx.append(idx); continue
        if mode == "cap_floor":
            if n > cap:
                idx = rng.choice(idx, cap, replace=False)
            target = min(max(floor, n), max_factor * n)
            if n < target:
                pick = rng.choice(idx, target - n, replace=True)
                extra_X.append((X[pick] * (1 + rng.normal(0, 0.01, (len(pick), X.shape[1])))).astype(X.dtype))
                extra_y.append(np.full(len(pick), c))
        elif mode == "smote_capped":
            target = min(max(med, n), max_factor * n)
            if n < target and n >= 2:
                extra_X.append(_smote(X[idx], target - n, k, rng)); extra_y.append(np.full(target - n, c))
        else:
            raise ValueError(mode)
        keep_idx.append(idx)
    k_idx = np.concatenate(keep_idx)
    Xo = np.vstack([X[k_idx]] + extra_X) if extra_X else X[k_idx]
    yo = np.concatenate([yi[k_idx]] + extra_y) if extra_y else yi[k_idx]
    p = rng.permutation(len(yo))
    return Xo[p], yo[p]


# ----------------------------------------------------------------------------- A3
class Stage1:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y, balance="none"):
        """balance (applied to the fit part only -> leakage-free):
             "none"          class-balanced loss weights, no resampling   (MAIN method)
             "sqrt_w"        softer loss weights  w_c = sqrt(N / (k n_c)), no resampling
             "unweighted"    no weights, no resampling                     (shows that weighting matters)
             "cap_floor" | "smote_capped"   resampling + balanced weights"""
        self.classes_ = sorted(set(y))
        self.benign_idx = self.classes_.index(BENIGN)
        yi = np.array([self.classes_.index(v) for v in y])
        # Early stopping on a stratified 10% of Train only (Val / Test never touched).
        # A time-based cut would miss attack families that occur on one day only.
        from sklearn.model_selection import train_test_split
        counts = np.bincount(yi)
        strat = yi if counts[counts > 0].min() >= 2 else None
        fit_idx, es_idx = train_test_split(np.arange(len(X)), test_size=0.1, random_state=self.seed, stratify=strat)
        rs_mode = balance if balance in ("cap_floor", "smote_capped") else "none"
        Xf, yf = resample_train(X[fit_idx], yi[fit_idx], self.benign_idx, rs_mode, self.seed)
        cc = np.bincount(yf, minlength=len(self.classes_)).astype(float)
        cw = np.where(cc > 0, len(yf) / (np.count_nonzero(cc) * np.maximum(cc, 1)), 0.0)   # sklearn "balanced"
        if balance == "sqrt_w":
            cw = np.sqrt(cw)
        elif balance == "unweighted":
            cw = np.ones_like(cw)
        sw = cw[yf]; sw = sw / sw.mean()
        self.balance_counts = dict(zip(*[a.tolist() for a in np.unique(yf, return_counts=True)]))
        try:
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(
                n_estimators=600, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=self.seed, verbose=-1)
            cb = [lgb.early_stopping(30, verbose=False)]
            try:   # lightgbm >= 4.6 uses eval_X / eval_y
                self.model.fit(Xf, yf, sample_weight=sw, eval_X=(X[es_idx],), eval_y=(yi[es_idx],), callbacks=cb)
            except TypeError:
                self.model.fit(Xf, yf, sample_weight=sw, eval_set=[(X[es_idx], yi[es_idx])], callbacks=cb)
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier
            print("  lightgbm not installed -> using HistGradientBoostingClassifier")
            self.model = HistGradientBoostingClassifier(max_iter=300,
                                                        early_stopping=True, random_state=self.seed)
            self.model.fit(Xf, yf, sample_weight=sw)
        return self

    def proba(self, X):
        P = np.zeros((len(X), len(self.classes_)), np.float32)
        P[:, self.model.classes_] = self.model.predict_proba(X)
        return P

    def score(self, X):
        """s1(x) = 1 - P(benign | x), plus the predicted attack type."""
        P = self.proba(X)
        Pa = P.copy(); Pa[:, self.benign_idx] = -1
        return 1 - P[:, self.benign_idx], np.array(self.classes_)[Pa.argmax(1)]


# ----------------------------------------------------------------------------- A4
class Stage2:
    """Benign-only anomaly model.
    kind = 'iforest' (Isolation Forest), 'ae' (autoencoder; PyTorch + GPU if available) or 'kmeans'.
    Fitted on at most max_fit benign Train flows (random sample) to keep it fast."""
    def __init__(self, kind="iforest", k=64, seed=0, max_fit=300_000, epochs=12):
        self.kind, self.k, self.seed, self.max_fit, self.epochs = kind, k, seed, max_fit, epochs

    def fit(self, Z):
        rng = np.random.default_rng(self.seed)
        if len(Z) > self.max_fit:
            Z = Z[rng.choice(len(Z), self.max_fit, replace=False)]
        if self.kind == "kmeans":
            self.model = MiniBatchKMeans(n_clusters=self.k, random_state=self.seed, n_init=3, batch_size=8192).fit(Z)
        elif self.kind == "iforest":
            from sklearn.ensemble import IsolationForest
            self.model = IsolationForest(n_estimators=200, max_samples=4096, random_state=self.seed, n_jobs=-1).fit(Z)
        elif self.kind == "ae":
            self._fit_ae(Z)
        else:
            raise ValueError(self.kind)
        return self

    def _fit_ae(self, Z):
        try:
            import torch, torch.nn as nn
        except ImportError:
            print("  torch not found -> sklearn MLP autoencoder (slower)")
            self.backend = "sklearn"
            self.model = MLPRegressor(hidden_layer_sizes=(64, 16, 64), max_iter=40, early_stopping=True,
                                      random_state=self.seed).fit(Z, Z)
            return
        torch.manual_seed(self.seed)
        self.backend = "torch"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        d = Z.shape[1]
        net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(),
                            nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, d)).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        X = torch.tensor(Z, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), 2048):
                xb = X[perm[i:i + 2048]].to(self.device)
                xn = xb + 0.05 * torch.randn_like(xb)          # denoising
                loss = ((net(xn) - xb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        self.model = net.eval().cpu(); self.device = "cpu"
        print(f"  autoencoder trained ({self.epochs} epochs, last batch loss {loss.item():.4f})")

    def score(self, Z):
        if self.kind == "kmeans":
            return self.model.transform(Z).min(1)
        if self.kind == "iforest":
            return -self.model.score_samples(Z)
        if getattr(self, "backend", "sklearn") == "sklearn":
            return ((self.model.predict(Z) - Z) ** 2).mean(1)
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), 65536):
                xb = torch.tensor(Z[i:i + 65536])
                out.append(((self.model(xb) - xb) ** 2).mean(1).numpy())
        return np.concatenate(out)


def auroc(fam, s):
    """How well a score separates benign from attack flows (0.5 = random, 1 = perfect)."""
    from sklearn.metrics import roc_auc_score
    y = (np.asarray(fam) != BENIGN).astype(int)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


# ----------------------------------------------------------------------------- A5 / A6
def conformal_threshold(scores, a):
    """Split-conformal threshold: the k-th smallest score, k = ceil((1-a)(n+1)).
    Returns +inf when a == 0 (stage switched off) or when n is too small for that a."""
    if a <= 0:
        return float("inf")
    s = np.sort(np.asarray(scores)); n = len(s)
    k = math.ceil((1 - a) * (n + 1))
    if k > n:
        print(f"  warning: {n} calibration flows cannot certify alpha={a:g}; threshold set to +inf")
        return float("inf")
    return float(s[k - 1])


def calibrate(s1_c1, s1_c2, s2_c2, alpha, share):
    """share = fraction of alpha given to stage 2.  Total FPR = a1 + (1 - a1) * a2 = alpha."""
    a1 = alpha * (1 - share)
    a2 = 0.0 if share == 0 else (alpha - a1) / (1 - a1)
    t1 = conformal_threshold(s1_c1, a1)
    survivors = s1_c2 <= t1                       # cascade-aware: stage 2 sees only what stage 1 lets through
    t2 = conformal_threshold(s2_c2[survivors], a2)
    return dict(share=share, alpha1=a1, alpha2=a2, t1=t1, t2=t2, n_c1=len(s1_c1), n_c2_survivors=int(survivors.sum()))


def decide(s1, s2, t1, t2):
    """0 = accepted, 1 = known-attack alert (stage 1), 2 = unknown-anomaly alert (stage 2)."""
    out = np.zeros(len(s1), np.int8)
    out[s1 > t1] = 1
    out[(s1 <= t1) & (s2 > t2)] = 2
    return out


def evaluate(fam, dec, unseen, min_n=100):
    """FPR on benign flows, recall overall and per family.
    Families with fewer than min_n flows are reported but left out of macro / unseen recall
    (e.g. 6 Infiltration flows would otherwise weigh as much as 23,000 Portscan flows)."""
    ben = fam == BENIGN
    alert = dec > 0
    res = {"fpr": float(alert[ben].mean()) if ben.any() else float("nan"),
           "recall": float(alert[~ben].mean()) if (~ben).any() else float("nan")}
    fams = sorted(set(fam) - {BENIGN})
    n = {f: int((fam == f).sum()) for f in fams}
    per = {f: float(alert[fam == f].mean()) for f in fams}
    big = [f for f in fams if n[f] >= min_n]
    res["macro_recall"] = float(np.mean([per[f] for f in big])) if big else float("nan")
    un = [per[f] for f in unseen if f in per and n[f] >= min_n]
    res["unseen_recall"] = float(np.mean(un)) if un else float("nan")
    res["per_family"] = per
    res["family_counts"] = n
    res["small_families_excluded"] = [f for f in fams if n[f] < min_n]
    return res


def run_gate(s1, s2, fam_val, unseen, alpha, shares, fpr_slack=1.5, min_n=100):
    """A5: try every stage-2 share; keep the best Val unseen recall (else recall) within the FPR limit."""
    rows = []
    for sh in shares:
        c = calibrate(s1["c1"], s1["c2"], s2["c2"], alpha, sh)
        ev = evaluate(fam_val, decide(s1["val"], s2["val"], c["t1"], c["t2"]), unseen, min_n)
        rows.append({**c, **{k: v for k, v in ev.items() if k in ("fpr", "recall", "macro_recall", "unseen_recall")}})
    gate = pd.DataFrame(rows)
    ok = gate[gate["fpr"] <= alpha * fpr_slack]
    if ok.empty:
        return gate, gate.iloc[0]
    key = "unseen_recall" if unseen and ok["unseen_recall"].notna().any() else "recall"
    return gate, ok.sort_values([key, "share"], ascending=[False, True]).iloc[0]


# ----------------------------------------------------------------------------- A7
GROUP_KEYS = {
    "host_port": ["src_ip", "dst_port", "protocol"],   # source host + destination service
    "host_pair": ["src_ip", "dst_ip"],                 # source host + destination host (keeps scans together)
}


def group_ids(df, decisions, bucket_min=5, key="host_pair"):
    """Evidence group = key columns + time bucket + decision band (accepted / known / unknown)."""
    tb = df["timestamp"].dt.floor(f"{bucket_min}min").astype(str)
    cols = [df[c].astype(str) if c in df.columns else pd.Series("?", index=df.index) for c in GROUP_KEYS[key]]
    parts = cols + [tb, pd.Series(decisions, index=df.index).astype(str)]
    return pd.util.hash_pandas_object(pd.concat(parts, axis=1), index=False).to_numpy()


def group_report(df, gid):
    g = pd.DataFrame({"g": gid, "fam": df["family"].to_numpy()})
    sizes = g.groupby("g").size()
    pure = g.groupby("g")["fam"].nunique().eq(1)
    att = g[g["fam"] != BENIGN]
    ag = att["g"].nunique()
    return {"flows": int(len(g)), "groups": int(len(sizes)),
            "compression_flows_per_group": round(len(g) / max(len(sizes), 1), 2),
            "median_group_size": float(sizes.median()),
            "pure_groups_share": round(float(pure.mean()), 4),
            "attack_flows": int(len(att)), "attack_groups": int(ag),
            "attack_compression": round(len(att) / max(ag, 1), 2)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), default="cic2017")
    ap.add_argument("--data", default=None, help='optional glob overriding the dataset location')
    ap.add_argument("--benign-frac", type=float, default=None)
    ap.add_argument("--out", default="runs/phase_a")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--split", choices=["anchored", "fraction"], default="anchored")
    ap.add_argument("--train-end", default="auto")
    ap.add_argument("--test-families", default="Portscan,DDoS")
    ap.add_argument("--cal-frac", type=float, default=0.25)
    ap.add_argument("--splits", default="0.5,0.1,0.1,0.1,0.2", help="fraction mode only")
    ap.add_argument("--stage2", default="iforest,ae,kmeans", help="anomaly models to compare")
    ap.add_argument("--shares", default="0,0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--fpr-slack", type=float, default=1.5)
    ap.add_argument("--attempted", choices=["attack", "benign", "drop"], default="benign")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--time-format", default=None)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--group-key", choices=list(GROUP_KEYS), default="host_pair")
    ap.add_argument("--bucket-min", type=int, default=5)
    ap.add_argument("--min-family", type=int, default=100, help="families smaller than this leave macro recall")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    print("A1  load and split by time")
    df = load_flows(a.dataset, find_files(a.dataset, a.data), a.time_format, a.attempted,
                    a.benign_frac, a.max_rows or None, a.seed)
    if a.split == "anchored":
        S = anchored_split(df, a.train_end, [x.strip() for x in a.test_families.split(",")], a.cal_frac)
    else:
        S = chrono_split(df, [float(x) for x in a.splits.split(",")])
    del df
    hold = [h.strip() for h in a.holdout.split(",") if h.strip()]
    if hold:
        S["train"] = S["train"][~S["train"]["family"].isin(hold)]
    for k, v in S.items():
        print(f"  {k:5s} {len(v):>9,} rows  {v['timestamp'].min()} -> {v['timestamp'].max()}")
    train_fams = set(S["train"]["family"])
    unseen = sorted(set(S["val"]["family"]) - train_fams - {BENIGN})
    print(f"  attack families in Train: {sorted(train_fams - {BENIGN})}")
    print(f"  unseen families in Val:   {unseen or 'none'}")

    print("A2  preprocessing (fitted on Train only)")
    pre = Preprocessor(log=not a.no_log).fit(S["train"])
    X = {k: pre.transform(v) for k, v in S.items() if k != "test"}
    Z = {k: pre.transform(v, scaled=True) for k, v in S.items() if k != "test"}

    print("A3  stage 1")
    s1m = Stage1(a.seed).fit(X["train"], S["train"]["family"].to_numpy())
    s1 = {k: s1m.score(X[k])[0] for k in ("c1", "c2", "val")}

    fam_val = S["val"]["family"].to_numpy()
    ben_tr = (S["train"]["family"] == BENIGN).to_numpy()
    shares = [float(x) for x in a.shares.split(",")]
    comp, gates, models = [], {}, {}
    for kind in [x.strip() for x in a.stage2.split(",")]:
        print(f"A4  stage 2 = {kind}")
        m = Stage2(kind, seed=a.seed).fit(Z["train"][ben_tr])
        s2 = {k: m.score(Z[k]) for k in ("c1", "c2", "val")}
        gate, best = run_gate(s1, s2, fam_val, unseen, a.alpha, shares, a.fpr_slack, a.min_family)
        gate.insert(0, "stage2", kind); gates[kind] = gate; models[kind] = (m, s2, best)
        comp.append({"stage2": kind, "val_auroc_s2": auroc(fam_val, s2["val"]), "best_share": best["share"],
                     "fpr": best["fpr"], "recall": best["recall"], "unseen_recall": best["unseen_recall"]})
    comp = pd.DataFrame(comp)
    print(comp.round(4).to_string(index=False))
    ok = comp[comp["fpr"] <= a.alpha * a.fpr_slack]
    pick = (ok if not ok.empty else comp).sort_values(["unseen_recall", "recall"], ascending=False).iloc[0]["stage2"]
    s2m, s2, best = models[pick]
    print(f"A5/A6  chosen stage 2 = {pick}, share = {best['share']}")

    dec_val = decide(s1["val"], s2["val"], best["t1"], best["t2"])
    val_metrics = evaluate(fam_val, dec_val, unseen, a.min_family)
    print("A7  evidence groups")
    grp = {k: group_report(S["val"], group_ids(S["val"], dec_val, a.bucket_min, k)) for k in GROUP_KEYS}
    print(pd.DataFrame(grp).T.to_string())

    th = {k: (float(best[k]) if np.isfinite(best[k]) else None) for k in ("alpha1", "alpha2", "t1", "t2")}
    th.update(alpha=a.alpha, share=float(best["share"]), stage2=pick)
    joblib.dump({"pre": pre, "stage1": s1m, "stage2": s2m}, os.path.join(a.out, "models.joblib"))
    json.dump(th, open(os.path.join(a.out, "thresholds.json"), "w"), indent=2)
    json.dump({"bucket_min": a.bucket_min, "key": a.group_key, "columns": GROUP_KEYS[a.group_key]},
              open(os.path.join(a.out, "group_key.json"), "w"), indent=2)
    pd.concat(gates.values()).to_csv(os.path.join(a.out, "gate_table.csv"), index=False)
    comp.to_csv(os.path.join(a.out, "stage2_comparison.csv"), index=False)
    settings = dict(dataset=a.dataset, benign_frac=a.benign_frac, split=a.split, train_end=a.train_end,
                    test_families=[x.strip() for x in a.test_families.split(",")], cal_frac=a.cal_frac, alpha=a.alpha,
                    attempted=a.attempted, holdout=hold, max_rows=a.max_rows or None, seed=a.seed)
    rep = {"args": vars(a), "settings": settings, "splits": {k: {"rows": len(v), "start": str(v["timestamp"].min()),
                                           "end": str(v["timestamp"].max()),
                                           "families": v["family"].value_counts().to_dict()} for k, v in S.items()},
           "unseen_families_in_val": unseen, "thresholds": th, "val_metrics": val_metrics,
           "group_check_val": grp, "seconds": round(time.time() - t0, 1)}
    json.dump(rep, open(os.path.join(a.out, "report_phase_a.json"), "w"), indent=2, default=str)
    print(f"Done in {rep['seconds']} s. Val FPR={val_metrics['fpr']:.4f}, recall={val_metrics['recall']:.4f}, "
          f"unseen recall={val_metrics['unseen_recall']}")


if __name__ == "__main__":
    main()
