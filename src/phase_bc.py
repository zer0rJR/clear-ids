"""
CLEAR-IDS  -  Phase B (online detection) + Phase C (recalibration each window)
================================================================================
Replays the Test slice in time windows. In every window:
  B   apply the current thresholds t1, t2 -> known / unknown alerts; build evidence groups
  C   at the end of the window, recalibrate t1, t2 for the next window with one of these methods:

  static       never recalibrate (Phase A thresholds forever)
  naive        recalibrate on ALL flows of the window as if they were benign (hidden attacks included)
  oracle       recalibrate on the TRUE benign flows only (upper bound; needs every label)
  flow_review  analyst reviews the highest-scoring single flows (Label-Trim style, #26), removes attacks
  clear_safe   CLEAR-IDS: grouped review, influence ranking, one budget for both stages, no residual correction
  clear        CLEAR-IDS: as clear_safe + residual-contamination correction (recall mode, N4)
  clear_noinf  ablation: grouped review ranked by top score instead of threshold influence (no N2)
  clear_noprop ablation: full CLEAR without verdict propagation
  clear_uncapped  ablation: N4 with the plain point estimate and no cap (the first version)
  clear_noguard   ablation: full CLEAR without the incident guard (N6)
  naive_guard     ablation: naive + alarm-surge freeze, but no review (cannot tell drift from an incident)

N6 (incident guard): conformal recalibration assumes the window is (almost) benign. When the alarm rate of a window
under the current thresholds exceeds RESID["guard"] x alpha, the window may be an incident. CLEAR then looks at the
groups the analyst reviewed anyway: if most reviewed alerted flows are attacks (or none were reviewed), the thresholds
are frozen for the next window; if they are mostly benign, the surge is benign drift and CLEAR recalibrates as usual.

N4 (residual correction) is conservative: the attack rate among the lowest-priority reviewed groups is replaced
by its one-sided Wilson LOWER bound (groups are the trials, z = RESID["z"]), and the estimated number of hidden
attack flows is capped at RESID["cap"] * alpha * n. The cap bounds the damage of any estimation error: the
threshold can never move below the (1 - (1 + cap) * alpha) quantile of the cleaned pool, so the expected benign
false-positive rate stays below about (1 + cap) * alpha even if every estimated hidden attack was in fact benign.

Verdict propagation: when the analyst confirms a group as an attack ("host X attacks Y"), every flow of the same
key (e.g. the same source/destination pair) in that window leaves the calibration pool, not only that 5-min group.

Analyst time is the shared currency: one flow costs FLOW_COST minutes; one group costs GROUP_A + GROUP_B*log2(size).
The simulated analyst gives the true majority label of a group (attempted attacks count as attacks).
These cost numbers are assumptions; sweep them.
"""
import math
import numpy as np
import pandas as pd

METHODS = ["static", "naive", "oracle", "flow_review", "clear_safe", "clear", "clear_noinf", "clear_noprop",
           "clear_uncapped", "clear_noguard", "naive_guard"]
RESID = {"z": 1.2816, "cap": 0.5, "min_stratum": 5, "guard": 3.0}   # guard: alarm rate > 3 x alpha = possible incident     # one-sided 90% Wilson bound; m_hat <= 0.5*alpha*n


def conformal_k(scores, a, m_hat=0.0):
    """Threshold = k-th smallest score, k = ceil((1-a)(n - m_hat + 1)); m_hat = estimated hidden attacks at the top."""
    if a <= 0 or len(scores) == 0:
        return float("inf")
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = math.ceil((1 - a) * (n - m_hat + 1))
    if k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


def thresholds_from_pool(s1p, s2p, a1, a2, m1=0.0, m2=0.0):
    t1 = conformal_k(s1p, a1, m1)
    surv = s1p <= t1
    t2 = conformal_k(s2p[surv], a2, m2) if a2 > 0 else float("inf")
    return t1, t2


def noisy_benign(T):
    """BENIGN flows between hosts that also form an attack pair in either direction
    (e.g. a victim's replies to a port scan): probably attack traffic labelled BENIGN."""
    fam = T["family"].to_numpy()
    src, dst = T["src_ip"].astype(str).to_numpy(), T["dst_ip"].astype(str).to_numpy()
    att = fam != "BENIGN"
    pairs = set(zip(src[att], dst[att])) | set(zip(dst[att], src[att]))
    return (~att) & np.fromiter(((a, b) in pairs for a, b in zip(src, dst)), bool, len(T))


def suspicion(s1, s2, s2_ref_sorted):
    """Per-flow suspicion in [0, 1]: max of stage-1 attack probability and stage-2 benign percentile."""
    q2 = np.searchsorted(s2_ref_sorted, s2, side="right") / max(len(s2_ref_sorted), 1)
    return np.maximum(s1, q2)


def wilson_lower(x, n, z):
    """One-sided Wilson lower confidence bound for a proportion x/n."""
    if n <= 0:
        return 0.0
    if z <= 0:
        return x / n
    p = x / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - rad) / den)


def key_ids(df, key_cols):
    """Hash of the group key WITHOUT the time bucket (used for verdict propagation inside a window)."""
    cols = [df[c].astype(str) if c in df.columns else pd.Series("?", index=df.index) for c in key_cols]
    return pd.util.hash_pandas_object(pd.concat(cols, axis=1), index=False).to_numpy()


def group_cost(size, a, b):
    return a + b * np.log2(np.maximum(size, 1))


def _tail_mask(scores, a):
    """Flows in the threshold tail band: the top 2*a*n scores (twice the expected benign tail)."""
    n = len(scores)
    if a <= 0 or n == 0:
        return np.zeros(n, bool)
    m = max(int(math.ceil(2 * a * n)), 1)
    cut = np.partition(scores, n - m)[n - m]
    return scores >= cut


RESIDUAL_METHODS = ("clear", "clear_noinf", "clear_noprop", "clear_uncapped", "clear_noguard")


def recalibrate(method, s1, s2, q, is_att, gid, a1, a2, budget, flow_cost, ga, gb, err_rate, rng,
                gkey=None, stratum=0.2, min_stratum=None, warn_level=0.1, resid=None, alert=None, t_prev=None, noisy=None):
    """One Phase-C step on the flows of one window. Returns (t1, t2, info)."""
    n = len(s1)
    rz = dict(RESID, **(resid or {}))
    if method == "clear_uncapped":
        rz.update(z=0.0, cap=float("inf"))
    min_stratum = rz["min_stratum"] if min_stratum is None else min_stratum
    info = dict(minutes=0.0, reviewed_units=0, removed_flows=0, propagated_flows=0, m1=0.0, m2=0.0, warn=False,
                frozen=False)
    keep = np.ones(n, bool)
    a_tot = a1 + (1 - a1) * a2
    surge = alert is not None and n > 0 and alert.mean() > rz["guard"] * a_tot
    if method == "naive":
        pass
    elif method == "naive_guard":
        if surge and t_prev is not None:
            info["frozen"] = True
            return t_prev[0], t_prev[1], info
    elif method == "oracle":
        keep = ~is_att if noisy is None else ~is_att & ~noisy   # true labels, label-noise rule as in calibration
    elif method == "flow_review":
        nflows = int(budget // flow_cost)
        order = np.argsort(-q)[:nflows]
        verdict = is_att[order] ^ (rng.random(len(order)) < err_rate)
        keep[order[verdict]] = False
        info.update(minutes=len(order) * flow_cost, reviewed_units=len(order), removed_flows=int(verdict.sum()))
    elif method.startswith("clear"):
        tail1, tail2 = _tail_mask(s1, a1), _tail_mask(s2, a2)
        g = pd.DataFrame({"g": gid, "att": is_att, "q": q, "t1": tail1, "t2": tail2})
        G = g.groupby("g").agg(size=("att", "size"), att=("att", "mean"), q_mean=("q", "mean"), q_max=("q", "max"),
                               t1=("t1", "sum"), t2=("t2", "sum"))
        G["cost"] = group_cost(G["size"].to_numpy(), ga, gb)
        if method == "clear_noinf":
            G["prio"] = G["q_max"] / G["cost"]
        else:   # threshold influence (N2) over both stages with one shared budget (N3)
            G["prio"] = G["q_mean"] * (G["t1"] + G["t2"]) / G["cost"]
            G = G[(G["t1"] + G["t2"]) > 0]
        G = G.sort_values("prio", ascending=False)
        propagate = method != "clear_noprop" and gkey is not None
        spent, picked, cleared_keys = 0.0, [], set()
        gkey_of = pd.Series(gkey, index=None).groupby(gid).first() if propagate else None
        for gk, row in G.iterrows():
            if propagate and gkey_of.get(gk) in cleared_keys:
                continue                      # already removed through a confirmed sibling group
            if spent + row["cost"] <= budget:
                spent += row["cost"]; picked.append(gk)
                v = (row["att"] >= 0.5) ^ (rng.random() < err_rate)
                G.loc[gk, "verdict"] = v
                if v and propagate:
                    cleared_keys.add(gkey_of.get(gk))
            if budget - spent < ga:
                break
        R = G.loc[picked].copy()
        R["verdict"] = R["verdict"].astype(bool) if len(R) else []
        bad = list(R.index[R["verdict"]]) if len(R) else []
        reviewed = np.isin(gid, picked) if picked else np.zeros(n, bool)
        if bad:
            keep &= ~np.isin(gid, bad)
        before = int((~keep).sum())
        if propagate and cleared_keys:
            keep &= ~np.isin(gkey, list(cleared_keys))
        info.update(minutes=float(spent), reviewed_units=len(R), removed_flows=int((~keep).sum()),
                    propagated_flows=int((~keep).sum()) - before)
        if method in RESIDUAL_METHODS and len(R):
            # N4: attack rate among the lowest-priority reviewed groups that touch the tail of stage j
            # (Wilson lower bound, groups as trials) x tail flows nobody reviewed, capped at cap*alpha*n
            for j, col, a, tail in ((1, "t1", a1, tail1), (2, "t2", a2, tail2)):
                Rj = R[R[col] > 0]
                if not len(Rj) or a <= 0:
                    continue
                k = min(len(Rj), max(min_stratum, int(math.ceil(stratum * len(Rj)))))
                low = Rj.iloc[-k:]
                h = wilson_lower(int(low["verdict"].sum()), len(low), rz["z"])
                unrev = int((tail & keep & ~reviewed).sum())
                m_raw = h * unrev
                cap_n = float("inf") if math.isinf(rz["cap"]) else rz["cap"] * a * keep.sum()
                m_hat = min(m_raw, cap_n)
                info[f"m{j}"] = float(m_hat)
                if m_raw > warn_level * max(a * keep.sum(), 1):
                    info["warn"] = True
    if method.startswith("clear") and method != "clear_noguard" and surge and t_prev is not None:
        # N6: is the surge an incident (reviewed alerts are attacks) or benign drift (reviewed alerts are benign)?
        ra = alert & reviewed
        bad_flows = (ra & np.isin(gid, bad)).sum() if bad else 0
        if ra.sum() == 0 or bad_flows / ra.sum() >= 0.5:
            info["frozen"] = True
            return t_prev[0], t_prev[1], info
    m1, m2 = (info["m1"], info["m2"]) if method in RESIDUAL_METHODS else (0.0, 0.0)
    t1, t2 = thresholds_from_pool(s1[keep], s2[keep], a1, a2, m1, m2)
    return t1, t2, info


def replay(T, s1, s2, q, gid_by_key, a1, a2, t1_0, t2_0, method, key, window_min, budget,
           flow_cost=1.0, ga=2.0, gb=1.0, err_rate=0.0, seed=0, gkey_by_key=None, noisy=None, resid=None):
    """Phase B + C over the Test slice. T has columns timestamp, family, is_attempt.
    noisy = optional mask of BENIGN flows that are probably mislabelled attack traffic (for the clean FPR)."""
    rng = np.random.default_rng(seed)
    win = ((T["timestamp"] - T["timestamp"].min()).dt.total_seconds() // (60 * window_min)).astype(int).to_numpy()
    fam = T["family"].to_numpy()
    is_att = fam != "BENIGN"
    gid = gid_by_key[key]
    gkey = gkey_by_key[key] if gkey_by_key is not None else None
    t1, t2 = t1_0, t2_0
    rows = []
    for w in np.unique(win):
        idx = np.where(win == w)[0]
        a_s1, a_s2 = s1[idx], s2[idx]
        dec = np.zeros(len(idx), np.int8)
        dec[a_s1 > t1] = 1
        dec[(a_s1 <= t1) & (a_s2 > t2)] = 2
        alert = dec > 0
        ben = ~is_att[idx]
        cb = ben & ~noisy[idx] if noisy is not None else ben
        o1, o2 = thresholds_from_pool(a_s1[cb], a_s2[cb], a1, a2)         # oracle thresholds of this window
        row = {"method": method, "key": key, "window": int(w), "start": T["timestamp"].iloc[idx[0]],
               "flows": len(idx), "benign": int(ben.sum()), "fp": int((alert & ben).sum()),
               "benign_clean": int(cb.sum()), "fp_clean": int((alert & cb).sum()),
               "t1": t1, "t2": t2, "t1_oracle": o1, "t2_oracle": o2,
               "contamination": float(is_att[idx].mean())}
        for f in np.unique(fam[idx]):
            if f != "BENIGN":
                m = fam[idx] == f
                row[f"n|{f}"] = int(m.sum()); row[f"hit|{f}"] = int(alert[m].sum())
        if method != "static":
            # the analyst judges replies on an attacker-victim pair as part of the attack (same rule as calibration)
            seen_att = is_att[idx] | noisy[idx] if noisy is not None else is_att[idx]
            t1, t2, info = recalibrate(method, a_s1, a_s2, q[idx], seen_att, gid[idx], a1, a2, budget,
                                       flow_cost, ga, gb, err_rate, rng, gkey[idx] if gkey is not None else None,
                                       resid=resid, alert=alert, t_prev=(t1, t2),
                                       noisy=noisy[idx] if noisy is not None else None)
            row.update(info)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(W, min_family=100):
    """One line per method/key: pooled FPR, recall per family, macro recall, analyst minutes."""
    out = []
    for (m, k), d in W.groupby(["method", "key"], sort=False):
        r = {"method": m, "key": k, "FPR": d["fp"].sum() / max(d["benign"].sum(), 1)}
        if "fp_clean" in d:
            r["FPR clean"] = d["fp_clean"].sum() / max(d["benign_clean"].sum(), 1)
        fams = sorted({c.split("|", 1)[1] for c in d.columns if c.startswith("n|")})
        recs = []
        for f in fams:
            n = d[f"n|{f}"].fillna(0).sum(); h = d[f"hit|{f}"].fillna(0).sum()
            r[f"recall {f}"] = h / n if n else np.nan
            if n >= min_family:
                recs.append(h / n)
        r["macro recall"] = float(np.mean(recs)) if recs else np.nan
        r["analyst min"] = d["minutes"].sum() if "minutes" in d else 0.0
        r["reviewed"] = d["reviewed_units"].sum() if "reviewed_units" in d else 0
        r["propagated flows"] = d["propagated_flows"].sum() if "propagated_flows" in d else 0
        r["warnings"] = int(d["warn"].fillna(False).sum()) if "warn" in d else 0
        r["frozen windows"] = int(d["frozen"].fillna(False).sum()) if "frozen" in d else 0
        fin = np.isfinite(d["t1"]) & np.isfinite(d["t1_oracle"])
        r["t1 error (log10)"] = float(np.mean(np.abs(np.log10(d.loc[fin, "t1"] + 1e-12) -
                                                     np.log10(d.loc[fin, "t1_oracle"] + 1e-12)))) if fin.any() else np.nan
        out.append(r)
    return pd.DataFrame(out)
