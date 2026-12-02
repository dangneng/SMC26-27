import numpy as np
import scipy 
import pandas as pd
from scipy.optimize import linear_sum_assignment

def score(a, b):
    if not a or not b:
        return 0.0
    else:
        return len(a & b) / min(len(a), len(b))

def generate_score_matrix(df_a, df_b, w_ind):
    S = np.zeros((len(df_a), len(df_b)))
    for i in range(len(df_a)):
        for j in range(len(df_b)):
            S[i, j] = w_ind * score(df_a["Industry"].iloc[i], df_b["Industry"].iloc[j]) + (1 - w_ind) * score(df_a["Goals"].iloc[i], df_b["Goals"].iloc[j])
    return S

FORBIDDEN = -1e6

def allowed_pairs(df_mentee, df_mentor):
    n, m = len(df_mentee), len(df_mentor)
    ok = np.ones((n, m), dtype=bool)
    for i in range(n):
        for j in range(m):
            a, b = df_mentee.iloc[i], df_mentor.iloc[j]
            if not (a["Industry"] & b["Industry"]):
                ok[i, j] = False
            if "Language" in df_mentee.columns and not (a["Language"] & b["Language"]):
                ok[i, j] = False
    return ok

def pair_up(score, allowed):
    value = np.where(allowed & (score > 0), score, FORBIDDEN)
    rows, cols = linear_sum_assignment(value, maximize=True)
    return [(i, j, score[i, j]) for i, j in zip(rows, cols) if value[i, j] > 0]

def improve_pairs(score, allowed, pairs, lam, max_passes=100):
    pairs = [(i, j) for i, j, _ in pairs]
    ok = allowed & (score > 0)

    def objective(ps):
        vals = np.array([score[i, j] for i, j in ps])
        return vals.mean() - lam * vals.std()

    best = objective(pairs)
    for _ in range(max_passes):
        improved = False
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                (i, j), (k, l) = pairs[a], pairs[b]
                if not (ok[i, l] and ok[k, j]):
                    continue
                trial = pairs.copy()
                trial[a], trial[b] = (i, l), (k, j)
                val = objective(trial)
                if val > best + 1e-12:
                    pairs, best, improved = trial, val, True
        if not improved:
            break
    return [(i, j, score[i, j]) for i, j in pairs]

def compare_lambdas(score, allowed, lambdas):
    base = pair_up(score, allowed)
    results, rows = {}, []
    for lam in lambdas:
        pairs = improve_pairs(score, allowed, base, lam) if lam > 0 else base
        vals = np.array([s for _, _, s in pairs])
        results[lam] = pairs
        rows.append({
            "lambda": lam,
            "mean (mu)": round(vals.mean(), 3),
            "std (sigma)": round(vals.std(), 3),
            "lowest score": round(vals.min(), 3),
            "mu - lambda*sigma": round(vals.mean() - lam * vals.std(), 3),
        })
    return results, pd.DataFrame(rows)
