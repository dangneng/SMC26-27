import numpy as np
import scipy 
import pandas as pd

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