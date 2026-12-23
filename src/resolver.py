"""Blocking + Multi-Feature Similarity + L2 Logistic Regression + Graph Clustering
for B2B supplier and trade directory entity resolution.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


LEGAL_STOPWORDS = {
    "ltd", "limited", "pvt", "private", "inc", "co", "company", "corp",
    "corporation", "bd", "bangladesh", "industries", "industry", "group",
    "unit", "unit1", "unit2", "unit3", "enterprise", "enterprises",
}
FREE_EMAIL_DOMAINS = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "live.com"}

FEATURE_NAMES = [
    "jaro_winkler",
    "char_3gram_tfidf_cos",
    "token_jaccard",
    "exact_clean_name",
    "phone_last8_match",
    "corp_domain_match",
    "city_match",
]


def clean_company_name(name: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", str(name).lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t not in LEGAL_STOPWORDS and not t.isdigit()]
    return " ".join(tokens)


def norm_phone_last8(phone: str) -> str:
    digits = re.sub(r"\D", "", str(phone))
    return digits[-8:] if len(digits) >= 8 else ""


def extract_corp_domain(email: str) -> str:
    s = str(email).strip().lower()
    if "@" not in s:
        return ""
    dom = s.split("@", 1)[1]
    return "" if dom in FREE_EMAIL_DOMAINS else dom


def jaro_winkler(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    max_dist = max(l1, l2) // 2 - 1
    m1 = [False] * l1
    m2 = [False] * l2
    matches = 0
    for i in range(l1):
        start, end = max(0, i - max_dist), min(i + max_dist + 1, l2)
        for j in range(start, end):
            if not m2[j] and s1[i] == s2[j]:
                m1[i] = m2[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    k = trans = 0
    for i in range(l1):
        if m1[i]:
            while not m2[k]:
                k += 1
            if s1[i] != s2[k]:
                trans += 1
            k += 1
    jaro = (matches / l1 + matches / l2 + (matches - trans / 2) / matches) / 3.0
    prefix = 0
    for a, b in zip(s1[:4], s2[:4]):
        if a == b:
            prefix += 1
        else:
            break
    return jaro + prefix * 0.1 * (1.0 - jaro)


def _char_ngrams(s: str, n: int = 3) -> Set[str]:
    padded = f" {s} "
    if len(padded) < n:
        return {padded}
    return {padded[i:i + n] for i in range(len(padded) - n + 1)}


class B2BEntityResolver:
    """Probabilistic record linkage & graph clustering engine."""

    def __init__(self, l2_reg: float = 0.25, auto_merge_thr: float = 0.85, review_thr: float = 0.45):
        self.l2_reg = l2_reg
        self.auto_merge_thr = auto_merge_thr
        self.review_thr = review_thr
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.idf_: Dict[str, float] = {}

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["clean_name"] = out["company_name"].map(clean_company_name)
        out["phone8"] = out["phone"].map(norm_phone_last8)
        out["corp_dom"] = out["email"].map(extract_corp_domain)
        out["city_norm"] = out["city"].astype(str).str.strip().str.lower()
        return out

    def _fit_idf(self, names: List[str]) -> None:
        df_counts: Dict[str, int] = defaultdict(int)
        n = len(names)
        for nm in names:
            for g in _char_ngrams(nm, 3):
                df_counts[g] += 1
        self.idf_ = {g: float(np.log((n + 1) / (c + 1)) + 1.0) for g, c in df_counts.items()}

    def _tfidf_cosine(self, s1: str, s2: str) -> float:
        g1, g2 = _char_ngrams(s1, 3), _char_ngrams(s2, 3)
        if not g1 or not g2:
            return 0.0
        inter = g1 & g2
        if not inter:
            return 0.0
        num = sum((self.idf_.get(g, 1.0) ** 2) for g in inter)
        d1 = np.sqrt(sum((self.idf_.get(g, 1.0) ** 2) for g in g1))
        d2 = np.sqrt(sum((self.idf_.get(g, 1.0) ** 2) for g in g2))
        return float(num / max(d1 * d2, 1e-8))

    def generate_candidate_pairs(self, prep: pd.DataFrame) -> List[Tuple[int, int]]:
        """Multi-pass blocking: name prefix, consonant skeleton, phone last-8, corp domain."""
        blocks: Dict[str, List[int]] = defaultdict(list)
        for idx, row in prep.iterrows():
            cn = row["clean_name"]
            if len(cn) >= 3:
                blocks[f"p3:{cn[:3]}"].append(idx)
            toks = cn.split()
            if toks:
                cons = re.sub(r"[aeiou\s]", "", toks[0])[:4]
                if len(cons) >= 2:
                    blocks[f"cs:{cons}"].append(idx)
            if row["phone8"]:
                blocks[f"ph:{row['phone8']}"].append(idx)
            if row["corp_dom"]:
                blocks[f"dm:{row['corp_dom']}"].append(idx)

        pair_set: Set[Tuple[int, int]] = set()
        for idxs in blocks.values():
            if len(idxs) > 40:
                continue  # skip overly generic block
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = idxs[a_i], idxs[b_i]
                    pair_set.add((u, v) if u < v else (v, u))
        return sorted(pair_set)

    def pair_features(self, prep: pd.DataFrame, pairs: List[Tuple[int, int]]) -> np.ndarray:
        names = prep["clean_name"].tolist()
        phones = prep["phone8"].tolist()
        doms = prep["corp_dom"].tolist()
        cities = prep["city_norm"].tolist()

        feats = np.zeros((len(pairs), len(FEATURE_NAMES)), dtype=np.float64)
        for k, (i, j) in enumerate(pairs):
            n1, n2 = names[i], names[j]
            t1, t2 = set(n1.split()), set(n2.split())
            jac = len(t1 & t2) / max(len(t1 | t2), 1)
            feats[k, 0] = jaro_winkler(n1, n2)
            feats[k, 1] = self._tfidf_cosine(n1, n2)
            feats[k, 2] = jac
            feats[k, 3] = 1.0 if (n1 and n1 == n2) else 0.0
            feats[k, 4] = 1.0 if (phones[i] and phones[i] == phones[j]) else 0.0
            feats[k, 5] = 1.0 if (doms[i] and doms[i] == doms[j]) else 0.0
            feats[k, 6] = 1.0 if (cities[i] and cities[i] == cities[j]) else 0.0
        return feats

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def fit(self, df: pd.DataFrame, entity_col: str = "entity_id") -> "B2BEntityResolver":
        prep = self._preprocess(df)
        self._fit_idf(prep["clean_name"].tolist())
        pairs = self.generate_candidate_pairs(prep)
        X = self.pair_features(prep, pairs)
        ents = prep[entity_col].tolist()
        y = np.array([1.0 if ents[i] == ents[j] else 0.0 for i, j in pairs], dtype=np.float64)

        d = X.shape[1]
        def loss_and_grad(params):
            w, b = params[:d], params[d]
            p = self._sigmoid(X @ w + b)
            eps = 1e-12
            nll = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            reg = 0.5 * self.l2_reg * float(np.sum(w * w)) / len(y)
            diff = (p - y) / len(y)
            gw = X.T @ diff + (self.l2_reg / len(y)) * w
            gb = float(np.sum(diff))
            return nll + reg, np.append(gw, gb)

        res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
        self.weights_ = res.x[:d]
        self.bias_ = float(res.x[d])
        return self

    def score_and_cluster(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.weights_ is None:
            raise RuntimeError("Call fit() before score_and_cluster().")
        prep = self._preprocess(df)
        pairs = self.generate_candidate_pairs(prep)
        X = self.pair_features(prep, pairs)
        probs = self._sigmoid(X @ self.weights_ + self.bias_)

        pair_df = pd.DataFrame({
            "idx_a": [p[0] for p in pairs],
            "idx_b": [p[1] for p in pairs],
            "record_a": [prep.loc[p[0], "record_id"] for p in pairs],
            "record_b": [prep.loc[p[1], "record_id"] for p in pairs],
            "name_a": [prep.loc[p[0], "company_name"] for p in pairs],
            "name_b": [prep.loc[p[1], "company_name"] for p in pairs],
            "match_prob": probs,
        })
        pair_df["decision"] = np.where(
            pair_df["match_prob"] >= self.auto_merge_thr, "auto_merge",
            np.where(pair_df["match_prob"] >= self.review_thr, "review_queue", "distinct"),
        )

        # Graph connected components on auto_merge edges
        n = len(prep)
        merges = pair_df[pair_df["decision"] == "auto_merge"]
        rows = np.concatenate([merges["idx_a"].to_numpy(), merges["idx_b"].to_numpy()])
        cols = np.concatenate([merges["idx_b"].to_numpy(), merges["idx_a"].to_numpy()])
        adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        _, labels = connected_components(adj, directed=False)
        clustered = df.copy()
        clustered["pred_cluster"] = [f"CLU-{c + 1:03d}" for c in labels]
        return pair_df, clustered
