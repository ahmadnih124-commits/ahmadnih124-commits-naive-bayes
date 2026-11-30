"""Implementasi Naive Bayes Kategorikal dari nol (tanpa scikit-learn).

Rumus:  P(C|X) ∝ P(C) · Π P(xi | C)
Dengan Laplace smoothing (alpha):  P(xi|C) = (count(xi,C) + α) / (count(C) + α·k)
dimana k = jumlah nilai unik atribut tersebut.
"""
from __future__ import annotations
from fractions import Fraction
import itertools
import pandas as pd


class CategoricalNB:
    def __init__(self, alpha: float = 0.0):
        self.alpha = alpha

    def fit(self, df: pd.DataFrame, target: str):
        self.target = target
        self.features = [c for c in df.columns if c != target]
        self.classes = sorted(df[target].unique(), key=lambda x: str(x))
        self.n = len(df)
        self.class_count = df[target].value_counts().to_dict()
        self.values = {f: sorted(df[f].unique(), key=lambda x: str(x)) for f in self.features}
        # count[f][value][class]
        self.count = {
            f: {v: {c: int(((df[f] == v) & (df[target] == c)).sum()) for c in self.classes}
                for v in self.values[f]}
            for f in self.features
        }
        return self

    # ---------- probabilitas ----------
    def prior(self, c):
        return self.class_count[c] / self.n

    def likelihood(self, f, v, c):
        k = len(self.values[f])
        cnt = self.count[f].get(v, {}).get(c, 0)
        return (cnt + self.alpha) / (self.class_count[c] + self.alpha * k)

    def likelihood_frac(self, f, v, c):
        """Pecahan eksak (hanya untuk alpha bilangan bulat/0)."""
        k = len(self.values[f])
        cnt = self.count[f].get(v, {}).get(c, 0)
        return Fraction(cnt + int(self.alpha), self.class_count[c] + int(self.alpha) * k)

    def scores(self, x: dict) -> dict:
        s = {}
        for c in self.classes:
            p = self.prior(c)
            for f in self.features:
                p *= self.likelihood(f, x[f], c)
            s[c] = p
        return s

    def predict_proba(self, x: dict) -> dict:
        s = self.scores(x)
        tot = sum(s.values())
        if tot == 0:
            return {c: 1 / len(self.classes) for c in self.classes}
        return {c: v / tot for c, v in s.items()}

    def predict(self, x: dict):
        s = self.scores(x)
        return max(s, key=s.get)

    # ---------- tabel bantu untuk tampilan ----------
    def prior_table(self) -> pd.DataFrame:
        return pd.DataFrame({
            "Kelas": self.classes,
            "Jumlah": [self.class_count[c] for c in self.classes],
            "P(Kelas)": [f"{self.class_count[c]}/{self.n}" for c in self.classes],
            "Nilai": [self.prior(c) for c in self.classes],
        })

    def likelihood_table(self, f: str) -> pd.DataFrame:
        rows = []
        for v in self.values[f]:
            row = {f: v}
            for c in self.classes:
                cnt = self.count[f][v][c]
                row[f"Jumlah | {c}"] = cnt
            for c in self.classes:
                row[f"P({v}|{c})"] = None
            rows.append(row)
        out = []
        for v in self.values[f]:
            row = {"Nilai": v}
            for c in self.classes:
                cnt = self.count[f][v][c]
                k = len(self.values[f])
                if self.alpha == 0:
                    row[f"Jumlah | {c}"] = f"{cnt}/{self.class_count[c]}"
                else:
                    row[f"Jumlah | {c}"] = f"({cnt}+{self.alpha:g})/({self.class_count[c]}+{self.alpha:g}×{k})"
                row[f"P(·|{c})"] = round(self.likelihood(f, v, c), 4)
            out.append(row)
        return pd.DataFrame(out)


def all_combinations(model: CategoricalNB, order: dict | None = None) -> pd.DataFrame:
    """Semua kombinasi nilai atribut (ruang sampel)."""
    feats = model.features
    vals = [(order or {}).get(f, model.values[f]) for f in feats]
    return pd.DataFrame(list(itertools.product(*vals)), columns=feats)
