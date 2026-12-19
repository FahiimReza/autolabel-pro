from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


class DetectionCombiner:
    """
    Regularized logistic-regression combiner trained strictly on out-of-fold
    Stage 5 predictions using grouped cross-validation (no stacking leakage).
    """

    def __init__(
        self,
        model_names: Sequence[str],
        class_names: Sequence[str],
        regularization_c: float = 1.0,
    ) -> None:
        self.model_names = sorted(model_names)
        self.class_names = sorted(class_names)
        self.regularization_c = regularization_c
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=regularization_c, solver="lbfgs", max_iter=1000)
        self._is_fitted = False

    def extract_features(self, records: Sequence[Dict[str, Any]]) -> np.ndarray:
        """
        Build feature matrix from detection dicts:
        [oof_model_probs..., n_agree, iou_spread, box_mask_iou, mask_area_ratio,
         largest_component_ratio, crop_prob, box_area, class_one_hot...]
        """
        rows: List[List[float]] = []
        for rec in records:
            m_probs = rec.get("model_probs", {})
            feat = [float(m_probs.get(m, 0.0)) for m in self.model_names]
            feat.extend(
                [
                    float(rec.get("n_agree", 0)),
                    float(rec.get("iou_spread", 0.0)),
                    float(rec.get("box_mask_iou", 0.0)),
                    float(rec.get("mask_area_ratio", 0.0)),
                    float(rec.get("largest_component_ratio", 0.0)),
                    float(rec.get("crop_prob", 0.5)),
                    float(rec.get("box_area", 0.0)),
                ]
            )
            cls_name = rec.get("final_class", "")
            feat.extend([1.0 if cls_name == c else 0.0 for c in self.class_names])
            rows.append(feat)
        return np.asarray(rows, dtype=np.float64)

    def fit_oof_and_evaluate(
        self,
        oof_records: Sequence[Dict[str, Any]],
        labels: Sequence[int],
        groups: Sequence[str],
        n_splits: int = 5,
    ) -> np.ndarray:
        """
        Validate via grouped CV on out-of-fold Stage 5 records to return
        unbiased out-of-fold combiner probabilities, then fit the final
        production model on all out-of-fold records.
        """
        X = self.extract_features(oof_records)
        y = np.asarray(labels, dtype=np.int32)
        g = np.asarray(groups, dtype=object)

        unique_groups = len(set(g))
        k = min(n_splits, unique_groups)
        oof_probs = np.zeros(len(y), dtype=np.float64)

        if k >= 2:
            gkf = GroupKFold(n_splits=k)
            for train_idx, val_idx in gkf.split(X, y, g):
                if len(np.unique(y[train_idx])) < 2:
                    oof_probs[val_idx] = float(np.mean(y[train_idx]))
                    continue
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X[train_idx])
                X_va = scaler.transform(X[val_idx])
                clf = LogisticRegression(C=self.regularization_c, solver="lbfgs", max_iter=1000)
                clf.fit(X_tr, y[train_idx])
                oof_probs[val_idx] = clf.predict_proba(X_va)[:, 1]
        else:
            oof_probs[:] = float(np.mean(y)) if len(y) else 0.5

        # Fit final combiner on full out-of-fold dataset
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        self._is_fitted = True
        return oof_probs

    def predict_proba(self, records: Sequence[Dict[str, Any]]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Combiner must be fitted before calling predict_proba().")
        if not records:
            return np.zeros(0, dtype=np.float64)
        X = self.extract_features(records)
        X_scaled = self.scaler.transform(X)
        return np.clip(self.clf.predict_proba(X_scaled)[:, 1], 0.0, 1.0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "DetectionCombiner":
        with path.open("rb") as f:
            return pickle.load(f)
