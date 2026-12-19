from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class _ScoreCalibrator:
    """Wraps a single Platt (logistic) or Isotonic calibrator."""

    def __init__(self, method: Literal["platt", "isotonic"] = "platt") -> None:
        self.method = method
        self._model = None
        self._constant_prob: Optional[float] = None

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "_ScoreCalibrator":
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        labels = np.asarray(labels, dtype=np.int32).reshape(-1)

        if len(scores) == 0:
            self._constant_prob = 0.5
            return self
        if len(np.unique(labels)) < 2:
            self._constant_prob = float(np.clip(np.mean(labels), 0.01, 0.99))
            return self

        if self.method == "isotonic":
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self._model.fit(scores, labels)
        else:
            # Platt scaling via regularized logistic regression
            self._model = LogisticRegression(C=1.0, solver="lbfgs")
            self._model.fit(scores.reshape(-1, 1), labels)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(arr) == 0:
            return arr
        if self._constant_prob is not None:
            return np.full(len(arr), self._constant_prob, dtype=np.float64)
        if self.method == "isotonic":
            return np.clip(self._model.predict(arr), 0.0, 1.0)
        return np.clip(self._model.predict_proba(arr.reshape(-1, 1))[:, 1], 0.0, 1.0)


class MultiModelCalibrator:
    """
    Per-model, per-class score calibrator with automatic fallback to a
    per-model global calibrator when a class has fewer than min_class_samples.
    """

    def __init__(
        self,
        method: Literal["platt", "isotonic"] = "platt",
        per_class: bool = True,
        min_class_samples: int = 50,
    ) -> None:
        self.method = method
        self.per_class = per_class
        self.min_class_samples = min_class_samples
        self.global_calibrators: Dict[str, _ScoreCalibrator] = {}
        self.class_calibrators: Dict[Tuple[str, str], _ScoreCalibrator] = {}
        self.fallback_classes: List[Tuple[str, str]] = []

    def fit(
        self,
        model_name: str,
        scores: Sequence[float],
        labels: Sequence[int],
        classes: Sequence[str],
    ) -> None:
        scores_arr = np.asarray(scores, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int32)
        classes_arr = np.asarray(classes, dtype=object)

        # Always fit a per-model global calibrator as fallback
        self.global_calibrators[model_name] = _ScoreCalibrator(self.method).fit(
            scores_arr, labels_arr
        )

        if not self.per_class:
            return

        for cls in sorted(set(classes)):
            mask = classes_arr == cls
            if int(np.sum(mask)) >= self.min_class_samples:
                self.class_calibrators[(model_name, cls)] = _ScoreCalibrator(self.method).fit(
                    scores_arr[mask], labels_arr[mask]
                )
            else:
                self.fallback_classes.append((model_name, cls))

    def transform_one(self, model_name: str, prompt_class: str, raw_score: float) -> float:
        cal = self.class_calibrators.get((model_name, prompt_class))
        if cal is None:
            cal = self.global_calibrators.get(model_name)
        if cal is None:
            return float(np.clip(raw_score, 0.0, 1.0))
        return float(cal.predict(np.array([raw_score]))[0])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "MultiModelCalibrator":
        with path.open("rb") as f:
            return pickle.load(f)
