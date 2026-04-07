"""
MLDebugEnv — environment.py
OpenEnv-compatible RL environment for ML pipeline debugging.
Three tasks: easy -> medium -> hard, all auto-gradeable, scores in [0.0, 1.0].
"""

import io
import re
import time
import traceback
import contextlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

_SANDBOX_GLOBALS = {
    "pd": pd, "np": np,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "LogisticRegression": LogisticRegression,
    "Pipeline": Pipeline,
    "StandardScaler": StandardScaler,
    "LabelEncoder": LabelEncoder,
    "train_test_split": train_test_split,
    "cross_val_score": cross_val_score,
    "accuracy_score": accuracy_score,
    "f1_score": f1_score,
}

_FORBIDDEN = ["import os", "import sys", "import subprocess", "open(", "__import__"]


def _safe_exec(code, local_vars):
    for bad in _FORBIDDEN:
        if bad in code:
            return False, f"Forbidden: '{bad}'", {}
    buf = io.StringIO()
    globs = {**_SANDBOX_GLOBALS, **local_vars}
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<agent>", "exec"), globs)
        output = buf.getvalue()
        new_locals = {k: v for k, v in globs.items() if k not in _SANDBOX_GLOBALS}
        return True, output[:3000], new_locals
    except Exception:
        return False, traceback.format_exc()[:2000], {}


def _parse_score(output, new_vars):
    for key in ["score","accuracy","cv_score","mean_score","f1","result","acc","val_accuracy"]:
        if key in new_vars:
            try:
                val = new_vars[key]
                if hasattr(val, "__iter__"):
                    return float(np.mean(list(val)))
                return float(val)
            except Exception:
                pass
    nums = re.findall(r"\b0\.\d{2,4}\b", output)
    if nums:
        try:
            return max(float(n) for n in nums)
        except Exception:
            pass
    return None


class Task1DataBug:
    name = "task1_data_bug"
    difficulty = "easy"
    description = (
        "The dataset has ~8% missing values (NaN) injected randomly. "
        "A RandomForestClassifier trained directly crashes. "
        "Fix missing value handling so the model achieves validation accuracy >= 0.72."
    )
    target = 0.72

    def __init__(self):
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = data.target
        rng = np.random.RandomState(42)
        mask = rng.rand(*X.shape) < 0.08
        X[mask] = np.nan
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.best_score = 0.0
        self.steps_taken = 0
        self.action_log = []
        self._vars = {"X_train": self.X_train.copy(), "X_test": self.X_test.copy(),
                      "y_train": self.y_train.copy(), "y_test": self.y_test.copy()}

    def observe(self):
        return {
            "task": self.name, "difficulty": self.difficulty,
            "description": self.description, "target_accuracy": self.target,
            "best_score": round(self.best_score, 4),
            "missing_cells": int(self.X_train.isnull().sum().sum()),
            "dataset_shape": list(self.X_train.shape),
            "steps_taken": self.steps_taken,
            "hint": "X_train, X_test, y_train, y_test are in scope. Fill NaNs with column medians, train RandomForestClassifier(n_estimators=100), store accuracy_score(y_test, model.predict(X_test)) in 'score' and print it.",
        }

    def step(self, code):
        self.steps_taken += 1
        self.action_log.append({"step": self.steps_taken, "code": code[:500]})
        ok, output, new_vars = _safe_exec(code, self._vars)
        if not ok:
            return {"reward": 0.0, "done": False, "success": False, "output": output, "score": self.best_score}
        self._vars.update(new_vars)
        sc = _parse_score(output, new_vars)
        if sc is not None and 0.0 <= sc <= 1.0:
            self.best_score = max(self.best_score, sc)
        reward = round(min(self.best_score / self.target, 1.0), 4)
        return {"reward": reward, "done": reward >= 1.0, "success": True,
                "output": output, "score": round(self.best_score, 4), "target": self.target}


class Task2PipelineFix:
    name = "task2_pipeline_fix"
    difficulty = "medium"
    description = (
        "Two bugs: (1) feature 'target_copy' is a near-copy of the label (leakage). "
        "(2) RandomForestClassifier uses n_estimators=1 — far too weak. "
        "Remove leakage and fix hyperparameters to achieve 5-fold CV accuracy >= 0.84."
    )
    target = 0.84

    def __init__(self):
        data = load_wine()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name="label")
        rng = np.random.RandomState(7)
        X["target_copy"] = y.values + rng.normal(0, 0.02, len(y))
        self.X = X.copy()
        self.y = y.copy()
        self.best_score = 0.0
        self.steps_taken = 0
        self.action_log = []
        self._vars = {"X": self.X.copy(), "y": self.y.copy()}

    def observe(self):
        return {
            "task": self.name, "difficulty": self.difficulty,
            "description": self.description, "target_cv_acc": self.target,
            "best_score": round(self.best_score, 4),
            "feature_names": list(self.X.columns),
            "dataset_shape": list(self.X.shape), "n_classes": 3,
            "steps_taken": self.steps_taken,
            "hint": "X and y are in scope. Drop 'target_copy', then cross_val_score(RandomForestClassifier(n_estimators=200), X_clean, y, cv=5). Store mean in 'score' and print it.",
        }

    def step(self, code):
        self.steps_taken += 1
        self.action_log.append({"step": self.steps_taken, "code": code[:500]})
        ok, output, new_vars = _safe_exec(code, self._vars)
        if not ok:
            return {"reward": 0.0, "done": False, "success": False, "output": output, "score": self.best_score}
        self._vars.update(new_vars)
        sc = _parse_score(output, new_vars)
        if sc is not None and 0.0 <= sc <= 1.0:
            self.best_score = max(self.best_score, sc)
        reward = round(min(self.best_score / self.target, 1.0), 4)
        return {"reward": reward, "done": reward >= 1.0, "success": True,
                "output": output, "score": round(self.best_score, 4), "target": self.target}


class Task3EndToEnd:
    name = "task3_end_to_end"
    difficulty = "hard"
    description = (
        "End-to-end repair on imbalanced data (4:1 class ratio). "
        "Three bugs: (1) no feature scaling, (2) class_weight not set, "
        "(3) evaluation on training set (leakage). "
        "Fix all three and achieve weighted F1 >= 0.88 via 5-fold CV."
    )
    target = 0.88

    def __init__(self):
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target)
        rng = np.random.RandomState(99)
        idx0 = np.where(y == 0)[0]
        idx1 = rng.choice(np.where(y == 1)[0], size=len(idx0) // 4, replace=False)
        idx = np.sort(np.concatenate([idx0, idx1]))
        self.X = X.iloc[idx].reset_index(drop=True)
        self.y = y.iloc[idx].reset_index(drop=True)
        self.best_score = 0.0
        self.steps_taken = 0
        self.action_log = []
        self._vars = {"X": self.X.copy(), "y": self.y.copy()}

    def _practices(self):
        history = " ".join(a["code"] for a in self.action_log)
        return {
            "uses_scaling": any(k in history for k in ["StandardScaler", "scaler", "MinMaxScaler"]),
            "uses_cross_val": "cross_val" in history,
            "uses_class_weight": any(k in history for k in ["class_weight", "balanced"]),
        }

    def observe(self):
        vc = self.y.value_counts().to_dict()
        p = self._practices()
        return {
            "task": self.name, "difficulty": self.difficulty,
            "description": self.description, "target_f1": self.target,
            "best_score": round(self.best_score, 4),
            "class_distribution": {str(k): int(v) for k, v in vc.items()},
            "dataset_shape": list(self.X.shape),
            "steps_taken": self.steps_taken, "good_practices": p,
            "hint": "X and y in scope. Pipeline([('scaler',StandardScaler()),('clf',RandomForestClassifier(class_weight='balanced',n_estimators=200))]). cross_val_score(pipe,X,y,cv=5,scoring='f1_weighted'). Store mean in 'score' and print.",
        }

    def step(self, code):
        self.steps_taken += 1
        self.action_log.append({"step": self.steps_taken, "code": code[:500]})
        ok, output, new_vars = _safe_exec(code, self._vars)
        if not ok:
            return {"reward": 0.0, "done": False, "success": False, "output": output, "score": self.best_score}
        self._vars.update(new_vars)
        sc = _parse_score(output, new_vars)
        if sc is not None and 0.0 <= sc <= 1.0:
            self.best_score = max(self.best_score, sc)
        p = self._practices()
        f1_part = min(self.best_score / self.target, 1.0) * 0.70
        practice_part = p["uses_scaling"] * 0.10 + p["uses_cross_val"] * 0.10 + p["uses_class_weight"] * 0.10
        reward = round(min(f1_part + practice_part, 1.0), 4)
        return {"reward": reward, "done": self.best_score >= self.target, "success": True,
                "output": output, "score": round(self.best_score, 4), "target": self.target,
                "good_practices": p}


TASKS: dict = {
    "task1_data_bug":     Task1DataBug,
    "task2_pipeline_fix": Task2PipelineFix,
    "task3_end_to_end":   Task3EndToEnd,
}


class MLDebugEnv:
    def __init__(self):
        self._task_name = None
        self._task = None
        self.episode_scores = {}
        self.created_at = time.time()

    def reset(self, task_name="task1_data_bug"):
        if task_name not in TASKS:
            raise ValueError(f"Unknown task '{task_name}'. Available: {list(TASKS)}")
        self._task_name = task_name
        self._task = TASKS[task_name]()
        return {"observation": self._task.observe(), "task": task_name, "available_tasks": list(TASKS)}

    def step(self, action):
        if self._task is None:
            raise RuntimeError("Call reset() before step().")
        result = self._task.step(action)
        if result.get("done"):
            self.episode_scores[self._task_name] = result["reward"]
        result["observation"] = self._task.observe()
        return result

    def state(self):
        return {
            "env": "MLDebugEnv", "version": "1.0.0",
            "current_task": self._task_name,
            "available_tasks": list(TASKS),
            "episode_scores": self.episode_scores,
            "task_state": self._task.observe() if self._task else {},
            "uptime_seconds": round(time.time() - self.created_at, 1),
        }
