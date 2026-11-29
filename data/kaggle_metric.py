"""Kaggle custom metric: mean per-slot set micro-F1."""
import json

import pandas as pd


class ParticipantVisibleError(Exception):
    pass


SLOTS = (
    "colors", "materials", "length", "size", "category", "pattern",
    "occasion", "season", "brand", "heel", "fit",
)


def _parse_list(val, col: str):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        raise ParticipantVisibleError(f"empty {col}")
    if isinstance(val, list):
        return frozenset(str(x) for x in val)
    s = str(val).strip()
    try:
        xs = json.loads(s)
    except json.JSONDecodeError:
        raise ParticipantVisibleError(f"{col} must be a JSON list")
    if not isinstance(xs, list):
        raise ParticipantVisibleError(f"{col} must be a JSON list")
    return frozenset(str(x) for x in xs)


def _slot_f1(gold, pred) -> float:
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    if tp + fp + fn == 0:
        return 1.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
) -> float:
    """Mean of per-slot set micro-F1 over all slots in SLOTS.

    JSON lists in cells; order does not matter. Empty lists are valid.
    """
    if row_id_column_name not in solution.columns:
        raise ParticipantVisibleError(f"solution missing {row_id_column_name}")
    if row_id_column_name not in submission.columns:
        raise ParticipantVisibleError(f"submission missing {row_id_column_name}")
    for col in SLOTS:
        if col not in submission.columns:
            raise ParticipantVisibleError(f"submission missing {col}")

    sol = solution.set_index(row_id_column_name)
    sub = submission.set_index(row_id_column_name)
    if sub.index.duplicated().any():
        raise ParticipantVisibleError("duplicate ids in submission")
    try:
        sub = sub.reindex(sol.index)
    except Exception:
        raise ParticipantVisibleError("could not align submission ids to solution")
    if sub.isna().any().any():
        raise ParticipantVisibleError("missing predictions for some ids")

    if len(sol.index) == 0:
        return 0.0
    f1s = []
    for col in SLOTS:
        gold = [_parse_list(sol.at[idx, col], col) for idx in sol.index]
        pred = [_parse_list(sub.at[idx, col], col) for idx in sol.index]
        f1s.append(_slot_f1(gold, pred))
    return float(sum(f1s) / len(f1s))
