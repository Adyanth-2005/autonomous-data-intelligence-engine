"""Safe automatic cleaning applied at ingestion, before profiling.

Only two fixes are applied automatically, because both are lossless in meaning:
  * exact duplicate rows are removed, and
  * spelling variants of the same category label ("West", "west ", "WEST") are merged
    into the most frequent spelling.
Everything else (missing values, outliers, negative amounts, future dates) is reported
by the quality module and left untouched. The raw table is kept next to the cleaned one,
so every count here can be re-checked with SQL.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from .facts import quote_ident, sql_literal

DIGIT_RE = re.compile(r"\d")


def normalise_label(v: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


@dataclass
class CleaningAction:
    action: str  # drop_exact_duplicates | standardise_labels
    column: str | None
    rows_affected: int
    mapping: dict[str, str] = field(default_factory=dict)
    verify_sql: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def raw_view(df: pd.DataFrame) -> pd.DataFrame:
    """The raw table exactly as stored: every value as text."""
    return df.astype("string")


def drop_exact_duplicates(df: pd.DataFrame, raw_table: str) -> tuple[pd.DataFrame, CleaningAction | None]:
    mask = raw_view(df).duplicated()
    n = int(mask.sum())
    if not n:
        return df, None
    sql = (f"SELECT (SELECT COUNT(*) FROM {quote_ident(raw_table)}) - "
           f"(SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {quote_ident(raw_table)})) AS value")
    return df.loc[~mask].reset_index(drop=True), CleaningAction("drop_exact_duplicates", None, n, verify_sql=sql)


def standardise_labels(df: pd.DataFrame, raw_table: str, max_unique: int = 1000
                       ) -> tuple[pd.DataFrame, list[CleaningAction]]:
    actions: list[CleaningAction] = []
    out = df
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        vc = s.dropna().astype(str).value_counts()
        if len(vc) < 2 or len(vc) > max_unique:
            continue
        # values with digits may be numbers, dates or codes: merging "1/12" and "11/2" would be wrong
        if sum(bool(DIGIT_RE.search(v)) for v in vc.index) > 0.2 * len(vc):
            continue
        keys = vc.index.map(normalise_label)
        frame = pd.DataFrame({"value": vc.index, "count": vc.values, "key": keys})
        mapping: dict[str, str] = {}
        for key, g in frame.groupby("key", sort=False):
            if key == "" or len(g) < 2:
                continue
            g = g.sort_values(["count", "value"], ascending=[False, True])
            canonical = g["value"].iloc[0]
            for v in g["value"].iloc[1:]:
                mapping[v] = canonical
        if not mapping:
            continue
        str_s = s.astype("string")
        changed = str_s.isin(list(mapping))
        n = int(changed.sum())
        if out is df:
            out = df.copy()
        out[col] = s.where(~changed.fillna(False).to_numpy(dtype=bool), str_s.map(mapping))
        values = ", ".join(sql_literal(v) for v in sorted(mapping))
        sql = (f"SELECT COUNT(*) AS value FROM (SELECT DISTINCT * FROM {quote_ident(raw_table)}) "
               f"WHERE {quote_ident(col)} IN ({values})")
        actions.append(CleaningAction("standardise_labels", col, n, mapping, sql))
    return out, actions


def clean_dataframe(df: pd.DataFrame, raw_table: str) -> tuple[pd.DataFrame, list[CleaningAction]]:
    actions: list[CleaningAction] = []
    df, dup = drop_exact_duplicates(df, raw_table)
    if dup:
        actions.append(dup)
    df, label_actions = standardise_labels(df, raw_table)
    actions += label_actions
    return df, actions
