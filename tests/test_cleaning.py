"""Automatic cleaning: only exact duplicates and spelling variants change, and every count re-checks with SQL."""
from __future__ import annotations

import duckdb
import pandas as pd

from dataintel.cleaning import clean_dataframe, drop_exact_duplicates, raw_view, standardise_labels


def run_sql(raw: pd.DataFrame, sql: str):
    con = duckdb.connect()
    con.register("t__raw", raw_view(raw))
    return con.execute(sql).fetchone()[0]


def test_exact_duplicates_are_dropped_counted_and_verifiable():
    df = pd.DataFrame({"a": [1, 1, 2, None, None], "b": ["x", "x", "y", None, None]})
    out, action = drop_exact_duplicates(df, "t__raw")
    assert len(out) == 3 and action.rows_affected == 2 and list(out.index) == [0, 1, 2]
    assert run_sql(df, action.verify_sql) == 2
    same, none = drop_exact_duplicates(out, "t__raw")
    assert none is None and same is out


def test_label_variants_merge_into_the_most_common_spelling():
    df = pd.DataFrame({"region": ["West"] * 5 + ["west "] * 2 + ["WEST", "East", "East", None],
                       "code": ["A1", "a1", "B2", "b2", "C3", "c3", "D4", "d4", "E5", "e5", "F6"]})
    out, actions = standardise_labels(df, "t__raw")
    assert out["region"].tolist()[:10] == ["West"] * 8 + ["East", "East"] and pd.isna(out["region"].iloc[10])
    (a,) = actions  # codes contain digits: never merged
    assert (a.column, a.rows_affected, a.mapping) == ("region", 3, {"west ": "West", "WEST": "West"})
    assert out["code"].tolist() == df["code"].tolist() and df["region"].iloc[5] == "west "  # input untouched
    assert run_sql(df, a.verify_sql) == 3


def test_ties_pick_a_stable_spelling_and_clean_columns_are_left_alone():
    out, actions = standardise_labels(pd.DataFrame({"c": ["b", "B", "x", "y"]}), "t__raw")
    assert actions[0].mapping == {"b": "B"} and out["c"].tolist() == ["B", "B", "x", "y"]
    clean = pd.DataFrame({"c": ["a", "b"], "n": [1, 2]})
    same, none = standardise_labels(clean, "t__raw")
    assert same is clean and none == []


def test_clean_dataframe_runs_both_steps():
    df = pd.DataFrame({"c": ["North", "north", "North", "South"], "v": [1, 2, 1, 3]})
    out, actions = clean_dataframe(df, "t__raw")
    assert [a.action for a in actions] == ["drop_exact_duplicates", "standardise_labels"]
    assert out["c"].tolist() == ["North", "North", "South"]


def test_retail_cleaning_counts_re_check_against_the_stored_raw_table(engine, ds_id):
    actions = {a["action"]: a for a in engine.cleaning(ds_id)}
    assert actions["drop_exact_duplicates"]["rows_affected"] == 6
    labels = actions["standardise_labels"]
    assert labels["column"] == "region" and labels["rows_affected"] == 5
    assert labels["mapping"] == {"north": "North", "NORTH ": "North"}
    for a in actions.values():
        assert engine.store.scalar(ds_id, a["verify_sql"]) == a["rows_affected"]
