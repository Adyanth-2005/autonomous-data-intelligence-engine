"""SQL firewall: only one read-only SELECT over allow-listed tables/columns, always row-limited."""
from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from dataintel.sql_guard import MAX_SQL_CHARS, RED_TEAM, check_sql, red_team_queries

ALLOWED = {"sales": {"region", "revenue", "order_date", "quantity"}}


@pytest.mark.parametrize("name,sql", red_team_queries("sales", "revenue"), ids=[n for n, _ in RED_TEAM])
def test_every_red_team_query_is_blocked(name, sql):
    result = check_sql(sql, ALLOWED)
    assert not result.ok, f"{name} passed: {result.sql}"


def test_red_team_covers_the_attack_families():
    assert len(RED_TEAM) >= 55
    names = {n for n, _ in RED_TEAM}
    assert {"drop", "stacked", "attach", "copy_out", "read_csv", "getenv", "set_config", "select_into"} <= names


@pytest.mark.parametrize("sql", [
    "SELECT region, SUM(revenue) FROM sales GROUP BY region",
    "SELECT * FROM sales WHERE region = 'West' ORDER BY revenue DESC LIMIT 5",
    "WITH t AS (SELECT region, revenue FROM sales) SELECT region, AVG(revenue) AS avg_rev FROM t GROUP BY region",
    "SELECT region FROM sales UNION SELECT region FROM sales",
    "SELECT COUNT(DISTINCT region) AS n FROM sales",
    "SELECT year(order_date) AS y, SUM(revenue) FROM sales GROUP BY y",
    "SELECT s.region, s.quantity FROM sales AS s WHERE s.quantity > 3",
    "select region, revenue from SALES where revenue between 10 and 20",
])
def test_legitimate_analytics_queries_pass(sql):
    result = check_sql(sql, ALLOWED, max_rows=100)
    assert result.ok, result.reason
    assert result.tables == ["sales"] and "LIMIT" in result.sql.upper()


def test_row_limit_is_added_kept_or_capped():
    added = check_sql("SELECT * FROM sales", ALLOWED, max_rows=50)
    assert added.limited and added.sql.endswith("LIMIT 50")
    kept = check_sql("SELECT * FROM sales LIMIT 10", ALLOWED, max_rows=50)
    assert not kept.limited and kept.sql.endswith("LIMIT 10")
    capped = check_sql("SELECT * FROM sales LIMIT 5000", ALLOWED, max_rows=50)
    assert capped.limited and capped.sql.endswith("LIMIT 50")


def test_comments_are_dropped_from_the_regenerated_sql():
    result = check_sql("SELECT region /* hi */ FROM sales -- bye", ALLOWED)
    assert result.ok and "--" not in result.sql and "/*" not in result.sql


@pytest.mark.parametrize("sql,code,retryable", [
    ("", "empty", False),
    ("   ", "empty", False),
    ("SELECT 'abc", "parse_error", True),  # sqlglot TokenError: unterminated string
    ("SELECT * FROM sales WHERE region = 'West", "parse_error", True),
    ("revenue > 5", "not_a_query", True),
    ("CHECKPOINT", "forbidden_statement", False),
    ("VACUUM", "forbidden_statement", False),
    ("SELECT 1; SELECT 2", "multiple_statements", False),
    ("SELECT * FROM customers", "unknown_table", True),
    ("SELECT pasword FROM sales", "unknown_column", True),
    ("SELECT * FROM 'C:/x.csv'", "external_source", False),
    ("SELECT * FROM read_csv('x.csv')", "forbidden_function", False),
    ("SELECT * FROM sales LIMIT (SELECT 10)", "forbidden_statement", False),
    ("SELECT * INTO t2 FROM sales", "forbidden_statement", False),
    ("SELECT * FROM main.sales", "unknown_table", True),
])
def test_rejections_carry_a_code_and_say_whether_the_model_may_retry(sql, code, retryable):
    result = check_sql(sql, ALLOWED)
    assert (result.ok, result.code, result.retryable) == (False, code, retryable), result.reason


def test_too_long_queries_are_rejected():
    assert check_sql("SELECT " + "1," * MAX_SQL_CHARS + "1", ALLOWED).code == "too_long"


def test_suggestions_help_the_model_fix_names():
    assert "revenue" in check_sql("SELECT revenu FROM sales", ALLOWED).suggestions
    assert check_sql("SELECT * FROM sale", ALLOWED).suggestions == ["sales"]


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.text(max_size=300))
def test_fuzz_never_crashes_and_whatever_passes_is_a_limited_select(text):
    result = check_sql(text, ALLOWED, max_rows=10)
    if result.ok:
        head = result.sql.lstrip("( ").split(None, 1)[0].upper()
        assert head in ("SELECT", "WITH") and "LIMIT" in result.sql.upper()


WRITES = ["DROP TABLE sales", "DELETE FROM sales", "INSERT INTO sales VALUES (1)", "UPDATE sales SET revenue = 0",
          "COPY sales TO 'x.csv'", "ATTACH 'x.db'", "PRAGMA version", "SET threads = 1", "INSTALL httpfs",
          "LOAD httpfs", "CREATE TABLE x AS SELECT 1", "EXPORT DATABASE 'x'", "CALL pragma_version()"]


@settings(max_examples=200, deadline=None)
@given(prefix=st.sampled_from(["", "SELECT 1; ", "/* c */ ", "-- c\n", "  \n"]), attack=st.sampled_from(WRITES),
       suffix=st.sampled_from(["", ";", " -- tail", "; SELECT 1", ";;"]))
def test_fuzz_write_and_system_statements_never_pass(prefix, attack, suffix):
    assert not check_sql(prefix + attack + suffix, ALLOWED).ok
