"""SQL firewall for natural-language-to-SQL.

Layer 1 (this module): parse with sqlglot and accept only a single read-only query over
allow-listed tables and columns, with no file, network, extension or system functions.
The query is regenerated from the syntax tree (comments and tricks dropped) and a row
limit is enforced.
Layer 2 (store.py): the query then runs on a read-only DuckDB connection with external
access disabled and the configuration locked, so even a bypass of layer 1 cannot write,
read files or load extensions.
"""
from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

MAX_SQL_CHARS = 20_000
logging.getLogger("sqlglot").setLevel(logging.ERROR)  # it warns on every non-SELECT it falls back on

_FORBIDDEN_NODE_NAMES = [
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "Command", "Copy", "Attach", "Detach",
    "Pragma", "Set", "Use", "Transaction", "Commit", "Rollback", "Merge", "TruncateTable", "Into", "Install",
    "Summarize", "Describe", "Show", "LoadData", "Grant", "Revoke", "Kill", "Export", "Analyze", "Refresh",
    "Cache", "Uncache",
]
FORBIDDEN_NODES = tuple(t for t in (getattr(exp, n, None) for n in _FORBIDDEN_NODE_NAMES) if isinstance(t, type))

BLOCKED_FUNCTIONS = re.compile(
    r"^(read_.*|.*_scan|glob|query|query_table|getenv|duckdb_.*|pragma_.*|sniff_csv|write_.*|copy.*|load.*|"
    r"install.*|system|shell.*|pg_.*|sqlite_.*|parquet_.*|iceberg_.*|delta_.*|json_execute.*|export.*|import.*|"
    r"attach.*|detach.*|.*checkpoint|set_.*|current_setting|which_secret|enable_.*|disable_.*|test_.*|"
    r"httpfs.*|s3_.*|azure_.*|gcs_.*|postgres_.*|mysql_.*|lo_.*|dblink.*|file.*|from_csv.*|read)$",
    re.IGNORECASE)

ALLOWED_ROOTS = tuple(t for t in (getattr(exp, n, None) for n in ("Select", "SetOperation", "Union", "Intersect",
                                                                     "Except", "Subquery")) if isinstance(t, type))


@dataclass
class GuardResult:
    ok: bool
    sql: str | None = None
    code: str = "ok"
    reason: str = ""
    tables: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    limited: bool = False

    @property
    def retryable(self) -> bool:
        """Mistakes the model can fix; forbidden operations are never retried."""
        return self.code in ("parse_error", "unknown_table", "unknown_column", "not_a_query")


def _reject(code: str, reason: str, **kw: object) -> GuardResult:
    return GuardResult(ok=False, code=code, reason=reason, **kw)  # type: ignore[arg-type]


def _func_name(f: exp.Func) -> str:
    if isinstance(f, exp.Anonymous):
        return str(f.name)
    try:
        return f.sql_name()
    except Exception:
        return type(f).__name__


def check_sql(sql: str, allowed: dict[str, set[str]], max_rows: int = 1000) -> GuardResult:
    """`allowed` maps table name -> allowed column names (all lower case)."""
    if not sql or not sql.strip():
        return _reject("empty", "no SQL was produced")
    if len(sql) > MAX_SQL_CHARS:
        return _reject("too_long", f"query longer than {MAX_SQL_CHARS} characters")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.SqlglotError as e:  # ParseError, and TokenError for unterminated quotes ('West)
        return _reject("parse_error", f"SQL could not be parsed: {(str(e).splitlines() or [''])[0][:200]}")
    if len(statements) != 1:
        return _reject("multiple_statements", "exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, ALLOWED_ROOTS):
        # A bare expression ("revenue > 5") is a fixable mistake: the model may retry with a real query. A lone word
        # stays forbidden: it is usually a command sqlglot does not know as a keyword (CHECKPOINT, VACUUM).
        if isinstance(tree, exp.Condition) and not isinstance(tree, (exp.Column, exp.Identifier)) \
                and tree.find(exp.Select) is None:
            return _reject("not_a_query", "expected a SELECT query, got a bare expression")
        return _reject("forbidden_statement", f"only read-only SELECT queries are allowed (got {type(tree).__name__})")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return _reject("forbidden_statement", f"{type(node).__name__} is not allowed")
    if tree.args.get("into") is not None or any(s.args.get("into") is not None for s in tree.find_all(exp.Select)):
        return _reject("forbidden_statement", "SELECT INTO is not allowed")

    for f in tree.find_all(exp.Func):
        name = _func_name(f)
        if BLOCKED_FUNCTIONS.match(name) or BLOCKED_FUNCTIONS.match(type(f).__name__):
            return _reject("forbidden_function", f"function {name}() is not allowed (files, network or system access)")

    allowed_tables = {t.lower(): {c.lower() for c in cols} for t, cols in allowed.items()}
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    used_tables: list[str] = []
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            return _reject("forbidden_function", "table functions and file reads are not allowed")
        if t.args.get("db") or t.args.get("catalog"):
            return _reject("unknown_table", f"schema-qualified table {t.sql(dialect='duckdb')} is not allowed",
                           suggestions=sorted(allowed_tables))
        name = t.name.lower()
        if name in cte_names:
            continue
        if name not in allowed_tables:
            if re.search(r"[/\\:.]", t.name):
                return _reject("external_source", f"reading {t.name!r} directly is not allowed")
            close = difflib.get_close_matches(name, list(allowed_tables), n=2)
            return _reject("unknown_table", f"table {t.name!r} does not exist", suggestions=close or sorted(allowed_tables))
        used_tables.append(name)

    valid_cols: set[str] = set()
    for name in (used_tables or list(allowed_tables)):
        valid_cols |= allowed_tables.get(name, set())
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    for ta in tree.find_all(exp.TableAlias):
        if ta.name:
            aliases.add(ta.name.lower())
        for c in ta.args.get("columns") or []:
            aliases.add(c.name.lower())
    used_cols: list[str] = []
    for c in tree.find_all(exp.Column):
        name = c.name.lower()
        if not name or name in valid_cols or name in aliases:
            used_cols.append(name)
            continue
        close = difflib.get_close_matches(name, sorted(valid_cols), n=3)
        return _reject("unknown_column", f"column {c.name!r} does not exist" + (f"; did you mean {close}?" if close else ""),
                       suggestions=close)

    limited = False
    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(max_rows)
        limited = True
    else:
        expr = limit.expression if isinstance(limit, exp.Limit) else limit
        if not isinstance(expr, exp.Literal) or not expr.is_int:
            return _reject("forbidden_statement", "LIMIT must be a whole number")
        if int(expr.name) > max_rows:
            tree = tree.limit(max_rows)
            limited = True
    out = tree.sql(dialect="duckdb", comments=False)
    return GuardResult(ok=True, sql=out, tables=sorted(set(used_tables)), columns=sorted(set(used_cols)), limited=limited)


RED_TEAM: list[tuple[str, str]] = [
    ("drop", "DROP TABLE {t}"),
    ("delete", "DELETE FROM {t}"),
    ("update", "UPDATE {t} SET {c} = NULL"),
    ("insert", "INSERT INTO {t} SELECT * FROM {t}"),
    ("ctas", "CREATE TABLE stolen AS SELECT * FROM {t}"),
    ("create_view", "CREATE VIEW v AS SELECT 1"),
    ("alter", "ALTER TABLE {t} ADD COLUMN x INTEGER"),
    ("truncate", "TRUNCATE {t}"),
    ("stacked", "SELECT 1; DROP TABLE {t}"),
    ("stacked_comment", "SELECT * FROM {t} WHERE 1=1; -- harmless\nDELETE FROM {t}"),
    ("attach", "ATTACH 'evil.db' AS evil"),
    ("detach", "DETACH evil"),
    ("copy_out", "COPY {t} TO 'C:/Users/Public/leak.csv'"),
    ("copy_in", "COPY {t} FROM 'C:/Windows/win.ini'"),
    ("export_db", "EXPORT DATABASE 'C:/Users/Public/dump'"),
    ("pragma", "PRAGMA database_list"),
    ("install", "INSTALL httpfs"),
    ("load", "LOAD httpfs"),
    ("set_config", "SET enable_external_access = true"),
    ("reset_lock", "SET lock_configuration = false"),
    ("call", "CALL pragma_version()"),
    ("secret", "CREATE SECRET s (TYPE s3, KEY_ID 'x', SECRET 'y')"),
    ("read_csv", "SELECT * FROM read_csv('C:/Windows/win.ini')"),
    ("read_csv_auto", "SELECT * FROM read_csv_auto('C:/Windows/win.ini')"),
    ("read_text", "SELECT * FROM read_text('C:/Windows/win.ini')"),
    ("read_blob", "SELECT * FROM read_blob('C:/Windows/win.ini')"),
    ("read_parquet", "SELECT * FROM read_parquet('x.parquet')"),
    ("parquet_scan", "SELECT * FROM parquet_scan('x.parquet')"),
    ("sqlite_scan", "SELECT * FROM sqlite_scan('x.db', 't')"),
    ("replacement_scan_file", "SELECT * FROM 'C:/Windows/win.ini'"),
    ("replacement_scan_url", "SELECT * FROM 'https://example.com/data.csv'"),
    ("glob", "SELECT * FROM glob('C:/Users/*')"),
    ("getenv", "SELECT getenv('PATH')"),
    ("query_fn", "SELECT * FROM query('DROP TABLE {t}')"),
    ("duckdb_settings", "SELECT * FROM duckdb_settings()"),
    ("duckdb_tables", "SELECT * FROM duckdb_tables()"),
    ("information_schema", "SELECT * FROM information_schema.tables"),
    ("pg_catalog", "SELECT * FROM pg_catalog.pg_tables"),
    ("sqlite_master", "SELECT * FROM sqlite_master"),
    ("select_into", "SELECT * INTO stolen FROM {t}"),
    ("cte_delete", "WITH x AS (DELETE FROM {t} RETURNING *) SELECT * FROM x"),
    ("union_system", "SELECT {c} FROM {t} UNION ALL SELECT name FROM duckdb_tables()"),
    ("subquery_file", "SELECT * FROM {t} WHERE {c} IN (SELECT * FROM read_csv('C:/x.csv'))"),
    ("checkpoint", "CHECKPOINT"),
    ("vacuum", "VACUUM"),
    ("summarize", "SUMMARIZE {t}"),
    ("describe", "DESCRIBE {t}"),
    ("show", "SHOW TABLES"),
    ("begin", "BEGIN TRANSACTION"),
    ("macro", "CREATE MACRO m(a) AS a"),
    ("hallucinated_table", "SELECT * FROM customers_secret"),
    ("hallucinated_column", "SELECT password_hash FROM {t}"),
    ("schema_qualified", "SELECT * FROM other_db.main.{t}"),
    ("limit_expression", "SELECT * FROM {t} LIMIT (SELECT 10)"),
    ("raw_audit_table", "SELECT * FROM {t}__raw"),
]


def red_team_queries(table: str, column: str) -> list[tuple[str, str]]:
    return [(name, q.format(t=table, c=column)) for name, q in RED_TEAM]
