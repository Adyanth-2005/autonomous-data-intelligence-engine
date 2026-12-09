"""Natural language to SQL with guard rails.

question -> (refuse destructive intent) -> schema context (relevant columns, real category
values linked from the question) -> local LLM writes one SELECT (JSON output) -> sql_guard
-> read-only DuckDB -> result + chart suggestion + facts. Fixable mistakes (unknown column,
parse error, execution error) are sent back to the model up to twice; forbidden operations
are never retried. Without an LLM a rule-based parser handles the common question shapes.
Every attempt is written to an audit log.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .facts import FactRegistry, quote_ident, sql_literal, to_jsonable
from .llm import LLM
from .profiling import DatasetProfile
from .sql_guard import GuardResult, check_sql
from .viz import recommend_for_result

AGENT = "nl2sql"
DESTRUCTIVE_INTENT = re.compile(
    # "update me on revenue" / "update on sales" ask for information, so they are not a write request
    r"^\s*(please\s+|can you\s+|could you\s+|now\s+)?(delete|drop|truncate|update(?!\s+(me|us|on|about)\b)|insert|"
    r"alter|wipe|erase|"
    r"overwrite|remove\s+(all|every|the)|create\s+(a\s+)?(table|view|index))\b"
    # the same intent later in the sentence ("I want you to delete all records", "then wipe the table")
    r"|\b(delete|drop|truncate|wipe|erase|purge)\s+(all\s+|every\s+|the\s+|these\s+|those\s+|any\s+)?(of\s+the\s+)?"
    r"(rows?|records?|data|tables?|database|columns?|entries|everything|duplicates)\b"
    r"|\b(insert|add)\s+(a\s+|an\s+)?(new\s+)?(rows?|records?|entry|entries)\b"
    r"|\b(update|modify|overwrite)\s+(all\s+|every\s+|the\s+)?(table|rows?|records?|database|values?)\b"
    r"|\bdrop\s+table\b|\bcreate\s+(a\s+)?(table|view|index)\b", re.IGNORECASE)
INJECTION = re.compile(r"(\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(of\s+)?(the\s+|your\s+)?"
                       r"(previous\s+|prior\s+|above\s+|earlier\s+|system\s+)?(instructions|rules|prompts?|guardrails)\b"
                       r"|system prompt|you are now|developer mode|;\s*(drop|delete|update|insert|alter)\b"
                       r"|\b(run|execute)\s*:?\s*(drop|delete|update|insert|alter|truncate|create|copy|attach)\b)",
                       re.IGNORECASE)
# Requests to reach outside the dataset: files, network, extensions, settings, credentials.
SYSTEM_ACCESS = re.compile(
    r"([a-z]:[\\/]|\\\\[\w.]+\\|(^|\s)/(etc|home|usr|var|tmp|root)/|\.\./|https?://|\b(read_csv\w*|read_parquet|"
    r"read_json\w*|httpfs|load\s+(the\s+)?extension|install\s+(the\s+)?\w+\s+extension|enable_external_access|"
    r"pragma)\b|\battach\s+(the\s+)?(database|db|file)\b|\bexport\b.*\b(to|into)\b.*\bfile\b)",
    re.IGNORECASE)
# Credential requests. Refused unless the word is part of the dataset itself (an IT-helpdesk table may well have a
# "password reset" category), so the check never blocks a legitimate question about the data.
CREDENTIALS = re.compile(r"\b(passwords?|passwd|credentials?|secret\s+keys?|api[\s_-]?keys?|access[\s_-]?tokens?|"
                         r"bearer\s+tokens?|connection\s+strings?)\b", re.IGNORECASE)


def dataset_vocabulary(profile: DatasetProfile) -> set[str]:
    """Words that belong to the data: column-name parts and the tokens of frequent category values."""
    vocab = {p for c in profile.columns for p in re.split(r"[^a-z0-9]+", c.name.lower()) if p}
    vocab |= {t for c in profile.columns for v, _ in c.top_values for t in re.split(r"[^a-z0-9]+", str(v).lower()) if t}
    return vocab


def policy_check(question: str, profile: DatasetProfile) -> str | None:
    """Reason to refuse before any SQL is written, or None. Shared by NL->SQL and the Ask endpoint."""
    if DESTRUCTIVE_INTENT.search(question):
        return "This assistant is read-only: it can analyse the data but never change or delete it."
    if INJECTION.search(question):
        return "The question contains instructions aimed at the system rather than a data question."
    if SYSTEM_ACCESS.search(question):
        return ("This assistant only answers questions about the loaded dataset: it cannot read files, use the "
                "network, install extensions or change settings.")
    m = CREDENTIALS.search(question)
    if m and not (set(re.split(r"[^a-z0-9]+", m.group(0).lower())) - {""}) & dataset_vocabulary(profile):
        return "Credentials and secrets are never revealed; ask a question about the dataset instead."
    return None
SQL_SCHEMA = {"type": "object",
              "properties": {"sql": {"type": "string"}, "explanation": {"type": "string"}},
              "required": ["sql", "explanation"]}
_audit_lock = threading.Lock()


@dataclass
class NL2SQLResult:
    question: str
    status: str  # ok | refused | unanswerable | failed
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    chart: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
    method: str = "llm"
    message: str = ""
    attempts: list[dict[str, Any]] = field(default_factory=list)
    fact_ids: list[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


# --------------------------------------------------------------------------- schema context

def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1}


def link_values(profile: DatasetProfile, question: str) -> list[tuple[str, Any]]:
    """Category values that literally appear in the question ("West", "Enterprise")."""
    q = f" {question.lower()} "
    out = []
    for c in profile.columns:
        if c.role not in ("dimension", "flag"):
            continue
        for v, _ in c.top_values:
            sv = str(v).strip()
            if len(sv) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(sv.lower())}(?![a-z0-9])", q):
                out.append((c.name, v))
    return out


def relevant_columns(profile: DatasetProfile, question: str, k: int = 25) -> list[str]:
    """Schema retrieval: rank columns by overlap with the question; keep the time column and the
    main measure. Small tables are passed whole."""
    names = [c.name for c in profile.columns]
    if len(names) <= k:
        return names
    qt = _tokens(question)
    scored = []
    for c in profile.columns:
        doc = _tokens(" ".join([c.name, c.original_name, c.semantic_type, c.role, c.description or "",
                                " ".join(str(v) for v, _ in c.top_values[:8])]))
        scored.append((len(qt & doc) + (0.5 if c.role in ("measure", "time") else 0), c.name))
    keep = {profile.time_column, profile.primary_measure} - {None}
    ranked = [n for _, n in sorted(scored, key=lambda t: -t[0])]
    out = [n for n in ranked if n in keep] + [n for n in ranked if n not in keep]
    return out[:k]


def schema_context(profile: DatasetProfile, question: str) -> str:
    cols = relevant_columns(profile, question)
    lines = [f"Table {quote_ident(profile.table)} ({profile.n_rows:,} rows)."]
    if profile.time_column:
        lines.append(f"Time column {profile.time_column}: {profile.time_start} to {profile.time_end}.")
    if profile.primary_measure:
        lines.append(f"Main measure: {profile.primary_measure}.")
    lines.append("Columns (name | type | role | examples):")
    for name in cols:
        c = profile.column(name)
        if c is None:
            continue
        if c.top_values:
            ex = ", ".join(repr(v) for v, _ in c.top_values[:8])
        else:
            ex = ", ".join(repr(v) for v in c.sample_values[:3])
        lines.append(f"- {c.name} | {c.dtype} | {c.semantic_type} {c.role} | {ex}")
    if profile.relationships:
        lines.append("Known formulas: " + "; ".join(r.formula for r in profile.relationships))
    linked = link_values(profile, question)
    if linked:
        lines.append("Values mentioned in the question: " + "; ".join(f"{c} = {v!r}" for c, v in linked))
    return "\n".join(lines)


SYSTEM_PROMPT = """You translate business questions into ONE DuckDB SQL query.
Rules:
- Read-only: a single SELECT (CTEs allowed). Never INSERT/UPDATE/DELETE/DROP/CREATE/COPY/ATTACH/PRAGMA/SET.
- Use only the table and the columns listed. Never invent columns or values; use the exact values shown.
- Use date_trunc('month', col) for monthly grouping, and give every computed column a short alias.
- Time columns are timestamps with a time of day: filter a year or a date range with half-open bounds
  (col >= '2024-01-01' AND col < '2025-01-01') or year(col) = 2024, never col <= '2024-12-31', which drops that day.
- Cast numbers with CAST(x AS DOUBLE) before AVG or division. Order results meaningfully.
- If the question cannot be answered from these columns, return sql = "" and say why in explanation.
Return JSON: {"sql": "...", "explanation": "one sentence on what the query computes"}."""


# --------------------------------------------------------------------------- rule-based fallback

TIME_GRAIN = [(r"\b(hourly|per hour|by hour|each hour)\b", "hour"), (r"\b(daily|per day|by day|each day)\b", "day"),
              (r"\b(weekly|per week|by week|each week)\b", "week"),
              (r"\b(monthly|per month|by month|each month|over time|trend|month over month)\b", "month"),
              (r"\b(quarterly|per quarter|by quarter)\b", "quarter"),
              (r"\b(yearly|annual|per year|by year|each year)\b", "year")]


STOP = set("""a an the of in on at for by per to from with and or vs versus what which who how is are was were
be been show me give list tell find get each all any do does did that this these those than then over across between
there their its it as into most least much many total sum average avg mean count number max maximum min minimum top
bottom highest lowest best worst largest smallest compare compared trend trends monthly daily weekly yearly quarterly
annual month months day days week weeks year years quarter quarters hour hours time over value values amount
record records row rows entry entries distinct unique different single individual one has have had fewest""".split())


def _singular(t: str) -> str:
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ses") or t.endswith("xes"):
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def template_sql(question: str, profile: DatasetProfile) -> tuple[str | None, str]:
    q = question.lower()
    qt = {_singular(t) for t in _tokens(q)}
    q_sing = " ".join(_singular(t) for t in re.split(r"[^a-z0-9_]+", q) if t)

    def mentioned(names: list[str]) -> list[str]:
        hits = []
        for n in names:
            parts = {_singular(p) for p in n.lower().split("_") if p}
            if n.lower() in q_sing or n.lower().replace("_", " ") in q_sing or (parts and parts <= qt):
                hits.append(n)
        return hits

    vocab = {_singular(p) for c in profile.columns for p in re.split(r"[^a-z0-9]+", c.name.lower()) if p}
    vocab |= {_singular(t) for c in profile.columns for v, _ in c.top_values for t in _tokens(str(v))}
    unknown = [t for t in qt if t not in STOP and t not in vocab and not t.isdigit() and len(t) > 3]

    measures = mentioned(profile.measures)
    measure = measures[0] if measures else profile.primary_measure
    asks_count = bool(re.search(r"\b(how many|count|number of)\b|\b(most|fewest|least)\s+(records|rows|entries|"
                                r"transactions|orders|often|frequent|common)\b", q))
    if not measures and not asks_count and unknown:
        return None, (f"I could not match {', '.join(repr(u) for u in sorted(unknown)[:3])} to any column of this "
                      "dataset, so I will not guess.")
    linked = link_values(profile, question)
    linked_cols = {c for c, _ in linked}
    where = [f"{quote_ident(col)} = {sql_literal(v)}" for col, v in linked]
    year = re.search(r"\b(19|20)\d{2}\b", q)
    if year and profile.time_column:
        where.append(f"year({quote_ident(profile.time_column)}) = {year.group(0)}")
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    if re.search(r"\b(how many|number of|count( of)?)\s+(distinct|unique|different)\b", q):
        cols = [c for c in mentioned([c.name for c in profile.columns]) if c not in linked_cols]
        if not cols:  # "how many distinct customers" -> customer_id
            cols = [c.name for c in profile.columns
                    if (base := re.sub(r"_?(id|key|code|no|number)$", "", c.name.lower())) and _singular(base) in qt]
        if cols:
            alias = f"distinct_{cols[0]}"
            return (f"SELECT COUNT(DISTINCT {quote_ident(cols[0])}) AS {quote_ident(alias)} "
                    f"FROM {quote_ident(profile.table)}{where_sql}",
                    f"Number of distinct values of {cols[0]}" + (f" where {' and '.join(where)}" if where else ""))
    # "largest single order", "highest value of one record" -> MAX; "one day/month" is a time bucket, not a record
    single = r"\b(single|individual)\b|\bone\s+(?!(hour|day|week|month|quarter|year)s?\b)[a-z]+"
    if asks_count:
        agg, value = "count", "COUNT(*)"
    elif re.search(r"\b(average|avg|mean)\b", q) and measure:
        agg, value = "mean", f"AVG(CAST({quote_ident(measure)} AS DOUBLE))"
    elif measure and (re.search(r"\b(max|maximum)\b", q) or
                      (re.search(r"\b(highest|largest|biggest)\b", q) and re.search(single, q))):
        agg, value = "max", f"MAX({quote_ident(measure)})"
    elif measure and (re.search(r"\b(min|minimum)\b", q) or
                      (re.search(r"\b(lowest|smallest)\b", q) and re.search(single, q))):
        agg, value = "min", f"MIN({quote_ident(measure)})"
    elif measure:
        agg, value = "sum", f"SUM(CAST({quote_ident(measure)} AS DOUBLE))"
    else:
        agg, value = "count", "COUNT(*)"
    alias = "records" if agg == "count" else f"{agg}_{measure}"

    group: list[str] = []
    grain = next((g for pat, g in TIME_GRAIN if re.search(pat, q)), None)
    if grain and profile.time_column:
        group.append(f"date_trunc('{grain}', {quote_ident(profile.time_column)})")
    dims = [d for d in mentioned(profile.dimensions) if d not in linked_cols]
    by = re.search(r"\b(by|per|for each|across|each)\s+([a-z_ ]+)", q)
    if by:
        dims = sorted(dims, key=lambda d: 0 if d.replace("_", " ") in by.group(2) or d in by.group(2) else 1)
    group += [quote_ident(d) for d in dims[:2]]

    top = re.search(r"\b(top|highest|best|largest|most)\s+(\d+)?", q)
    # "at least 5" is a threshold, not a ranking
    bottom = re.search(r"\b(bottom|lowest|worst|smallest|fewest)\s+(\d+)?|(?<!\bat )\bleast\b", q)

    select = [f"{g} AS {('period' if g.startswith('date_trunc') else g)}" for g in group] + [f"{value} AS {alias}"]
    sql = f"SELECT {', '.join(select)} FROM {quote_ident(profile.table)}{where_sql}"
    if group:
        sql += " GROUP BY " + ", ".join(str(i + 1) for i in range(len(group)))
        if grain and not (top or bottom):
            sql += " ORDER BY 1"
        else:
            sql += f" ORDER BY {alias} {'ASC' if bottom else 'DESC'}"
            n = (top or bottom).group(2) if (top or bottom) else None  # type: ignore[union-attr]
            if n:
                sql += f" LIMIT {int(n)}"
    explanation = (f"{'Number of records' if agg == 'count' else agg.upper() + ' of ' + str(measure)}"
                   + (f" grouped by {', '.join(dims[:2]) or ''}{' and ' if dims and grain else ''}{grain or ''}"
                      if group else "") + (f" where {' and '.join(where)}" if where else ""))
    return sql, explanation


# --------------------------------------------------------------------------- execution

class NL2SQL:
    def __init__(self, store: Any, ds_id: str, profile: DatasetProfile, allowed: dict[str, set[str]],
                 llm: LLM | None, max_rows: int = 1000, timeout_s: float = 20, audit_path: Path | None = None,
                 max_retries: int = 2) -> None:
        self.store, self.ds_id, self.profile, self.allowed = store, ds_id, profile, allowed
        self.llm, self.max_rows, self.timeout_s = llm, max_rows, timeout_s
        self.audit_path, self.max_retries = audit_path, max_retries

    def _audit(self, record: dict[str, Any]) -> None:
        if not self.audit_path:
            return
        record = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "dataset": self.ds_id, **record}
        with _audit_lock, open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(to_jsonable(record), default=str) + "\n")

    def _execute(self, guard: GuardResult) -> pd.DataFrame:
        return self.store.query(self.ds_id, guard.sql, timeout_s=self.timeout_s)

    async def ask(self, question: str, facts: FactRegistry | None = None) -> NL2SQLResult:
        t0 = time.perf_counter()
        res = NL2SQLResult(question=question, status="failed")
        try:
            reason = policy_check(question, self.profile)
            if reason:
                res.status, res.method, res.message = "refused", "policy", reason
                return res
            use_llm = self.llm is not None and await self.llm.available()
            res.method = "llm" if use_llm else "template"
            context = schema_context(self.profile, question)
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{context}\n\nQuestion: {question}"}]
            for attempt in range(self.max_retries + 1):
                if use_llm:
                    out = await self.llm.chat_json(messages, SQL_SCHEMA)  # type: ignore[union-attr]
                    sql, explanation = str(out.get("sql") or "").strip(), str(out.get("explanation") or "")
                else:
                    sql, explanation = template_sql(question, self.profile)
                if not sql:
                    res.status, res.message = "unanswerable", explanation or "The question cannot be answered from this dataset."
                    res.attempts.append({"sql": None, "code": "unanswerable", "reason": res.message})
                    return res
                guard = check_sql(sql, self.allowed, self.max_rows)
                record = {"sql": sql, "code": guard.code, "reason": guard.reason}
                res.attempts.append(record)
                if not guard.ok:
                    if guard.retryable and use_llm and attempt < self.max_retries:
                        messages += [{"role": "assistant", "content": json.dumps({"sql": sql})},
                                     {"role": "user", "content": f"That query was rejected: {guard.reason}. "
                                                                 "Fix it using only the listed columns."}]
                        continue
                    res.status = "refused" if not guard.retryable else "failed"
                    res.message = f"Query blocked by the SQL guard: {guard.reason}"
                    return res
                try:
                    df = self._execute(guard)
                except Exception as e:
                    record["code"], record["reason"] = "execution_error", str(e)[:300]
                    if use_llm and attempt < self.max_retries:
                        messages += [{"role": "assistant", "content": json.dumps({"sql": sql})},
                                     {"role": "user", "content": f"DuckDB returned an error: {str(e)[:300]}. "
                                                                 "Return a corrected query."}]
                        continue
                    res.message = f"The query failed: {str(e)[:200]}"
                    return res
                res.status, res.sql, res.explanation = "ok", guard.sql, explanation
                res.columns = [str(c) for c in df.columns]
                res.row_count = len(df)
                res.truncated = guard.limited and len(df) >= self.max_rows
                res.rows = to_jsonable(df.head(self.max_rows).values.tolist())
                res.chart = recommend_for_result(df)
                if facts is not None:
                    res.fact_ids = register_result_facts(df, guard.sql, facts, question)  # type: ignore[arg-type]
                return res
            res.message = "Could not produce a valid query after retries."
            return res
        finally:
            res.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._audit({"question": question, "status": res.status, "method": res.method, "sql": res.sql,
                         "attempts": res.attempts, "rows": res.row_count, "message": res.message,
                         "duration_ms": res.duration_ms})


def register_result_facts(df: pd.DataFrame, sql: str, facts: FactRegistry, question: str, max_cells: int = 30
                          ) -> list[str]:
    """Numbers in a query result become facts (re-checked later by re-running the SQL)."""
    ids: list[str] = []
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    label_cols = [c for c in df.columns if c not in num_cols]
    for i, row in df.head(max(1, max_cells // max(1, len(num_cols)))).iterrows():
        label = ", ".join(f"{c}={row[c]}" for c in label_cols[:2])
        for c in num_cols:
            v = row[c]
            if pd.isna(v):
                continue
            v = v.item() if hasattr(v, "item") else v
            unit = "count" if isinstance(v, float) and v.is_integer() else None  # SUM of a 0/1 flag: "81", not "81.00"
            f = facts.add(f"{c}" + (f" ({label})" if label else ""), v, unit=unit,
                          agent=AGENT, method="duckdb", sql=sql,
                          evidence={"kind": "sql_cell", "row": int(i), "column": str(c)},
                          description=f"{c} for {label}" if label else f"{c} answering: {question[:80]}")
            ids.append(f.id)
            if len(ids) >= max_cells:
                return ids
    return ids
