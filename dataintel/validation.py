"""Independent validation.

1. Fact verification: every number is recomputed by a *different* path than the one that
   produced it (DuckDB fact -> pandas, pandas fact -> DuckDB SQL, model fact -> refit or
   recompute from its evidence, derived fact -> re-derived from verified inputs).
2. Narrative checks: placeholders must exist, raw numbers the LLM typed are matched to facts
   or removed, causal wording is softened, and "rose"/"fell" must agree with the sign of
   the number in the same sentence.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .facts import PLACEHOLDER_RE, Fact, FactRegistry, compute_derived, format_value, values_match
from .profiling import DatasetProfile

Query = Callable[[str], pd.DataFrame]


class NotVerifiable(Exception):
    pass


@dataclass
class FactCheck:
    fact_id: str
    name: str
    verified: bool | None
    value: Any
    recomputed: Any
    how: str
    note: str = ""


@dataclass
class ValidationSummary:
    checked: int
    verified: int
    failed: int
    not_verifiable: int
    numeric_accuracy_pct: float
    coverage_pct: float
    failures: list[FactCheck] = field(default_factory=list)
    by_method: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failures"] = [asdict(f) for f in self.failures[:50]]
        return d


# --------------------------------------------------------------------------- fact recomputation

def _scalar(df: pd.DataFrame) -> Any:
    if df.empty:
        return None
    v = df.iloc[0, 0]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") and not isinstance(v, pd.Timestamp) else v


def _metric(kind: str, actual: np.ndarray, pred: np.ndarray) -> float:
    from .forecasting import mae, rmse, smape

    return {"mae": mae, "rmse": rmse, "smape": smape}[kind](actual, pred)


def recompute(fact: Fact, facts: FactRegistry, df: pd.DataFrame, query: Query, profile: DatasetProfile | None
              ) -> tuple[Any, str]:
    ev = fact.evidence or {}
    if fact.method == "derived" and fact.derived:
        args = [facts.get(a) for a in fact.derived["args"]]
        if any(a is None for a in args):
            raise NotVerifiable("missing input fact")
        return compute_derived(fact.derived["op"], [a.value for a in args]), "re-derived from its input facts"  # type: ignore[union-attr]
    if fact.method == "duckdb":
        if fact.spec is not None:
            return fact.spec.eval_pandas(df), "recomputed independently in pandas"
        if ev.get("kind") == "sql_cell" and fact.sql:
            res = query(fact.sql)
            return res.iloc[int(ev["row"])][ev["column"]], "re-executed the SQL query"
        if fact.verify_sql:
            return _scalar(query(fact.verify_sql)), "re-executed verification SQL"
    if fact.method == "pandas":
        if fact.spec is not None and fact.table:
            return _scalar(query(fact.spec.to_sql(fact.table))), "recomputed independently in DuckDB SQL"
        if fact.verify_sql:
            return _scalar(query(fact.verify_sql)), "recomputed independently in DuckDB SQL"
    if fact.method == "model":
        kind = ev.get("kind")
        if kind == "metric":
            return _metric(ev["metric"], np.asarray(ev["actual"], float), np.asarray(ev["pred"], float)), \
                f"recomputed {ev['metric'].upper()} from the stored backtest predictions"
        if kind == "sum":
            return float(np.sum(ev["values"])), "re-summed the stored values"
        if kind == "weighted_sum":
            return float(np.dot(ev["weights"], ev["values"])), "recomputed the weighted score"
        if kind == "median":
            return float(np.median(ev["values"])), "recomputed the bootstrap median"
        if kind == "count":
            return len(ev["values"]), "re-counted"
        if kind == "argmin":
            scores = {k: v for k, v in ev["scores"].items() if v is not None}
            return min(scores, key=lambda k: scores[k]), "re-ranked the models by backtest error"
        if kind == "r2":
            a, p = np.asarray(ev["actual"], float), np.asarray(ev["pred"], float)
            return float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2)), "recomputed R² from holdout predictions"
        if kind == "auc":
            from .anomaly_xai import weighted_auc

            return weighted_auc(ev["labels"], ev["scores"], ev["weights"]), \
                "recomputed the AUC by ranks from the stored out-of-fold predictions"
        if kind == "attribution_share":
            values = {k: float(v) for k, v in ev["values"].items()}
            return values[ev["key"]] / sum(values.values()) * 100, "re-derived the share from the stored SHAP attributions"
        if kind in ("mann_kendall", "mann_kendall_p"):
            from .timeseries import mann_kendall

            tr = mann_kendall(ev["values"])
            return (tr.direction if kind == "mann_kendall" else tr.p_value), "re-ran the Mann-Kendall test"
        if kind == "stl_expected" and profile is not None:
            from .anomaly import expected_values, is_intermittent
            from .timeseries import build_series

            s = build_series(query, profile, ev.get("measure"), ev.get("agg", "sum"))
            if s is None:
                raise NotVerifiable("series unavailable")
            exp = expected_values(s.values, s.season_length)
            how = "recomputed its seasonal average (zero in most periods)" if is_intermittent(s.values) else "refit STL"
            return float(exp.loc[pd.Timestamp(ev["period"])]), f"rebuilt the series from SQL and {how}"
        if kind == "stl_z" and profile is not None:
            from .anomaly import is_intermittent, series_z
            from .timeseries import build_series

            s = build_series(query, profile, ev.get("measure"), ev.get("agg", "sum"))
            if s is None:
                raise NotVerifiable("series unavailable")
            _, z = series_z(s.values, s.season_length, s.counts, bool(ev.get("rate")))
            how = "recomputed its seasonal average" if is_intermittent(s.values) else "refit STL"
            return float(z.loc[pd.Timestamp(ev["period"])]), f"rebuilt the series from SQL, {how}, recomputed z"
        if kind == "volume_value_split" and profile is not None:
            from .anomaly import volume_value_split

            dec = volume_value_split(query, profile, ev["measure"], pd.Timestamp(ev["period"]),
                                     [pd.Timestamp(b) for b in ev.get("base_periods", [])])
            if not dec:
                raise NotVerifiable("decomposition not reproduced")
            return dec[ev["key"]], "re-ran the volume/value decomposition queries"
        if kind == "driver_share" and profile is not None:
            from .anomaly import explain_drivers

            drivers = explain_drivers(query, profile, ev.get("measure"), ev.get("agg", "sum"), pd.Timestamp(ev["period"]),
                                      [pd.Timestamp(b) for b in ev.get("base_periods", [])])
            for d in drivers:
                if d.dimension == ev["dimension"] and str(d.value) == str(ev["value"]):
                    return d.share_pct, "re-ran the driver attribution queries"
            raise NotVerifiable("driver not reproduced")
    raise NotVerifiable("no independent recomputation path")


def verify_facts(facts: FactRegistry, df: pd.DataFrame, query: Query, profile: DatasetProfile | None = None,
                 rel_tol: float = 1e-6, update: bool = True) -> ValidationSummary:
    checks: list[FactCheck] = []
    by_method: dict[str, dict[str, int]] = {}
    # derived facts last, so their inputs are already checked
    ordered = sorted(facts.all(), key=lambda f: f.method == "derived")
    for f in ordered:
        bucket = by_method.setdefault(f.method, {"verified": 0, "failed": 0, "not_verifiable": 0})
        try:
            value, how = recompute(f, facts, df, query, profile)
            if isinstance(f.value, str) or isinstance(value, str):
                ok = str(f.value) == str(value)
            else:
                ok = values_match(f.value, value, rel_tol=rel_tol, abs_tol=1e-6)
            if ok and f.method == "derived" and f.derived:
                ok = all((facts.get(a).verified is not False) for a in f.derived["args"])  # type: ignore[union-attr]
            check = FactCheck(f.id, f.name, ok, f.value, value, how)
        except NotVerifiable as e:
            check = FactCheck(f.id, f.name, None, f.value, None, "", str(e))
        except Exception as e:
            check = FactCheck(f.id, f.name, False, f.value, None, "", f"recomputation error: {e}")
        if update:
            f.verified = check.verified
            f.verification_note = check.how or check.note
        bucket["verified" if check.verified else ("not_verifiable" if check.verified is None else "failed")] += 1
        checks.append(check)
    ver = sum(c.verified is True for c in checks)
    fail = sum(c.verified is False for c in checks)
    nv = sum(c.verified is None for c in checks)
    return ValidationSummary(checked=len(checks), verified=ver, failed=fail, not_verifiable=nv,
                             numeric_accuracy_pct=round(100 * ver / max(1, ver + fail), 3),
                             coverage_pct=round(100 * (ver + fail) / max(1, len(checks)), 2),
                             failures=[c for c in checks if c.verified is False], by_method=by_method)


# --------------------------------------------------------------------------- narrative checks

# A number as written in prose: sign, currency, digits, decimals, then %, k/M/bn or a multiplier word.
# Not preceded by a letter, dot, colon or slash, so identifiers such as qwen3.6:27b or x86_64 are skipped.
_SUFFIX = r"%|percent\b|thousand\b|million\b|billion\b|trillion\b|[kKmMbB]n?\b"
NUM_RE = re.compile(r"(?<![\w.\[{:/-])[-+−]?[$€£₹]?\d[\d,]*(?:\.\d+)?(?:\s?(?:" + _SUFFIX + r"))?(?![\w}\]])")
# Dates, quarters and bare years are not claims. A "year" followed by %, a unit or more digits is a number.
DATE_RE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b|\b[Qq][1-4]\b"
                     r"|(?<![$€£₹\d,.])\b(?:19|20)\d{2}\b(?![,.]?\d|\s?(?:" + _SUFFIX + r"))")
_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "k": 1e3, "m": 1e6, "b": 1e9}
CITE_RE = re.compile(r"\[(?:C|F)\d+\]")
CAUSAL = [(re.compile(r"\bcaused by\b", re.I), "associated with"), (re.compile(r"\bbecause of\b", re.I), "alongside"),
          (re.compile(r"\bdue to\b", re.I), "coinciding with"), (re.compile(r"\bled to\b", re.I), "coincided with"),
          (re.compile(r"\bresulted in\b", re.I), "coincided with"), (re.compile(r"\bcaused\b", re.I), "coincided with")]
OVERCLAIM = re.compile(r"\b(will definitely|guaranteed|certainly will|proves that|always will)\b", re.I)
# Direction words. "up to 92%" (as much as), "follow-up", "set up", "drill down" and "break down" carry no direction.
UP = re.compile(r"\b(increase[sd]?|grew|grow(?:s|ing|th)?|rose|rise[sn]?|higher|jump(?:ed|s)?|spike[sd]?|gain(?:ed|s)?"
                r"|(?<!follow[- ])(?<!set[- ])(?<!back[- ])(?<!sign[- ])(?<!look[- ])up(?![- ]to\b|[- ]front\b))\b", re.I)
DOWN = re.compile(r"\b(decrease[sd]?|fell|fall(?:s|ing)?|drop(?:ped|s)?|declin(?:e|ed|es|ing)|lower|shrank|loss"
                  r"|(?<!break[- ])(?<!drill[- ])(?<!broken[- ])down)\b", re.I)


@dataclass
class NarrativeCheck:
    text: str  # cleaned, still with {{F#}} placeholders
    issues: list[dict[str, Any]]
    numeric_claims: int
    supported: int
    untagged_supported: int
    unsupported: int

    @property
    def unsupported_rate(self) -> float:
        return self.unsupported / self.numeric_claims if self.numeric_claims else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["unsupported_rate"] = round(self.unsupported_rate, 4)
        return d


def _split_token(tok: str) -> tuple[str, float, bool]:
    """'-$25.8M' -> ('-25.8', 1e6, False); '86.5%' -> ('86.5', 1.0, True)."""
    t = tok.strip().replace("−", "-")
    for ch in "$€£₹,":
        t = t.replace(ch, "")
    is_pct = bool(re.search(r"(%|percent)$", t))
    t = re.sub(r"\s*(%|percent)$", "", t)
    mult = 1.0
    m = re.match(r"^([-+]?\d+(?:\.\d+)?)\s*(thousand|million|billion|trillion|[kKmMbB]n?)$", t)
    if m:
        word = m.group(2).lower()
        t, mult = m.group(1), _MULT.get(word, _MULT.get(word[0], 1.0))
    return t, mult, is_pct


def _to_number(tok: str) -> float | None:
    t, mult, _ = _split_token(tok)
    try:
        return float(t) * mult
    except ValueError:
        return None


def numbers_in(text: str) -> set[float]:
    """Every number in a text, parsed exactly as the claim checker parses an answer (dates, bare years and [F#]/[C#]
    tags are skipped). Negative values also contribute their magnitude, so "fell 0.22" can quote "-0.22"."""
    out: set[float] = set()
    for m in NUM_RE.finditer(CITE_RE.sub(" ", DATE_RE.sub(" ", text))):
        x = _to_number(m.group(0))
        if x is not None:
            out |= {x, abs(x)}
    return out


def _precision(tok: str) -> float:
    """The rounding step implied by how a number was written.

    '203.73' -> 0.01, '25.8M' -> 100,000, '26M' -> 1,000,000, '25,770,000' -> 10,000, '5090' -> 10, '380' -> 1.
    Trailing zeros count as rounding only after at least 3 significant digits ('1,000' is taken as exact).
    """
    t, mult, _ = _split_token(tok)
    t = t.lstrip("+-")
    if "." in t:
        return mult * 10.0 ** -len(t.split(".", 1)[1])
    digits = t.lstrip("0") or "0"
    zeros = len(digits) - len(digits.rstrip("0"))
    return mult * (10.0 ** zeros if zeros and len(digits) - zeros >= 3 else 1.0)


def _match_fact(tok: str, x: float, facts: FactRegistry) -> tuple[Fact | None, bool]:
    """Find the fact this written number is a correct rounding of.

    The number must agree with the fact at the precision it was written ('25.8M' matches 25,769,773 but
    '25.7M' and '5090' vs 5,057 do not), and percentages only match percentage facts. Returns (fact, flipped);
    flipped means an unsigned number matched a negative fact ('fell 12.3%'), so the wording must carry the sign.
    """
    best: tuple[float, Fact, bool] | None = None
    for f in facts.all():
        err, flipped = _fact_error(tok, x, f)
        if err is not None and (best is None or err < best[0]):
            best = (err, f, flipped)
    return (best[1], best[2]) if best else (None, False)


def _fact_error(tok: str, x: float, f: Fact) -> tuple[float | None, bool]:
    """Distance between a written number and fact f, or None if it is not a correct rounding of it."""
    v = f.value
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None, False
    v = float(v)
    if not math.isfinite(v):
        return None, False
    _, _, is_pct = _split_token(tok)
    if f.unit == "fraction":  # a 0-1 rate shown as %: "13.5%" or "0.135" both refer to it
        v = v * 100 if is_pct else v
    elif (f.unit == "%") != is_pct:
        return None, False
    tol = _precision(tok) / 2 * (1 + 1e-9) + 1e-12
    signed = tok.strip()[:1] in "+-−"
    best: tuple[float | None, bool] = (None, False)
    for cand, flipped in ((v, False), (-v, True)) if (v < 0 and not signed and x > 0) else ((v, False),):
        err = abs(x - cand)
        if err <= tol and (best[0] is None or err < best[0]):
            best = (err, flipped)
    return best


# "101.8% {{F18}}" or "101.8% [F18]": a model that copies the evidence writes the value AND the reference
VALUE_THEN_REF = re.compile("(" + NUM_RE.pattern + r")\s*(?:\{\{(F\d+)\}\}|\[(F\d+)\])")
# words after which a bare [F18] stands for a value ("reached [F18]"), not a citation ("drove the spike [F18]")
VALUE_SLOT_RE = re.compile(r"(?:\b(?:of|at|to|was|were|is|are|be|been|reached|hit|by|from|about|around|nearly|"
                           r"approximately|roughly|only|just|total(?:led|ing|s)?|equals?|versus|vs\.?|than|"
                           r"expected|forecast|projected|estimated)|[=:(])\s*$", re.I)


def collapse_value_refs(text: str, facts: FactRegistry) -> str:
    """Resolve the ways a model mixes values and fact references, so each value is rendered once.

    1. "101.8% [F18]" / "101.8% {{F18}}": the value written right before its own reference -> "{{F18}}".
    2. Any other "[F18]" is a citation if F18's value already appears in the sentence (as {{F18}} or as a
       matching number) and is dropped; otherwise the model used it as a value slot -> "{{F18}}".
    """
    def sub(m: re.Match[str]) -> str:
        tok, fid = m.group(1), m.group(2) or m.group(3)
        f, x = facts.get(fid), _to_number(tok)
        if f is not None and x is not None and _fact_error(tok, x, f)[0] is not None:
            return "{{" + fid + "}}"
        # the reference cites a number that is NOT its value: keep the number alone, the checker flags it
        return tok if m.group(3) else m.group(0)
    text = VALUE_THEN_REF.sub(sub, text)

    parts = re.split(r"((?<=[.!?])\s+)", text)
    for i, sent in enumerate(parts):
        def tag(m: re.Match[str], sent: str = sent) -> str:
            fid = m.group(1)
            f = facts.get(fid)
            present = "{{" + fid + "}}" in sent or (f is not None and any(
                (x := _to_number(n.group(0))) is not None and _fact_error(n.group(0), x, f)[0] is not None
                for n in NUM_RE.finditer(sent)))
            if present or not VALUE_SLOT_RE.search(sent[:m.start()]):
                return ""  # a citation: the value is already there, or no value belongs in this position
            return "{{" + fid + "}}"
        sent = re.sub(r"\[(F\d+)\]", tag, sent)
        parts[i] = re.sub(r"[ \t]+([.,;:)])", r"\1", re.sub(r"[ \t]{2,}", " ", sent))
    return "".join(parts)


# Braces around anything with a digit. A well-formed {{F12}} is kept; a loosely written reference ({F12}, {{f12}},
# {{{F12}}}) is normalised; the number inside any other braced token ({{F28.3%}}, {{28.3%}}) is unwrapped. Otherwise
# such a token is neither a placeholder nor a number the scan can see (NUM_RE skips digits next to braces or letters)
# and would be published verbatim.
BRACED_RE = re.compile(r"\{+([^{}]*\d[^{}]*)\}+")


def normalise_refs(text: str) -> tuple[str, list[str]]:
    """Canonical {{F12}} references; the number in any other braced token is unwrapped so the claim check sees it.
    Returns the text and the malformed tokens."""
    malformed: list[str] = []

    def fix(m: re.Match[str]) -> str:
        if PLACEHOLDER_RE.fullmatch(m.group(0)):
            return m.group(0)
        malformed.append(m.group(0))
        inner = m.group(1).strip()
        ref = re.fullmatch(r"[Ff]\s*(\d+)", inner)
        return "{{F" + ref.group(1) + "}}" if ref else re.sub(r"^[Ff](?=[-+−]?\d)", "", inner)

    return BRACED_RE.sub(fix, text), malformed


def _is_change(f: Fact) -> bool:
    """Facts whose sign means up/down (changes, deviations), not levels or skill scores."""
    if f.derived and f.derived.get("op") in ("pct_change", "diff"):
        return True
    return f.unit == "%" and bool(re.search(r"change|deviation|delta|growth", f.name, re.I))


def check_narrative(text: str, facts: FactRegistry, allowed_numbers: set[float] | None = None, *,
                    wording: bool = True) -> NarrativeCheck:
    """Check every number in a model-written text. wording=False leaves causal words and overclaims as written:
    the page guide explains how the interface works, where 'because' is about the page, not about the data."""
    issues: list[dict[str, Any]] = []
    allowed = set(allowed_numbers or set())
    text, malformed = normalise_refs(text)
    issues += [{"type": "malformed_reference", "detail": tok, "severity": "medium"} for tok in malformed]
    text = collapse_value_refs(text, facts)
    for fid in PLACEHOLDER_RE.findall(text):
        if fid not in facts:
            issues.append({"type": "unknown_fact", "detail": fid, "severity": "high"})
    text = PLACEHOLDER_RE.sub(lambda m: m.group(0) if m.group(1) in facts else "[unverified]", text)
    supported = len(PLACEHOLDER_RE.findall(text))
    untagged = unsupported = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal untagged, unsupported
        tok = m.group(0)
        x = _to_number(tok)
        if x is None:
            return tok
        if abs(x) <= 31 and float(x).is_integer() and "%" not in tok:  # counts such as "top 5", "3 models"
            return tok
        if x in allowed:
            return tok
        f, flipped = _match_fact(tok, x, facts)
        if f is not None and flipped:
            # "fell 12.3%" for a change of -12.3%: correct only if the wording says the value went down
            before = re.split(r"[.!?]\s", m.string[max(0, m.start() - 100):m.start()])[-1]
            if DOWN.search(before) and not UP.search(before):
                untagged += 1
                issues.append({"type": "untagged_number", "detail": f"{tok.strip()} = |{f.id}|", "severity": "low"})
                return tok
            unsupported += 1
            issues.append({"type": "direction_mismatch", "severity": "high",
                           "detail": f"{tok.strip()} matches {f.id} = {format_value(f.value, f.unit)} only if the text says it went down"})
            return "[unverified]"
        if f is not None:
            untagged += 1
            issues.append({"type": "untagged_number", "detail": f"{tok.strip()} -> {{{{{f.id}}}}}", "severity": "low"})
            return "{{" + f.id + "}}"
        unsupported += 1
        issues.append({"type": "unsupported_number", "detail": tok.strip(), "severity": "high"})
        return "[unverified]"

    # protect dates and citations, then scan numbers
    protected: dict[str, str] = {}

    def protect(m: re.Match[str]) -> str:
        key = chr(0xE000 + len(protected))  # a private-use character: contains no digits for NUM_RE to see
        protected[key] = m.group(0)
        return key

    work = PLACEHOLDER_RE.sub(protect, text)
    work = CITE_RE.sub(protect, work)
    work = DATE_RE.sub(protect, work)
    work = NUM_RE.sub(repl, work)
    for key, val in protected.items():
        work = work.replace(key, val)
    text = work

    for pat, safe in CAUSAL if wording else ():
        if pat.search(text):
            issues.append({"type": "causal_language", "detail": pat.pattern, "severity": "medium"})
            text = pat.sub(safe, text)
    if wording and OVERCLAIM.search(text):
        issues.append({"type": "overclaim", "detail": OVERCLAIM.search(text).group(0), "severity": "medium"})  # type: ignore[union-attr]
        text = OVERCLAIM.sub("is expected to", text)

    for sentence in re.split(r"(?<=[.!?])\s+", text):
        found = PLACEHOLDER_RE.findall(sentence)
        repeated = [i for i in set(found) if found.count(i) > 1]
        if repeated:
            issues.append({"type": "repeated_fact", "severity": "medium",
                           "detail": f"{repeated[0]} is used for two different quantities in: '{sentence[:120]}'"})

        ids = [i for i in PLACEHOLDER_RE.findall(sentence) if i in facts and _is_change(facts.get(i))]  # type: ignore[arg-type]
        if len(ids) != 1:
            continue
        v = facts.get(ids[0]).value  # type: ignore[union-attr]
        if not isinstance(v, (int, float)) or v == 0:
            continue
        up, down = bool(UP.search(sentence)), bool(DOWN.search(sentence))
        if (up and not down and v < 0) or (down and not up and v > 0):
            issues.append({"type": "direction_mismatch", "severity": "high",
                           "detail": f"'{sentence[:120]}' but {ids[0]} = {format_value(v, '%')}"})
    return NarrativeCheck(text=text, issues=issues, numeric_claims=supported + untagged + unsupported,
                          supported=supported, untagged_supported=untagged, unsupported=unsupported)


def publish(text: str, facts: FactRegistry) -> str:
    rendered, _ = facts.render(text)
    return BRACED_RE.sub("[unverified]", rendered)  # whatever path the text took, no reference syntax is published
