"""HTML, SVG and chart styling for the Streamlit UI: near-black glass, icy type, live panels and the agent circuit,
with a cinematic layer on top (violet light, a cloud horizon, serif italic accents, a split-flap board, ticket cards
and a glowing footer).

The page is Streamlit widgets plus pieces of HTML built here and shown with st.html, which sanitises them and runs
no scripts. The one script, ui/fx.js, is fixed text with no data in it (count-ups, reveal on scroll, a light that
follows the pointer, the split-flap letters). Every string that comes from data (dataset and column names, LLM-written
text) still goes through esc(), so a report can never add markup. Data identifiers are shown as words (net_amount ->
"Net amount") by human() and prose(); the API, SQL, audit log and fact registry keep the real names.
"""
from __future__ import annotations

import html
import math
import re
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

# Chart colours for marks on the dark glass cards: OKLCH lightness 0.48-0.70, chroma at least 0.10 and at least 3:1
# against the card, checked with the dataviz palette validator (dark mode, surface #090b12, adjacent pairs: every check
# passes). Handed out in this fixed order by ChartColours, one colour per thing shown. The old palette was pastel
# (too light, too little chroma) and every one-series chart took its first colour, so the charts read as one blue.
PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SURFACE = "#090b12"  # the glass card over the page: the colour of the gaps between filled marks
CRITICAL = "#dc3c3d"  # reserved for flags (anomalies), never a series colour
SEQUENTIAL = ["#0b1226", "#101c3d", "#16295a", "#1f3a7a", "#2b4f98", "#3f68b3", "#5884c8", "#77a2db", "#a2c3ea",
              "#d8ecf8"]
TONE = {"critical": "rose", "high": "rose", "warning": "amber", "medium": "amber", "low": "frost", "info": "frost"}
SHORT = {"profiling": "Profiling", "quality": "Quality", "bi": "BI & KPIs", "forecast": "Forecast",
         "anomalies": "Anomalies", "whatif": "What-if", "narrator": "Narrator", "validation": "Validator"}
FREQ_UNITS = {"h": "hours", "D": "days", "W-MON": "weeks", "MS": "months", "QS": "quarters", "YS": "years"}
WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten"}


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def count_word(n: int) -> str:
    return WORDS.get(n, str(n))


# --------------------------------------------------------------------------- display names

_ACRONYMS = {"id": "ID", "ids": "IDs", "sku": "SKU", "kpi": "KPI", "kpis": "KPIs", "usd": "USD", "eur": "EUR",
             "gbp": "GBP", "inr": "INR", "api": "API", "url": "URL", "sql": "SQL", "llm": "LLM", "gpu": "GPU",
             "cpu": "CPU", "csv": "CSV", "saas": "SaaS", "mrr": "MRR", "arr": "ARR", "ltv": "LTV", "cac": "CAC",
             "roi": "ROI", "nps": "NPS", "kwh": "kWh", "mwh": "MWh", "kw": "kW", "mw": "MW", "atm": "ATM", "icu": "ICU",
             "eta": "ETA", "vat": "VAT", "gst": "GST", "ip": "IP", "ets": "ETS", "arima": "ARIMA", "mae": "MAE",
             "rmse": "RMSE", "mase": "MASE", "smape": "sMAPE", "stl": "STL", "bm25": "BM25", "rrf": "RRF", "bi": "BI",
             "ai": "AI", "los": "LOS", "duckdb": "DuckDB"}
_EXPAND = {"txn": "transaction", "txns": "transactions", "amt": "amount", "qty": "quantity", "avg": "average",
           "cnt": "count", "num": "number", "addr": "address", "desc": "description", "cust": "customer",
           "dept": "department", "emp": "employee", "mgr": "manager", "prod": "product", "yr": "year",
           "dob": "date of birth"}
_LAST = {"no": "number", "pct": "%", "dt": "date", "ts": "timestamp"}  # only as the last word, e.g. account_no
MODELS = {"ets": "ETS", "ensemble": "Ensemble", "chronos2": "Chronos-2", "chronos": "Chronos", "xgboost": "XGBoost",
          "seasonal_naive": "Seasonal naive", "seasonal-naive": "Seasonal naive", "naive": "Naive", "theta": "Theta",
          "arima": "ARIMA", "prophet": "Prophet", "lightgbm": "LightGBM", "drift": "Drift"}
SEVERITY = {"info": "Info", "warning": "Warning", "critical": "Critical", "high": "High", "medium": "Medium",
            "low": "Low"}
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SNAKE = re.compile(r"(?<![\w/.@-])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?![\w/@])")
_TERMS = re.compile(r"\b(ets|xgboost|chronos2|seasonal-naive|llm|sql|kpis?|stl|saas)\b")
_TERM = {"ets": "ETS", "xgboost": "XGBoost", "chronos2": "Chronos-2", "seasonal-naive": "seasonal naive",
         "llm": "LLM", "sql": "SQL", "kpi": "KPI", "kpis": "KPIs", "stl": "STL", "saas": "SaaS"}
_SENTENCE = re.compile(r"(^|[.!?]\s+)([a-z])")


def human(name: Any, cap: bool = True) -> str:
    """A data identifier as words: 'net_amount' -> 'Net amount', 'is_fraud' -> 'Fraud', 'TxnDate' -> 'Transaction
    date', 'saas_subscriptions' -> 'SaaS subscriptions'. For display only."""
    s = str(name or "").strip()
    if not s:
        return s
    words = [w for w in re.split(r"[_\s]+", _CAMEL.sub(" ", s)) if w]
    if len(words) > 1 and words[0].lower() == "is":  # is_fraud -> fraud: reads right in "fraud rate", "rate of fraud"
        words = words[1:]
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in _ACRONYMS:
            out.append(_ACRONYMS[lw])
        elif i and i == len(words) - 1 and lw in _LAST:
            out.append(_LAST[lw])
        elif lw in _EXPAND:
            out.append(_EXPAND[lw])
        elif re.fullmatch(r"q[1-4]", lw):
            out.append(lw.upper())
        elif w.isupper() and len(w) > 1 and not s.isupper():  # an acronym already in capitals, e.g. GDP_growth
            out.append(w)
        else:
            out.append(lw)
    text = " ".join(out)
    return text[0].upper() + text[1:] if cap and text[0].islower() else text


def prose(text: Any, cap: bool = False) -> str:
    """Free text with its snake_case names written as words; cap=True also starts every sentence with a capital."""
    s = _SNAKE.sub(lambda m: human(m[1], cap=False), str(text or ""))
    s = _TERMS.sub(lambda m: _TERM[m[1]], s)
    return _SENTENCE.sub(lambda m: m[1] + m[2].upper(), s) if cap else s


def model_name(model: Any) -> str:
    return MODELS.get(str(model or "").lower(), human(model))


def domain_label(domain: Any) -> str:
    """'saas / subscriptions' -> 'SaaS / subscriptions'."""
    parts = [p.strip() for p in str(domain or "").split("/") if p.strip()]
    return " / ".join(human(p, cap=i == 0) for i, p in enumerate(parts))


def title_html(name: Any) -> str:
    """A dataset name as a display title, its last word in the serif italic: 'Bank <em>transactions</em>'."""
    words = human(name).split(" ")
    if len(words) < 2:
        return esc(words[0])
    return f'{esc(" ".join(words[:-1]))} <em>{esc(words[-1])}</em>'


# --------------------------------------------------------------------------- numbers and facts

_NUM = re.compile(r"^(?P<pre>[^\d+\-]*?)(?P<num>[+\-]?\d[\d,]*(?:\.\d+)?)(?P<suf>.*)$", re.S)


def num(display: Any, cls: str = "") -> str:
    """A number that counts up when it scrolls into view (ui/fx.js). The final text is in the HTML itself."""
    text = "" if display is None else str(display)
    m = _NUM.match(text)
    if not m or len(m["suf"]) > 24:
        return f'<span class="{cls}">{esc(text)}</span>'
    raw = m["num"].replace(",", "")
    dec = len(raw.split(".", 1)[1]) if "." in raw else 0
    grp = 1 if "," in m["num"] else 0
    return (f'<span class="num {cls}" data-to="{esc(raw)}" data-dec="{dec}" data-grp="{grp}" '
            f'data-pre="{esc(m["pre"])}" data-suf="{esc(m["suf"])}">{esc(text)}</span>')


def fact(fid: str, f: dict[str, Any]) -> str:
    """A cited number: a chip that shows where it came from on hover or focus."""
    ok = bool(f.get("verified"))
    how = f.get("verification_note") or f.get("method") or ""
    tip = f"{fid} · {'verified' if ok else 'not verified'}" + (f" · {how}" if how else "")
    return (f'<span class="lx-fact{" ok" if ok else ""}" tabindex="0" data-tip="{esc(tip)}">'
            f'{esc(f.get("display"))}</span>')


_PH = re.compile(r"\{\{\s*(F\d+)\s*\}\}")


def cited(item: dict[str, Any] | None, facts: dict[str, Any]) -> str:
    """Narrative text with each cited number as a fact chip; the plain text when the template cannot be used."""
    item = item or {}
    tpl = prose(item.get("template") or "", cap=True)
    refs = list(_PH.finditer(tpl))
    if not refs or any(m[1] not in facts for m in refs):
        return esc(prose(item.get("text", ""), cap=True))
    out, pos = [], 0
    for m in refs:
        out.append(esc(tpl[pos:m.start()]))
        out.append(fact(m[1], facts[m[1]]))
        pos = m.end()
    out.append(esc(tpl[pos:]))
    return "".join(out)


def sources(fact_ids: list[str], facts: dict[str, Any], limit: int = 10) -> str:
    chips = [f'<span class="lx-src{" ok" if facts[f].get("verified") else ""}" '
             f'title="{esc(prose(facts[f].get("description") or facts[f].get("name"), cap=True))}"><b>{esc(f)}</b>'
             f'{esc(facts[f].get("display"))}</span>' for f in fact_ids if f in facts][:limit]
    return f'<div class="lx-srcs"><span>Sources</span>{"".join(chips)}</div>' if chips else ""


# --------------------------------------------------------------------------- navigation row and hero

EMBLEM = """<svg class="lx-emblem" viewBox="0 0 40 40" aria-hidden="true"><defs>
<linearGradient id="lxe" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#eef7fd"/>
<stop offset="1" stop-color="#6f93c4"/></linearGradient></defs>
<rect x="1" y="1" width="38" height="38" rx="11" fill="#0b0e1a" stroke="rgba(186,207,247,.2)"/>
<path d="M9 1.6h22" stroke="rgba(216,236,248,.55)"/>
<rect x="9.5" y="21" width="5" height="10" rx="1.6" fill="url(#lxe)" opacity=".5"/>
<rect x="17.5" y="15.5" width="5" height="15.5" rx="1.6" fill="url(#lxe)" opacity=".78"/>
<rect x="25.5" y="10" width="5" height="21" rx="1.6" fill="url(#lxe)"/>
<circle cx="28" cy="10" r="2.4" fill="#eef7fd"/></svg>"""


def brand(health: dict[str, Any] | None) -> str:
    version = f"v{health['version']}" if health and health.get("version") else ""
    return (f'<div class="lx-brand"><span class="nm">Data <em>Intelligence</em> Engine</span>'
            f'<span class="ver">{esc(version)}</span></div>')


def emblem() -> str:
    return f'<div class="lx-mark" title="Data Intelligence Engine">{EMBLEM}</div>'


def gpu_load(g: dict[str, Any]) -> tuple[str, str]:
    """('GPU idle' or 'GPU 63%', 'peak 86%' or ''). NVML's figure covers the last fraction of a second and the GPU
    works in bursts, so the API samples it five times a second and reports the peak of the last 10 s as well."""
    now = int(g.get("utilization_pct") or 0)
    peak = max(now, int(g.get("utilization_peak_pct") or 0))
    if peak <= 2:
        return "GPU <b>idle</b>", ""
    return f"GPU <b>{now}%</b>", (f"peak {peak}%" if peak > now else "")


def telemetry(health: dict[str, Any] | None, gpu: dict[str, Any] | None) -> str:
    """The live status capsule: model, GPU load and its recent peak, memory and temperature of the machine the demo
    runs on. Narrow screens drop the memory and temperature, and phones the model name while a peak is shown: the
    load and its peak stay on every screen, so a burst that has just ended never reads as an idle 0%."""
    if not health:
        return '<div class="lx-tele off"><i class="node rose"></i>API offline</div>'
    model = esc(health.get("llm_model")) if health.get("llm_available") else "LLM off"
    extra = []  # memory and temperature: left out on narrow screens
    g = (gpu or {}).get("gpu") or {}
    peak = ""
    if g.get("available"):
        load, peak = gpu_load(g)
        if g.get("memory_total_mb"):
            extra.append(f'{(g.get("memory_used_mb") or 0) / 1024:.1f}/{g["memory_total_mb"] / 1024:.0f} GB')
        if g.get("temperature_c") is not None:
            extra.append(f'{int(g["temperature_c"])}°C')
    else:
        load = "CUDA" if health.get("cuda") else "CPU"
    more = f'<span class="xtra"> · {" · ".join(extra)}</span>' if extra else ""
    tip = ("Live from the machine running this demo, refreshed every 5 seconds. GPU load is sampled five times a "
           "second: the GPU works while the language model writes or a search reranks, and rests in between. The "
           "memory is the models kept loaded so answers start at once.")
    return (f'<div class="lx-tele{" peaked" if peak else ""}" title="{tip}"><i class="node mint live"></i>'
            f'<span><span class="mdl">{model} · </span>{load}{f" · {peak}" if peak else ""}{more}</span></div>')


def hero(fan_html: str, n_agents: int) -> str:
    return f"""<section class="lx-hero">
<div class="lx-stage" aria-hidden="true"><i class="halo"></i><i class="clouds"><b></b></i></div>
<div class="lx-spots" aria-hidden="true"><i class="s1"></i><i class="s2"></i><i class="s3"></i></div>
<div class="lx-eyebrow lx-up" style="--d:.05s"><span>Autonomous analytics</span></div>
<div class="lx-frame"><i class="lx-trail" aria-hidden="true"><b></b></i><i class="vl"></i><i class="vr"></i>
<b class="rd tl"></b><b class="rd tr"></b><b class="rd bl"></b><b class="rd br"></b>
<div class="lx-word" role="heading" aria-level="1">Data <em>Intelligence</em></div></div>
<p class="lx-promise">The analytics report that checks its own numbers,
<span>built by {count_word(n_agents).lower()} agents on one laptop GPU.</span></p>
{fan_html}
</section>"""


def _bar(title: str) -> str:
    return f'<div class="lx-pbar"><i></i><i></i><i></i><span>{esc(title)}</span></div>'


def _spark(fc: dict[str, Any]) -> str:
    hist = [float(v) for v in (fc.get("history") or [])[-56:] if v is not None]
    fut = [float(v) for v in fc.get("forecast") or []]
    lo = [float(v) for v in fc.get("lower") or []]
    hi = [float(v) for v in fc.get("upper") or []]
    if len(hist) < 2 or not fut or len(lo) != len(fut) or len(hi) != len(fut):
        return ""
    w, h, pad = 320.0, 116.0, 8.0
    vals = hist + fut + lo + hi
    y0, y1 = min(vals), max(vals)
    span = (y1 - y0) or 1.0
    split = w * 0.68

    def y(v: float) -> float:
        return h - pad - (h - 2 * pad) * (v - y0) / span

    hp = [(split * i / (len(hist) - 1), y(v)) for i, v in enumerate(hist)]
    fx = [split + (w - split) * (i + 1) / len(fut) for i in range(len(fut))]
    fp = [hp[-1]] + [(x, y(v)) for x, v in zip(fx, fut)]
    band = [hp[-1]] + [(x, y(v)) for x, v in zip(fx, hi)] + [(x, y(v)) for x, v in reversed(list(zip(fx, lo)))]

    def d(points: list[tuple[float, float]]) -> str:
        return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in points)

    def length(points: list[tuple[float, float]]) -> float:
        return sum(math.dist(a, b) for a, b in zip(points, points[1:]))

    lh, lf = length(hp), length(fp)
    return (f'<svg class="lx-spark" viewBox="0 0 {w:.0f} {h:.0f}" aria-hidden="true"><defs>'
            '<linearGradient id="lxsa" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#98c0ef" '
            'stop-opacity=".22"/><stop offset="1" stop-color="#98c0ef" stop-opacity="0"/></linearGradient></defs>'
            f'<line class="now" x1="{split:.1f}" y1="2" x2="{split:.1f}" y2="{h - 2:.0f}"/>'
            f'<path class="area" d="{d(hp)} L{hp[-1][0]:.1f},{h:.0f} L0,{h:.0f} Z"/>'
            f'<path class="band" d="{d(band)} Z"/>'
            f'<path class="hist" d="{d(hp)}" style="stroke-dasharray:{lh:.0f}px;stroke-dashoffset:{lh:.0f}px"/>'
            f'<path class="fut" d="{d(fp)}" style="stroke-dasharray:{lf:.0f}px;stroke-dashoffset:{lf:.0f}px"/>'
            f'<circle class="tip" cx="{fp[-1][0]:.1f}" cy="{fp[-1][1]:.1f}" r="3"/></svg>')


def _panel_forecast(report: dict[str, Any], profile: dict[str, Any]) -> str:
    fc = report.get("forecast") or {}
    facts = report.get("facts") or {}
    if not fc or fc.get("skipped") or fc.get("error") or not fc.get("forecast"):
        why = (fc or {}).get("skipped") or (fc or {}).get("error") or "No forecast for this dataset."
        return (f'<div class="lx-panel l">{_bar("forecast")}<div class="lx-pbody"><p class="lx-ghost">'
                f'{esc(why)}</p></div></div>')
    unit = FREQ_UNITS.get(profile.get("analysis_freq") or "", "periods")
    fid = (fc.get("fact_ids") or {}).get("forecast_change") or ""
    change_html = ""
    if fid in facts:
        change_html = (f'<span class="chg">{fact(fid, facts[fid])}</span>'
                       f'<span class="cap">vs the previous {esc(fc.get("horizon"))} {esc(unit)}</span>')
    return (f'<div class="lx-panel l">{_bar("Forecast · " + prose(fc.get("metric", "")))}<div class="lx-pbody">'
            f'<div class="lx-ptitle">Next {esc(fc.get("horizon"))} {esc(unit)}<em>{esc(model_name(fc.get("best_model")))}</em></div>'
            f'{_spark(fc)}<div class="lx-pfoot">{change_html}</div></div></div>')


def _ring(pct: float, size: int = 112) -> str:
    c = 2 * math.pi * 42
    return (f'<svg class="lx-ring" viewBox="0 0 100 100" width="{size}" height="{size}" aria-hidden="true">'
            '<defs><linearGradient id="lxr" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#d8ecf8"/>'
            '<stop offset="1" stop-color="#7fa6dc"/></linearGradient></defs>'
            '<circle class="trk" cx="50" cy="50" r="42"/>'
            f'<circle class="arc" cx="50" cy="50" r="42" transform="rotate(-90 50 50)" '
            f'style="stroke-dasharray:{c * max(0.0, min(100.0, pct)) / 100:.1f}px 999px"/></svg>')


def _panel_trust(report: dict[str, Any]) -> str:
    v = report.get("validation") or {}
    cl = v.get("claims") or {}
    checked, verified = int(v.get("checked") or 0), int(v.get("verified") or 0)
    pct = 100.0 * verified / checked if checked else 0.0
    q = (report.get("quality") or {}).get("score") or 0
    rt = (report.get("runtime") or {}).get("total_seconds") or 0
    minis = [(f"{q:.1f}", "data quality"), (f"{cl.get('unsupported_rate_published_pct', 0):.1f}%", "unsupported claims"),
             (f"{rt:.0f}s", "run time")]
    return (f'<div class="lx-panel c"><i class="lx-scan"></i>{_bar(human(report.get("name")) + " · trust")}'
            f'<div class="lx-pbody"><div class="lx-trust">{_ring(pct)}<div class="lx-trust-v">'
            f'<b>{num(f"{verified}/{checked}")}</b><span>numbers re-computed and verified before you see them</span>'
            '</div></div><div class="lx-minis">'
            + "".join(f'<div><b>{num(a)}</b><span>{esc(b)}</span></div>' for a, b in minis)
            + '</div></div></div>')


def _panel_anomalies(report: dict[str, Any]) -> str:
    an = report.get("anomalies") or {}
    facts = report.get("facts") or {}
    items = an.get("time_anomalies") or []
    rows = []
    for a in items[:3]:
        z = abs(float(a.get("z_score") or 0))
        tone = "rose" if z >= 8 else "amber" if z >= 5 else "frost"
        zf = facts.get((a.get("fact_ids") or {}).get("z") or "")
        z_txt = zf.get("display") if zf else f"{a.get('z_score', 0):.1f}"
        period = str(a.get("period", ""))[:10]
        arrow = "▲" if a.get("direction") == "spike" else "▼"
        rows.append(f'<li><i class="node {tone}"></i><span class="m">{esc(prose(a.get("metric"), cap=True))}</span>'
                    f'<span class="d">{arrow} {esc(period)}</span><span class="z">z {esc(z_txt)}</span></li>')
    body = (f'<ul class="lx-alist">{"".join(rows)}</ul>' if rows
            else '<p class="lx-ghost">No unusual periods beyond the noise in the scanned metrics.</p>')
    label = f"{len(items)} unusual period{'s' if len(items) != 1 else ''}"
    return (f'<div class="lx-panel r">{_bar("anomalies")}<div class="lx-pbody"><div class="lx-ptitle">{esc(label)}'
            f'<em>{len(an.get("metrics_scanned") or [])} metrics scanned</em></div>'
            f'<div class="lx-radar" aria-hidden="true"><i></i></div>{body}</div></div>')


def fan(report: dict[str, Any] | None, profile: dict[str, Any]) -> str:
    """Three live panels under the title: forecast, trust and anomalies of the selected dataset."""
    if not report:
        ghost = '<p class="lx-ghost">Run the analysis to light this panel.</p>'
        return ('<div class="lx-fan">'
                f'<div class="lx-panel l">{_bar("Forecast")}<div class="lx-pbody">{ghost}</div></div>'
                f'<div class="lx-panel c"><i class="lx-scan"></i>{_bar(human(profile.get("table")) + " · trust")}'
                f'<div class="lx-pbody"><div class="lx-trust">{_ring(0)}<div class="lx-trust-v"><b>—</b>'
                '<span>No analysis yet. Press <em>Run multi-agent analysis</em> below.</span></div></div></div></div>'
                f'<div class="lx-panel r">{_bar("Anomalies")}<div class="lx-pbody">{ghost}</div></div></div>')
    return (f'<div class="lx-fan">{_panel_forecast(report, profile)}{_panel_trust(report)}'
            f'{_panel_anomalies(report)}</div>')


# --------------------------------------------------------------------------- chapters

def chapter(eyebrow: str, title_html: str, sub_html: str = "", cls: str = "") -> str:
    """A centered chapter header. title_html and sub_html are trusted markup (static text or escaped values)."""
    sub = f'<p class="lx-sub">{sub_html}</p>' if sub_html else ""
    return (f'<div class="lx-chapter rv {cls}"><div class="lx-eyebrow"><span>{esc(eyebrow)}</span></div>'
            f'<div class="lx-h">{title_html}</div>{sub}</div>')


def dataset_head(profile: dict[str, Any], report: dict[str, Any] | None) -> str:
    start, end = str(profile.get("time_start") or "")[:10], str(profile.get("time_end") or "")[:10]
    chips = [f'{profile.get("n_rows", 0):,} rows', f'{profile.get("n_cols", 0)} columns']
    if profile.get("time_column"):
        chips.append(f'{human(profile["time_column"])} · {start} → {end}')
    chips.append(f'Main measure: {human(profile.get("primary_measure"), cap=False) or "record count"}')
    if report:
        chips.append(f'{narrative_label(report)} · {str(report.get("generated_at", ""))[:16].replace("T", " ")} UTC')
    chip_html = "".join(f'<span class="lx-chip">{esc(c)}</span>' for c in chips)
    return (chapter(domain_label(profile.get("domain")) or "Dataset", title_html(profile.get("table", "")),
                    cls="first") + f'<div class="lx-chips rv">{chip_html}</div>')


def narrative_label(report: dict[str, Any]) -> str:
    return {"llm": "LLM narrative", "template": "Template narrative",
            "llm+template": "LLM narrative with template sections"}.get(report.get("narrative_method") or "",
                                                                       "Narrative")


def _cells(text: str) -> str:
    """Split-flap letters: each character is a cell whose two halves are drawn from data-c (see theme.css)."""
    return "".join(f'<span class="c" data-c="{esc(ch)}">{esc(ch)}</span>' for ch in text)


def flap_board(report: dict[str, Any], profile: dict[str, Any]) -> str:
    """A split-flap board of what this run produced. ui/fx.js flips the letters when it scrolls into view."""
    unit = FREQ_UNITS.get(profile.get("analysis_freq") or "", "periods")
    rows = [("Profiled", f"{int(profile.get('n_rows') or 0):,} rows")]
    if kp := (report.get("bi") or {}).get("kpis"):
        rows.append(("KPIs", f"{len(kp)} tracked"))
    fc = report.get("forecast") or {}
    chg = (report.get("facts") or {}).get((fc.get("fact_ids") or {}).get("forecast_change") or "")
    if fc.get("forecast") and chg:
        rows.append(("Forecast", f"{chg.get('display')} / {fc.get('horizon')} {unit}"))
    an = report.get("anomalies") or {}
    if an:
        rows.append(("Anomalies", f"{len(an.get('time_anomalies') or [])} flagged"))
    rows.append(("Insights", f"{len(report.get('insights') or [])} written"))
    out = []
    for k, v in rows:
        out.append(f'<div class="row" role="listitem" aria-label="{esc(k)}: {esc(v)}">'
                   f'<span class="k" aria-hidden="true">{_cells(k.upper())}</span>'
                   f'<span class="v" aria-hidden="true">{_cells(v.upper())}</span><i class="ar" aria-hidden="true">'
                   '<svg viewBox="0 0 24 24"><path d="M3 12h16M13 5l7 7-7 7"/></svg></i></div>')
    when = str(report.get("generated_at", ""))[:16].replace("T", " ")
    return (f'<div class="lx-flap rv"><div class="hd"><span>This run</span><span>{esc(when)} UTC</span></div>'
            f'<div role="list">{"".join(out)}</div></div>')


def instruments(report: dict[str, Any]) -> str:
    v = report.get("validation") or {}
    cl = v.get("claims") or {}
    checked, verified = int(v.get("checked") or 0), int(v.get("verified") or 0)
    acc = float(v.get("numeric_accuracy_pct") or 0)
    q = float((report.get("quality") or {}).get("score") or 0)
    rt = float((report.get("runtime") or {}).get("total_seconds") or 0)
    agents = report.get("agents") or {}
    tiles = [
        ("Numbers verified", f"{verified}/{checked}", "re-computed by a second engine",
         100.0 * verified / checked if checked else 0.0),
        ("Numeric accuracy", f"{acc:.2f}%", f"{v.get('failed', 0)} failed · {v.get('not_verifiable', 0)} not checkable",
         acc),
        ("Unsupported claims", f"{cl.get('unsupported_rate_published_pct', 0):.1f}%",
         f"{cl.get('supported', 0)} of {cl.get('numeric_claims', 0)} numbers in the text are backed", None),
        ("Data quality", f"{q:.1f}/100", "completeness · uniqueness · validity · consistency", q),
        ("Run time", f"{rt:.0f}s", f"{len(agents)} agents · {'LLM on' if report.get('llm_used') else 'no LLM'}", None),
    ]
    out = []
    for i, (label, value, sub, meter) in enumerate(tiles):
        bar = f'<i class="lx-meter"><b style="--w:{meter:.1f}%"></b></i>' if meter is not None else ""
        out.append(f'<div class="lx-inst lit"><span class="lbl">{esc(label)}</span><b class="val">{num(value)}</b>'
                   f'<span class="sub">{esc(sub)}</span>{bar}</div>')
    return f'<div class="lx-insts rv">{"".join(out)}</div>'


_TRACE = ('<svg class="lx-tr" viewBox="0 0 400 180" aria-hidden="true"><g fill="none" stroke="rgba(186,207,247,.10)">'
          '<path d="M0 40H150L170 60H260L280 40H400"/><path d="M60 0V20L80 40"/><path d="M330 180V120L310 100H200"/>'
          '<path d="M0 140H90L110 120H200"/></g><g fill="#98c0ef"><circle cx="170" cy="60" r="2.5"/>'
          '<circle cx="200" cy="120" r="2.5"/><circle cx="310" cy="100" r="2"/></g>'
          '<path class="lx-tp" d="M0 40H150L170 60H260L280 40H400"/></svg>')


def summary(report: dict[str, Any]) -> str:
    ex = report.get("executive_summary") or {}
    facts = report.get("facts") or {}
    return (f'<div class="lx-sum lit rv"><div class="lx-clip">{_TRACE}</div>'
            '<b class="cl tl"></b><b class="cl tr"></b><b class="cl bl"></b><b class="cl br"></b>'
            '<div class="lx-eyebrow left"><span>Executive summary</span></div>'
            f'<p>{cited(ex, facts)}</p>{sources(ex.get("fact_ids") or [], facts)}</div>')


def kpis(items: list[dict[str, Any]], facts: dict[str, Any]) -> str:
    cards = []
    for k in items[:8]:
        spec = k.get("spec") or {}
        f = facts.get(k.get("fact_id") or "") or {}
        state = ('<i class="node mint"></i>verified' if f.get("verified")
                 else '<i class="node dim"></i>not verified')
        tag = '<em class="lx-tag">LLM-proposed</em>' if spec.get("source") == "llm" else ""
        cards.append(f'<div class="lx-kpi lit" title="{esc(prose(spec.get("description"), cap=True))}">'
                     '<svg class="lx-kt" viewBox="0 0 90 40" aria-hidden="true"><path d="M0 8H40L52 20H90"/>'
                     '<circle cx="52" cy="20" r="2.4"/></svg>'
                     f'<span class="lbl">{esc(prose(spec.get("name"), cap=True))}</span>'
                     f'<b class="val">{num(k.get("display"))}</b>'
                     f'<span class="foot">{state} · {esc(k.get("fact_id"))}{tag}</span></div>')
    return f'<div class="lx-kpis rv">{"".join(cards)}</div>'


def insights(items: list[dict[str, Any]], facts: dict[str, Any]) -> str:
    cards = []
    for i in items:
        sev = i.get("severity") or "info"
        tone = TONE.get(sev, "frost")
        cat = f'<span class="cat">{esc(human(i.get("category")))}</span>' if i.get("category") else ""
        cards.append(f'<article class="lx-ins lit {tone}"><header><i class="node {tone}'
                     f'{" live" if tone == "rose" else ""}"></i><span>{esc(SEVERITY.get(sev, human(sev)))}</span>{cat}'
                     f'</header><div class="t">{esc(prose(i.get("title"), cap=True))}</div><p>{cited(i, facts)}</p>'
                     '</article>')
    return f'<div class="lx-insgrid rv">{"".join(cards)}</div>'


def recommendations(items: list[dict[str, Any]], facts: dict[str, Any]) -> str:
    rows = "".join(f'<div class="lx-rec lit">{cited(r, facts)}</div>' for r in items)
    return f'<div class="lx-recs rv">{rows}</div>'


def meters(dims: dict[str, float]) -> str:
    rows = "".join(f'<div class="lx-mrow"><span>{esc(human(k))}</span><i class="lx-meter"><b style="--w:{float(v):.1f}%">'
                   f'</b></i><em>{num(f"{float(v):.1f}")}</em></div>' for k, v in dims.items())
    return f'<div class="lx-meters rv">{rows}</div>'


_XAI_TIME = {"_hour": "hour of day", "_dayofweek": "day of week"}
_XAI_UNIT = {"h": "hour", "D": "day", "W-MON": "week", "MS": "month", "QS": "quarter", "YS": "year"}


def _xai_num(v: float, flag: Any = False) -> str:
    if flag:  # a yes/no flag averages to a rate
        return f"{float(v) * 100:.1f}%"
    a = abs(float(v))
    return f"{v:,.0f}" if a >= 1000 else f"{v:,.1f}" if a >= 100 else f"{v:,.2f}"


def _xai_label(col: str, f: dict[str, Any] | None) -> str:
    name = human(_XAI_TIME.get(col, col))
    if f is None:
        return name
    if f.get("kind") == "numeric":
        return f"{name} · {f.get('direction', '')}"
    return f"{name} = {f.get('value_label', '')}"


def _xai_tip(x: dict[str, Any], f: dict[str, Any] | None) -> str:
    """Why a column is named or not, for its meter's tooltip."""
    if f is None:
        return "Under 5% of the attribution: not tested"
    zc, z = float(x.get("z_crit") or 3.0), f.get("z")
    test = f"z = {z:.1f}, needs {zc:.1f}" if z is not None else "too few records to test"
    if f.get("kind") == "numeric":
        data = f"{_xai_num(f['period_avg'], f.get('flag'))} vs {_xai_num(f['base_avg'], f.get('flag'))} on average"
    else:
        data = f"{f['period_pct']:.1f}% of the {x.get('mass_label', '')} vs {f['base_pct']:.1f}% usually"
    if f.get("stated"):
        return f"Named: {data} ({test})"
    if f.get("echo_of") == "record":
        return f"Not named: only the single record makes it differ ({data})"
    if f.get("echo_of"):
        return f"Not named: it only echoes {human(_XAI_TIME.get(f['echo_of'], f['echo_of']), cap=False)} ({data})"
    unit = _XAI_UNIT.get(x.get("freq") or "", "period")
    why = ("it differs by too little to matter" if z is not None and abs(z) >= zc else
           f"it varies as much from one ordinary {unit} to the next")
    return f"Not named: {why} ({data}; {test})"


def xai_block(x: dict[str, Any] | None) -> str:
    """The XAI model's answer to why a period is unusual: its verdict, its sentence, and each column's share of the
    SHAP attribution as thin meters. A column the data does not back stays in the chart, dimmed, with the reason on
    hover, so the reader sees what the model leaned on as well as what the data confirms."""
    if not x:
        return ""
    head = '<span class="k">Why · XAI model</span>'
    if x.get("skipped"):
        return (f'<div class="lx-xai"><div class="h">{head}<span class="lx-badge">skipped</span></div>'
                f'<p>{esc(prose(str(x["skipped"]), cap=True))}.</p></div>')
    verdict = "clear pattern" if x.get("clear") else "one record" if x.get("record") else "across the board"
    feats: dict[str, dict[str, Any]] = {}
    for f in x.get("features") or []:  # the model's own pick for a column comes first
        feats.setdefault(f["column"], f)
    attribution = x.get("attribution") or {}
    total = sum(attribution.values()) or 1.0
    rows = []
    for col, v in sorted(attribution.items(), key=lambda kv: -kv[1])[:5]:
        f, share = feats.get(col), float(v) / total * 100
        named = bool(f and f.get("stated"))
        rows.append(f'<div class="lx-mrow{"" if named else " dim"}" title="{esc(_xai_tip(x, f))}">'
                    f'<span>{esc(_xai_label(col, f))}</span><i class="lx-meter"><b style="--w:{share:.1f}%"></b></i>'
                    f'<em>{share:.0f}%</em></div>')
    return (f'<div class="lx-xai"><div class="h">{head}<span class="lx-badge">{esc(verdict)} · AUC '
            f'{float(x.get("auc") or 0):.2f}</span></div><p>{esc(prose(x.get("sentence", ""), cap=True))}</p>'
            f'<div class="lx-meters x">{"".join(rows)}</div>'
            '<p class="cap">Share of the model&#39;s SHAP attribution per column. Bright: named, backed by the data. '
            'Dim: the model leans on it but the data does not back it as a difference (hover for why).</p></div>')


def row_xai(r: dict[str, Any]) -> str:
    """'Amount 34% · Fee 33%': each measure's share of a record's outlier score (exact Shapley values)."""
    return " · ".join(f"{human(f['feature'])} {f['share_pct']:.0f}%" for f in r.get("xai") or [])


def stat_tiles(tiles: list[tuple[str, str, str]], count: bool = True, reveal: bool = True) -> str:
    """Small instrument tiles: (label, value, note). Live tiles that refresh pass count=False and reveal=False."""
    out = []
    for a, b, c in tiles:
        text = not _NUM.match(str(b))
        val = esc(b) if text or not count else num(b)
        out.append(f'<div class="lx-inst lit"><span class="lbl">{esc(a)}</span><b class="val{" txt" if text else ""}">'
                   f'{val}</b><span class="sub">{esc(c)}</span></div>')
    return f'<div class="lx-insts auto{" rv" if reveal else ""}">{"".join(out)}</div>'


def card_head(title: str, note: str = "", badge: str = "", tone: str = "frost") -> str:
    b = f'<span class="lx-badge {tone}">{esc(badge)}</span>' if badge else ""
    n = f'<p>{esc(note)}</p>' if note else ""
    return f'<div class="lx-chead"><div class="t">{esc(title)}{b}</div>{n}</div>'


# --------------------------------------------------------------------------- agent circuit

def _route(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """An orthogonal trace with 45-degree corner cuts."""
    if abs(y1 - y0) < 1:
        return [(x0, y0), (x1, y1)]
    xm, s, c = (x0 + x1) / 2, (1 if y1 > y0 else -1), 8.0
    return [(x0, y0), (xm - c, y0), (xm, y0 + s * c), (xm, y1 - s * c), (xm + c, y1), (x1, y1)]


def circuit(catalog: list[dict[str, Any]], states: dict[str, dict[str, Any]], replay: bool = False) -> str:
    """The agents as a circuit board, laid out by their dependencies.

    states maps agent name -> {"status": pending|running|done|failed, "seconds": float, "elapsed": float}.
    replay=True plays the last run back in a few seconds: each module lights when its agent started (worked out from
    the dependency graph and the real durations) and its status node when it finished.
    """
    names = [a["name"] for a in catalog]
    by = {a["name"]: a for a in catalog}
    deps = {n: [d for d in by[n].get("depends_on") or [] if d in by] for n in names}
    depth: dict[str, int] = {}

    def level(n: str) -> int:
        if n not in depth:
            depth[n] = 1 + max((level(d) for d in deps[n]), default=-1)
        return depth[n]

    for n in names:
        level(n)
    cols = [[n for n in names if depth[n] == k] for k in range(max(depth.values(), default=0) + 1)]
    w, mh, pitch, width = 170.0, 52.0, 64.0, 1040.0
    height = max(len(c) for c in cols) * pitch + 16
    step = (width - 24 - w - 52) / max(1, len(cols) - 1)
    pos: dict[str, tuple[float, float]] = {}
    for k, col in enumerate(cols):
        top = height / 2 - len(col) * pitch / 2
        for i, n in enumerate(col):
            pos[n] = (12 + k * step, top + i * pitch + (pitch - mh) / 2)

    real: dict[str, tuple[float, float]] = {}
    for n in sorted(names, key=lambda n: depth[n]):
        start = max((real[d][1] for d in deps[n]), default=0.0)
        real[n] = (start, start + float((states.get(n) or {}).get("seconds") or 0.0))
    total = max((e for _, e in real.values()), default=0.0) or 1.0

    def warp(t: float) -> float:  # 5 s replay; early stages get a little more room than strict proportion
        return 0.4 + 5.0 * (max(0.0, t) / total) ** 0.6

    out_x, out_y = width - 22, height / 2
    traces, pulses, mods = [], [], []
    edges = [(d, n) for n in names for d in deps[n]]
    edges += [(n, None) for n in cols[-1]]
    for src, dst in edges:
        sx, sy = pos[src]
        if dst is None:
            pts = _route(sx + w, sy + mh / 2, out_x - 8, out_y)
        else:
            dx, dy = pos[dst]
            pts = _route(sx + w, sy + mh / 2, dx, dy + mh / 2)
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        traces.append(f'<path class="trace" d="{d}"/>')
        src_state = (states.get(src) or {}).get("status")
        if replay or src_state == "done":
            delay = warp(real[src][1]) if replay else 0.0
            pulses.append(f'<path class="pulse" d="{d}" style="--L:{length:.0f}px;stroke-dasharray:14px '
                          f'{length + 14:.0f}px;animation-delay:{delay:.2f}s"/>')
    for n in names:
        x, y = pos[n]
        a, st = by[n], states.get(n) or {"status": "pending"}
        status = st.get("status") or "pending"
        if status == "failed":
            sub = "failed"
        elif status == "done":
            sub = f'{float(st.get("seconds") or 0):.1f} s'
        elif status == "running":
            sub = f'running · {float(st.get("elapsed") or 0):.0f} s'
        else:
            sub = "waiting"
        tag = "LLM" if a.get("uses_llm") else "GPU" if a.get("uses_gpu") else ""
        tag_svg = (f'<g class="tag"><rect x="{x + w - 44:.1f}" y="{y + mh - 21:.1f}" width="32" height="14" rx="7"/>'
                   f'<text x="{x + w - 28:.1f}" y="{y + mh - 11:.1f}" text-anchor="middle">{tag}</text></g>'
                   if tag else "")
        t0, t1 = warp(real[n][0]), warp(real[n][1])
        style = f' style="--t0:{t0:.2f}s;--t1:{t1:.2f}s;--dur:{max(0.35, t1 - t0):.2f}s"' if replay else ""
        mods.append(f'<g class="mod {status}"{style}><title>{esc(a.get("title"))}: {esc(a.get("description"))}'
                    f'</title><rect class="halo" x="{x - 14:.1f}" y="{y - 14:.1f}" width="{w + 28:.0f}" '
                    f'height="{mh + 28:.0f}" rx="24"/><rect class="body" x="{x:.1f}" y="{y:.1f}" width="{w:.0f}" '
                    f'height="{mh:.0f}" rx="12"/><path class="rim" d="M{x + 12:.1f},{y + 0.6:.1f} H{x + w - 12:.1f}"/>'
                    f'<text class="t" x="{x + 16:.1f}" y="{y + 22:.1f}">{esc(SHORT.get(n, a.get("title")))}</text>'
                    f'<text class="s" x="{x + 16:.1f}" y="{y + 39:.1f}">{esc(sub)}</text>{tag_svg}'
                    f'<circle class="st" cx="{x + w - 16:.1f}" cy="{y + 16:.1f}" r="3.5"/></g>')
    done_all = all((states.get(n) or {}).get("status") in ("done", "failed") for n in names)
    out_style = f' style="--t1:{warp(total):.2f}s"' if replay else ""
    out_cls = "out on" if (replay or done_all) else "out"
    return (f'<div class="lx-circ{" replay" if replay else ""}"><svg viewBox="0 0 {width:.0f} {height:.0f}" '
            f'role="img" aria-label="Agent pipeline"><defs>'
            '<linearGradient id="lxmod" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#121729"/>'
            '<stop offset="1" stop-color="#090b16"/></linearGradient>'
            '<radialGradient id="lxhalo"><stop offset="0" stop-color="#98c0ef" stop-opacity=".30"/>'
            '<stop offset="1" stop-color="#98c0ef" stop-opacity="0"/></radialGradient></defs>'
            f'{"".join(traces)}{"".join(pulses)}{"".join(mods)}'
            f'<g class="{out_cls}"{out_style}><circle class="ring" cx="{out_x:.1f}" cy="{out_y:.1f}" r="9"/>'
            f'<circle class="core" cx="{out_x:.1f}" cy="{out_y:.1f}" r="3.5"/>'
            f'<text x="{out_x:.1f}" y="{out_y + 26:.1f}" text-anchor="middle">report</text></g></svg></div>'
            '<p class="lx-swipe">Swipe sideways to follow the run</p>')


def states_from_report(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {n: {"status": a.get("status", "done"), "seconds": (a.get("duration_ms") or 0) / 1000}
            for n, a in (report.get("agents") or {}).items()}


# --------------------------------------------------------------------------- closing

def closing_head(n_agents: int) -> str:
    return ('<div class="lx-close rv"><div class="lx-eyebrow"><span>Your next step</span></div>'
            '<div class="lx-closeh">Ask it anything.<br><em>Check</em> every number.</div>'
            f'<p class="lx-sub">{count_word(n_agents)} agents did the reading. Questions and audits run against the '
            'same verified facts.</p></div>')


_ARROW = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h16M13 5l7 7-7 7"/></svg>'


def rail_head() -> str:
    """The heading over the ticket rail. Its two round buttons scroll the rail (ui/fx.js)."""
    return ('<div class="lx-railhead rv"><div><div class="lx-eyebrow left"><span>Explore the analysis</span></div>'
            '<div class="h">Where to <em>next</em><svg class="bend" viewBox="0 0 44 32" aria-hidden="true">'
            '<path d="M2 6h22a12 12 0 0 1 12 12v11"/><path d="M29 23l7 7 7-7"/></svg></div></div>'
            '<div class="lx-railnav"><button type="button" data-rail="-1" aria-label="Scroll the cards back">'
            '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12H5M11 5l-7 7 7 7"/></svg></button>'
            f'<button type="button" data-rail="1" aria-label="Scroll the cards on">{_ARROW}</button></div></div>')


def ticket(index: str, label: str, title: str, figure: str, note: str, mood: str) -> str:
    """A ticket card: a field of coloured light, a label, a figure, a ghost index and a title with an arrow.
    title is trusted markup. The card itself is a Streamlit button laid over this art (see theme.css)."""
    fig = f'<b class="fig">{num(figure)}</b>' if figure else ""
    return (f'<div class="lx-tk {mood}"><i class="fld" aria-hidden="true"><b></b><b></b><b></b></i>'
            f'<div class="top"><span class="lbl">{esc(label)}</span>{fig}</div>'
            f'<span class="gh" aria-hidden="true">{esc(index)}</span>'
            f'<div class="bot"><span class="nt">{esc(note)}</span><span class="tt">{title}{_ARROW}</span></div></div>')


def tickets(report: dict[str, Any], profile: dict[str, Any], views: list[str],
            n_charts: int) -> list[tuple[str, str, str]]:
    """The 'where to next' rail: (key, view, card html) for each analysis view, each card with a figure from this
    report. Views without results get no card."""
    no = {v: f"{i + 1:02d}" for i, v in enumerate(views)}
    unit = FREQ_UNITS.get(profile.get("analysis_freq") or "", "periods")
    facts = report.get("facts") or {}
    out: list[tuple[str, str, str]] = []
    fc = report.get("forecast") or {}
    if fc.get("forecast"):
        chg = facts.get((fc.get("fact_ids") or {}).get("forecast_change") or "") or {}
        out.append(("forecast", "Forecast", ticket(
            no["Forecast"], "Forecast", f'The <em>next</em> {esc(fc.get("horizon"))} {esc(unit)}',
            str(chg.get("display") or ""), f'{prose(fc.get("metric"), cap=True)} · {model_name(fc.get("best_model"))}',
            "cyan")))
    an = report.get("anomalies") or {}
    if an:
        n = len(an.get("time_anomalies") or [])
        out.append(("anomalies", "Anomalies", ticket(
            no["Anomalies"], "Anomalies", "Unusual <em>periods</em>", str(n),
            f'{"Flagged" if n else "None flagged"} across {len(an.get("metrics_scanned") or [])} metrics', "rose")))
    if measures := profile.get("measures") or []:
        out.append(("whatif", "What-if", ticket(
            no["What-if"], "What-if", "Test a <em>scenario</em>", str(len(measures)),
            "Measures you can change and simulate", "violet")))
    q = report.get("quality") or {}
    if q.get("score") is not None:
        k = len(q.get("issues") or [])
        out.append(("quality", "Data & quality", ticket(
            no["Data & quality"], "Data & quality", "How <em>clean</em> it is", f'{float(q["score"]):.1f}',
            f'Quality score out of 100 · {k} kind{"s" if k != 1 else ""} of issue', "teal")))
    if n_charts:
        out.append(("charts", "Charts", ticket(
            no["Charts"], "Charts", "Seen at a <em>glance</em>", str(n_charts),
            "Charts chosen for the data, each one lint-checked", "peach")))
    return out


def landing(report: dict[str, Any] | None, profile: dict[str, Any] | None, n_agents: int, version: str,
            site_url: str) -> str:
    """The footer under every view: coloured light beneath a dark curved horizon, four columns and a fine rule."""
    def col(title: str, items: list[str]) -> str:
        return f'<div class="col"><div class="ct">{esc(title)}</div><ul>{"".join(f"<li>{x}</li>" for x in items)}</ul></div>'

    data_items = ([esc(human(profile.get("table"))),
                   esc(f'{int(profile.get("n_rows") or 0):,} rows · {profile.get("n_cols", 0)} columns'),
                   esc(domain_label(profile.get("domain")))] if profile else ["No dataset selected"])
    if report:
        v = report.get("validation") or {}
        rt = float((report.get("runtime") or {}).get("total_seconds") or 0)
        run_items = [esc(f"{count_word(n_agents)} agents · {rt:.0f} s"),
                     esc(f'{v.get("verified", 0)} of {v.get("checked", 0)} numbers verified'),
                     esc(narrative_label(report)),
                     esc(f'Generated {str(report.get("generated_at", ""))[:16].replace("T", " ")} UTC')]
    else:
        run_items = ["No analysis yet"]
    more = [f'<a href="{esc(site_url)}" target="_blank" rel="noopener">Method and results '
            '<span aria-hidden="true">↗</span></a>', "Every query logged in Trust &amp; audit",
            "Runs on one laptop GPU"]
    return ('<footer class="lx-land"><i class="grain" aria-hidden="true"></i><div class="in">'
            '<div class="col brandcol"><div class="wm">Data<br><em>Intelligence</em><br>Engine</div>'
            '<p>Most reports ask you to trust their numbers. This one shows its work: every figure traces back to the '
            'query that produced it and to a second engine\'s re-check. Trust becomes optional.</p></div>'
            f'{col("This dataset", data_items)}{col("This run", run_items)}{col("More", more)}</div>'
            '<div class="base"><span>Every number re-computed before it is shown</span>'
            f'<span>Data Intelligence Engine {esc(version)}</span></div>'
            '<span class="tag" aria-hidden="true">[ End of report ]</span></footer>')


def gate_stage() -> str:
    """The access page's backdrop: violet light, the cloud horizon and a flight trail, fixed behind the page."""
    return ('<div class="lx-gstage" aria-hidden="true"><i class="halo"></i><i class="clouds"><b></b></i>'
            '<i class="lx-trail"><b></b></i></div>')


def gate_intro() -> str:
    return ('<div class="lx-gate">'
            f'<div class="mk">{EMBLEM}<span>Data <em>Intelligence</em> Engine</span></div>'
            '<div class="lx-eyebrow left"><span>Live demo</span></div>'
            '<div class="gh" role="heading" aria-level="1">The report that <em>checks</em> its own numbers.</div>'
            '<p class="gs">Upload a table. Agents profile it, forecast it, flag what is unusual and write it up. '
            'A second engine re-computes every number before you read it.</p>'
            '<p class="gt">Multi-agent<i></i>One laptop GPU<i></i>Every query audited</p></div>')


def pass_head() -> str:
    """The top of the boarding pass that holds the access form."""
    return ('<div class="lx-pass"><div class="row"><span>Access pass</span>'
            '<span class="live"><i class="node mint live"></i>Live</span></div>'
            '<div class="route"><div><small>From</small><b>Raw data</b></div>'
            '<svg viewBox="0 0 60 12" aria-hidden="true"><path d="M0 6h52"/><path d="M48 1l7 5-7 5"/></svg>'
            '<div><small>To</small><b>Checked answers</b></div></div>'
            '<div class="ask">Enter your <em>access code</em></div></div>')


def pass_foot() -> str:
    return '<p class="lx-passfoot">This demo runs on the author\'s own laptop GPU. Use the code you were given.</p>'


def run_head(name: str) -> str:
    return (f'<div class="lx-runhead"><i class="node frost live"></i><span>Live run · {esc(human(name))}</span>'
            '<em>The narrator takes longest</em></div>')


# --------------------------------------------------------------------------- assistant

def guide_head(health: dict[str, Any] | None) -> str:
    """The top of the assistant panel: what it does and whether its model is up."""
    model = esc((health or {}).get("llm_model") or "qwen3.8")
    state = (f'<span class="st on"><i class="node mint live"></i>{model} · text and images</span>'
             if health and health.get("llm_available") else f'<span class="st"><i class="node rose"></i>{model} is offline</span>')
    return ('<div class="lx-guidehead"><div class="lx-eyebrow left"><span>Assistant</span></div>'
            '<div class="h">Your <em>guide</em> to this page</div>'
            '<p>Ask what anything means: a number, a chart, a badge or a whole view. Attach a screenshot to point at '
            f'something.</p>{state}</div>')


def guide_launcher() -> str:
    """A floating button that opens the assistant in the sidebar (ui/fx.js)."""
    return ('<button type="button" class="lx-fab" data-guide aria-label="Open the assistant">'
            '<i class="node mint live"></i><span>Ask the <em>guide</em></span></button>')


# --------------------------------------------------------------------------- charts

def rgba(colour: str, alpha: float) -> str:
    h = colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def subject(label: Any) -> str:
    """The thing a chart or series measures, as one key whatever the wording: "Total net_amount per day", "total
    net_amount" and "Distribution of net_amount" are all net_amount; "is_fraud rate per day" and "rate of is_fraud"
    are rate:is_fraud."""
    s = re.split(r"\s+(?:per|by)\s+", str(label or "").strip(), maxsplit=1)[0].strip().lower()
    s = re.sub(r"^(?:distribution of|total|average|mean|sum of)\s+", "", s)
    if m := re.match(r"^rate of\s+(.+)$", s) or re.match(r"^(.+?)\s+rate$", s):
        return "rate:" + m.group(1).strip()
    return "records" if s in ("records", "number of records", "count of records", "count") else s


class ChartColours:
    """One colour per thing shown, the same in every chart: a measure (net amount, the fraud rate), a grouping drawn
    as one-colour bars (channel), or each member of a grouping that a stacked area splits by (every account type,
    which keeps its colour in that grouping's bars too). Colours are handed out in palette order as the charts list
    them, so on a page a colour means one thing; past eight things they repeat."""

    def __init__(self, charts: list[dict[str, Any]] | tuple = (), profile: dict[str, Any] | None = None) -> None:
        self.slots: dict[str, int] = {}
        self._next = 0
        n_unique = {c.get("name"): int(c.get("n_unique") or 0) for c in (profile or {}).get("columns", [])}
        self.split = {ch.get("color") for ch in charts if ch.get("chart_type") == "stacked_area" and ch.get("color")}
        for ch in charts:
            if dim := self.split_dim(ch):
                self._reserve("members:" + dim, max(1, min(n_unique.get(dim) or 1, len(PALETTE))))
            elif ch.get("chart_type") != "heatmap":
                self._reserve(self.key(ch), 1)

    def _reserve(self, key: str, n: int = 1) -> int:
        if key not in self.slots:
            self.slots[key] = self._next
            self._next += n
        return self.slots[key]

    def split_dim(self, ch: dict[str, Any]) -> str | None:
        """The grouping whose members get their own colours in this chart, if any."""
        if ch.get("chart_type") == "stacked_area":
            return ch.get("color")
        return ch.get("x") if ch.get("chart_type") in ("bar", "hbar", "box") and ch.get("x") in self.split else None

    @staticmethod
    def key(ch: dict[str, Any]) -> str:
        t = ch.get("chart_type")
        if t in ("bar", "hbar"):
            return "dim:" + str(ch.get("x"))
        if t == "histogram":
            return subject(ch.get("x"))
        if t in ("box", "scatter"):
            return subject(ch.get("y"))
        return subject(ch.get("title"))

    def of(self, key: str) -> str:
        return PALETTE[self._reserve(key) % len(PALETTE)]

    def chart(self, ch: dict[str, Any]) -> str:
        return self.of(self.key(ch))

    def members(self, dim: str, values: Any) -> dict[str, str]:
        names = sorted({str(v) for v in values}, key=str.lower)
        base = self._reserve("members:" + dim, max(1, len(names)))
        return {n: PALETTE[(base + i) % len(PALETTE)] for i, n in enumerate(names)}

    def distinct(self, labels: list[Any], avoid: tuple[str, ...] = (CRITICAL,)) -> list[str]:
        """Colours for series drawn side by side (the anomaly view): each keeps its page colour when it has one and
        no other series here took it; the rest get the first palette colours still free here."""
        used = set(avoid)
        out = []
        for label in labels:
            slot = self.slots.get(subject(label))
            colour = PALETTE[slot % len(PALETTE)] if slot is not None else None
            if colour is None or colour in used:
                colour = next((c for c in PALETTE if c not in used), PALETTE[len(out) % len(PALETTE)])
            used.add(colour)
            out.append(colour)
        return out


def register_plotly_template() -> None:
    """A Plotly template in the same colours: transparent ground, faint grid, icy lines and dark hover cards."""
    # automargin: a custom template replaces Plotly's default one, which is what normally makes room for tick labels
    # spikes: a hairline crosshair under the cursor on time charts (hovermode "x unified" is set per chart)
    axis = dict(gridcolor="rgba(186,207,247,0.07)", zerolinecolor="rgba(186,207,247,0.14)",
                linecolor="rgba(186,207,247,0.12)", showline=False, tickfont=dict(color="#81899b", size=11),
                title=dict(font=dict(color="#9da7ba", size=12)), automargin=True,
                spikecolor="rgba(186,207,247,0.35)", spikethickness=1, spikedash="solid", spikesnap="cursor")
    pio.templates["luminous"] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
            font=dict(family="Inter, system-ui, sans-serif", color="#9da7ba", size=12),
            xaxis=axis, yaxis=axis, margin=dict(l=10, r=10, t=10, b=10), bargap=0.32, barcornerradius=4,
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#9da7ba")),
            hoverlabel=dict(bgcolor="#0b0e1a", bordercolor="rgba(186,207,247,0.25)",
                            font=dict(color="#d1e4fa", family="Inter, system-ui, sans-serif")),
            colorscale=dict(sequential=SEQUENTIAL, sequentialminus=SEQUENTIAL[::-1]),
            coloraxis=dict(colorbar=dict(outlinewidth=0, tickfont=dict(color="#81899b"))),
            title=dict(font=dict(family="Manrope, system-ui, sans-serif", color="#c7d3ea", size=14)),
        ),
        data=dict(scatter=[go.Scatter(line=dict(width=2))], bar=[go.Bar(marker=dict(line=dict(width=0)))],
                  box=[go.Box(line=dict(width=1.5))]),
    )
    pio.templates.default = "luminous"
