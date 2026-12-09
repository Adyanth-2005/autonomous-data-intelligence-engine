"""The Forecast view's chart, built from a saved report alone: recent history at a readable scale, the best model's
backtest forecasts beside what happened, the forecast with its 80% band and a direct label, and the periods the anomaly
scan flagged. No Streamlit in here, so it can be checked against the reports in data/store."""

from __future__ import annotations

from typing import Any

import look
import pandas as pd
import plotly.graph_objects as go

MODEL_INK = "#d1e4fa"  # the model's lines, backtest and forecast: an icy ink, apart from the measure's own colour
LABEL_INK = "#c7d3ea"  # direct labels wear text inks, never a series colour
MUTED_INK = "#9da7ba"
NOW_LINE = "rgba(186,207,247,0.22)"
PLATE = "rgba(9,11,18,0.72)"  # behind the direct label, so a line passing under it does not cut the text
SMOOTH = {"D": 7, "h": 24}  # a rolling mean under the raw line where single periods are too noisy to read
RAW_NAME = {"D": "Daily", "h": "Hourly"}
HOVER_DATE = {"h": "%a %d %b %Y, %H:%M", "D": "%a %d %b %Y", "W-MON": "Week of %d %b %Y", "MS": "%b %Y",
              "QS": "%b %Y", "YS": "%Y"}


def short(v: float) -> str:
    """A label-sized number: three significant figures and a suffix (679k, 1.02M, 8.63k, 99.5)."""
    a = abs(v)
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if a >= div * 0.9995:  # 999,950 reads 1M, not 1e+03k
            return f"{v / div:.3g}{suf}"
    return f"{v:.3g}"


def recent_start(fc: dict[str, Any]) -> int:
    """Where the default view starts: the backtest windows plus half a horizon before them, so the model's past
    forecasts sit next to what happened at a scale where single periods can be told apart."""
    n, h = len(fc.get("history") or []), int(fc.get("horizon") or 1)
    return max(0, n - (int(fc.get("backtest_folds") or 0) * h + max(1, h // 2)))


def has_more(fc: dict[str, Any]) -> bool:
    """Worth a full-history switch: the default view leaves out more than a third of the history."""
    return recent_start(fc) > len(fc.get("history") or []) / 3


def backtest(fc: dict[str, Any], facts: dict[str, Any]) -> list[float] | None:
    """The best model's out-of-sample forecasts for the backtest windows, from the evidence of its MAE fact. None when
    the report has none, or when their actual values are not the end of this history (then they would be misplaced)."""
    best = next((s for s in fc.get("leaderboard") or [] if s.get("model") == fc.get("best_model")), None)
    fid = ((best or {}).get("fact_ids") or {}).get("mae") or ""
    ev = (facts.get(fid) or {}).get("evidence") or {}
    actual, pred, hist = ev.get("actual") or [], ev.get("pred") or [], fc.get("history") or []
    if not pred or len(pred) != len(actual) or len(pred) > len(hist):
        return None
    if any(abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))) for a, b in zip(actual, hist[-len(actual):])):
        return None
    return [float(p) for p in pred]


def flags(fc: dict[str, Any], anomalies: list[dict[str, Any]]) -> list[tuple[int, str, float, str]]:
    """(index, date, value, direction) of the periods the anomaly scan flagged in this very series."""
    dates = fc.get("history_dates") or []
    pos = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    out = []
    for a in anomalies or []:
        if a.get("metric") != fc.get("metric"):
            continue
        try:
            i = pos.get(pd.Timestamp(a.get("period")))
        except (TypeError, ValueError):
            i = None
        if i is not None:
            out.append((i, dates[i], float(fc["history"][i]), str(a.get("direction") or "")))
    return sorted(out)


def label(fc: dict[str, Any], unit: str) -> str:
    """The forecast's direct label: its level per period and the range 80% of periods should fall in."""
    fv, lo, hi = fc["forecast"], fc.get("lower") or [], fc.get("upper") or []
    mean = sum(fv) / len(fv)
    one = unit.removesuffix("s")
    per = ""
    if str(fc.get("metric") or "").lower().startswith(("total ", "number of", "count")):
        per = f" {'an' if one == 'hour' else 'a'} {one}"
    flat = max(fv) - min(fv) <= 0.005 * max(abs(mean), 1e-12)
    head = f"<b>≈ {short(mean)}{per}</b>" + ("" if flat else " on average")
    if len(lo) != len(fv) or len(hi) != len(fv):
        return head
    if flat:
        rng = f"80% of {unit}: {short(sum(lo) / len(lo))}–{short(sum(hi) / len(hi))}"
    else:
        rng = f"80% of {unit} within ±{short(sum(b - a for a, b in zip(lo, hi)) / (2 * len(lo)))}"
    return f"{head}<br><span style='color:{MUTED_INK}'>{rng}</span>"


def figure(fc: dict[str, Any], facts: dict[str, Any], anomalies: list[dict[str, Any]], colour: str, fmt: str,
           unit: str, full: bool = False) -> go.Figure:
    """The chart. Recent view by default (see recent_start); full=True draws the whole history."""
    dates, hist = list(fc["history_dates"]), [float(v) for v in fc["history"]]
    n, h, freq = len(hist), int(fc["horizon"]), str(fc.get("freq") or "")
    start = 0 if full else recent_start(fc)
    one = unit.removesuffix("s")
    fig = go.Figure()
    seen: list[float] = []  # every value drawn, to find room for the label

    # what happened: a faint raw line under a bold rolling mean where single periods are noise, else one bold line
    w = SMOOTH.get(freq)
    xs, ys = dates[start:], hist[start:]
    seen += ys
    if w and n >= 4 * w:
        raw = RAW_NAME.get(freq, "Actual")
        avg = pd.Series(hist).rolling(w, center=True, min_periods=w // 2 + 1).mean().tolist()
        fig.add_scatter(x=xs, y=ys, name=raw, mode="lines", legendrank=1,
                        line=dict(color=look.rgba(colour, 0.36), width=1.3),
                        hovertemplate=f"<b>%{{y:{fmt}}}</b>  {raw}<extra></extra>")
        avg_name = f"{w}-{'day' if freq == 'D' else 'hour'} average"
        fig.add_scatter(x=xs, y=avg[start:], name=avg_name, mode="lines", legendrank=2,
                        line=dict(color=colour, width=2.6),
                        hovertemplate=f"<b>%{{y:{fmt}}}</b>  {avg_name}<extra></extra>")
        anchor = float(avg[-1])
    else:
        fig.add_scatter(x=xs, y=ys, name="Actual", mode="lines", legendrank=1, line=dict(color=colour, width=2.2),
                        hovertemplate=f"<b>%{{y:{fmt}}}</b>  Actual<extra></extra>")
        anchor = hist[-1]

    # what the model forecast for the backtest windows before it saw them: one dotted run per window
    pred = backtest(fc, facts)
    if pred:
        tail, step = dates[-len(pred):], h if len(pred) % h == 0 else len(pred)
        bx: list[Any] = []
        by: list[Any] = []
        for i in range(0, len(pred), step):
            if bx:
                bx.append(None)
                by.append(None)
            bx += tail[i:i + step]
            by += pred[i:i + step]
        seen += pred
        fig.add_scatter(x=bx, y=by, name="Backtest forecasts", mode="lines", legendrank=3, connectgaps=False,
                        line=dict(color=look.rgba(MODEL_INK, 0.7), width=2, dash="dot"),
                        hovertemplate=f"<b>%{{y:{fmt}}}</b>  Backtest forecast<extra></extra>")

    # the forecast and its band, joined to the line it continues
    fd, fv = list(fc["forecast_dates"]), [float(v) for v in fc["forecast"]]
    lo, hi = [float(v) for v in fc.get("lower") or []], [float(v) for v in fc.get("upper") or []]
    band = len(lo) == len(fv) == len(hi) and bool(fv)
    last = dates[-1]
    seen += fv + [anchor]
    if band:
        seen += lo + hi
        fig.add_scatter(x=[last] + fd + fd[::-1] + [last], y=[anchor] + hi + lo[::-1] + [anchor], fill="toself",
                        mode="lines", name="80% range", legendrank=5, line=dict(width=0),
                        fillcolor=look.rgba(colour, 0.15), hoverinfo="skip")
    fig.add_scatter(x=[last, fd[0]], y=[anchor, fv[0]], mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=MODEL_INK, width=2.4, dash="dash"))
    hover = f"<b>%{{y:{fmt}}}</b>  Forecast"
    if band:
        hover += f" · 80%: %{{customdata[0]:{fmt}}} to %{{customdata[1]:{fmt}}}"
    fig.add_scatter(x=fd, y=fv, name="Forecast", mode="lines", legendrank=4,
                    line=dict(color=MODEL_INK, width=2.4, dash="dash"),
                    customdata=list(zip(lo, hi)) if band else None, hovertemplate=hover + "<extra></extra>")

    # the periods the anomaly scan flagged, in the reserved alert red and the Anomalies view's diamonds
    pts = [p for p in flags(fc, anomalies) if p[0] >= start]
    if pts:
        fig.add_scatter(x=[p[1] for p in pts], y=[p[2] for p in pts], mode="markers", name=f"Flagged {one}",
                        legendrank=6, customdata=["▲ Spike" if p[3] == "spike" else "▼ Dip" for p in pts],
                        marker=dict(color=look.CRITICAL, size=11, symbol="diamond",
                                    line=dict(color=look.SURFACE, width=2)),
                        hovertemplate="<b>%{customdata}</b>  flagged, see Anomalies<extra></extra>")

    # where the history ends, and the label: above the band when there is room there, else below it
    fig.add_shape(type="line", x0=last, x1=last, y0=0, y1=1, yref="paper", layer="below",
                  line=dict(color=NOW_LINE, width=1))
    top, bottom = max(hi if band else fv), min(lo if band else fv)
    y_lo, y_hi = min(seen), max(seen)
    span = (y_hi - y_lo) or 1.0
    above = y_hi - top >= 0.16 * span or y_hi - top >= bottom - y_lo
    fig.add_annotation(x=fd[-1], y=top if above else bottom, xanchor="right", yanchor="bottom" if above else "top",
                       yshift=8 if above else -8, showarrow=False, align="right", text=label(fc, unit),
                       font=dict(color=LABEL_INK, size=12), bgcolor=PLATE, borderpad=4)

    fig.update_layout(height=420, hovermode="x unified", margin=dict(l=6, r=6, t=34, b=6),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text="", traceorder="normal"),
                      xaxis=dict(showspikes=True, spikemode="across", hoverformat=HOVER_DATE.get(freq, "%d %b %Y")))
    return fig


def table(fc: dict[str, Any]) -> pd.DataFrame:
    """The forecast as rows, for readers who want the numbers rather than the hover."""
    cut = 16 if (fc.get("freq") or "") == "h" else 10
    return pd.DataFrame({"Date": [str(d)[:cut].replace("T", " ") for d in fc["forecast_dates"]],
                         "Forecast": fc["forecast"], "80% low": fc.get("lower") or None,
                         "80% high": fc.get("upper") or None})
