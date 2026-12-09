"""Streamlit front end. Talks only to the REST API, so it shows exactly what an API client gets.

Run:  streamlit run ui/app.py                      (finds the API on port 8000 or 8001)
      streamlit run ui/app.py -- --api http://127.0.0.1:9000     or set DIE_API_URL

Public demo (scripts/public_demo.py sets these): DIE_PUBLIC_MODE=1 hides the API address box, and DIE_ACCESS_CODE
makes every visitor enter the shared code before anything is shown.

Layout: a navigation row with live status from the GPU, a hero whose three panels show the selected dataset's
forecast, trust figures and anomalies over a cloud horizon, a control console (dataset, options, run, upload), then
the views in a sticky selector, and a glowing footer under every view. While an analysis runs, the agent circuit
lights up module by module. The assistant in the sidebar (POST /assistant, qwen3.8 with vision) explains anything on
the page from a question or a screenshot. Data identifiers are shown as words (look.human, look.prose). The look
lives in ui/look.py (HTML pieces), ui/theme.css and ui/fx.js.
"""
from __future__ import annotations

import base64
import io
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.errors import StreamlitAPIException

UI = Path(__file__).resolve().parent
sys.path.insert(0, str(UI))
import forecast_chart  # noqa: E402
import look  # noqa: E402
from access_gate import (  # noqa: E402
    AccessGate,
    RateLimit,
    VisitorUploads,
    client_address,
    wait_words,
)

st.set_page_config(page_title="Data Intelligence Engine", page_icon=str(UI / "emblem.svg"), layout="wide",
                   initial_sidebar_state="collapsed")
st.html(UI / "theme.css")
look.register_plotly_template()

PUBLIC =os.environ.get("DIE_PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes", "on"}
if PUBLIC:  # visitors get a plain message, never a traceback with file paths (the UI log keeps the details)
    st.set_option("client.showErrorDetails", "none")
SITE_URL = os.environ.get("DIE_SITE_URL", "https://data-intel-engine.vercel.app")
VIEWS = ["Overview", "Data & quality", "Charts", "Forecast", "Anomalies", "What-if", "Ask", "Trust & audit"]
CHART = {"displayModeBar": False}


def show(markup: str, **kw: Any) -> None:
    """Show HTML from ui/look.py. st.markdown keeps inline SVG, which st.html strips; look.esc() has escaped all data."""
    st.markdown(markup, unsafe_allow_html=True, **kw)


@st.cache_resource
def access_gate() -> AccessGate:
    """One gate shared by all sessions, so the limit on wrong codes survives page reloads."""
    return AccessGate(os.environ.get("DIE_ACCESS_CODE", ""))


# Fair use in the public demo: how often one visitor address may use the expensive actions. Questions (the guide and
# Ask) each keep the GPU busy for seconds and Ollama answers them one at a time; analysis runs take a minute.
LIMITS = {"question": ((6, 60.0), (60, 3600.0)), "analysis": ((2, 600.0), (6, 3600.0)),
          "upload": ((3, 600.0), (10, 86400.0))}
PUBLIC_UPLOAD_MB = int(os.environ.get("DIE_PUBLIC_UPLOAD_MB", "50"))


@st.cache_resource
def fair_use() -> RateLimit:
    return RateLimit(LIMITS)


@st.cache_resource
def visitor_uploads() -> VisitorUploads:
    return VisitorUploads(UI.parent / ".public" / "visitor_uploads.json")


def visitor() -> str:
    return client_address(dict(st.context.headers))


def my_questions() -> set[str]:
    """The questions this session sent to guarded SQL. In the public demo the audit view lists only these: other
    visitors' questions on a shared dataset are theirs."""
    return st.session_state.setdefault("my_questions", set())


def allowed(kind: str) -> str:
    """'' when this visitor may go ahead (always outside the public demo), else a sentence saying when they can."""
    if not PUBLIC:
        return ""
    wait = fair_use().take(kind, visitor())
    what = {"question": "questions", "analysis": "analysis runs", "upload": "uploads"}.get(kind, "requests")
    return (f"That is a lot of {what} in a short time for one visitor: the demo shares one GPU between everyone. "
            f"Please try again in {wait_words(wait)}." if wait else "")


def require_access() -> None:
    gate = access_gate()
    if not gate.enabled or st.session_state.get("access_ok"):
        return
    show(look.gate_stage())
    client = client_address(dict(st.context.headers))
    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        show(look.gate_intro())
    with right, st.container(key="gate"):  # the boarding pass (theme.css cuts its notches and draws the code strip)
        show(look.pass_head())
        with st.form("access", border=False):
            entered = st.text_input("Access code", type="password")
            submitted = st.form_submit_button("Enter the demo  →", type="primary", width="stretch")
        if submitted:
            if gate.check(client, entered):
                st.session_state["access_ok"] = True
                print(f"[access] code accepted from {client}", flush=True)  # shown by scripts/public_demo.py
                st.rerun()
            time.sleep(1)  # slows guessing down
            locked = gate.locked(client)
            print(f"[access] {'locked out' if locked else 'wrong code from'} {client}", flush=True)
            st.error("Too many wrong codes. Try again in 10 minutes." if locked else "That code is not right.")
        show(look.pass_foot())
    st.stop()


require_access()
st.html(f"<script>{(UI / 'fx.js').read_text(encoding='utf-8')}</script>", unsafe_allow_javascript=True)


# --------------------------------------------------------------------------- API helpers

@st.cache_resource
def http_client() -> httpx.Client:
    """One pooled HTTP client for every session and script run. A new httpx.Client per request cost about 170 ms on
    Windows (it loads the certificate bundle into a fresh SSL context, even for plain http) plus a new connection, and
    the page made several requests on every click."""
    return httpx.Client(timeout=600, limits=httpx.Limits(max_connections=32, max_keepalive_connections=16))


@st.cache_data(ttl=60, show_spinner=False)
def default_api_url() -> str:
    """DIE_API_URL, then `-- --api URL`, then the first local port that answers like this API."""
    if os.environ.get("DIE_API_URL"):
        return os.environ["DIE_API_URL"].rstrip("/")
    if "--api" in sys.argv[:-1]:
        return sys.argv[sys.argv.index("--api") + 1].rstrip("/")
    for port in (8000, 8001):
        url = f"http://127.0.0.1:{port}"
        try:
            if http_client().get(f"{url}/health", timeout=2).json().get("status") == "ok":
                return url
        except Exception:
            continue
    return "http://127.0.0.1:8000"


def _base() -> str:
    return st.session_state.get("api_url") or default_api_url()


def _request(base: str, method: str, path: str, timeout: float = 600, **kw: Any) -> tuple[bool, Any]:
    try:
        r = http_client().request(method, base + path, timeout=timeout, **kw)
    except httpx.HTTPError as e:
        return False, f"API not reachable at {base}: {e}"
    if r.status_code >= 400:
        try:
            err = r.json()
            return False, str(err.get("message") or err.get("detail") or look.human(err.get("error")) or r.status_code)
        except Exception:
            return False, f"HTTP {r.status_code}: {r.text[:300]}"
    return True, r.json()


@st.cache_data(ttl=3600, show_spinner=False, max_entries=500)
def _cached_get(base: str, path: str, params: tuple[tuple[str, Any], ...] = ()) -> tuple[bool, Any]:
    return _request(base, "GET", path, params=dict(params))


# Shared by all sessions for a few seconds: the status capsule asks every 5 s in every open page.
@st.cache_data(ttl=10, show_spinner=False)
def _health(base: str) -> tuple[bool, Any]:
    return _request(base, "GET", "/health", timeout=4)


@st.cache_data(ttl=2, show_spinner=False)
def _gpu(base: str) -> tuple[bool, Any]:
    return _request(base, "GET", "/system/gpu", timeout=4)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def _chart_bundle(base: str, ds_id: str, n: int) -> list[Any]:
    """Every chart's data at once, fetched in parallel (the first visit to Charts made the calls one after another)."""
    def one(i: int) -> Any:
        ok, out = _request(base, "GET", f"/datasets/{ds_id}/visualizations/{i}/data")
        return out if ok else None

    with ThreadPoolExecutor(max_workers=max(1, min(8, n))) as pool:
        return list(pool.map(one, range(n)))


def chart_bundle(ds_id: str, n: int) -> list[Any]:
    out = _chart_bundle(_base(), ds_id, n)
    if any(x is None for x in out):  # do not keep a failed fetch for an hour
        _chart_bundle.clear()
    return out


def clear_caches() -> None:
    """After an upload or an analysis run: reports, profiles and charts are read again."""
    _cached_get.clear()
    _chart_bundle.clear()


def call(method: str, path: str, quiet: bool = False, **kw: Any) -> Any:
    ok, out = _request(_base(), method, path, **kw)
    if not ok and not quiet:
        st.error(out)
    return out if ok else None


def get(path: str, quiet: bool = False, **params: Any) -> Any:
    """Cached GET for data that only changes after an upload or an analysis run (both clear the cache)."""
    ok, out = _cached_get(_base(), path, tuple(sorted(params.items())))
    if not ok:
        _cached_get.clear()  # do not keep errors
        if not quiet:
            st.error(out)
    return out if ok else None


def rows_df(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(payload.get("rows", []), columns=payload.get("columns", []))


def go_to(view: str) -> None:
    st.session_state["view"] = view
    st.session_state["jump"] = True


# --------------------------------------------------------------------------- navigation row and hero

if PUBLIC or not st.session_state.get("api_url"):  # visitors must not be able to point this server elsewhere
    st.session_state["api_url"] = default_api_url()
_ok_health, _h = _health(st.session_state["api_url"])
health = _h if _ok_health else None
catalog: list[dict[str, Any]] = get("/agents", quiet=True) or []
n_agents = len(catalog) or 8
VERSION = f"v{health['version']}" if health and health.get("version") else ""


@st.fragment(run_every=5)
def live_status() -> None:
    ok_h, h = _health(_base())
    ok_g, g = _gpu(_base())
    show(look.telemetry(h if ok_h else None, g if ok_g else None), width="content")


with st.container(horizontal=True, key="nav", vertical_alignment="center", horizontal_alignment="distribute"):
    st.html(look.brand(health), width="content")
    show(look.emblem(), width="content")
    live_status()

if not health:
    st.error(f"The analysis API is not reachable at {_base()}. Start it with `python -m dataintel.api` "
             "or point this page at it with DIE_API_URL.")
hero_slot = st.container()

# --------------------------------------------------------------------------- control console

if msg := st.session_state.pop("flash", None):
    st.toast(msg, icon=":material/check_circle:")
all_datasets = get("/datasets", quiet=not health) or []
datasets = ([d for d in all_datasets if visitor_uploads().visible(d["dataset_id"], visitor())] if PUBLIC
            else all_datasets)  # in the public demo an upload is private to the visitor who sent it
start = no_llm = refresh = shared = False
with st.container(key="console"):
    cols = st.columns([2.7, 1.25, 1.0, 1.6, 0.95], vertical_alignment="bottom")
    if datasets:
        ids = [d["dataset_id"] for d in datasets]
        labels = {d["dataset_id"]: f"{look.human(d['name'])}  ·  {look.domain_label(d.get('domain')) or 'Unknown domain'}"
                  + ("  ·  older pipeline version" if d.get("outdated") else "") for d in datasets}
        cur = st.session_state.get("ds")
        st.session_state["ds"] = cols[0].selectbox("Dataset", ids, index=ids.index(cur) if cur in ids else 0,
                                                   format_func=lambda i: labels[i])
    else:
        cols[0].caption("No datasets yet: upload one to begin.")
    ds = st.session_state.get("ds") if datasets else None
    # In the public demo the demo's own datasets keep their saved report, which every visitor sees: a run with other
    # options would replace it for everyone. A visitor's own upload is private and can be rerun with any options.
    shared = bool(PUBLIC and ds and not visitor_uploads().owned(ds))
    fixed = "The demo's own datasets keep the report every visitor sees. Upload a file to try this." if shared else None
    no_llm = cols[1].toggle("Without LLM (faster)", value=False, disabled=not ds or shared, help=fixed,
                            key=f"no_llm_{shared}")
    refresh = cols[2].toggle("Ignore cache", value=False, disabled=not ds or shared, help=fixed,
                             key=f"refresh_{shared}")
    if shared:  # also when a client sends a value for the disabled toggles
        no_llm = refresh = False
    start = cols[3].button("Run multi-agent analysis", type="primary", width="stretch", disabled=not ds)
    with cols[4].popover("Upload", width="stretch"):
        if not PUBLIC:
            st.text_input("API URL", key="api_url")
        up = st.file_uploader("CSV, Excel or JSON", type=["csv", "tsv", "txt", "xlsx", "xls", "json", "jsonl", "ndjson"],
                              help=f"Up to {PUBLIC_UPLOAD_MB} MB. Only you will see the dataset." if PUBLIC else None)
        if up is not None and st.button("Ingest", type="primary"):
            meta = None
            if PUBLIC and up.size > PUBLIC_UPLOAD_MB * 1024 * 1024:
                st.error(f"That file is {up.size / 2**20:.0f} MB; the demo takes files up to {PUBLIC_UPLOAD_MB} MB.")
            elif PUBLIC and visitor_uploads().full():
                st.error("The demo's space for visitor uploads is full. Try one of the datasets in the list.")
            elif wait := allowed("upload"):
                st.error(wait)
            else:
                with st.spinner("Ingesting, cleaning and profiling..."):
                    meta = call("POST", "/datasets", files={"file": (up.name, up.getvalue())})
            if meta:
                known = {d["dataset_id"] for d in all_datasets}
                if PUBLIC and (meta["dataset_id"] not in known or visitor_uploads().owned(meta["dataset_id"])):
                    visitor_uploads().add(meta["dataset_id"], visitor())  # a demo dataset sent again stays public
                clear_caches()
                st.session_state["ds"] = meta["dataset_id"]
                rows = sum(t["rows"] for n, t in meta["tables"].items() if not n.endswith("__raw"))
                st.session_state["flash"] = f"{look.human(meta['name'])}: {rows:,} rows ingested"
                st.rerun()

run_slot = st.container(key="runarea")


def run_analysis(ds_id: str, name: str) -> None:
    """Start an analysis and light the agent circuit as the job reports each agent starting and finishing."""
    res = call("POST", f"/datasets/{ds_id}/analyze", json={"no_llm": no_llm, "refresh": refresh})
    failed = None
    if res and res.get("cached"):  # nothing ran: say so instead of reloading in silence
        st.session_state["flash"] = ("Saved report shown: the demo's own datasets keep the report every visitor sees."
                                     if shared else
                                     "Saved report shown (same data and options). Turn on Ignore cache to rerun.")
    if res and res.get("job_id"):
        with run_slot:
            show(look.run_head(name))
            board = st.empty()
            box = st.status("Agent log", expanded=False)
        states: dict[str, dict[str, Any]] = {a["name"]: {"status": "pending"} for a in catalog}
        began: dict[str, float] = {}
        seen, t0 = 0, time.time()
        while True:
            job = call("GET", f"/jobs/{res['job_id']}", params={"include_result": False})
            if not job:
                break
            for ev in job["events"][seen:]:
                agent = ev.get("agent")
                if agent in states and ev["status"] == "started":
                    began[agent] = float(ev.get("ts") or time.time())
                    states[agent] = {"status": "running", "elapsed": 0.0}
                elif agent in states and ev["status"] in ("done", "failed"):
                    states[agent] = {"status": ev["status"], "seconds": (ev.get("duration_ms") or 0) / 1000}
                if ev["status"] in ("done", "failed"):
                    mark = "✓" if ev["status"] == "done" else "✗ Failed:"
                    box.write(f"{mark} {look.prose(ev.get('message') or look.SHORT.get(ev['agent'], ev['agent']), cap=True)}"
                              f" · {(ev.get('duration_ms') or 0) / 1000:.1f} s")
            seen = len(job["events"])
            for agent, s in states.items():
                if s["status"] == "running":
                    s["elapsed"] = max(0.0, time.time() - began.get(agent, time.time()))
            if catalog:  # markdown, not st.html: st.html strips the SVG
                board.markdown(look.circuit(catalog, states), unsafe_allow_html=True)
            if job["status"] in ("done", "failed"):
                failed = job["error"] if job["status"] == "failed" else None
                box.update(label=f"Agent log · analysis {job['status']}", state="error" if failed else "complete")
                if not failed:
                    st.session_state["flash"] = f"{look.human(name)}: analysis finished in {time.time() - t0:.0f} s"
                break
            time.sleep(1)
    clear_caches()
    if failed:
        run_slot.error(f"Analysis failed: {failed}")
    else:
        st.rerun()


# --------------------------------------------------------------------------- the guide (assistant in the sidebar)

GUIDE_FILES = ["png", "jpg", "jpeg", "webp"]
GUIDE_TIPS = {
    "Overview": ["What am I looking at?", "What does the trust ring measure?", "What does unsupported claims mean?"],
    "Data & quality": ["How is the quality score worked out?", "What do the roles in the schema mean?",
                       "What are formulas discovered?"],
    "Charts": ["How are the charts chosen?", "What does the amber badge mean?", "How do I read these charts?"],
    "Forecast": ["Why is this model the best?", "What is MASE?", "What does the shaded band mean?"],
    "Anomalies": ["What is a robust z score?", "How do I read the drivers table?", "Why was this period flagged?"],
    "What-if": ["Formula or model: what is the difference?", "What does holdout R² tell me?",
                "How do I read the sensitivity chart?"],
    "Ask": ["Which questions go to SQL?", "What does abstained mean?", "How are the numbers checked?"],
    "Trust & audit": ["What does verified mean?", "What is in the fact registry?", "What does coverage mean?"],
}
GUIDE_ROUTE = {"data": "Computed with guarded SQL · logged in Trust & audit", "policy": "Refused by the policy check"}


def to_image(file: Any) -> tuple[str, bytes] | None:
    """An uploaded screenshot as (base64 JPEG for the model, small thumbnail). The long side is cut to 1,600 px:
    text stays legible and the request stays small."""
    from PIL import Image  # installed with Streamlit

    try:
        im = Image.open(io.BytesIO(file.getvalue()))
        im.load()
    except Exception:
        return None
    if im.mode in ("RGBA", "LA", "P"):  # flatten transparency onto the page colour
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (5, 6, 12, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    im.thumbnail((1600, 1600))
    full, thumb = io.BytesIO(), io.BytesIO()
    im.save(full, "JPEG", quality=88)
    small = im.copy()
    small.thumbnail((240, 240))
    small.save(thumb, "JPEG", quality=80)
    return base64.b64encode(full.getvalue()).decode("ascii"), thumb.getvalue()


def model_words(gen: dict[str, Any] | None) -> str:
    """What the language model did for one answer: 'qwen3.8:27b on the GPU · 212 tokens at 41 tokens/s', or that the
    response cache answered. Empty when no model call was needed (a policy refusal, a cached Ask answer)."""
    gen = gen or {}
    if not gen.get("calls"):
        return ""
    model = str(gen.get("model") or "the model")
    if gen.get("from_cache") == gen.get("calls"):
        return f"{model} · from the response cache"
    where = str(gen.get("processor") or "")
    head = (f"{model} on the {where}" if where in ("GPU", "CPU") else
            f"{model}, {where.removesuffix(' GPU')} on the GPU" if where else model)
    speed = (f"{int(gen.get('tokens') or 0):,} tokens at {float(gen['tokens_per_s']):.0f} tokens/s"
             if gen.get("tokens_per_s") else "")
    return " · ".join(p for p in (head, speed) if p)


def guide_caption(res: dict[str, Any]) -> str:
    words = model_words(res.get("generation"))
    if res.get("route") in GUIDE_ROUTE:
        return " · ".join(p for p in (GUIDE_ROUTE[res["route"]], words) if p)
    if res.get("route") != "explain":
        return ""
    cc = res.get("claim_check") or {}
    checked = int(cc.get("supported") or 0) + int(cc.get("untagged_supported") or 0)
    parts = [words or str(res.get("model") or ""), f"{(res.get('timings_ms') or {}).get('total', 0) / 1000:.1f} s"]
    if res.get("images"):
        parts.append(f"read {res['images']} image{'s' if res['images'] != 1 else ''}")
    if checked:
        parts.append(f"{checked} number{'s' if checked != 1 else ''} checked against the facts")
    if cc.get("unsupported"):
        parts.append(f"{cc['unsupported']} could not be verified")
    return " · ".join(p for p in parts if p)


def ask_guide_tip(question: str) -> None:
    st.session_state["guide_q"] = question


def rerun_fragment() -> None:
    """Rerun the running fragment; the whole page when the fragment is drawn as part of a full run (Streamlit refuses
    a fragment rerun there), e.g. for a question that came in together with a click elsewhere."""
    try:
        st.rerun(scope="fragment")
    except StreamlitAPIException:
        st.rerun()


@st.fragment
def guide_panel() -> None:
    """The assistant: explains anything on the page from a question and optional screenshots (POST /assistant)."""
    show(look.guide_head(health))
    log: list[dict[str, Any]] = st.session_state.setdefault("guide_log", [])
    view = st.session_state.get("view") or VIEWS[0]
    if not log:
        show('<p class="lx-guidetip">Try asking</p>')
        with st.container(key="guide_tips", gap="small"):
            for i, tip in enumerate(GUIDE_TIPS.get(view, GUIDE_TIPS["Overview"])):
                st.button(tip, key=f"gtip_{i}", on_click=ask_guide_tip, args=(tip,), width="stretch")
    for m in log:
        with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/explore:"):
            if m.get("thumbs"):
                st.image(m["thumbs"], width=88)
            st.markdown(m["text"])
            if m.get("note"):
                st.caption(m["note"])
    pending = st.container()  # the new question stands here while the answer is written
    sent = st.chat_input("Ask about anything on this page", key="guide_in", accept_file="multiple",
                         file_type=GUIDE_FILES)
    text, files = ((sent.text or "").strip(), list(sent.files or [])) if sent else (st.session_state.pop("guide_q", ""), [])
    if text or files:
        pics = [p for p in (to_image(f) for f in files[:3]) if p]
        if files and not pics:
            st.toast("That file could not be read as an image.", icon=":material/error:")
            return
        text = text or "What is this part of the page, and what does it mean?"
        if wait := allowed("question"):
            log.extend([{"role": "user", "text": text}, {"role": "assistant", "text": wait, "note": ""}])
            rerun_fragment()
        # Every st.* call and every session_state access is a point where a click elsewhere on the page stops this
        # run. The question is kept until it has been sent, so a run stopped before that sends it again.
        st.session_state["guide_wait"] = {"text": text, "pics": pics, "view": view}
    job = st.session_state.get("guide_wait")
    if not job:
        return
    text, pics, mine, base = job["text"], job["pics"], my_questions(), _base()
    payload = {"question": text[:2000], "dataset_id": st.session_state.get("ds"), "view": job["view"],
               "images": [b for b, _ in pics],
               "history": [{"role": m["role"], "content": m["text"][:3900]} for m in log[-6:]]}
    with pending:
        with st.chat_message("user", avatar=":material/person:"):
            if pics:
                st.image([t for _, t in pics], width=88)
            st.markdown(text)
        with st.chat_message("assistant", avatar=":material/explore:"), st.spinner("Reading the page..."):
            del st.session_state["guide_wait"]  # the last stop point before the answer is saved
            ok, res = _request(base, "POST", "/assistant", timeout=300, json=payload)
            log.append({"role": "user", "text": text, "thumbs": [t for _, t in pics]})
            log.append({"role": "assistant", "text": look.prose(res.get("answer") or "", cap=True),
                        "note": guide_caption(res)} if ok else
                       {"role": "assistant", "text": f"The guide could not answer: {res}", "note": ""})
            if ok and res.get("data_question"):  # handed to guarded SQL: an audit line of this visitor's
                mine.add(str(res["data_question"]).strip())
    rerun_fragment()


with st.sidebar:
    guide_panel()
show(look.guide_launcher())

if start and ds:
    saved = shared and (get(f"/datasets/{ds}") or {}).get("has_report")  # shows the saved report: costs nothing
    if not saved and (wait := allowed("analysis")):
        st.toast(wait, icon=":material/hourglass_top:")
    else:
        run_analysis(ds, next((d["name"] for d in datasets if d["dataset_id"] == ds), ds))

if not ds:
    with hero_slot:
        show(look.hero(look.fan(None, {}), n_agents))
    show(look.landing(None, None, n_agents, VERSION, SITE_URL))
    st.stop()

report = get(f"/datasets/{ds}/report", quiet=True) if (get(f"/datasets/{ds}") or {}).get("has_report") else None
profile = get(f"/datasets/{ds}/profile") or {}
facts: dict[str, Any] = (report or {}).get("facts") or {}
with hero_slot:
    show(look.hero(look.fan(report, profile), n_agents))

tabs = st.tabs(VIEWS, key="view", on_change="rerun")
if st.session_state.pop("jump", False):  # a closing tile switched the view: bring the strip back into sight
    st.html("<script>setTimeout(() => document.querySelector('[data-testid=\"stTabs\"]')"
            "?.scrollIntoView({behavior: 'smooth', block: 'start'}), 80)</script>", unsafe_allow_javascript=True)


TYPE_LABEL = {"datetime": "Date and time", "boolean": "Yes / no"}
ROUTES = {"sql": "Guarded SQL", "insight": "Search over the analysis", "mixed": "SQL and analysis search",
          "method": "Methodology notes", "policy": "Policy check"}


def readable(df: pd.DataFrame) -> pd.DataFrame:
    """Column headers as words for display (net_amount -> Net amount), unless two would read the same."""
    names = [look.human(c) for c in df.columns]
    return df.set_axis(names, axis=1) if len(set(names)) == len(names) else df


def status_label(status: Any) -> str:
    s = str(status or "")
    return "OK" if s.lower() == "ok" else look.prose(s, cap=True)


def no_report(what: str) -> None:
    show(f'<p class="lx-ghost" style="text-align:center">Run the analysis to see {look.esc(what)}.</p>')


# --------------------------------------------------------------------------- overview

def view_overview() -> None:
    show(look.dataset_head(profile, report))
    if not report:
        no_report("the summary, KPIs and insights")
        return
    show(look.flap_board(report, profile))
    show(look.instruments(report))
    show(look.summary(report))
    kpis = (report.get("bi") or {}).get("kpis", [])
    if kpis:
        show(look.chapter("Key figures", "The numbers that<br><em>matter</em> here",
                             "Rules propose the standard measures and the LLM may add domain KPIs. Each one is "
                             "computed in SQL and checked like every other number.") + look.kpis(kpis, facts))
    if report.get("insights"):
        show(look.chapter("Insights", "What changed,<br><em>and why</em> it matters",
                             "Written by the narrator from verified facts only. Hover a highlighted number to see "
                             "where it came from.") + look.insights(report["insights"], facts))
    if report.get("recommendations"):
        show(look.chapter("Recommendations", "What to do <em>next</em>")
             + look.recommendations(report["recommendations"], facts))
    if catalog and report.get("agents"):
        total = (report.get("runtime") or {}).get("total_seconds") or 0
        show(look.chapter("Agent circuit", f"{look.count_word(len(catalog))} agents.<br><em>One</em> verified report.",
                             "Profiling feeds the specialists, which run in parallel. The narrator writes only from "
                             "their facts, then an independent validator re-computes every number.")
                + look.circuit(catalog, look.states_from_report(report), replay=True)
                + f'<p class="lx-circnote">A replay of this report\'s run, {total:.0f} s in total. Each module shows '
                  'its real time; hover one for what it does.</p>')
    n_charts = len(get(f"/datasets/{ds}/visualizations", quiet=True) or [])
    if cards := look.tickets(report, profile, VIEWS, n_charts):
        show(look.rail_head())
        with st.container(horizontal=True, key="rail", gap="medium"):  # theme.css: one scrolling row
            for key, view, card in cards:
                with st.container(key=f"tk_{key}"):  # the card is a button laid over the art, like a ticket
                    show(card)
                    st.button(f"Open the {view} view", key=f"go_{key}", on_click=go_to, args=(view,), width="stretch")
    show(look.closing_head(n_agents))
    with st.container(horizontal=True, key="pills", horizontal_alignment="center", gap="medium"):
        st.button("Ask the data  →", key="go_ask", on_click=go_to, args=("Ask",))
        st.button("Audit every number  →", key="go_audit", on_click=go_to, args=("Trust & audit",))


# --------------------------------------------------------------------------- data & quality

def view_quality() -> None:
    show(look.chapter("Data & quality", "What the data is,<br><em>and how clean</em> it is",
                         "Types, roles, time grain and formulas are inferred from the values, not from column names."))
    cols_df = pd.DataFrame([{"Column": look.human(c["name"]), "Name in the file": c["original_name"],
                             "Type": TYPE_LABEL.get(c["semantic_type"], look.human(c["semantic_type"])),
                             "Role": look.human(c["role"]), "Missing %": c["missing_pct"], "Distinct values": c["n_unique"],
                             "Description": look.prose(c.get("description", ""), cap=True)}
                            for c in profile.get("columns", [])])
    with st.container(key="glass_schema"):
        show(look.card_head("Detected schema", f"{len(cols_df)} columns · "
                                               f"{look.domain_label(profile.get('domain')) or 'unknown domain'}"))
        st.dataframe(cols_df, width="stretch", hide_index=True)
        if profile.get("relationships"):
            show(look.card_head("Formulas discovered in the data",
                                   "; ".join(look.prose(r["formula"], cap=True) for r in profile["relationships"])))
    q = get(f"/datasets/{ds}/quality")
    if q:
        rep = q["report"]
        show(look.chapter("Quality", f"{rep['score']:.1f} <em>out of</em> 100",
                             "Four dimensions, each scored from the issues found below."))
        left, right = st.columns([1, 1.7], gap="medium")
        with left:
            show(look.meters(rep["dimensions"]))
        with right, st.container(key="glass_issues"):
            show(look.card_head("Issues found", f"{len(rep['issues'])} kinds of issue"))
            st.dataframe(pd.DataFrame([{"Severity": look.SEVERITY.get(i["severity"], look.human(i["severity"])),
                                        "Issue": look.human(i["type"]),
                                        "Column": look.human(i.get("column")) if i.get("column") else "—",
                                        "Rows": i["count"], "Share %": i["pct"],
                                        "Examples": str(i.get("examples", ""))[:80], "Fact": i.get("fact_id")}
                                       for i in rep["issues"]]), width="stretch", hide_index=True)
    with st.expander("Data preview"):
        pv = get(f"/datasets/{ds}/preview", rows=100)
        if pv:
            st.dataframe(readable(rows_df(pv)), width="stretch")


# --------------------------------------------------------------------------- charts

def _fmt(values: Any) -> str:
    """A d3 number format for hover labels: whole numbers for large values, two decimals otherwise."""
    try:
        big = float(pd.to_numeric(pd.Series(values), errors="coerce").abs().max()) >= 1000
    except (TypeError, ValueError):
        big = False
    return ",.0f" if big else ",.2f"


def chart_figure(ch: dict[str, Any], df: pd.DataFrame, colours: look.ChartColours) -> go.Figure | None:
    """One chart, built with graph objects. Colours come from the page's ChartColours: a measure, or a member of a
    grouping, looks the same in every chart. Time charts get a crosshair and one tooltip for all their series."""
    t = ch["chart_type"]
    measure = look.prose(re.split(r"\s+(?:per|by)\s+", ch.get("title") or "")[0], cap=True) or "Value"
    fig = go.Figure()
    if t in ("line", "stacked_area"):
        fig.update_layout(hovermode="x unified", xaxis=dict(showspikes=True, spikemode="across", title="Period"),
                          yaxis_title=measure)
    if t == "line":
        f = _fmt(df[ch["y"]])
        fig.add_scatter(x=df[ch["x"]], y=df[ch["y"]], mode="lines", name=measure,
                        line=dict(color=colours.chart(ch), width=2), hovertemplate=f"%{{y:{f}}}<extra></extra>")
        fig.update_layout(showlegend=False)
        return fig
    if t == "stacked_area":
        dim, f = ch["color"], _fmt(df["value"])
        for name, colour in colours.members(dim, df[dim].dropna().unique()).items():
            part = df[df[dim].astype(str) == name]  # a 1.5 px line in the card colour keeps the layers apart
            fig.add_scatter(x=part["period"], y=part["value"], name=name, mode="lines", stackgroup="one",
                            line=dict(color=look.SURFACE, width=1.5), fillcolor=look.rgba(colour, 0.82),
                            hovertemplate=f"%{{y:{f}}}<extra></extra>")
        fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom",
                                                       title_text=""), margin=dict(t=30))
        return fig
    if t in ("bar", "hbar"):
        cat, horiz, f = ch["x"], t == "hbar", _fmt(df["value"])
        labels = df[cat].astype(str)
        dim = colours.split_dim(ch)
        cmap = colours.members(dim, df[cat].dropna().unique()) if dim else {}
        marks = [cmap.get(v, colours.chart(ch)) for v in labels] if cmap else colours.chart(ch)
        fig.add_bar(x=df["value"] if horiz else labels, y=labels if horiz else df["value"],
                    orientation="h" if horiz else "v", marker=dict(color=marks), name=measure,
                    hovertemplate=(f"%{{y}}: %{{x:{f}}}" if horiz else f"%{{x}}: %{{y:{f}}}") + "<extra></extra>")
        cat_axis, val_axis = dict(type="category", title=look.human(cat)), dict(title=measure)
        if horiz:  # largest on top, as the rows are sorted
            fig.update_layout(yaxis=dict(cat_axis, autorange="reversed"), xaxis=val_axis)
        else:
            fig.update_layout(xaxis=cat_axis, yaxis=val_axis)
        fig.update_layout(showlegend=False)
        return fig
    if t == "histogram":
        colour = colours.chart(ch)
        if {"bin_start", "bin_end", "count"} <= set(df.columns):  # binned by the API over every row
            lo, hi = df["bin_start"].astype(float), df["bin_end"].astype(float)
            width = (hi - lo).where(hi > lo, 1.0)
            fmt = _fmt(pd.concat([lo, hi]))
            fig.add_bar(x=(lo + hi) / 2, y=df["count"], width=width * 0.94, marker=dict(color=colour, cornerradius=2),
                        customdata=list(zip(lo, hi)),
                        hovertemplate=f"%{{customdata[0]:{fmt}}} to %{{customdata[1]:{fmt}}}<br>%{{y:,}} records"
                                      "<extra></extra>")
        else:  # an API from before the binning: raw values
            fig.add_histogram(x=df[ch["x"]], nbinsx=60, marker=dict(color=colour))
        fig.update_layout(showlegend=False, bargap=0, xaxis_title=look.human(ch["x"]), yaxis_title="Records")
        if ch.get("log_y"):
            fig.update_yaxes(type="log")
        return fig
    if t == "box":
        cat = ch["x"]
        dim = colours.split_dim(ch)
        cmap = colours.members(dim, df[cat].dropna().unique()) if dim else {}
        if "q1" in df.columns:  # five-number summaries computed by the API over every row
            for _, r in df.iterrows():
                colour = cmap.get(str(r[cat]), colours.chart(ch))
                fig.add_box(x=[str(r[cat])], q1=[r["q1"]], median=[r["median"]], q3=[r["q3"]], mean=[r["mean"]],
                            lowerfence=[r["lower_fence"]], upperfence=[r["upper_fence"]], name=str(r[cat]),
                            boxpoints=False, line=dict(color=colour, width=1.5), fillcolor=look.rgba(colour, 0.22))
        else:
            fig.add_box(x=df[cat].astype(str), y=df[ch["y"]], marker=dict(color=colours.chart(ch)), boxpoints=False)
        fig.update_layout(showlegend=False, xaxis=dict(type="category", title=look.human(cat)),
                          yaxis_title=look.human(ch["y"]))
        if ch.get("log_y"):
            fig.update_yaxes(type="log")
        return fig
    if t == "scatter":
        fx, fy = _fmt(df[ch["x"]]), _fmt(df[ch["y"]])
        fig.add_scatter(x=df[ch["x"]], y=df[ch["y"]], mode="markers",
                        marker=dict(color=colours.chart(ch), size=6, opacity=0.45, line=dict(width=0)),
                        hovertemplate=f"{look.human(ch['x'])} %{{x:{fx}}}<br>{look.human(ch['y'])} %{{y:{fy}}}"
                                      "<extra></extra>")
        fig.update_layout(showlegend=False, xaxis_title=look.human(ch["x"]), yaxis_title=look.human(ch["y"]))
        return fig
    if t == "heatmap":
        pv = df.pivot_table(index=ch["y"], columns=ch["x"], values="value", aggfunc="sum")
        n = len(look.SEQUENTIAL) - 1
        fig.add_heatmap(z=pv.values, x=[str(c) for c in pv.columns], y=[str(i) for i in pv.index],
                        colorscale=[[i / n, c] for i, c in enumerate(look.SEQUENTIAL)], colorbar=dict(title=measure),
                        hovertemplate=f"%{{y}} · %{{x}}: %{{z:{_fmt(df['value'])}}}<extra></extra>")
        fig.update_layout(xaxis=dict(type="category", title=look.human(ch["x"])),
                          yaxis=dict(type="category", title=look.human(ch["y"])))
        return fig
    return None


def page_colours() -> look.ChartColours:
    """The page's chart colours, from the chart list (cached) and the profile: the same in every view."""
    return look.ChartColours(get(f"/datasets/{ds}/visualizations", quiet=True) or [], profile)


def view_charts() -> None:
    show(look.chapter("Charts", "Chosen for the data,<br><em>checked</em> before shown",
                         "Each chart type is picked from the column roles and scored against chart lint rules."))
    charts = get(f"/datasets/{ds}/visualizations") or []
    bundle = chart_bundle(ds, len(charts))
    colours = look.ChartColours(charts, profile)
    grid = st.columns(2, gap="medium")
    for i, (ch, data) in enumerate(zip(charts, bundle)):
        if not data:
            continue
        df = rows_df(data)
        with grid[i % 2], st.container(key=f"glass_chart_{i}"):
            show(look.card_head(look.prose(ch["title"], cap=True), look.prose(ch["rationale"], cap=True),
                                   badge=look.prose("; ".join(ch["lint"]), cap=True) if ch["lint"] else "",
                                   tone="amber"))
            fig = chart_figure(ch, df, colours)
            if fig is None:
                st.dataframe(df)
                continue
            # Without a standoff Plotly pins the x-axis title to the bottom edge, where it clips: give it a fixed gap
            # under the tick labels and a margin with room to spare (automargin still grows it for long labels)
            fig.update_xaxes(title_standoff=8)
            fig.update_layout(height=320, margin=dict(l=6, r=6, b=44, t=fig.layout.margin.t or 6))
            st.plotly_chart(fig, theme=None, config=CHART, key=f"chart_{i}")


# --------------------------------------------------------------------------- forecast

@st.fragment
def forecast_card(fc: dict[str, Any], fact_map: dict[str, Any], flagged: list[dict[str, Any]], colour: str,
                  unit: str) -> None:
    """The forecast chart and its window switch. A fragment, so flipping the switch redraws only this. Colour is the
    one this measure has in the charts; flagged are the anomaly scan's periods (forecast_chart keeps this series')."""
    full = False
    if forecast_chart.has_more(fc):
        full = st.toggle(f"Full history ({len(fc['history'])} {unit})", value=False, key="fc_full",
                         help="Off: the backtest window and the forecast, where single periods can be told apart.")
    with st.container(key="glass_forecast"):
        fig = forecast_chart.figure(fc, fact_map, flagged, colour, _fmt(fc["history"]), unit, full=full)
        st.plotly_chart(fig, theme=None, config=CHART, key="fc_chart")


def view_forecast() -> None:
    fc = (report or {}).get("forecast") or {}
    if not fc or fc.get("skipped") or fc.get("error"):
        show(look.chapter("Forecast", "No forecast yet"))
        st.info(fc.get("skipped") or fc.get("error") or "Run the analysis to see the forecast.")
        return
    unit = look.FREQ_UNITS.get(profile.get("analysis_freq") or "", "periods")
    tested = forecast_chart.backtest(fc, facts)
    show(look.chapter("Forecast", f"{look.esc(look.prose(fc['metric'], cap=True))}:<br>the <em>next</em> "
                                  f"{fc['horizon']} {unit}",
                         f"The best model in a rolling-origin backtest was "
                         f"<b>{look.esc(look.model_name(fc['best_model']))}</b>. "
                         + (f"Dotted: its forecasts for the last {len(tested)} {unit}, made before it saw them. "
                            if tested else "") + "The band is its 80% interval."))
    flagged = ((report or {}).get("anomalies") or {}).get("time_anomalies") or []
    forecast_card(fc, facts, flagged, page_colours().of(look.subject(fc["metric"])), unit)
    with st.expander("Forecast values"):
        num = "{:" + _fmt(fc["forecast"]) + "}"
        st.dataframe(forecast_chart.table(fc).style.format({"Forecast": num, "80% low": num, "80% high": num},
                                                           na_rep="—"), width="stretch", hide_index=True)
    tr = fc.get("trend") or {}
    change = facts.get((fc.get("fact_ids") or {}).get("forecast_change") or "")
    show(look.stat_tiles([("Change vs the previous window", change.get("display", "—") if change else "—",
                              f"next {fc['horizon']} {unit} against the last {fc['horizon']}"),
                             ("Trend (Mann-Kendall)", look.prose(str(tr.get("direction") or "—"), cap=True),
                              f"p = {tr.get('p_value', 0):.3g}"),
                             ("Sen's slope", f"{tr.get('sens_slope', 0):,.2f}", "per period"),
                             ("Backtest", f"{fc['backtest_folds']} folds",
                              f"Baseline: {look.model_name(fc['baseline'])}")]))
    board = pd.DataFrame([{"Model": look.model_name(s.get("model")), "MAE": s.get("mae"), "RMSE": s.get("rmse"),
                           "sMAPE": s.get("smape"), "MASE": s.get("mase"), "Skill vs baseline": s.get("skill_vs_baseline_pct"),
                           "Status": status_label(s.get("status"))} for s in fc["leaderboard"]])
    with st.container(key="glass_board"):
        show(look.card_head("Backtest leaderboard",
                               f"Rolling origin, {fc['backtest_folds']} folds × {fc['horizon']} {unit}; baseline: "
                               f"{look.model_name(fc['baseline'])}; skill is the MAE improvement over the baseline."))
        st.dataframe(board.style.format({"MAE": "{:,.2f}", "RMSE": "{:,.2f}", "sMAPE": "{:.2f}", "MASE": "{:.3f}",
                                         "Skill vs baseline": "{:+.1f}%"}, na_rep="—"),
                     width="stretch", hide_index=True)
    if fc.get("notes"):
        st.caption(look.prose(" ".join(fc["notes"]), cap=True))


# --------------------------------------------------------------------------- anomalies

def view_anomalies() -> None:
    an = (report or {}).get("anomalies") or {}
    show(look.chapter("Anomalies", "Unusual periods,<br><em>explained</em>",
                         "Expected values come from STL trend and seasonality; each flag names the segments that "
                         "drove it, and an XAI model says why."))
    if not an:
        no_report("anomalies")
        return
    with st.expander("How a period gets flagged"):
        st.caption(f"Scanned: {', '.join(look.prose(m) for m in an.get('metrics_scanned', []))}. Expected values come from STL trend + "
                   "seasonality; a period is flagged when its deviation is beyond the threshold in units of the "
                   "spread of ordinary deviations (measured on open periods only and corrected for what the fit "
                   "absorbs), or as part of a run of moderate deviations in one direction that together are "
                   "significant. A metric that is zero in most periods is compared with its seasonal average and "
                   "plain z-score instead, and its change is shown in its own units, not as a percentage.")
    if any(a.get("xai") for a in an.get("time_anomalies", [])):
        with st.expander("How the XAI model explains why"):
            st.caption("For each flagged period an XGBoost classifier learns to tell the records behind it from the "
                       "records behind comparable ordinary periods (the same point in the season; every ordinary period "
                       "when there are too few). A record weighs what the metric counts: 1 for a count, its value for a "
                       "total, the cases for a rate, how far it lies past the usual average for an average. Exact "
                       "TreeSHAP splits every prediction over the columns, and the bars show each column's share. A "
                       "column is named only when the data backs it: the period must differ from the comparable "
                       "periods by more than they differ from one another (a random-effects test), at 5% after a "
                       "Bonferroni correction for every input the model could have picked; a column that only echoes "
                       "the leading segment or a single record is left out. Out-of-fold AUC says how well the model "
                       "tells the two apart (0.5 is chance); a small segment can be named with an AUC near 0.5, as "
                       "the period's other records are ordinary. When one record covers at least half of the change, "
                       "the explanation names that record. The largest contributor in each card's table faces the "
                       "same test, and the explanation says so when the data does not back it. Every number it states is a "
                       "fact the Validation Agent recomputes: in SQL for the data, by ranks for the AUC, from the "
                       "stored attributions for the shares. On the six evaluation datasets it names the planted cause "
                       "in 18 of 18 incidents and a pattern in 5.4% of ordinary periods (a 5% test allows 5%). Unusual "
                       "single records get exact Shapley values of their outlier score.")
    if not an.get("time_anomalies"):
        show('<p class="lx-ghost" style="text-align:center">No period stands out from the noise.</p>')
    for i, a in enumerate(an.get("time_anomalies", [])):
        period = a["period"][:10] if a["period"][11:16] in ("", "00:00") else a["period"][:16].replace("T", " ")
        z = abs(float(a.get("z_score") or 0))
        zname = "z" if a.get("zero_share") is not None else "robust z"
        with st.container(key=f"glass_anom_{i}"):
            show(look.card_head(f"{look.prose(a['metric'], cap=True)} · {period}", look.prose(a["explanation"], cap=True),
                                   badge=f"{'▲ Spike' if a['direction'] == 'spike' else '▼ Dip'} · {zname} = {a['z_score']:.1f}",
                                   tone="rose" if z >= 8 else "amber" if z >= 5 else "frost"))
            if a.get("xai"):
                show(look.xai_block(a["xai"]))
            if a.get("drivers"):
                drv = pd.DataFrame(a["drivers"])
                drv["value"] = drv["value"].map(lambda v: "(missing)" if v is None else str(v))  # rows with no value
                if a.get("unit") == "fraction":  # rates of a yes/no flag: show as percentages
                    for col in ("actual", "expected"):
                        drv[col] = drv[col].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "")
                drv["dimension"] = drv["dimension"].map(look.human)
                drv = drv.rename(columns={"dimension": "Dimension", "value": "Value", "actual": "Actual",
                                          "expected": "Expected", "share_pct": "Share of change %",
                                          "baseline_share_pct": "Usual share %"})
                st.dataframe(drv[["Dimension", "Value", "Actual", "Expected", "Share of change %", "Usual share %"]]
                             .round(1), hide_index=True, width="stretch")
    with st.expander("Scanned series with flagged points"):
        series = an.get("series") or {}
        for (label, s), colour in zip(series.items(), page_colours().distinct(list(series))):
            fig = go.Figure()
            fig.add_scatter(x=s["dates"], y=s["values"], name=label, line=dict(color=colour, width=1.6))
            flagged = set(s["flagged"])
            pts = [(d, v) for d, v in zip(s["dates"], s["values"]) if d in flagged]
            if pts:  # flags wear the reserved alert red, as diamonds with a ring in the card colour
                fig.add_scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers", name="Anomaly",
                                marker=dict(color=look.CRITICAL, size=11, symbol="diamond",
                                            line=dict(color=look.SURFACE, width=2)))
            fig.update_layout(height=250, title=look.prose(label, cap=True), margin=dict(l=6, r=6, t=34, b=6),
                              showlegend=False)
            st.plotly_chart(fig, theme=None, config=CHART)
    if an.get("row_anomalies"):
        with st.expander(f"{len(an['row_anomalies'])} unusual individual records (Isolation Forest)"):
            rows = an["row_anomalies"]
            explained = any(r.get("xai") for r in rows)
            st.dataframe(pd.DataFrame([{"Row": r["row"], "Score": round(r["score"], 3),
                                        **{look.human(k): v for k, v in r["context"].items()},
                                        "Why it stands out": "; ".join(look.prose(x, cap=True) for x in r["reasons"]),
                                        **({"XAI: share of the score": look.row_xai(r)} if explained else {})}
                                       for r in rows]),
                         width="stretch", hide_index=True)
            if explained:
                st.caption("XAI: exact Shapley values split each record's outlier score over its measures, measured "
                           "from a typical record (every measure at its median); measures that are extreme together "
                           "share the credit.")


# --------------------------------------------------------------------------- what-if

def view_whatif() -> None:
    show(look.chapter("What-if", "Change a driver,<br><em>see</em> the outcome",
                         "Exact formula propagation when the data has one; otherwise a driver model with a bootstrap "
                         "band."))
    measures = profile.get("measures", [])
    if not measures:
        st.info("No numeric measures to simulate.")
        return
    with st.container(key="glass_whatif"):
        c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
        target = c1.selectbox("Target", measures, index=measures.index(profile["primary_measure"])
                              if profile.get("primary_measure") in measures else 0, format_func=look.human)
        driver = c2.selectbox("Change this driver", [m for m in measures if m != target] or measures,
                              format_func=look.human)
        pct = c3.slider("Change by (%)", -50, 100, 10)
        simulate = st.button("Simulate", type="primary")
    if simulate:
        res = call("POST", f"/datasets/{ds}/whatif", json={"target": target, "changes": [{"column": driver, "pct": pct}]})
        if res:
            r = res["result"]
            note = (f"Bootstrap 10–90% band: {r['interval_pct'][0]:+.2f}% to {r['interval_pct'][1]:+.2f}% · holdout "
                    f"R² {r['model_quality']['holdout_r2']:.3f}" if r.get("interval_pct") else f"{look.human(r['method'])} method")
            show(look.stat_tiles([(f"{look.human(r['target'])} in the scenario", f"{r['scenario_total']:,.2f}", note),
                                     ("Change", f"{r['delta_pct']:+.2f}%", f"{look.human(driver)} {pct:+d}%")]))
            st.write(look.prose(r.get("explanation", ""), cap=True))
            for w in r.get("warnings", []):
                st.warning(look.prose(w, cap=True))
            if r.get("caveat"):
                st.caption(look.prose(r["caveat"], cap=True))
            if r.get("sensitivity"):
                sens = pd.DataFrame(r["sensitivity"])
                name_col = "column" if "column" in sens else "feature"  # the API names the driver "column"
                drivers = sens[name_col].map(look.human)
                fig = go.Figure()
                # a diverging pair: blue for raising the driver, red for lowering it; the bars point either way
                for col, label, colour in (("plus_10_pct", "Driver +10%", look.PALETTE[0]),
                                           ("minus_10_pct", "Driver −10%", look.PALETTE[7])):
                    if col in sens:
                        fig.add_bar(x=sens[col], y=drivers, orientation="h", name=label, marker=dict(color=colour),
                                    hovertemplate="%{y}: %{x:+.2f}% of the target<extra>" + label + "</extra>")
                fig.update_layout(barmode="overlay", height=300, title="Sensitivity: effect of ±10% in each driver",
                                  legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text=""),
                                  xaxis=dict(title=dict(text="Change in the target (%)", standoff=8), zeroline=True),
                                  yaxis=dict(type="category", autorange="reversed"), margin=dict(t=60, b=44))
                with st.container(key="glass_sens"):
                    st.plotly_chart(fig, theme=None, config=CHART)


# --------------------------------------------------------------------------- ask

def starter_questions() -> list[str]:
    """Up to three questions built from this dataset: a ranking and a trend (guarded SQL) and a why about the
    strongest anomaly (search over the analysis), so a first visitor sees both routes work."""
    m, dims = profile.get("primary_measure"), profile.get("dimensions") or []
    out = []
    if m and dims:  # words, not snake_case, but no expanded abbreviations: the SQL route matches them to columns
        out.append(f"Which {spoken(dims[0])} has the highest total {spoken(m)}?")
    if m and profile.get("time_column"):
        out.append(f"How did the total {spoken(m)} change month by month?")
    flagged = ((report or {}).get("anomalies") or {}).get("time_anomalies") or []
    if flagged:
        a = max(flagged, key=lambda x: abs(float(x.get("z_score") or 0)))
        out.append(f"Why did the {look.prose(a['metric'])} {'spike' if a['direction'] == 'spike' else 'dip'} "
                   f"on {a['period'][:10]}?")
    return out


def spoken(name: Any) -> str:
    return str(name or "").replace("_", " ").strip()


def ask_this(question: str) -> None:
    st.session_state["ask_q"] = question


def view_ask() -> None:
    show(look.chapter("Ask", "Ask in plain English.<br>Get <em>checked</em> numbers.",
                         "Questions go to guarded SQL for exact numbers, to hybrid search over the analysis for why "
                         "and how, or to both. Every number in an answer comes from a verified fact or query."))
    hist = st.session_state.setdefault(f"chat_{ds}", [])
    if not hist and (starters := starter_questions()):
        show('<p class="lx-try">Try one of these</p>')
        with st.container(horizontal=True, key="starters", horizontal_alignment="center", gap="small"):
            for i, s in enumerate(starters):
                st.button(s, key=f"starter_{i}", on_click=ask_this, args=(s,))
    for h in hist:
        with st.chat_message("user"):
            st.write(h["q"])
        with st.chat_message("assistant"):
            st.write(look.prose(h["a"].get("answer", ""), cap=True))
            meta = h["a"]
            st.caption(" · ".join(p for p in (
                ROUTES.get(meta.get("route") or "", look.human(meta.get("route"))),
                f"{look.human(meta.get('confidence'))} confidence" if meta.get("confidence") else "",
                "From the cache" if meta.get("cached") else "",
                f"{meta.get('timings_ms', {}).get('total', 0):,.0f} ms", model_words(meta.get("generation")),
                "Abstained" if meta.get("abstained") else "", "Refused by policy" if meta.get("refused") else "") if p))
            if meta.get("sql") and meta["sql"].get("sql"):
                with st.expander("SQL query"):
                    st.code(meta["sql"]["sql"], language="sql")
                    st.dataframe(readable(pd.DataFrame(meta["sql"]["rows"], columns=meta["sql"]["columns"])),
                                 hide_index=True)
            if meta.get("retrieval"):
                with st.expander("Retrieved evidence"):
                    st.dataframe(pd.DataFrame([{"ID": x["id"], "Kind": look.human(x["kind"]),
                                                "Title": look.prose(x["title"], cap=True), "Score": x["score"],
                                                **{look.human(k): v for k, v in x["stage_scores"].items()}}
                                               for x in meta["retrieval"]["hits"]]), hide_index=True)
    pending = st.container()  # above the input box, where the answered question will stand
    q = (st.chat_input("Ask about this dataset, e.g. 'Why did revenue spike in March?'", key="ask_in")
         or st.session_state.pop("ask_q", None))
    if q and (wait := allowed("question")):
        st.toast(wait, icon=":material/hourglass_top:")
    elif q:  # kept until it has been sent: a click elsewhere stops this run at its next st.* call
        st.session_state[f"ask_wait_{ds}"] = q
    if q := st.session_state.get(f"ask_wait_{ds}"):
        my_questions().add(q.strip())
        base = _base()
        with pending:
            with st.chat_message("user"):  # show the question at once; the answer follows when it is ready
                st.write(q)
            with st.spinner("Thinking..."):
                del st.session_state[f"ask_wait_{ds}"]  # the last stop point before the answer is saved
                ok, ans = _request(base, "POST", f"/datasets/{ds}/ask", json={"question": q})
                if ok:
                    hist.append({"q": q, "a": ans})
        if not ok:
            st.error(ans)
        else:
            st.rerun()


# --------------------------------------------------------------------------- trust & audit

@st.fragment(run_every=5)
def machine_panel() -> None:
    ok, gpu = _gpu(_base())
    if not ok:
        return
    g, llm = gpu.get("gpu") or {}, gpu.get("llm") or {}
    if g.get("available"):
        window = int(g.get("window_s") or 10)
        show(look.stat_tiles([
            ("GPU load", f"{int(g.get('utilization_pct') or 0)}%",
             (f"peak {int(g.get('utilization_peak_pct') or 0)}% · mean {float(g.get('utilization_avg_pct') or 0):.0f}% "
              f"over the last {window} s")),
            ("GPU memory", f"{(g.get('memory_used_mb') or 0) / 1024:.1f} GB",
             f"of {(g.get('memory_total_mb') or 0) / 1024:.0f} GB · {g.get('name') or ''}".rstrip(" ·")),
            ("Temperature", f"{int(g.get('temperature_c') or 0)}°C", f"{float(g.get('power_w') or 0):.0f} W"),
            ("LLM this session", f"{int(llm.get('calls') or 0)} calls",
             f"{llm.get('tokens_per_s') or 0:.1f} tokens/s" if llm.get("tokens_per_s") else "no calls since start-up"),
        ], count=False, reveal=False))
    with st.expander("Raw GPU and model status"):
        st.json(gpu, expanded=False)


def view_trust() -> None:
    show(look.chapter("Trust & audit", "Every number,<br><em>traced</em> to its source",
                         "Facts are re-computed through a second engine, and the narrative's numbers must cite them."))
    if report:
        v = report.get("validation") or {}
        show(look.stat_tiles([("Facts checked", f"{v.get('checked', 0)}", "by an independent engine"),
                                 ("Verified", f"{v.get('verified', 0)}", f"{v.get('numeric_accuracy_pct', 0):.2f}% accuracy"),
                                 ("Failed", f"{v.get('failed', 0)}", "would be withheld"),
                                 ("Coverage", f"{v.get('coverage_pct', 0):.1f}%", "of facts that can be re-computed")]))
        with st.expander("Validation details"):
            st.json({k: v.get(k) for k in ("checked", "verified", "failed", "not_verifiable", "numeric_accuracy_pct",
                                           "coverage_pct", "by_method")}, expanded=False)
            st.json(v.get("claims", {}), expanded=False)
        fact_df = pd.DataFrame([{"ID": f["id"], "Name": look.prose(f["name"], cap=True), "Value": f["display"],
                                 "Agent": look.human(f["agent"]), "Method": look.human(f["method"]),
                                 "Verified": f.get("verified"),
                                 "How it was checked": look.prose(f.get("verification_note"), cap=True),
                                 "SQL": f.get("sql") or f.get("verify_sql")} for f in report["facts"].values()])
        with st.container(key="glass_facts"):
            show(look.card_head(f"Fact registry ({len(fact_df)})", "Every number the agents produced, with the query "
                                   "that computed it and how it was checked."))
            st.dataframe(fact_df, width="stretch", hide_index=True)
    aud = call("GET", f"/datasets/{ds}/audit") or []
    others = 0
    if PUBLIC:  # other visitors' questions are theirs: the server keeps every line, the page shows this visitor's
        mine = my_questions()
        others = sum(str(a.get("question") or "").strip() not in mine for a in aud)
        aud = [a for a in aud if str(a.get("question") or "").strip() in mine]
    with st.container(key="glass_audit"):
        show(look.card_head("SQL audit log", "Every query the Ask view ran or refused, newest first."
                            + (f" Showing yours only: the log also holds {others} "
                               f"quer{'y' if others == 1 else 'ies'} by other visitors." if others else "")))
        if aud:
            st.dataframe(pd.DataFrame([{"Time": a["ts"], "Question": a["question"],
                                        "Status": status_label(a["status"]), "Method": look.human(a["method"]),
                                        "SQL": a.get("sql"), "Duration (ms)": a["duration_ms"]}
                                       for a in reversed(aud)]), width="stretch", hide_index=True)
        else:
            st.caption("You have not asked anything yet." if PUBLIC else "No questions asked yet.")
    show(look.chapter("Live machine", "The GPU <em>behind</em> this page", "Refreshed every five seconds."))
    machine_panel()


VIEW_FUNCS = [view_overview, view_quality, view_charts, view_forecast, view_anomalies, view_whatif, view_ask, view_trust]
for tab, render in zip(tabs, VIEW_FUNCS):
    if tab.open is not False:  # with state tracking only the open view runs; without it, all of them do
        with tab:
            render()
show(look.landing(report, profile, n_agents, VERSION, SITE_URL))
