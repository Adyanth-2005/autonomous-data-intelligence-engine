"""scripts/public_demo.py: the parts that need no network, Cloudflare or Vercel."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "public_demo.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("public_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tunnel_address_is_read_from_cloudflared_output(demo):
    tunnel = demo.Tunnel(8501, {})
    tunnel.read_line("2026-12-05T10:00:00Z INF Requesting new quick Tunnel on trycloudflare.com...")
    tunnel.read_line("2026-12-05T10:00:01Z ERR failed to reach https://api.trycloudflare.com/tunnel")
    assert tunnel.url is None and not tunnel.connected.is_set()
    tunnel.read_line("2026-12-05T10:00:02Z INF |  https://quiet-river-sample-words.trycloudflare.com      |")
    tunnel.read_line("2026-12-05T10:00:03Z INF |  https://some-later-words.trycloudflare.com      |")
    assert tunnel.url == "https://quiet-river-sample-words.trycloudflare.com"
    tunnel.read_line("2026-12-05T10:00:04Z INF Registered tunnel connection connIndex=0 location=bom01 protocol=quic")
    assert tunnel.connected.is_set()


def _running(tunnel):
    tunnel.proc = SimpleNamespace(poll=lambda: None, pid=0)  # alive() without a real process


def test_a_tunnel_cut_off_from_cloudflare_is_replaced_and_waits_longer_each_time(demo, monkeypatch):
    tunnel = demo.Tunnel(8501, {})
    _running(tunnel)
    stopped = []
    monkeypatch.setattr(tunnel, "stop", lambda: stopped.append(True))
    monkeypatch.setattr(demo, "say", lambda *a: None)
    tunnel.read_line("2026-12-06T08:12:58Z INF Registered tunnel connection connIndex=0 location=blr02 protocol=quic")
    assert tunnel.cut_off() == 0.0
    # what cloudflared printed for hours after the laptop slept and Cloudflare deleted the address
    tunnel.read_line('2026-12-06T11:47:09Z ERR Serve tunnel error error="control stream encountered a failure while '
                     'serving" connIndex=0 event=0 ip=198.41.192.7')
    assert not tunnel.connected.is_set()
    t0 = tunnel.down_since
    tunnel.starts.extend([1.0, 2.0])
    assert demo.watch_tunnel(tunnel, False, now=t0 + 120) == "" and not stopped
    assert demo.watch_tunnel(tunnel, False, now=t0 + 200) == "restart"
    assert stopped and tunnel.limit_s == 2 * demo.CUT_OFF_S and not tunnel.starts  # a planned stop is not a crash
    tunnel.read_line("2026-12-06T11:50:00Z INF Registered tunnel connection connIndex=0 location=blr02 protocol=quic")
    assert tunnel.limit_s == demo.CUT_OFF_S and tunnel.cut_off() == 0.0


def test_one_lost_link_of_several_is_not_a_cut_off(demo):
    tunnel = demo.Tunnel(8501, {})
    for i in (0, 1):
        tunnel.read_line(f"INF Registered tunnel connection connIndex={i} location=bom01 protocol=quic")
    tunnel.read_line("ERR Serve tunnel error error=timeout connIndex=1")
    assert tunnel.connected.is_set() and tunnel.cut_off() == 0.0
    tunnel.read_line("INF Retrying connection in up to 2s connIndex=0")
    assert not tunnel.connected.is_set() and tunnel.down_since is not None


def test_a_tunnel_that_connects_late_gets_its_address_announced(demo, monkeypatch):
    tunnel = demo.Tunnel(8501, {})
    _running(tunnel)
    seen = []
    monkeypatch.setattr(demo, "publish", lambda url, updated=None: seen.append(("publish", url)) or "https://site")
    monkeypatch.setattr(demo, "print_summary", lambda url, site: seen.append(("summary", url, site)))
    tunnel.read_line("INF |  https://late-coming-sample-words.trycloudflare.com  |")
    assert demo.watch_tunnel(tunnel, True) == ""  # not connected yet
    tunnel.read_line("INF Registered tunnel connection connIndex=0 location=bom01 protocol=quic")
    assert demo.watch_tunnel(tunnel, True) == "announced"
    url = "https://late-coming-sample-words.trycloudflare.com"
    assert seen == [("publish", url), ("summary", url, "https://site")]
    assert demo.watch_tunnel(tunnel, True) == ""  # announced once


def test_front_page_copy_keeps_its_vercel_link(demo, tmp_path, monkeypatch):
    src, out = tmp_path / "site", tmp_path / "out"
    src.mkdir()
    (src / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    (out / ".vercel").mkdir(parents=True)
    (out / ".vercel" / "project.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(demo, "SITE_SRC", src)
    monkeypatch.setattr(demo, "SITE_OUT", out)

    demo.write_site("https://quiet-river.trycloudflare.com")
    assert json.loads((out / "demo.json").read_text(encoding="utf-8"))["url"] == "https://quiet-river.trycloudflare.com"
    assert (out / "index.html").exists() and (out / ".vercel" / "project.json").exists()

    demo.write_site(None)
    offline = json.loads((out / "demo.json").read_text(encoding="utf-8"))
    assert offline["url"] is None and offline["updated"].endswith("Z")


def test_front_page_address_prefers_the_production_alias(demo):
    output = ("Inspect: https://vercel.com/team/data-intel-engine/abc [2s]\n"
              "Production: https://data-intel-engine-abc123-team.vercel.app [6s]\n"
              "Aliased: https://data-intel-engine.vercel.app [6s]\n")
    assert demo.site_address(output) == "https://data-intel-engine.vercel.app"
    assert demo.site_address("Production: https://x-1-team.vercel.app\nhttps://x.vercel.app") == "https://x.vercel.app"
    assert demo.site_address("Error: not signed in") is None


@pytest.mark.parametrize("state, health, expected", [
    ({"tunnel": "https://quiet-river.trycloudflare.com"}, 200, "https://quiet-river.trycloudflare.com"),
    ({"tunnel": "https://quiet-river.trycloudflare.com"}, 0, None),  # the demo is no longer running
    ({"tunnel": "https://evil.example.com/?x=.trycloudflare.com"}, 200, None),  # never link anywhere else
    ({"tunnel": None}, 200, None),
    (["not", "an", "object"], 200, None),
    ("not json", 200, None),
])
def test_refresh_page_keeps_only_a_live_tunnel_address(demo, tmp_path, monkeypatch, state, health, expected):
    state_file = tmp_path / "state.json"
    state_file.write_text(state if isinstance(state, str) else json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(demo, "STATE_FILE", state_file)
    monkeypatch.setattr(demo, "PUBLIC_DIR", tmp_path)  # no tunnel.log here, so no start time is known
    monkeypatch.setattr(demo, "http_get", lambda url, timeout=5.0: (health, ""))
    published: list[tuple[str | None, str | None]] = []
    monkeypatch.setattr(demo, "publish",
                        lambda url, updated=None: published.append((url, updated)) or "https://site.vercel.app")
    assert demo.refresh_page() == "https://site.vercel.app"
    assert published == [(expected, None)]


@pytest.mark.parametrize("health, code, says", [
    (200, 0, "already running"),  # the demo started earlier answers: show its links, start nothing
    (0, 1, "already in use"),  # something else holds the ports
])
def test_starting_again_shows_the_running_demo(demo, tmp_path, monkeypatch, capsys, health, code, says):
    url = "https://quiet-river.trycloudflare.com"
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"front_page": "https://site.vercel.app", "tunnel": url}), encoding="utf-8")
    monkeypatch.setattr(demo, "PUBLIC_DIR", tmp_path)
    monkeypatch.setattr(demo, "STATE_FILE", state_file)
    monkeypatch.setattr(demo.shutil, "which", lambda name: "cloudflared")
    monkeypatch.setattr(demo, "port_in_use", lambda port: True)
    monkeypatch.setattr(demo, "http_get", lambda u, timeout=5.0: (health, ""))
    monkeypatch.setattr(demo, "build_children", lambda *a: pytest.fail("a second demo was started"))
    monkeypatch.setattr(demo, "start_detached", lambda *a, **k: pytest.fail("Ollama was started although it answers"))
    assert demo.main([]) == code
    out = capsys.readouterr().out
    assert says in out
    assert (url in out and "https://site.vercel.app" in out) == (health == 200)


def test_launch_starts_the_ollama_app_when_ollama_is_off(demo, tmp_path, monkeypatch):
    app = tmp_path / "Programs" / "Ollama" / "ollama app.exe"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert demo.ollama_app() is None  # not installed
    app.parent.mkdir(parents=True)
    app.write_bytes(b"")
    assert demo.ollama_app() == app

    started: list[list[str]] = []
    monkeypatch.setattr(demo, "http_get", lambda u, timeout=5.0: (200 if started else 0, ""))
    monkeypatch.setattr(demo, "start_detached", lambda cmd, log=None: started.append(cmd))
    assert demo.ensure_ollama(wait_s=5)
    assert started == [[str(app)]]
    assert demo.ensure_ollama(wait_s=5) and len(started) == 1  # running now: nothing more is started

    monkeypatch.setattr(demo, "http_get", lambda u, timeout=5.0: (0, ""))  # it never comes up
    assert not demo.ensure_ollama(wait_s=0)


def test_launch_falls_back_to_ollama_serve_or_says_it_is_missing(demo, tmp_path, monkeypatch):
    started: list[tuple[list[str], Path | None]] = []
    monkeypatch.setattr(demo, "PUBLIC_DIR", tmp_path)
    monkeypatch.setattr(demo, "ollama_app", lambda: None)
    monkeypatch.setattr(demo, "http_get", lambda u, timeout=5.0: (200 if started else 0, ""))
    monkeypatch.setattr(demo, "start_detached", lambda cmd, log=None: started.append((cmd, log)))
    monkeypatch.setattr(demo.shutil, "which", lambda name: "C:/Ollama/ollama.exe")
    assert demo.ensure_ollama(wait_s=5)
    assert started == [(["C:/Ollama/ollama.exe", "serve"], tmp_path / "ollama.log")]

    started.clear()
    monkeypatch.setattr(demo.shutil, "which", lambda name: None)
    assert not demo.ensure_ollama(wait_s=5) and started == []


def test_refreshed_page_keeps_the_time_the_tunnel_started(demo, tmp_path, monkeypatch):
    url = "https://quiet-river.trycloudflare.com"
    (tmp_path / "tunnel.log").write_text(
        "\n===== 2026-12-05T09:42:15Z cloudflared tunnel --url http://127.0.0.1:8501\n"
        "2026-12-05T09:34:14Z INF |  https://older-tunnel-words.trycloudflare.com  |\n"
        f"2026-12-05T09:42:22Z INF |  {url}  |\n"
        f"2026-12-05T10:20:29Z ERR Request failed dest={url}/_stcore/host-config\n", encoding="utf-8")
    monkeypatch.setattr(demo, "PUBLIC_DIR", tmp_path)
    assert demo.tunnel_started(url) == "2026-12-05T09:42:22Z"
    assert demo.tunnel_started("https://never-seen.trycloudflare.com") is None

    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"tunnel": url}), encoding="utf-8")
    monkeypatch.setattr(demo, "STATE_FILE", state_file)
    monkeypatch.setattr(demo, "http_get", lambda u, timeout=5.0: (200, ""))
    published: list[tuple[str | None, str | None]] = []
    monkeypatch.setattr(demo, "publish", lambda u, updated=None: published.append((u, updated)) or "site")
    demo.refresh_page()
    assert published == [(url, "2026-12-05T09:42:22Z")]

    src, out = tmp_path / "site", tmp_path / "out"
    src.mkdir()
    monkeypatch.setattr(demo, "SITE_SRC", src)
    monkeypatch.setattr(demo, "SITE_OUT", out)
    demo.write_site(url, "2026-12-05T09:42:22Z")
    assert json.loads((out / "demo.json").read_text(encoding="utf-8"))["updated"] == "2026-12-05T09:42:22Z"


def test_restarts_give_up_after_five_starts_in_ten_minutes(demo):
    child = demo.Child("api", ["python"], {})
    for minute in range(4):
        child.starts.append(1000.0 + 60 * minute)
    assert not child.crash_looping(now=1300.0)
    child.starts.append(1240.0)
    assert child.crash_looping(now=1300.0)
    assert not child.crash_looping(now=1000.0 + 600)


def test_access_code_is_created_once_and_kept(demo, tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "PUBLIC_DIR", tmp_path)
    monkeypatch.setattr(demo, "CODE_FILE", tmp_path / "access_code.txt")
    first = demo.load_access_code()
    assert len(first) >= 16
    assert demo.load_access_code() == first
    assert demo.load_access_code(renew=True) != first


SETTINGS = SimpleNamespace(llm_enabled=True, llm_model="qwen3.8:27b", embed_model="nomic-embed-text",
                           ollama_url="http://ollama.test", llm_num_ctx=8192)
LOADED = {"models": [{"name": "qwen3.8:27b", "context_length": 8192},
                     {"name": "nomic-embed-text:latest", "context_length": 2048}]}


def run_keeper(demo, monkeypatch, rounds: list) -> list[tuple[str, dict]]:
    """keep_models_loaded with Ollama's /api/ps answering `rounds` in turn; returns the POSTs it sent."""
    sent: list[tuple[str, dict]] = []
    stop = threading.Event()
    answers = iter(rounds)

    def fake_get(url, timeout=5.0):
        assert url == "http://ollama.test/api/ps"
        answer = next(answers, None)
        if answer is StopIteration or answer is None:
            stop.set()
            return None
        return answer

    def fake_post(url, body, timeout=30.0):
        sent.append((url, body))
        return 200

    monkeypatch.setattr(demo, "get_json", fake_get)
    monkeypatch.setattr(demo, "post_json", fake_post)
    monkeypatch.setattr(demo, "say", lambda *a, **k: None)
    demo.keep_models_loaded(stop, every_s=0, settings=SETTINGS, renew_s=3600)
    return sent


def test_models_are_kept_loaded_with_requests_that_generate_nothing(demo, monkeypatch):
    # loaded and at the right size: one keep-alive renewal each at the start, then nothing until renew_s has passed
    sent = run_keeper(demo, monkeypatch, [LOADED, LOADED, LOADED])
    assert [url for url, _ in sent] == ["http://ollama.test/api/chat", "http://ollama.test/api/embed"]
    # at the app's own context size: Ollama's default size would reload the model on every ping and every question
    assert sent[0][1] == {"model": "qwen3.8:27b", "messages": [], "keep_alive": "30m", "options": {"num_ctx": 8192}}
    assert sent[1][1] == {"model": "nomic-embed-text", "input": [], "keep_alive": "30m"}
    assert run_keeper(demo, monkeypatch, []) == []  # Ollama silent from the start: nothing to renew against
    demo.keep_models_loaded(threading.Event(), settings=SimpleNamespace(llm_enabled=False))


def test_a_model_ollama_dropped_is_loaded_again_and_its_vision_warmed(demo, monkeypatch):
    # the keep-alive ran out while Windows slept: the chat model is gone in the second round
    sent = run_keeper(demo, monkeypatch, [LOADED, {"models": [LOADED["models"][1]]}, LOADED])
    urls = [url for url, _ in sent]
    assert urls == ["http://ollama.test/api/chat", "http://ollama.test/api/embed",
                    "http://ollama.test/api/chat", "http://ollama.test/api/chat"]
    reload, vision = sent[2][1], sent[3][1]
    assert reload["messages"] == [] and reload["options"] == {"num_ctx": 8192}
    assert vision["messages"][0]["images"] and vision["options"] == {"num_ctx": 8192, "num_predict": 1}


def test_a_chat_model_at_another_context_size_is_reloaded(demo, monkeypatch):
    resized = {"models": [{"name": "qwen3.8:27b", "context_length": 4096}, LOADED["models"][1]]}
    sent = run_keeper(demo, monkeypatch, [LOADED, resized])
    assert [body.get("options") for _, body in sent[2:]] == [{"num_ctx": 8192}, {"num_ctx": 8192, "num_predict": 1}]
    # the embedding model's size is Ollama's choice: never a reason to reload it
    small_embed = {"models": [LOADED["models"][0], {"name": "nomic-embed-text:latest", "context_length": 512}]}
    assert len(run_keeper(demo, monkeypatch, [LOADED, small_embed])) == 2


def test_keep_awake_keeps_the_display_on(demo, monkeypatch):
    import ctypes

    calls: list[int] = []
    fake = SimpleNamespace(kernel32=SimpleNamespace(SetThreadExecutionState=calls.append))
    monkeypatch.setattr(demo, "WIN", True)
    monkeypatch.setattr(ctypes, "windll", fake, raising=False)
    demo.keep_awake()
    # Modern Standby sleeps when the display turns off, whatever "system required" says
    assert calls == [demo.ES_CONTINUOUS | demo.ES_SYSTEM_REQUIRED | demo.ES_DISPLAY_REQUIRED] == [0x80000003]


def test_the_ui_compresses_its_websocket(demo):
    _, ui, _ = demo.build_children(8010, 8501, "a-long-test-code")
    i = ui.cmd.index("--server.enableWebsocketCompression")
    assert ui.cmd[i + 1] == "true" and "--server.fileWatcherType" in ui.cmd


def test_child_output_reaches_its_log_and_stop_ends_it(demo, tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "PUBLIC_DIR", tmp_path)
    seen: list[str] = []
    script = "import time; print('[access] code accepted from local', flush=True); time.sleep(60)"
    child = demo.Child("probe", [sys.executable, "-c", script], dict(os.environ), seen.append)
    child.start()
    deadline = time.monotonic() + 30
    while not seen and time.monotonic() < deadline:
        time.sleep(0.1)
    assert seen == ["[access] code accepted from local"]
    assert child.alive()
    child.stop()
    assert not child.alive()
    assert "[access] code accepted from local\n" in (tmp_path / "probe.log").read_text(encoding="utf-8")
