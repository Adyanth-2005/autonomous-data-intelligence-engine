"""Run the public live demo: this laptop's GPU, reached through a Cloudflare quick tunnel, linked from Vercel.

The API and the Streamlit UI listen on 127.0.0.1 only, so the tunnel is the one way in, and the UI asks for the
shared access code before it shows anything. A quick tunnel needs no Cloudflare account, but it gets a new random
https://<words>.trycloudflare.com address every time it starts. This script therefore writes the address into the
front page (site/demo.json) and redeploys it to Vercel, so the page's "Open the live demo" button always points to
the running tunnel.

    .venv\\Scripts\\python.exe scripts\\public_demo.py                 start everything, Ollama too; Ctrl+C stops it
    .venv\\Scripts\\python.exe scripts\\public_demo.py --no-vercel     tunnel only; prints the address
    .venv\\Scripts\\python.exe scripts\\public_demo.py --mark-offline  start nothing, only mark the front page offline
    .venv\\Scripts\\python.exe scripts\\public_demo.py --refresh-page  start nothing, redeploy site/ after editing it
    .venv\\Scripts\\python.exe scripts\\public_demo.py --new-code      replace the access code, then start

Everything it writes is under .public/ (git-ignored): access_code.txt, state.json, site/ (the deployed copy of the
front page) and api.log, ui.log and tunnel.log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import IO, Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SITE_SRC = ROOT / "site"
PUBLIC_DIR = ROOT / ".public"
SITE_OUT = PUBLIC_DIR / "site"
CODE_FILE = PUBLIC_DIR / "access_code.txt"
STATE_FILE = PUBLIC_DIR / "state.json"
PROJECT = "data-intel-engine"  # the Vercel project
UPLOAD_MB = 95  # Cloudflare's free plan refuses request bodies over 100 MB
TUNNEL_RE = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com")  # skips api.trycloudflare.com
CONN_RE = re.compile(r"connIndex=(\d+)")
LINK_LOST = ("Serve tunnel error", "Retrying connection", "Failed to dial")  # cloudflared lost an edge connection
CUT_OFF_S, CUT_OFF_MAX_S = 180.0, 1800.0  # no edge connection this long: a new tunnel, then waits up to 30 min
VERCEL_RE = re.compile(r"https://[a-z0-9.-]+\.vercel\.app")
WIN = os.name == "nt"
HEADERS = {"User-Agent": "Mozilla/5.0 (live demo health check)"}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def say(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    """(status, start of the body); status 0 when nothing answered."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
            return r.status, r.read(4096).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except (OSError, ValueError, http.client.HTTPException):
        return 0, ""


def post_json(url: str, body: dict[str, Any], timeout: float = 30.0) -> int:
    """POST a JSON body; returns the status, 0 when nothing answered."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={**HEADERS, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (OSError, ValueError, http.client.HTTPException):
        return 0


def get_json(url: str, timeout: float = 5.0) -> Any | None:
    """GET and parse a JSON body; None when nothing answered or the body is not JSON."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except (OSError, ValueError, http.client.HTTPException):
        return None


def _tagged(name: str) -> str:
    return name if ":" in name else name + ":latest"


def keep_models_loaded(stop: threading.Event, every_s: float = 60, settings: Any = None,
                       renew_s: float = 1200) -> None:
    """Keep the chat and embedding models loaded in Ollama while the demo runs, so no visitor waits for a load.

    Every `every_s` it asks Ollama which models are loaded (GET /api/ps). A model that is missing (its keep-alive ran
    out, for example while Windows slept) or loaded at another context size is loaded again at once, and after the
    chat model is reloaded one tiny image warms its vision part (the first screenshot after a load is about 20 s
    slower). Otherwise each model's 30-minute keep-alive is renewed every `renew_s`. A request with no messages (or
    no input) only loads a model; it generates nothing.
    """
    if settings is None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from dataintel.config import load_settings

        settings = load_settings()
    if not settings.llm_enabled:
        return
    # The chat model is kept at the context size the app asks for: a ping with Ollama's default size reloads the
    # model, and the next question reloads it back (about 25 s each time).
    chat = ("/api/chat", settings.llm_model, {"model": settings.llm_model, "messages": [],
                                              "options": {"num_ctx": settings.llm_num_ctx}})
    embed = ("/api/embed", settings.embed_model, {"model": settings.embed_model, "input": []})
    renewed: dict[str, float] = {}
    while not stop.is_set():
        ps = get_json(settings.ollama_url + "/api/ps")
        if not isinstance(ps, dict):  # Ollama not answering: nothing to renew against; try again next round
            stop.wait(every_s)
            continue
        loaded = {_tagged(str(m.get("name") or m.get("model") or "")): m for m in ps.get("models") or []}
        for path, model, body in (chat, embed):
            info = loaded.get(_tagged(model))
            missing = info is None
            resized = (path == "/api/chat" and info is not None
                       and info.get("context_length") not in (None, settings.llm_num_ctx))
            if not (missing or resized or time.monotonic() - renewed.get(model, -1e12) >= renew_s):
                continue
            if missing or resized:
                say(f"Ollama had {'unloaded' if missing else 'resized'} {model}; loading it again for the demo.")
            post_json(settings.ollama_url + path, {**body, "keep_alive": "30m"}, timeout=300)
            renewed[model] = time.monotonic()
            if path == "/api/chat" and (missing or resized):
                from dataintel.llm import TINY_PNG

                post_json(settings.ollama_url + "/api/chat",
                          {"model": model, "stream": False, "keep_alive": "30m",
                           "messages": [{"role": "user", "content": "ok", "images": [TINY_PNG]}],
                           "options": {"num_ctx": settings.llm_num_ctx, "num_predict": 1}}, timeout=300)
        stop.wait(every_s)


def wait_for(check: Callable[[], bool], timeout: float, what: str, alive: Callable[[], bool] | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        if check():
            return True
        if alive is not None and not alive():
            say(f"{what}: the process stopped while starting.")
            return False
        if time.monotonic() >= deadline:
            say(f"{what}: not ready after {timeout:.0f} s.")
            return False
        time.sleep(1)


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


OLLAMA_URL = "http://127.0.0.1:11434"


def ollama_up() -> bool:
    return http_get(f"{OLLAMA_URL}/api/tags", timeout=3)[0] == 200


def ollama_app() -> Path | None:
    """The Ollama desktop app on Windows, if installed. It starts its server with the settings chosen in the app."""
    local = os.environ.get("LOCALAPPDATA")
    app = Path(local) / "Programs" / "Ollama" / "ollama app.exe" if local else None
    return app if app is not None and app.is_file() else None


def start_detached(cmd: list[str], log: Path | None = None) -> None:
    """Start a program that keeps running after this script stops: no console window, its own process group."""
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
    with open(log if log else os.devnull, "ab") as out:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, creationflags=flags,
                         close_fds=True)


def ensure_ollama(wait_s: float = 90) -> bool:
    """Start Ollama when it is not answering (after a restart it is not running), so one command brings up everything.
    The desktop app is preferred, as it is what normally runs here; `ollama serve` is the fallback. Ollama keeps
    running after the demo stops, as it would after a start at login."""
    if ollama_up():
        return True
    app, exe = ollama_app(), shutil.which("ollama")
    if app is None and exe is None:
        say("Ollama is not installed.")
        return False
    say(f"Ollama is not running; starting {'the Ollama app' if app else 'ollama serve'}...")
    start_detached([str(app)] if app else [str(exe), "serve"], None if app else PUBLIC_DIR / "ollama.log")
    if not wait_for(ollama_up, wait_s, "Ollama"):
        return False
    say("Ollama is running.")
    return True


def load_access_code(renew: bool = False) -> str:
    """The shared access code, created once in .public/access_code.txt (edit the file to choose your own)."""
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    code = "" if renew or not CODE_FILE.exists() else CODE_FILE.read_text(encoding="utf-8").strip()
    if not code:
        code = secrets.token_urlsafe(12)
        CODE_FILE.write_text(code + "\n", encoding="utf-8")
        say(f"Created a new access code in {rel(CODE_FILE)}.")
    elif len(code) < 8:
        say("Warning: the access code is shorter than 8 characters, which makes it easy to guess.")
    return code


# SetThreadExecutionState flags. On laptops with Modern Standby, "system required" alone does not stop the sleep: the
# laptop goes into standby when the display turns off for idleness, and in standby the network is cut (the demo was
# unreachable from 15:55 to 17:35 on 6 Dec). So the display is kept on too. Closing the lid still sleeps the laptop.
ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


def keep_awake() -> None:
    """Ask Windows to keep the system and the display awake while this script runs; the request ends when it exits."""
    if WIN:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)


# --------------------------------------------------------------------------- processes


class Child:
    """One server process. Its output goes to .public/<name>.log and, line by line, to an optional hook."""

    def __init__(self, name: str, cmd: list[str], env: dict[str, str],
                 on_line: Callable[[str], None] | None = None) -> None:
        self.name, self.cmd, self.env, self.on_line = name, cmd, env, on_line
        self.log_path = PUBLIC_DIR / f"{name}.log"
        self.proc: subprocess.Popen[bytes] | None = None
        self.generation = 0
        self.starts: deque[float] = deque(maxlen=5)

    def start(self) -> None:
        self.generation += 1
        self.starts.append(time.monotonic())
        log = open(self.log_path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115 - the reader thread closes it
        log.write(f"\n===== {now_iso()} {subprocess.list2cmdline(self.cmd)}\n")
        log.flush()
        # Their own process group keeps Ctrl+C away from the servers, so this script can stop them in order.
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
        self.proc = subprocess.Popen(self.cmd, cwd=ROOT, env=self.env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=flags)
        threading.Thread(target=self._pump, args=(self.proc, log, self.generation), daemon=True).start()

    def _pump(self, proc: subprocess.Popen[bytes], log: IO[str], generation: int) -> None:
        with log:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                log.write(line + "\n")
                log.flush()
                if self.on_line is not None and generation == self.generation:  # ignore a replaced process
                    self.on_line(line)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def crash_looping(self, now: float | None = None) -> bool:
        """True when the last five starts all happened within ten minutes."""
        now = time.monotonic() if now is None else now
        return len(self.starts) == self.starts.maxlen and now - self.starts[0] < 600

    def stop(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        if WIN:  # the venv's python.exe is a launcher with a child process, so end the whole tree
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


class Tunnel(Child):
    """A cloudflared quick tunnel to the UI; reads its public address from cloudflared's output."""

    def __init__(self, ui_port: int, env: dict[str, str]) -> None:
        exe = shutil.which("cloudflared") or "cloudflared"
        super().__init__("tunnel", [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{ui_port}"],
                         env, self.read_line)
        self.url: str | None = None
        self.announced: str | None = None  # the address printed in this window and published
        self.connected = threading.Event()
        self.links: dict[str, bool] = {}  # cloudflared connection index -> connected to Cloudflare's edge
        self.down_since: float | None = None
        self.limit_s = CUT_OFF_S

    def start(self) -> None:
        self.url = None
        self.connected.clear()
        self.links.clear()
        self.down_since = time.monotonic()  # cut off until its first connection registers
        super().start()

    def read_line(self, line: str) -> None:
        match = TUNNEL_RE.search(line)
        if match and self.url is None:
            self.url = match.group(0)
        conn = CONN_RE.search(line)
        link = conn.group(1) if conn else "0"
        if "Registered tunnel connection" in line:
            self.links[link] = True
            self.connected.set()
            self.down_since, self.limit_s = None, CUT_OFF_S
        elif any(s in line for s in LINK_LOST):
            self.links[link] = False
            if not any(self.links.values()):
                self.connected.clear()
                if self.down_since is None:
                    self.down_since = time.monotonic()

    def cut_off(self, now: float | None = None) -> float:
        """Seconds without any connection to Cloudflare's edge; 0 while connected."""
        if self.down_since is None:
            return 0.0
        return (time.monotonic() if now is None else now) - self.down_since


def access_event(line: str) -> None:
    """Show the UI's access-code events (who got in, wrong codes) in this window."""
    if line.startswith("[access]"):
        say(line)


def build_children(api_port: int, ui_port: int, code: str) -> tuple[Child, Child, Tunnel]:
    py = sys.executable
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    api = Child("api", [py, "-m", "uvicorn", "dataintel.api:app", "--host", "127.0.0.1", "--port", str(api_port)],
                {**env, "DIE_MAX_UPLOAD_MB": str(UPLOAD_MB)})
    hosts = [arg for host in ("localhost", "127.0.0.1", "*.trycloudflare.com")
             for arg in ("--server.allowedHosts", host)]
    ui = Child("ui", [py, "-m", "streamlit", "run", "ui/app.py", "--server.address", "127.0.0.1",
                      "--server.port", str(ui_port), "--server.headless", "true",
                      "--browser.gatherUsageStats", "false", "--server.maxUploadSize", str(UPLOAD_MB),
                      "--client.toolbarMode", "viewer", "--server.fileWatcherType", "none",
                      "--server.enableWebsocketCompression", "true", *hosts],
               {**env, "DIE_PUBLIC_MODE": "1", "DIE_ACCESS_CODE": code, "DIE_API_URL": f"http://127.0.0.1:{api_port}"},
               access_event)
    return api, ui, Tunnel(ui_port, env)


def start_tunnel(tunnel: Tunnel) -> str | None:
    say("Starting the Cloudflare quick tunnel...")
    tunnel.start()
    if not wait_for(lambda: tunnel.url is not None and tunnel.connected.is_set(), 90, "Tunnel", tunnel.alive):
        return None
    url = str(tunnel.url)
    time.sleep(3)  # give the new name a moment in DNS, so the first lookup does not cache a "not found"
    if wait_for(lambda: http_get(url + "/_stcore/health", timeout=10)[0] == 200, 90, "Public address", tunnel.alive):
        say(f"The tunnel answers: {url}")
    elif not tunnel.alive():
        return None
    else:
        say("This laptop cannot reach the tunnel address yet (usually a DNS delay); publishing it anyway.")
    return url


# --------------------------------------------------------------------------- front page


def write_site(url: str | None, updated: str | None = None) -> None:
    """Copy site/ to .public/site/ (keeping its Vercel link) and record the demo address in demo.json.

    `updated` is when that address went live (the page shows it as "Live since"); it defaults to now."""
    shutil.copytree(SITE_SRC, SITE_OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".vercel"))
    (SITE_OUT / "demo.json").write_text(json.dumps({"url": url, "updated": updated or now_iso()}) + "\n",
                                        encoding="utf-8")


def run_vercel(args: list[str], timeout: float = 300) -> tuple[int, str]:
    exe = shutil.which("vercel")
    if exe is None:
        return 127, "Vercel CLI not found. Install it with: npm i -g vercel   then sign in with: vercel login"
    env = {**os.environ, "NO_COLOR": "1", "FORCE_COLOR": "0"}
    try:
        r = subprocess.run([exe, *args], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return 124, f"vercel {args[0]} took longer than {timeout:.0f} s"
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def site_address(output: str) -> str | None:
    """The production address in `vercel deploy --prod` output: the alias, else the shortest *.vercel.app URL."""
    aliased = re.search(r"Aliased:\s*(https://[a-z0-9.-]+\.vercel\.app)", output)
    if aliased:
        return aliased.group(1)
    urls = VERCEL_RE.findall(output)
    return min(urls, key=len) if urls else None


def last_lines(text: str, n: int = 8) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip() and "claude-code-hint" not in ln]
    return "\n".join("    " + ln for ln in lines[-n:])


def deploy_site() -> str | None:
    """Deploy .public/site/ as the production version of the Vercel project; returns the front page's address."""
    if not (SITE_OUT / ".vercel" / "project.json").exists():
        code, out = run_vercel(["project", "inspect", PROJECT], timeout=120)
        if code != 0:
            code, out = run_vercel(["project", "add", PROJECT], timeout=120)
            if code != 0:
                say("Could not create the Vercel project:\n" + last_lines(out))
                return None
        code, out = run_vercel(["link", "--yes", "--project", PROJECT, "--cwd", str(SITE_OUT)], timeout=120)
        if code != 0:
            say("Could not link the Vercel project:\n" + last_lines(out))
            return None
    code, out = run_vercel(["deploy", "--prod", "--yes", "--cwd", str(SITE_OUT)])
    if code != 0:
        say("The Vercel deployment failed:\n" + last_lines(out))
        return None
    return site_address(out)


def publish(url: str | None, updated: str | None = None) -> str | None:
    """Point the front page at `url` (None means offline) and check that the new version is live."""
    write_site(url, updated)
    say("Updating the Vercel front page..." if url else "Marking the Vercel front page offline...")
    site = deploy_site()
    if site is None:
        return None
    STATE_FILE.write_text(json.dumps({"front_page": site, "tunnel": url, "updated": now_iso()}, indent=2) + "\n",
                          encoding="utf-8")

    def live() -> bool:
        status, body = http_get(f"{site}/demo.json?t={time.time_ns()}")
        try:
            return status == 200 and json.loads(body).get("url") == url
        except ValueError:
            return False

    if wait_for(live, 60, "Front page check"):
        say(f"Front page updated: {site}")
    return site


def tunnel_started(url: str) -> str | None:
    """When cloudflared announced `url`: the timestamp of the first line in tunnel.log that names it."""
    try:
        with open(PUBLIC_DIR / "tunnel.log", encoding="utf-8", errors="replace") as log:
            for line in log:
                if url in line:
                    stamp = re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", line)
                    if stamp:
                        return stamp.group(0)
    except OSError:
        pass
    return None


def read_state() -> dict[str, Any]:
    """state.json as the last start wrote it (front page and tunnel address); {} when missing or unreadable."""
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def recorded_tunnel() -> str | None:
    """The tunnel address in state.json, kept only if it is a trycloudflare.com quick-tunnel address."""
    url = read_state().get("tunnel")
    return url if isinstance(url, str) and TUNNEL_RE.fullmatch(url) else None


def tunnel_answers(url: str) -> bool:
    return http_get(f"{url}/_stcore/health")[0] == 200


def refresh_page() -> str | None:
    """Redeploy site/ without restarting anything, keeping the tunnel address the running demo published.

    The address comes from state.json and is kept only if it is a trycloudflare.com address that still answers;
    otherwise the page is published as offline. The page keeps showing when that tunnel started."""
    url = recorded_tunnel()
    if url is not None and not tunnel_answers(url):
        say(f"The recorded tunnel {url} does not answer, so the page is published as offline.")
        url = None
    return publish(url, tunnel_started(url) if url else None)


def print_summary(url: str, site: str | None) -> None:
    lines = ["", "  The live demo is running."]
    if site:
        lines.append(f"  Front page (share this link): {site}")
    lines += [f"  Tunnel address:               {url}",
              "                                new on every start" + ("; the front page follows it" if site else ""),
              f"  Access code:                  in {CODE_FILE}",
              f"  Logs:                         {PUBLIC_DIR / 'api.log'}, ui.log, tunnel.log",
              "  Keep this window open and the laptop on. Press Ctrl+C to stop"
              + (" and mark the front page offline." if site else "."), ""]
    print("\n".join(lines), flush=True)


def print_already_running(url: str) -> None:
    site = read_state().get("front_page")
    lines = ["", "  The live demo is already running in another window, so nothing new was started."]
    if isinstance(site, str) and site.startswith("https://"):
        lines.append(f"  Front page (share this link): {site}")
    lines += [f"  Tunnel address:               {url}",
              f"  Access code:                  in {CODE_FILE}",
              "  To stop it, press Ctrl+C in its window.", ""]
    print("\n".join(lines), flush=True)


def watch_tunnel(tunnel: Tunnel, publish_pages: bool, now: float | None = None) -> str:
    """What the process check in supervise() cannot see. A tunnel cut off from Cloudflare keeps running while Cloudflare
    may already have deleted its address: after the laptop slept on 6 Dec it retried for hours against a deleted name.
    Stop such a tunnel, so supervise() starts a new one and publishes the new address; each further cut-off waits twice
    as long (up to 30 min) while the network stays down. A tunnel that connected only after start_tunnel() gave up gets
    its address announced. Returns "restart", "announced" or ""."""
    if not tunnel.alive():
        return ""
    gone = tunnel.cut_off(now)
    if gone > tunnel.limit_s:
        say(f"The tunnel has had no connection to Cloudflare for {gone / 60:.0f} min. A sleep or a network drop can "
            "make Cloudflare delete a quick tunnel's address, so a new tunnel starts now.")
        tunnel.limit_s = min(tunnel.limit_s * 2, CUT_OFF_MAX_S)
        tunnel.stop()
        tunnel.starts.clear()  # stopped on purpose, not a crash
        return "restart"
    if tunnel.connected.is_set() and tunnel.url and tunnel.url != tunnel.announced:
        print_summary(tunnel.url, publish(tunnel.url) if publish_pages else None)
        tunnel.announced = tunnel.url
        return "announced"
    return ""


def supervise(api: Child, ui: Child, tunnel: Tunnel, publish_pages: bool) -> None:
    """Restart whatever stops, replace a tunnel cut off from Cloudflare, and publish the new address after a tunnel
    restart. Returns if something crash-loops."""
    while True:
        time.sleep(2)
        watch_tunnel(tunnel, publish_pages)
        for child in (api, ui, tunnel):
            if child.alive():
                continue
            code = child.proc.returncode if child.proc is not None else None
            say(f"The {child.name} process stopped (exit code {code}); see {rel(child.log_path)}.")
            if child.crash_looping():
                say(f"The {child.name} process keeps stopping, so the demo is shutting down.")
                return
            say(f"Restarting the {child.name} process...")
            if child is tunnel:
                url = start_tunnel(tunnel)
                if url is not None:
                    print_summary(url, publish(url) if publish_pages else None)
                    tunnel.announced = url
            else:
                child.start()


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the public live demo (details in the module docstring).")
    ap.add_argument("--no-vercel", action="store_true", help="leave the Vercel front page alone")
    ap.add_argument("--mark-offline", action="store_true", help="start nothing; only mark the front page offline")
    ap.add_argument("--refresh-page", action="store_true",
                    help="start nothing; redeploy site/ and keep the running demo's tunnel address")
    ap.add_argument("--new-code", action="store_true", help="replace the access code before starting")
    ap.add_argument("--api-port", type=int, default=8010)
    ap.add_argument("--ui-port", type=int, default=8501)
    args = ap.parse_args(argv)
    PUBLIC_DIR.mkdir(exist_ok=True)

    if args.mark_offline:
        return 0 if publish(None) else 1
    if args.refresh_page:
        return 0 if refresh_page() else 1

    if shutil.which("cloudflared") is None:
        say("cloudflared is not installed. Install it with: winget install --id Cloudflare.cloudflared")
        return 1
    busy = [str(port) for port in (args.api_port, args.ui_port) if port_in_use(port)]
    if busy:
        url = recorded_tunnel()
        if url is not None and tunnel_answers(url):  # this demo, started earlier: show its links, start nothing
            ensure_ollama()  # a demo started while Ollama was off loads the model again within a minute
            print_already_running(url)
            return 0
        say(f"Port {', '.join(busy)} is already in use. If a demo window is open, the demo may still be starting: "
            "look there. Otherwise stop the other API or UI first, or pick other ports with --api-port and --ui-port.")
        return 1
    if not ensure_ollama():
        say("Warning: Ollama is not answering on 127.0.0.1:11434, so the demo runs without the language model.")
    code = load_access_code(args.new_code)
    keep_awake()
    api, ui, tunnel = build_children(args.api_port, args.ui_port, code)
    published = False
    stop_keeper = threading.Event()
    try:
        say(f"Starting the API on 127.0.0.1:{args.api_port}; the models load in the background...")
        api.start()
        if not wait_for(lambda: http_get(f"http://127.0.0.1:{args.api_port}/health")[0] == 200, 300, "API",
                        api.alive):
            return 1
        threading.Thread(target=keep_models_loaded, args=(stop_keeper,), daemon=True).start()
        say(f"Starting the UI on 127.0.0.1:{args.ui_port}...")
        ui.start()
        if not wait_for(lambda: http_get(f"http://127.0.0.1:{args.ui_port}/_stcore/health")[0] == 200, 120, "UI",
                        ui.alive):
            return 1
        url = start_tunnel(tunnel)
        if url is None:
            return 1
        site = None if args.no_vercel else publish(url)
        published = site is not None
        print_summary(url, site)
        tunnel.announced = url
        supervise(api, ui, tunnel, publish_pages=published)
        return 1  # supervise() returns only when a process keeps crashing
    except KeyboardInterrupt:
        say("Stopping...")
        return 0
    finally:
        stop_keeper.set()
        for child in (tunnel, ui, api):  # the tunnel first, so nobody reaches a half-stopped app
            child.stop()
        if published:
            try:
                publish(None)
            except KeyboardInterrupt:
                say("Skipped. Run this script with --mark-offline to mark the front page offline.")
        say("Stopped.")


if __name__ == "__main__":
    sys.exit(main())
