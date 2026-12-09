// Reads demo.json (written by scripts/public_demo.py) and points every "Open the live demo" button at the running
// tunnel. Only a trycloudflare.com address is ever used as a link.
(() => {
  const TUNNEL = /^https:\/\/[a-z0-9]+(-[a-z0-9]+)+\.trycloudflare\.com\/?$/;
  const links = document.querySelectorAll("[data-demo-link]");
  const statuses = document.querySelectorAll("[data-demo-status]");
  const pills = document.querySelectorAll("[data-demo-pill]");

  const setPills = (state, label) => pills.forEach((pill) => {
    pill.dataset.state = state;
    pill.querySelector("span").textContent = label;
  });
  const setStatus = (text) => statuses.forEach((el) => { el.textContent = text; });
  const setLinks = (url) => links.forEach((a) => {
    if (!a.dataset.label) a.dataset.label = a.textContent.trim();
    a.textContent = url ? a.dataset.label : (a.dataset.offline || "Live demo is offline");
    a.classList.toggle("is-offline", !url);
    if (url) {
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    } else {
      a.href = "#run";
      a.removeAttribute("target");
      a.removeAttribute("rel");
    }
  });
  const when = (iso) => {
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? null
      : date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  };

  (async () => {
    try {
      const res = await fetch(`demo.json?t=${Date.now()}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const demo = await res.json();
      if (typeof demo.url === "string" && TUNNEL.test(demo.url)) {
        setLinks(demo.url);
        setPills("online", "Demo online");
        const since = demo.updated ? when(demo.updated) : null;
        setStatus(since ? `Live since ${since}. If the link does not open, the laptop has gone offline.`
          : "The live demo is online.");
      } else {
        setLinks(null);
        setPills("offline", "Demo offline");
        setStatus(demo.updated ? "The live demo is offline right now: it runs only while the author's laptop is on."
          : "The live demo has not been started yet.");
      }
    } catch {
      setLinks(null);
      setPills("offline", "Status unknown");
      setStatus("Could not check whether the live demo is online.");
    }
  })();
})();
