/* Small effects for the Streamlit UI (loaded once by ui/app.py): numbers count up and sections rise into place
   when they scroll into view, the split-flap board flips its letters, the ticket rail scrolls from its arrow buttons,
   the floating "Ask the guide" pill opens the assistant in the sidebar, and lit glass surfaces catch a light that
   follows the pointer. Fixed text with no data in it. Streamlit reruns keep the page, so this runs once; without it,
   everything still shows in full. */
(() => {
  if (window.__lxFx) return;
  window.__lxFx = true;
  // Another site must not show this page inside its own frame (clickjacking). Streamlit cannot send the header
  // that forbids framing, so a framed copy goes blank and tries to take over the whole window.
  if (window.top !== window.self) {
    document.documentElement.style.visibility = "hidden";
    try { window.top.location.replace(window.location.href); } catch (e) { /* blocked: stays blank */ }
    return;
  }
  const root = document.documentElement;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  root.classList.add("lx-fx");
  // The angle the capsule glint turns through. It is registered here because Streamlit's sanitiser drops a style or
  // script element whose text holds a less-than sign followed by a letter, so the syntax string is built with fromCharCode.
  try {
    CSS.registerProperty({ name: "--lx-a", syntax: String.fromCharCode(60) + "angle>", inherits: false, initialValue: "0deg" });
  } catch (e) { /* already registered, or not supported: the glint then stands still */ }

  const format = (v, dec, grp) =>
    v.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec, useGrouping: grp });

  const countUp = (el) => {
    if (el.dataset.lxDone) return;
    el.dataset.lxDone = "1";
    const to = parseFloat(el.dataset.to);
    if (still.matches || !isFinite(to) || to === 0) return;
    const dec = +el.dataset.dec || 0, grp = el.dataset.grp === "1";
    const pre = el.dataset.pre || "", suf = el.dataset.suf || "", final = el.textContent;
    const dur = 900 + Math.min(700, 90 * Math.log10(Math.abs(to) + 1));
    const t0 = performance.now();
    const tick = (now) => {
      const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 4);
      el.textContent = k < 1 ? pre + format(to * e, dec, grp) + suf : final;
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };

  // Split-flap letters run through a few random characters before settling on the real one (kept in data-c).
  const FLAP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789%+-/.,";
  const FLIP = [{ transform: "rotateX(-88deg)", filter: "brightness(1.7)" }, { transform: "none", filter: "none" }];
  const flipRow = (row, base = 0) => {
    if (still.matches) return;
    const t0 = performance.now();
    const plan = [...row.querySelectorAll(".c")].filter((c) => c.dataset.c && c.dataset.c !== " ")
      .map((c, i) => ({ c, at: t0 + base + i * 18, n: 2 + Math.floor(Math.random() * 4) }));
    const tick = (now) => {
      let busy = false;
      for (const p of plan) {
        if (p.n < 0) continue;
        busy = true;
        if (now < p.at) continue;
        p.c.textContent = p.n > 0 ? FLAP[Math.floor(Math.random() * FLAP.length)] : p.c.dataset.c;
        p.c.animate(FLIP, { duration: 110, easing: "ease-in" });
        p.n -= 1;
        p.at = now + 45 + Math.random() * 30;
      }
      if (busy) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };
  document.addEventListener("pointerover", (ev) => {
    const row = ev.target.closest ? ev.target.closest(".lx-flap .row") : null;
    if (!row || row.contains(ev.relatedTarget) || row.dataset.lxBusy) return;
    row.dataset.lxBusy = "1";
    flipRow(row);
    setTimeout(() => delete row.dataset.lxBusy, 1100);
  });

  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      io.unobserve(e.target);
      e.target.classList.add("in");
      if (e.target.matches(".num[data-to]")) countUp(e.target);
      e.target.querySelectorAll(".num[data-to]").forEach(countUp);
      if (e.target.matches(".lx-flap")) e.target.querySelectorAll(".row").forEach((r, i) => flipRow(r, 200 + i * 130));
    }
  }, { threshold: 0.12 });

  const scan = (node) => {
    if (!node || !node.querySelectorAll) return;
    node.querySelectorAll(".rv:not([data-lx-seen]), .num[data-to]:not([data-lx-seen])").forEach((el) => {
      el.dataset.lxSeen = "1";
      if (el.matches(".num") && el.closest(".rv")) return; // counted with its section
      io.observe(el);
    });
  };
  new MutationObserver((records) => {
    for (const r of records) for (const n of r.addedNodes) if (n.nodeType === 1) scan(n.parentElement || n);
  }).observe(document.body, { childList: true, subtree: true });
  scan(document);

  // The ticket rail: its arrow buttons scroll it by most of its width and grey out at either end.
  const railNav = (rail) => {
    const back = document.querySelector('[data-rail="-1"]'), on = document.querySelector('[data-rail="1"]');
    if (!rail || !back || !on) return;
    back.disabled = rail.scrollLeft < 8;
    on.disabled = rail.scrollLeft + rail.clientWidth >= rail.scrollWidth - 8;
  };
  document.addEventListener("scroll", (ev) => {
    if (ev.target.matches && ev.target.matches(".st-key-rail")) railNav(ev.target);
  }, true);
  new MutationObserver(() => railNav(document.querySelector(".st-key-rail")))
    .observe(document.body, { childList: true, subtree: true });

  document.addEventListener("click", (ev) => {
    const nav = ev.target.closest ? ev.target.closest("[data-rail]") : null;
    if (nav) {
      const rail = document.querySelector(".st-key-rail");
      if (rail) rail.scrollBy({ left: +nav.dataset.rail * Math.max(280, rail.clientWidth * 0.8),
                                behavior: still.matches ? "auto" : "smooth" });
      return;
    }
    // "Ask the guide": open Streamlit's sidebar (its own expand button is hidden by theme.css) and focus the box
    if (ev.target.closest && ev.target.closest("[data-guide]")) {
      const open = document.querySelector('[data-testid="stExpandSidebarButton"]');
      if (open) open.click();
      setTimeout(() => {
        const box = document.querySelector('[data-testid="stSidebar"] textarea');
        if (box) box.focus({ preventScroll: true });
      }, 420);
    }
  });

  // A view chosen from the strip while reading far down another view starts at its own top, under the strip,
  // instead of wherever the old scroll position lands in it.
  document.addEventListener("click", (ev) => {
    const tab = ev.target.closest ? ev.target.closest('[data-testid="stTabs"] [role="tab"]') : null;
    const box = tab && tab.closest('[data-testid="stTabs"]');
    const pane = document.querySelector('[data-testid="stMain"]');
    if (!box || !pane || tab.getAttribute("aria-selected") === "true") return;
    const above = box.getBoundingClientRect().top - pane.getBoundingClientRect().top;
    if (above < 0) pane.scrollTo({ top: pane.scrollTop + above - 4, behavior: still.matches ? "auto" : "smooth" });
  }, true);

  let frame = 0, last = null;
  document.addEventListener("pointermove", (ev) => {
    last = ev;
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const el = last.target && last.target.closest ? last.target.closest(".lit") : null;
      if (!el) return;
      const r = el.getBoundingClientRect();
      el.style.setProperty("--mx", `${last.clientX - r.left}px`);
      el.style.setProperty("--my", `${last.clientY - r.top}px`);
    });
  }, { passive: true });
})();
