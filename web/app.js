/**
 * FormalRL-Audit Zero-Backend Playground Router & Utilities.
 * Supports:
 *   - Lazy widget mounting (`<50ms` cold paint)
 *   - URL hash navigation (`#w1`, `#w2`, `#w3`, `#w4`)
 *   - `?embed=w1|w2|w3|w4` zero-chrome iframe mode w/ `ResizeObserver` `postMessage`
 *   - `?theme=dark` editorial theme toggle
 *   - 1-click watermarked PNG export (`Abay Bektursun · FormalRL-Audit (2026) · abay.tech`)
 */

import { mountHopfWidget } from "./widgets/w1_hopf.js";
import { mountContactWidget } from "./widgets/w2_contact.js";
import { mountBf16Widget } from "./widgets/w3_bf16.js";
import { mountRegistryWidget } from "./widgets/w4_registry.js";

const VALID_TABS = new Set(["w1", "w2", "w3", "w4"]);
const MOUNTERS = {
  w1: mountHopfWidget,
  w2: mountContactWidget,
  w3: mountBf16Widget,
  w4: mountRegistryWidget,
};

const mounted = new Map();
let activeTab = "w1";

const toastEl = document.querySelector('[data-role="toast"]');
let toastTimer = null;

function showToast(msg) {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2400);
}

async function copyText(text, message = "Copied to clipboard.") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(message);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(message);
  }
}

/**
 * Export any rendered canvas with crisp white backing and permanent bottom-right
 * credit watermark (`Abay Bektursun · FormalRL-Audit (2026) · abay.tech`).
 */
function exportCanvasPng(sourceCanvas, filename = "formalrl_audit_figure.png") {
  const padBottom = 34;
  const out = document.createElement("canvas");
  out.width = sourceCanvas.width;
  out.height = sourceCanvas.height + padBottom;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(sourceCanvas, 0, 0);

  ctx.fillStyle = "#64748B";
  ctx.font = `600 ${Math.max(12, Math.round(out.width * 0.015))}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textAlign = "right";
  ctx.fillText(
    "Abay Bektursun · FormalRL-Audit (2026) · abay.tech",
    out.width - 16,
    out.height - 11
  );

  const link = document.createElement("a");
  link.download = filename;
  link.href = out.toDataURL("image/png");
  link.click();
  showToast(`Exported ${filename}`);
}

const helpers = {
  copyText,
  exportCanvasPng,
  showToast,
  switchTab: (tabId) => activateTab(tabId, true),
};

async function activateTab(tabId, updateHash = true) {
  if (!VALID_TABS.has(tabId)) tabId = "w1";
  activeTab = tabId;

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const isAct = btn.dataset.tab === tabId;
    btn.classList.toggle("active", isAct);
    btn.setAttribute("aria-selected", String(isAct));
  });

  document.querySelectorAll("[data-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.panel !== tabId;
  });

  const stage = document.getElementById(`stage-${tabId}`);
  if (stage && !mounted.has(tabId)) {
    const instance = await MOUNTERS[tabId](stage, helpers);
    mounted.set(tabId, instance);
  } else if (mounted.has(tabId)) {
    const inst = mounted.get(tabId);
    if (inst && typeof inst.render === "function") inst.render();
  }

  if (updateHash && !isEmbedMode()) {
    history.replaceState(null, "", `#${tabId}`);
  }
  notifyEmbedHeight();
}

function getQueryParams() {
  return new URLSearchParams(window.location.search);
}

function isEmbedMode() {
  const em = getQueryParams().get("embed");
  return em && VALID_TABS.has(em);
}

function notifyEmbedHeight() {
  if (!isEmbedMode()) return;
  const h = Math.ceil(document.documentElement.scrollHeight);
  window.parent?.postMessage({ type: "formalrl-resize", height: h }, "*");
}

function init() {
  const params = getQueryParams();

  // Optional dark theme
  if (params.get("theme") === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
  }
  document.querySelector('[data-action="toggle-theme"]')?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    if (cur === "dark") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", "dark");
  });

  document.querySelector('[data-action="copy-pip"]')?.addEventListener("click", () => {
    copyText("pip install rl-audit && rl-audit presets", "Copied quickstart CLI command.");
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab, true));
  });

  // Handle `?embed=w1|w2|w3|w4` zero-chrome iframe mode for abay.tech
  const embedTarget = params.get("embed");
  if (embedTarget && VALID_TABS.has(embedTarget)) {
    document.querySelectorAll('[data-role="site-chrome"]').forEach((el) => { el.hidden = true; });
    const tabBar = document.querySelector('[data-role="tab-bar"]');
    if (tabBar) tabBar.hidden = true;
    const embedBar = document.querySelector('[data-role="embed-chrome"]');
    if (embedBar) embedBar.hidden = false;
    const openLink = document.querySelector('[data-role="embed-open-link"]');
    if (openLink) openLink.href = `./index.html#${embedTarget}`;
    document.querySelector(".main-content")?.setAttribute("style", "padding-top: 12px; padding-bottom: 14px;");

    activateTab(embedTarget, false);
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(notifyEmbedHeight);
      ro.observe(document.body);
    }
    return;
  }

  // Standard hash routing (#w1..#w4)
  const hashTab = window.location.hash.replace(/^#/, "");
  const initialTab = VALID_TABS.has(hashTab) ? hashTab : "w1";
  activateTab(initialTab, false);

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace(/^#/, "");
    if (VALID_TABS.has(h) && h !== activeTab) activateTab(h, false);
  });
}

init();
