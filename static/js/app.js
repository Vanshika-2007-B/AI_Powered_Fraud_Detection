"use strict";
/* FraudShield AI dashboard logic.
   Data comes from the JSON API in app.py. Live updates arrive over SSE
   (/api/stream) with an automatic polling fallback. */

const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

const COLORS = { legit: "#2f9e7e", susp: "#fbbf24", fraud: "#f87171", accent: "#38bdf8" };

const state = {
  summary: null,
  feed: [],                // newest-first scored transactions (overview)
  txnCache: new Map(),     // seq -> full transaction object
  alerts: [],
  seenAlertIds: new Set(),
  alertsInitialised: false,
  users: [],
  userById: new Map(),
  metrics: null,
  catalog: null,
  lastSeq: 0,
  lastLiveAt: Date.now(),
  currentView: "overview",
  filterCls: "",
  paused: false,
};

/* ---------------------------------------------------------------- helpers */
function fmtINR(v, compact) {
  const n = Number(v) || 0;
  if (compact) {
    if (Math.abs(n) >= 1e7) return "₹" + (n / 1e7).toFixed(2) + " Cr";
    if (Math.abs(n) >= 1e5) return "₹" + (n / 1e5).toFixed(1) + " L";
    if (Math.abs(n) >= 1e3) return "₹" + (n / 1e3).toFixed(1) + "k";
  }
  return "₹" + n.toLocaleString("en-IN", { maximumFractionDigits: 0 });
}
function fmtTime(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  return d.toLocaleString("en-IN", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
}
function fmtClock(iso) {
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleTimeString("en-IN", { hour12: false });
}
function riskClass(name) {
  return name === "Fraudulent" ? "risk-fraud" : name === "Suspicious" ? "risk-susp" : "risk-legit";
}
function riskDot(name) {
  return name === "Fraudulent" ? COLORS.fraud : name === "Suspicious" ? COLORS.susp : "#34d399";
}
function verdictPill(cls) { return `<span class="verdict verdict-${cls}">${cls}</span>`; }
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error(path + " -> " + res.status);
  return res.json();
}
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
function cacheTxn(t) { if (t && t.seq != null) state.txnCache.set(t.seq, t); }

/* ------------------------------------------------------------------ charts */
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.parentElement.clientWidth - 40;
  const h = canvas.getAttribute("height") ? parseInt(canvas.getAttribute("height"), 10) : 260;
  canvas.width = w * dpr; canvas.height = h * dpr;
  canvas.style.height = h + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawTrend(buckets) {
  const canvas = $("#chart-trend");
  if (!canvas || !buckets) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const padL = 38, padR = 12, padT = 14, padB = 26;
  const cw = w - padL - padR, ch = h - padT - padB;
  const maxCount = Math.max(10, ...buckets.map((b) => b.total));
  // gridlines
  ctx.strokeStyle = "#1b2947"; ctx.fillStyle = "#647a97"; ctx.font = "10px sans-serif"; ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = padT + ch - (ch * g) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
    ctx.fillText(String(Math.round((maxCount * g) / 4)), 8, y + 3);
  }
  const slot = cw / buckets.length, bw = Math.min(22, slot * 0.62);
  buckets.forEach((b, i) => {
    const x = padL + slot * i + (slot - bw) / 2;
    let y = padT + ch;
    const seg = (val, color) => {
      const sh = (val / maxCount) * ch;
      if (sh <= 0) return;
      ctx.fillStyle = color;
      ctx.fillRect(x, y - sh, bw, sh);
      y -= sh;
    };
    seg(b.legitimate, "rgba(47,158,126,.75)");
    seg(b.suspicious, COLORS.susp);
    seg(b.fraudulent, COLORS.fraud);
    if (i % 3 === 0) { ctx.fillStyle = "#647a97"; ctx.fillText(b.label.slice(0, 2), x + bw / 2 - 6, h - 8); }
  });
  // avg-risk line (secondary 0..100 scale)
  ctx.strokeStyle = COLORS.accent; ctx.lineWidth = 2; ctx.beginPath();
  buckets.forEach((b, i) => {
    const x = padL + slot * i + slot / 2;
    const y = padT + ch - (Math.min(100, b.avg_risk) / 100) * ch;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = COLORS.accent; ctx.font = "bold 10px sans-serif";
  ctx.fillText("avg risk", padL + cw - 52, padT + 4);
}

function drawDonut(dist) {
  const canvas = $("#chart-donut");
  if (!canvas || !dist) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const total = (dist.Legitimate || 0) + (dist.Suspicious || 0) + (dist.Fraudulent || 0);
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) / 2 - 12, ir = r * 0.62;
  const parts = [
    [dist.Legitimate || 0, COLORS.legit, "Legitimate"],
    [dist.Suspicious || 0, COLORS.susp, "Suspicious"],
    [dist.Fraudulent || 0, COLORS.fraud, "Fraudulent"],
  ];
  let a = -Math.PI / 2;
  parts.forEach(([v, color]) => {
    const sweep = total ? (v / total) * Math.PI * 2 : 0;
    ctx.beginPath();
    ctx.arc(cx, cy, r, a, a + sweep);
    ctx.arc(cx, cy, ir, a + sweep, a, true);
    ctx.closePath(); ctx.fillStyle = color; ctx.fill();
    a += sweep;
  });
  ctx.fillStyle = "#e5edf7"; ctx.font = "800 20px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(total.toLocaleString("en-IN"), cx, cy + 2);
  ctx.fillStyle = "#8fa3bf"; ctx.font = "11px sans-serif";
  ctx.fillText("transactions", cx, cy + 20);
  ctx.textAlign = "left";
  $("#donut-legend").innerHTML = parts.map(([v, c, label]) =>
    `<span><i class="dot" style="background:${c};width:10px;height:10px;border-radius:3px;display:inline-block"></i> ${label} <b>${total ? ((v / total) * 100).toFixed(1) : 0}%</b></span>`).join("");
}

function drawGauge(canvas, score, color) {
  const dpr = window.devicePixelRatio || 1;
  const w = 240, h = 140;
  canvas.width = w * dpr; canvas.height = h * dpr;
  canvas.style.width = w + "px"; canvas.style.height = h + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cx = w / 2, cy = h - 18, r = 96;
  ctx.lineWidth = 16; ctx.lineCap = "round";
  ctx.strokeStyle = "#182642";
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, 0); ctx.stroke();
  const frac = Math.max(0, Math.min(1, score / 100));
  ctx.strokeStyle = color;
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, Math.PI + Math.PI * frac); ctx.stroke();
  ctx.fillStyle = "#e5edf7"; ctx.font = "900 40px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(String(score), cx, cy - 26);
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#8fa3bf";
  ctx.fillText("/ 100 risk", cx, cy - 8);
  ctx.textAlign = "left";
}

/* ----------------------------------------------------------------- renders */
function renderSummary(s) {
  state.summary = s;
  $("#kpi-total").textContent = s.total_monitored.toLocaleString("en-IN");
  $("#kpi-fraud").textContent = s.fraud_blocked.toLocaleString("en-IN");
  $("#kpi-susp").textContent = s.suspicious_review.toLocaleString("en-IN");
  $("#kpi-amount").textContent = fmtINR(s.amount_blocked, true);
  $("#kpi-amount").title = fmtINR(s.amount_blocked);
  $("#kpi-alerts").textContent = s.open_alerts.toLocaleString("en-IN");
  $("#kpi-avg").textContent = s.avg_risk;
  $("#sim-clock").textContent = "🕐 " + fmtClock(s.now) + " · simulation time";
  const badge = $("#nav-alert-badge");
  badge.hidden = s.open_alerts === 0;
  badge.textContent = s.open_alerts;
  $("#live-state").textContent = s.paused ? "Stream paused" : "Stream live";
  $("#live-pulse").classList.toggle("paused", !!s.paused);
  $("#btn-pause").textContent = s.paused ? "▶ Resume stream" : "⏸ Pause stream";

  drawTrend(s.trends);
  drawDonut(s.distribution);

  // scenario detection (live store ground truth)
  const scen = Object.entries(s.scenario_detection || {});
  $("#scenario-list").innerHTML = scen.length ? scen.map(([name, v]) => {
    const pct = v.total ? Math.round((v.blocked / v.total) * 100) : 0;
    return `<div class="mini-row"><span style="min-width:128px">${esc(name.replace(/_/g, " "))}</span>
      <span class="bar-track"><span class="bar-fill ${pct >= 90 ? "green" : pct >= 60 ? "amber" : "red"}" style="display:block;width:${pct}%"></span></span>
      <span class="mini-val">${v.blocked}/${v.total} · ${pct}%</span></div>`;
  }).join("") : `<p class="muted">No labelled fraud in stream yet.</p>`;

  $("#reasons-list").innerHTML = (s.top_reasons || []).length ? s.top_reasons.map((r) => {
    const max = Math.max(...s.top_reasons.map((x) => x.count), 1);
    return `<div class="mini-row"><span style="min-width:150px">${esc(r.reason)}</span>
      <span class="bar-track"><span class="bar-fill amber" style="display:block;width:${Math.round((r.count / max) * 100)}%"></span></span>
      <span class="mini-val">${r.count}</span></div>`;
  }).join("") : `<p class="muted">No flagged transactions yet.</p>`;

  $("#risky-users").innerHTML = (s.riskiest_users || []).length ? s.riskiest_users.map((u) =>
    `<div class="mini-row"><span>${esc(u.user_name)} <span class="sub">(${esc(u.user_id)})</span></span>
     <span class="risk-badge ${u.max_risk >= 70 ? "risk-fraud" : u.max_risk >= 40 ? "risk-susp" : "risk-legit"}"><span class="risk-dot" style="background:${u.max_risk >= 70 ? COLORS.fraud : u.max_risk >= 40 ? COLORS.susp : "#34d399"}"></span>${u.max_risk}</span></div>`).join("")
    : `<p class="muted">No data yet.</p>`;
}

function txnRow(t, opts = {}) {
  const tr = document.createElement("tr");
  if (opts.flash) tr.className = "new-row";
  if (t.classification === "Fraudulent") tr.classList.add("is-fraud");
  tr.innerHTML = `
    <td style="white-space:nowrap">${fmtTime(t.timestamp)}</td>
    <td>${esc(t.user_name)}<div class="sub">${esc(t.user_id)}</div></td>
    ${opts.detail ? `<td>${esc(t.merchant)}<div class="sub">${esc(t.category)}</div></td>` : `<td>${esc(t.merchant)}<div class="sub">${esc(t.category)}</div></td>`}
    <td>${esc(t.city)}<div class="sub">${esc(t.country)}</div></td>
    ${opts.device ? `<td>${esc(t.device)}<div class="sub">${esc(t.channel)}</div></td>` : ""}
    <td class="num">${fmtINR(t.amount)}</td>
    <td><span class="risk-badge ${riskClass(t.classification)}"><span class="risk-dot" style="background:${riskDot(t.classification)}"></span>${t.risk_score}</span></td>
    <td>${verdictPill(t.classification)}</td>`;
  tr.addEventListener("click", () => openDrawer(t));
  return tr;
}

function renderFeed() {
  const tbody = $("#feed-table tbody");
  tbody.innerHTML = "";
  state.feed.slice(0, 18).forEach((t) => tbody.appendChild(txnRow(t)));
  $("#feed-count").textContent = state.feed.length ? `latest ${Math.min(state.feed.length, 18)} · click a row for the full analysis` : "";
}

async function loadTransactionsView() {
  const q = $("#filter-q").value.trim();
  const minRisk = $("#filter-risk").value;
  const params = new URLSearchParams({ limit: "150" });
  if (state.filterCls) params.set("classification", state.filterCls);
  if (q) params.set("q", q);
  if (Number(minRisk) > 0) params.set("min_risk", minRisk);
  try {
    const data = await api("/api/transactions?" + params);
    const tbody = $("#txn-table tbody");
    tbody.innerHTML = "";
    data.transactions.forEach((t) => { cacheTxn(t); tbody.appendChild(txnRow(t, { detail: true, device: true })); });
    $("#txn-count").textContent = `${data.transactions.length} transaction(s) shown · click a row for reasons, contributing factors and the user's behavioural context.`;
  } catch (e) { console.error(e); }
}

async function loadAlerts() {
  try {
    const data = await api("/api/alerts");
    const isFirst = !state.alertsInitialised;
    state.alerts = data.alerts;
    // toast only for genuinely new live alerts
    data.alerts.forEach((a) => {
      if (!isFirst && !state.seenAlertIds.has(a.id) && a.status === "open") toastAlert(a);
      state.seenAlertIds.add(a.id);
    });
    state.alertsInitialised = true;
    renderAlerts();
  } catch (e) { console.error(e); }
}

function renderAlerts() {
  const wrap = $("#alerts-list");
  if (!state.alerts.length) { wrap.innerHTML = `<p class="muted">🎉 No alerts. The stream is clean right now — use “Inject attack” in the sidebar to fire a fraud attempt at the engine.</p>`; return; }
  wrap.innerHTML = "";
  state.alerts.slice(0, 60).forEach((a) => {
    const div = document.createElement("div");
    div.className = "alert" + (a.status === "acknowledged" ? " acked" : "");
    div.innerHTML = `
      <div class="alert-score">${a.risk_score}</div>
      <div class="alert-body">
        <div class="alert-title">${fmtINR(a.amount)} at ${esc(a.merchant)} · ${esc(a.city)} — ${esc(a.user_name)} (${esc(a.user_id)})</div>
        <div class="alert-reasons">${esc(a.reasons.map((r) => r.text).join(" · ")) || "High ensemble risk score"}</div>
        <div class="sub" style="margin-top:4px">${fmtTime(a.timestamp)}${a.scenario ? " · ground-truth pattern: " + esc(a.scenario.replace(/_/g, " ")) : ""} · ${a.status === "acknowledged" ? "acknowledged by analyst" : "awaiting analyst review"}</div>
      </div>
      ${a.status === "open" ? `<button class="btn btn-ghost btn-sm ack-btn" data-ack="${a.id}">✓ Acknowledge</button>` : ""}`;
    wrap.appendChild(div);
  });
  wrap.querySelectorAll("[data-ack]").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/alerts/${b.dataset.ack}/acknowledge`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    loadAlerts(); refreshSummary();
  }));
}

function toastAlert(a) {
  const box = $("#toasts");
  const div = document.createElement("div");
  div.className = "toast";
  div.innerHTML = `<b>🚨 High-risk fraud alert · score ${a.risk_score}</b>
    <div class="t-text">${fmtINR(a.amount)} at ${esc(a.merchant)}, ${esc(a.city)} — ${esc(a.user_name)}. ${esc(a.reasons[0] ? a.reasons[0].text : "")}</div>`;
  box.appendChild(div);
  setTimeout(() => { div.style.opacity = "0"; div.style.transition = "opacity .4s"; setTimeout(() => div.remove(), 420); }, 6500);
}

/* ------------------------------------------------------------------- users */
function renderUsers(filter = "") {
  const q = filter.toLowerCase();
  const grid = $("#users-grid");
  const list = state.users.filter((u) =>
    !q || u.user_name.toLowerCase().includes(q) || u.user_id.toLowerCase().includes(q) || u.home_city.toLowerCase().includes(q));
  $("#user-count").textContent = `${list.length} of ${state.users.length} customers · click a card for the learned profile`;
  grid.innerHTML = "";
  list.slice(0, 96).forEach((u) => {
    const maxH = Math.max(...u.hour_counts, 1);
    const bars = u.hour_counts.map((c, h) => {
      const active = (u.hour_counts[h] || 0) >= Math.max(1, 0.02 * u.txn_count);
      return `<i class="${active ? "" : "off"}" style="height:${Math.max(4, (c / maxH) * 100)}%" title="${h}:00 — ${c} txns"></i>`;
    }).join("");
    const div = document.createElement("div");
    div.className = "user-card";
    div.innerHTML = `
      <h4>${esc(u.user_name)}</h4>
      <div class="user-meta">${esc(u.user_id)} · 🏠 ${esc(u.home_city)}, ${esc(u.home_country)}</div>
      <div class="user-stats">
        <span><b>${fmtINR(u.typical_amount_median)}</b>typical spend</span>
        <span><b>${u.txn_count}</b>history txns</span>
        <span><b>${u.devices.length}</b>devices</span>
        <span><b>${u.cities.length}</b>cities</span>
      </div>
      <div class="hour-bars" title="Activity by hour of day (bright = usual hours)">${bars}</div>
      <div class="sub" style="margin-top:5px">Top: ${u.top_categories.slice(0, 3).map((c) => esc(c.category)).join(", ") || "—"}</div>`;
    div.addEventListener("click", () => openUserModal(u));
    grid.appendChild(div);
  });
  if (!list.length) grid.innerHTML = `<p class="muted">No users match “${esc(filter)}”.</p>`;
}

async function loadUsers() {
  try {
    const data = await api("/api/users");
    state.users = data.users;
    state.userById = new Map(data.users.map((u) => [u.user_id, u]));
    renderUsers($("#user-q").value.trim());
  } catch (e) { console.error(e); }
}

function openUserModal(u) {
  const maxH = Math.max(...u.hour_counts, 1);
  const bars = u.hour_counts.map((c, h) =>
    `<i style="height:${Math.max(4, (c / maxH) * 100)}%" title="${h}:00 — ${c}"></i>`).join("");
  $("#user-modal-content").innerHTML = `
    <h2>${esc(u.user_name)}</h2>
    <div class="sub">${esc(u.user_id)} · home ${esc(u.home_city)}, ${esc(u.home_country)} · ${u.txn_count} legitimate history transactions learned</div>
    <div class="ctx-grid">
      <div class="ctx-cell"><div class="l">Typical spend (median)</div><div class="v">${fmtINR(u.typical_amount_median)}</div></div>
      <div class="ctx-cell"><div class="l">Spend mean ± std</div><div class="v">${fmtINR(u.typical_amount_mean)} ± ${fmtINR(u.typical_amount_std)}</div></div>
    </div>
    <h4 style="margin:12px 0 6px">Usual activity by hour</h4>
    <div class="hour-bars" style="height:64px">${bars}</div>
    <div class="sub">00:00 → 23:00 · transactions outside the usual window raise the risk score</div>
    <h4 style="margin:16px 0 6px">Known devices</h4><div>${u.devices.map((d) => `<span class="chip" style="cursor:default;margin:2px">${esc(d)}</span>`).join("")}</div>
    <h4 style="margin:14px 0 6px">Known cities</h4><div>${u.cities.map((c) => `<span class="chip" style="cursor:default;margin:2px">${esc(c)}</span>`).join("")}</div>
    <h4 style="margin:14px 0 6px">Usual merchants</h4><div class="sub" style="line-height:1.7">${u.merchants.map(esc).join(", ")}</div>
    <h4 style="margin:14px 0 6px">Top categories</h4>
    ${u.top_categories.map((c) => `<div class="kv"><span>${esc(c.category)}</span><b>${c.count} txns</b></div>`).join("")}`;
  $("#user-modal-backdrop").hidden = false;
}

/* ------------------------------------------------------------------ drawer */
function openDrawer(t) {
  const ctx = t.context || {};
  const reasons = (t.reasons || []).map((r) =>
    `<li class="${r.weight >= 0.6 ? "strong" : ""}">⚠️ ${esc(r.text)}</li>`).join("")
    || `<li style="border-left-color:var(--green)">✅ Nothing unusual for this user — amount, device, location and timing all match their learned profile.</li>`;
  const maxF = Math.max(...(t.top_factors || []).map((f) => Math.abs(f.value)), 0.01);
  const factors = (t.top_factors || []).map((f) => `
    <div class="factor-row"><span>${esc(f.feature.replace(/_/g, " "))}</span>
    <span class="bar-track"><span class="bar-fill ${f.value > 0 ? "red" : "green"}" style="display:block;width:${Math.min(100, (Math.abs(f.value) / maxF) * 100)}%"></span></span>
    <span class="fv">${f.value > 0 ? "+" : ""}${Number(f.value).toFixed(2)}</span></div>`).join("");
  const cell = (label, value, cls = "") => `<div class="ctx-cell"><div class="l">${label}</div><div class="v ${cls}">${value}</div></div>`;
  const groundTruth = t.scenario
    ? ` · ground truth: <b style="color:var(--red)">fraud (${esc(t.scenario.replace(/_/g, " "))})</b>`
    : t.label === 0 ? " · ground truth: legitimate" : "";
  $("#drawer-content").innerHTML = `
    <div class="sub">${fmtTime(t.timestamp)} · seq #${t.seq ?? "—"}${groundTruth}</div>
    <h2 style="margin-top:6px">${fmtINR(t.amount)} <span class="sub">at ${esc(t.merchant)}</span></h2>
    <div style="margin:8px 0 4px"><span class="risk-badge ${riskClass(t.classification)}" style="font-size:17px"><span class="risk-dot" style="background:${riskDot(t.classification)};width:12px;height:12px"></span>Risk score ${t.risk_score}/100</span> &nbsp; ${verdictPill(t.classification)}</div>
    <p class="sub">${esc(t.user_name)} (${esc(t.user_id)}) · ${esc(t.city)}, ${esc(t.country)} · ${esc(t.device)} · ${esc(t.channel)} · ${esc(t.category)}</p>
    <h4 style="margin:16px 0 4px">Why this score?</h4>
    <ul class="reason-list">${reasons}</ul>
    <h4 style="margin:14px 0 4px">Strongest model factors <span class="sub">(logistic-regression contributions)</span></h4>
    ${factors || `<p class="muted">No strong factors.</p>`}
    <h4 style="margin:16px 0 4px">Behavioural context</h4>
    <div class="ctx-grid">
      ${cell("User's typical spend", fmtINR(ctx.user_median))}
      ${cell("Amount vs typical", `${Number(ctx.amount_ratio || 0).toFixed(1)}×`, ctx.amount_ratio >= 3 ? "bad" : ctx.amount_ratio >= 2 ? "warn" : "")}
      ${cell("Device known?", ctx.is_new_device ? "No — new device!" : "Yes", ctx.is_new_device ? "bad" : "")}
      ${cell("Location known?", ctx.is_new_location ? "No — first time here" : "Yes", ctx.is_new_location ? "warn" : "")}
      ${cell("Distance from home", `${Number(ctx.dist_from_home_km || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 })} km`, ctx.is_foreign ? "warn" : "")}
      ${cell("Txns last 1h / 24h", `${ctx.velocity_1h ?? 0} / ${ctx.velocity_24h ?? 0}`, (ctx.velocity_1h || 0) >= 5 ? "bad" : (ctx.velocity_1h || 0) >= 3 ? "warn" : "")}
      ${cell("Minutes since prev txn", `${Number(ctx.minutes_since_last || 0).toFixed(0)} min`, ctx.is_impossible_travel ? "bad" : "")}
      ${cell("Implied travel speed", `${Number(ctx.travel_speed_kmh || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 })} km/h`, ctx.is_impossible_travel ? "bad" : "")}
    </div>
    <h4 style="margin:10px 0 4px">Model probabilities</h4>
    <div class="prob-rows">
      ${probRow("Ensemble P(fraud)", t.supervised_probability, "red")}
      ${probRow("Logistic regression", t.lr_probability, "red")}
      ${probRow("Gaussian Naive Bayes", t.nb_probability, "red")}
      ${probRow("Per-user anomaly score", t.anomaly_score, "amber")}
    </div>`;
  $("#drawer").hidden = false;
  $("#drawer-backdrop").hidden = false;
}
function probRow(label, v, colorCls) {
  const pct = Math.round((Number(v) || 0) * 100);
  return `<div class="factor-row"><span>${label}</span>
    <span class="bar-track"><span class="bar-fill ${colorCls}" style="display:block;width:${pct}%"></span></span>
    <span class="fv">${pct}%</span></div>`;
}
function closeDrawer() { $("#drawer").hidden = true; $("#drawer-backdrop").hidden = true; }

/* ------------------------------------------------------------------ model */
function renderMetrics() {
  const m = state.metrics;
  if (!m) return;
  const ai = m.ai, rl = m.rule_based;
  const fpRatio = rl.fp && ai.fp ? Math.round(rl.fp / ai.fp) : null;
  const row = (label, a, b, why, good) =>
    `<tr><td><b>${label}</b></td><td class="${good ? "metric-good" : ""}">${a}</td><td class="${good ? "metric-bad" : ""}">${b}</td><td class="sub">${why}</td></tr>`;
  const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
  $("#metrics-table tbody").innerHTML = [
    row("Precision (alerts that are real fraud)", pct(ai.precision), pct(rl.precision), "Higher = fewer wasted analyst reviews", true),
    row("Recall @ fraud threshold (blocked outright)", pct(ai.recall), pct(rl.recall), "Share of fraud stopped automatically", true),
    row("Recall incl. “Suspicious” review queue", pct(ai.recall_with_suspicious), "—", "Fraud either blocked or sent to a human", true),
    row("F1 score", ai.f1.toFixed(3), rl.f1.toFixed(3), "Balance of precision and recall", true),
    row("False-positive rate", pct(ai.false_positive_rate) + ` (${ai.fp} false alarms)`, pct(rl.false_positive_rate) + ` (${rl.fp} false alarms)`, `The AI engine produces ${fpRatio ? fpRatio + "× fewer" : "far fewer"} false alarms — legitimate customers are rarely blocked`, true),
    row("Accuracy", pct(ai.accuracy), pct(rl.accuracy), "Overall correct verdicts", true),
    row("ROC-AUC (ranking quality)", ai.auc ? ai.auc.toFixed(3) : "—", "n/a (no score)", "How well real fraud ranks above legit traffic", true),
  ].join("");

  $("#confusion").innerHTML = `
    <div></div><div class="cm-head">Predicted legit</div><div class="cm-head">Predicted fraud</div>
    <div class="cm-head" style="text-align:left">Actual legit</div>
    <div class="cm-cell cm-tn">${ai.tn.toLocaleString()}<small>true negatives</small></div>
    <div class="cm-cell cm-fp">${ai.fp}<small>false positives</small></div>
    <div class="cm-head" style="text-align:left">Actual fraud</div>
    <div class="cm-cell cm-fn">${ai.fn}<small>missed (→ review queue mostly)</small></div>
    <div class="cm-cell cm-tp">${ai.tp}<small>true positives</small></div>`;

  const scen = m.scenario_stats || {};
  $("#model-scenarios").innerHTML = Object.entries(scen).map(([name, v]) => {
    const pctB = v.total ? Math.round((v.caught_fraud / v.total) * 100) : 0;
    const pctA = v.total ? Math.round((v.caught_any / v.total) * 100) : 0;
    return `<div class="mini-row"><span style="min-width:140px">${esc(name.replace(/_/g, " "))}</span>
      <span class="bar-track"><span class="bar-fill ${pctA >= 95 ? "green" : pctA >= 80 ? "amber" : "red"}" style="display:block;width:${pctA}%"></span></span>
      <span class="mini-val" title="Blocked outright / flagged incl. suspicious">${v.caught_fraud}/${v.total} blocked · ${pctA}% flagged</span></div>`;
  }).join("") || `<p class="muted">No data.</p>`;

  const tr = m.training;
  $("#training-info").innerHTML = [
    ["Users profiled", tr.users],
    ["Historical ledger", tr.ledger_transactions.toLocaleString("en-IN") + " transactions"],
    ["Training period (first ~72% of days)", tr.train_transactions.toLocaleString("en-IN")],
    ["Fraud share in training data", (tr.train_fraud_rate * 100).toFixed(1) + "%"],
    ["Held-out test period", tr.test_transactions.toLocaleString("en-IN") + " transactions (" + tr.test_fraud + " fraud)"],
    ["Features per transaction", tr.features + " behavioural features"],
    ["Ensemble weight (LR / NB)", `${tr.ensemble_weight_lr.toFixed(1)} / ${(1 - tr.ensemble_weight_lr).toFixed(1)} — chosen by validation AUC`],
    ["Alert thresholds", `Suspicious ≥ ${m.thresholds.suspicious} · Fraudulent ≥ ${m.thresholds.fraudulent}`],
    ["Training time (pure Python, stdlib only)", tr.training_seconds + "s"],
  ].map(([k, v]) => `<div class="kv"><span>${k}</span><b>${v}</b></div>`).join("");

  $("#model-chip").textContent = `🧠 AI AUC ${ai.auc ? ai.auc.toFixed(3) : "—"} · precision ${pct(ai.precision)} · ${fpRatio ? fpRatio + "× fewer false alarms than rules" : ""}`;
}

/* ----------------------------------------------------------------- scorer */
function fillScorerCatalog() {
  const c = state.catalog;
  if (!c) return;
  $("#f-user").innerHTML = c.users.map((u) => `<option value="${u.user_id}">${esc(u.user_name)} (${u.user_id} · ${esc(u.home_city)})</option>`).join("");
  $("#f-category").innerHTML = c.categories.map((x) => `<option>${esc(x)}</option>`).join("");
  $("#f-city").innerHTML = c.cities.map((x) => `<option>${esc(x)}</option>`).join("");
  $("#f-device").innerHTML = [...c.devices, "Unknown Device (emulator)", "Linux Workstation (fresh)"].map((x) => `<option>${esc(x)}</option>`).join("");
  setScorerTime(new Date());
  syncMerchant();
}
function setScorerTime(d) {
  const pad = (n) => String(n).padStart(2, "0");
  $("#f-ts").value = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function syncMerchant() {
  const cat = $("#f-category").value;
  const list = state.catalog?.merchants_by_category?.[cat] || [];
  if (list.length) $("#f-merchant").value = list[0];
}
function applyPreset(name) {
  const uid = $("#f-user").value;
  const u = state.userById.get(uid);
  if (!u) return;
  const median = u.typical_amount_median || 1000;
  const now = state.summary ? new Date(state.summary.now) : new Date();
  const set = (amount, cat, merchant, city, device, channel, when) => {
    $("#f-amount").value = Math.round(amount);
    $("#f-category").value = cat; $("#f-merchant").value = merchant;
    $("#f-city").value = city; $("#f-device").value = device; $("#f-channel").value = channel;
    setScorerTime(when);
  };
  const knownDevice = u.devices[0];
  const knownMerchant = (u.merchants && u.merchants[0]) || "Local Market";
  if (name === "legit") {
    set(median * 1.1, "groceries", knownMerchant.includes("Market") ? "Local Kirana Store" : knownMerchant, u.home_city, knownDevice, "pos", now);
  } else if (name === "takeover") {
    const far = u.home_city === "New York" ? "Dubai" : "New York";
    const t = new Date(now); t.setHours(3, 15, 0, 0);
    set(median * 6.5, "electronics", "Croma", far, "Unknown Device (emulator)", "online", t);
  } else if (name === "travel") {
    const far = u.home_city === "London" ? "Singapore" : "London";
    const t = new Date(now); t.setHours(14, 5, 0, 0);
    set(median * 2.2, "shopping", "Amazon.in", far, "Unknown Device (emulator)", "online", t);
  } else if (name === "big") {
    set(median * 12, "electronics", "Apple Store", u.home_city, knownDevice, "online", now);
  }
}

async function runScore() {
  const body = {
    user_id: $("#f-user").value,
    amount: parseFloat($("#f-amount").value),
    category: $("#f-category").value,
    merchant: $("#f-merchant").value,
    city: $("#f-city").value,
    device: $("#f-device").value,
    channel: $("#f-channel").value,
    timestamp: $("#f-ts").value,
  };
  $("#score-result").innerHTML = `<p class="muted">Scoring…</p>`;
  try {
    const t = await api("/api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    renderScoreResult(t);
  } catch (e) {
    $("#score-result").innerHTML = `<p style="color:var(--red)">⚠️ ${esc(e.message)}</p>`;
  }
}

function renderScoreResult(t) {
  const color = t.classification === "Fraudulent" ? COLORS.fraud : t.classification === "Suspicious" ? COLORS.susp : "#34d399";
  const maxF = Math.max(...(t.top_factors || []).map((f) => Math.abs(f.value)), 0.01);
  $("#score-result").innerHTML = `
    <div class="gauge-wrap"><canvas id="gauge"></canvas></div>
    <div class="score-big">${verdictPill(t.classification)}<div class="sub" style="margin-top:8px">${esc(t.user_name)} · ${fmtINR(t.amount)} at ${esc(t.merchant)}, ${esc(t.city)}</div></div>
    <ul class="reason-list">${(t.reasons || []).map((r) => `<li class="${r.weight >= 0.6 ? "strong" : ""}">⚠️ ${esc(r.text)}</li>`).join("") || `<li style="border-left-color:var(--green)">✅ Matches this user's learned behaviour.</li>`}</ul>
    <h4 style="margin:12px 0 4px">Strongest model factors</h4>
    ${(t.top_factors || []).map((f) => `
      <div class="factor-row"><span>${esc(f.feature.replace(/_/g, " "))}</span>
      <span class="bar-track"><span class="bar-fill ${f.value > 0 ? "red" : "green"}" style="display:block;width:${Math.min(100, (Math.abs(f.value) / maxF) * 100)}%"></span></span>
      <span class="fv">${f.value > 0 ? "+" : ""}${Number(f.value).toFixed(2)}</span></div>`).join("")}
    <div class="prob-rows">
      ${probRow("Ensemble P(fraud)", t.supervised_probability, "red")}
      ${probRow("Logistic regression", t.lr_probability, "red")}
      ${probRow("Gaussian Naive Bayes", t.nb_probability, "red")}
      ${probRow("Per-user anomaly", t.anomaly_score, "amber")}
    </div>
    <p class="card-note">Scored against ${esc(t.user_name)}'s live behaviour profile. The what-if scorer never writes to the profile.</p>`;
  drawGauge($("#gauge"), t.risk_score, color);
}

/* ------------------------------------------------------------------- live */
async function refreshSummary() {
  try { renderSummary(await api("/api/summary")); } catch (e) { console.error(e); }
}

function onLiveTxn(t) {
  cacheTxn(t);
  state.lastSeq = Math.max(state.lastSeq, t.seq || 0);
  state.lastLiveAt = Date.now();
  state.feed.unshift(t);
  if (state.feed.length > 60) state.feed.length = 60;
  if (state.currentView === "overview") {
    renderFeed();
    const first = $("#feed-table tbody tr");
    if (first) first.classList.add("new-row");
  }
  if (t.risk_score >= 70) loadAlerts();
  if (state.currentView === "transactions") debouncedTxnReload();
}
const debouncedTxnReload = debounce(loadTransactionsView, 1200);

async function pollSince() {
  try {
    const data = await api(`/api/transactions?since=${state.lastSeq}&limit=120`);
    (data.transactions || []).slice().reverse().forEach(onLiveTxn);
    state.lastSeq = Math.max(state.lastSeq, data.latest_seq || 0);
  } catch (e) { console.error(e); }
}

function connectLive() {
  let es = null;
  try { es = new EventSource("/api/stream"); } catch (e) { /* polling only */ }
  if (es) {
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "transaction") onLiveTxn(msg.transaction);
        else if (msg.type === "snapshot") {
          (msg.transactions || []).slice().reverse().forEach(onLiveTxn);
          if (msg.transactions.length) state.lastSeq = Math.max(state.lastSeq, ...msg.transactions.map((t) => t.seq || 0));
        }
      } catch (e) { /* ignore malformed */ }
    };
    es.onerror = () => { /* fallback poller below takes over */ };
  }
  // Polling fallback / safety net: if SSE goes quiet, poll for missed events.
  setInterval(() => { if (Date.now() - state.lastLiveAt > 7000) pollSince(); }, 3000);
}

/* -------------------------------------------------------------------- init */
const VIEW_TITLES = {
  overview: ["Fraud Overview", "Real-time monitoring of financial transactions"],
  transactions: ["Live Transactions", "Every scored transaction — click a row for the full analysis"],
  alerts: ["High-Risk Alerts", "Instant alerts for risk score ≥ 70 — acknowledge after review"],
  users: ["Behaviour Profiles", "What the engine has learned about each customer's normal behaviour"],
  model: ["Model Performance", "AI ensemble benchmarked against a classic rule-based system"],
  scorer: ["Live Risk Scorer", "Test the engine against any user's learned profile"],
};

function switchView(name) {
  state.currentView = name;
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  const [title, sub] = VIEW_TITLES[name] || ["", ""];
  $("#view-title").textContent = title;
  $("#view-sub").textContent = sub;
  if (name === "transactions") loadTransactionsView();
  if (name === "alerts") loadAlerts();
  if (name === "users") loadUsers();
  if (name === "model") renderMetrics();
  if (name === "overview" && state.summary) { drawTrend(state.summary.trends); drawDonut(state.summary.distribution); }
  window.scrollTo({ top: 0 });
}

async function init() {
  try {
    const [summary, txns, metrics, catalog] = await Promise.all([
      api("/api/summary"),
      api("/api/transactions?limit=40"),
      api("/api/metrics"),
      api("/api/catalog"),
    ]);
    state.metrics = metrics;
    state.catalog = catalog;
    renderSummary(summary);
    renderMetrics();
    fillScorerCatalog();
    (txns.transactions || []).slice().forEach((t) => { cacheTxn(t); state.feed.push(t); state.lastSeq = Math.max(state.lastSeq, t.seq || 0); });
    state.feed.sort((a, b) => (b.seq || 0) - (a.seq || 0));
    renderFeed();
    state.lastLiveAt = Date.now();
  } catch (e) {
    document.querySelector(".main").insertAdjacentHTML("afterbegin",
      `<div class="card" style="border-color:#7f2d3a;color:#fecaca">⚠️ Could not reach the API (${esc(e.message)}). Is the server running? <button class="btn btn-sm" onclick="location.reload()">Retry</button></div>`);
    console.error(e);
  }
  loadAlerts();
  loadUsers();
  connectLive();
  setInterval(refreshSummary, 5000);
  setInterval(() => { if (state.currentView === "users") loadUsers(); }, 20000);
}

document.addEventListener("DOMContentLoaded", () => {
  $$("#nav button").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#drawer-backdrop").addEventListener("click", closeDrawer);
  $("#user-modal-close").addEventListener("click", () => { $("#user-modal-backdrop").hidden = true; });
  $("#user-modal-backdrop").addEventListener("click", (e) => { if (e.target.id === "user-modal-backdrop") e.target.hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeDrawer(); $("#user-modal-backdrop").hidden = true; } });

  $("#filter-chips").addEventListener("click", (e) => {
    const btn = e.target.closest(".chip[data-cls]");
    if (!btn) return;
    $$("#filter-chips .chip").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    state.filterCls = btn.dataset.cls;
    loadTransactionsView();
  });
  $("#filter-q").addEventListener("input", debounce(loadTransactionsView, 300));
  $("#filter-risk").addEventListener("input", (e) => { $("#filter-risk-val").textContent = e.target.value; debouncedTxnReload(); });
  $("#btn-refresh-txns").addEventListener("click", loadTransactionsView);
  $("#user-q").addEventListener("input", (e) => renderUsers(e.target.value.trim()));

  $("#btn-pause").addEventListener("click", async () => {
    const target = state.summary && state.summary.paused ? "resume" : "pause";
    await api(`/api/simulate/${target}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    refreshSummary();
  });
  $("#btn-inject").addEventListener("click", async () => {
    await api("/api/simulate/inject", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  });

  $("#f-category").addEventListener("change", syncMerchant);
  $$("[data-preset]").forEach((b) => b.addEventListener("click", () => { applyPreset(b.dataset.preset); runScore(); }));
  $("#btn-preset-random").addEventListener("click", () => {
    const users = state.catalog.users;
    $("#f-user").value = users[Math.floor(Math.random() * users.length)].user_id;
    applyPreset("legit"); runScore();
  });
  $("#btn-score").addEventListener("click", runScore);
  $("#score-form").addEventListener("submit", (e) => { e.preventDefault(); runScore(); });

  window.addEventListener("resize", debounce(() => {
    if (state.summary && state.currentView === "overview") { drawTrend(state.summary.trends); drawDonut(state.summary.distribution); }
  }, 180));

  init();
});
