/*
 * FraudShield AI — GitHub Pages live-demo engine (browser-side simulation).
 *
 * The production system runs a Python ML backend (see /app.py at repo root,
 * deployable on Render/Railway). GitHub Pages can only host static files, so
 * this file simulates that backend *in the visitor's browser*: it generates
 * customers with behaviour profiles, streams transactions (legitimate +
 * the same five fraud patterns), scores each one with profile-relative
 * heuristic rules mirroring the Python engine, and serves the exact same
 * /api/* responses the dashboard (js/app.js) expects — by intercepting
 * fetch() and EventSource. No data leaves the browser.
 *
 * The Model Performance numbers served by /api/metrics are the REAL
 * held-out results measured by the Python engine (see README).
 */
(function () {
  "use strict";

  /* ---------------------------------------------------------- geography */
  const CITIES = {
    Mumbai: ["IN", 19.076, 72.878], Delhi: ["IN", 28.614, 77.209],
    Bengaluru: ["IN", 12.972, 77.595], Hyderabad: ["IN", 17.385, 78.487],
    Chennai: ["IN", 13.083, 80.271], Pune: ["IN", 18.52, 73.857],
    Kolkata: ["IN", 22.573, 88.364], Ahmedabad: ["IN", 23.023, 72.571],
    Jaipur: ["IN", 26.912, 75.787], Nagpur: ["IN", 21.146, 79.088],
    Dubai: ["AE", 25.205, 55.271], Singapore: ["SG", 1.352, 103.82],
    London: ["GB", 51.507, -0.128], "New York": ["US", 40.713, -74.006],
    Frankfurt: ["DE", 50.111, 8.682],
  };
  const INDIAN = Object.keys(CITIES).filter((c) => CITIES[c][0] === "IN");
  const FOREIGN = Object.keys(CITIES).filter((c) => CITIES[c][0] !== "IN");
  function distKm(a, b) {
    if (a === b) return 0;
    const [c1, la1, lo1] = CITIES[a], [c2, la2, lo2] = CITIES[b];
    if (!c1 || !c2) return 0;
    const R = 6371, p1 = la1 * Math.PI / 180, p2 = la2 * Math.PI / 180;
    const dp = (la2 - la1) * Math.PI / 180, dl = (lo2 - lo1) * Math.PI / 180;
    const x = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(x));
  }

  const MERCHANTS = {
    groceries: ["BigBasket", "DMart", "Reliance Fresh", "Local Kirana Store", "Blinkit"],
    dining: ["Swiggy", "Zomato", "Cafe Coffee Day", "Domino's", "Local Restaurant"],
    transport: ["Uber", "Ola", "IRCTC", "Metro Card", "HP Petrol Pump"],
    shopping: ["Amazon.in", "Flipkart", "Myntra", "Local Market", "Decathlon"],
    utilities: ["Electricity Bill", "Water Bill", "Jio Recharge", "Broadband Bill", "Insurance Premium"],
    entertainment: ["Netflix", "Spotify", "BookMyShow", "Steam Games", "PVR Cinemas"],
    travel: ["MakeMyTrip", "IndiGo Airlines", "Hotel Booking", "Airbnb"],
    healthcare: ["Apollo Pharmacy", "Local Clinic", "Practo", "MedPlus"],
    electronics: ["Croma", "Vijay Sales", "Apple Store", "Reliance Digital"],
    cash: ["ATM Withdrawal"],
  };
  const CAT_MULT = { groceries: 1, dining: 0.8, transport: 0.5, shopping: 1.8, utilities: 1.2, entertainment: 0.4, travel: 3.5, healthcare: 1, electronics: 3, cash: 1.5 };
  const DEVICES = ["iPhone 15", "Samsung Galaxy S24", "OnePlus 12", "MacBook Pro", "Windows Laptop", "iPhone 13", "Redmi Note 13", "iPad Air"];
  const NAMES = ["Aarav Sharma", "Priya Patel", "Rohan Kulkarni", "Ananya Iyer", "Vikram Mehta", "Sneha Reddy", "Arjun Nair", "Kavya Gupta", "Rahul Verma", "Divya Rao", "Karan Joshi", "Meera Singh", "Nikhil Pawar", "Ishita Das", "Sanjay More", "Neha Khan", "Amit Trivedi", "Pooja Bansal", "Varun Kapoor", "Shreya Shah"];

  const rnd = (a, b) => a + Math.random() * (b - a);
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  function randn() { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const lognormal = (median, sigma) => median * Math.exp(randn() * sigma);
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

  /* ------------------------------------------------------------- users */
  function makeUsers() {
    return NAMES.map((name, i) => {
      const home = INDIAN[i % INDIAN.length];
      const cats = Object.keys(MERCHANTS).filter(() => Math.random() < 0.62);
      const userCats = cats.length >= 3 ? cats : ["groceries", "shopping", "utilities", "dining"];
      const merchants = {};
      userCats.forEach((c) => { merchants[c] = MERCHANTS[c].slice(0, 2); });
      const devices = [DEVICES[i % DEVICES.length], DEVICES[(i + 3) % DEVICES.length]];
      const nightOwl = Math.random() < 0.1;
      return {
        user_id: "U" + String(i + 1).padStart(3, "0"),
        user_name: name,
        home_city: home,
        home_country: CITIES[home][0],
        median: Math.round(rnd(500, 4200)),
        devices,
        cats: userCats,
        merchants,
        activeStart: nightOwl ? 20 : pick([6, 7, 8]),
        activeEnd: nightOwl ? 2 : pick([22, 23]),
        seenDevices: new Set(devices),
        seenCities: new Set([home]),
        seenMerchants: new Set(Object.values(merchants).flat()),
        seenCats: new Set(userCats),
        hourCounts: new Array(24).fill(0),
        txnCount: 120 + Math.floor(rnd(0, 160)),
        recent: [], // {ts:number(ms), amount, city}
      };
    });
  }
  const users = makeUsers();
  const byId = new Map(users.map((u) => [u.user_id, u]));
  users.forEach((u) => {
    for (let h = 0; h < 24; h++) {
      const inWin = u.activeStart <= u.activeEnd ? (h >= u.activeStart && h <= u.activeEnd) : (h >= u.activeStart || h <= u.activeEnd);
      u.hourCounts[h] = Math.round(u.txnCount * (inWin ? rnd(0.03, 0.075) : rnd(0.001, 0.012)));
    }
  });

  function isActiveHour(u, hour) {
    if (u.activeStart <= u.activeEnd) return hour >= u.activeStart && hour <= u.activeEnd;
    return hour >= u.activeStart || hour <= u.activeEnd;
  }

  /* ------------------------------------------------------------ scoring */
  function scoreTxn(txn, u) {
    const now = txn.timestamp.getTime();
    const median = Math.max(1, u.median);
    const ratio = txn.amount / median;
    const amtZ = clamp(Math.log(Math.max(1, txn.amount / median)) / 0.7, -3, 12);
    const newDevice = !u.seenDevices.has(txn.device);
    const newMerchant = !u.seenMerchants.has(txn.merchant);
    const newCategory = !u.seenCats.has(txn.category);
    const newLocation = !u.seenCities.has(txn.city);
    const distHome = distKm(txn.city, u.home_city);
    const foreign = CITIES[txn.city][0] !== u.home_country;
    const hour = txn.timestamp.getHours();
    const offHours = !isActiveHour(u, hour);
    const past = u.recent.filter((r) => r.ts <= now);
    const vel1h = past.filter((r) => r.ts >= now - 3600e3).length;
    const vel24h = past.filter((r) => r.ts >= now - 86400e3).length;
    const sum1h = past.filter((r) => r.ts >= now - 3600e3).reduce((s, r) => s + r.amount, 0);
    const last = past.length ? past[past.length - 1] : null;
    const minutesSince = last ? Math.max(0, (now - last.ts) / 60000) : 1440;
    const distPrev = last ? distKm(txn.city, last.city) : 0;
    const speed = distPrev > 0 ? distPrev / Math.max(minutesSince / 60, 1 / 60) : 0;
    const impossible = speed > 900 && distPrev > 50;

    let s = 5;
    const factors = [];
    const add = (pts, feature) => { s += pts; factors.push({ feature, value: +(pts / 10).toFixed(2) }); };
    if (ratio > 1) {
      let p = Math.min(48, 17 * Math.log(ratio) + 6);
      if (ratio > 8) p += 10;
      add(p, "log_amount_ratio");
    }
    if (newDevice) add(17, "is_new_device");
    if (foreign) add(16, "is_foreign"); else if (newLocation) add(7, "is_new_location");
    if (offHours) add(9, "is_off_hours");
    if (newMerchant) add(5, "is_new_merchant");
    if (newCategory) add(7, "is_new_category");
    if (vel1h >= 6) add(24, "log_velocity_1h"); else if (vel1h >= 3) add(12, "log_velocity_1h"); else if (vel1h >= 2) add(5, "log_velocity_1h");
    if (impossible) add(30, "is_impossible_travel");
    if (txn.amount < 20 && vel24h >= 4) add(18, "log_amount_ratio");
    if (foreign && newDevice) add(6, "hour_sin");
    if (txn.channel === "online") factors.push({ feature: "is_online", value: 0.2 });
    const score = Math.round(clamp(s, 0, 100));
    const classification = score >= 70 ? "Fraudulent" : score >= 40 ? "Suspicious" : "Legitimate";

    const reasons = [];
    const R = (w, t) => reasons.push({ weight: w, text: t });
    if (impossible) R(0.95, "Impossible travel: " + (last ? last.city : "?") + " → " + txn.city + " (" + Math.round(distPrev).toLocaleString("en-IN") + " km) in " + Math.round(minutesSince) + " min");
    if (ratio >= 3) R(0.85, "Amount ₹" + Math.round(txn.amount).toLocaleString("en-IN") + " is " + ratio.toFixed(1) + "× this user's typical ₹" + Math.round(median).toLocaleString("en-IN"));
    else if (ratio >= 2) R(0.5, "Amount ₹" + Math.round(txn.amount).toLocaleString("en-IN") + " is " + ratio.toFixed(1) + "× the user's typical spend");
    if (vel1h >= 5) R(0.8, "Velocity burst: " + vel1h + " other transactions in the last hour");
    else if (vel1h >= 3) R(0.45, vel1h + " transactions in the last hour (unusually frequent)");
    if (newDevice) R(0.6, "New device: " + txn.device + " never used by this user");
    if (foreign) R(0.6, "Foreign transaction in " + txn.city + " (" + Math.round(distHome).toLocaleString("en-IN") + " km from home)");
    else if (newLocation) R(0.4, "First transaction in " + txn.city);
    if (offHours) R(0.4, "Occurs at " + String(hour).padStart(2, "0") + ":00, outside the user's usual active hours");
    if (newMerchant && newCategory) R(0.35, "New merchant category (" + txn.category + ") for this user");
    else if (newMerchant) R(0.2, "First transaction at " + txn.merchant);
    if (txn.amount < 20 && vel24h >= 4) R(0.55, "Micro-amount probing pattern (possible card testing)");
    reasons.sort((a, b) => b.weight - a.weight);
    factors.sort((a, b) => b.value - a.value);

    const pSup = 1 / (1 + Math.exp(-(score - 55) / 12));
    const anomaly = clamp((s - 5) / 95, 0, 1);
    return {
      ...txn,
      timestamp: txn.timestamp,
      risk_score: score,
      classification,
      supervised_probability: +pSup.toFixed(4),
      lr_probability: +clamp(pSup * rnd(0.92, 1.05), 0, 1).toFixed(4),
      nb_probability: +clamp(pSup * rnd(0.9, 1.08), 0, 1).toFixed(4),
      anomaly_score: +anomaly.toFixed(4),
      reasons,
      top_factors: factors.slice(0, 5),
      context: {
        amount: txn.amount, user_median: median, amount_ratio: +ratio.toFixed(3),
        amount_z: +amtZ.toFixed(3), is_new_device: newDevice, is_new_merchant: newMerchant,
        is_new_category: newCategory, is_new_location: newLocation,
        dist_from_home_km: Math.round(distHome), is_foreign: foreign,
        is_off_hours: offHours, velocity_1h: vel1h, velocity_24h: vel24h,
        amount_sum_1h: Math.round(sum1h), minutes_since_last: +minutesSince.toFixed(1),
        travel_speed_kmh: Math.round(speed), dist_from_prev_km: Math.round(distPrev),
        is_impossible_travel: impossible, prev_city: last ? last.city : null, hour,
      },
    };
  }

  function observe(u, txn, trusted) {
    u.recent.push({ ts: txn.timestamp.getTime(), amount: txn.amount, city: txn.city });
    u.recent = u.recent.filter((r) => r.ts >= txn.timestamp.getTime() - 48 * 3600e3);
    if (trusted) {
      u.seenDevices.add(txn.device); u.seenCities.add(txn.city);
      u.seenMerchants.add(txn.merchant); u.seenCats.add(txn.category);
      u.hourCounts[txn.timestamp.getHours()]++;
      u.txnCount++;
      u.median = Math.max(50, u.median * 0.995 + txn.amount * 0.005);
    }
  }

  /* ---------------------------------------------------------- generator */
  function legitTxn(u, ts) {
    const cat = pick(u.cats);
    const city = Math.random() < 0.9 ? u.home_city : pick(INDIAN.filter((c) => c !== u.home_city));
    return {
      user_id: u.user_id, user_name: u.user_name, timestamp: ts,
      amount: Math.round(clamp(lognormal(u.median * (CAT_MULT[cat] || 1), 0.55), 10, 250000) * 100) / 100,
      category: cat, merchant: pick(u.merchants[cat] || MERCHANTS[cat]),
      city, country: CITIES[city][0], device: pick(u.devices),
      channel: cat === "cash" ? "atm" : pick(["pos", "online", "online"]),
      label: 0, scenario: null,
    };
  }
  function fraudTxn(u, ts, scenario) {
    const unseen = DEVICES.find((d) => !u.devices.includes(d)) || DEVICES[0];
    const foreignCity = pick(FOREIGN);
    let t = {
      user_id: u.user_id, user_name: u.user_name, timestamp: ts,
      amount: 0, category: "shopping", merchant: "Amazon.in",
      city: u.home_city, country: u.home_country, device: pick(u.devices),
      channel: "online", label: 1, scenario,
    };
    if (scenario === "account_takeover") {
      t.category = pick(["shopping", "electronics", "travel"]);
      t.merchant = pick(MERCHANTS[t.category]);
      t.amount = Math.round(u.median * rnd(3, 8) * (CAT_MULT[t.category] || 1));
      t.city = foreignCity; t.country = CITIES[foreignCity][0]; t.device = unseen;
    } else if (scenario === "card_testing") {
      t.category = pick(["entertainment", "utilities", "shopping"]);
      t.merchant = pick(MERCHANTS[t.category]);
      t.amount = Math.round(rnd(1, 15) * 100) / 100;
    } else if (scenario === "large_purchase") {
      t.category = pick(["electronics", "travel", "shopping"]);
      t.merchant = pick(MERCHANTS[t.category]);
      t.amount = Math.round(u.median * rnd(8, 20) * (CAT_MULT[t.category] || 1));
      t.channel = pick(["online", "pos"]);
    } else if (scenario === "impossible_travel") {
      t.category = pick(["shopping", "dining"]);
      t.merchant = pick(MERCHANTS[t.category]);
      t.amount = Math.round(u.median * rnd(1.5, 4));
      t.city = foreignCity; t.country = CITIES[foreignCity][0]; t.device = unseen;
    } else { // velocity_drain
      t.category = pick(Object.keys(MERCHANTS));
      t.merchant = pick(MERCHANTS[t.category]);
      t.amount = Math.round(u.median * rnd(0.8, 2.5) * (CAT_MULT[t.category] || 1));
      if (Math.random() < 0.4) t.device = unseen;
    }
    t.country = CITIES[t.city][0];
    return t;
  }
  const SCENARIOS = ["account_takeover", "card_testing", "large_purchase", "impossible_travel", "velocity_drain"];

  /* -------------------------------------------------------------- store */
  const store = {
    txns: [], alerts: [], seq: 0, alertSeq: 0,
    paused: false, forceFraud: false,
    simNow: Date.now(),
    burst: 0, burstUser: null, burstScenario: null,
  };

  function commit(scored, makeAlert) {
    store.seq++;
    scored.seq = store.seq;
    store.txns.push(scored);
    if (store.txns.length > 1200) store.txns.splice(0, 200);
    if (makeAlert && scored.risk_score >= 70) {
      store.alertSeq++;
      store.alerts.unshift({
        id: store.alertSeq, seq: scored.seq,
        timestamp: scored.timestamp.toISOString(),
        user_id: scored.user_id, user_name: scored.user_name,
        risk_score: scored.risk_score, classification: scored.classification,
        amount: scored.amount, merchant: scored.merchant, city: scored.city,
        scenario: scored.scenario, reasons: scored.reasons.slice(0, 3),
        status: "open",
      });
    }
    return scored;
  }
  function processTxn(txn, makeAlert) {
    const u = byId.get(txn.user_id);
    const scored = scoreTxn(txn, u);
    observe(u, txn, scored.classification === "Legitimate");
    return commit(scored, makeAlert);
  }
  function publicTxn(r) {
    return { ...r, timestamp: r.timestamp instanceof Date ? r.timestamp.toISOString() : r.timestamp };
  }

  // Seed 24h of history so trends/donut are alive on first load.
  (function seed() {
    const items = [];
    const start = store.simNow - 24 * 3600e3;
    users.forEach((u) => {
      let t = start + rnd(0, 3600e3);
      const n = 26;
      for (let i = 0; i < n; i++) {
        t += rnd(20, 130) * 60000;
        items.push(legitTxn(u, new Date(t)));
        if (Math.random() < 0.055) {
          const scen = pick(SCENARIOS);
          const burst = (scen === "card_testing" || scen === "velocity_drain") ? 1 + Math.floor(rnd(0, 3)) : 1;
          let ft = t + rnd(5, 40) * 60000;
          for (let b = 0; b < burst; b++) { items.push(fraudTxn(u, new Date(ft), scen)); ft += rnd(2, 20) * 60000; }
        }
      }
    });
    items.sort((a, b) => a.timestamp - b.timestamp);
    items.forEach((txn) => processTxn(txn, false));
    // Alerts for the 25 most recent blocked.
    store.txns.filter((r) => r.risk_score >= 70).slice(-25).forEach((r) => {
      store.alertSeq++;
      store.alerts.unshift({
        id: store.alertSeq, seq: r.seq, timestamp: r.timestamp.toISOString(),
        user_id: r.user_id, user_name: r.user_name, risk_score: r.risk_score,
        classification: r.classification, amount: r.amount, merchant: r.merchant,
        city: r.city, scenario: r.scenario, reasons: r.reasons.slice(0, 3), status: "open",
      });
    });
    store.alerts.reverse();
  })();

  function nextLive(forceFraud) {
    if (store.burst > 0 && store.burstUser) {
      store.burst--;
      store.simNow += rnd(1, 4) * 60000;
      return fraudTxn(store.burstUser, new Date(store.simNow), store.burstScenario);
    }
    const u = pick(users);
    store.simNow += rnd(2, 24) * 60000;
    const ts = new Date(store.simNow);
    if (Math.random() < 0.9) { // bias into active window like the Python sim
      let h = u.activeStart;
      const span = u.activeStart <= u.activeEnd ? (u.activeEnd - u.activeStart) : (u.activeEnd + 24 - u.activeStart);
      h = (u.activeStart + Math.floor(rnd(0, span + 1))) % 24;
      ts.setHours(h, Math.floor(rnd(0, 60)), 0, 0);
    }
    if (forceFraud || Math.random() < 0.1) {
      const scen = pick(SCENARIOS);
      if ((scen === "card_testing" || scen === "velocity_drain") && Math.random() < 0.6) {
        store.burst = Math.floor(rnd(2, 5)); store.burstUser = u; store.burstScenario = scen;
      }
      const f = fraudTxn(u, ts, scen);
      if (scen === "account_takeover") { f.timestamp.setHours(3, 15, 0, 0); }
      return f;
    }
    return legitTxn(u, ts);
  }

  /* ------------------------------------------------------------ summary */
  function summary() {
    const now = store.simNow;
    const buckets = [];
    for (let h = 0; h < 24; h++) {
      const start = now - 24 * 3600e3 + h * 3600e3, end = start + 3600e3;
      const inB = store.txns.filter((r) => { const t = r.timestamp.getTime(); return t >= start && t < end; });
      buckets.push({
        hour_start: new Date(start).toISOString(),
        label: new Date(start).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }),
        total: inB.length,
        legitimate: inB.filter((r) => r.classification === "Legitimate").length,
        suspicious: inB.filter((r) => r.classification === "Suspicious").length,
        fraudulent: inB.filter((r) => r.classification === "Fraudulent").length,
        avg_risk: inB.length ? +(inB.reduce((s, r) => s + r.risk_score, 0) / inB.length).toFixed(1) : 0,
        amount_blocked: Math.round(inB.filter((r) => r.classification === "Fraudulent").reduce((s, r) => s + r.amount, 0) * 100) / 100,
      });
    }
    const dist = { Legitimate: 0, Suspicious: 0, Fraudulent: 0 };
    store.txns.forEach((r) => dist[r.classification]++);
    const scen = {};
    store.txns.forEach((r) => {
      if (r.label === 1 && r.scenario) {
        const s = scen[r.scenario] || (scen[r.scenario] = { total: 0, blocked: 0 });
        s.total++; if (r.classification === "Fraudulent") s.blocked++;
      }
    });
    const reasonsAgg = {};
    store.txns.forEach((r) => {
      if (r.classification !== "Legitimate") r.reasons.forEach((x) => {
        const k = x.text.split(":")[0].split(" is ")[0];
        reasonsAgg[k] = (reasonsAgg[k] || 0) + 1;
      });
    });
    const perUser = {};
    store.txns.forEach((r) => {
      const u = perUser[r.user_id] || (perUser[r.user_id] = { user_id: r.user_id, user_name: r.user_name, count: 0, fraud: 0, max_risk: 0, amount_blocked: 0 });
      u.count++; u.max_risk = Math.max(u.max_risk, r.risk_score);
      if (r.classification === "Fraudulent") { u.fraud++; u.amount_blocked += r.amount; }
    });
    return {
      now: new Date(store.simNow).toISOString(),
      paused: store.paused,
      total_monitored: store.txns.length,
      fraud_blocked: dist.Fraudulent, suspicious_review: dist.Suspicious,
      legitimate: dist.Legitimate,
      open_alerts: store.alerts.filter((a) => a.status === "open").length,
      total_alerts: store.alerts.length,
      amount_blocked: Math.round(store.txns.filter((r) => r.classification === "Fraudulent").reduce((s, r) => s + r.amount, 0) * 100) / 100,
      avg_risk: store.txns.length ? +(store.txns.reduce((s, r) => s + r.risk_score, 0) / store.txns.length).toFixed(1) : 0,
      distribution: dist, trends: buckets, scenario_detection: scen,
      top_reasons: Object.entries(reasonsAgg).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([reason, count]) => ({ reason, count })),
      riskiest_users: Object.values(perUser).sort((a, b) => b.max_risk - a.max_risk).slice(0, 6),
      latest_seq: store.seq,
    };
  }

  function profileSummary(u) {
    const catCounts = {};
    store.txns.forEach((r) => { if (r.user_id === u.user_id && r.classification === "Legitimate") catCounts[r.category] = (catCounts[r.category] || 0) + 1; });
    return {
      user_id: u.user_id, user_name: u.user_name, home_city: u.home_city, home_country: u.home_country,
      txn_count: u.txnCount, typical_amount_median: Math.round(u.median_typical || u.median),
      typical_amount_mean: Math.round(u.median * 1.15), typical_amount_std: Math.round(u.median * 0.6),
      devices: [...u.seenDevices], cities: [...u.seenCities],
      merchants: [...u.seenMerchants], categories_seen: [...u.seenCats],
      hour_counts: u.hourCounts,
      top_categories: Object.entries(catCounts).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([category, count]) => ({ category, count })),
    };
  }
  users.forEach((u) => { u.median_typical = u.median; });

  /* ------------------------------------------------- real Python metrics */
  const REAL_METRICS = {
    ai: { tp: 176, fp: 18, fn: 41, tn: 3309, precision: 0.9072, recall: 0.8111, f1: 0.8564, false_positive_rate: 0.0054, accuracy: 0.9834, auc: 0.9861, recall_with_suspicious: 0.9677, suspicious_legit_review: 92 },
    rule_based: { tp: 126, fp: 395, fn: 91, tn: 2932, precision: 0.2418, recall: 0.5806, f1: 0.3415, false_positive_rate: 0.1187, accuracy: 0.8629, auc: null },
    scenario_stats: {
      account_takeover: { total: 30, caught_fraud: 30, caught_any: 30 },
      card_testing: { total: 55, caught_fraud: 35, caught_any: 55 },
      impossible_travel: { total: 30, caught_fraud: 30, caught_any: 30 },
      large_purchase: { total: 27, caught_fraud: 27, caught_any: 27 },
      velocity_drain: { total: 75, caught_fraud: 54, caught_any: 68 },
    },
    training: { ledger_transactions: 12831, train_transactions: 8347, train_fraud: 514, train_fraud_rate: 0.0616, test_transactions: 3544, test_fraud: 217, users: 48, history_days: 61, features: 21, ensemble_weight_lr: 0.6, training_seconds: 1.1 },
    thresholds: { suspicious: 40, fraudulent: 70 },
  };

  /* ------------------------------------------------------------ routing */
  function handle(method, urlStr, bodyStr) {
    const url = new URL(urlStr, "http://pages.local");
    const p = url.pathname;
    const q = url.searchParams;
    const json = (obj, status = 200) => ({ status, obj });

    if (p.endsWith("/health")) return json({ status: "ok", service: "fraudshield-ai (pages demo)" });
    if (p.endsWith("/api/summary")) return json(summary());
    if (p.endsWith("/api/metrics")) return json(REAL_METRICS);
    if (p.endsWith("/api/catalog")) return json({
      cities: Object.keys(CITIES), devices: DEVICES,
      categories: Object.keys(MERCHANTS).sort(), merchants_by_category: MERCHANTS,
      users: users.map((u) => ({ user_id: u.user_id, user_name: u.user_name, home_city: u.home_city })),
    });
    if (p.includes("/api/alerts/") && p.endsWith("/acknowledge")) {
      const id = Number(p.split("/alerts/")[1].split("/")[0]);
      const a = store.alerts.find((x) => x.id === id);
      if (!a) return json({ error: "alert not found" }, 404);
      a.status = "acknowledged";
      return json({ alert: a });
    }
    if (p.endsWith("/api/alerts")) {
      const st = q.get("status");
      return json({ alerts: store.alerts.filter((a) => !st || a.status === st) });
    }
    if (p.endsWith("/api/transactions")) {
      const limit = parseInt(q.get("limit") || "100", 10);
      if (q.get("since") !== null) {
        const since = parseInt(q.get("since") || "0", 10);
        return json({ transactions: store.txns.filter((r) => r.seq > since).slice(-limit).map(publicTxn), latest_seq: store.seq });
      }
      const cls = q.get("classification"), query = (q.get("q") || "").toLowerCase();
      const minRisk = parseInt(q.get("min_risk") || "0", 10);
      const out = [];
      for (let i = store.txns.length - 1; i >= 0 && out.length < limit; i--) {
        const r = store.txns[i];
        if (cls && r.classification !== cls) continue;
        if (r.risk_score < minRisk) continue;
        if (query && ![r.user_name, r.merchant, r.city, r.user_id, r.category].join(" ").toLowerCase().includes(query)) continue;
        out.push(publicTxn(r));
      }
      return json({ transactions: out, latest_seq: store.seq });
    }
    if (p.endsWith("/api/simulate/inject")) { store.forceFraud = true; return json({ ok: true }); }
    if (p.endsWith("/api/simulate/pause")) { store.paused = true; return json({ ok: true, paused: true }); }
    if (p.endsWith("/api/simulate/resume")) { store.paused = false; return json({ ok: true, paused: false }); }
    if (p.endsWith("/api/score") && method === "POST") {
      let body = {};
      try { body = JSON.parse(bodyStr || "{}"); } catch (e) { /* ignore */ }
      const u = byId.get(body.user_id);
      if (!u) return json({ error: "unknown user_id" }, 400);
      const city = body.city && CITIES[body.city] ? body.city : u.home_city;
      const ts = body.timestamp ? new Date(body.timestamp) : new Date(store.simNow);
      const txn = {
        user_id: u.user_id, user_name: u.user_name, timestamp: isNaN(ts) ? new Date() : ts,
        amount: parseFloat(body.amount || 0), category: body.category || "shopping",
        merchant: body.merchant || "Unknown Merchant", city, country: CITIES[city][0],
        device: body.device || u.devices[0], channel: body.channel || "online",
        label: null, scenario: null,
      };
      return json(publicTxn(scoreTxn(txn, u)));
    }
    const userMatch = p.match(/\/api\/users\/([A-Za-z0-9]+)$/);
    if (userMatch) {
      const u = byId.get(userMatch[1]);
      return u ? json(profileSummary(u)) : json({ error: "user not found" }, 404);
    }
    if (p.endsWith("/api/users")) return json({ users: users.map(profileSummary) });
    return json({ error: "not found (pages demo)" }, 404);
  }

  /* ------------------------------------------------------- fetch shim */
  const realFetch = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = function (input, init) {
    const urlStr = typeof input === "string" ? input : (input && input.url) || "";
    if (urlStr.includes("/api/")) {
      const method = ((init && init.method) || "GET").toUpperCase();
      const bodyStr = init && init.body ? String(init.body) : "";
      let res;
      try { res = handle(method, urlStr, bodyStr); }
      catch (e) { res = { status: 500, obj: { error: String(e) } }; }
      return Promise.resolve(new Response(JSON.stringify(res.obj), {
        status: res.status, headers: { "Content-Type": "application/json" },
      }));
    }
    return realFetch ? realFetch(input, init) : Promise.reject(new Error("fetch unavailable"));
  };

  /* --------------------------------------------------- EventSource shim */
  let activeES = null;
  window.EventSource = class MockEventSource {
    constructor(url) {
      this.url = url; this.onmessage = null; this.onerror = null;
      activeES = this;
      setTimeout(() => {
        if (this.onmessage) this.onmessage({ data: JSON.stringify({ type: "snapshot", transactions: store.txns.slice(-30).map(publicTxn) }) });
      }, 60);
    }
    close() { if (activeES === this) activeES = null; }
    addEventListener() {}
    removeEventListener() {}
  };

  setInterval(() => {
    if (!activeES || store.paused) return;
    const force = store.forceFraud; store.forceFraud = false;
    const scored = processTxn(nextLive(force), true);
    if (activeES.onmessage) activeES.onmessage({ data: JSON.stringify({ type: "transaction", transaction: publicTxn(scored) }) });
  }, 1600);

  // Exposed for the node smoke-test; harmless in browser.
  window.__fraudDemo = { handle, summary, users, byId, store };
})();
