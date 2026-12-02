/* Crédit Scoring — scripts d'interface (aucune dépendance externe). */
(function () {
  "use strict";

  var SVGNS = "http://www.w3.org/2000/svg";
  var fmt = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
  var fmt2 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  function el(name, attrs, parent) {
    var node = document.createElementNS(SVGNS, name);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(node);
    return node;
  }

  function readJSON(id) {
    var node = document.getElementById(id);
    return node ? JSON.parse(node.textContent) : null;
  }

  /* ---------- Largeurs pilotées par data-attributes (compatibles CSP) ---------- */
  document.querySelectorAll("[data-w]").forEach(function (node) {
    node.style.width = Math.max(0, Math.min(100, parseFloat(node.dataset.w) || 0)) + "%";
  });

  /* ---------- Connexion de démonstration en un clic ---------- */
  document.querySelectorAll("[data-demo-user]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var form = btn.closest("form");
      form.querySelector("#id_username").value = btn.dataset.demoUser;
      form.querySelector("#id_password").value = btn.dataset.demoPassword;
      form.submit();
    });
  });

  document.querySelectorAll("select[data-autosubmit]").forEach(function (node) {
    node.addEventListener("change", function () { node.form.submit(); });
  });

  /* ---------- Infobulle ---------- */
  var tip = null;
  function showTip(evt, text) {
    if (!tip) { tip = document.createElement("div"); tip.className = "chart-tip"; document.body.appendChild(tip); }
    tip.textContent = text;
    tip.style.left = evt.clientX + "px";
    tip.style.top = evt.clientY + "px";
    tip.hidden = false;
  }
  function hideTip() { if (tip) tip.hidden = true; }

  /* ---------- Histogramme / barres groupées ---------- */
  function barChart(container, rows, opts) {
    var W = 640, H = opts.height || 200, padL = 34, padB = 24, padT = 8;
    var keys = opts.keys;
    var max = 1;
    rows.forEach(function (r) { keys.forEach(function (k) { max = Math.max(max, r[k.key]); }); });
    var niceMax = Math.ceil(max / 4) * 4 || 4;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label || "Graphique" });
    for (var i = 0; i <= 4; i++) {
      var y = padT + (H - padT - padB) * (1 - i / 4);
      el("line", { x1: padL, x2: W, y1: y, y2: y, class: "grid-line" }, svg);
      var t = el("text", { x: padL - 8, y: y + 4, "text-anchor": "end" }, svg);
      t.textContent = fmt.format(niceMax * i / 4);
    }
    var slot = (W - padL) / rows.length;
    var bw = Math.min(26, slot * 0.7 / keys.length);
    var every = Math.ceil(rows.length / 10);
    rows.forEach(function (r, idx) {
      var x0 = padL + slot * idx + (slot - bw * keys.length) / 2;
      keys.forEach(function (k, j) {
        var h = (H - padT - padB) * (r[k.key] / niceMax);
        var rect = el("rect", {
          x: x0 + j * bw, y: H - padB - h, width: Math.max(bw - 2, 1), height: Math.max(h, 0),
          rx: 2, class: "bar" + (k.alt ? " alt" : "")
        }, svg);
        rect.addEventListener("mousemove", function (e) { showTip(e, r.label + " · " + k.name + " : " + fmt.format(r[k.key])); });
        rect.addEventListener("mouseleave", hideTip);
      });
      if (idx % every === 0) {
        var lbl = el("text", { x: padL + slot * idx + slot / 2, y: H - 6, "text-anchor": "middle" }, svg);
        lbl.textContent = r.label;
      }
    });
    container.appendChild(svg);
  }

  /* ---------- Anneau ---------- */
  function donut(container, rows) {
    var total = rows.reduce(function (s, r) { return s + r.value; }, 0);
    var svg = el("svg", { viewBox: "0 0 120 120", role: "img", "aria-label": "Répartition des recommandations" });
    var colors = { ok: "#1d7a4d", warn: "#d9a23a", bad: "#b42318" };
    var R = 48, C = 2 * Math.PI * R, offset = 0;
    el("circle", { cx: 60, cy: 60, r: R, fill: "none", stroke: "#eef1f5", "stroke-width": 16 }, svg);
    rows.forEach(function (r) {
      if (!total || !r.value) return;
      var len = C * r.value / total;
      var arc = el("circle", {
        cx: 60, cy: 60, r: R, fill: "none", stroke: colors[r.tone], "stroke-width": 16,
        "stroke-dasharray": len + " " + (C - len), "stroke-dashoffset": -offset,
        transform: "rotate(-90 60 60)"
      }, svg);
      arc.addEventListener("mousemove", function (e) { showTip(e, r.label + " : " + r.value); });
      arc.addEventListener("mouseleave", hideTip);
      offset += len;
    });
    var t = el("text", { x: 60, y: 60, "text-anchor": "middle", "font-size": 20, "font-weight": 700, fill: "#0f1b2a" }, svg);
    t.textContent = fmt.format(total);
    var s = el("text", { x: 60, y: 76, "text-anchor": "middle", "font-size": 9 }, svg);
    s.textContent = "dossiers";
    container.appendChild(svg);
  }

  document.querySelectorAll("[data-chart]").forEach(function (node) {
    var data = readJSON(node.dataset.source);
    if (!data) return;
    var kind = node.dataset.chart;
    if (kind === "volume") {
      barChart(node, data, { label: "Volume quotidien", keys: [
        { key: "n", name: "Demandes", alt: true }, { key: "approved", name: "Accords" }
      ] });
    } else if (kind === "ratings") {
      barChart(node, data, { label: "Répartition par note", height: 170, keys: [{ key: "value", name: "Dossiers" }] });
    } else if (kind === "donut") {
      donut(node, data);
    }
  });

  /* ---------- Simulation en direct (formulaire de demande) ---------- */
  var form = document.getElementById("application-form");
  if (form) {
    var policy = readJSON("policy-data") || {};
    var $ = function (name) { return form.querySelector("[name=" + name + "]"); };
    var out = function (id) { return document.getElementById(id); };

    var update = function () {
      var amount = parseFloat($("amount").value) || 0;
      var months = parseInt($("duration_months").value, 10) || 0;
      var rate = parseFloat(($("interest_rate").value || "").replace(",", ".")) || 0;
      var income = parseFloat($("annual_income").value) || 0;
      var charges = parseFloat($("monthly_charges").value) || 0;
      var age = parseInt($("age").value, 10) || 0;
      if (!amount || !months) { out("sim-payment").textContent = "—"; return; }
      var r = rate / 1200;
      var pay = r ? amount * r * Math.pow(1 + r, months) / (Math.pow(1 + r, months) - 1) : amount / months;
      var monthlyIncome = income / 12;
      var dti = monthlyIncome ? (charges + pay) / monthlyIncome * 100 : null;
      var rav = monthlyIncome - charges - pay;
      var cost = pay * months - amount;

      out("sim-payment").textContent = fmt2.format(pay) + " €";
      out("sim-cost").textContent = fmt.format(cost) + " €";
      out("sim-total").textContent = fmt.format(pay * months) + " €";
      out("sim-dti").textContent = dti === null ? "—" : fmt2.format(dti) + " %";
      out("sim-rav").textContent = income ? fmt.format(rav) + " €" : "—";
      out("sim-age").textContent = age ? Math.round(age + months / 12) + " ans" : "—";

      var pin = out("sim-pin");
      if (pin && dti !== null) pin.style.left = Math.min(dti / 50 * 100, 100) + "%";

      var flags = [];
      if (dti !== null && dti > policy.max_dti_review) flags.push(["warn", "Taux d'effort > " + policy.max_dti_review + " % : examen requis"]);
      if (income && rav < policy.min_remaining_income) flags.push(["warn", "Reste à vivre < " + fmt.format(policy.min_remaining_income) + " €"]);
      if (age && age + months / 12 > policy.max_age_at_maturity) flags.push(["warn", "Âge en fin de prêt > " + policy.max_age_at_maturity + " ans"]);
      if (amount > policy.analyst_delegation_limit) flags.push(["info", "Hors délégation analyste : validation 4 yeux"]);
      var box = out("sim-flags");
      box.innerHTML = "";
      if (!flags.length) {
        var ok = document.createElement("div");
        ok.className = "alert success";
        ok.textContent = "Aucune règle de politique déclenchée à ce stade.";
        box.appendChild(ok);
      }
      flags.forEach(function (f) {
        var d = document.createElement("div");
        d.className = "alert " + (f[0] === "warn" ? "warning" : "info");
        d.textContent = f[1];
        box.appendChild(d);
      });
    };
    form.addEventListener("input", update);
    form.addEventListener("change", update);
    update();
    form.addEventListener("submit", function () {
      var btn = form.querySelector("button[type=submit]");
      if (btn) { btn.disabled = true; btn.textContent = "Scoring en cours…"; }
    });
  }

  /* ---------- Confirmation des décisions ---------- */
  document.querySelectorAll("form[data-confirm]").forEach(function (f) {
    f.addEventListener("submit", function (e) {
      var choice = f.querySelector("input[name=decision]:checked");
      var label = choice ? (choice.value === "APPROVED" ? "ACCORDER" : "REFUSER") : "";
      if (!window.confirm(f.dataset.confirm.replace("%s", label))) e.preventDefault();
    });
  });

  /* ---------- Avertissement d'expiration de session ---------- */
  var body = document.body;
  var ttl = parseInt(body.dataset.sessionTtl || "0", 10);
  if (ttl > 120) {
    window.setTimeout(function () {
      var bar = document.getElementById("session-warning");
      if (bar) bar.hidden = false;
    }, (ttl - 120) * 1000);
  }
})();
