const state = {
  dashboard: null,
  selectedFeature: "contract",
  errorFilter: "all",
  contractFilter: "all",
};

const PRESETS = {
  high: {
    age: 60,
    income: 45390,
    tenure_years: 2,
    monthly_spend: 84.28,
    support_calls: 2,
    gender: "Female",
    plan: "Basic",
    contract: "Month-to-month",
  },
  fp: {
    age: 41,
    income: 63371,
    tenure_years: 6,
    monthly_spend: 80.28,
    support_calls: 4,
    gender: "Female",
    plan: "Basic",
    contract: "Month-to-month",
  },
  fn: {
    age: 54,
    income: 61598,
    tenure_years: 8,
    monthly_spend: 41.1,
    support_calls: 2,
    gender: "Male",
    plan: "Premium",
    contract: "One year",
  },
  low: {
    age: 36,
    income: 78000,
    tenure_years: 9,
    monthly_spend: 35.0,
    support_calls: 0,
    gender: "Male",
    plan: "Standard",
    contract: "Two year",
  },
};

const fmtPct = (v) => `${(v * 100).toFixed(2)}%`;
const fmtNum = (v, d = 4) => Number(v).toFixed(d);

async function checkHealth() {
  const dot = document.getElementById("apiStatusDot");
  const text = document.getElementById("apiStatusText");
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    dot.className = "status-dot online";
    text.textContent = `Online · ${data.model_type}`;
  } catch (err) {
    dot.className = "status-dot offline";
    text.textContent = "API unreachable";
  }
}

function renderKPIs(exp) {
  const cards = [
    {
      title: "Mean CV ROC-AUC (3-fold)",
      tuned: exp.tuned_cv_roc_auc,
      base: exp.baseline_cv_roc_auc,
      asPct: false,
    },
    {
      title: "Test Accuracy",
      tuned: exp.tuned_test_accuracy,
      base: exp.baseline_test_accuracy,
      asPct: true,
    },
    {
      title: "Test ROC-AUC",
      tuned: exp.tuned_test_roc_auc,
      base: exp.baseline_test_roc_auc,
      asPct: false,
    },
    {
      title: "Test F1 Score",
      tuned: exp.tuned_test_f1,
      base: exp.baseline_test_f1,
      asPct: false,
    },
    {
      title: "Tuned Precision / Recall",
      tuned: exp.tuned_test_precision,
      base: exp.tuned_test_recall,
      customLabel: true,
    },
  ];

  const grid = document.getElementById("kpiGrid");
  grid.innerHTML = cards
    .map((c) => {
      if (c.customLabel) {
        return `
          <div class="kpi-card">
            <div class="kpi-title">${c.title}</div>
            <div class="kpi-value">${fmtPct(c.tuned)} / ${fmtPct(c.base)}</div>
            <div class="kpi-compare">
              <span>Threshold = 0.50</span>
              <span>Test n = 120</span>
            </div>
          </div>
        `;
      }
      const diff = c.tuned - c.base;
      const sign = diff >= 0 ? "+" : "";
      const deltaClass = diff >= 0 ? "delta-pos" : "delta-neg";
      const valStr = c.asPct ? fmtPct(c.tuned) : fmtNum(c.tuned);
      const baseStr = c.asPct ? fmtPct(c.base) : fmtNum(c.base);
      const diffStr = c.asPct ? `${sign}${(diff * 100).toFixed(2)} pp` : `${sign}${diff.toFixed(4)}`;
      return `
        <div class="kpi-card">
          <div class="kpi-title">${c.title}</div>
          <div class="kpi-value">${valStr}</div>
          <div class="kpi-compare">
            <span>Baseline: ${baseStr}</span>
            <span class="${deltaClass}">${diffStr}</span>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderConfusionMatrices(exp) {
  const renderOne = (title, cm) => {
    const [[tn, fp], [fn, tp]] = cm;
    return `
      <div class="cm-card">
        <h4>${title}</h4>
        <div class="cm-cells">
          <div class="cm-cell ok">
            <span class="num">${tn}</span>
            <span class="lbl">True Negative</span>
          </div>
          <div class="cm-cell fp">
            <span class="num">${fp}</span>
            <span class="lbl">False Positive</span>
          </div>
          <div class="cm-cell fn">
            <span class="num">${fn}</span>
            <span class="lbl">False Negative</span>
          </div>
          <div class="cm-cell ok">
            <span class="num">${tp}</span>
            <span class="lbl">True Positive</span>
          </div>
        </div>
      </div>
    `;
  };

  document.getElementById("confusionMatrices").innerHTML =
    renderOne("Baseline Logistic Regression", exp.baseline_confusion_matrix) +
    renderOne("Tuned Logistic Regression (C=3, balanced)", exp.tuned_confusion_matrix);
}

function renderCoefficients(meta) {
  const pairs = meta.feature_names_out.map((name, idx) => ({
    name: name.replace("numeric__", "").replace("categorical__", ""),
    weight: meta.coef[idx],
  }));
  pairs.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  const maxAbs = Math.max(...pairs.map((p) => Math.abs(p.weight)), 0.001);

  document.getElementById("coefChart").innerHTML = pairs
    .map((p) => {
      const pct = (Math.abs(p.weight) / maxAbs) * 100;
      const cls = p.weight >= 0 ? "pos" : "neg";
      const sign = p.weight >= 0 ? "+" : "";
      return `
        <div class="coef-row">
          <span>${p.name}</span>
          <div class="contrib-track">
            <div class="contrib-fill ${cls}" style="width:${pct.toFixed(1)}%"></div>
          </div>
          <span style="text-align:right">${sign}${p.weight.toFixed(3)}</span>
        </div>
      `;
    })
    .join("");
}

function renderGroupedAnalysis() {
  const rows = state.dashboard.grouped_error_analysis.filter(
    (r) => r.feature === state.selectedFeature
  );

  document.getElementById("groupedBars").innerHTML = rows
    .map((r) => {
      const warnBadge = r.n < 15 ? `<span class="small-n-badge">Small n=${r.n}</span>` : "";
      return `
        <div class="group-bar-card">
          <div class="group-bar-head">
            <strong>${r.group} <span class="muted-small">(n=${r.n})</span></strong>
            ${warnBadge}
          </div>
          <div class="mini-bars">
            <div class="mini-bar-row">
              <span>Accuracy</span>
              <div class="contrib-track"><div class="contrib-fill neg" style="width:${(r.accuracy * 100).toFixed(1)}%"></div></div>
              <span>${(r.accuracy * 100).toFixed(1)}%</span>
            </div>
            <div class="mini-bar-row">
              <span>FPR</span>
              <div class="contrib-track"><div class="contrib-fill pos" style="width:${(r.fpr * 100).toFixed(1)}%; background:var(--fp)"></div></div>
              <span>${(r.fpr * 100).toFixed(1)}%</span>
            </div>
            <div class="mini-bar-row">
              <span>FNR</span>
              <div class="contrib-track"><div class="contrib-fill pos" style="width:${(r.fnr * 100).toFixed(1)}%; background:var(--fn)"></div></div>
              <span>${(r.fnr * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>
      `;
    })
    .join("");

  const tbody = document.querySelector("#groupedTable tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `
        <tr>
          <td><strong>${r.group}</strong></td>
          <td>${r.n}</td>
          <td>${fmtPct(r.actual_positive_rate)}</td>
          <td>${fmtPct(r.accuracy)}</td>
          <td>${r.false_positive_count}</td>
          <td>${r.false_negative_count}</td>
          <td>${fmtPct(r.fpr)}</td>
          <td>${fmtPct(r.fnr)}</td>
        </tr>
      `
    )
    .join("");
}

function renderPredictionsTable() {
  const rows = state.dashboard.test_predictions.filter((r) => {
    const matchErr = state.errorFilter === "all" || r.error_type === state.errorFilter;
    const matchContract = state.contractFilter === "all" || r.contract === state.contractFilter;
    return matchErr && matchContract;
  });

  const badgeClass = (err) => {
    if (err === "False positive") return "fp";
    if (err === "False negative") return "fn";
    return "ok";
  };

  const tbody = document.querySelector("#predictionsTable tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `
        <tr data-row-id="${r.id}">
          <td>${r.id}</td>
          <td><span class="badge ${badgeClass(r.error_type)}">${r.error_type}</span></td>
          <td><strong>${(r.predicted_probability * 100).toFixed(1)}%</strong></td>
          <td>${r.actual_churn}</td>
          <td>${r.predicted_churn}</td>
          <td>${r.contract}</td>
          <td>${r.plan}</td>
          <td>${r.gender}</td>
          <td>${r.age}</td>
          <td>${r.tenure_years}</td>
          <td>$${r.monthly_spend.toFixed(2)}</td>
          <td>${r.support_calls}</td>
        </tr>
      `
    )
    .join("");
}

function updateThresholdSimulation(threshold) {
  if (!state.dashboard) return;
  const rows = state.dashboard.test_predictions;
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (const r of rows) {
    const pred = r.predicted_probability >= threshold ? 1 : 0;
    if (r.actual_churn === 1 && pred === 1) tp++;
    else if (r.actual_churn === 0 && pred === 1) fp++;
    else if (r.actual_churn === 0 && pred === 0) tn++;
    else fn++;
  }
  const acc = (tp + tn) / rows.length;
  const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
  const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

  document.getElementById("simThreshLabel").textContent = threshold.toFixed(2);
  document.getElementById("thresholdSimMetrics").innerHTML = `
    <div class="sim-stat"><span>Accuracy</span><strong>${fmtPct(acc)}</strong></div>
    <div class="sim-stat"><span>F1 Score</span><strong>${f1.toFixed(4)}</strong></div>
    <div class="sim-stat"><span>False Pos</span><strong style="color:var(--fp)">${fp}</strong></div>
    <div class="sim-stat"><span>False Neg</span><strong style="color:var(--fn)">${fn}</strong></div>
  `;
}

function fillForm(sample) {
  const form = document.getElementById("predictForm");
  for (const [key, val] of Object.entries(sample)) {
    if (form.elements[key]) {
      form.elements[key].value = val;
    }
  }
}

async function runPrediction() {
  const form = document.getElementById("predictForm");
  const threshold = parseFloat(document.getElementById("thresholdSlider").value);
  const payload = {
    age: Number(form.elements.age.value),
    income: Number(form.elements.income.value),
    tenure_years: Number(form.elements.tenure_years.value),
    monthly_spend: Number(form.elements.monthly_spend.value),
    support_calls: Number(form.elements.support_calls.value),
    gender: form.elements.gender.value,
    plan: form.elements.plan.value,
    contract: form.elements.contract.value,
    threshold,
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById("predictedLabelText").textContent = data.error || "Prediction error";
    return;
  }

  const pct = data.probability * 100;
  document.getElementById("probPercent").textContent = `${pct.toFixed(2)}%`;
  document.getElementById("probBarFill").style.width = `${Math.min(100, Math.max(0, pct))}%`;
  document.getElementById("probThresholdMarker").style.left = `${(threshold * 100).toFixed(1)}%`;
  document.getElementById("decisionThreshText").textContent = threshold.toFixed(2);
  document.getElementById("predictedLabelText").textContent =
    data.predicted_churn === 1 ? "Churn (1 — Intervention)" : "Retain (0 — No Outreach)";

  const badge = document.getElementById("riskBadge");
  badge.textContent = `${data.risk_band} Risk`;
  badge.className = `risk-pill ${data.risk_band.toLowerCase()}`;

  const maxContrib = Math.max(
    ...data.top_contributions.map((c) => Math.abs(c.contribution)),
    0.001
  );
  document.getElementById("contributionsList").innerHTML = data.top_contributions
    .map((c) => {
      const cleanName = c.feature.replace("numeric__", "").replace("categorical__", "");
      const width = (Math.abs(c.contribution) / maxContrib) * 100;
      const cls = c.contribution >= 0 ? "pos" : "neg";
      const sign = c.contribution >= 0 ? "+" : "";
      return `
        <div class="contrib-row">
          <span>${cleanName}</span>
          <div class="contrib-track">
            <div class="contrib-fill ${cls}" style="width:${width.toFixed(1)}%"></div>
          </div>
          <span style="text-align:right">${sign}${c.contribution.toFixed(3)}</span>
        </div>
      `;
    })
    .join("");
}

function wireEvents() {
  document.getElementById("predictForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  const slider = document.getElementById("thresholdSlider");
  slider.addEventListener("input", () => {
    const val = parseFloat(slider.value);
    document.getElementById("thresholdValue").textContent = val.toFixed(2);
    updateThresholdSimulation(val);
    runPrediction();
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      fillForm(PRESETS[btn.dataset.preset]);
      runPrediction();
    });
  });

  document.querySelectorAll("#groupFeatureTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#groupFeatureTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selectedFeature = btn.dataset.feature;
      renderGroupedAnalysis();
    });
  });

  document.querySelectorAll("#errorTypeFilter .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#errorTypeFilter .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.errorFilter = btn.dataset.filter;
      renderPredictionsTable();
    });
  });

  document.getElementById("contractFilter").addEventListener("change", (e) => {
    state.contractFilter = e.target.value;
    renderPredictionsTable();
  });

  document.querySelector("#predictionsTable tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-row-id]");
    if (!tr || !state.dashboard) return;
    const rowId = Number(tr.dataset.rowId);
    const match = state.dashboard.test_predictions.find((r) => r.id === rowId);
    if (match) {
      fillForm(match);
      runPrediction();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });
}

async function init() {
  wireEvents();
  await checkHealth();
  const res = await fetch("/data/dashboard_data.json");
  state.dashboard = await res.json();

  renderKPIs(state.dashboard.experiment_results);
  renderConfusionMatrices(state.dashboard.experiment_results);
  renderCoefficients(state.dashboard.model_metadata);
  renderGroupedAnalysis();
  renderPredictionsTable();
  updateThresholdSimulation(0.5);
  await runPrediction();
}

init();
