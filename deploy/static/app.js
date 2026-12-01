"use strict";

(function () {
  const MONEY_FIELDS = [
    "loan_amount",
    "income_annum",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
  ];

  const OPTIONAL_ASSET_FIELDS = new Set([
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
  ]);

  const INTEGER_FIELDS = new Set([
    "cibil_score",
    "loan_term",
    "no_of_dependents",
  ]);

  const FIELD_LABELS = {
    cibil_score: "CIBIL Credit Score",
    loan_term: "Loan Term",
    loan_amount: "Requested Loan Amount",
    income_annum: "Annual Income",
    residential_assets_value: "Residential Assets",
    commercial_assets_value: "Commercial Assets",
    luxury_assets_value: "Luxury Assets",
    bank_asset_value: "Bank Assets",
    no_of_dependents: "Dependents",
    education: "Education",
    self_employed: "Self-Employed",
  };

  const DEFAULT_CONFIG = {
    currency: {
      primary: "INR",
      symbol: "₹",
      secondary: "USD",
      usd_rate: 85.0,
      rate_note: "Converted at 1 USD = ₹85 reference rate",
    },
    threshold: 0.5,
    dataset_stats: {
      rows: 4269,
      features: 11,
      test_rows: 854,
      test_accuracy: 0.9813,
      test_roc_auc: 0.9987,
      test_pr_auc: 0.9992,
    },
    ranges: {
      cibil_score: { min: 300, max: 900, median: 600, hard_min: 300, hard_max: 900 },
      loan_term: { min: 2, max: 20, median: 10, hard_min: 1, hard_max: 40 },
      no_of_dependents: { min: 0, max: 5, median: 3, hard_min: 0, hard_max: 20 },
      income_annum: { min: 200000, max: 9900000, median: 5100000, hard_min: 1 },
      loan_amount: { min: 300000, max: 39500000, median: 14500000, hard_min: 1 },
      residential_assets_value: { min: 0, max: 29100000, median: 5600000, nullable: true },
      commercial_assets_value: { min: 0, max: 19400000, median: 3700000, nullable: true },
      luxury_assets_value: { min: 0, max: 39200000, median: 14600000, nullable: true },
      bank_asset_value: { min: 0, max: 14700000, median: 4600000, nullable: true },
    },
    presets: [
      {
        id: "strong_approval",
        label: "Strong Approval: High CIBIL 778, 12 yr",
        description: "High credit score well above the 550 cliff with unanimous 3 of 3 tree approval.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 2,
          education: "Graduate",
          self_employed: "No",
          income_annum: 9600000,
          loan_amount: 29900000,
          loan_term: 12,
          cibil_score: 778,
          residential_assets_value: 2400000,
          commercial_assets_value: 17600000,
          luxury_assets_value: 22700000,
          bank_asset_value: 8000000,
        },
      },
      {
        id: "clear_rejection",
        label: "Clear Rejection: Low CIBIL 420, 14 yr",
        description: "Low credit score combined with a 14 year term leads to unanimous 3 of 3 rejection.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 3,
          education: "Not Graduate",
          self_employed: "Yes",
          income_annum: 4100000,
          loan_amount: 16200000,
          loan_term: 14,
          cibil_score: 420,
          residential_assets_value: 1200000,
          commercial_assets_value: 500000,
          luxury_assets_value: 4500000,
          bank_asset_value: 900000,
        },
      },
      {
        id: "short_term_rescue",
        label: "Short-Term Rescue: Low CIBIL 483, 4 yr",
        description: "CIBIL sits below 550, yet a compact 4 year term flips all 3 models to Approved. Slide term to 14 years to watch it flip.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 3,
          education: "Not Graduate",
          self_employed: "No",
          income_annum: 6400000,
          loan_amount: 24400000,
          loan_term: 4,
          cibil_score: 483,
          residential_assets_value: 7800000,
          commercial_assets_value: 2400000,
          luxury_assets_value: 19100000,
          bank_asset_value: 4500000,
        },
      },
      {
        id: "borderline_split",
        label: "Borderline Split Vote: CIBIL 483, Modest Income",
        description: "Genuine base-model disagreement near 50%: Gradient Boosting approves while Random Forest and Decision Tree reject.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 5,
          education: "Not Graduate",
          self_employed: "Yes",
          income_annum: 400000,
          loan_amount: 1400000,
          loan_term: 4,
          cibil_score: 483,
          residential_assets_value: 1100000,
          commercial_assets_value: 700000,
          luxury_assets_value: 800000,
          bank_asset_value: 100000,
        },
      },
      {
        id: "high_income_low_credit",
        label: "High Income, Low Credit: CIBIL 380, 16 yr",
        description: "Top-tier annual income (9.6M INR) and large collateral still cannot beat a 380 CIBIL score on a 16 year term.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 1,
          education: "Graduate",
          self_employed: "No",
          income_annum: 9600000,
          loan_amount: 28000000,
          loan_term: 16,
          cibil_score: 380,
          residential_assets_value: 18500000,
          commercial_assets_value: 12000000,
          luxury_assets_value: 25000000,
          bank_asset_value: 11000000,
        },
      },
      {
        id: "education_parity",
        label: "Education Parity Check: Not Graduate, Self-Employed",
        description: "Identical finances and CIBIL 778 as Strong Approval, proving education and self-employment barely change the score.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 2,
          education: "Not Graduate",
          self_employed: "Yes",
          income_annum: 9600000,
          loan_amount: 29900000,
          loan_term: 12,
          cibil_score: 778,
          residential_assets_value: 2400000,
          commercial_assets_value: 17600000,
          luxury_assets_value: 22700000,
          bank_asset_value: 8000000,
        },
      },
      {
        id: "missing_assets",
        label: "Missing Assets Imputation: All 4 Assets Blank",
        description: "All four collateral values are null, demonstrating automatic median imputation inside the scikit-learn pipeline.",
        expect_validation_error: false,
        payload: {
          no_of_dependents: 2,
          education: "Graduate",
          self_employed: "No",
          income_annum: 6200000,
          loan_amount: 18500000,
          loan_term: 10,
          cibil_score: 720,
          residential_assets_value: null,
          commercial_assets_value: null,
          luxury_assets_value: null,
          bank_asset_value: null,
        },
      },
      {
        id: "invalid_demo",
        label: "Invalid Input Error Demo: Triggers HTTP 422",
        description: "Intentionally out-of-range values (CIBIL 999, negative income, 60 year term) to demonstrate live validation and 422 handling.",
        expect_validation_error: true,
        payload: {
          no_of_dependents: 2,
          education: "Graduate",
          self_employed: "No",
          income_annum: -50000,
          loan_amount: 15000000,
          loan_term: 60,
          cibil_score: 999,
          residential_assets_value: 5000000,
          commercial_assets_value: 2000000,
          luxury_assets_value: 8000000,
          bank_asset_value: 3000000,
        },
      },
    ],
  };

  const state = {
    config: DEFAULT_CONFIG,
    presets: [],
    lastScoredSignature: null,
    isScoring: false,
    modelsLoadedCount: 4,
    inputCurrency: "INR",
    canonicalInr: {},
  };

  // Cached DOM references
  const els = {
    healthDot: document.getElementById("health-dot"),
    healthText: document.getElementById("health-text"),
    statRows: document.getElementById("stat-rows"),
    statAccuracy: document.getElementById("stat-accuracy"),
    statRoc: document.getElementById("stat-roc"),
    currencyRateNote: document.getElementById("currency-rate-note"),
    presetSelect: document.getElementById("preset-select"),
    presetDescription: document.getElementById("preset-description"),
    resetMedianBtn: document.getElementById("reset-median-btn"),
    assetsPanel: document.getElementById("assets-panel"),
    assetsSummaryBadge: document.getElementById("assets-summary-badge"),
    committeePanel: document.getElementById("committee-panel"),
    committeeSummaryBadge: document.getElementById("committee-summary-badge"),
    dismissErrorBtn: document.getElementById("dismiss-error-btn"),
    form: document.getElementById("loan-form"),
    cibilInput: document.getElementById("cibil_score"),
    cibilRange: document.getElementById("cibil_score_range"),
    cibilBadge: document.getElementById("cibil-cliff-badge"),
    termInput: document.getElementById("loan_term"),
    termRange: document.getElementById("loan_term_range"),
    termBadge: document.getElementById("term-zone-badge"),
    ltiPill: document.getElementById("lti-ratio-pill"),
    rawServerToggle: document.getElementById("raw-server-toggle"),
    runBtn: document.getElementById("run-prediction-btn"),
    runBtnLabel: document.getElementById("run-btn-label"),
    dirtyNotice: document.getElementById("dirty-notice"),
    verdictPlate: document.getElementById("verdict-plate"),
    verdictKicker: document.getElementById("verdict-kicker"),
    verdictConfidence: document.getElementById("verdict-confidence"),
    verdictNormalView: document.getElementById("verdict-normal-view"),
    verdictErrorView: document.getElementById("verdict-error-view"),
    verdictErrorTitle: document.getElementById("verdict-error-title"),
    verdictErrorBadge: document.getElementById("verdict-error-badge"),
    verdictErrorSummary: document.getElementById("verdict-error-summary"),
    verdictErrorList: document.getElementById("verdict-error-list"),
    verdictProbability: document.getElementById("verdict-probability"),
    verdictBadge: document.getElementById("verdict-badge"),
    gaugeFill: document.getElementById("gauge-fill"),
    gaugeThresholdMarker: document.getElementById("gauge-threshold-marker"),
    verdictLatency: document.getElementById("verdict-latency"),
    verdictThreshold: document.getElementById("verdict-threshold"),
    verdictModelCount: document.getElementById("verdict-model-count"),
    consensusPill: document.getElementById("consensus-pill"),
    committeeList: document.getElementById("committee-list"),
    driversList: document.getElementById("drivers-list"),
    inspectorHttpStatus: document.getElementById("inspector-http-status"),
    inspectorRequest: document.getElementById("inspector-request"),
    inspectorResponse: document.getElementById("inspector-response"),
  };

  /* ------------------------------------------------------------------------
     Formatting Helpers
     ------------------------------------------------------------------------ */
  function getUsdRate() {
    const rate = Number(state.config?.currency?.usd_rate);
    return Number.isFinite(rate) && rate > 0 ? rate : 85.0;
  }

  function getCurrencySymbol() {
    return state.config?.currency?.symbol || "₹";
  }

  function formatInt(n) {
    return Math.round(n).toLocaleString("en-US");
  }

  function formatMoneyDual(rawValue, isOptional) {
    if (rawValue === "" || rawValue === null || rawValue === undefined) {
      return {
        text: isOptional ? "Blank | Imputed at median" : "Required amount",
        status: isOptional ? "blank" : "invalid",
      };
    }
    const num = Number(rawValue);
    if (!Number.isFinite(num)) {
      return { text: "Enter a valid number", status: "invalid" };
    }
    const sym = getCurrencySymbol();
    const rate = getUsdRate();
    if (state.inputCurrency === "USD") {
      if (isOptional ? num < 0 : num <= 0) {
        return {
          text: `$${formatInt(num)} USD | Invalid amount`,
          status: "invalid",
        };
      }
      const inr = num * rate;
      return {
        text: `$${formatInt(num)} USD | ≈ ${sym}${formatInt(inr)} INR`,
        status: "valid",
      };
    }
    if (isOptional ? num < 0 : num <= 0) {
      return {
        text: `${sym}${formatInt(num)} | Invalid amount`,
        status: "invalid",
      };
    }
    const usd = num / rate;
    return {
      text: `${sym}${formatInt(num)} | ≈ $${formatInt(usd)} USD`,
      status: "valid",
    };
  }

  function updateCurrencyModeChrome() {
    const isUsd = state.inputCurrency === "USD";
    const rate = getUsdRate();
    const sym = getCurrencySymbol();

    els.currencyRateNote.textContent = isUsd
      ? `USD input -> INR at 1 USD = ${sym}${formatInt(rate)}`
      : `1 USD = ${sym}${formatInt(rate)}`;

    els.form.querySelectorAll(".currency-prefix").forEach((prefixEl) => {
      prefixEl.textContent = isUsd ? "$" : sym;
    });

    const ranges = state.config.ranges || DEFAULT_CONFIG.ranges;
    MONEY_FIELDS.forEach((field) => {
      const input = document.getElementById(field);
      const hintEl = document.getElementById(`${field}-hint`);
      const cfg = ranges[field] || DEFAULT_CONFIG.ranges[field];
      if (input) {
        input.step = isUsd ? "1000" : "100000";
      }
      if (hintEl && cfg) {
        const isOpt = OPTIONAL_ASSET_FIELDS.has(field);
        const prefix = isOpt ? "Optional. Dataset range: " : "Dataset range: ";
        if (isUsd) {
          const minUsd = formatInt((cfg.min ?? 0) / rate);
          const maxUsd = formatInt((cfg.max ?? 0) / rate);
          hintEl.textContent = `${prefix}$${minUsd} to $${maxUsd} USD`;
        } else {
          const minInr = formatInt(cfg.min ?? 0);
          const maxInr = formatInt(cfg.max ?? 0);
          hintEl.textContent = `${prefix}${sym}${minInr} to ${sym}${maxInr}`;
        }
      }
    });
  }

  function setInputCurrency(nextCurrency) {
    const target = nextCurrency === "USD" ? "USD" : "INR";
    if (state.inputCurrency === target) return;

    const rate = getUsdRate();
    MONEY_FIELDS.forEach((field) => {
      const input = document.getElementById(field);
      if (!input) return;
      const raw = input.value.trim();
      if (raw === "") {
        state.canonicalInr[field] = null;
        return;
      }
      const num = Number(raw);
      if (!Number.isFinite(num)) return;

      if (target === "USD") {
        const inrVal =
          typeof state.canonicalInr[field] === "number" ? state.canonicalInr[field] : num;
        state.canonicalInr[field] = inrVal;
        input.value = String(Math.round(inrVal / rate));
      } else {
        const inrVal =
          typeof state.canonicalInr[field] === "number"
            ? state.canonicalInr[field]
            : Math.round(num * rate);
        input.value = String(Math.round(inrVal));
      }
    });

    state.inputCurrency = target;
    updateCurrencyModeChrome();
    updateAllLiveReadouts();
  }

  function formatPct(prob, decimals = 1) {
    const val = Number(prob);
    if (!Number.isFinite(val)) return "0.0%";
    return `${(val * 100).toFixed(decimals)}%`;
  }

  function clamp(val, min, max) {
    return Math.min(Math.max(val, min), max);
  }

  function sanitizeVisibleText(text) {
    if (typeof text !== "string") return "";
    return text
      .replace(/\u2014/g, ": ")
      .replace(/\u2013/g, " to ")
      .replace(new RegExp("-{2,}", "g"), ": ");
  }

  /* ------------------------------------------------------------------------
     Preset Normalization
     ------------------------------------------------------------------------ */
  function normalizePreset(raw, index) {
    const payload = raw.payload || raw.values || raw.input || raw.data || {};
    return {
      id: String(raw.id || `preset_${index + 1}`),
      label: sanitizeVisibleText(raw.label || raw.name || raw.title || `Scenario ${index + 1}`),
      description: sanitizeVisibleText(
        raw.description || raw.summary || raw.note || raw.expected_note || ""
      ),
      expect_validation_error: Boolean(raw.expect_validation_error || raw.invalid),
      payload,
    };
  }

  /* ------------------------------------------------------------------------
     API Health & Config Bootstrap
     ------------------------------------------------------------------------ */
  async function checkHealth() {
    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (resp.status === 503) {
        setHealthState("warming", "Model Warming");
        return;
      }
      if (!resp.ok) {
        setHealthState("offline", "API Offline");
        return;
      }
      const data = await resp.json();
      if (data && data.model_loaded) {
        let count = 4;
        if (Array.isArray(data.models_loaded)) {
          count = data.models_loaded.length;
        } else if (data.models_loaded && typeof data.models_loaded === "object") {
          count = Object.values(data.models_loaded).filter(Boolean).length;
        } else if (typeof data.models_loaded === "number") {
          count = data.models_loaded;
        }
        state.modelsLoadedCount = count || 4;
        setHealthState("ready", `Model Ready (${state.modelsLoadedCount}/4)`);
        els.verdictModelCount.textContent = `${state.modelsLoadedCount} models active`;
      } else {
        setHealthState("warming", "Model Loading");
      }
    } catch (_err) {
      setHealthState("offline", "Offline");
    }
  }

  function setHealthState(mode, label) {
    els.healthDot.classList.remove("is-ready", "is-offline");
    if (mode === "ready") {
      els.healthDot.classList.add("is-ready");
    } else if (mode === "offline") {
      els.healthDot.classList.add("is-offline");
    }
    els.healthText.textContent = label;
  }

  async function loadConfig() {
    try {
      const resp = await fetch("/api/config", { cache: "no-store" });
      if (resp.ok) {
        const remote = await resp.json();
        state.config = {
          currency: { ...DEFAULT_CONFIG.currency, ...(remote.currency || {}) },
          threshold: Number.isFinite(Number(remote.threshold))
            ? Number(remote.threshold)
            : DEFAULT_CONFIG.threshold,
          dataset_stats: {
            ...DEFAULT_CONFIG.dataset_stats,
            ...(remote.dataset_stats || {}),
          },
          ranges: { ...DEFAULT_CONFIG.ranges, ...(remote.ranges || {}) },
          presets:
            Array.isArray(remote.presets) && remote.presets.length > 0
              ? remote.presets
              : DEFAULT_CONFIG.presets,
        };
      }
    } catch (_err) {
      state.config = DEFAULT_CONFIG;
    }

    applyConfigToUI();
  }

  function applyConfigToUI() {
    const stats = state.config.dataset_stats || DEFAULT_CONFIG.dataset_stats;
    if (stats.rows) {
      els.statRows.textContent = `${formatInt(stats.rows)} Applications`;
    }
    if (Number.isFinite(Number(stats.test_accuracy))) {
      els.statAccuracy.textContent = `${(Number(stats.test_accuracy) * 100).toFixed(2)}% Test Accuracy`;
    }
    if (Number.isFinite(Number(stats.test_roc_auc))) {
      els.statRoc.textContent = `${Number(stats.test_roc_auc).toFixed(4)} ROC-AUC`;
    }

    updateCurrencyModeChrome();

    // Populate 8-option preset dropdown
    state.presets = (state.config.presets || DEFAULT_CONFIG.presets).map(normalizePreset);
    els.presetSelect.innerHTML = "";

    state.presets.forEach((preset, idx) => {
      const opt = document.createElement("option");
      opt.value = preset.id;
      opt.textContent = `${idx + 1}. ${preset.label}`;
      els.presetSelect.appendChild(opt);
    });

    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Custom Profile (Manual Edits)";
    els.presetSelect.appendChild(customOpt);

    // Update threshold indicator
    const thrPct = Math.round((state.config.threshold || 0.5) * 100);
    els.verdictThreshold.textContent = `Threshold: ${thrPct}%`;
    els.gaugeThresholdMarker.style.left = `${thrPct}%`;
  }

  /* ------------------------------------------------------------------------
     Form Reading, Writing & Live Derived Instruments
     ------------------------------------------------------------------------ */
  function setFieldValue(name, value) {
    if (name === "education" || name === "self_employed") {
      const radios = els.form.querySelectorAll(`input[name="${name}"]`);
      radios.forEach((r) => {
        r.checked = r.value === String(value);
      });
      return;
    }

    const input = document.getElementById(name);
    if (!input) return;

    if (value === null || value === undefined || value === "") {
      input.value = "";
      if (MONEY_FIELDS.includes(name)) {
        state.canonicalInr[name] = null;
      }
    } else if (MONEY_FIELDS.includes(name)) {
      const inrNum = Number(value);
      if (Number.isFinite(inrNum)) {
        state.canonicalInr[name] = inrNum;
        if (state.inputCurrency === "USD") {
          input.value = String(Math.round(inrNum / getUsdRate()));
        } else {
          input.value = String(inrNum);
        }
      } else {
        input.value = String(value);
      }
    } else {
      input.value = String(value);
    }

    if (name === "cibil_score" && els.cibilRange) {
      const n = Number(value);
      if (Number.isFinite(n)) {
        els.cibilRange.value = String(clamp(n, 300, 900));
      }
    }
    if (name === "loan_term" && els.termRange) {
      const n = Number(value);
      if (Number.isFinite(n)) {
        els.termRange.value = String(clamp(n, 2, 20));
      }
    }
  }

  function applyPayloadToForm(payload) {
    Object.keys(FIELD_LABELS).forEach((field) => {
      if (Object.prototype.hasOwnProperty.call(payload, field)) {
        setFieldValue(field, payload[field]);
      }
    });
    updateAllLiveReadouts();
  }

  function readPayloadFromForm() {
    const payload = {};

    const eduChecked = els.form.querySelector('input[name="education"]:checked');
    const selfChecked = els.form.querySelector('input[name="self_employed"]:checked');
    payload.education = eduChecked ? eduChecked.value : "Graduate";
    payload.self_employed = selfChecked ? selfChecked.value : "No";

    const numericFields = [
      "no_of_dependents",
      "income_annum",
      "loan_amount",
      "loan_term",
      "cibil_score",
      "residential_assets_value",
      "commercial_assets_value",
      "luxury_assets_value",
      "bank_asset_value",
    ];

    const rate = getUsdRate();
    numericFields.forEach((field) => {
      const input = document.getElementById(field);
      const raw = input ? input.value.trim() : "";
      if (raw === "") {
        payload[field] = null;
      } else {
        const parsed = Number(raw);
        if (!Number.isFinite(parsed)) {
          payload[field] = raw;
        } else if (MONEY_FIELDS.includes(field) && state.inputCurrency === "USD") {
          payload[field] =
            typeof state.canonicalInr[field] === "number"
              ? state.canonicalInr[field]
              : Math.round(parsed * rate);
        } else {
          payload[field] = parsed;
        }
      }
    });

    return payload;
  }

  function updateCibilBadge() {
    const raw = els.cibilInput.value.trim();
    const val = Number(raw);
    if (raw === "" || !Number.isFinite(val) || val < 300 || val > 900) {
      els.cibilBadge.textContent = "Out of Range (300 to 900)";
      els.cibilBadge.dataset.tone = "negative";
      return;
    }
    if (val < 535) {
      els.cibilBadge.textContent = "Below 550 Cliff";
      els.cibilBadge.dataset.tone = "negative";
    } else if (val <= 575) {
      els.cibilBadge.textContent = "Near 550 Cliff";
      els.cibilBadge.dataset.tone = "warning";
    } else {
      els.cibilBadge.textContent = "Above 550 Cliff";
      els.cibilBadge.dataset.tone = "positive";
    }
  }

  function updateTermBadge() {
    const raw = els.termInput.value.trim();
    const val = Number(raw);
    if (raw === "" || !Number.isFinite(val) || val < 1 || val > 40) {
      els.termBadge.textContent = "Out of Range (1 to 40 yrs)";
      els.termBadge.dataset.tone = "negative";
      return;
    }
    if (val <= 4) {
      els.termBadge.textContent = "Short-Term Boost (2 to 4 yrs)";
      els.termBadge.dataset.tone = "warning";
    } else if (val <= 20) {
      els.termBadge.textContent = "Standard Term";
      els.termBadge.dataset.tone = "neutral";
    } else {
      els.termBadge.textContent = "Extended Term (21 to 40 yrs)";
      els.termBadge.dataset.tone = "neutral";
    }
  }

  function updateMoneyReadout(field) {
    const input = document.getElementById(field);
    const out = document.getElementById(`${field}-currency`);
    if (!input || !out) return;

    const isOptional = OPTIONAL_ASSET_FIELDS.has(field);
    const formatted = formatMoneyDual(input.value.trim(), isOptional);
    out.textContent = formatted.text;
    out.classList.remove("is-blank", "is-invalid");
    if (formatted.status === "blank") {
      out.classList.add("is-blank");
    } else if (formatted.status === "invalid") {
      out.classList.add("is-invalid");
    }
  }

  function updateLoanToIncomePill() {
    const loan = Number(document.getElementById("loan_amount").value);
    const income = Number(document.getElementById("income_annum").value);
    if (!Number.isFinite(loan) || !Number.isFinite(income) || loan <= 0 || income <= 0) {
      els.ltiPill.textContent = "Enter positive loan and income";
      els.ltiPill.dataset.tone = "negative";
      return;
    }
    const ratio = loan / income;
    els.ltiPill.textContent = `${ratio.toFixed(2)}x annual income`;
    if (ratio <= 3.5) {
      els.ltiPill.dataset.tone = "positive";
    } else if (ratio <= 4.5) {
      els.ltiPill.dataset.tone = "neutral";
    } else {
      els.ltiPill.dataset.tone = "warning";
    }
  }

  function formatCompactMoney(amount) {
    const abs = Math.abs(amount);
    const prefix = state.inputCurrency === "USD" ? "$" : getCurrencySymbol();
    const suffix = state.inputCurrency === "USD" ? " USD" : "";
    if (abs >= 1e6) return `${prefix}${(amount / 1e6).toFixed(1)}M${suffix}`;
    if (abs >= 1e3) return `${prefix}${(amount / 1e3).toFixed(0)}K${suffix}`;
    return `${prefix}${formatInt(amount)}${suffix}`;
  }

  function updateAssetsSummaryBadge() {
    if (!els.assetsSummaryBadge) return;
    let filled = 0;
    let blank = 0;
    let invalid = 0;
    let total = 0;

    OPTIONAL_ASSET_FIELDS.forEach((field) => {
      const input = document.getElementById(field);
      const raw = input ? input.value.trim() : "";
      if (raw === "") {
        blank += 1;
      } else {
        const num = Number(raw);
        if (!Number.isFinite(num) || num < 0) {
          invalid += 1;
        } else {
          filled += 1;
          total += num;
        }
      }
    });

    if (invalid > 0) {
      els.assetsSummaryBadge.textContent = `${invalid} invalid asset${invalid > 1 ? "s" : ""}`;
      els.assetsSummaryBadge.dataset.tone = "negative";
    } else if (filled === 0) {
      els.assetsSummaryBadge.textContent = "4 blank (imputed)";
      els.assetsSummaryBadge.dataset.tone = "warning";
    } else if (blank > 0) {
      els.assetsSummaryBadge.textContent = `${filled} set · ${blank} imputed`;
      els.assetsSummaryBadge.dataset.tone = "warning";
    } else {
      els.assetsSummaryBadge.textContent = `4 set · ${formatCompactMoney(total)}`;
      els.assetsSummaryBadge.dataset.tone = "neutral";
    }
  }

  function updateAllLiveReadouts() {
    updateCibilBadge();
    updateTermBadge();
    MONEY_FIELDS.forEach(updateMoneyReadout);
    updateAssetsSummaryBadge();
    updateLoanToIncomePill();
    updateDirtyIndicator();
  }

  function updateDirtyIndicator() {
    if (!state.lastScoredSignature) {
      els.dirtyNotice.hidden = true;
      return;
    }
    const currentSig = JSON.stringify(readPayloadFromForm());
    els.dirtyNotice.hidden = currentSig === state.lastScoredSignature;
  }

  /* ------------------------------------------------------------------------
     Validation & Error Presentation
     ------------------------------------------------------------------------ */
  function clearErrors(restoreCard = true) {
    if (restoreCard) {
      els.verdictErrorView.hidden = true;
      els.verdictNormalView.hidden = false;
      els.verdictKicker.textContent = "STACKING META-JUDGE";
      if (els.verdictPlate.dataset.tone === "error") {
        els.verdictPlate.dataset.tone = state.lastVerdictTone || "neutral";
        els.verdictConfidence.textContent = state.lastConfidenceText || "Ready to score";
      }
      if (els.committeeSummaryBadge && state.lastCommitteeSummaryText) {
        els.committeeSummaryBadge.textContent = state.lastCommitteeSummaryText;
        els.committeeSummaryBadge.dataset.tone = state.lastCommitteeSummaryTone || "neutral";
      }
    }
    els.verdictErrorSummary.textContent = "";
    els.verdictErrorList.innerHTML = "";
    els.form.querySelectorAll(".field-block.has-error").forEach((block) => {
      block.classList.remove("has-error");
    });
    els.form.querySelectorAll(".field-error").forEach((errEl) => {
      errEl.hidden = true;
      errEl.textContent = "";
    });
  }

  function showErrors(tag, summary, fieldErrors) {
    clearErrors(false);

    const cleanTag = sanitizeVisibleText(tag);
    const upperTag = cleanTag.toUpperCase();
    let title = "Cannot Score Application";
    let badge = "Invalid Input";
    if (upperTag.includes("422")) {
      title = "Rejected by Schema Validation";
      badge = "HTTP 422";
    } else if (upperTag.includes("413")) {
      title = "Payload Too Large";
      badge = "HTTP 413";
    } else if (upperTag.includes("415")) {
      title = "Unsupported Media Type";
      badge = "HTTP 415";
    } else if (upperTag.includes("429")) {
      title = "Rate Limit Reached";
      badge = "HTTP 429";
    } else if (upperTag.includes("503")) {
      title = "Model Warming Up";
      badge = "HTTP 503";
    } else if (upperTag.includes("CONNECTION") || upperTag.includes("SERVER ERROR")) {
      title = "Prediction Unavailable";
      badge = "Server Issue";
    }

    els.verdictPlate.dataset.tone = "error";
    els.verdictKicker.textContent = cleanTag;
    els.verdictConfidence.textContent =
      fieldErrors.length > 0
        ? `${fieldErrors.length} field${fieldErrors.length > 1 ? "s" : ""} need attention`
        : "Action needed";
    els.verdictErrorTitle.textContent = title;
    els.verdictErrorBadge.textContent = badge;
    els.verdictErrorSummary.textContent = sanitizeVisibleText(summary);
    els.verdictErrorList.innerHTML = "";

    let hasAssetFieldError = false;
    fieldErrors.forEach((item) => {
      const li = document.createElement("li");
      const cleanMsg = sanitizeVisibleText(item.message);
      if (item.field && FIELD_LABELS[item.field]) {
        li.textContent = `${FIELD_LABELS[item.field]}: ${cleanMsg}`;
      } else {
        li.textContent = cleanMsg;
      }
      els.verdictErrorList.appendChild(li);

      if (item.field) {
        if (OPTIONAL_ASSET_FIELDS.has(item.field)) {
          hasAssetFieldError = true;
        }
        const block = els.form.querySelector(`.field-block[data-field="${item.field}"]`);
        const inlineErr = document.getElementById(`${item.field}-error`);
        if (block) block.classList.add("has-error");
        if (inlineErr) {
          inlineErr.textContent = cleanMsg;
          inlineErr.hidden = false;
        }
      }
    });

    if (hasAssetFieldError && els.assetsPanel) {
      els.assetsPanel.open = true;
    }

    if (els.committeeSummaryBadge) {
      els.committeeSummaryBadge.textContent = "Paused (Error)";
      els.committeeSummaryBadge.dataset.tone = "negative";
    }

    els.verdictNormalView.hidden = true;
    els.verdictErrorView.hidden = false;
    els.verdictPlate.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function validatePayloadClient(payload) {
    const errors = [];

    if (
      payload.cibil_score === null ||
      !Number.isInteger(payload.cibil_score) ||
      payload.cibil_score < 300 ||
      payload.cibil_score > 900
    ) {
      errors.push({
        field: "cibil_score",
        message: "Must be a whole number between 300 and 900.",
      });
    }

    if (
      payload.loan_term === null ||
      !Number.isInteger(payload.loan_term) ||
      payload.loan_term < 1 ||
      payload.loan_term > 40
    ) {
      errors.push({
        field: "loan_term",
        message: "Must be a whole number between 1 and 40 years.",
      });
    }

    if (
      payload.no_of_dependents === null ||
      !Number.isInteger(payload.no_of_dependents) ||
      payload.no_of_dependents < 0 ||
      payload.no_of_dependents > 20
    ) {
      errors.push({
        field: "no_of_dependents",
        message: "Must be a whole number between 0 and 20.",
      });
    }

    if (
      payload.income_annum === null ||
      typeof payload.income_annum !== "number" ||
      payload.income_annum <= 0
    ) {
      errors.push({
        field: "income_annum",
        message: `Must be greater than 0 ${state.inputCurrency}.`,
      });
    }

    if (
      payload.loan_amount === null ||
      typeof payload.loan_amount !== "number" ||
      payload.loan_amount <= 0
    ) {
      errors.push({
        field: "loan_amount",
        message: `Must be greater than 0 ${state.inputCurrency}.`,
      });
    }

    OPTIONAL_ASSET_FIELDS.forEach((field) => {
      const val = payload[field];
      if (val !== null && (typeof val !== "number" || val < 0)) {
        errors.push({
          field,
          message: "Must be 0 or greater, or left blank for median imputation.",
        });
      }
    });

    if (payload.education !== "Graduate" && payload.education !== "Not Graduate") {
      errors.push({
        field: "education",
        message: "Must be Graduate or Not Graduate.",
      });
    }

    if (payload.self_employed !== "Yes" && payload.self_employed !== "No") {
      errors.push({
        field: "self_employed",
        message: "Must be Yes or No.",
      });
    }

    return errors;
  }

  function parseFastApi422(detail) {
    if (Array.isArray(detail)) {
      return detail.map((err) => {
        const loc = Array.isArray(err.loc) ? err.loc : [];
        const fieldCandidate = loc.length > 0 ? String(loc[loc.length - 1]) : null;
        const field = fieldCandidate && FIELD_LABELS[fieldCandidate] ? fieldCandidate : null;
        const msg = err.msg || "Invalid field value.";
        return { field, message: sanitizeVisibleText(msg) };
      });
    }
    if (typeof detail === "string") {
      return [{ field: null, message: sanitizeVisibleText(detail) }];
    }
    return [{ field: null, message: "One or more input fields failed server validation." }];
  }

  /* ------------------------------------------------------------------------
     API Scoring & Decision Desk Rendering
     ------------------------------------------------------------------------ */
  function setInspector(statusLabel, requestObj, responseObj) {
    els.inspectorHttpStatus.textContent = sanitizeVisibleText(statusLabel);
    els.inspectorRequest.textContent = JSON.stringify(requestObj, null, 2);
    els.inspectorResponse.textContent = JSON.stringify(responseObj, null, 2);
  }

  function renderCommitteeResult(data) {
    const prob = Number(data.approval_probability) || 0;
    const threshold = Number(data.threshold) || 0.5;
    const isApproved = data.prediction === "Approved";
    const band = sanitizeVisibleText(data.confidence_band || "Moderate Confidence");
    const isBorderline = band.toLowerCase().includes("borderline");

    let plateTone = isApproved ? "approved" : "rejected";
    if (isBorderline) {
      plateTone = "borderline";
    }

    els.verdictErrorView.hidden = true;
    els.verdictNormalView.hidden = false;
    els.verdictKicker.textContent = "STACKING META-JUDGE";
    els.verdictPlate.dataset.tone = plateTone;
    els.verdictProbability.textContent = formatPct(prob, 1);
    els.verdictBadge.textContent = isApproved ? "Approved" : "Rejected";
    els.verdictConfidence.textContent = band;
    state.lastVerdictTone = plateTone;
    state.lastConfidenceText = band;

    const clampedPct = clamp(prob * 100, 0, 100);
    els.gaugeFill.style.width = `${clampedPct.toFixed(1)}%`;
    els.gaugeThresholdMarker.style.left = `${(threshold * 100).toFixed(0)}%`;

    const latencyMs = Number(data.inference_ms);
    els.verdictLatency.textContent = `Latency: ${
      Number.isFinite(latencyMs) ? latencyMs.toFixed(1) : "0.0"
    } ms`;
    els.verdictThreshold.textContent = `Threshold: ${Math.round(threshold * 100)}%`;

    const committee = Array.isArray(data.committee) ? data.committee : [];
    const activeCount = committee.length > 0 ? committee.length + 1 : state.modelsLoadedCount;
    els.verdictModelCount.textContent = `${activeCount} models active`;

    // Consensus summary pill
    const consensus = data.consensus || {};
    const approvedVotes = Number(consensus.approved_votes || 0);
    const rejectedVotes = Number(consensus.rejected_votes || 0);
    const totalVoters = Number(consensus.total_voters || committee.length || 3);

    let consensusTone = "neutral";
    let shortSummary = `${approvedVotes}/${totalVoters} Approved`;
    let badgeTone = "neutral";
    if (totalVoters > 0 && approvedVotes === totalVoters) {
      consensusTone = "unanimous-approved";
      shortSummary = `${approvedVotes}/${totalVoters} Approved`;
      badgeTone = "positive";
    } else if (totalVoters > 0 && rejectedVotes === totalVoters) {
      consensusTone = "unanimous-rejected";
      shortSummary = `0/${totalVoters} Approved`;
      badgeTone = "negative";
    } else if (totalVoters > 0) {
      consensusTone = "split";
      shortSummary = `Split: ${approvedVotes}/${totalVoters} Approved`;
      badgeTone = "warning";
    }

    els.consensusPill.dataset.tone = consensusTone;
    els.consensusPill.textContent = sanitizeVisibleText(
      consensus.summary ||
        `Committee tally: ${approvedVotes} Approved, ${rejectedVotes} Rejected`
    );

    if (els.committeeSummaryBadge) {
      els.committeeSummaryBadge.textContent = shortSummary;
      els.committeeSummaryBadge.dataset.tone = badgeTone;
      state.lastCommitteeSummaryText = shortSummary;
      state.lastCommitteeSummaryTone = badgeTone;
    }

    // 3 Base Tree Model Cards
    els.committeeList.innerHTML = "";
    committee.forEach((member) => {
      const mProb = Number(member.approval_probability) || 0;
      const mApproved = member.prediction === "Approved";
      const weightNum = Number(member.meta_weight);
      const weightStr = Number.isFinite(weightNum)
        ? `(${weightNum >= 0 ? "+" : ""}${weightNum.toFixed(2)} weight)`
        : "";

      const card = document.createElement("article");
      card.className = "model-card";

      const accStr = Number.isFinite(Number(member.test_accuracy))
        ? `Test Acc ${(Number(member.test_accuracy) * 100).toFixed(2)}%`
        : "";
      const rocStr = Number.isFinite(Number(member.test_roc_auc))
        ? `ROC-AUC ${Number(member.test_roc_auc).toFixed(4)}`
        : "";
      const cvStr = Number.isFinite(Number(member.cv_f1))
        ? `CV F1 ${Number(member.cv_f1).toFixed(4)}`
        : "";

      const metaParts = [accStr, rocStr, cvStr].filter(Boolean).join(" · ");

      card.innerHTML = `
        <div class="model-card-top">
          <div class="model-name-group">
            <span class="model-name"></span>
            <span class="model-weight"></span>
          </div>
          <div class="model-vote-right">
            <span class="model-prob"></span>
            <span class="model-verdict-tag ${mApproved ? "is-approved" : "is-rejected"}"></span>
          </div>
        </div>
        <div class="model-bar-track">
          <div class="model-bar-fill ${mApproved ? "is-approved" : "is-rejected"}" style="width: ${clamp(mProb * 100, 0, 100).toFixed(1)}%;"></div>
          <div class="model-bar-midline" aria-hidden="true"></div>
        </div>
        <div class="model-meta-row">
          <span></span>
        </div>
      `;

      card.querySelector(".model-name").textContent = sanitizeVisibleText(member.name || member.id);
      card.querySelector(".model-weight").textContent = weightStr;
      card.querySelector(".model-prob").textContent = formatPct(mProb, 1);
      card.querySelector(".model-verdict-tag").textContent = mApproved ? "Approved" : "Rejected";
      card.querySelector(".model-meta-row span").textContent = metaParts;

      els.committeeList.appendChild(card);
    });

    // Plain-English Drivers
    const drivers = Array.isArray(data.drivers) ? [...data.drivers] : [];
    const imputed = Array.isArray(data.imputed_fields) ? data.imputed_fields : [];
    const hasImputedDriver = drivers.some((d) =>
      String(d.tag || "").toUpperCase().includes("IMPUT")
    );
    if (imputed.length > 0 && !hasImputedDriver) {
      const prettyList = imputed.map((f) => FIELD_LABELS[f] || f).join(", ");
      drivers.push({
        tag: "IMPUTED ASSETS",
        tone: "warning",
        text: `Blank asset fields (${prettyList}) were auto-filled with training medians by SimpleImputer.`,
      });
    }

    els.driversList.innerHTML = "";
    if (drivers.length === 0) {
      const li = document.createElement("li");
      li.className = "driver-item";
      li.dataset.tone = "neutral";
      li.innerHTML = `<span class="driver-tag">SUMMARY</span><p class="driver-text">Scored across all active ensemble models.</p>`;
      els.driversList.appendChild(li);
    } else {
      drivers.forEach((drv) => {
        const li = document.createElement("li");
        li.className = "driver-item";
        li.dataset.tone = drv.tone || "neutral";

        const tagSpan = document.createElement("span");
        tagSpan.className = "driver-tag";
        tagSpan.textContent = sanitizeVisibleText(String(drv.tag || "FACTOR").toUpperCase());

        const textP = document.createElement("p");
        textP.className = "driver-text";
        textP.textContent = sanitizeVisibleText(drv.text || "");

        li.appendChild(tagSpan);
        li.appendChild(textP);
        els.driversList.appendChild(li);
      });
    }
  }

  async function runPrediction(options = {}) {
    const forceRaw = Boolean(options.forceRaw || els.rawServerToggle.checked);
    const payload = readPayloadFromForm();

    clearErrors();

    if (!forceRaw) {
      const clientErrors = validatePayloadClient(payload);
      if (clientErrors.length > 0) {
        showErrors(
          "CLIENT VALIDATION ERROR",
          "Fix the highlighted fields before scoring, or check Send Raw to Server (Test 422) to verify backend validation.",
          clientErrors
        );
        setInspector("Blocked client-side (0 ms)", payload, {
          client_validation_errors: clientErrors,
        });
        return;
      }
    }

    state.isScoring = true;
    els.runBtn.disabled = true;
    els.runBtnLabel.textContent = "Scoring...";

    try {
      const resp = await fetch("/predict/committee", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      let body = null;
      try {
        body = await resp.json();
      } catch (_parseErr) {
        body = { detail: "Server returned an unreadable response." };
      }

      const reqId =
        (body && typeof body.request_id === "string" && body.request_id) ||
        resp.headers.get("X-Request-ID") ||
        "";
      const withReqId = (text) => (reqId ? `${text} (Request ID: ${reqId})` : text);
      const envelopeMsg = (fallback) => {
        if (body && typeof body.message === "string" && body.message.trim()) {
          return withReqId(body.message.trim());
        }
        if (body && typeof body.detail === "string" && body.detail.trim()) {
          return withReqId(body.detail.trim());
        }
        return withReqId(fallback);
      };

      if (resp.status === 422) {
        const parsed = parseFastApi422(body.detail);
        showErrors(
          "SERVER VALIDATION ERROR (HTTP 422)",
          envelopeMsg("FastAPI rejected this payload with strict schema validation:"),
          parsed
        );
        setInspector("HTTP 422 Unprocessable Entity", payload, body);
        return;
      }

      if (resp.status === 429) {
        showErrors(
          "RATE LIMIT (HTTP 429)",
          envelopeMsg("Rate limit exceeded. Wait a few seconds and try again."),
          []
        );
        setInspector("HTTP 429 Too Many Requests", payload, body);
        return;
      }

      if (resp.status === 503) {
        showErrors(
          "SERVICE WARMING UP (HTTP 503)",
          envelopeMsg("The model pipeline is still warming up. Try again shortly."),
          []
        );
        setInspector("HTTP 503 Service Unavailable", payload, body);
        setHealthState("warming", "Model Warming");
        return;
      }

      if (!resp.ok) {
        showErrors(
          `SERVER ERROR (HTTP ${resp.status})`,
          envelopeMsg(`Unexpected server error (HTTP ${resp.status}).`),
          []
        );
        setInspector(`HTTP ${resp.status} Error`, payload, body);
        return;
      }

      state.lastScoredSignature = JSON.stringify(payload);
      updateDirtyIndicator();
      renderCommitteeResult(body);
      setInspector(`HTTP 200 OK (${body.inference_ms ?? 0} ms)`, payload, body);
    } catch (_networkErr) {
      showErrors(
        "CONNECTION ERROR",
        "Could not reach the FastAPI server. Check that uvicorn is running on this host.",
        []
      );
      setHealthState("offline", "Offline");
      setInspector("Network Offline", payload, { error: "Failed to fetch /predict/committee" });
    } finally {
      state.isScoring = false;
      els.runBtn.disabled = false;
      els.runBtnLabel.textContent = "Run Prediction";
    }
  }

  /* ------------------------------------------------------------------------
     Scenario Selection & Median Reset
     ------------------------------------------------------------------------ */
  function selectPresetById(id, autoScore = true) {
    const preset = state.presets.find((p) => p.id === id);
    if (!preset) return;

    els.presetSelect.value = preset.id;
    els.presetDescription.textContent =
      preset.description || "Populated all 11 applicant features.";
    applyPayloadToForm(preset.payload);

    if (autoScore) {
      runPrediction({ forceRaw: preset.expect_validation_error });
    }
  }

  function resetToDatasetMedians() {
    const r = state.config.ranges || DEFAULT_CONFIG.ranges;
    const medianPayload = {
      no_of_dependents: r.no_of_dependents?.median ?? 3,
      education: "Graduate",
      self_employed: "No",
      income_annum: r.income_annum?.median ?? 5100000,
      loan_amount: r.loan_amount?.median ?? 14500000,
      loan_term: r.loan_term?.median ?? 10,
      cibil_score: r.cibil_score?.median ?? 600,
      residential_assets_value: r.residential_assets_value?.median ?? 5600000,
      commercial_assets_value: r.commercial_assets_value?.median ?? 3700000,
      luxury_assets_value: r.luxury_assets_value?.median ?? 14600000,
      bank_asset_value: r.bank_asset_value?.median ?? 4600000,
    };

    els.presetSelect.value = "__custom__";
    els.presetDescription.textContent =
      "Loaded dataset medians across all numeric features (Graduate, Not Self-Employed).";
    els.rawServerToggle.checked = false;
    applyPayloadToForm(medianPayload);
    runPrediction({ forceRaw: false });
  }

  /* ------------------------------------------------------------------------
     Event Wiring
     ------------------------------------------------------------------------ */
  function bindEvents() {
    els.presetSelect.addEventListener("change", () => {
      const val = els.presetSelect.value;
      if (val && val !== "__custom__") {
        selectPresetById(val, true);
      }
    });

    els.resetMedianBtn.addEventListener("click", resetToDatasetMedians);
    els.dismissErrorBtn.addEventListener("click", clearErrors);

    // Bidirectional CIBIL slider <-> input
    els.cibilRange.addEventListener("input", () => {
      els.cibilInput.value = els.cibilRange.value;
      markCustomIfEdited();
      updateCibilBadge();
      updateDirtyIndicator();
    });

    els.cibilInput.addEventListener("input", () => {
      const n = Number(els.cibilInput.value);
      if (Number.isFinite(n)) {
        els.cibilRange.value = String(clamp(n, 300, 900));
      }
      markCustomIfEdited();
      updateCibilBadge();
      updateDirtyIndicator();
    });

    // Bidirectional Loan Term slider <-> input
    els.termRange.addEventListener("input", () => {
      els.termInput.value = els.termRange.value;
      markCustomIfEdited();
      updateTermBadge();
      updateDirtyIndicator();
    });

    els.termInput.addEventListener("input", () => {
      const n = Number(els.termInput.value);
      if (Number.isFinite(n)) {
        els.termRange.value = String(clamp(n, 2, 20));
      }
      markCustomIfEdited();
      updateTermBadge();
      updateDirtyIndicator();
    });

    // Currency mode toggle (INR <-> USD)
    document.querySelectorAll('input[name="input_currency"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        if (radio.checked) {
          setInputCurrency(radio.value);
        }
      });
    });

    // Live INR + USD updates for all monetary fields
    MONEY_FIELDS.forEach((field) => {
      const input = document.getElementById(field);
      if (!input) return;
      input.addEventListener("input", () => {
        const raw = input.value.trim();
        if (raw === "") {
          state.canonicalInr[field] = null;
        } else {
          const parsed = Number(raw);
          if (Number.isFinite(parsed)) {
            state.canonicalInr[field] =
              state.inputCurrency === "USD"
                ? Math.round(parsed * getUsdRate())
                : parsed;
          }
        }
        markCustomIfEdited();
        updateMoneyReadout(field);
        if (OPTIONAL_ASSET_FIELDS.has(field)) {
          updateAssetsSummaryBadge();
        }
        if (field === "loan_amount" || field === "income_annum") {
          updateLoanToIncomePill();
        }
        updateDirtyIndicator();
      });
    });

    // Remaining profile controls
    const dependentsInput = document.getElementById("no_of_dependents");
    if (dependentsInput) {
      dependentsInput.addEventListener("input", () => {
        markCustomIfEdited();
        updateDirtyIndicator();
      });
    }

    els.form
      .querySelectorAll('input[name="education"], input[name="self_employed"]')
      .forEach((radio) => {
        radio.addEventListener("change", () => {
          markCustomIfEdited();
          updateDirtyIndicator();
        });
      });

    els.form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (!state.isScoring) {
        runPrediction();
      }
    });
  }

  function markCustomIfEdited() {
    if (els.presetSelect.value !== "__custom__") {
      els.presetSelect.value = "__custom__";
      els.presetDescription.textContent =
        "Custom applicant profile. Click Run Prediction to score your edits.";
    }
  }

  /* ------------------------------------------------------------------------
     Initialize Application
     ------------------------------------------------------------------------ */
  async function init() {
    bindEvents();
    updateAllLiveReadouts();

    await Promise.all([checkHealth(), loadConfig()]);

    if (state.presets.length > 0) {
      selectPresetById(state.presets[0].id, true);
    } else {
      runPrediction();
    }

    // Periodic calm health heartbeat (30s)
    window.setInterval(checkHealth, 30000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
