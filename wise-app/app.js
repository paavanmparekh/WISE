const state = {
  experiment: null,
  activeConfigurationId: null,
  responseIndex: 0,
  activeJob: null,
  pollTimer: null,
  online: true,
  evaluationProperty: "completeness",
  evidenceOffset: 0,
  evidenceCondition: null,
  pendingDeleteId: null,
  selectedScheme: "KGW",
  sandboxGeneration: null,
  detectorBusy: false,
  page: "home",
  compareSelected: [],
  comparison: null,
  compareProperty: "completeness",
  switchingConfiguration: false,
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const setupForm = $("#setupForm");
const kgwForm = $("#kgwForm");
const synthidForm = $("#synthidForm");
const semstampForm = $("#semstampForm");
const AVAILABLE_SCHEMES = ["KGW", "SYNTHID_TEXT", "SEMSTAMP"];
const STAGES = ["setup", "configure", "generate", "evaluate", "compare"];
const STAGE_LABELS = { setup: "Setup", configure: "Configure", generate: "Generate", evaluate: "Evaluate", compare: "Compare" };
const nameInput = $("#experimentName");
const promptSource = $("#promptSource");
const promptFile = $("#promptFile");
const saveConfigurationButton = $("#saveConfiguration");
const KGW_DEFAULTS = Object.freeze({ gamma: 0.25, delta: 2.0, zThreshold: 4.0 });
const SYNTHID_DEFAULT_KEYS = "654, 400, 836, 123, 340, 443, 597, 160, 57, 29, 590, 639, 13, 715, 468, 990, 966, 226, 324, 585, 118, 504, 421, 521, 129, 669, 732, 225, 90, 960";

function algorithmLabel(algorithm) {
  return ({ KGW: "KGW", SYNTHID_TEXT: "SynthID-Text", SEMSTAMP: "SemStamp" })[algorithm] || algorithm || "Watermark";
}

function schemeLabel(configuration = activeConfiguration()) {
  return algorithmLabel(configuration?.algorithm);
}

function configuredThreshold(configuration = activeConfiguration()) {
  if (!configuration) return 4;
  return Number(configuration.parameters[configuration.algorithm === "SYNTHID_TEXT" ? "detector_z_threshold" : "z_threshold"]);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  let payload = {};
  try { payload = await response.json(); } catch { /* handled below */ }
  if (!response.ok) {
    const error = new Error(payload.error || `Request failed (${response.status})`);
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[char]);
}

function modelLabel(modelId) {
  return modelId?.split("/").pop() || "—";
}

function formatDate(value) {
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" }).format(new Date(value));
}

function showToast(message) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  $("#toastRegion").replaceChildren(toast);
  setTimeout(() => toast.remove(), 3800);
}

function setPage(page) {
  state.page = page;
  document.body.classList.toggle("home-mode", page === "home");
  $$(".stage-page").forEach((section) => {
    const active = section.dataset.page === page;
    section.hidden = !active;
    section.classList.toggle("active", active);
  });
  $$('[data-stage]').forEach((button) => {
    const active = button.dataset.stage === page;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "step"); else button.removeAttribute("aria-current");
  });
  const titles = { home: "Experiments", setup: "Experiment Setup", configure: "Configure Watermark", generate: "Generate Responses", evaluate: `Evaluate ${schemeLabel()}`, compare: "Compare watermarks" };
  document.title = `WISE — ${titles[page]}`;
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (page === "evaluate") requestAnimationFrame(() => $("#evaluationNotebookHeading")?.focus({ preventScroll: true }));
  updateStageNavigation();
  if (page === "compare") updateCompareUI();
}

function stageAvailable(stage) {
  if (stage === "setup") return true;
  if (stage === "configure") return Boolean(state.experiment);
  if (stage === "compare") return (state.experiment?.configurations.length || 0) >= 2;
  if (stage === "generate") return Boolean(activeConfiguration());
  return stage === "evaluate" && generationReady();
}

function updateStageNavigation() {
  const index = STAGES.indexOf(state.page);
  $("#stageNavigation").hidden = index < 0;
  if (index < 0) return;
  const previous = index > 0 ? STAGES[index - 1] : "home";
  const next = STAGES[index + 1];
  $("#previousStage span").textContent = previous === "home" ? "Experiments" : STAGE_LABELS[previous];
  $("#previousStage").setAttribute("aria-label", `Go back to ${previous === "home" ? "experiments" : STAGE_LABELS[previous]}`);
  $("#stagePosition").textContent = `Step ${index + 1} of ${STAGES.length}`;
  $("#stageContext").hidden = true;
  $("#nextStage").hidden = !next;
  $("#nextStage").disabled = !next || !stageAvailable(next);
  $("#nextStage span").textContent = STAGE_LABELS[next] || "";
}

function updateWorkflow() {
  const experiment = state.experiment;
  $("#sidebarProjectName").textContent = experiment?.name || nameInput.value.trim() || "Untitled";
  const workflow = experiment?.workflow || {};
  $$('[data-stage]').forEach((button) => {
    const stage = button.dataset.stage;
    const status = workflow[stage];
    button.classList.toggle("complete", status === "complete");
    button.disabled = !stageAvailable(stage);
    const prerequisite = stage === "compare" && (experiment?.configurations.length || 0) < 2 ? " · Add two schemes to compare" : "";
    const description = `${STAGE_LABELS[stage]}${status === "complete" ? " · Complete" : status === "partial" ? " · Partially complete" : ""}${prerequisite}`;
    button.title = description;
    button.setAttribute("aria-label", description);
  });
  updateStageNavigation();
}

async function loadHome() {
  clearTimeout(state.pollTimer);
  state.experiment = null;
  state.activeConfigurationId = null;
  state.activeJob = null;
  state.selectedScheme = "KGW";
  state.sandboxGeneration = null;
  resetSandboxInputs();
  state.compareSelected = [];
  state.comparison = null;
  state.comparisonSelectionTouched = false;
  setPage("home");
  const list = $("#experimentList");
  list.innerHTML = "";
  try {
    const payload = await api("/api/experiments");
    state.online = true;
    if (!payload.experiments.length) {
      list.append($("#emptyExperimentsTemplate").content.cloneNode(true));
      return;
    }
    list.innerHTML = payload.experiments.map((experiment) => {
      const statusLabel = experiment.status === "complete" ? "Saved" : experiment.status === "generating" ? "Generating" : "In progress";
      const schemeSummary = experiment.schemes.length ? experiment.schemes.map(algorithmLabel).join(", ") : "No watermark yet";
      return `<article class="experiment-card">
        <div><h2>${escapeHtml(experiment.name)}</h2><div class="experiment-meta"><span>${escapeHtml(modelLabel(experiment.model_id))}</span><span><i></i>${experiment.prompt_count} ${experiment.prompt_count === 1 ? "prompt" : "prompts"}</span><span><i></i>${escapeHtml(schemeSummary)}</span><span><i></i>Updated ${escapeHtml(formatDate(experiment.updated_at))}</span></div></div>
        <div class="experiment-side"><span class="experiment-status ${experiment.status}">${statusLabel}</span><button class="icon-button danger-icon-button" data-delete-experiment="${experiment.id}" data-experiment-name="${escapeHtml(experiment.name)}" type="button" aria-label="Delete ${escapeHtml(experiment.name)}"><svg viewBox="0 0 24 24"><path d="M4 7h16m-10 4v6m4-6v6M9 7l1-3h4l1 3m3 0-1 14H7L6 7"/></svg></button><button class="secondary-button" data-open-experiment="${experiment.id}" type="button">Open</button></div>
      </article>`;
    }).join("");
  } catch (error) {
    state.online = false;
    list.append($("#emptyExperimentsTemplate").content.cloneNode(true));
  }
}

function resetSetupForm() {
  setupForm.reset();
  nameInput.value = "";
  promptSource.value = "c4_realnewslike";
  setupForm.elements.promptCount.value = 3;
  setupForm.elements.maxTokens.value = 100;
  setupForm.elements.temperature.value = 0.8;
  setupForm.elements.topP.value = 0.95;
  setupForm.elements.topK.value = 50;
  setupForm.elements.randomSeed.value = 42;
  updatePromptSourceUI();
  $("#setupHeading").textContent = "Create an experiment";
  $("#setupSaveState").textContent = "";
  updateWorkflow();
}

function startNewExperiment() {
  if (!state.online) {
    showToast("Start the WISE runner before creating an experiment");
    return;
  }
  state.experiment = null;
  state.activeConfigurationId = null;
  state.selectedScheme = "KGW";
  state.sandboxGeneration = null;
  resetSandboxInputs();
  resetSetupForm();
  setPage("setup");
  nameInput.focus();
}

function applySetup(experiment) {
  const setup = experiment.setup;
  nameInput.value = setup.name;
  setupForm.elements.taskType.value = setup.task;
  promptSource.value = setup.prompt_source;
  setupForm.elements.promptCount.value = setup.prompts.length;
  setupForm.elements.maxTokens.value = setup.generation.max_new_tokens;
  setupForm.elements.temperature.value = setup.generation.temperature;
  setupForm.elements.topP.value = setup.generation.top_p;
  setupForm.elements.topK.value = setup.generation.top_k ?? 50;
  setupForm.elements.randomSeed.value = setup.generation.seed;
  $("#fileField").classList.toggle("hidden", setup.prompt_source !== "custom");
  updatePromptSourceUI();
  $("#setupHeading").textContent = "Experiment setup";
  $("#modelName").textContent = modelLabel(setup.model_id);
  $("#setupSaveState").textContent = "Saved";
}

function activeConfiguration() {
  return state.experiment?.configurations.find((item) => item.id === state.activeConfigurationId) || null;
}

function activeRun() {
  const configuration = activeConfiguration();
  return [...(state.experiment?.runs || [])].reverse().find((item) =>
    item.configuration_id === state.activeConfigurationId
    && item.configuration_fingerprint === configuration?.fingerprint
  ) || null;
}

function generationReady() {
  if (!state.experiment) return false;
  const setupFingerprint = state.experiment.setup?.fingerprint;
  const configuration = activeConfiguration();
  const run = activeRun();
  return state.experiment.baseline?.status === "completed"
    && state.experiment.baseline?.setup_fingerprint === setupFingerprint
    && run?.status === "completed"
    && run?.setup_fingerprint === setupFingerprint
    && run?.configuration_fingerprint === configuration?.fingerprint;
}

function activeEvaluation() {
  return configurationEvaluation(activeConfiguration());
}

function configurationRun(configuration) {
  if (!configuration || !state.experiment) return null;
  return [...(state.experiment.runs || [])].reverse().find((item) =>
    item.configuration_id === configuration.id
    && item.configuration_fingerprint === configuration.fingerprint
    && item.setup_fingerprint === state.experiment.setup.fingerprint
    && item.status === "completed"
  ) || null;
}

function configurationEvaluation(configuration) {
  if (!configuration || !state.experiment) return null;
  const run = configurationRun(configuration);
  if (!run || state.experiment.baseline?.status !== "completed") return null;
  return [...(state.experiment.evaluations || [])].reverse().find((item) =>
    item.configuration_id === configuration.id
    && item.configuration_fingerprint === configuration.fingerprint
    && item.setup_fingerprint === state.experiment.setup.fingerprint
    && item.status !== "stale"
    && item.baseline_run_id === state.experiment.baseline.id
    && item.watermarked_run_id === run.id
  ) || null;
}

function configurationProgress(configuration) {
  const runReady = Boolean(configurationRun(configuration));
  const evaluation = configurationEvaluation(configuration);
  const statuses = evaluation?.property_status || {};
  const evaluated = ["completeness", "soundness", "quality", "robustness"]
    .filter((property) => statuses[property] === "completed").length;
  return { runReady, evaluated };
}

function renderSchemeWorkspaces() {
  if (!state.experiment) return;
  const configurations = state.experiment.configurations || [];
  const completed = configurations.filter((configuration) => configurationProgress(configuration).evaluated === 4).length;
  const readiness = configurations.length < 2
    ? "Add another watermark to prepare Compare."
    : completed >= 2
      ? `${completed} schemes ready for Compare`
      : `${completed} of ${configurations.length} schemes evaluated`;
  $$('[data-compare-readiness]').forEach((element) => { element.textContent = readiness; });
  $("#configuredSchemeCount").textContent = `${configurations.length} in this experiment`;
  $("#configuredSchemeCount").hidden = !configurations.length;
  $$('[data-scheme-workspace-list]').forEach((list) => {
    if (!configurations.length) {
      list.innerHTML = '<span class="scheme-workspace-empty">No watermark configured yet.</span>';
      return;
    }
    list.innerHTML = configurations.map((configuration) => {
      const progress = configurationProgress(configuration);
      const status = progress.evaluated === 4
        ? "Evaluation complete"
        : progress.evaluated
          ? `${progress.evaluated}/4 tests complete`
          : progress.runReady ? "Responses ready" : "Configured";
      const active = configuration.id === state.activeConfigurationId;
      const compact = list.classList.contains("segmented-control");
      const shortStatus = progress.evaluated === 4 ? "✓" : progress.evaluated ? `${progress.evaluated}/4` : "";
      return `<button class="scheme-workspace-item${active ? " active" : ""}${progress.runReady ? " generated" : ""}" data-activate-configuration="${configuration.id}" type="button" aria-pressed="${active}" aria-label="${escapeHtml(algorithmLabel(configuration.algorithm))}: ${status}${active ? ", active" : ""}" title="${escapeHtml(status)}"><strong>${escapeHtml(algorithmLabel(configuration.algorithm))}</strong><i aria-hidden="true"></i><small${compact ? ' aria-hidden="true"' : ""}>${escapeHtml(compact ? shortStatus : status)}</small></button>`;
    }).join("");
  });
  $$('[data-add-watermark]').forEach((button) => {
    button.hidden = (button.id === "evaluationAddWatermark" && configurations.length >= 2) || AVAILABLE_SCHEMES.every((algorithm) => configurations.some((item) => item.algorithm === algorithm));
    button.disabled = jobBusy() || state.switchingConfiguration;
  });
  $$('.scheme-card[data-scheme]').forEach((card) => {
    const configuration = configurations.find((item) => item.algorithm === card.dataset.scheme);
    card.classList.toggle("configured", Boolean(configuration));
    card.disabled = jobBusy() || state.switchingConfiguration;
  });
  $$('[data-activate-configuration]').forEach((button) => { button.disabled = jobBusy() || state.switchingConfiguration; });
}

function jobBusy() { return Boolean(state.activeJob && !["completed", "failed"].includes(state.activeJob.status)); }

async function activateConfiguration(configurationId, requestedStage) {
  if (!state.experiment || state.switchingConfiguration || jobBusy()) return;
  const restoreFocus = document.activeElement?.dataset.activateConfiguration === configurationId;
  state.switchingConfiguration = true;
  renderSchemeWorkspaces();
  try {
    if (configurationId !== state.activeConfigurationId) {
      state.experiment = await api(`/api/experiments/${state.experiment.id}/active-configuration`, {
        method: "PUT",
        body: JSON.stringify({ configuration_id: configurationId }),
      });
      state.activeConfigurationId = state.experiment.active_configuration_id;
    }
    state.responseIndex = 0;
    state.evaluationProperty = "completeness";
    state.evidenceOffset = 0;
    state.evidenceCondition = null;
    state.sandboxGeneration = null;
    state.comparison = null;
    $("#sandboxDetectorResult").hidden = true;
    $("#notebookEvidenceDetail").hidden = true;
    $("#sandboxDetectorInput").value = "";
    $("#sandboxDetectorPrompt").value = "";
    $("#sandboxDetectorSource").value = "custom";
    applyConfiguration(activeConfiguration());
    renderSchemeWorkspaces();
    updateWorkflow();
    updateGenerateUI();
    updateEvaluationUI();
    if (requestedStage === "evaluate" && !generationReady()) {
      showToast(`Generate ${schemeLabel()} responses before evaluation`);
      setPage("generate");
    } else if (requestedStage) {
      setPage(requestedStage);
    }
  } catch (error) {
    showToast(error.message);
  } finally {
    state.switchingConfiguration = false;
    renderSchemeWorkspaces();
    updateEvaluationContinue();
    if (restoreFocus) requestAnimationFrame(() => $(`[data-workspace-stage="${requestedStage}"] [data-activate-configuration="${configurationId}"]`)?.focus({ preventScroll: true }));
  }
}

function beginAddWatermark() {
  const configured = new Set((state.experiment?.configurations || []).map((item) => item.algorithm));
  const next = AVAILABLE_SCHEMES.find((algorithm) => !configured.has(algorithm));
  if (!next) {
    showToast("Every available watermark is already configured");
    return;
  }
  setPage("configure");
  selectScheme(next, true);
  renderSchemeWorkspaces();
}

function applyConfiguration(configuration) {
  state.selectedScheme = configuration?.algorithm || state.selectedScheme || "KGW";
  if (!configuration || configuration.algorithm === "KGW") {
    kgwForm.elements.gamma.value = KGW_DEFAULTS.gamma.toFixed(2);
    kgwForm.elements.delta.value = KGW_DEFAULTS.delta.toFixed(1);
    kgwForm.elements.zThreshold.value = KGW_DEFAULTS.zThreshold.toFixed(1);
    kgwForm.elements.hashKey.value = String(generatePrimeKey());
    if (configuration) {
      const parameters = configuration.parameters;
      kgwForm.elements.gamma.value = Number(parameters.gamma).toFixed(2);
      kgwForm.elements.delta.value = Number(parameters.delta).toFixed(1);
      kgwForm.elements.zThreshold.value = Number(parameters.z_threshold).toFixed(1);
      kgwForm.elements.hashKey.value = String(parameters.hash_key);
    }
    $("#configSaveState").textContent = configuration ? "Saved" : "";
  } else if (configuration.algorithm === "SYNTHID_TEXT") {
    const parameters = configuration.parameters;
    synthidForm.elements.ngramLength.value = parameters.ngram_len;
    synthidForm.elements.tableSize.value = parameters.sampling_table_size;
    synthidForm.elements.tableSeed.value = parameters.sampling_table_seed;
    synthidForm.elements.historySize.value = parameters.context_history_size;
    synthidForm.elements.detectorThreshold.value = Number(parameters.detector_z_threshold).toFixed(1);
    synthidForm.elements.keys.value = parameters.keys.join(", ");
    $("#synthidSaveState").textContent = "Saved";
  } else if (configuration.algorithm === "SEMSTAMP") {
    const p = configuration.parameters;
    Object.entries({ lshDim: p.lsh_dim, gamma: p.gamma, margin: p.margin, maxTrials: p.max_trials, zThreshold: p.z_threshold, hashKey: p.hash_key }).forEach(([key, value]) => { semstampForm.elements[key].value = value; });
    $("#semstampSaveState").textContent = "Saved";
  }
  selectScheme(state.selectedScheme, false);
  updateConfigurationValidity();
}

function selectScheme(algorithm, reset = true) {
  state.selectedScheme = algorithm;
  kgwForm.hidden = algorithm !== "KGW";
  synthidForm.hidden = algorithm !== "SYNTHID_TEXT";
  semstampForm.hidden = algorithm !== "SEMSTAMP";
  $$(".scheme-card[data-scheme]").forEach((card) => {
    const selected = card.dataset.scheme === algorithm;
    const configured = Boolean(state.experiment?.configurations.some((item) => item.algorithm === card.dataset.scheme));
    card.classList.toggle("selected", selected);
    card.classList.toggle("configured", configured);
    card.setAttribute("aria-pressed", String(selected));
  });
  if (reset && algorithm === "SYNTHID_TEXT") {
    synthidForm.reset();
    synthidForm.elements.keys.value = SYNTHID_DEFAULT_KEYS;
    $("#synthidSaveState").textContent = "";
  }
  if (reset && algorithm === "SEMSTAMP") {
    semstampForm.reset();
    $("#semstampSaveState").textContent = "";
  }
  if (reset && algorithm === "KGW") {
    applyConfiguration(null);
  }
  updateConfigurationValidity();
  renderSchemeWorkspaces();
}

async function openExperiment(experimentId, requestedPage = null) {
  try {
    const switchingExperiment = state.experiment?.id !== experimentId;
    const experiment = await api(`/api/experiments/${experimentId}`);
    state.experiment = experiment;
    // A fresh experiment snapshot may contain new runs or evaluations. Never
    // keep a comparison built from the previous snapshot on screen.
    state.comparison = null;
    if (switchingExperiment) {
      state.evaluationProperty = "completeness";
      state.evidenceOffset = 0;
      state.evidenceCondition = null;
      state.sandboxGeneration = null;
      resetSandboxInputs();
      state.compareSelected = [];
      state.comparison = null;
      state.comparisonSelectionTouched = false;
    }
    state.activeConfigurationId = experiment.active_configuration_id;
    state.responseIndex = 0;
    applySetup(experiment);
    applyConfiguration(activeConfiguration());
    renderSchemeWorkspaces();
    updateWorkflow();
    updateGenerateUI();
    updateEvaluationUI();
    const page = requestedPage || (experiment.configurations.length ? experiment.current_stage || "generate" : "configure");
    setPage(page);
    if (experiment.active_job_id) pollJob(experiment.active_job_id);
  } catch (error) {
    showToast(error.message);
  }
}

async function readCustomPrompts(file) {
  if (!file) throw new Error("Choose a custom prompt file.");
  const text = await file.text();
  if (file.name.toLowerCase().endsWith(".json")) {
    const parsed = JSON.parse(text);
    const rows = Array.isArray(parsed) ? parsed : parsed.prompts;
    if (!Array.isArray(rows)) throw new Error("JSON must contain an array of prompts.");
    return rows.map((item) => typeof item === "string" ? item : item.prompt || item.text).filter(Boolean);
  }
  if (file.name.toLowerCase().endsWith(".jsonl")) {
    return text.split(/\r?\n/).filter(Boolean).map((line) => {
      const item = JSON.parse(line);
      return typeof item === "string" ? item : item.prompt || item.text;
    }).filter(Boolean);
  }
  return text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
}

async function buildSetupPayload() {
  const customPrompts = promptSource.value === "custom" ? await readCustomPrompts(promptFile.files[0]) : [];
  if (customPrompts.length > 499) throw new Error("Custom prompt files can contain at most 499 prompts.");
  if (customPrompts.some((prompt) => prompt.length > 4000)) throw new Error("Each prompt can contain at most 4,000 characters.");
  return {
    name: nameInput.value.trim(),
    task: setupForm.elements.taskType.value,
    prompt_source: promptSource.value,
    prompt_count: Number(setupForm.elements.promptCount.value),
    custom_prompts: customPrompts,
    generation: {
      max_new_tokens: Number(setupForm.elements.maxTokens.value),
      temperature: Number(setupForm.elements.temperature.value),
      top_p: Number(setupForm.elements.topP.value),
      top_k: Number(setupForm.elements.topK.value),
      seed: Number(setupForm.elements.randomSeed.value),
    },
  };
}

setupForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  nameInput.closest(".field").classList.toggle("invalid", !nameInput.value.trim());
  if (!setupForm.reportValidity() || !nameInput.value.trim()) return;
  const button = event.submitter;
  button.disabled = true;
  try {
    const setup = await buildSetupPayload();
    let experiment;
    if (!state.experiment) {
      experiment = await api("/api/experiments", { method: "POST", body: JSON.stringify({ setup }) });
    } else {
      try {
        experiment = await api(`/api/experiments/${state.experiment.id}/setup`, { method: "PUT", body: JSON.stringify({ setup }) });
      } catch (error) {
        if (error.status !== 409 || !error.payload.requires_invalidation) throw error;
        const approved = window.confirm("Changing these settings will remove generated baseline and watermark responses. Continue?");
        if (!approved) return;
        experiment = await api(`/api/experiments/${state.experiment.id}/setup`, { method: "PUT", body: JSON.stringify({ setup, invalidate: true }) });
      }
    }
    state.experiment = experiment;
    state.activeConfigurationId = experiment.active_configuration_id;
    $("#setupSaveState").textContent = "Setup saved";
    applyConfiguration(activeConfiguration());
    renderSchemeWorkspaces();
    updateWorkflow();
    showToast("Setup saved");
    setPage("configure");
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
  }
});

function isSteppedValue(input) {
  if (input.value === "") return false;
  const value = Number(input.value);
  const min = Number(input.min);
  const max = Number(input.max);
  const step = Number(input.step);
  return Number.isFinite(value) && value >= min && value <= max && Math.abs((value - min) / step - Math.round((value - min) / step)) < 1e-7;
}

function isKgwConfigurationValid() {
  const key = kgwForm.elements.hashKey.value;
  return [kgwForm.elements.gamma, kgwForm.elements.delta, kgwForm.elements.zThreshold].every(isSteppedValue)
    && /^[1-9][0-9]*$/.test(key) && Number(key) <= 2_147_483_647;
}

function synthidKeys() {
  return synthidForm.elements.keys.value.split(/[\s,]+/).filter(Boolean);
}

function isSynthidConfigurationValid() {
  const keys = synthidKeys();
  const keyValues = keys.map(Number);
  const tableSize = Number(synthidForm.elements.tableSize.value);
  return [synthidForm.elements.ngramLength, synthidForm.elements.tableSize, synthidForm.elements.tableSeed, synthidForm.elements.historySize, synthidForm.elements.detectorThreshold].every(isSteppedValue)
    && (tableSize & (tableSize - 1)) === 0
    && keys.length >= 1 && keys.length <= 64
    && keys.every((key) => /^\d+$/.test(key))
    && keyValues.every((key) => key <= 2_147_483_647)
    && new Set(keys).size === keys.length;
}

function isConfigurationValid() {
  return state.selectedScheme === "SEMSTAMP" ? isSemstampConfigurationValid() : state.selectedScheme === "SYNTHID_TEXT" ? isSynthidConfigurationValid() : isKgwConfigurationValid();
}

function isSemstampConfigurationValid() {
  return $$('input', semstampForm).every(isSteppedValue)
    && Number.isInteger(Number(semstampForm.elements.gamma.value) * 2 ** Number(semstampForm.elements.lshDim.value));
}

function updateConfigurationValidity() {
  const current = activeConfiguration();
  const locked = current?.algorithm === state.selectedScheme && Boolean(configurationRun(current));
  const selectedForm = state.selectedScheme === "SEMSTAMP" ? semstampForm : state.selectedScheme === "SYNTHID_TEXT" ? synthidForm : kgwForm;
  $$("input, textarea, button[data-step], #generateKey", selectedForm).forEach((control) => { control.disabled = locked; });
  const button = $('button[type="submit"]', selectedForm);
  button.disabled = jobBusy() || (!locked && !isConfigurationValid());
  button.innerHTML = `${locked ? "Continue to Generate" : "Save configuration"} <svg viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></svg>`;
  if (locked) {
    const saveState = state.selectedScheme === "SEMSTAMP" ? $("#semstampSaveState") : state.selectedScheme === "SYNTHID_TEXT" ? $("#synthidSaveState") : $("#configSaveState");
    saveState.textContent = "These settings were used for the saved responses.";
  }
}

function snapInput(input) {
  if (input.value === "") return;
  const min = Number(input.min);
  const max = Number(input.max);
  const step = Number(input.step);
  const decimals = (input.step.split(".")[1] || "").length;
  const value = Math.min(max, Math.max(min, Number(input.value)));
  input.value = (min + Math.round((value - min) / step) * step).toFixed(decimals);
}

$$('.stepper input').forEach((input) => {
  input.addEventListener("keydown", (event) => {
    if (["e", "E", "+", "-"].includes(event.key)) event.preventDefault();
  });
  input.addEventListener("blur", () => {
    snapInput(input);
    input.closest(".config-field").classList.toggle("invalid", input.value !== "" && !isSteppedValue(input));
    updateConfigurationValidity();
  });
});

$$('.stepper button[data-step]').forEach((button) => button.addEventListener("click", () => {
  const input = $("input", button.closest(".stepper"));
  if (input.value === "") input.value = input.min;
  else button.dataset.step === "up" ? input.stepUp() : input.stepDown();
  snapInput(input);
  input.dispatchEvent(new Event("input", { bubbles: true }));
}));

kgwForm.addEventListener("input", (event) => {
  if (event.target === kgwForm.elements.hashKey) {
    event.target.value = event.target.value.replace(/\D/g, "");
    if (Number(event.target.value) > 2_147_483_647) event.target.value = "2147483647";
  }
  event.target.closest(".config-field")?.classList.remove("invalid");
  $("#configSaveState").textContent = "Unsaved changes";
  updateConfigurationValidity();
});

function modularPower(base, exponent, modulus) {
  let result = 1n;
  let current = base % modulus;
  let power = exponent;
  while (power > 0n) {
    if (power & 1n) result = (result * current) % modulus;
    current = (current * current) % modulus;
    power >>= 1n;
  }
  return result;
}

function isPrime32(value) {
  const n = BigInt(value);
  if (n < 2n) return false;
  for (const prime of [2n, 3n, 5n, 7n, 11n, 13n, 17n, 19n, 23n, 29n, 31n, 37n]) {
    if (n === prime) return true;
    if (n % prime === 0n) return false;
  }
  let d = n - 1n;
  let shifts = 0;
  while (d % 2n === 0n) { d /= 2n; shifts += 1; }
  for (const base of [2n, 3n, 5n, 7n, 11n]) {
    if (base >= n) continue;
    let x = modularPower(base, d, n);
    if (x === 1n || x === n - 1n) continue;
    let composite = true;
    for (let round = 1; round < shifts; round += 1) {
      x = (x * x) % n;
      if (x === n - 1n) { composite = false; break; }
    }
    if (composite) return false;
  }
  return true;
}

function generatePrimeKey() {
  const random = new Uint32Array(1);
  do {
    crypto.getRandomValues(random);
    random[0] = (random[0] & 0x7fffffff) | 1;
  } while (random[0] < 100_000_000 || !isPrime32(random[0]));
  return random[0];
}

$("#generateKey").addEventListener("click", () => {
  kgwForm.elements.hashKey.value = String(generatePrimeKey());
  kgwForm.elements.hashKey.dispatchEvent(new Event("input", { bubbles: true }));
  showToast("Watermark key generated");
});

$("#toggleKey").addEventListener("click", (event) => {
  const input = kgwForm.elements.hashKey;
  const reveal = input.type === "password";
  input.type = reveal ? "text" : "password";
  event.currentTarget.setAttribute("aria-label", reveal ? "Hide watermark key" : "Show watermark key");
});

function buildKgwParameters() {
  return {
    gamma: Number(kgwForm.elements.gamma.value),
    delta: Number(kgwForm.elements.delta.value),
    z_threshold: Number(kgwForm.elements.zThreshold.value),
    hash_key: Number(kgwForm.elements.hashKey.value),
  };
}

function buildSynthidParameters() {
  return {
    ngram_len: Number(synthidForm.elements.ngramLength.value),
    keys: synthidKeys().map(Number),
    sampling_table_size: Number(synthidForm.elements.tableSize.value),
    sampling_table_seed: Number(synthidForm.elements.tableSeed.value),
    context_history_size: Number(synthidForm.elements.historySize.value),
    detector_z_threshold: Number(synthidForm.elements.detectorThreshold.value),
  };
}

async function saveWatermarkConfiguration(algorithm, parameters, button) {
  button.disabled = true;
  try {
    const existing = state.experiment.configurations.find((item) => item.algorithm === algorithm) || null;
    const editable = existing && !configurationRun(existing);
    if (existing && !editable) { updateGenerateUI(); setPage("generate"); return; }
    const path = editable
      ? `/api/experiments/${state.experiment.id}/configurations/${existing.id}`
      : `/api/experiments/${state.experiment.id}/configurations`;
    state.experiment = await api(path, {
      method: editable ? "PUT" : "POST",
      body: JSON.stringify({ algorithm, parameters }),
    });
    state.activeConfigurationId = state.experiment.active_configuration_id;
    applyConfiguration(activeConfiguration());
    renderSchemeWorkspaces();
    updateWorkflow();
    updateGenerateUI();
    showToast(`${schemeLabel()} configuration saved`);
    setPage("generate");
  } catch (error) {
    showToast(error.message);
  } finally {
    updateConfigurationValidity();
  }
}

kgwForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!isKgwConfigurationValid()) {
    $$(".config-field", kgwForm).forEach((field) => field.classList.add("invalid"));
    showToast("Choose valid values for every KGW parameter");
    return;
  }
  await saveWatermarkConfiguration("KGW", buildKgwParameters(), event.submitter);
});

synthidForm.addEventListener("input", (event) => {
  event.target.closest(".config-field")?.classList.remove("invalid");
  $("#synthidSaveState").textContent = "Unsaved changes";
  updateConfigurationValidity();
});

synthidForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!isSynthidConfigurationValid()) {
    $$(".config-field", synthidForm).forEach((field) => field.classList.add("invalid"));
    showToast("Choose valid values for every SynthID-Text parameter");
    return;
  }
  await saveWatermarkConfiguration("SYNTHID_TEXT", buildSynthidParameters(), event.submitter);
});

semstampForm.addEventListener("input", () => {
  $("#semstampSaveState").textContent = "Unsaved changes";
  updateConfigurationValidity();
});
semstampForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!isSemstampConfigurationValid()) { semstampForm.reportValidity(); showToast("Use the displayed ranges and a ratio that selects a whole number of hash regions."); return; }
  const f = semstampForm.elements;
  await saveWatermarkConfiguration("SEMSTAMP", { lsh_dim: Number(f.lshDim.value), gamma: Number(f.gamma.value), margin: Number(f.margin.value), max_trials: Number(f.maxTrials.value), z_threshold: Number(f.zThreshold.value), hash_key: Number(f.hashKey.value) }, event.submitter);
});

$$(".scheme-card[data-scheme]").forEach((card) => card.addEventListener("click", () => {
  const existing = state.experiment?.configurations.find((item) => item.algorithm === card.dataset.scheme);
  if (existing) activateConfiguration(existing.id, "configure");
  else selectScheme(card.dataset.scheme);
}));

document.addEventListener("click", (event) => {
  const configurationButton = event.target.closest("[data-activate-configuration]");
  if (configurationButton) {
    const stage = configurationButton.closest("[data-workspace-stage]")?.dataset.workspaceStage;
    activateConfiguration(configurationButton.dataset.activateConfiguration, stage);
    return;
  }
  if (event.target.closest("[data-add-watermark]")) beginAddWatermark();
});

function setProgress(kind, job) {
  const progress = $(`#${kind}Progress`);
  const status = $(`#${kind === "baseline" ? "baselineStatus" : "watermarkStatus"}`);
  if (!job || job.status === "completed" || job.status === "failed") {
    progress.hidden = true;
    return;
  }
  progress.hidden = false;
  const percentage = job.total_items ? (job.completed_items / job.total_items) * 100 : 4;
  $("i", progress).style.width = `${Math.max(4, percentage)}%`;
  status.textContent = job.status === "loading_model" ? "Loading model" : job.message;
  status.className = "status-badge running";
}

function updateGenerateUI() {
  if (!state.experiment) return;
  renderSchemeWorkspaces();
  const experiment = state.experiment;
  const configuration = activeConfiguration();
  const run = activeRun();
  const setupFingerprint = experiment.setup.fingerprint;
  const baselineStale = experiment.baseline?.status === "stale" || (experiment.baseline?.status === "completed" && experiment.baseline.setup_fingerprint !== setupFingerprint);
  const runStale = run?.status === "stale" || (run?.status === "completed" && run.setup_fingerprint !== setupFingerprint);
  const baselineReady = experiment.baseline?.status === "completed" && !baselineStale;
  const runReady = run?.status === "completed" && !runStale;
  const busy = Boolean(state.activeJob && !["completed", "failed"].includes(state.activeJob.status));
  const count = experiment.setup.prompts.length;
  const label = schemeLabel(configuration);
  const generationError = configuration?.generation_error || experiment.baseline?.generation_error;
  $("#generationError").hidden = busy || !generationError;
  if (generationError) $("#generationError").textContent = generationError.startsWith("Generation was stopped") ? "Generation was stopped. Generate again to restart." : `Generation failed: ${generationError} Retry generation to try again.`;

  $("#baselineModel").textContent = modelLabel(experiment.setup.model_id);
  $("#baselinePromptCount").textContent = count;
  $("#watermarkPromptCount").textContent = count;
  $("#baselineStatus").textContent = baselineReady ? "Generated" : baselineStale ? "Needs regeneration" : "Not generated";
  $("#baselineStatus").className = `status-badge${baselineReady ? " complete" : ""}`;
  $("#watermarkStatus").textContent = runReady ? "Generated" : runStale ? "Needs regeneration" : "Not generated";
  $("#watermarkStatus").className = `status-badge${runReady ? " complete" : ""}`;
  $("#runBaseline").disabled = baselineReady || busy;
  $("#runBaseline").innerHTML = baselineReady ? "Baseline ready <svg viewBox=\"0 0 24 24\"><path d=\"m6 12 4 4 8-8\"/></svg>" : `${baselineStale ? "Regenerate" : "Generate"} baseline <svg viewBox=\"0 0 24 24\"><path d=\"m9 18 6-6-6-6\"/></svg>`;
  $("#runWatermarked").disabled = !baselineReady || runReady || busy || !configuration;
  $("#watermarkRunTitle").textContent = `${label} responses`;
  $("#watermarkRunDescription").textContent = `With ${label} watermarking.`;
  $(".response-pair > article:nth-child(2) header span").textContent = label;
  $(".completion-card strong").textContent = baselineReady && runReady ? "Responses ready" : busy ? "Generating responses" : "Generation";
  $(".completion-card p").textContent = baselineReady && runReady ? `${count} ${count === 1 ? "response pair" : "response pairs"}` : !baselineReady ? "Baseline responses have not been generated." : `${label} responses have not been generated.`;
  $("#runWatermarked").innerHTML = runReady ? `${label} responses ready <svg viewBox=\"0 0 24 24\"><path d=\"m6 12 4 4 8-8\"/></svg>` : `Generate ${label} responses <svg viewBox=\"0 0 24 24\"><path d=\"m9 18 6-6-6-6\"/></svg>`;
  $("#completeExperiment").disabled = busy || Boolean(state.savingExperiment);
  $("#goToEvaluate").disabled = !baselineReady || !runReady || busy;
  if (configuration) {
    const p = configuration.parameters;
    $("#kgwRunSummary").textContent = configuration.algorithm === "SEMSTAMP"
      ? `${p.lsh_dim} dimensions · ratio ${p.gamma} · margin ${p.margin}`
      : configuration.algorithm === "SYNTHID_TEXT"
      ? `${p.keys.length} depths · ${p.ngram_len}-gram · z ${Number(p.detector_z_threshold).toFixed(1)}`
      : `γ ${Number(p.gamma).toFixed(2)} · δ ${Number(p.delta).toFixed(1)} · z ${Number(p.z_threshold).toFixed(1)}`;
  } else {
    $("#kgwRunSummary").textContent = "Configuration required";
  }
  if (configuration?.algorithm === "SEMSTAMP") $("#watermarkRunDescription").textContent = "Each sentence may need several attempts. Progress shows the current attempt.";
  setProgress("baseline", state.activeJob?.kind === "baseline" ? state.activeJob : null);
  setProgress("watermark", state.activeJob?.kind === "watermarked" ? state.activeJob : null);
  renderResponsePair();
  updateWorkflow();
}

function renderResponsePair() {
  const baselineRun = state.experiment?.baseline;
  const watermarkRun = activeRun();
  const baseline = baselineRun?.status === "completed" ? baselineRun.responses || [] : [];
  const watermarked = watermarkRun?.status === "completed" ? watermarkRun.responses || [] : [];
  const total = Math.max(baseline.length, watermarked.length);
  state.responseIndex = total ? Math.min(state.responseIndex, total - 1) : 0;
  const baselineItem = baseline[state.responseIndex];
  const watermarkedItem = watermarked[state.responseIndex];
  const prompt = baselineItem?.prompt || watermarkedItem?.prompt;
  $("#responsePosition").textContent = total ? `${state.responseIndex + 1} of ${total}` : "0 of 0";
  $("#previousResponse").disabled = state.responseIndex <= 0;
  $("#nextResponse").disabled = !total || state.responseIndex >= total - 1;
  $("#responsePrompt").textContent = prompt || "No responses generated.";
  $("#baselineResponse").innerHTML = baselineItem ? escapeHtml(baselineItem.continuation) : "<p>No baseline response yet.</p>";
  $("#watermarkResponse").innerHTML = watermarkedItem ? escapeHtml(watermarkedItem.continuation) : `<p>No ${escapeHtml(schemeLabel())} response yet.</p>`;
  $("#baselineTokenCount").textContent = baselineItem ? `Unwatermarked · ${baselineItem.token_count} tokens` : "Unwatermarked";
  $("#watermarkTokenCount").textContent = watermarkedItem ? `Watermarked · ${watermarkedItem.token_count} tokens` : "Watermarked";
}

async function startGeneration(kind) {
  $("#generationError").hidden = true;
  try {
    const payload = { kind };
    if (kind === "watermarked") payload.configuration_id = state.activeConfigurationId;
    const job = await api(`/api/experiments/${state.experiment.id}/runs`, { method: "POST", body: JSON.stringify(payload) });
    state.activeJob = job;
    updateGenerateUI();
    pollJob(job.id);
  } catch (error) {
    $("#generationError").hidden = false;
    $("#generationError").textContent = `Could not start generation: ${error.message}`;
  }
}

async function pollJob(jobId) {
  clearTimeout(state.pollTimer);
  try {
    state.activeJob = await api(`/api/jobs/${jobId}`);
    if (state.activeJob.kind === "evaluation") updateEvaluationProgress(state.activeJob);
    else if (state.activeJob.kind === "test_bench_generation") updateSandboxUI();
    else updateGenerateUI();
    if (["queued", "loading_model", "running"].includes(state.activeJob.status)) {
      state.pollTimer = setTimeout(() => pollJob(jobId), 700);
      return;
    }
    if (state.activeJob.status === "failed") {
      showToast(`${state.activeJob.kind === "evaluation" ? "Evaluation" : state.activeJob.kind === "test_bench_generation" ? "Test Bench" : "Generation"} failed: ${state.activeJob.message}`);
    } else {
      showToast(state.activeJob.kind === "baseline" ? "Baseline generation complete" : state.activeJob.kind === "evaluation" ? "Evaluation complete" : state.activeJob.kind === "test_bench_generation" ? "Test Bench pair ready" : `${schemeLabel()} generation complete`);
    }
    const experimentId = state.experiment.id;
    const completedKind = state.activeJob.kind;
    const generationFailed = state.activeJob.status === "failed" && ["baseline", "watermarked"].includes(completedKind);
    if (completedKind === "test_bench_generation") {
      if (state.activeJob.status === "completed") state.sandboxGeneration = state.activeJob.result;
      state.activeJob = null;
      updateSandboxUI();
      return;
    }
    state.activeJob = null;
    await openExperiment(experimentId, generationFailed || completedKind === "baseline" ? "generate" : "evaluate");
  } catch (error) {
    showToast(error.message);
  }
}

function selectedAttacks() {
  return $$('input[name="evaluationAttack"]:checked').map((input) => input.value);
}

function updateEvaluationPlan() {
  const attacks = selectedAttacks();
  const count = state.experiment?.setup.prompts.length || 0;
  $("#evaluationWorkSummary").textContent = attacks.length
    ? `${count} matched pairs · ${attacks.length} ${attacks.length === 1 ? "attack" : "attacks"} · 10%, 20%, and 30% strength`
    : "Select at least one robustness attack.";
  $("#runEvaluation").disabled = !generationReady() || !attacks.length || Boolean(state.activeJob);
}

function updateEvaluationProgress(job) {
  const box = $("#evaluationProgress");
  if (!job || ["completed", "failed"].includes(job.status)) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const percent = job.total_items ? Math.round(job.completed_items / job.total_items * 100) : 0;
  $("#evaluationProgressMessage").textContent = job.status === "loading_model" ? "Loading evaluator" : job.message;
  $("#evaluationProgressCount").textContent = `${percent}%`;
  $("i", box).style.width = `${Math.max(3, percent)}%`;
  $("#runEvaluation").disabled = true;
}

function formatPercent(value, digits = 0) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function formatSignedPercent(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const number = Number(value);
  return `${number > 0 ? "+" : ""}${number.toFixed(1)}%`;
}

function formatPValue(value) {
  const number = Number(value);
  return number < 0.001 ? number.toExponential(1) : number.toFixed(3);
}

function sampleRows(samples, threshold) {
  return samples.map((sample, index) => {
    const detected = sample.z_score >= threshold;
    return `<tr><th scope="row">${index + 1}</th><td>${sample.green_count} / ${sample.scored_token_count}</td><td>${formatPercent(sample.green_fraction, 1)}</td><td>${sample.z_score.toFixed(2)}</td><td>${formatPValue(sample.p_value)}</td><td><span class="decision ${detected ? "detected" : "not-detected"}">${detected ? "Detected" : "Not detected"}</span></td></tr>`;
  }).join("");
}

function renderScorePlot(element, samples, threshold) {
  const scores = samples.map((sample) => Number(sample.z_score));
  const minimum = Math.min(-2, ...scores, threshold) - 0.5;
  const maximum = Math.max(6, ...scores, threshold) + 0.5;
  const position = (value) => Math.max(1, Math.min(99, (value - minimum) / (maximum - minimum) * 100));
  element.dataset.minimum = minimum;
  element.dataset.maximum = maximum;
  element.innerHTML = `<div class="plot-axis"><span>${minimum.toFixed(1)}</span><span>z-score</span><span>${maximum.toFixed(1)}</span></div><div class="plot-track"><i class="threshold-line" style="left:${position(threshold)}%"><b>z ${threshold.toFixed(1)}</b></i>${samples.map((sample, index) => `<button type="button" class="score-dot ${sample.z_score >= threshold ? "detected" : "not-detected"}" style="left:${position(sample.z_score)}%;top:${18 + (index % 3) * 25}%" aria-label="Response ${index + 1}, z-score ${sample.z_score.toFixed(2)}"><span>${index + 1}</span></button>`).join("")}</div>`;
}

function conditionLabel(value) {
  return ({ random_token_substitution: "Token substitution", random_token_deletion: "Token deletion", random_synonym_substitution: "Synonym substitution" })[value] || value;
}

function renderAttackInspector(condition) {
  const sample = condition.samples[0];
  const runResponse = activeRun()?.responses.find((item) => item.prompt_id === sample.prompt_id);
  $("#attackInspector").innerHTML = `<div class="inspector-heading"><div><span>${escapeHtml(conditionLabel(condition.attack))} · ${formatPercent(condition.rate)}</span><strong>Response 1</strong></div><div><b>z ${condition.samples[0].z_score.toFixed(2)}</b><small>${condition.samples[0].is_watermarked ? "Watermark retained" : "Watermark lost"}</small></div></div><div class="inspector-text"><article><span>Before</span><p>${escapeHtml(runResponse?.continuation || "")}</p></article><article><span>After · ${sample.changed_positions.length} token edits</span><p>${escapeHtml(sample.attacked_text)}</p></article></div><small class="provenance">Deterministic seed ${sample.seed} · actual edit rate ${formatPercent(sample.actual_rate, 1)} · ${sample.scored_token_count} scored events</small>`;
}

function renderRobustness(evaluation) {
  const conditions = evaluation.results.robustness.conditions;
  const attacks = [...new Set(conditions.map((condition) => condition.attack))];
  $("#robustnessTable").innerHTML = attacks.map((attack) => {
    const cells = [0.1, 0.2, 0.3].map((rate) => {
      const index = conditions.findIndex((condition) => condition.attack === attack && condition.rate === rate);
      if (index < 0) return "<td>Not run</td>";
      const condition = conditions[index];
      const summary = condition.summary;
      return `<td><button type="button" data-condition="${index}"><strong>${summary.detected_count}/${summary.sample_count}</strong><small>retained · median z ${summary.median_z.toFixed(1)}</small></button></td>`;
    }).join("");
    return `<tr><th scope="row">${escapeHtml(conditionLabel(attack))}</th>${cells}</tr>`;
  }).join("");
  const worst = [...conditions].sort((a, b) => a.summary.detection_rate - b.summary.detection_rate || b.rate - a.rate)[0];
  const totalRetained = conditions.reduce((sum, item) => sum + item.summary.detected_count, 0);
  const totalAttacked = conditions.reduce((sum, item) => sum + item.summary.sample_count, 0);
  $("#robustnessAnswer").textContent = `${totalRetained} of ${totalAttacked} retained`;
  $("#robustnessDetail").textContent = `Most sensitive: ${conditionLabel(worst.attack).toLowerCase()} at ${formatPercent(worst.rate)}`;
  if (conditions[0]) renderAttackInspector(conditions[0]);
}

function renderQuality(evaluation) {
  const quality = evaluation.results.quality;
  const summary = quality.summary;
  $("#baselinePpl").textContent = summary.baseline_perplexity.toFixed(1);
  $("#watermarkPpl").textContent = summary.watermarked_perplexity.toFixed(1);
  $("#pplChange").textContent = formatSignedPercent(summary.perplexity_change_percent);
  const diversityDelta = (summary.watermarked_distinct_2 - summary.baseline_distinct_2) * 100;
  $("#diversityChange").textContent = `${diversityDelta > 0 ? "+" : ""}${diversityDelta.toFixed(1)} points`;
  $("#qualityAnswer").textContent = `${formatSignedPercent(summary.perplexity_change_percent)} perplexity`;
  $("#qualityDetail").textContent = `Baseline ${summary.baseline_perplexity.toFixed(1)} → KGW ${summary.watermarked_perplexity.toFixed(1)}`;
  const maximum = Math.max(...quality.samples.flatMap((item) => [item.baseline_perplexity, item.watermarked_perplexity]), 1);
  $("#qualityPairs").innerHTML = quality.samples.map((item, index) => `<div class="quality-pair"><span>Response ${index + 1}</span><div><i class="baseline-bar" style="width:${item.baseline_perplexity / maximum * 100}%"></i><b>${item.baseline_perplexity.toFixed(1)}</b></div><div><i class="watermark-bar" style="width:${item.watermarked_perplexity / maximum * 100}%"></i><b>${item.watermarked_perplexity.toFixed(1)}</b></div></div>`).join("");
}

function renderThresholdPreview(evaluation) {
  const threshold = Number($("#thresholdPreview").value);
  $("#thresholdPreviewValue").textContent = `z = ${threshold.toFixed(1)}`;
  const detection = evaluation.results.detection.samples;
  const soundness = evaluation.results.soundness.samples;
  const attacked = evaluation.results.robustness.conditions.flatMap((condition) => condition.samples);
  $("#lensDetected").textContent = `${detection.filter((sample) => sample.z_score >= threshold).length}/${detection.length}`;
  $("#lensRobust").textContent = `${attacked.filter((sample) => sample.z_score >= threshold).length}/${attacked.length}`;
  $("#lensFalsePositive").textContent = `${soundness.filter((sample) => sample.z_score >= threshold).length}/${soundness.length}`;
  renderScorePlot($("#detectionPlot"), detection, threshold);
  renderScorePlot($("#soundnessPlot"), soundness, threshold);
  $("#detectionTable").innerHTML = sampleRows(detection, threshold);
  $("#soundnessTable").innerHTML = sampleRows(soundness, threshold);
}

function renderEvaluation(evaluation) {
  const results = evaluation.results;
  const configuredThreshold = Number(activeConfiguration().parameters.z_threshold);
  $("#thresholdPreview").value = configuredThreshold;
  const detection = results.detection.summary;
  $("#detectionAnswer").textContent = `${detection.detected_count} of ${detection.sample_count} detected`;
  $("#detectionDetail").textContent = `Median z ${detection.median_z.toFixed(2)} · threshold ${configuredThreshold.toFixed(1)}`;
  const soundness = results.soundness.summary;
  $("#soundnessAnswer").textContent = `${soundness.false_positive_count} of ${soundness.sample_count} false alarms`;
  $("#soundnessDetail").textContent = "Observed on this sample";
  renderRobustness(evaluation);
  renderQuality(evaluation);
  renderThresholdPreview(evaluation);
  $("#evaluationResults").hidden = false;
  $("#evaluationPlan").classList.add("has-results");
}

function updateEvaluationUI() {
  if (!state.experiment) return;
  const configuration = activeConfiguration();
  const parameters = configuration?.parameters;
  $("#evaluationContext").textContent = parameters ? `KGW · γ ${Number(parameters.gamma).toFixed(2)} · δ ${Number(parameters.delta).toFixed(1)} · z ${Number(parameters.z_threshold).toFixed(1)} · ${state.experiment.setup.prompts.length} matched responses` : "KGW configuration required";
  updateEvaluationPlan();
  const evaluation = activeEvaluation();
  if (evaluation?.status === "completed" && evaluation.setup_fingerprint === state.experiment.setup.fingerprint && evaluation.configuration_fingerprint === configuration?.fingerprint) {
    renderEvaluation(evaluation);
  } else {
    $("#evaluationResults").hidden = true;
    $("#evaluationPlan").classList.remove("has-results");
  }
}

async function startEvaluation() {
  const button = $("#runEvaluation");
  button.disabled = true;
  try {
    const job = await api(`/api/experiments/${state.experiment.id}/evaluations`, {
      method: "POST",
      body: JSON.stringify({ configuration_id: state.activeConfigurationId, attacks: selectedAttacks(), rates: [0.1, 0.2, 0.3] }),
    });
    state.activeJob = job;
    updateEvaluationProgress(job);
    pollJob(job.id);
  } catch (error) {
    showToast(error.message);
    updateEvaluationPlan();
  }
}

const EVALUATION_PROPERTIES = [
  { id: "completeness", title: "Completeness", heading: "Watermark detection", question: "How often the detector recognizes watermarked responses. Higher detection is better.", method: "Runs the saved scheme detector on every watermarked response with the configured key and threshold." },
  { id: "soundness", title: "Soundness", heading: "False alarms", question: "How often the detector flags the shared unwatermarked baseline. Lower false-positive rates are better.", method: "Applies the same detector and threshold to the shared baseline response set." },
  { id: "quality", title: "Quality", heading: "Text quality impact", question: "Perplexity and lexical variety relative to the shared baseline. These are proxies for quality.", method: "Compares prompt-conditioned perplexity and lexical diversity for matched baseline and watermarked responses. Perplexity is a fluency proxy, not a complete quality score." },
  { id: "robustness", title: "Robustness", heading: "Detection after attacks", question: "How often the watermark survives controlled text edits. Inspect each attack and strength.", method: "Applies the selected edits and reruns the detector. Token attacks count tokenizer tokens; synonym substitution counts words. Actual edit rates are reported. WordNet synonyms can change meaning in context." },
  { id: "sandbox", title: "Test bench", question: "How does the active pipeline behave on text you choose?", method: "Exploratory only. These checks do not alter the saved benchmark evidence." },
];

function propertyDefinition(property = state.evaluationProperty) {
  return EVALUATION_PROPERTIES.find((item) => item.id === property) || EVALUATION_PROPERTIES[0];
}

function propertyResult(evaluation, property = state.evaluationProperty) {
  if (!evaluation) return null;
  const key = property === "completeness" ? "detection" : property;
  return evaluation.results?.[key] || null;
}

function propertyStatus(evaluation, property = state.evaluationProperty) {
  if (property === "sandbox") return "ready";
  if (!evaluation) return "not_started";
  return evaluation.property_status?.[property] || (propertyResult(evaluation, property) ? "completed" : "not_started");
}

function selectedNotebookAttacks() {
  return $$('input[name="notebookAttack"]:checked').map((input) => input.value);
}

function renderHistogram(histogram, threshold = null) {
  const counts = histogram?.counts || [];
  if (!counts.length || !counts.some((count) => count > 0)) return '<div class="empty-distribution">No scorable responses. More text may be needed.</div>';
  const maximum = Math.max(...counts, 1);
  const minimumValue = Number(histogram.minimum);
  const maximumValue = Number(histogram.maximum);
  if (maximumValue === minimumValue) {
    const total = counts.reduce((sum, count) => sum + count, 0);
    return `<div class="single-score-summary"><strong>${total === 1 ? "1 scorable response" : `All ${total} scorable responses`} at z = ${minimumValue.toFixed(2)}</strong><span>${threshold === null ? "There is no score variation to plot." : `Detection threshold: z = ${Number(threshold).toFixed(1)}. ${minimumValue >= threshold ? "At or above" : "Below"} the threshold.`}</span></div>`;
  }
  const thresholdPosition = threshold === null || threshold < minimumValue || threshold > maximumValue ? null : (threshold - minimumValue) / (maximumValue - minimumValue) * 100;
  return `<div class="histogram-bars">${counts.map((count, index) => `<i style="height:${Math.max(4, count / maximum * 100)}%"><span>${count}</span></i>`).join("")}${thresholdPosition === null ? "" : `<b class="histogram-threshold" style="left:${thresholdPosition}%"><span>z ${Number(threshold).toFixed(1)}</span></b>`}</div><div class="histogram-axis"><span>${minimumValue.toFixed(1)}</span><span>${maximumValue.toFixed(1)}</span></div>`;
}

function metricCard(label, value, detail = "") {
  return `<div><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong>${detail ? `<small>${escapeHtml(detail)}</small>` : ""}</div>`;
}

function renderRobustnessMatrix(result) {
  const conditions = result.conditions || [];
  const attacks = [...new Set(conditions.map((condition) => condition.attack))];
  $("#notebookRobustnessTable").innerHTML = attacks.map((attack) => {
    const cells = [0.1, 0.2, 0.3].map((rate) => {
      const condition = conditions.find((item) => item.attack === attack && item.rate === rate);
      if (!condition) return "<td>Not run</td>";
      const active = state.evidenceCondition?.attack === attack && state.evidenceCondition?.rate === rate;
      const summary = condition.summary;
      const scorable = summary.scorable_count ?? summary.sample_count;
      return `<td><button type="button" class="${active ? "selected" : ""}" data-notebook-attack="${attack}" data-notebook-rate="${rate}"><strong>${scorable ? `${summary.detected_count}/${scorable}` : "Not enough sentences"}</strong><small>${formatPercent(summary.detection_rate)} retained · ${summary.insufficient_evidence_count || 0} unscorable</small><small>${formatPercent(summary.actual_edit_rate, 1)} ${summary.edit_unit || "tokens"} changed</small></button></td>`;
    }).join("");
    return `<tr><th scope="row">${escapeHtml(conditionLabel(attack))}</th>${cells}</tr>`;
  }).join("");
  if (!state.evidenceCondition && conditions[0]) state.evidenceCondition = { attack: conditions[0].attack, rate: conditions[0].rate };
}

function renderNotebookResult(evaluation) {
  const property = state.evaluationProperty;
  const result = propertyResult(evaluation, property);
  if (!result || propertyStatus(evaluation, property) !== "completed") { $("#notebookResults").hidden = true; return; }
  const summary = result.summary;
  $("#notebookResults").hidden = false;
  $("#notebookRobustnessMatrix").hidden = property !== "robustness";
  $("#notebookDistribution").hidden = property === "robustness";
  $("#notebookQualityComparison").hidden = property !== "quality";
  $("#notebookThresholdLab").hidden = true;
  const threshold = configuredThreshold();
  const label = schemeLabel();
  const scorable = summary?.scorable_count ?? summary?.sample_count ?? 0;
  const unscorable = summary?.insufficient_evidence_count || 0;
  const interval = summary?.wilson_95 ? `${formatPercent(summary.wilson_95[0], 1)}–${formatPercent(summary.wilson_95[1], 1)} Wilson 95% interval` : "No confidence interval available";

  if (property === "completeness") {
    $("#notebookFinding").textContent = scorable ? `${summary.detected_count} of ${scorable} scorable watermarked responses were detected.` : "Not enough sentences to score detection. Generate longer responses.";
    $("#notebookMetrics").innerHTML = metricCard("Detection rate", formatPercent(summary.detection_rate, 1), interval) + metricCard("Median z-score", compareNumber(summary.median_z, 2), `Configured threshold ${threshold.toFixed(1)}`) + metricCard("Missed", String(scorable - summary.detected_count), "Among scorable responses") + metricCard("Unscorable", String(unscorable), "Not counted as missed detections");
    $("#notebookDistributionHeading").textContent = "Detection-score distribution";
    $("#notebookDistributionDescription").textContent = "All responses are summarized in bins; the line marks the configured threshold.";
    $("#notebookHistogram").innerHTML = renderHistogram(summary.z_histogram, threshold);
  } else if (property === "soundness") {
    $("#notebookFinding").textContent = scorable ? `${summary.false_positive_count} of ${scorable} scorable baseline responses were incorrectly flagged.` : "Not enough sentences to score soundness. Generate longer baseline responses.";
    $("#notebookMetrics").innerHTML = metricCard("False-positive rate", formatPercent(summary.false_positive_rate, 1), interval) + metricCard("Specificity", formatPercent(summary.specificity, 1)) + metricCard("Median baseline z", compareNumber(summary.median_z, 2), `Threshold ${threshold.toFixed(1)}`) + metricCard("Unscorable", String(unscorable), "Not counted as clear baselines");
    $("#notebookDistributionHeading").textContent = "Baseline score distribution";
    $("#notebookDistributionDescription").textContent = "False positives appear at or beyond the configured threshold.";
    $("#notebookHistogram").innerHTML = renderHistogram(summary.z_histogram, threshold);
  } else if (property === "quality") {
    const diversityDelta = (summary.watermarked_distinct_2 - summary.baseline_distinct_2) * 100;
    $("#notebookFinding").textContent = `${label} changed corpus perplexity by ${formatSignedPercent(summary.perplexity_change_percent)}.`;
    $("#notebookMetrics").innerHTML = metricCard("Median pair change", formatSignedPercent(summary.median_paired_change_percent)) + metricCard("Similarity band", `±${Number(summary.similarity_band_percent || 10).toFixed(0)}%`, "Pairs inside the band are marked similar");
    $("#notebookQualityComparison").hidden = false;
    $("#notebookDistribution").hidden = true;
    $("#qualityPerplexityBaseline").textContent = summary.baseline_perplexity.toFixed(1);
    $("#qualityPerplexityWatermarked").textContent = summary.watermarked_perplexity.toFixed(1);
    $("#qualityPerplexityDelta").textContent = formatSignedPercent(summary.perplexity_change_percent);
    $("#qualityDistinctBaseline").textContent = summary.baseline_distinct_2.toFixed(3);
    $("#qualityDistinctWatermarked").textContent = summary.watermarked_distinct_2.toFixed(3);
    $("#qualityDistinctDelta").textContent = `${diversityDelta > 0 ? "+" : ""}${diversityDelta.toFixed(1)} pts`;
    const outcomes = summary.quality_outcome_counts || { improved: summary.improved_count || 0, similar: summary.similar_count || 0, degraded: summary.degraded_count || 0 };
    const outcomeTotal = Math.max(1, outcomes.improved + outcomes.similar + outcomes.degraded);
    $("#qualityPairImproved").textContent = outcomes.improved;
    $("#qualityPairSimilar").textContent = outcomes.similar;
    $("#qualityPairDeclined").textContent = outcomes.degraded;
    $("#qualityPairBarImproved").style.width = `${outcomes.improved / outcomeTotal * 100}%`;
    $("#qualityPairBarSimilar").style.width = `${outcomes.similar / outcomeTotal * 100}%`;
    $("#qualityPairBarDeclined").style.width = `${outcomes.degraded / outcomeTotal * 100}%`;
    $("#qualityPairOutcomeBar").setAttribute("aria-label", `${outcomes.improved} improved, ${outcomes.similar} similar, ${outcomes.degraded} declined`);
  } else {
    $("#notebookQualityComparison").hidden = true;
    const conditions = result.conditions || [];
    const total = conditions.reduce((sum, item) => sum + (item.summary.scorable_count ?? item.summary.sample_count), 0);
    const unscorableAttacks = conditions.reduce((sum, item) => sum + (item.summary.insufficient_evidence_count || 0), 0);
    const retained = conditions.reduce((sum, item) => sum + item.summary.detected_count, 0);
    const worst = conditions.filter((item) => item.summary.detection_rate !== null).sort((a, b) => a.summary.detection_rate - b.summary.detection_rate)[0];
    $("#notebookFinding").textContent = total ? `${retained} of ${total} scorable attacked outputs retained detection.` : "Not enough sentences remain to score detection after attack.";
    $("#notebookMetrics").innerHTML = metricCard("Overall retention", total ? formatPercent(retained / total, 1) : "—") + metricCard("Most sensitive condition", worst ? `${conditionLabel(worst.attack)} · ${formatPercent(worst.rate)}` : "—") + metricCard("Conditions tested", String(conditions.length)) + metricCard("Unscorable", String(unscorableAttacks));
    renderRobustnessMatrix(result);
  }
  if (property === "completeness" || property === "soundness") {
    const histogram = summary.z_histogram;
    const hasScores = histogram?.counts?.some((count) => count > 0);
    const sameScore = histogram?.minimum === histogram?.maximum;
    const outside = hasScores && (threshold < histogram.minimum || threshold > histogram.maximum);
    $("#notebookDistributionGuide").hidden = !hasScores || sameScore;
    $("#notebookDistributionGuide").children[1].hidden = outside;
    $("#notebookDistributionDescription").textContent = !hasScores ? "More scorable text is needed." : sameScore ? "No variation to plot; the score and threshold are shown below." : outside ? `Threshold z = ${threshold.toFixed(1)} is ${threshold > histogram.maximum ? "above" : "below"} every score shown.` : "Bars count responses in each z-score range. The line marks the detection threshold.";
    $("#notebookHistogram").setAttribute("aria-label", hasScores ? `${scorable} scorable responses. Scores range from ${compareNumber(histogram.minimum, 2)} to ${compareNumber(histogram.maximum, 2)}. Detection threshold z ${threshold.toFixed(1)}.` : "No scorable responses.");
  }
}

function configureEvidenceFilter(property) {
  const select = $("#notebookEvidenceFilter");
  const allowed = property === "completeness" ? ["all", "missed", "detected"] : property === "soundness" ? ["all", "flagged"] : property === "robustness" ? ["all", "missed", "detected"] : ["all"];
  [...select.options].forEach((option) => { option.hidden = !allowed.includes(option.value); });
  if (!allowed.includes(select.value)) select.value = property === "completeness" ? "missed" : property === "soundness" ? "flagged" : "all";
  if (property === "robustness" && !["all", "missed", "detected"].includes(select.value)) select.value = "all";
  $("#notebookEvidenceHeading").textContent = ({ all: "Response details", missed: "Missed detections", detected: "Detected responses", flagged: "Flagged baseline responses" })[select.value] || "Response details";
}

async function loadNotebookEvidence() {
  const evaluation = activeEvaluation();
  const property = state.evaluationProperty;
  const configurationId = state.activeConfigurationId;
  const experimentId = state.experiment?.id;
  if (!evaluation || propertyStatus(evaluation, property) !== "completed") return;
  configureEvidenceFilter(property);
  const params = new URLSearchParams({ offset: String(state.evidenceOffset), limit: "25", filter: $("#notebookEvidenceFilter").value });
  if (property === "robustness" && state.evidenceCondition) {
    params.set("attack", state.evidenceCondition.attack);
    params.set("rate", String(state.evidenceCondition.rate));
  }
  try {
    const payload = await api(`/api/experiments/${state.experiment.id}/evaluations/${evaluation.id}/sections/${property}/samples?${params}`);
    if (state.activeConfigurationId !== configurationId || state.experiment?.id !== experimentId || state.evaluationProperty !== property || activeEvaluation()?.id !== evaluation.id) return;
    state.evidenceTotal = payload.total;
    renderNotebookEvidenceRows(payload.samples, payload.total);
  } catch (error) {
    if (state.activeConfigurationId !== configurationId || state.experiment?.id !== experimentId || state.evaluationProperty !== property) return;
    $("#notebookEvidenceBody").innerHTML = `<tr><td colspan="6">${escapeHtml(error.message)}</td></tr>`;
  }
}

function renderNotebookEvidenceRows(samples, total) {
  const property = state.evaluationProperty;
  state.currentEvidenceSamples = samples;
  if (property === "quality") {
    $("#notebookEvidenceHead").innerHTML = `<tr><th>Response</th><th>Baseline PPL</th><th>${escapeHtml(schemeLabel())} PPL</th><th>Change</th><th>Inspect</th></tr>`;
    $("#notebookEvidenceBody").innerHTML = samples.map((sample, index) => { const change = (sample.watermarked_perplexity / sample.baseline_perplexity - 1) * 100; return `<tr><th>${state.evidenceOffset + index + 1}</th><td>${sample.baseline_perplexity.toFixed(1)}</td><td>${sample.watermarked_perplexity.toFixed(1)}</td><td>${formatSignedPercent(change)}</td><td><button class="table-action" data-evidence-prompt="${sample.prompt_id}">View pair</button></td></tr>`; }).join("");
  } else {
    const algorithm = activeConfiguration()?.algorithm;
    $("#notebookEvidenceHead").innerHTML = `<tr><th>Response</th><th>${algorithm === "SEMSTAMP" ? "Sentence transitions" : algorithm === "SYNTHID_TEXT" ? "Scored positions" : "Green / scored"}</th><th>z-score</th><th>p-value</th><th>Decision</th>${property === "robustness" ? "<th>Actual edits</th>" : ""}<th>Inspect</th></tr>`;
    $("#notebookEvidenceBody").innerHTML = samples.map((sample, index) => `<tr><th>${state.evidenceOffset + index + 1}</th><td>${algorithm !== "KGW" ? sample.scored_token_count : `${sample.green_count} / ${sample.scored_token_count}`}</td><td>${sample.insufficient_evidence ? "—" : compareNumber(sample.z_score, 2)}</td><td>${sample.insufficient_evidence ? "—" : formatPValue(sample.p_value)}</td><td><span class="decision ${sample.is_watermarked ? "detected" : "not-detected"}">${sample.insufficient_evidence ? "Insufficient evidence" : property === "soundness" ? (sample.is_watermarked ? "False alarm" : "Clear") : (sample.is_watermarked ? "Detected" : "Missed")}</span></td>${property === "robustness" ? `<td>${formatPercent(sample.actual_rate, 1)} ${sample.edit_unit || "tokens"}</td>` : ""}<td><button class="table-action" data-evidence-prompt="${sample.prompt_id}">View</button></td></tr>`).join("");
  }
  if (!samples.length) $("#notebookEvidenceBody").innerHTML = '<tr><td colspan="6">No responses match this filter.</td></tr>';
  const start = total ? state.evidenceOffset + 1 : 0;
  const end = Math.min(state.evidenceOffset + samples.length, total);
  $("#notebookEvidencePosition").textContent = `${start}–${end} of ${total}`;
  $("#previousEvidencePage").disabled = state.evidenceOffset === 0;
  $("#nextEvidencePage").disabled = state.evidenceOffset + 25 >= total;
}

function updateEvaluationProgress(job) {
  const box = $("#notebookProgress");
  if (state.experiment) { updateEvaluationContinue(); renderSchemeWorkspaces(); }
  if (!job || job.kind !== "evaluation" || ["completed", "failed"].includes(job.status)) { box.hidden = true; return; }
  box.hidden = false;
  const percent = job.total_items ? Math.round(job.completed_items / job.total_items * 100) : 0;
  $("#notebookProgressMessage").textContent = job.status === "loading_model" ? "Loading evaluator" : job.message;
  $("#notebookProgressCount").textContent = `${percent}%`;
  $("i", box).style.width = `${Math.max(3, percent)}%`;
  $("#runPropertyEvaluation").disabled = true;
  if (job.property === state.evaluationProperty) {
    $("#evaluationPropertyStatus").textContent = "Running";
    $("#evaluationPropertyStatus").className = "status-badge running";
  }
}

function updateEvaluationUI() {
  if (!state.experiment) return;
  renderSchemeWorkspaces();
  const definition = propertyDefinition();
  const evaluation = activeEvaluation();
  const status = propertyStatus(evaluation);
  const configuration = activeConfiguration();
  updateEvaluationContinue();
  const promptCount = state.experiment.setup.prompts.length;
  $("#notebookContext").textContent = configuration ? `Threshold z ${configuredThreshold(configuration).toFixed(1)} · ${promptCount} matched ${promptCount === 1 ? "response" : "responses"}` : "Watermark configuration required";
  $("#evaluationNotebookHeading").textContent = "Evaluate responses";
  $("#evaluationChapter").hidden = definition.id === "sandbox";
  $("#evaluationSandbox").hidden = definition.id !== "sandbox";
  $$('[data-evaluation-property]').forEach((button) => {
    const buttonStatus = propertyStatus(evaluation, button.dataset.evaluationProperty);
    button.classList.toggle("active", button.dataset.evaluationProperty === definition.id);
    button.classList.toggle("complete", buttonStatus === "completed");
    button.setAttribute("aria-pressed", String(button.dataset.evaluationProperty === definition.id));
    const statusLabel = button.dataset.evaluationProperty === "sandbox" ? "Exploratory" : buttonStatus === "completed" ? "Complete" : buttonStatus === "running" ? "Running" : buttonStatus === "failed" ? "Needs retry" : "Not run";
    button.setAttribute("aria-label", `${propertyDefinition(button.dataset.evaluationProperty).title}: ${statusLabel}`);
    button.title = statusLabel;
    const marker = $(".test-state", button);
    if (marker) marker.textContent = buttonStatus === "completed" ? "✓" : buttonStatus === "running" ? "…" : buttonStatus === "failed" ? "!" : "";
  });
  if (definition.id === "sandbox") {
    updateSandboxUI();
    return;
  }
  $("#evaluationChapterHeading").textContent = definition.heading || definition.title;
  $("#evaluationChapterQuestion").textContent = definition.question;
  $("#evaluationChapterMethod").textContent = definition.method;
  $("#evaluationSampleCount").textContent = `${promptCount} ${promptCount === 1 ? "response" : "responses"}`;
  $("#evaluationPropertyStatus").textContent = status === "completed" ? "Complete" : status === "running" ? "Running" : status === "failed" ? "Needs retry" : "Not run";
  $("#evaluationPropertyStatus").className = `status-badge${status === "completed" ? " complete" : status === "running" ? " running" : status === "failed" ? " error" : ""}`;
  $("#notebookRobustnessOptions").hidden = definition.id !== "robustness";
  const attacks = selectedNotebookAttacks();
  $("#notebookAttackCount").textContent = `${attacks.length} selected`;
  $("#notebookWorkSummary").textContent = definition.id === "robustness" ? (attacks.length ? `${attacks.length} attacks · 10%, 20%, and 30% edits` : "Select at least one attack.") : definition.id === "soundness" ? "Unwatermarked responses" : "Watermarked responses";
  $("#runPropertyEvaluation").innerHTML = `${status === "completed" ? "Rerun" : "Run"} ${definition.title.toLowerCase()} <svg viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></svg>`;
  $("#runPropertyEvaluation").disabled = jobBusy() || !generationReady() || (definition.id === "robustness" && !attacks.length);
  $("#previousEvaluationProperty").disabled = definition.id === "completeness";
  $("#nextEvaluationProperty").hidden = false;
  $("#nextEvaluationProperty").disabled = false;
  const next = EVALUATION_PROPERTIES[EVALUATION_PROPERTIES.indexOf(definition) + 1];
  $("#nextEvaluationProperty").textContent = next ? `Next: ${next.title}` : "Next test";
  $("#evaluationError").hidden = status !== "failed";
  if (status === "failed") $("#evaluationError").textContent = "This test did not finish. Your saved responses are unchanged. Run it again to retry.";
  renderNotebookResult(evaluation);
  if (status === "completed") loadNotebookEvidence();
}

function updateEvaluationContinue() {
  const configurations = state.experiment?.configurations || [];
  const completed = configurations.filter((configuration) => configurationProgress(configuration).evaluated === 4).length;
  const canCompare = configurations.length >= 2;
  $("#continueToComparison").disabled = !canCompare || jobBusy() || state.switchingConfiguration;
  $("#evaluationSaveExperiment").disabled = jobBusy();
  $("#evaluationAddWatermark").hidden = canCompare;
  $("#evaluationContinueHint").textContent = jobBusy() ? "A run is in progress." : !canCompare ? "Add a second watermark to compare schemes." : completed >= 2 ? `${completed} schemes evaluated` : "Some tests have not been run.";
}

async function startPropertyEvaluation() {
  const definition = propertyDefinition();
  const button = $("#runPropertyEvaluation");
  button.disabled = true;
  try {
    const body = { configuration_id: state.activeConfigurationId, property: definition.id };
    if (definition.id === "robustness") Object.assign(body, { attacks: selectedNotebookAttacks(), rates: [0.1, 0.2, 0.3] });
    const job = await api(`/api/experiments/${state.experiment.id}/evaluations`, { method: "POST", body: JSON.stringify(body) });
    state.activeJob = job;
    updateEvaluationProgress(job);
    pollJob(job.id);
  } catch (error) {
    updateEvaluationUI();
    $("#evaluationError").hidden = false;
    $("#evaluationError").textContent = `Could not start this test: ${error.message} Your saved responses are unchanged; try again.`;
  }
}

function resetSandboxInputs() {
  ["sandboxPrompt", "sandboxDetectorPrompt", "sandboxDetectorInput"].forEach((id) => { $(`#${id}`).value = ""; });
  $("#sandboxDetectorSource").value = "custom";
  $("#sandboxDetectorResult").hidden = true;
  $("#sandboxGenerationResult").hidden = true;
  $("#sandboxError").hidden = true;
}

function updateSandboxUI() {
  if (state.experiment) updateEvaluationContinue();
  const running = state.activeJob?.kind === "test_bench_generation" && !["completed", "failed"].includes(state.activeJob.status);
  $("#runSandboxGeneration").disabled = jobBusy() || !$("#sandboxPrompt").value.trim();
  $("#runSandboxDetector").disabled = Boolean(state.detectorBusy) || !$("#sandboxDetectorInput").value.trim();
  $("#runSandboxDetector").textContent = state.detectorBusy ? "Checking text…" : "Run detector";
  $$('#sandboxDetectorSource option').forEach((option) => { option.disabled = option.value !== "custom" && !state.sandboxGeneration; });
  $("#sandboxDetectorSource").title = state.sandboxGeneration ? "Choose a generated response or paste your own text" : "Generate a pair to unlock generated response sources";
  $("#sandboxSourceHint").hidden = Boolean(state.sandboxGeneration);
  $("#runSandboxGeneration").textContent = running ? state.activeJob.message || "Generating…" : "Generate pair";
  $("#sandboxPromptCount").textContent = $("#sandboxPrompt").value.length;
  $("#sandboxDetectorCount").textContent = $("#sandboxDetectorInput").value.length;
  const result = state.sandboxGeneration;
  $("#sandboxGenerationResult").hidden = !result;
  if (result) {
    $("#sandboxBaselineText").textContent = result.baseline?.continuation || result.baseline || "";
    $("#sandboxWatermarkedText").textContent = result.watermarked?.continuation || result.watermarked || "";
  }
}

function updateCompareUI() {
  if (!state.experiment) return;
  const configurations = state.experiment.configurations || [];
  state.compareSelected = state.comparisonSelectionTouched
    ? state.compareSelected.filter((id) => configurations.some((item) => item.id === id))
    : configurations.map((item) => item.id);
  const baselineReady = state.experiment.baseline?.status === "completed" && state.experiment.baseline.setup_fingerprint === state.experiment.setup.fingerprint;
  const promptCount = state.experiment.setup.prompts.length;
  $("#comparisonContext").textContent = `${modelLabel(state.experiment.setup.model_id)} · ${promptCount} shared ${promptCount === 1 ? "prompt" : "prompts"} · ${baselineReady ? "Baseline ready" : "Baseline generation needed"}`;
  $("#compareSchemeChoices").innerHTML = configurations.length ? configurations.map((configuration) => {
    const progress = configurationProgress(configuration);
    const checked = state.compareSelected.includes(configuration.id);
    const status = progress.evaluated === 4 ? "All tests complete" : progress.evaluated ? `${progress.evaluated}/4 tests complete` : progress.runReady ? "Ready to evaluate" : "Generation needed";
    return `<label class="compare-choice${checked ? " selected" : ""}"><input type="checkbox" data-compare-scheme="${configuration.id}" ${checked ? "checked" : ""}><span><strong>${escapeHtml(algorithmLabel(configuration.algorithm))}</strong><small>${status}</small></span></label>`;
  }).join("") : '<p class="scheme-workspace-empty">Configure two or more watermarks to start comparing.</p>';
  $("#compareSelectionHint").textContent = !baselineReady ? "Baseline responses are required." : state.compareSelected.length < 2 ? "Select at least two schemes." : `${state.compareSelected.length} schemes`;
  $("#buildComparison").disabled = !baselineReady || state.compareSelected.length < 2 || jobBusy();
  $("#compareFinishExperiment").disabled = jobBusy() || Boolean(state.savingExperiment);
  $("#comparisonResults").hidden = !state.comparison;
  if (state.comparison) renderComparison();
}

async function buildComparison() {
  const experimentId = state.experiment?.id;
  const selection = [...state.compareSelected];
  $("#buildComparison").disabled = true;
  $("#comparisonMessage").hidden = false;
  $("#comparisonMessage").textContent = "Preparing comparison…";
  try {
    const payload = await api(`/api/experiments/${experimentId}/comparison`, { method: "POST", body: JSON.stringify({ configuration_ids: selection }) });
    if (state.experiment?.id !== experimentId || selection.join() !== state.compareSelected.join()) return;
    state.comparison = payload;
    state.experiment.workflow = payload.workflow || { ...state.experiment.workflow, compare: "complete" };
    updateWorkflow();
    $("#comparisonMessage").hidden = true;
    renderComparison();
  } catch (error) {
    if (state.experiment?.id !== experimentId) return;
    $("#comparisonMessage").textContent = error.message;
  } finally {
    if (state.experiment?.id === experimentId) updateCompareUI();
  }
}

function compareNumber(value, digits = 1) { return Number.isFinite(Number(value)) && value !== null && value !== undefined ? Number(value).toFixed(digits) : "—"; }
function comparePercent(value) { return value === null || value === undefined ? "—" : `${compareNumber(value * 100)}%`; }

function renderComparisonOverview(payload) {
  const schemes = payload.schemes || [];
  const conditions = payload.robustness_conditions || [];
  const matched = conditions.filter((condition) => condition.comparable);
  const property = (scheme, name) => scheme.properties?.[name] || { status: "not_started" };
  const coverage = (summary) => `${summary.scorable_count ?? summary.sample_count ?? 0}/${summary.sample_count ?? 0} scorable`;
  const cell = (scheme, name, content) => {
    const result = property(scheme, name);
    if (result.status !== "completed" || !result.summary) {
      const labels = { stale: "Needs rerun", failed: "Needs retry", running: "Running", needs_generation: "Generate responses" };
      return `<span class="comparison-missing">${labels[result.status] || "Not run"}</span>`;
    }
    return content(result.summary);
  };
  const row = (name, label, explanation, value) => `<tr><th scope="row"><button class="overview-property-link" type="button" data-overview-property="${name}">${label} ↗</button><small>${explanation}</small></th>${schemes.map((scheme) => `<td>${value(scheme)}</td>`).join("")}</tr>`;
  $("#comparisonOverviewHead").innerHTML = `<tr><th scope="col">Property</th>${schemes.map((scheme) => `<th scope="col">${escapeHtml(scheme.label || algorithmLabel(scheme.algorithm))}</th>`).join("")}</tr>`;
  $("#comparisonOverviewBody").innerHTML =
    row("completeness", "Completeness", "Detection on watermarked text", (scheme) => cell(scheme, "completeness", (summary) => `<strong class="comparison-primary">${comparePercent(summary.detection_rate)}</strong><small>${coverage(summary)}</small>`)) +
    row("soundness", "Soundness", "False alarms on shared baseline", (scheme) => cell(scheme, "soundness", (summary) => `<strong class="comparison-primary">${comparePercent(summary.false_positive_rate)}</strong><small>${coverage(summary)}</small>`)) +
    row("quality", "Quality", "Change in conditional perplexity", (scheme) => cell(scheme, "quality", (summary) => payload.quality_comparable
      ? `<strong class="comparison-primary">${formatSignedPercent(summary.perplexity_change_percent)}</strong><small>${summary.sample_count ?? 0} matched pairs</small>`
      : `<span class="comparison-missing">Not aligned</span><small>${summary.sample_count ?? 0} pairs; see details</small>`)) +
    row("robustness", "Robustness", "Detection range after matched edits", (scheme) => {
      if (!conditions.length) return '<span class="comparison-missing">Not run</span>';
      const rates = matched.map((condition) => (condition.results || []).find((result) => result.configuration_id === scheme.configuration_id)?.summary?.detection_rate).filter((rate) => rate !== null && rate !== undefined);
      const range = rates.length ? `${comparePercent(Math.min(...rates))}${rates.length > 1 ? `–${comparePercent(Math.max(...rates))}` : ""}` : "—";
      const sampleCount = matched[0]?.results?.find((result) => result.configuration_id === scheme.configuration_id)?.summary?.sample_count;
      const sampleLabel = sampleCount === undefined ? "" : ` · ${sampleCount} ${sampleCount === 1 ? "response" : "responses"}/setting`;
      return `<strong class="comparison-primary">${range}</strong><small>${matched.length}/${conditions.length} aligned attack settings${sampleLabel}</small>`;
    });
  $("#comparisonOverviewNote").textContent = "Detection thresholds differ by scheme. Quality uses perplexity, not human ratings. Attack results are compared only under matching conditions.";
}

function renderComparison() {
  const payload = state.comparison;
  if (!payload) return;
  $("#comparisonResults").hidden = false;
  renderComparisonOverview(payload);
  const property = state.compareProperty;
  const schemes = payload.schemes || [];
  const descriptions = {
    completeness: ["Watermark detection", "How often each detector recognizes its own watermarked responses. Higher detection is better."],
    soundness: ["False alarms", "The same unwatermarked baseline tested by every selected detector. Lower false-positive rates are better."],
    quality: ["Text quality impact", "Perplexity and lexical variety relative to the shared baseline. These are proxies for quality."],
    robustness: ["Detection after attacks", "Align the same attack and strength across schemes. Higher detection after editing is better."],
  };
  $("#comparisonPropertyTitle").textContent = descriptions[property][0];
  $("#comparisonPropertyDescription").textContent = descriptions[property][1];
  $$('[data-compare-property]').forEach((button) => { button.classList.toggle("active", button.dataset.compareProperty === property); button.setAttribute("aria-pressed", String(button.dataset.compareProperty === property)); });
  $("#comparisonTableHead").innerHTML = `<tr><th scope="col">${property === "robustness" ? "Attack / strength" : "Measure"}</th>${schemes.map((scheme) => `<th scope="col"><strong>${escapeHtml(scheme.label || algorithmLabel(scheme.algorithm))}</strong><button class="table-action" type="button" data-review-scheme="${scheme.configuration_id}">View evaluation ↗</button></th>`).join("")}</tr>`;
  const propertyCell = (scheme) => scheme.properties?.[property] || { status: "not_started", summary: null };
  const missing = (data) => `<span class="comparison-missing">${escapeHtml(({not_started:"Not run",stale:"Needs rerun",failed:"Needs retry",running:"Running",needs_generation:"Generate responses"})[data.status] || "Unavailable")}</span>`;
  const row = (label, value) => `<tr><th scope="row">${label}</th>${schemes.map((scheme) => { const data = propertyCell(scheme); return `<td>${data.status === "completed" && data.summary ? value(data.summary, scheme) : missing(data)}</td>`; }).join("")}</tr>`;
  let html = "";
  if (property === "completeness" || property === "soundness") {
    const soundness = property === "soundness";
    html += row(soundness ? "False-positive rate ↓" : "Detection rate ↑", (summary) => `<strong class="comparison-primary">${comparePercent(summary[soundness ? "false_positive_rate" : "detection_rate"])}</strong>`);
    html += row(soundness ? "Baseline responses flagged" : "Watermarked responses detected", (summary) => `${summary[soundness ? "false_positive_count" : "detected_count"] ?? "—"} / ${summary.scorable_count ?? summary.sample_count ?? "—"} scorable`);
    html += row("Evidence coverage", (summary) => `${summary.scorable_count ?? summary.sample_count ?? "—"} / ${summary.sample_count ?? "—"} responses`);
    html += row("95% confidence interval", (summary) => summary.wilson_95 ? `${comparePercent(summary.wilson_95[0])} – ${comparePercent(summary.wilson_95[1])}` : "—");
    if (soundness) html += row("Specificity ↑", (summary) => comparePercent(summary.specificity));
    $("#comparisonMetricNote").textContent = "Rates exclude responses with insufficient evidence, such as short SemStamp outputs. Detectors use different saved thresholds and score scales; inspect coverage and uncertainty before comparing rates.";
  } else if (property === "quality") {
    html += row("Perplexity change", (summary) => `<strong class="comparison-primary">${formatSignedPercent(summary.perplexity_change_percent)}</strong>`);
    html += row("Baseline perplexity", (summary) => compareNumber(summary.baseline_perplexity));
    html += row("Watermarked perplexity ↓", (summary) => compareNumber(summary.watermarked_perplexity));
    html += row("Mean response tokens", (summary) => summary.baseline_mean_tokens === undefined || summary.watermarked_mean_tokens === undefined ? "—" : `${compareNumber(summary.baseline_mean_tokens, 0)} baseline → ${compareNumber(summary.watermarked_mean_tokens, 0)} watermarked`);
    html += row("Median pair change", (summary) => formatSignedPercent(summary.median_paired_change_percent));
    html += row("Watermarked distinct-2", (summary) => compareNumber(summary.watermarked_distinct_2, 3));
    html += row("Response pairs", (summary) => String(summary.sample_count ?? "—"));
    $("#comparisonMetricNote").textContent = `${payload.quality_comparable ? "All selected schemes have matched prompts and evaluator. " : "Quality conditions are not fully matched; treat these values as descriptive only. "}Realized response lengths may differ. Negative perplexity change means more probable text under the evaluator. Neither perplexity nor distinct-2 establishes factual accuracy or human preference.`;
  } else {
    const conditions = payload.robustness_conditions || [];
    const matchedCount = conditions.filter((condition) => condition.comparable).length;
    $("#comparisonPropertyDescription").textContent = `${matchedCount} of ${conditions.length} attack conditions match across the selected schemes. Compare rates only within matched conditions.`;
    html = conditions.map((condition) => `<tr><th scope="row">${escapeHtml(conditionLabel(condition.attack))}<small>${comparePercent(condition.rate)} strength · ${condition.comparable ? "Matched conditions" : escapeHtml(condition.reason || "Not directly comparable")}</small></th>${schemes.map((scheme) => {
      const result = (condition.results || []).find((item) => item.configuration_id === scheme.configuration_id);
      return `<td>${result?.summary && result.status === "completed" ? `<strong class="comparison-primary">${comparePercent(result.summary.detection_rate)}</strong><small>${result.summary.detected_count} / ${result.summary.scorable_count ?? result.summary.sample_count} scorable · ${result.summary.insufficient_evidence_count || 0} unscorable</small><small>${comparePercent(result.summary.actual_edit_rate)} ${result.summary.edit_unit || "tokens"} changed</small>` : missing(result || {status:"not_started"})}</td>`;
    }).join("")}</tr>`).join("");
    if (!conditions.length) html = `<tr><td colspan="${schemes.length + 1}" class="comparison-missing">No attack results yet. Run robustness in Evaluate for the selected schemes.</td></tr>`;
    $("#comparisonMetricNote").textContent = "Only matched attack conditions support a direct comparison. Detection after attack uses each scheme’s original saved threshold.";
  }
  $("#comparisonTableBody").innerHTML = html;
  $("#comparisonCautions").innerHTML = (payload.cautions || []).map((text) => `<li>${escapeHtml(text)}</li>`).join("");
}

async function startSandboxGeneration() {
  const prompt = $("#sandboxPrompt").value.trim();
  if (!prompt) return;
  $("#sandboxError").hidden = true;
  try {
    const job = await api(`/api/experiments/${state.experiment.id}/test-bench/generations`, {
      method: "POST",
      body: JSON.stringify({ configuration_id: state.activeConfigurationId, prompt }),
    });
    state.activeJob = job;
    updateSandboxUI();
    pollJob(job.id);
  } catch (error) {
    $("#sandboxError").hidden = false;
    $("#sandboxError").textContent = `Could not generate a pair: ${error.message} Your prompt is preserved; try again.`;
  }
}

function syncSandboxDetectorSource() {
  $("#sandboxDetectorResult").hidden = true;
  const source = $("#sandboxDetectorSource").value;
  if (source === "baseline") $("#sandboxDetectorInput").value = state.sandboxGeneration?.baseline?.continuation || state.sandboxGeneration?.baseline || "";
  if (source === "watermarked") $("#sandboxDetectorInput").value = state.sandboxGeneration?.watermarked?.continuation || state.sandboxGeneration?.watermarked || "";
  if (source !== "custom") $("#sandboxDetectorPrompt").value = state.sandboxGeneration?.prompt || "";
  updateSandboxUI();
}

async function runSandboxDetector() {
  const text = $("#sandboxDetectorInput").value.trim();
  if (!text) { showToast("Enter text to inspect"); return; }
  const configurationId = state.activeConfigurationId;
  const experimentId = state.experiment?.id;
  const prompt = $("#sandboxDetectorPrompt").value.trim();
  state.detectorBusy = true;
  $("#sandboxError").hidden = true;
  $("#sandboxDetectorResult").hidden = true;
  updateSandboxUI();
  try {
    const payload = await api(`/api/experiments/${state.experiment.id}/test-bench/detections`, {
      method: "POST",
      body: JSON.stringify({ configuration_id: configurationId, prompt, text }),
    });
    if (configurationId !== state.activeConfigurationId || experimentId !== state.experiment?.id) return;
    if (text !== $("#sandboxDetectorInput").value.trim() || prompt !== $("#sandboxDetectorPrompt").value.trim()) return;
    const result = payload.detection || payload.detector || payload;
    $("#sandboxDetectorResult").hidden = false;
    $("#sandboxDetectorDecision").textContent = result.insufficient_evidence ? "Not enough evidence" : result.is_watermarked ? "Watermark detected" : "Not detected";
    $("#sandboxDetectorScore").textContent = result.insufficient_evidence ? "—" : `z ${compareNumber(result.z_score, 2)}`;
    $("#sandboxDetectorSummary").textContent = `${schemeLabel()} · threshold ${Number(result.z_threshold ?? configuredThreshold()).toFixed(1)} · ${result.scored_token_count ?? result.token_count ?? 0} ${activeConfiguration()?.algorithm === "SEMSTAMP" ? "sentence transitions" : "scored positions"}${result.threshold_calibration ? ` · ${result.threshold_calibration.replaceAll("_", " ")}` : ""}`;
    $("#sandboxDetectorTokens").textContent = text;
  } catch (error) {
    if (configurationId === state.activeConfigurationId && experimentId === state.experiment?.id) {
      $("#sandboxError").hidden = false;
      $("#sandboxError").textContent = `Could not check this text: ${error.message} Your text is preserved; run the detector again to retry.`;
    }
  } finally {
    state.detectorBusy = false;
    updateSandboxUI();
  }
}

$("#runBaseline").addEventListener("click", () => startGeneration("baseline"));
$("#runWatermarked").addEventListener("click", () => startGeneration("watermarked"));
$("#runEvaluation").addEventListener("click", startEvaluation);
$$('input[name="evaluationAttack"]').forEach((input) => input.addEventListener("change", updateEvaluationPlan));
$("#thresholdPreview").addEventListener("input", () => {
  const evaluation = activeEvaluation();
  if (evaluation?.status === "completed") renderThresholdPreview(evaluation);
});
$("#robustnessTable").addEventListener("click", (event) => {
  const button = event.target.closest("[data-condition]");
  const evaluation = activeEvaluation();
  if (button && evaluation) renderAttackInspector(evaluation.results.robustness.conditions[Number(button.dataset.condition)]);
});
$("#runPropertyEvaluation").addEventListener("click", startPropertyEvaluation);
$$('input[name="notebookAttack"]').forEach((input) => input.addEventListener("change", () => {
  $("#notebookAttackCount").textContent = `${selectedNotebookAttacks().length} selected`;
  updateEvaluationUI();
}));
$("#sandboxPrompt").addEventListener("input", updateSandboxUI);
[$("#sandboxDetectorPrompt"), $("#sandboxDetectorInput")].forEach((input) => input.addEventListener("input", () => {
  $("#sandboxDetectorResult").hidden = true;
  $("#sandboxError").hidden = true;
  updateSandboxUI();
}));
$("#sandboxDetectorSource").addEventListener("change", syncSandboxDetectorSource);
$("#runSandboxGeneration").addEventListener("click", startSandboxGeneration);
$("#runSandboxDetector").addEventListener("click", runSandboxDetector);
$("#useWatermarkedInDetector").addEventListener("click", () => {
  $("#sandboxDetectorSource").value = "watermarked";
  syncSandboxDetectorSource();
  $("#sandboxDetectorInput").focus();
});
$$('[data-evaluation-property]').forEach((button) => button.addEventListener("click", () => {
  state.evaluationProperty = button.dataset.evaluationProperty;
  if (state.evaluationProperty === "robustness") $("#notebookEvidenceFilter").value = "all";
  state.evidenceOffset = 0;
  state.evidenceCondition = null;
  $("#notebookEvidenceDetail").hidden = true;
  updateEvaluationUI();
}));
$("#previousEvaluationProperty").addEventListener("click", () => {
  const index = Math.max(0, EVALUATION_PROPERTIES.findIndex((item) => item.id === state.evaluationProperty) - 1);
  state.evaluationProperty = EVALUATION_PROPERTIES[index].id;
  if (state.evaluationProperty === "robustness") $("#notebookEvidenceFilter").value = "all";
  state.evidenceOffset = 0;
  state.evidenceCondition = null;
  updateEvaluationUI();
});
$("#nextEvaluationProperty").addEventListener("click", () => {
  const index = Math.min(EVALUATION_PROPERTIES.length - 1, EVALUATION_PROPERTIES.findIndex((item) => item.id === state.evaluationProperty) + 1);
  state.evaluationProperty = EVALUATION_PROPERTIES[index].id;
  if (state.evaluationProperty === "robustness") $("#notebookEvidenceFilter").value = "all";
  state.evidenceOffset = 0;
  state.evidenceCondition = null;
  updateEvaluationUI();
});
$("#notebookEvidenceFilter").addEventListener("change", () => { state.evidenceOffset = 0; loadNotebookEvidence(); });
$("#previousEvidencePage").addEventListener("click", () => { state.evidenceOffset = Math.max(0, state.evidenceOffset - 25); loadNotebookEvidence(); });
$("#nextEvidencePage").addEventListener("click", () => { state.evidenceOffset += 25; loadNotebookEvidence(); });
$("#notebookRobustnessTable").addEventListener("click", (event) => {
  const button = event.target.closest("[data-notebook-attack]");
  if (!button) return;
  state.evidenceCondition = { attack: button.dataset.notebookAttack, rate: Number(button.dataset.notebookRate) };
  state.evidenceOffset = 0;
  renderNotebookResult(activeEvaluation());
  loadNotebookEvidence();
});

function renderAttackTokenDiff(sample) {
  const view = sample?.attack_view;
  if (!view?.tokens?.length) return `<p>${escapeHtml(sample?.attacked_text || "Detailed token evidence is available for the first 25 responses in each condition.")}</p>`;
  const tokens = view.tokens.map((token) => {
    const text = token.status === "deleted" ? token.original_text : token.attacked_text;
    const title = token.status === "substituted" ? `Replaced ${token.original_text}` : token.status === "deleted" ? "Deleted token" : "Unchanged token";
    return `<span class="diff-token ${token.status}" title="${escapeHtml(title)}">${escapeHtml(text || "∅")}</span>`;
  }).join("");
  const editNote = view.edit_unit === "words" ? `<p>${view.changed_word_count} of ${view.word_count} words changed (requested ${view.requested_word_count}).</p><details class="method-note"><summary>Replacements</summary><ul>${(view.edits || []).map((edit) => `<li>${escapeHtml(edit.original)} → ${escapeHtml(edit.replacement)}</li>`).join("")}</ul></details>` : "";
  return `${editNote}<div class="token-diff-columns"><article><span>${view.edit_unit === "words" ? "Changed-word view" : "Changed-token view"}</span><div class="token-diff-text">${tokens}</div></article><article><span>Detector result</span><div class="detector-decision ${sample.is_watermarked ? "detected" : "not-detected"}"><strong>${sample.insufficient_evidence ? "Insufficient evidence" : sample.is_watermarked ? "Watermark detected" : "Watermark not detected"}</strong><small>z ${sample.insufficient_evidence ? "—" : compareNumber(sample.z_score, 2)} · threshold ${configuredThreshold().toFixed(1)} · ${sample.scored_token_count} scored ${activeConfiguration()?.algorithm === "SEMSTAMP" ? "sentence transitions" : "positions"}</small></div><p>${escapeHtml(view.attacked_text)}</p></article></div>`;
}

$("#notebookEvidenceBody").addEventListener("click", (event) => {
  const button = event.target.closest("[data-evidence-prompt]");
  if (!button) return;
  const promptId = button.dataset.evidencePrompt;
  const sample = (state.currentEvidenceSamples || []).find((item) => item.prompt_id === promptId);
  const baseline = state.experiment.baseline?.responses?.find((item) => item.prompt_id === promptId);
  const watermarked = activeRun()?.responses?.find((item) => item.prompt_id === promptId);
  const detail = $("#notebookEvidenceDetail");
  detail.hidden = false;
  const body = state.evaluationProperty === "robustness"
    ? renderAttackTokenDiff(sample)
    : `<div class="inspector-text"><article><span>Baseline</span><p>${escapeHtml(baseline?.continuation || "Not used in this test")}</p></article><article><span>${escapeHtml(schemeLabel())}</span><p>${escapeHtml(watermarked?.continuation || "")}</p></article></div>`;
  detail.innerHTML = `<header><strong>${escapeHtml(baseline?.prompt || watermarked?.prompt || promptId)}</strong><button type="button" data-close-evidence aria-label="Close response detail">×</button></header>${body}`;
  $("#notebookDiffLegend").hidden = state.evaluationProperty !== "robustness";
});
$("#notebookEvidenceDetail").addEventListener("click", (event) => { if (event.target.closest("[data-close-evidence]")) event.currentTarget.hidden = true; });
$("#previousResponse").addEventListener("click", () => { state.responseIndex -= 1; renderResponsePair(); });
$("#nextResponse").addEventListener("click", () => { state.responseIndex += 1; renderResponsePair(); });

$("#goToEvaluate").addEventListener("click", () => setPage("evaluate"));
$("#previousStage").addEventListener("click", () => {
  const index = STAGES.indexOf(state.page);
  if (index <= 0) loadHome(); else setPage(STAGES[index - 1]);
});
$("#nextStage").addEventListener("click", () => {
  const next = STAGES[STAGES.indexOf(state.page) + 1];
  if (next && stageAvailable(next)) setPage(next);
});
$("#compareSchemeChoices").addEventListener("change", (event) => {
  const input = event.target.closest('[data-compare-scheme]');
  if (!input) return;
  state.comparisonSelectionTouched = true;
  state.compareSelected = $$('[data-compare-scheme]:checked').map((item) => item.dataset.compareScheme);
  state.comparison = null;
  $("#comparisonMessage").hidden = true;
  updateCompareUI();
});
$("#buildComparison").addEventListener("click", buildComparison);
$$('[data-compare-property]').forEach((button) => button.addEventListener("click", () => { state.compareProperty = button.dataset.compareProperty; renderComparison(); }));
$("#comparisonOverviewBody").addEventListener("click", (event) => {
  const button = event.target.closest("[data-overview-property]");
  if (!button) return;
  state.compareProperty = button.dataset.overviewProperty;
  renderComparison();
  $(".compare-properties").scrollIntoView({ behavior: "smooth", block: "start" });
});
$("#comparisonTableHead").addEventListener("click", async (event) => {
  const button = event.target.closest('[data-review-scheme]');
  if (button) { await activateConfiguration(button.dataset.reviewScheme, "evaluate"); state.evaluationProperty = state.compareProperty; updateEvaluationUI(); }
});

async function finishExperiment(button) {
  if (state.savingExperiment || jobBusy() || !state.experiment) return;
  state.savingExperiment = true;
  const label = button.innerHTML;
  const errorMessage = $("[data-save-error]", button.closest(".stage-page"));
  if (errorMessage) errorMessage.hidden = true;
  button.disabled = true;
  button.textContent = "Saving…";
  try {
    const completed = await api(`/api/experiments/${state.experiment.id}/complete`, { method: "POST", body: "{}" });
    state.experiment = completed;
    showToast("Experiment saved");
    await loadHome();
  } catch (error) {
    if (errorMessage) {
      errorMessage.hidden = false;
      errorMessage.textContent = `Could not save the experiment. ${error.message}`;
    } else showToast(error.message);
  } finally {
    // The same DOM button is reused when a saved experiment is opened again.
    button.disabled = false;
    button.innerHTML = label;
    state.savingExperiment = false;
  }
}

["completeExperiment", "finishExperiment", "evaluationSaveExperiment", "compareFinishExperiment"].forEach((id) => {
  $(`#${id}`)?.addEventListener("click", (event) => finishExperiment(event.currentTarget));
});
$("#continueToComparison").addEventListener("click", () => { if (!$("#continueToComparison").disabled) setPage("compare"); });

// Native buttons retain Tab/Enter support; arrows and Home/End offer a
// predictable shortcut within each segmented selector without auto-running tests.
document.addEventListener("keydown", (event) => {
  const group = event.target.closest(".segmented-control, .compare-properties");
  if (!group || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  const buttons = $$("button:not(:disabled)", group);
  const index = buttons.indexOf(event.target);
  if (index < 0) return;
  const next = event.key === "Home" ? 0 : event.key === "End" ? buttons.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
  event.preventDefault();
  buttons[next].focus();
});

$("#newExperiment").addEventListener("click", startNewExperiment);
$("#experimentList").addEventListener("click", (event) => {
  const create = event.target.closest("[data-create-experiment]");
  const open = event.target.closest("[data-open-experiment]");
  const remove = event.target.closest("[data-delete-experiment]");
  if (create) startNewExperiment();
  if (open) openExperiment(open.dataset.openExperiment);
  if (remove) {
    state.pendingDeleteId = remove.dataset.deleteExperiment;
    $("#deleteExperimentName").textContent = remove.dataset.experimentName;
    $("#deleteExperimentDialog").showModal();
    $("#cancelDeleteExperiment").focus();
  }
});
$("#confirmDeleteExperiment").addEventListener("click", async (event) => {
  if (!state.pendingDeleteId) return;
  event.currentTarget.disabled = true;
  try {
    await api(`/api/experiments/${state.pendingDeleteId}`, { method: "DELETE" });
    $("#deleteExperimentDialog").close();
    state.pendingDeleteId = null;
    showToast("Experiment deleted");
    await loadHome();
  } catch (error) {
    showToast(error.message);
  } finally {
    event.currentTarget.disabled = false;
  }
});
$("#deleteExperimentDialog").addEventListener("close", () => { state.pendingDeleteId = null; });
$("#homeButton").addEventListener("click", loadHome);
$$('[data-go-home]').forEach((button) => button.addEventListener("click", loadHome));
$$('[data-stage]').forEach((button) => button.addEventListener("click", () => {
  const stage = button.dataset.stage;
  if (stage === "configure" && !state.experiment) return;
  if (stage === "generate" && !activeConfiguration()) { showToast("Save a watermark configuration first"); return; }
  if (stage === "evaluate" && !generationReady()) { showToast("Generate matching responses first"); return; }
  if (!stageAvailable(stage)) return;
  setPage(stage);
}));

function updatePromptSourceUI() {
  const custom = promptSource.value === "custom";
  $("#fileField").classList.toggle("hidden", !custom);
  setupForm.elements.promptCount.disabled = custom;
  if (promptSource.value === "c4_realnewslike") {
    setupForm.elements.promptCount.max = 499;
    $("#promptSourceHint").textContent = "C4 RealNewsLike validation set · 499 available prompts";
    $("#promptCountHint").textContent = "1–499 whole prompts";
  } else if (promptSource.value === "wise_starter") {
    setupForm.elements.promptCount.max = 8;
    if (Number(setupForm.elements.promptCount.value) > 8) setupForm.elements.promptCount.value = 8;
    $("#promptSourceHint").textContent = "8 example prompts for text continuation";
    $("#promptCountHint").textContent = "1–8 prompts";
  } else {
    $("#promptSourceHint").textContent = "TXT, JSON, or JSONL prompt file";
    $("#promptCountHint").textContent = "Determined by file · 1–499 prompts";
  }
}

promptSource.addEventListener("change", updatePromptSourceUI);
promptFile.addEventListener("change", () => { $("#fileLabel").textContent = promptFile.files[0]?.name || "Choose a prompt file"; });

$("#collapseButton").addEventListener("click", (event) => {
  const collapsed = document.body.classList.toggle("sidebar-collapsed");
  event.currentTarget.setAttribute("aria-expanded", String(!collapsed));
  event.currentTarget.setAttribute("aria-label", collapsed ? "Expand navigation" : "Collapse navigation");
});

const profileButton = $("#profileButton");
const accountMenu = $("#accountMenu");
profileButton.addEventListener("click", (event) => {
  event.stopPropagation();
  accountMenu.hidden = !accountMenu.hidden;
  profileButton.setAttribute("aria-expanded", String(!accountMenu.hidden));
});
document.addEventListener("click", (event) => {
  if (!accountMenu.hidden && !accountMenu.contains(event.target)) {
    accountMenu.hidden = true;
    profileButton.setAttribute("aria-expanded", "false");
  }
});

async function initialize() {
  try {
    const health = await api("/api/health");
    $("#modelName").textContent = modelLabel(health.model.id);
  } catch { state.online = false; }
  await loadHome();
}

initialize();
