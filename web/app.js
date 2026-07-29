(() => {
  "use strict";

  const API_ENDPOINTS = Object.freeze({
    health: "/api/health",
    system: "/api/system",
    overview: "/api/overview",
    datasets: "/api/datasets",
    analyzeDataset: "/api/datasets/analyze",
    recommendRecipe: "/api/recipes/recommend",
    jobs: "/api/jobs",
    models: "/api/models",
    events: "/api/events"
  });
  const ACTIVE_STATUSES = new Set([
    "pending", "queued", "preparing", "validating", "running",
    "training", "evaluating", "exporting", "cancelling"
  ]);
  const SUCCESS_STATUSES = new Set(["completed", "complete", "ready", "succeeded", "validated"]);
  const FAILED_STATUSES = new Set(["failed", "error", "cancelled", "canceled"]);
  const TRAIN_STAGES = ["queued", "validating", "training", "evaluating", "exporting"];
  const PRESETS = {
    efficient: { method: "lora", rank: 8, epochs: 2, context: 512, mode: "train" },
    quality: { method: "lora", rank: 16, epochs: 3, context: 1024, mode: "train" },
    "low-memory": { method: "lora", rank: 4, epochs: 1, context: 256, mode: "train" },
    validation: { method: "lora", rank: 8, epochs: 1, context: 512, mode: "validate" }
  };

  const state = {
    connected: false,
    loading: false,
    health: null,
    system: null,
    overview: null,
    datasets: [],
    jobs: [],
    models: [],
    events: [],
    selectedDatasetId: null,
    selectedJobId: null,
    activeJobId: null,
    jobFilter: "all",
    eventViewClearedAt: 0,
    lastConnectionToast: 0,
    polling: false,
    pollHandle: null
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const byId = (id) => document.getElementById(id);

  const ui = {
    apiStatus: byId("api-status"),
    computeStatus: byId("compute-status"),
    stackStatus: byId("stack-status"),
    refreshAll: byId("refresh-all"),
    metricDatasets: byId("metric-datasets"),
    metricRuns: byId("metric-runs"),
    metricModels: byId("metric-models"),
    metricActive: byId("metric-active"),
    datasetFile: byId("dataset-file"),
    dropZone: byId("dataset-drop-zone"),
    uploadProgress: byId("upload-progress"),
    uploadFileName: byId("upload-file-name"),
    datasetFocus: byId("dataset-focus"),
    datasetList: byId("dataset-list"),
    datasetCount: byId("dataset-count"),
    refreshDatasets: byId("refresh-datasets"),
    modelId: byId("model-id"),
    deployment: byId("deployment-target"),
    priority: byId("priority"),
    recommend: byId("recommend-recipe"),
    recommendationCopy: byId("recommendation-copy"),
    method: byId("method"),
    rank: byId("lora-rank"),
    epochs: byId("epochs"),
    context: byId("max-seq-length"),
    offline: byId("offline-mode"),
    rights: byId("rights-confirmed"),
    buildForm: byId("build-form"),
    recipeState: byId("recipe-state"),
    launchJob: byId("launch-job"),
    launchLabel: byId("launch-label"),
    launchTitle: byId("launch-summary-title"),
    launchCopy: byId("launch-summary-copy"),
    liveIndicator: byId("live-indicator"),
    activeJob: byId("active-job"),
    stageProgress: byId("stage-progress"),
    stages: byId("job-stages"),
    eventList: byId("event-list"),
    runBody: byId("run-table-body"),
    runSearch: byId("run-search"),
    refreshJobs: byId("refresh-jobs"),
    runsCount: byId("runs-tab-count"),
    modelRegistry: byId("model-registry"),
    modelsCount: byId("models-tab-count"),
    refreshModels: byId("refresh-models"),
    copyManifest: byId("copy-manifest"),
    evaluationScore: byId("evaluation-score"),
    evaluationGrade: byId("evaluation-grade"),
    evaluationRunName: byId("evaluation-run-name"),
    scoreRing: byId("score-ring"),
    signalGrid: byId("signal-grid"),
    readinessDot: byId("readiness-tab-dot"),
    readinessTitle: byId("readiness-title"),
    readinessCopy: byId("readiness-copy"),
    readinessList: byId("readiness-list"),
    systemFacts: byId("system-facts"),
    refreshSystem: byId("refresh-system"),
    commandDialog: byId("command-palette"),
    commandTrigger: byId("command-trigger"),
    commandSearch: byId("command-search"),
    commandList: byId("command-list"),
    footerRuntime: byId("footer-runtime"),
    toastRegion: byId("toast-region"),
    toastTemplate: byId("toast-template")
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function get(object, paths, fallback = undefined) {
    for (const path of paths) {
      const value = path.split(".").reduce((cursor, key) => cursor?.[key], object);
      if (value !== undefined && value !== null && value !== "") return value;
    }
    return fallback;
  }

  function listFrom(payload, keys = ["items"]) {
    if (Array.isArray(payload)) return payload;
    if (!payload || typeof payload !== "object") return [];
    for (const key of keys) {
      if (Array.isArray(payload[key])) return payload[key];
    }
    if (payload.data) return listFrom(payload.data, keys);
    return [];
  }

  function unwrap(payload, keys) {
    if (!payload || typeof payload !== "object") return payload;
    for (const key of keys) {
      if (payload[key] && typeof payload[key] === "object") return payload[key];
    }
    return payload.data && typeof payload.data === "object" ? payload.data : payload;
  }

  function idOf(item, fallback = "") {
    return String(get(item, ["id", "dataset_id", "job_id", "model_id", "run_id"], fallback));
  }

  function baseName(modelId) {
    const value = String(modelId || "Unknown model");
    return value.includes("/") ? value.split("/").pop() : value;
  }

  function truncate(value, length = 14) {
    const text = String(value ?? "");
    return text.length > length ? `${text.slice(0, length - 1)}…` : text;
  }

  function number(value, fallback = 0) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function compactNumber(value) {
    return new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 })
      .format(number(value));
  }

  function bytes(value) {
    const size = number(value);
    if (!size) return "—";
    const units = ["B", "KB", "MB", "GB", "TB"];
    const index = Math.min(Math.floor(Math.log(size) / Math.log(1024)), units.length - 1);
    return `${(size / (1024 ** index)).toFixed(index ? 1 : 0)} ${units[index]}`;
  }

  function dateTime(value) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return new Intl.DateTimeFormat(undefined, {
      month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"
    }).format(date);
  }

  function clockTime(value) {
    const date = value ? new Date(value) : new Date();
    if (Number.isNaN(date.getTime())) return "—";
    return new Intl.DateTimeFormat(undefined, {
      hour: "2-digit", minute: "2-digit", second: "2-digit"
    }).format(date);
  }

  function duration(value) {
    const seconds = number(value);
    if (!seconds) return "—";
    if (seconds < 60) return `${Math.round(seconds)}s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
    return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
  }

  function normalizedStatus(job) {
    return String(get(job, ["status", "state", "phase"], "unknown")).toLowerCase();
  }

  function executionMode(job) {
    const raw = String(get(job, [
      "execution_mode", "config.execution_mode", "request.execution_mode", "recipe.execution_mode", "mode"
    ], "train")).toLowerCase();
    return raw === "validate" || raw === "validation" || raw === "dry_run" ? "validate" : "train";
  }

  function jobConfig(job) {
    const config = get(job, ["config", "request", "recipe"], {});
    return {
      model: get(job, ["model_id", "student_model_id"], get(config, ["model_id", "student_model_id"], "Unknown model")),
      dataset: get(job, ["dataset_id"], get(config, ["dataset_id"], "—")),
      method: get(job, ["method"], get(config, ["method"], "—")),
      rank: get(job, ["lora_rank"], get(config, ["lora_rank", "rank"], "—")),
      epochs: get(job, ["epochs"], get(config, ["epochs"], "—")),
      context: get(job, ["max_seq_length"], get(config, ["max_seq_length", "context_length"], "—")),
      deployment: get(job, ["deployment_target"], get(config, ["deployment_target"], "—")),
      offline: Boolean(get(job, ["offline"], get(config, ["offline"], false))),
      mode: executionMode(job)
    };
  }

  function isActive(job) {
    return ACTIVE_STATUSES.has(normalizedStatus(job));
  }

  function isSuccess(job) {
    return SUCCESS_STATUSES.has(normalizedStatus(job));
  }

  function isFailed(job) {
    return FAILED_STATUSES.has(normalizedStatus(job));
  }

  function statusTone(status) {
    if (ACTIVE_STATUSES.has(status)) return "active";
    if (SUCCESS_STATUSES.has(status)) return "success";
    if (FAILED_STATUSES.has(status)) return "danger";
    return "warning";
  }

  function statusLabel(job) {
    const status = normalizedStatus(job);
    const mode = executionMode(job);
    if (mode === "validate" && SUCCESS_STATUSES.has(status)) return "Validated";
    if (status === "ready" && mode === "train") return "Model ready";
    if (status === "running") return mode === "validate" ? "Validating" : "Running";
    return status.replaceAll("_", " ");
  }

  async function api(path, options = {}) {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), options.timeout ?? 15000);
    const headers = { Accept: "application/json", ...(options.headers || {}) };
    if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }

    try {
      const url = path.startsWith("/api/") ? path : `/api${path}`;
      const response = await fetch(url, {
        ...options,
        headers,
        signal: controller.signal,
        body: options.body instanceof FormData
          ? options.body
          : options.body && typeof options.body !== "string"
            ? JSON.stringify(options.body)
            : options.body
      });
      const contentType = response.headers.get("content-type") || "";
      const payload = contentType.includes("application/json")
        ? await response.json()
        : await response.text();
      if (!response.ok) {
        const message = get(payload, ["detail", "message", "error"], payload || `Request failed (${response.status})`);
        const error = new Error(typeof message === "string" ? message : JSON.stringify(message));
        error.status = response.status;
        throw error;
      }
      return payload;
    } catch (error) {
      if (error.name === "AbortError") throw new Error("The foundry API did not respond in time.");
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function toast(title, message = "", type = "success", timeout = 4600) {
    const fragment = ui.toastTemplate.content.cloneNode(true);
    const node = $(".toast", fragment);
    node.classList.add(type);
    $("strong", node).textContent = title;
    $("p span", node).textContent = message;
    const use = $("i use", node);
    use.setAttribute("href", type === "error" ? "#i-alert" : type === "warning" ? "#i-alert" : "#i-check");
    const dismiss = () => {
      node.style.opacity = "0";
      node.style.transform = "translateY(6px)";
      window.setTimeout(() => node.remove(), 180);
    };
    $("button", node).addEventListener("click", dismiss);
    ui.toastRegion.append(node);
    window.setTimeout(dismiss, timeout);
  }

  function setLoading(element, active) {
    if (!element) return;
    element.classList.toggle("is-loading", active);
    element.setAttribute("aria-busy", String(active));
  }

  function setRuntimeNode(name, text, tone) {
    const item = document.querySelector(`[data-runtime="${name}"]`);
    if (!item) return;
    item.classList.remove("is-ready", "is-warning", "is-error");
    if (tone) item.classList.add(`is-${tone}`);
    const target = name === "api" ? ui.apiStatus : name === "compute" ? ui.computeStatus : ui.stackStatus;
    target.textContent = text;
  }

  function setConnection(connected, quiet = false) {
    state.connected = connected;
    ui.liveIndicator.classList.toggle("is-connected", connected);
    if (connected) {
      setRuntimeNode("api", "Online", "ready");
      ui.footerRuntime.textContent = "Local control plane · API online";
      return;
    }
    setRuntimeNode("api", "Offline", "error");
    ui.footerRuntime.textContent = "Local control plane · API unavailable";
    const now = Date.now();
    if (!quiet && now - state.lastConnectionToast > 12000) {
      toast("Foundry API unavailable", "The workspace will keep retrying. Check that the local server is running.", "error", 6500);
      state.lastConnectionToast = now;
    }
  }

  async function loadHealth(quiet = false) {
    try {
      state.health = await api(API_ENDPOINTS.health, { timeout: 6000 });
      setConnection(true, quiet);
      return state.health;
    } catch (error) {
      setConnection(false, quiet);
      throw error;
    }
  }

  async function loadSystem(quiet = false) {
    try {
      state.system = await api(API_ENDPOINTS.system);
      renderSystem();
      return state.system;
    } catch (error) {
      renderSystem(error);
      if (!quiet) toast("Readiness check failed", error.message, "error");
      throw error;
    }
  }

  async function loadOverview() {
    try {
      state.overview = await api(API_ENDPOINTS.overview);
      renderMetrics();
      return state.overview;
    } catch {
      state.overview = null;
      renderMetrics();
      return null;
    }
  }

  async function loadDatasets(quiet = false) {
    try {
      const payload = await api(API_ENDPOINTS.datasets);
      state.datasets = listFrom(payload, ["items", "datasets"]);
      if (state.selectedDatasetId && !state.datasets.some((item) => idOf(item) === state.selectedDatasetId)) {
        state.selectedDatasetId = null;
      }
      renderDatasets();
      updateLaunchReadiness();
      return state.datasets;
    } catch (error) {
      state.datasets = [];
      renderDatasets(error);
      if (!quiet) toast("Could not load datasets", error.message, "error");
      throw error;
    }
  }

  async function loadJobs(quiet = false) {
    try {
      const payload = await api(API_ENDPOINTS.jobs);
      const overviewJobs = listFrom(state.overview, ["recent_jobs"]);
      state.jobs = listFrom(payload, ["items", "jobs", "runs"]);
      if (!state.jobs.length && overviewJobs.length) state.jobs = overviewJobs;
      const active = state.jobs.find((job) => idOf(job) === state.activeJobId && isActive(job))
        || state.jobs.find(isActive);
      state.activeJobId = active ? idOf(active) : null;
      if (state.selectedJobId && !state.jobs.some((job) => idOf(job) === state.selectedJobId)) {
        state.selectedJobId = null;
      }
      renderJobs();
      renderLiveRail();
      renderMetrics();
      return state.jobs;
    } catch (error) {
      if (!quiet) toast("Could not load runs", error.message, "error");
      renderJobs(error);
      throw error;
    }
  }

  async function loadModels(quiet = false) {
    try {
      const payload = await api(API_ENDPOINTS.models);
      state.models = listFrom(payload, ["items", "models", "artifacts"]);
      renderModels();
      if (state.system) renderSystem();
      renderMetrics();
      return state.models;
    } catch (error) {
      if (!quiet) toast("Could not load registry", error.message, "error");
      renderModels(error);
      throw error;
    }
  }

  async function loadEvents(quiet = true) {
    try {
      const payload = await api(API_ENDPOINTS.events);
      state.events = listFrom(payload, ["items", "events"]);
      renderEvents();
      return state.events;
    } catch (error) {
      if (!quiet) toast("Could not load events", error.message, "error");
      return [];
    }
  }

  async function refreshAll({ quiet = false } = {}) {
    if (state.loading) return;
    state.loading = true;
    setLoading(ui.refreshAll, true);
    let healthy = true;
    try {
      await loadHealth(quiet);
    } catch {
      healthy = false;
    }
    if (healthy) {
      await Promise.allSettled([
        loadSystem(true),
        loadOverview(),
        loadDatasets(true),
        loadModels(true),
        loadEvents(true)
      ]);
      await loadJobs(true).catch(() => {});
      if (!quiet) toast("Foundry refreshed", "Datasets, runs, registry, and readiness are current.");
    } else {
      renderMetrics();
      renderSystem(new Error("API offline"));
      renderDatasets(new Error("API offline"));
      renderJobs(new Error("API offline"));
      renderModels(new Error("API offline"));
    }
    state.loading = false;
    setLoading(ui.refreshAll, false);
    updateLaunchReadiness();
  }

  function renderMetrics() {
    const stats = get(state.overview, ["stats"], state.overview || {});
    const active = state.jobs.filter(isActive).length;
    ui.metricDatasets.textContent = compactNumber(get(stats, ["datasets", "dataset_count"], state.datasets.length));
    ui.metricRuns.textContent = compactNumber(get(stats, ["runs", "jobs", "job_count"], state.jobs.length));
    ui.metricModels.textContent = compactNumber(get(stats, ["models", "model_count"], state.models.length));
    ui.metricActive.textContent = compactNumber(get(stats, ["active", "active_jobs"], active));
  }

  function datasetMeta(item) {
    const analysis = get(item, ["analysis", "profile", "stats"], {});
    return {
      id: idOf(item),
      name: get(item, ["name", "filename", "file_name", "source_name"], idOf(item, "Untitled dataset")),
      rows: number(get(item, ["row_count", "records", "record_count", "sample_count", "examples"], get(analysis, ["row_count", "records", "sample_count"], 0))),
      size: number(get(item, ["size_bytes", "file_size", "bytes"], 0)),
      schema: String(get(item, ["schema_type", "format", "detected_schema", "task_type"], get(analysis, ["schema_type", "format", "detected_schema"], "JSON"))),
      quality: get(item, ["quality_score", "quality.quality_score", "score"], get(analysis, ["quality_score", "quality"], null)),
      created: get(item, ["created_at", "uploaded_at", "timestamp"], null)
    };
  }

  function renderDatasets(error = null) {
    ui.datasetCount.textContent = String(state.datasets.length);
    if (error) {
      ui.datasetList.innerHTML = `
        <div class="deck-empty">
          <svg aria-hidden="true"><use href="#i-alert"></use></svg>
          <strong>Dataset API unavailable</strong>
          <span>Start the local server, then refresh this bay.</span>
        </div>`;
      renderDatasetFocus();
      return;
    }
    if (!state.datasets.length) {
      ui.datasetList.innerHTML = `
        <div class="deck-empty">
          <svg aria-hidden="true"><use href="#i-database"></use></svg>
          <strong>No source files yet</strong>
          <span>Upload JSON or JSONL to begin.</span>
        </div>`;
      renderDatasetFocus();
      return;
    }
    ui.datasetList.innerHTML = state.datasets.map((item) => {
      const meta = datasetMeta(item);
      const selected = meta.id === state.selectedDatasetId;
      return `
        <div class="dataset-item${selected ? " is-selected" : ""}" data-dataset-id="${escapeHtml(meta.id)}">
          <i>${meta.schema.toUpperCase().includes("JSONL") ? "JL" : "JS"}</i>
          <button type="button" class="dataset-select" aria-pressed="${selected}" title="Select ${escapeHtml(meta.name)}">
            <span class="dataset-item-copy"><strong>${escapeHtml(meta.name)}</strong><span>${compactNumber(meta.rows)} records · ${meta.size ? bytes(meta.size) : meta.schema}</span></span>
          </button>
          <span class="dataset-item-actions">
            <button type="button" class="dataset-delete" data-delete-dataset="${escapeHtml(meta.id)}" aria-label="Delete ${escapeHtml(meta.name)}" title="Delete dataset">
              <svg aria-hidden="true"><use href="#i-trash"></use></svg>
            </button>
          </span>
        </div>`;
    }).join("");
    renderDatasetFocus();
  }

  function renderDatasetFocus() {
    const item = state.datasets.find((dataset) => idOf(dataset) === state.selectedDatasetId);
    if (!item) {
      ui.datasetFocus.classList.add("empty");
      ui.datasetFocus.innerHTML = `
        <div class="empty-illustration" aria-hidden="true"><svg><use href="#i-database"></use></svg></div>
        <strong>No dataset selected</strong>
        <span>Upload or select a source to unlock recipe recommendations.</span>`;
      return;
    }
    const meta = datasetMeta(item);
    const quality = meta.quality === null ? "—" : `${Math.round(number(meta.quality) <= 1 ? number(meta.quality) * 100 : number(meta.quality))}%`;
    ui.datasetFocus.classList.remove("empty");
    ui.datasetFocus.innerHTML = `
      <div class="empty-illustration" aria-hidden="true"><svg><use href="#i-database"></use></svg></div>
      <strong title="${escapeHtml(meta.name)}">${escapeHtml(meta.name)}</strong>
      <span>${escapeHtml(meta.schema)} source selected for this build recipe.</span>
      <div class="dataset-stats">
        <span><b>${compactNumber(meta.rows)}</b><small>Records</small></span>
        <span><b>${quality}</b><small>Quality</small></span>
        <span><b>${meta.size ? bytes(meta.size) : "—"}</b><small>Size</small></span>
      </div>`;
  }

  async function analyzeDataset(file) {
    if (!file) return;
    const extension = file.name.toLowerCase().split(".").pop();
    if (!["json", "jsonl"].includes(extension)) {
      toast("Unsupported source file", "Choose a .json or .jsonl dataset.", "error");
      ui.datasetFile.value = "";
      return;
    }
    if (!state.connected) {
      toast("Foundry API is offline", "Start the server before uploading a dataset.", "error");
      ui.datasetFile.value = "";
      return;
    }

    ui.uploadProgress.hidden = false;
    ui.uploadFileName.textContent = file.name;
    const form = new FormData();
    form.append("file", file, file.name);
    try {
      const payload = await api(API_ENDPOINTS.analyzeDataset, { method: "POST", body: form, timeout: 120000 });
      const dataset = unwrap(payload, ["dataset", "item", "analysis"]);
      const newId = idOf(dataset, get(payload, ["dataset_id", "id"], ""));
      await loadDatasets(true);
      if (newId && state.datasets.some((item) => idOf(item) === newId)) {
        state.selectedDatasetId = newId;
      } else if (state.datasets.length) {
        state.selectedDatasetId = idOf(state.datasets[0]);
      }
      renderDatasets();
      updateLaunchReadiness();
      const rows = datasetMeta(dataset).rows;
      toast("Dataset analyzed", rows ? `${compactNumber(rows)} records are ready for recipe design.` : `${file.name} is ready for recipe design.`);
    } catch (error) {
      toast("Dataset analysis failed", error.message, "error", 7000);
    } finally {
      ui.uploadProgress.hidden = true;
      ui.datasetFile.value = "";
    }
  }

  async function deleteDataset(datasetId) {
    const item = state.datasets.find((dataset) => idOf(dataset) === datasetId);
    const name = datasetMeta(item || {}).name;
    const confirmed = window.confirm(`Delete "${name}" from the foundry dataset bay?\n\nExisting run records will not be removed.`);
    if (!confirmed) return;
    try {
      await api(`/datasets/${encodeURIComponent(datasetId)}`, { method: "DELETE" });
      if (state.selectedDatasetId === datasetId) state.selectedDatasetId = null;
      await loadDatasets(true);
      toast("Dataset removed", `${name} was removed from this workspace.`, "warning");
    } catch (error) {
      toast("Could not delete dataset", error.message, "error");
    }
  }

  function setRecipeState(label, recommended = false) {
    ui.recipeState.innerHTML = `<span></span> ${escapeHtml(label)}`;
    ui.recipeState.classList.toggle("is-recommended", recommended);
  }

  function markRecipeDirty() {
    $$(".preset").forEach((button) => button.classList.remove("is-active"));
    setRecipeState("Edited recipe", false);
    updateLaunchReadiness();
  }

  function applyPreset(name, notify = true) {
    const preset = PRESETS[name];
    if (!preset) return;
    ui.method.value = preset.method;
    ui.rank.value = String(preset.rank);
    ui.epochs.value = String(preset.epochs);
    ui.context.value = String(preset.context);
    const radio = $(`input[name="execution_mode"][value="${preset.mode}"]`);
    if (radio) radio.checked = true;
    $$(".preset").forEach((button) => button.classList.toggle("is-active", button.dataset.preset === name));
    setRecipeState(`${name === "validation" ? "Dry run" : name.replace("-", " ")} preset`, false);
    updateExecutionCopy();
    updateLaunchReadiness();
    if (notify) {
      const wording = preset.mode === "validate"
        ? "Validation mode selected. This recipe will not train a model."
        : `${preset.method.toUpperCase()} rank ${preset.rank} · ${preset.epochs} epoch${preset.epochs === 1 ? "" : "s"}.`;
      toast("Recipe preset applied", wording);
    }
  }

  function applyRecommendedRecipe(recipe) {
    const method = String(get(recipe, ["method", "training_method", "tuning_method"], ui.method.value)).toLowerCase();
    if ([...ui.method.options].some((option) => option.value === method)) ui.method.value = method;
    ui.rank.value = String(number(get(recipe, ["lora_rank", "rank"], ui.rank.value), number(ui.rank.value)));
    ui.epochs.value = String(number(get(recipe, ["epochs", "num_train_epochs"], ui.epochs.value), number(ui.epochs.value)));
    const context = String(number(get(recipe, ["max_seq_length", "context_length", "sequence_length"], ui.context.value), number(ui.context.value)));
    if ([...ui.context.options].some((option) => option.value === context)) ui.context.value = context;
    if (get(recipe, ["offline"], undefined) !== undefined) ui.offline.checked = Boolean(recipe.offline);
    const recommendedMode = get(recipe, ["execution_mode"], null);
    if (recommendedMode) {
      const radio = $(`input[name="execution_mode"][value="${recommendedMode}"]`);
      if (radio) radio.checked = true;
    }
    $$(".preset").forEach((button) => button.classList.remove("is-active"));
    setRecipeState("Recommended recipe", true);
    updateExecutionCopy();
    updateLaunchReadiness();
  }

  async function recommendRecipe() {
    if (!state.selectedDatasetId) {
      toast("Select a dataset first", "The recommender needs source statistics to size a recipe.", "warning");
      return;
    }
    const modelId = ui.modelId.value.trim();
    if (!modelId) {
      toast("Student model required", "Enter a model ID before requesting a recipe.", "warning");
      ui.modelId.focus();
      return;
    }
    setLoading(ui.recommend, true);
    ui.recommend.disabled = true;
    try {
      const payload = await api(API_ENDPOINTS.recommendRecipe, {
        method: "POST",
        body: {
          model_id: modelId,
          dataset_id: state.selectedDatasetId,
          deployment_target: ui.deployment.value,
          priority: ui.priority.value,
          offline: ui.offline.checked,
          execution_mode: currentMode(),
          goal: `Build a compact ${ui.priority.value} assistant for ${ui.deployment.value} deployment`,
          epochs: number(ui.epochs.value, 1),
          rank: number(ui.rank.value, 8),
          max_seq_length: number(ui.context.value, 512)
        }
      });
      const recipe = unwrap(payload, ["recipe", "recommendation"]);
      applyRecommendedRecipe(recipe);
      const warnings = get(payload, ["warnings"], []);
      const reasoning = get(payload, ["reasoning", "reason", "summary"], "");
      ui.recommendationCopy.textContent = Array.isArray(reasoning)
        ? reasoning.join(" ")
        : reasoning || "Recipe sized from the selected source and runtime constraints.";
      if (Array.isArray(warnings) && warnings.length) {
        toast("Recipe recommended with notes", warnings.map(String).join(" · "), "warning", 8000);
      } else {
        toast("Recipe recommended", "Review the adaptation controls before launch.");
      }
    } catch (error) {
      toast("Recommendation failed", error.message, "error", 7000);
    } finally {
      setLoading(ui.recommend, false);
      updateLaunchReadiness();
    }
  }

  function currentMode() {
    return $('input[name="execution_mode"]:checked')?.value || "validate";
  }

  function updateExecutionCopy() {
    const mode = currentMode();
    ui.launchLabel.textContent = mode === "validate" ? "Validate pipeline" : "Launch training";
    if (mode === "validate") {
      ui.launchCopy.textContent = "Checks data, model access, and recipe compatibility. It will not train model weights.";
    } else {
      ui.launchCopy.textContent = "Authorized training will adapt weights, evaluate output, and register artifacts.";
    }
  }

  function trainingReadyForMethod() {
    const system = state.system || {};
    const method = ui.method.value;
    if (method === "qlora") {
      return Boolean(get(system, [
        "qlora_training_ready", "capabilities.qlora", "training.qlora_ready"
      ], false));
    }
    return Boolean(get(system, [
        "lora_training_ready", "training_ready", "capabilities.lora_training",
        "capabilities.lora", "training.lora_ready"
      ], false));
  }

  function updateLaunchReadiness() {
    const hasDataset = Boolean(state.selectedDatasetId);
    const hasModel = Boolean(ui.modelId.value.trim());
    const authorized = ui.rights.checked;
    const mode = currentMode();
    const stackReady = mode === "validate" || trainingReadyForMethod();
    const catalogModel = state.models.find((model) => idOf(model) === ui.modelId.value.trim());
    const modelSupported = !state.models.length || Boolean(catalogModel);
    const cacheReady = mode === "validate" || !ui.offline.checked || catalogModel?.cached === true;
    const ready = state.connected && hasDataset && hasModel && authorized && stackReady && modelSupported && cacheReady;
    ui.launchJob.disabled = !ready;
    ui.recommend.disabled = !state.connected || !hasDataset || !hasModel;

    if (!state.connected) {
      ui.launchTitle.textContent = "Foundry API is offline";
    } else if (!hasDataset) {
      ui.launchTitle.textContent = "Select a dataset to continue";
    } else if (!hasModel) {
      ui.launchTitle.textContent = "Enter a student model ID";
    } else if (!modelSupported) {
      ui.launchTitle.textContent = "Choose a supported student model";
    } else if (!cacheReady) {
      ui.launchTitle.textContent = "Cache this student model before training";
    } else if (!stackReady) {
      ui.launchTitle.textContent = `${ui.method.value.toUpperCase()} is unavailable on this runtime`;
    } else if (!authorized) {
      ui.launchTitle.textContent = "Confirm the execution contract";
    } else {
      ui.launchTitle.textContent = mode === "validate" ? "Ready for pipeline validation" : "Ready to start authorized training";
    }
    updateExecutionCopy();
  }

  function buildJobPayload() {
    const recipe = {
      goal: `Build a compact ${ui.priority.value} assistant for ${ui.deployment.value} deployment`,
      method: ui.method.value,
      rank: number(ui.rank.value, 8),
      epochs: number(ui.epochs.value, 1),
      max_seq_length: number(ui.context.value, 512),
      deployment_target: ui.deployment.value,
      local_files_only: ui.offline.checked
    };
    return {
      dataset_id: state.selectedDatasetId,
      model_id: ui.modelId.value.trim(),
      method: ui.method.value,
      lora_rank: number(ui.rank.value, 8),
      epochs: number(ui.epochs.value, 1),
      max_seq_length: number(ui.context.value, 512),
      deployment_target: ui.deployment.value,
      offline: ui.offline.checked,
      execution_mode: currentMode(),
      rights_confirmed: ui.rights.checked,
      recipe
    };
  }

  async function launchJob(event) {
    event?.preventDefault();
    updateLaunchReadiness();
    if (ui.launchJob.disabled) {
      if (!state.selectedDatasetId) toast("Dataset required", "Select or upload source data before launch.", "warning");
      else if (!ui.rights.checked) toast("Authorization required", "Confirm your rights to use the dataset and model.", "warning");
      return;
    }

    const payload = buildJobPayload();
    const training = payload.execution_mode === "train";
    setLoading(ui.launchJob, true);
    ui.launchJob.disabled = true;
    ui.launchLabel.textContent = training ? "Starting training…" : "Starting validation…";
    try {
      const response = await api(API_ENDPOINTS.jobs, { method: "POST", body: payload, timeout: 30000 });
      const job = unwrap(response, ["job", "run"]);
      const jobId = idOf(job, get(response, ["job_id", "id"], ""));
      state.activeJobId = jobId || state.activeJobId;
      state.selectedJobId = jobId || state.selectedJobId;
      toast(
        training ? "Training job queued" : "Validation job queued",
        training
          ? "The Live Rail will follow adaptation, evaluation, and registration."
          : "The Live Rail will report preflight results. No weights are being trained."
      );
      await Promise.allSettled([loadJobs(true), loadEvents(true), loadOverview()]);
      document.getElementById("live-rail").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      toast(training ? "Training did not start" : "Validation did not start", error.message, "error", 7500);
    } finally {
      setLoading(ui.launchJob, false);
      updateLaunchReadiness();
    }
  }

  function filteredJobs() {
    const query = ui.runSearch.value.trim().toLowerCase();
    return state.jobs.filter((job) => {
      const statusMatch = state.jobFilter === "all"
        || (state.jobFilter === "active" && isActive(job))
        || (state.jobFilter === "completed" && isSuccess(job))
        || (state.jobFilter === "failed" && isFailed(job));
      if (!statusMatch) return false;
      if (!query) return true;
      const config = jobConfig(job);
      return `${idOf(job)} ${config.model} ${normalizedStatus(job)} ${config.method}`.toLowerCase().includes(query);
    });
  }

  function renderJobs(error = null) {
    ui.runsCount.textContent = String(state.jobs.length);
    if (error && !state.jobs.length) {
      ui.runBody.innerHTML = `<tr class="table-empty"><td colspan="7">Run history is unavailable while the API is offline.</td></tr>`;
      return;
    }
    const jobs = filteredJobs();
    if (!jobs.length) {
      ui.runBody.innerHTML = `<tr class="table-empty"><td colspan="7">${state.jobs.length ? "No runs match this filter." : "No runs yet. Configure the Build Canvas and launch a validation or training job."}</td></tr>`;
      return;
    }
    ui.runBody.innerHTML = jobs.map((job) => {
      const id = idOf(job);
      const config = jobConfig(job);
      const status = normalizedStatus(job);
      const created = get(job, ["created_at", "started_at", "timestamp"], null);
      const selected = state.selectedJobId === id;
      const shortId = truncate(id, 13);
      return `
        <tr data-job-id="${escapeHtml(id)}" class="${selected ? "is-selected" : ""}" tabindex="0" aria-selected="${selected}">
          <td><span class="run-name"><strong>${escapeHtml(get(job, ["name", "run_name"], `Run ${shortId}`))}</strong><span>${escapeHtml(shortId)}</span></span></td>
          <td><span class="mode-label ${config.mode}">${config.mode === "validate" ? "Validation" : "Training"}</span></td>
          <td><span class="model-cell"><strong title="${escapeHtml(config.model)}">${escapeHtml(baseName(config.model))}</strong><span>${escapeHtml(config.deployment)}</span></span></td>
          <td>${escapeHtml(String(config.method).toUpperCase())} · r${escapeHtml(config.rank)} · ${escapeHtml(config.epochs)}e</td>
          <td><span class="status-badge ${statusTone(status)}">${escapeHtml(statusLabel(job))}</span></td>
          <td>${escapeHtml(dateTime(created))}</td>
          <td><button type="button" class="row-action" data-select-job="${escapeHtml(id)}" aria-label="Inspect run ${escapeHtml(shortId)}"><svg aria-hidden="true"><use href="#i-chevron"></use></svg></button></td>
        </tr>`;
    }).join("");
    ui.copyManifest.disabled = !state.selectedJobId;
    renderEvaluation();
  }

  function jobProgress(job) {
    const explicit = number(get(job, ["progress", "progress_percent", "percent_complete"], NaN), NaN);
    if (Number.isFinite(explicit)) return explicit <= 1 ? Math.round(explicit * 100) : Math.round(explicit);
    const status = normalizedStatus(job);
    const mapping = {
      pending: 3, queued: 6, preparing: 13, validating: 24, running: 40,
      training: 52, evaluating: 76, exporting: 90, complete: 100,
      completed: 100, ready: 100, succeeded: 100, validated: 100
    };
    return mapping[status] ?? 0;
  }

  function renderLiveRail() {
    const job = state.jobs.find((item) => idOf(item) === state.activeJobId)
      || state.jobs.find((item) => idOf(item) === state.selectedJobId)
      || state.jobs[0];
    if (!job) {
      ui.activeJob.innerHTML = `
        <div class="rail-empty">
          <span class="radar" aria-hidden="true"><i></i></span>
          <strong>The rail is clear</strong>
          <p>Launch a validation or training job to follow every stage here.</p>
        </div>`;
      renderStages(null);
      return;
    }
    const id = idOf(job);
    const config = jobConfig(job);
    const status = normalizedStatus(job);
    const progress = Math.max(0, Math.min(100, jobProgress(job)));
    const active = isActive(job);
    const modeTitle = config.mode === "validate" ? "Pipeline validation" : "Model training";
    ui.activeJob.innerHTML = `
      <div class="active-job-card">
        <div class="job-card-top">
          <div class="job-card-id"><span>${escapeHtml(modeTitle.toUpperCase())} · ${escapeHtml(truncate(id, 17))}</span><strong title="${escapeHtml(config.model)}">${escapeHtml(baseName(config.model))}</strong></div>
          <span class="status-badge ${statusTone(status)}">${escapeHtml(statusLabel(job))}</span>
        </div>
        <div>
          <div class="job-progress-copy"><span>${config.mode === "validate" ? "VALIDATION PROGRESS" : "FOUNDRY PROGRESS"}</span><strong>${progress}%</strong></div>
          <div class="job-progress-bar" style="--progress:${progress}%"><i></i></div>
        </div>
        <div class="active-job-meta">
          <span><small>RECIPE</small><strong>${escapeHtml(String(config.method).toUpperCase())} · r${escapeHtml(config.rank)}</strong></span>
          <span><small>CONTEXT</small><strong>${escapeHtml(config.context)} tokens</strong></span>
          <span><small>MODE</small><strong>${config.mode === "validate" ? "No weight updates" : `${escapeHtml(config.epochs)} epoch training`}</strong></span>
          <span><small>RUNTIME</small><strong>${config.offline ? "Offline cache" : "Connected cache"}</strong></span>
        </div>
        <div class="job-card-actions">
          <button type="button" class="button button-quiet" data-inspect-active="${escapeHtml(id)}">Inspect run</button>
          ${active ? `<button type="button" class="button button-quiet" data-cancel-job="${escapeHtml(id)}"><svg aria-hidden="true"><use href="#i-stop"></use></svg> Cancel</button>` : ""}
        </div>
      </div>`;
    renderStages(job);
  }

  function canonicalStage(job) {
    const status = normalizedStatus(job);
    const stage = String(get(job, ["stage", "phase"], status)).toLowerCase();
    if (SUCCESS_STATUSES.has(status) || ["completed", "complete", "ready"].includes(stage)) return "complete";
    if (["pending", "queued"].includes(stage)) return "queued";
    if (["starting", "preparing", "dataset", "preflight", "plan", "load_model", "validating", "running"].includes(stage)) return "validating";
    if (["train", "training"].includes(stage)) return "training";
    if (["evaluate", "evaluating", "evaluation"].includes(stage)) return "evaluating";
    if (["save_adapter", "package", "export", "exporting"].includes(stage)) return "exporting";
    return stage;
  }

  function renderStages(job) {
    const items = $$("li", ui.stages);
    items.forEach((item) => item.classList.remove("is-active", "is-complete"));
    if (!job) {
      ui.stageProgress.textContent = "0 / 5";
      items.forEach((item) => {
        item.hidden = false;
        const stage = item.dataset.stage;
        const names = {
          queued: ["Queued", "Awaiting worker"],
          validating: ["Validate", "Data & runtime"],
          training: ["Adapt", "Weight update"],
          evaluating: ["Evaluate", "Quality gate"],
          exporting: ["Register", "Artifacts & manifest"]
        };
        $("strong", item).textContent = names[stage][0];
        $("small", item).textContent = names[stage][1];
      });
      return;
    }
    const mode = executionMode(job);
    const stage = canonicalStage(job);
    if (mode === "validate") {
      items.forEach((item) => {
        const isRelevant = ["queued", "validating"].includes(item.dataset.stage);
        item.hidden = !isRelevant;
      });
      const sequence = ["queued", "validating"];
      const currentIndex = stage === "complete" ? sequence.length : Math.max(0, sequence.indexOf(stage));
      sequence.forEach((name, index) => {
        const item = $(`[data-stage="${name}"]`, ui.stages);
        if (stage === "complete" || index < currentIndex) item.classList.add("is-complete");
        else if (index === currentIndex && isActive(job)) item.classList.add("is-active");
      });
      const validateItem = $('[data-stage="validating"]', ui.stages);
      $("strong", validateItem).textContent = "Validate pipeline";
      $("small", validateItem).textContent = "No weight updates";
      const done = stage === "complete" ? 2 : Math.max(0, currentIndex);
      ui.stageProgress.textContent = `${done} / 2`;
      return;
    }

    const reportedStages = listFrom(job.stages || [], ["items", "stages"])
      .map((item) => String(get(item, ["name", "stage"], "")).toLowerCase());
    const hasEvaluationStage = reportedStages.some((name) => ["evaluate", "evaluating", "evaluation"].includes(name));
    const sequence = hasEvaluationStage
      ? TRAIN_STAGES
      : TRAIN_STAGES.filter((name) => name !== "evaluating");
    items.forEach((item) => {
      item.hidden = item.dataset.stage === "evaluating" && !hasEvaluationStage;
      const names = {
        queued: ["Queued", "Awaiting worker"],
        validating: ["Validate", "Data & runtime"],
        training: ["Adapt", "Weight update"],
        evaluating: ["Evaluate", "Quality gate"],
        exporting: ["Register", "Artifacts & manifest"]
      };
      $("strong", item).textContent = names[item.dataset.stage][0];
      $("small", item).textContent = names[item.dataset.stage][1];
    });
    const currentIndex = stage === "complete" ? sequence.length : Math.max(0, sequence.indexOf(stage));
    sequence.forEach((name, index) => {
      const item = $(`[data-stage="${name}"]`, ui.stages);
      if (stage === "complete" || index < currentIndex) item.classList.add("is-complete");
      else if (index === currentIndex && isActive(job)) item.classList.add("is-active");
    });
    const done = stage === "complete" ? sequence.length : Math.max(0, currentIndex);
    ui.stageProgress.textContent = `${done} / ${sequence.length}`;
  }

  async function inspectJob(jobId) {
    state.selectedJobId = jobId;
    let job = state.jobs.find((item) => idOf(item) === jobId);
    try {
      const payload = await api(`/jobs/${encodeURIComponent(jobId)}`);
      const detail = unwrap(payload, ["job", "run"]);
      if (detail && typeof detail === "object") {
        const index = state.jobs.findIndex((item) => idOf(item) === jobId);
        if (index >= 0) state.jobs[index] = { ...state.jobs[index], ...detail };
        else state.jobs.unshift(detail);
        job = detail;
      }
    } catch {
      // List data remains useful if a detail endpoint is temporarily unavailable.
    }
    if (job && isActive(job)) state.activeJobId = jobId;
    renderJobs();
    renderLiveRail();
    renderEvaluation();
    ui.copyManifest.disabled = false;
  }

  async function cancelJob(jobId) {
    const job = state.jobs.find((item) => idOf(item) === jobId);
    if (!job || !isActive(job)) return;
    const noun = executionMode(job) === "validate" ? "validation" : "training";
    if (!window.confirm(`Cancel this ${noun} job?\n\nPartial artifacts may be retained for diagnostics.`)) return;
    try {
      await api(`/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      toast("Cancellation requested", `The worker is stopping the ${noun} job.`, "warning");
      await loadJobs(true);
      await loadEvents(true);
    } catch (error) {
      toast("Could not cancel job", error.message, "error");
    }
  }

  function eventMeta(event) {
    const level = String(get(event, ["level", "severity", "type"], "info")).toLowerCase();
    return {
      id: idOf(event, get(event, ["event_id"], "")),
      title: get(event, ["title", "event", "type", "action"], "Foundry event"),
      message: get(event, ["message", "detail", "description"], ""),
      time: get(event, ["created_at", "timestamp", "time"], null),
      level
    };
  }

  function renderEvents() {
    const events = state.events.filter((event) => {
      if (!state.eventViewClearedAt) return true;
      const timestamp = new Date(eventMeta(event).time).getTime();
      return Number.isNaN(timestamp) || timestamp > state.eventViewClearedAt;
    }).slice(0, 20);
    if (!events.length) {
      ui.eventList.innerHTML = `<div class="event-item muted"><time>—</time><p>Waiting for foundry events</p></div>`;
      return;
    }
    ui.eventList.innerHTML = events.map((event) => {
      const meta = eventMeta(event);
      const error = meta.level.includes("error") || meta.level.includes("fail");
      return `
        <div class="event-item${error ? " is-error" : ""}">
          <time datetime="${escapeHtml(meta.time || "")}">${escapeHtml(clockTime(meta.time))}</time>
          <p><strong>${escapeHtml(String(meta.title).replaceAll("_", " "))}</strong>${meta.message ? `<span>${escapeHtml(meta.message)}</span>` : ""}</p>
        </div>`;
    }).join("");
  }

  function modelMeta(model) {
    return {
      id: idOf(model),
      name: get(model, ["name", "display_name", "model_id", "artifact_name"], idOf(model, "Registered model")),
      base: get(model, ["base_model", "base_model_id", "student_model_id"], ""),
      method: get(model, ["method", "adapter_type", "format"], ""),
      size: number(get(model, ["size_bytes", "artifact_size", "bytes"], 0)),
      score: get(model, ["quality_score", "eval_score", "score"], null),
      created: get(model, ["created_at", "registered_at", "timestamp"], null),
      runId: get(model, ["job_id", "run_id", "source_job_id"], "—"),
      path: get(model, ["path", "artifact_path", "location"], ""),
      cached: get(model, ["cached", "cache.available"], null),
      parameters: get(model, ["parameter_label", "parameters"], "—"),
      license: get(model, ["license"], "—"),
      context: number(get(model, ["context_length"], 0)),
      canTrain: Boolean(get(model, ["execution.train", "can_train"], false)),
      description: get(model, ["description"], "")
    };
  }

  function renderModels(error = null) {
    ui.modelsCount.textContent = String(state.models.length);
    if (error && !state.models.length) {
      ui.modelRegistry.innerHTML = `<div class="deck-empty"><svg aria-hidden="true"><use href="#i-alert"></use></svg><strong>Registry unavailable</strong><span>The local API did not return model records.</span></div>`;
      return;
    }
    if (!state.models.length) {
      ui.modelRegistry.innerHTML = `<div class="deck-empty"><svg aria-hidden="true"><use href="#i-box"></use></svg><strong>No student models reported</strong><span>The backend model catalog is currently empty.</span></div>`;
      return;
    }
    const modelOptions = byId("model-options");
    modelOptions.innerHTML = state.models
      .map((model) => `<option value="${escapeHtml(idOf(model))}"></option>`)
      .join("");
    ui.modelRegistry.innerHTML = state.models.map((model) => {
      const meta = modelMeta(model);
      return `
        <article class="model-card">
          <div class="model-card-head">
            <span class="model-card-icon"><svg aria-hidden="true"><use href="#i-cube"></use></svg></span>
            <div class="model-card-copy"><strong title="${escapeHtml(meta.name)}">${escapeHtml(meta.name)}</strong><span>${escapeHtml(meta.id || meta.runId)}</span></div>
          </div>
          <dl>
            <div><dt>Parameters</dt><dd>${escapeHtml(meta.parameters)}</dd></div>
            <div><dt>License</dt><dd>${escapeHtml(meta.license)}</dd></div>
            <div><dt>Context</dt><dd>${meta.context ? `${compactNumber(meta.context)} tokens` : "—"}</dd></div>
            <div><dt>Local state</dt><dd>${meta.cached === true ? "Cached" : meta.cached === false ? "Not cached" : "Not reported"}</dd></div>
          </dl>
          <footer><span>${meta.canTrain ? "TRAINING CAPABLE" : "VALIDATION AVAILABLE"}</span><button type="button" class="text-button" data-use-model="${escapeHtml(meta.id)}">USE MODEL</button></footer>
        </article>`;
    }).join("");
  }

  function evaluationMetrics(job) {
    const metrics = get(job, ["evaluation", "metrics", "results.metrics", "result.metrics"], {});
    const rawScore = get(metrics, ["quality_score", "score", "overall_score", "pass_rate"], get(job, ["quality_score", "eval_score"], null));
    const score = rawScore === null ? null : Math.max(0, Math.min(100, number(rawScore) <= 1 ? number(rawScore) * 100 : number(rawScore)));
    return {
      score,
      loss: get(metrics, ["eval_loss", "validation_loss", "loss"], null),
      passed: get(metrics, ["samples_passed", "passed", "pass_count"], null),
      total: get(metrics, ["samples_total", "total", "sample_count"], null),
      duration: get(metrics, ["runtime_seconds", "eval_runtime", "duration_seconds"], get(job, ["duration_seconds", "runtime_seconds"], null))
    };
  }

  function renderEvaluation() {
    const job = state.jobs.find((item) => idOf(item) === state.selectedJobId);
    if (!job) {
      ui.evaluationScore.textContent = "—";
      ui.evaluationGrade.textContent = "No evaluation selected";
      ui.evaluationRunName.textContent = "Choose a completed run from the Runs tab.";
      ui.scoreRing.style.setProperty("--score", "0");
      ui.signalGrid.innerHTML = `
        <div><span>Validation loss</span><strong>—</strong><i style="--value:0%"></i></div>
        <div><span>Quality score</span><strong>—</strong><i style="--value:0%"></i></div>
        <div><span>Samples passed</span><strong>—</strong><i style="--value:0%"></i></div>
        <div><span>Runtime</span><strong>—</strong><i style="--value:0%"></i></div>`;
      return;
    }
    const metrics = evaluationMetrics(job);
    const mode = executionMode(job);
    const id = idOf(job);
    ui.evaluationRunName.textContent = `${mode === "validate" ? "Validation evidence" : "Training evaluation"} · ${truncate(id, 18)}`;
    ui.evaluationScore.textContent = metrics.score === null ? "—" : String(Math.round(metrics.score));
    ui.evaluationGrade.textContent = metrics.score === null
      ? (isSuccess(job) ? "Run completed · no score reported" : "Evaluation pending")
      : metrics.score >= 85 ? "Strong quality signal" : metrics.score >= 65 ? "Review recommended" : "Quality gate needs attention";
    ui.scoreRing.style.setProperty("--score", String(metrics.score || 0));
    const passedRatio = metrics.passed !== null && metrics.total
      ? Math.max(0, Math.min(100, (number(metrics.passed) / number(metrics.total)) * 100))
      : 0;
    const lossValue = metrics.loss === null ? 0 : Math.max(0, Math.min(100, 100 - number(metrics.loss) * 25));
    ui.signalGrid.innerHTML = `
      <div><span>Validation loss</span><strong>${metrics.loss === null ? "—" : number(metrics.loss).toFixed(3)}</strong><i style="--value:${lossValue}%"></i></div>
      <div><span>Quality score</span><strong>${metrics.score === null ? "—" : `${Math.round(metrics.score)} / 100`}</strong><i style="--value:${metrics.score || 0}%"></i></div>
      <div><span>Samples passed</span><strong>${metrics.passed === null ? "—" : `${metrics.passed}${metrics.total ? ` / ${metrics.total}` : ""}`}</strong><i style="--value:${passedRatio}%"></i></div>
      <div><span>Runtime</span><strong>${duration(metrics.duration)}</strong><i style="--value:${metrics.duration ? 70 : 0}%"></i></div>`;
  }

  function readinessData(error = null) {
    const system = state.system || {};
    const healthOk = state.connected && !error;
    const torch = Boolean(get(system, ["torch", "dependencies.torch", "libraries.torch", "capabilities.dependencies.torch"], false));
    const transformers = Boolean(get(system, ["transformers", "dependencies.transformers", "libraries.transformers", "capabilities.dependencies.transformers"], false));
    const peft = Boolean(get(system, ["peft", "dependencies.peft", "libraries.peft", "capabilities.dependencies.peft"], false));
    const analyzer = get(system, ["dataset_analyzer_ready", "capabilities.dataset_analysis"], healthOk);
    const cacheFallback = state.models.length ? state.models.some((model) => model.cached === true) : null;
    const cache = get(system, ["model_cache_ready", "cache.available", "offline_cache_available"], cacheFallback);
    const trainingReady = Boolean(get(system, [
      "lora_training_ready", "training_ready", "capabilities.lora_training", "capabilities.lora"
    ], false));
    return [
      { label: "API connection", detail: healthOk ? "Local control plane responding" : "API unavailable", tone: healthOk ? "ready" : "error" },
      { label: "Training runtime", detail: trainingReady ? "Torch, Transformers & PEFT ready" : "Training libraries incomplete", tone: trainingReady ? "ready" : "warning" },
      { label: "Dataset analyzer", detail: analyzer ? "JSON and JSONL inspection ready" : "Analyzer unavailable", tone: analyzer ? "ready" : "warning" },
      { label: "Model cache", detail: cache === true ? "Offline model cache detected" : cache === false ? "No cached models detected" : "Cache status not reported", tone: cache === true ? "ready" : "warning" }
    ];
  }

  function renderSystem(error = null) {
    const system = state.system || {};
    const checks = readinessData(error);
    const readyCount = checks.filter((item) => item.tone === "ready").length;
    const hardError = checks.some((item) => item.tone === "error");
    ui.readinessTitle.textContent = hardError
      ? "Foundry needs attention"
      : readyCount === checks.length
        ? "All reported systems ready"
        : `${readyCount} of ${checks.length} checks ready`;
    ui.readinessCopy.textContent = hardError
      ? "Restore the local API connection before launching jobs."
      : "Capability checks reflect what the backend reports; unsupported features stay disabled.";
    ui.readinessDot.className = hardError || readyCount < checks.length ? "warning" : "ready";
    ui.readinessList.innerHTML = checks.map((check) => `
      <div class="readiness-item ${check.tone}"><i></i><span><strong>${escapeHtml(check.label)}</strong><small>${escapeHtml(check.detail)}</small></span></div>
    `).join("");

    const cuda = Boolean(get(system, ["cuda", "hardware.cuda", "hardware.cuda_available", "gpu.available", "capabilities.cuda"], false));
    const device = get(system, ["device", "hardware.device", "gpu.name"], cuda ? "CUDA accelerator" : "CPU");
    const memory = get(system, ["memory_gb", "hardware.memory_gb", "ram_gb", "system_memory_gb"], null);
    const python = get(system, ["python_version", "versions.python", "runtime.python"], "Not reported");
    const runtime = get(system, ["platform", "os", "runtime.platform"], "Local");
    ui.systemFacts.innerHTML = `
      <div><dt>Device</dt><dd title="${escapeHtml(device)}">${escapeHtml(device)}</dd></div>
      <div><dt>Memory</dt><dd>${memory ? `${number(memory).toFixed(1)} GB` : "Not reported"}</dd></div>
      <div><dt>Python</dt><dd>${escapeHtml(python)}</dd></div>
      <div><dt>Runtime</dt><dd>${escapeHtml(runtime)}</dd></div>`;

    const deviceLabel = cuda ? "GPU ready" : get(system, ["device", "hardware.device"], "CPU");
    setRuntimeNode("compute", String(deviceLabel), cuda ? "ready" : "warning");
    const trainReady = checks[1].tone === "ready";
    setRuntimeNode("stack", trainReady ? "Ready" : "Limited", trainReady ? "ready" : "warning");
    updateLaunchReadiness();
  }

  function copyManifest() {
    const job = state.jobs.find((item) => idOf(item) === state.selectedJobId);
    if (!job) return;
    const config = jobConfig(job);
    const manifest = {
      schema: "distill-forge.run-manifest/v1",
      run_id: idOf(job),
      execution_mode: config.mode,
      outcome: config.mode === "validate" && isSuccess(job) ? "validated_not_trained" : normalizedStatus(job),
      status: normalizedStatus(job),
      dataset_id: config.dataset,
      student_model_id: config.model,
      recipe: {
        method: config.method,
        lora_rank: config.rank,
        epochs: config.epochs,
        max_seq_length: config.context,
        deployment_target: config.deployment,
        offline: config.offline
      },
      metrics: get(job, ["evaluation", "metrics", "results.metrics"], null),
      artifacts: get(job, ["artifacts", "outputs", "result.artifacts"], []),
      created_at: get(job, ["created_at", "started_at"], null),
      completed_at: get(job, ["completed_at", "finished_at"], null)
    };
    navigator.clipboard.writeText(JSON.stringify(manifest, null, 2))
      .then(() => toast("Run manifest copied", config.mode === "validate" ? "Manifest marks this run as validation, not training." : "Recipe, metrics, and artifacts are on your clipboard."))
      .catch(() => toast("Clipboard unavailable", "Your browser blocked clipboard access.", "error"));
  }

  function activateTab(tab) {
    const tabs = $$('[role="tab"]', $(".deck-tabs"));
    tabs.forEach((candidate) => {
      const selected = candidate === tab;
      candidate.setAttribute("aria-selected", String(selected));
      candidate.tabIndex = selected ? 0 : -1;
      const panel = byId(candidate.getAttribute("aria-controls"));
      panel.hidden = !selected;
    });
  }

  function openTab(id, scroll = true) {
    const tab = byId(id);
    if (!tab) return;
    activateTab(tab);
    if (scroll) tab.scrollIntoView({ behavior: "smooth", block: "center" });
    tab.focus({ preventScroll: true });
  }

  function openCommandPalette() {
    if (!ui.commandDialog.open) ui.commandDialog.showModal();
    ui.commandSearch.value = "";
    filterCommands();
    window.setTimeout(() => ui.commandSearch.focus(), 0);
  }

  function filterCommands() {
    const query = ui.commandSearch.value.trim().toLowerCase();
    const buttons = $$("button[data-command]", ui.commandList);
    buttons.forEach((button) => {
      button.hidden = Boolean(query) && !button.textContent.toLowerCase().includes(query);
      button.classList.remove("is-focused");
    });
    buttons.find((button) => !button.hidden)?.classList.add("is-focused");
  }

  function moveCommandFocus(direction) {
    const buttons = $$("button[data-command]", ui.commandList).filter((button) => !button.hidden);
    if (!buttons.length) return;
    const index = buttons.findIndex((button) => button.classList.contains("is-focused"));
    buttons.forEach((button) => button.classList.remove("is-focused"));
    const next = index < 0 ? 0 : (index + direction + buttons.length) % buttons.length;
    buttons[next].classList.add("is-focused");
    buttons[next].scrollIntoView({ block: "nearest" });
  }

  function runCommand(name) {
    ui.commandDialog.close();
    if (name === "upload") {
      document.getElementById("dataset-bay").scrollIntoView({ behavior: "smooth", block: "start" });
      window.setTimeout(() => ui.datasetFile.click(), 250);
    } else if (name === "recommend") {
      document.getElementById("build-canvas").scrollIntoView({ behavior: "smooth", block: "start" });
      recommendRecipe();
    } else if (name === "launch") {
      launchJob();
    } else if (name === "runs") {
      openTab("tab-runs");
    } else if (name === "system") {
      openTab("tab-system");
      loadSystem(false).catch(() => {});
    } else if (name === "refresh") {
      refreshAll();
    }
  }

  async function poll() {
    if (state.polling || document.hidden) return;
    state.polling = true;
    try {
      const healthy = await loadHealth(true).then(() => true).catch(() => false);
      if (!healthy) return;
      if (state.activeJobId) {
        await inspectJob(state.activeJobId);
        await Promise.allSettled([loadEvents(true), loadOverview()]);
        const active = state.jobs.find((job) => idOf(job) === state.activeJobId);
        if (active && !isActive(active)) {
          const mode = executionMode(active);
          if (isSuccess(active)) {
            toast(
              mode === "validate" ? "Pipeline validated" : "Training run completed",
              mode === "validate"
                ? "Preflight finished successfully. No model weights were trained."
                : "Evaluation and artifact status are ready to inspect."
            );
          } else if (isFailed(active)) {
            toast(
              mode === "validate" ? "Validation stopped" : "Training stopped",
              get(active, ["error", "message", "detail"], "Inspect the run and recent events for details."),
              "error",
              7500
            );
          }
          state.activeJobId = null;
          await Promise.allSettled([loadJobs(true), loadModels(true), loadOverview()]);
        }
      } else {
        await Promise.allSettled([loadJobs(true), loadEvents(true), loadOverview()]);
      }
    } finally {
      state.polling = false;
    }
  }

  function bindEvents() {
    ui.refreshAll.addEventListener("click", () => refreshAll());
    ui.refreshDatasets.addEventListener("click", () => loadDatasets(false).catch(() => {}));
    ui.refreshJobs.addEventListener("click", () => loadJobs(false).catch(() => {}));
    ui.refreshModels.addEventListener("click", () => loadModels(false).catch(() => {}));
    ui.refreshSystem.addEventListener("click", () => loadSystem(false).catch(() => {}));
    ui.copyManifest.addEventListener("click", copyManifest);

    ui.datasetFile.addEventListener("change", () => analyzeDataset(ui.datasetFile.files?.[0]));
    ["dragenter", "dragover"].forEach((name) => ui.dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      ui.dropZone.classList.add("is-dragging");
    }));
    ["dragleave", "drop"].forEach((name) => ui.dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      ui.dropZone.classList.remove("is-dragging");
    }));
    ui.dropZone.addEventListener("drop", (event) => analyzeDataset(event.dataTransfer?.files?.[0]));

    ui.datasetList.addEventListener("click", (event) => {
      const deleteButton = event.target.closest("[data-delete-dataset]");
      if (deleteButton) {
        deleteDataset(deleteButton.dataset.deleteDataset);
        return;
      }
      const item = event.target.closest("[data-dataset-id]");
      if (!item) return;
      state.selectedDatasetId = item.dataset.datasetId;
      renderDatasets();
      updateLaunchReadiness();
      toast("Dataset selected", `${datasetMeta(state.datasets.find((dataset) => idOf(dataset) === state.selectedDatasetId) || {}).name} is attached to the recipe.`);
    });

    ui.recommend.addEventListener("click", recommendRecipe);
    ui.buildForm.addEventListener("submit", launchJob);
    ui.rights.addEventListener("change", updateLaunchReadiness);
    ui.modelId.addEventListener("input", markRecipeDirty);
    [ui.deployment, ui.priority, ui.method, ui.rank, ui.epochs, ui.context, ui.offline].forEach((element) => {
      element.addEventListener("change", markRecipeDirty);
    });
    $$('input[name="execution_mode"]').forEach((radio) => radio.addEventListener("change", () => {
      markRecipeDirty();
      updateExecutionCopy();
    }));

    $$(".preset").forEach((button) => button.addEventListener("click", () => applyPreset(button.dataset.preset)));
    $$("[data-step-target]").forEach((button) => button.addEventListener("click", () => {
      const target = byId(button.dataset.stepTarget);
      const next = Math.max(number(target.min, -Infinity), Math.min(number(target.max, Infinity), number(target.value) + number(button.dataset.step)));
      target.value = String(next);
      markRecipeDirty();
    }));

    $$(".deck-tabs [role='tab']").forEach((tab) => {
      tab.addEventListener("click", () => activateTab(tab));
      tab.addEventListener("keydown", (event) => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const tabs = $$('[role="tab"]', $(".deck-tabs"));
        const index = tabs.indexOf(tab);
        const next = event.key === "Home" ? 0
          : event.key === "End" ? tabs.length - 1
            : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
        activateTab(tabs[next]);
        tabs[next].focus();
      });
    });

    ui.runSearch.addEventListener("input", () => renderJobs());
    $$(".filter-pills [data-job-filter]").forEach((button) => button.addEventListener("click", () => {
      state.jobFilter = button.dataset.jobFilter;
      $$(".filter-pills [data-job-filter]").forEach((candidate) => candidate.classList.toggle("is-active", candidate === button));
      renderJobs();
    }));

    ui.runBody.addEventListener("click", (event) => {
      const row = event.target.closest("[data-job-id]");
      if (row) inspectJob(row.dataset.jobId);
    });
    ui.runBody.addEventListener("keydown", (event) => {
      const row = event.target.closest("[data-job-id]");
      if (row && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault();
        inspectJob(row.dataset.jobId);
      }
    });

    ui.activeJob.addEventListener("click", (event) => {
      const inspect = event.target.closest("[data-inspect-active]");
      const cancel = event.target.closest("[data-cancel-job]");
      if (inspect) {
        inspectJob(inspect.dataset.inspectActive);
        openTab("tab-runs");
      } else if (cancel) {
        cancelJob(cancel.dataset.cancelJob);
      }
    });

    ui.modelRegistry.addEventListener("click", (event) => {
      const useModel = event.target.closest("[data-use-model]");
      if (useModel) {
        ui.modelId.value = useModel.dataset.useModel;
        markRecipeDirty();
        document.getElementById("build-canvas").scrollIntoView({ behavior: "smooth", block: "start" });
        toast("Student model selected", `${baseName(useModel.dataset.useModel)} is now on the Build Canvas.`);
        return;
      }
      const button = event.target.closest("[data-copy-path]");
      if (!button) return;
      navigator.clipboard.writeText(button.dataset.copyPath)
        .then(() => toast("Artifact path copied", button.dataset.copyPath))
        .catch(() => toast("Clipboard unavailable", "Copy the artifact path from the API response.", "error"));
    });

    byId("clear-event-view").addEventListener("click", () => {
      state.eventViewClearedAt = Date.now();
      renderEvents();
    });

    ui.commandTrigger.addEventListener("click", openCommandPalette);
    ui.commandSearch.addEventListener("input", filterCommands);
    ui.commandSearch.addEventListener("keydown", (event) => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        moveCommandFocus(event.key === "ArrowDown" ? 1 : -1);
      } else if (event.key === "Enter") {
        event.preventDefault();
        $(".is-focused[data-command]", ui.commandList)?.click();
      }
    });
    ui.commandList.addEventListener("mousemove", (event) => {
      const button = event.target.closest("[data-command]");
      if (!button) return;
      $$("[data-command]", ui.commandList).forEach((candidate) => candidate.classList.toggle("is-focused", candidate === button));
    });
    ui.commandList.addEventListener("click", (event) => {
      const button = event.target.closest("[data-command]");
      if (button) runCommand(button.dataset.command);
    });
    document.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        openCommandPalette();
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) poll();
    });
  }

  function init() {
    bindEvents();
    updateExecutionCopy();
    updateLaunchReadiness();
    renderEvaluation();
    refreshAll({ quiet: true });
    state.pollHandle = window.setInterval(poll, 5000);
  }

  init();
})();
