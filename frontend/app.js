const DATA_URL = "data/student10.json";
const METRIC_ROWS = [
  ["character_accuracy_percent", "Character accuracy", "Character edit distance"],
  ["word_accuracy_percent", "Word accuracy", "Whitespace-token edit distance"],
  ["normalized_edit_similarity_percent", "Normalized edit similarity", "Length-normalized character edits"],
];

let reportData = null;
let activeFilter = "all";
let activePhase = "after";

const byId = (id) => document.getElementById(id);
const normalized = (text) => String(text ?? "").normalize("NFKC").replace(/\s+/g, " ").trim();
const percent = (value) => value == null ? "—" : `${Number(value).toFixed(2)}%`;
const displayText = (text) => String(text ?? "").trim() || "No text returned";
const escapeCsv = (value) => {
  let text = String(value ?? "");
  if (/^[\s]*[=+\-@]/.test(text)) text = `'${text}`;
  return `"${text.replaceAll('"', '""')}"`;
};

function isMcq(record) {
  return record.answer_type.toLowerCase() === "mcq";
}

function matchesReference(prediction, record) {
  const expected = normalized(record.reference_text);
  const actual = normalized(prediction);
  return isMcq(record) ? actual.toUpperCase() === expected.toUpperCase() : actual === expected;
}

function addText(parent, tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  parent.append(node);
  return node;
}

function renderHeader() {
  byId("cohort-run-label").textContent = reportData.cohort_results.source_run;
  byId("student-id").textContent = reportData.student_id.replace("_", " ");
  byId("model-label").textContent = reportData.model;
  byId("scope-note").textContent = reportData.scope_note;
  byId("method-note").textContent = reportData.method_note;
  byId("sample-count").textContent =
    `${reportData.metrics.trocr.sample_size} confirmed answers scored`;
  byId("formula-note").textContent =
    `Scoring rules: ${reportData.scoring.character_accuracy} ` +
    `${reportData.scoring.word_accuracy} ${reportData.scoring.normalized_edit_similarity} ` +
    `${reportData.scoring.uncertain_handling}`;
}

function renderCohortMetrics() {
  const results = reportData.cohort_results;
  const container = byId("cohort-metrics");
  container.replaceChildren();
  byId("phase-description").textContent =
    activePhase === "before"
      ? "Before: original question-wise answer text, before the MCQ layout decoder."
      : "After: direct A–D choices from the MCQ layout decoder; abstentions and review-only suggestions are not filled in.";
  byId("confidence-footnote").textContent = results.confidence_note;

  results.cohorts.forEach((cohort) => {
    const metrics = cohort.mcq[activePhase];
    const card = document.createElement("article");
    card.className = "cohort-card";
    const header = document.createElement("div");
    header.className = "cohort-card-header";
    const identity = document.createElement("div");
    addText(identity, "h3", "", cohort.label);
    addText(identity, "p", "", cohort.description);
    header.append(identity);
    const allItemBadge = document.createElement("span");
    allItemBadge.className = "cohort-accuracy-badge";
    allItemBadge.textContent = percent(metrics.all_item_accuracy_percent);
    header.append(allItemBadge);
    card.append(header);

    const list = document.createElement("dl");
    list.className = "cohort-stats";
    const emittedLabel = activePhase === "before"
      ? "Non-empty predictions (E)"
      : "Direct choices emitted (E)";
    [
      ["Total items (N)", metrics.total_items],
      [emittedLabel, metrics.emitted],
      ["Correct emissions (C)", metrics.correct],
      ["Abstentions (A)", metrics.abstentions],
      ["Coverage = E/N", percent(metrics.coverage_percent)],
      ["Selective accuracy = C/E", percent(metrics.selective_accuracy_percent)],
      ["All-item accuracy = C/N", percent(metrics.all_item_accuracy_percent)],
      ["Mean Vision word confidence", Number(metrics.mean_vision_word_confidence).toFixed(4)],
    ].forEach(([label, value]) => {
      const item = document.createElement("div");
      item.className = "cohort-stat";
      addText(item, "dt", "", label);
      addText(item, "dd", "", String(value));
      list.append(item);
    });
    card.append(list);
    container.append(card);
  });
}

function renderWholeDocumentResults() {
  const tbody = byId("whole-document-rows");
  tbody.replaceChildren();
  reportData.cohort_results.cohorts.forEach((cohort) => {
    const row = document.createElement("tr");
    const values = [
      ["Cohort", cohort.label],
      ["Answer pairs", cohort.whole_document.matched_answers],
      ["Before · Character accuracy", percent(cohort.whole_document.before.character_accuracy_percent)],
      ["Before · Word accuracy", percent(cohort.whole_document.before.word_accuracy_percent)],
      ["Before · Edit similarity", percent(cohort.whole_document.before.normalized_edit_similarity_percent)],
      ["After · Character accuracy", percent(cohort.whole_document.after.character_accuracy_percent)],
      ["After · Word accuracy", percent(cohort.whole_document.after.word_accuracy_percent)],
      ["After · Edit similarity", percent(cohort.whole_document.after.normalized_edit_similarity_percent)],
    ];
    values.forEach(([label, value]) => {
      const cell = document.createElement("td");
      if (label !== "Cohort") cell.dataset.label = label;
      cell.textContent = String(value);
      row.append(cell);
    });
    tbody.append(row);
  });
}

function setActivePhase(phase) {
  activePhase = phase;
  document.querySelectorAll(".phase-button").forEach((button) => {
    const selected = button.dataset.phase === phase;
    button.classList.toggle("selected", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
  renderCohortMetrics();
}

function renderModelCard({ key, title, subtitle, styleClass }) {
  const metrics = reportData.metrics[key];
  const card = document.createElement("article");
  card.className = `model-card ${styleClass}`;
  const header = document.createElement("div");
  header.className = "model-card-header";
  const identity = document.createElement("div");
  const name = document.createElement("div");
  name.className = "model-name";
  addText(name, "span", "model-swatch", "");
  addText(name, "span", "", title);
  identity.append(name);
  addText(identity, "p", "model-card-subtitle", subtitle);
  header.append(identity);

  const baseline = reportData.metrics.google_vision.exact_match_percent;
  const delta = Number((metrics.exact_match_percent - baseline).toFixed(2));
  const badge = document.createElement("span");
  badge.className = `model-status ${key === "google_vision" || delta > 0 ? "better" : ""}`;
  badge.textContent = key === "google_vision"
    ? "REFERENCE BASELINE"
    : `${delta > 0 ? "+" : ""}${delta.toFixed(2)} pp vs baseline`;
  header.append(badge);
  card.append(header);

  const hero = document.createElement("div");
  hero.className = "hero-stat-row";
  addText(hero, "span", "hero-stat-label", "Exact full-answer matches");
  const heroValue = document.createElement("strong");
  heroValue.className = "hero-stat-value";
  heroValue.append(document.createTextNode(String(metrics.exact_matches)));
  addText(heroValue, "small", "", `/ ${metrics.sample_size}`);
  hero.append(heroValue);
  card.append(hero);

  const stats = document.createElement("div");
  stats.className = "model-substats";
  [
    ["Character accuracy", metrics.character_accuracy_percent],
    ["Word accuracy", metrics.word_accuracy_percent],
    ["Edit similarity", metrics.normalized_edit_similarity_percent],
  ].forEach(([label, value]) => {
    const item = document.createElement("div");
    addText(item, "span", "substat-label", label);
    addText(item, "strong", "substat-value", percent(value));
    stats.append(item);
  });
  card.append(stats);
  addText(
    card,
    "p",
    "coverage-note",
    `Prediction coverage: ${percent(metrics.coverage_percent)} · ${metrics.reference_characters.toLocaleString()} reference characters`,
  );
  return card;
}

function renderModelCards() {
  const container = byId("model-cards");
  container.replaceChildren(
    renderModelCard({
      key: "google_vision",
      title: "Google Vision",
      subtitle: "Existing OCR · reference baseline",
      styleClass: "",
    }),
    renderModelCard({
      key: "trocr",
      title: "TrOCR",
      subtitle: reportData.model,
      styleClass: "trocr",
    }),
  );
}

function renderMetricBars() {
  const container = byId("metric-panel");
  container.replaceChildren();
  for (const [key, title, description] of METRIC_ROWS) {
    const baseline = reportData.metrics.google_vision[key];
    const trocr = reportData.metrics.trocr[key];
    const row = document.createElement("div");
    row.className = "metric-row";

    const titleCell = document.createElement("div");
    titleCell.className = "metric-title";
    addText(titleCell, "span", "", title);
    addText(titleCell, "small", "", description);
    row.append(titleCell);

    [
      [baseline, "google", "Google Vision"],
      [trocr, "trocr", "TrOCR"],
    ].forEach(([value, color, label]) => {
      const bar = document.createElement("div");
      bar.className = "bar-metric";
      addText(bar, "span", "bar-value", percent(value));
      const track = document.createElement("div");
      track.className = "bar-track";
      track.setAttribute("role", "img");
      track.setAttribute("aria-label", `${label}: ${percent(value)}`);
      const fill = document.createElement("div");
      fill.className = `bar-fill ${color === "trocr" ? "trocr" : ""}`;
      fill.style.width = `${Math.max(0, Math.min(100, Number(value) || 0))}%`;
      track.append(fill);
      bar.append(track);
      row.append(bar);
    });
    container.append(row);
  }
}

function renderMcqMetrics() {
  const container = byId("mcq-panel");
  container.replaceChildren();
  [
    ["google_vision", "Google Vision", ""],
    ["trocr", "TrOCR", "trocr"],
  ].forEach(([key, title, styleClass]) => {
    const metric = reportData.mcq_metrics[key];
    const item = document.createElement("div");
    item.className = "mcq-result";
    const identity = document.createElement("div");
    identity.className = "mcq-model";
    addText(identity, "span", `model-swatch ${styleClass}`, "");
    addText(identity, "span", "", title);
    item.append(identity);
    addText(
      item,
      "strong",
      "mcq-count",
      `${metric.correct} / ${metric.sample_size} · ${percent(metric.accuracy_percent)}`,
    );
    container.append(item);
  });
  const withUncertain = reportData.sensitivity_metrics_including_uncertain;
  const vision = withUncertain.google_vision;
  const trocr = withUncertain.trocr;
  byId("sensitivity-note").textContent =
    `Sensitivity check including the partly cut-off Q20: ` +
    `exact full-answer matches — Google Vision ${vision.exact_matches}/${vision.sample_size} ` +
    `(${percent(vision.exact_match_percent)}), TrOCR ${trocr.exact_matches}/${trocr.sample_size} ` +
    `(${percent(trocr.exact_match_percent)}). Q20 remains marked uncertain in the audit.`;
}

function questionStatus(record) {
  if (record.reference_status === "unavailable") {
    return { label: "Not scored", className: "unavailable" };
  }
  if (record.reference_status === "uncertain") {
    return { label: "Uncertain reference", className: "uncertain" };
  }
  const visionMatches = matchesReference(record.google_vision_prediction, record);
  const trocrMatches = matchesReference(record.trocr_prediction, record);
  if (visionMatches && trocrMatches) return { label: "Both match", className: "" };
  if (visionMatches) return { label: "Vision only", className: "review" };
  if (trocrMatches) return { label: "TrOCR only", className: "" };
  return { label: "Neither match", className: "review" };
}

function addAnswerCell(row, label, value, match) {
  const cell = document.createElement("td");
  cell.dataset.label = label.toUpperCase();
  const content = document.createElement("div");
  const text = displayText(value);
  content.className = `answer-cell${text === "No text returned" ? " empty" : ""}`;
  if (match === true) content.classList.add("match");
  if (match === false) content.classList.add("mismatch");
  content.textContent = text;
  content.title = text;
  cell.append(content);
  row.append(cell);
}

function createDetailCell(record) {
  const detailCell = document.createElement("td");
  detailCell.colSpan = 5;
  const details = document.createElement("details");
  details.className = "row-detail";
  addText(details, "summary", "", "View full answer text and reference notes");
  const detailGrid = document.createElement("div");
  detailGrid.className = "detail-grid";
  [
    ["Reference", record.reference_text],
    ["Reference note", record.reference_note || "No additional note."],
    ["Google Vision", record.google_vision_text],
    ["TrOCR", record.trocr_text],
  ].forEach(([label, value]) => {
    const block = document.createElement("div");
    block.className = "detail-block";
    addText(block, "strong", "", label);
    addText(block, "p", "", displayText(value));
    detailGrid.append(block);
  });
  details.append(detailGrid);
  detailCell.append(details);
  return detailCell;
}

function renderAnswerRow(record) {
  const row = document.createElement("tr");
  const idCell = document.createElement("td");
  addText(idCell, "span", "question-id", record.question_id);
  addText(
    idCell,
    "span",
    "question-type",
    isMcq(record) ? "Multiple choice" : "Written response",
  );
  row.append(idCell);

  const visionMatches = record.reference_status === "confirmed"
    ? matchesReference(record.google_vision_prediction, record)
    : null;
  const trocrMatches = record.reference_status === "confirmed"
    ? matchesReference(record.trocr_prediction, record)
    : null;
  addAnswerCell(row, "Reference", record.reference_text, null);
  addAnswerCell(row, "Google Vision", record.google_vision_text, visionMatches);
  addAnswerCell(row, "TrOCR", record.trocr_text, trocrMatches);

  const statusCell = document.createElement("td");
  statusCell.dataset.label = "STATUS";
  const status = questionStatus(record);
  const badge = document.createElement("span");
  badge.className = `result-badge ${status.className}`;
  badge.textContent = status.label;
  statusCell.append(badge);
  row.append(statusCell);

  const detailRow = document.createElement("tr");
  detailRow.append(createDetailCell(record));
  return [row, detailRow];
}

function isAnswerMatch(record) {
  if (record.reference_status !== "confirmed") return true;
  return matchesReference(record.google_vision_prediction, record)
    && matchesReference(record.trocr_prediction, record);
}

function renderAnswers() {
  const query = normalized(byId("answer-search").value).toLowerCase();
  const mismatchesOnly = byId("mismatches-only").checked;
  const filtered = reportData.answers.filter((record) => {
    const typeMatches = activeFilter === "all"
      || (activeFilter === "mcq" && isMcq(record))
      || (activeFilter === "written" && !isMcq(record));
    const queryMatches = !query || [
      record.question_id,
      record.answer_type,
      record.reference_text,
      record.google_vision_text,
      record.trocr_text,
      record.reference_note,
    ].some((value) => String(value ?? "").toLowerCase().includes(query));
    return typeMatches && queryMatches && (!mismatchesOnly || !isAnswerMatch(record));
  });
  const tbody = byId("answer-rows");
  tbody.replaceChildren();
  if (!filtered.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.className = "empty-cell";
    cell.textContent = "No questions match the selected filters.";
    row.append(cell);
    tbody.append(row);
  } else {
    filtered.forEach((record) => {
      const [row, details] = renderAnswerRow(record);
      tbody.append(row, details);
    });
  }
  byId("table-footer").textContent =
    `Showing ${filtered.length} of ${reportData.answers.length} reference questions`;
}

function downloadCsv() {
  const headers = [
    "Question",
    "Answer type",
    "Reference status",
    "Reference transcription",
    "Google Vision",
    "TrOCR",
    "Question status",
  ];
  const rows = reportData.answers.map((record) => [
    record.question_id,
    record.answer_type,
    record.reference_status,
    record.reference_text,
    record.google_vision_text,
    record.trocr_text,
    questionStatus(record).label,
  ]);
  const csv = [headers, ...rows].map((row) => row.map(escapeCsv).join(",")).join("\r\n");
  const blob = new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${reportData.student_id.toLowerCase()}-ocr-evaluation.csv`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setLoadingError(error) {
  const tbody = byId("answer-rows");
  tbody.replaceChildren();
  const row = document.createElement("tr");
  const cell = document.createElement("td");
  cell.colSpan = 5;
  cell.className = "error-cell";
  cell.textContent = `Unable to load evaluation data: ${error.message}. Run the dashboard data-generation script, then serve the project root over HTTP.`;
  row.append(cell);
  tbody.append(row);
}

async function initialize() {
  try {
    const response = await fetch(DATA_URL);
    if (!response.ok) throw new Error(`request returned ${response.status}`);
    reportData = await response.json();
    renderHeader();
    renderCohortMetrics();
    renderWholeDocumentResults();
    renderModelCards();
    renderMetricBars();
    renderMcqMetrics();
    renderAnswers();

    document.querySelectorAll(".filter-button").forEach((button) => {
      button.addEventListener("click", () => {
        activeFilter = button.dataset.filter;
        document.querySelectorAll(".filter-button").forEach((filterButton) => {
          const selected = filterButton === button;
          filterButton.classList.toggle("selected", selected);
          filterButton.setAttribute("aria-pressed", String(selected));
        });
        renderAnswers();
      });
    });
    byId("answer-search").addEventListener("input", renderAnswers);
    byId("mismatches-only").addEventListener("change", renderAnswers);
    byId("download-csv").addEventListener("click", downloadCsv);
    document.querySelectorAll(".phase-button").forEach((button) => {
      button.addEventListener("click", () => setActivePhase(button.dataset.phase));
    });
  } catch (error) {
    setLoadingError(error);
  }
}

initialize();
