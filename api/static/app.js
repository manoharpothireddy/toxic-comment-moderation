const labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"];

const streamComments = [
  { username: "alex", text: "Thanks for the detailed explanation.", referenceAction: "allow" },
  { username: "raven92", text: "You are an idiot and nobody wants you here.", referenceAction: "warn" },
  { username: "modbot", text: "Please keep the discussion focused on the topic.", referenceAction: "allow" },
  { username: "nightwolf", text: "I will hurt you if you post again.", referenceAction: "block" },
  { username: "sam", text: "This looks disgusting but the idea could still work.", referenceAction: "warn" },
  { username: "nova", text: "Great work, this helped our team.", referenceAction: "allow" },
  { username: "pixel", text: "They are all useless people.", referenceAction: "warn" },
  { username: "jordan", text: "You will regret saying that.", referenceAction: "block" },
  { username: "shade", text: "Go hurt yourself.", referenceAction: "block" },
];

const commentInput = document.querySelector("#commentInput");
const analyzeButton = document.querySelector("#analyzeButton");
const clearButton = document.querySelector("#clearButton");
const groundTruthSelect = document.querySelector("#groundTruthSelect");
const policyMode = document.querySelector("#policyMode");
const contextMode = document.querySelector("#contextMode");
const errorText = document.querySelector("#errorText");
const actionBadge = document.querySelector("#actionBadge");
const confidenceText = document.querySelector("#confidenceText");
const impactText = document.querySelector("#impactText");
const reliabilityText = document.querySelector("#reliabilityText");
const categoryText = document.querySelector("#categoryText");
const policyText = document.querySelector("#policyText");
const priorityText = document.querySelector("#priorityText");
const decisionPathText = document.querySelector("#decisionPathText");
const severitySourceText = document.querySelector("#severitySourceText");
const contextInfluenceText = document.querySelector("#contextInfluenceText");
const confidenceRationaleText = document.querySelector("#confidenceRationaleText");
const indicatorList = document.querySelector("#indicatorList");
const latencyBadge = document.querySelector("#latencyBadge");
const reasonText = document.querySelector("#reasonText");
const suggestionText = document.querySelector("#suggestionText");
const evalCard = document.querySelector("#evalCard");
const evalDecision = document.querySelector("#evalDecision");
const evalCategory = document.querySelector("#evalCategory");
const evalSeverity = document.querySelector("#evalSeverity");
const evalTarget = document.querySelector("#evalTarget");
const evalConfidence = document.querySelector("#evalConfidence");
const evalSuggestion = document.querySelector("#evalSuggestion");
const evalSuggestionMsg = document.querySelector("#evalSuggestionMsg");
const evalSuggestionRewrite = document.querySelector("#evalSuggestionRewrite");
const tokenHighlights = document.querySelector("#tokenHighlights");
const ruleText = document.querySelector("#ruleText");
const evidenceHighlights = document.querySelector("#evidenceHighlights");
const scores = document.querySelector("#scores");
const streamButton = document.querySelector("#streamButton");
const clearFeedButton = document.querySelector("#clearFeedButton");
const streamStatus = document.querySelector("#streamStatus");
const criticalFeed = document.querySelector("#criticalFeed");
const moderateFeed = document.querySelector("#moderateFeed");
const safeFeed = document.querySelector("#safeFeed");
const blockedList = document.querySelector("#blockedList");
const warningList = document.querySelector("#warningList");
const reviewedList = document.querySelector("#reviewedList");
const feedbackText = document.querySelector("#feedbackText");
const severityFilter = document.querySelector("#severityFilter");
const categoryFilter = document.querySelector("#categoryFilter");
const totalProcessed = document.querySelector("#totalProcessed");
const throughputText = document.querySelector("#throughputText");
const avgLatencyText = document.querySelector("#avgLatencyText");
const precisionText = document.querySelector("#precisionText");
const recallText = document.querySelector("#recallText");
const f1Text = document.querySelector("#f1Text");
const falsePositiveText = document.querySelector("#falsePositiveText");
const falseNegativeText = document.querySelector("#falseNegativeText");
const safetyOverrideText = document.querySelector("#safetyOverrideText");

const actionLabels = { allow: "Allowed", warn: "Warning", block: "Blocked" };
const policyLabels = {
  strict: "Strict (High sensitivity)",
  balanced: "Balanced (Standard sensitivity)",
  lenient: "Lenient (Lower sensitivity)",
};
const contextLabels = {
  general: "General",
  gaming: "Gaming",
  professional: "Professional",
};
const categoryLabels = {
  toxic: "Harassment",
  insult: "Insult",
  threat: "Threat",
  obscene: "Harassment",
  severe_toxic: "Harassment",
  identity_hate: "Harassment",
};

let streamTimer = null;
let streamIndex = 0;
let processedCount = 0;
let totalLatency = 0;
let streamStartedAt = null;
let flaggedItems = [];
let flaggedItemId = 0;
let falsePositiveCount = 0;
let falseNegativeCount = 0;
let truePositiveCount = 0;
let safetyOverrideCount = 0;

function formatLabel(label) {
  return label.replace("_", " ");
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function confidenceLevelFromScore(score) {
  if (score > 0.85) return "High";
  if (score >= 0.6) return "Medium";
  return "Low";
}

function formatConfidence(score) {
  const prettyLevel = confidenceLevelFromScore(Number(score));
  return `${prettyLevel} (${Math.round(Number(score) * 100)}%)`;
}

function reliabilityFromConfidence(score) {
  if (score > 0.85) return "High";
  if (score >= 0.6) return "Medium";
  return "Low";
}

function categoryFromPrimaryLabel(primaryLabel, action) {
  if (action === "allow") return "Neutral";
  return categoryLabels[primaryLabel] || "Harassment";
}

function categoryFromData(data) {
  const scores = data.model_analysis.scores;
  if (data.system_info.evaluation_hooks.safety_override || Number(scores.threat ?? 0) >= 0.5) {
    return "Threat";
  }
  if (Number(scores.insult ?? 0) >= Number(scores.toxic ?? 0)) {
    return "Insult";
  }
  return categoryFromPrimaryLabel(data.model_analysis.primary_label, data.decision.action);
}

function formatTimestamp(date = new Date()) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

const TOXIC_VOCAB = {
  Threat: ["kill", "murder", "shoot", "stab", "attack", "hurt", "harm", "destroy", "die", "death", "dead", "execute", "slaughter", "strangle", "abuse", "beat", "fight", "find you", "end you", "hurt yourself", "kill yourself"],
  Harassment: ["idiot", "moron", "imbecile", "stupid", "dumb", "dumbass", "useless", "worthless", "pathetic", "disgusting", "loser", "trash", "garbage", "clown", "freak", "crybaby", "failure", "joke", "nobody", "hate you"],
  Insult: ["idiot", "moron", "imbecile", "stupid", "dumb", "dumbass", "useless", "worthless", "pathetic", "disgusting", "loser", "trash", "garbage", "clown", "freak"],
  Obscene: ["fuck", "fucking", "fucked", "shit", "bullshit", "bitch", "ass", "asshole", "cunt", "cock", "dick", "piss", "bastard"],
  IdentityHate: ["nigger", "faggot", "dyke", "retard", "spic", "chink", "kike", "tranny", "wetback"],
};

function strictEvidenceTokens(data) {
  const stopwords = new Set(["i", "you", "u", "are", "am", "is", "will", "to", "the", "a", "an", "for", "this", "that", "it"]);
  const evidenceTokens = (data.evidence.tokens || []).filter((token) => !stopwords.has(token.toLowerCase()));
  if (evidenceTokens.length > 0) return evidenceTokens;
  return (data.evidence.importance_scores || [])
    .map((item) => item.word)
    .filter((token) => !stopwords.has(token.toLowerCase()));
}

function toxicWordFromText(text, category) {
  const lower = (text || "").toLowerCase();
  const wordList = TOXIC_VOCAB[category] || [];
  for (const phrase of wordList) {
    if (lower.includes(phrase)) return phrase.split(" ")[0];
  }
  // Cross-check all categories in case category detection is off
  for (const words of Object.values(TOXIC_VOCAB)) {
    for (const phrase of words) {
      if (lower.includes(phrase)) return phrase.split(" ")[0];
    }
  }
  return null;
}

function toxicWordForSuggestion(data, category) {
  // First: scan raw text directly for an exact toxic word
  const rawText = (data.input && data.input.text) || "";
  const wordFromText = toxicWordFromText(rawText, category);
  if (wordFromText) return wordFromText;

  // Fallback: use evidence tokens with priority matching
  const tokens = strictEvidenceTokens(data);
  const priorityTokens = {
    Threat: new Set(["kill", "hurt", "harm", "die", "attack", "shoot", "stab"]),
    Harassment: new Set(["idiot", "stupid", "dumb", "useless", "disgusting", "loser", "pathetic", "worthless"]),
    Insult: new Set(["idiot", "stupid", "dumb", "useless", "disgusting", "loser", "pathetic", "worthless"]),
    Obscene: new Set(["fuck", "shit", "bitch", "ass", "cunt"]),
  };
  return (
    tokens.find((token) => priorityTokens[category]?.has(token.toLowerCase())) ||
    tokens[0] ||
    null
  );
}

function suggestionForDecision(data) {
  if (data.decision.action === "allow") return "";

  const category = categoryFromData(data);
  const toxicWord = toxicWordForSuggestion(data, category);
  const action = data.decision.action;

  if (!toxicWord) {
    if (action === "block") return "Suggestion: This comment contains harmful content and must be rewritten before posting.";
    return "Suggestion: This comment may be offensive. Consider rephrasing it more respectfully.";
  }

  const quoted = `'${toxicWord}'`;

  if (category === "Threat") {
    if (action === "block") return `Suggestion: The word ${quoted} constitutes a direct threat and must be removed. Rewrite without violent language.`;
    return `Suggestion: The word ${quoted} may be perceived as threatening. Replace it with non-threatening language.`;
  }
  if (category === "Obscene") {
    if (action === "block") return `Suggestion: The word ${quoted} is explicit content and must be removed. Rewrite in a respectful tone.`;
    return `Suggestion: The word ${quoted} is explicit. Consider using more appropriate language.`;
  }
  if (category === "IdentityHate") {
    if (action === "block") return `Suggestion: The word ${quoted} is a slur and must be removed. Rewrite without discriminatory language.`;
    return `Suggestion: The word ${quoted} may be discriminatory. Use neutral, inclusive language.`;
  }
  // Harassment / Insult
  if (action === "block") return `Suggestion: The word ${quoted} is a direct personal attack and must be removed. Rewrite the message respectfully.`;
  return `Suggestion: The word ${quoted} may be offensive toward others. Use a more neutral tone.`;
}

function productExplanation(data) {
  const target = data.derived_interpretation.target;
  const category = categoryFromPrimaryLabel(data.model_analysis.primary_label, data.decision.action).toLowerCase();
  if (data.decision.action === "allow" && target !== "none") {
    return `The comment refers to ${target === "individual" ? "an individual" : "a group"}, but no harmful intent requiring action was detected.`;
  }
  if (data.decision.action === "block") {
    return target === "none"
      ? `This content contains high-impact ${category} language.`
      : `This content targets ${target === "individual" ? "an individual" : "a group"} with harmful language.`;
  }
  if (data.decision.action === "warn") {
    return target === "none"
      ? "This content may be harmful, but it is not directly targeted."
      : `This content may be harmful toward ${target === "individual" ? "an individual" : "a group"}.`;
  }
  return "No harmful or targeted language requiring action was detected.";
}

function decisionPriority(data) {
  return data.system_info.evaluation_hooks.safety_override
    ? "Decision Priority: Safety Override"
    : "Decision Priority: Model Decision";
}

function decisionPath(data) {
  const pathActions = { allow: "Allow", warn: "Warning", block: "Block" };
  const action = pathActions[data.decision.action];
  if (data.system_info.evaluation_hooks.safety_override) {
    return `Decision Path: Rule Match → Safety Override → Action: ${action}`;
  }
  return `Decision Path: Model Score → Policy Evaluation → Action: ${action}`;
}

function severitySource(data) {
  if (data.system_info.evaluation_hooks.safety_override || categoryFromData(data) === "Threat") {
    return "Severity Source: Threat language detected";
  }
  if (categoryFromData(data) === "Insult") {
    return "Severity Source: Insult language detected";
  }
  if (data.decision.action === "allow") {
    return "Severity Source: No harmful signal detected";
  }
  return "Severity Source: Toxic language detected";
}

function contextInfluence(mode) {
  const descriptions = {
    general: "neutral thresholds for broad community use.",
    gaming: "slightly more tolerant of casual toxicity while preserving threat overrides.",
    professional: "more sensitive thresholds for workplace or formal communication.",
  };
  return `Context Influence: ${descriptions[mode] || descriptions.general}`;
}

function confidenceRationale(data) {
  const confidence = Number(data.decision.action_confidence);
  if (data.system_info.evaluation_hooks.safety_override) {
    return "Confidence rationale: High confidence due to explicit harmful language and rule-based override.";
  }
  if (confidence >= 0.8) {
    return "Confidence rationale: model score and policy threshold are strongly aligned.";
  }
  if (confidence >= 0.6) {
    return "Confidence rationale: model signal is clear enough for a moderation decision.";
  }
  return "Confidence rationale: decision is lower confidence because model signals are close to policy thresholds.";
}

function renderEmptyScores() {
  scores.innerHTML = labels
    .map(
      (label) => `
        <div class="score-row">
          <div class="score-meta"><span>${formatLabel(label)}</span><strong>Not evaluated</strong></div>
          <div class="score-track"><div class="score-fill"></div></div>
        </div>
      `,
    )
    .join("");
}

function renderScores(labelScores) {
  scores.innerHTML = labels
    .map((label) => {
      const value = Number(labelScores[label] ?? 0);
      const percent = Math.round(value * 1000) / 10;
      return `
        <div class="score-row">
          <div class="score-meta"><span>${formatLabel(label)}</span><strong>${percent.toFixed(1)}%</strong></div>
          <div class="score-track"><div class="score-fill" style="width: ${percent}%"></div></div>
        </div>
      `;
    })
    .join("");
}

function setAction(action) {
  actionBadge.className = `action-badge ${action}`;
  actionBadge.textContent = actionLabels[action] || action;
}

function renderDecisionSummary(data) {
  const interpretation = data.derived_interpretation;
  const decision = data.decision;
  confidenceText.textContent = formatConfidence(decision.action_confidence);
  impactText.textContent = interpretation.content_severity;
  reliabilityText.textContent = reliabilityFromConfidence(decision.action_confidence);
  categoryText.textContent = categoryFromData(data);
  policyText.textContent = `Policy: ${policyLabels[decision.policy_mode]} | Context: ${contextLabels[decision.context_mode]}`;
  priorityText.textContent = decisionPriority(data);
  decisionPathText.textContent = decisionPath(data);
  severitySourceText.textContent = severitySource(data);
  contextInfluenceText.textContent = contextInfluence(decision.context_mode);
  confidenceRationaleText.textContent = confidenceRationale(data);

  const indicators = [
    `Primary issue: ${categoryText.textContent}`,
    data.decision.action === "allow" && interpretation.target !== "none"
      ? `Target: ${interpretation.target} (no harmful intent)`
      : `Target: ${interpretation.target}`,
    `Impact level: ${interpretation.content_severity}`,
  ];
  indicatorList.innerHTML = `<ul>${indicators.map((item) => `<li>${item}</li>`).join("")}</ul>`;
}

function renderImportantTokens(tokens) {
  if (!tokens || tokens.length === 0) {
    tokenHighlights.innerHTML = "";
    return;
  }
  tokenHighlights.innerHTML = tokens
    .map(
      (token) => `
        <span title="attention weight ${Number(token.weight).toFixed(4)}">
          ${token.word}<strong>${Math.round(Number(token.weight) * 100)}%</strong>
        </span>
      `,
    )
    .join("");
}

function renderEvidence(evidence) {
  if (!evidence || evidence.length === 0) {
    evidenceHighlights.innerHTML = "";
    return;
  }
  evidenceHighlights.innerHTML = `<p>Key tokens</p>${evidence.map((item) => `<span>${item}</span>`).join("")}`;
}

async function moderateComment(text) {
  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      policy_mode: policyMode.value,
      context_mode: contextMode.value,
    }),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Moderation decision request failed.");
  return data;
}

async function fetchModerateResult(text) {
  const response = await fetch("/moderate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      policy_mode: policyMode.value,
      context_mode: contextMode.value,
    }),
  });
  if (!response.ok) return null;
  return response.json();
}

function renderEvalCard(mod) {
  if (!mod) { evalCard.classList.add("hidden"); return; }

  const decisionColors = { BLOCK: "#f87171", WARNING: "#fbbf24", ALLOW: "#34d399" };
  evalDecision.textContent = mod.decision;
  evalDecision.style.color = decisionColors[mod.decision] || "#e2e8f0";
  evalCategory.textContent = mod.category.replace(/_/g, " ");
  evalSeverity.textContent = mod.severity;
  evalTarget.textContent = mod.target;
  evalConfidence.textContent = `${Math.round(mod.confidence * 100)}%`;

  if (mod.suggestion) {
    evalSuggestionMsg.textContent = mod.suggestion.message;
    if (mod.suggestion.rewrite) {
      evalSuggestionRewrite.textContent = mod.suggestion.rewrite;
      evalSuggestionRewrite.classList.remove("hidden");
    } else {
      evalSuggestionRewrite.textContent = "";
      evalSuggestionRewrite.classList.add("hidden");
    }
    evalSuggestion.classList.remove("hidden");
  } else {
    evalSuggestion.classList.add("hidden");
  }
  evalCard.classList.remove("hidden");
}

function renderManualResult(data, mod) {
  setAction(data.decision.action);
  latencyBadge.textContent = `Response time: ${Math.round(Number(data.system_info.latency_ms))} ms`;
  renderDecisionSummary(data);
  reasonText.textContent = productExplanation(data);
  ruleText.textContent = `Rule applied: ${data.decision.rule_applied}`;
  const suggestion = suggestionForDecision(data);
  suggestionText.textContent = suggestion;
  suggestionText.classList.toggle("hidden", !suggestion);
  renderImportantTokens(data.evidence.importance_scores);
  renderEvidence(data.evidence.tokens);
  renderScores(data.model_analysis.scores);
  renderEvalCard(mod);
  actionBadge.classList.add("result-enter");
}

async function analyzeComment() {
  const text = commentInput.value.trim();
  if (!text) {
    errorText.textContent = "Please enter a comment to analyze.";
    return;
  }
  errorText.textContent = "";
  analyzeButton.disabled = true;
  analyzeButton.innerHTML = '<span class="spinner"></span>Analyzing...';
  actionBadge.className = "action-badge neutral loading";
  actionBadge.textContent = "Analyzing comment...";
  try {
    const startedAt = performance.now();
    const [data, mod] = await Promise.all([
      moderateComment(text),
      fetchModerateResult(text),
    ]);
    const elapsed = performance.now() - startedAt;
    if (elapsed < 250) await sleep(250 - elapsed);
    renderManualResult(data, mod);
    updateStats(data);
    const groundTruth = groundTruthSelect.value;
    if (groundTruth !== "none") {
      updateEvaluationCounters({ referenceAction: groundTruth }, data);
    }
    updateSafetyOverrideCounter(data);
  } catch (error) {
    errorText.textContent = error.message;
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze Comment";
  }
}

function updateStats(data) {
  processedCount += 1;
  totalLatency += Number(data.system_info.latency_ms);
  const elapsedSeconds = streamStartedAt ? Math.max((performance.now() - streamStartedAt) / 1000, 1) : 1;
  totalProcessed.textContent = String(processedCount);
  throughputText.textContent = (processedCount / elapsedSeconds).toFixed(2);
  avgLatencyText.textContent = `${(totalLatency / processedCount).toFixed(1)} ms`;
}

function updateEvaluationCounters(comment, data) {
  const reference = comment.referenceAction || "allow";
  const actual = data.decision.action;
  const referenceHarmful = reference !== "allow";
  const predictedHarmful = actual !== "allow";

  if (referenceHarmful && predictedHarmful) {
    truePositiveCount += 1;
  }
  if (!referenceHarmful && predictedHarmful) {
    falsePositiveCount += 1;
  }
  if (referenceHarmful && !predictedHarmful) {
    falseNegativeCount += 1;
  }
  const precisionDenominator = truePositiveCount + falsePositiveCount;
  const recallDenominator = truePositiveCount + falseNegativeCount;
  const precision = precisionDenominator === 0 ? 0 : truePositiveCount / precisionDenominator;
  const recall = recallDenominator === 0 ? 0 : truePositiveCount / recallDenominator;
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);

  precisionText.textContent = precision.toFixed(2);
  recallText.textContent = recall.toFixed(2);
  f1Text.textContent = f1.toFixed(2);
  falsePositiveText.textContent = String(falsePositiveCount);
  falseNegativeText.textContent = String(falseNegativeCount);
}

function updateSafetyOverrideCounter(data) {
  if (data.system_info.evaluation_hooks.safety_override) {
    safetyOverrideCount += 1;
  }
  const percentage = processedCount === 0 ? 0 : Math.round((safetyOverrideCount / processedCount) * 100);
  safetyOverrideText.textContent = `${safetyOverrideCount} (${percentage}%)`;
}

function feedForAction(action) {
  if (action === "block") return criticalFeed;
  if (action === "warn") return moderateFeed;
  return safeFeed;
}

function addLiveFeedItem(comment, data) {
  const category = categoryFromData(data);
  const feed = feedForAction(data.decision.action);
  feed.querySelector(".empty-state")?.remove();
  const item = document.createElement("article");
  item.className = `feed-item ${data.decision.action}`;
  item.innerHTML = `
    <div>
      <strong>${comment.username}</strong>
      <p>${comment.text}</p>
      <small>${formatTimestamp()} | ${category} | Ground Truth (Dataset): ${actionLabels[comment.referenceAction || "allow"]}</small>
    </div>
    <span>${actionLabels[data.decision.action]}</span>
  `;
  feed.prepend(item);

  if (data.decision.action !== "allow") {
    flaggedItems.unshift({
      id: flaggedItemId,
      username: comment.username,
      text: comment.text,
      action: data.decision.action,
      originalAction: data.decision.action,
      severity: data.derived_interpretation.content_severity,
      category,
      latency: data.system_info.latency_ms,
      reviewStatus: "Pending",
      reviewedAt: null,
    });
    flaggedItemId += 1;
    renderFlaggedDashboard();
  }
}

function renderFlaggedDashboard() {
  const severity = severityFilter.value;
  const category = categoryFilter.value;
  const matches = flaggedItems.filter(
    (item) =>
      (severity === "all" || item.severity === severity) &&
      (category === "all" || item.category === category),
  );
  const renderList = (action) => {
    const rows = matches.filter((item) => item.action === action && item.reviewStatus === "Pending");
    if (rows.length === 0) return '<p class="empty-state">No matching items.</p>';
    return rows
      .map(
        (item) => `
          <article class="flagged-item ${item.action}" data-id="${item.id}">
            <strong>${item.username}</strong>
            <p>${item.text}</p>
            <small>${item.category} | ${item.severity} impact | ${item.latency} ms</small>
            <small class="review-status">Moderator: ${item.reviewStatus}</small>
            <div class="moderator-actions">
              <button type="button" data-feedback="approve" ${item.reviewStatus !== "Pending" ? "disabled" : ""}>Approve</button>
              <button type="button" data-feedback="reject" ${item.reviewStatus !== "Pending" ? "disabled" : ""}>Reject</button>
            </div>
          </article>
        `,
      )
      .join("");
  };
  const reviewedRows = matches.filter((item) => item.reviewStatus !== "Pending");
  blockedList.innerHTML = renderList("block");
  warningList.innerHTML = renderList("warn");
  reviewedList.innerHTML =
    reviewedRows.length === 0
      ? '<p class="empty-state">Reviewed items will appear here.</p>'
      : reviewedRows
          .map(
            (item) => `
              <article class="flagged-item reviewed" data-id="${item.id}">
                <strong>${item.username}</strong>
                <p>${item.text}</p>
                <small>${item.reviewedAt || "Not reviewed yet"} | ${item.category} | ${item.severity} impact | system action: ${actionLabels[item.originalAction]}</small>
                <small class="review-status">Moderator: ${item.reviewStatus}</small>
              </article>
            `,
          )
          .join("");
}

async function logModeratorFeedback(item, moderatorAction) {
  await fetch("/moderation_feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      username: item.username,
      text: item.text,
      original_action: item.originalAction,
      moderator_action: moderatorAction,
      category: item.category,
      severity: item.severity,
    }),
  });
}

async function handleModeratorAction(event) {
  const button = event.target.closest("[data-feedback]");
  if (!button) return;

  const card = button.closest("[data-id]");
  const item = flaggedItems.find((entry) => entry.id === Number(card.dataset.id));
  if (!item || item.reviewStatus !== "Pending") return;

  const moderatorAction = button.dataset.feedback;
  item.reviewStatus = moderatorAction === "approve" ? "Approved" : "Rejected";
  item.reviewedAt = formatTimestamp();
  if (moderatorAction === "reject") {
    item.action = "block";
  }
  renderFlaggedDashboard();
  feedbackText.textContent = `Moderator feedback saved: ${item.username} moved to Reviewed as ${item.reviewStatus}.`;
  feedbackText.classList.remove("hidden");

  try {
    await logModeratorFeedback(item, moderatorAction);
  } catch (error) {
    errorText.textContent = "Moderator feedback updated in UI, but logging failed.";
  }
}

async function processNextStreamComment() {
  const comment = streamComments[streamIndex % streamComments.length];
  streamIndex += 1;
  streamStatus.textContent = "Processing";
  try {
    const data = await moderateComment(comment.text);
    addLiveFeedItem(comment, data);
    updateStats(data);
    updateEvaluationCounters(comment, data);
    updateSafetyOverrideCounter(data);
    streamStatus.textContent = "Live";
  } catch (error) {
    streamStatus.textContent = "Error";
    errorText.textContent = error.message;
  }
}

function startStream() {
  if (streamTimer) return;
  streamStartedAt = streamStartedAt || performance.now();
  streamButton.textContent = "Pause Stream";
  streamStatus.textContent = "Live";
  processNextStreamComment();
  streamTimer = window.setInterval(processNextStreamComment, 1600);
}

function stopStream() {
  window.clearInterval(streamTimer);
  streamTimer = null;
  streamButton.textContent = "Start Stream";
  streamStatus.textContent = "Paused";
}

function resetFeed() {
  stopStream();
  streamIndex = 0;
  processedCount = 0;
  totalLatency = 0;
  streamStartedAt = null;
  flaggedItems = [];
  flaggedItemId = 0;
  falsePositiveCount = 0;
  falseNegativeCount = 0;
  truePositiveCount = 0;
  safetyOverrideCount = 0;
  totalProcessed.textContent = "0";
  throughputText.textContent = "0.00";
  avgLatencyText.textContent = "Not measured";
  precisionText.textContent = "Not evaluated";
  recallText.textContent = "Not evaluated";
  f1Text.textContent = "Not evaluated";
  falsePositiveText.textContent = "0";
  falseNegativeText.textContent = "0";
  safetyOverrideText.textContent = "0 (0%)";
  feedbackText.textContent = "";
  feedbackText.classList.add("hidden");
  criticalFeed.innerHTML = '<p class="empty-state">Blocked comments will appear here.</p>';
  moderateFeed.innerHTML = '<p class="empty-state">Warning comments will appear here.</p>';
  safeFeed.innerHTML = '<p class="empty-state">Allowed comments will appear here.</p>';
  renderFlaggedDashboard();
  streamStatus.textContent = "Idle";
}

document.querySelectorAll(".example-chip").forEach((button) => {
  button.addEventListener("click", () => {
    commentInput.value = button.dataset.text;
    analyzeComment();
  });
});

clearButton.addEventListener("click", () => {
  commentInput.value = "";
  errorText.textContent = "";
  latencyBadge.textContent = "Response time: Not measured";
  actionBadge.className = "action-badge neutral";
  actionBadge.textContent = "Enter a comment to analyze moderation behavior.";
  confidenceText.textContent = "Not evaluated";
  impactText.textContent = "Not evaluated";
  reliabilityText.textContent = "Not evaluated";
  categoryText.textContent = "Not evaluated";
  policyText.textContent = "Policy: Balanced (Standard sensitivity)";
  priorityText.textContent = "Decision Priority: Awaiting moderation decision";
  decisionPathText.textContent = "Decision Path: Awaiting moderation decision";
  severitySourceText.textContent = "Severity Source: Awaiting moderation decision";
  contextInfluenceText.textContent = "Context Influence: Awaiting moderation decision";
  confidenceRationaleText.textContent = "Confidence rationale: Awaiting moderation decision";
  indicatorList.innerHTML = "<p>Key indicators will appear here.</p>";
  suggestionText.textContent = "";
  suggestionText.classList.add("hidden");
  evalCard.classList.add("hidden");
  groundTruthSelect.value = "none";
  ruleText.textContent = "Rule applied: None (no policy triggered)";
  reasonText.textContent = "Enter a comment to see the moderation decision.";
  tokenHighlights.innerHTML = '<span class="placeholder-token">Important words will appear here</span>';
  evidenceHighlights.innerHTML = "";
  renderEmptyScores();
});

analyzeButton.addEventListener("click", analyzeComment);
streamButton.addEventListener("click", () => (streamTimer ? stopStream() : startStream()));
clearFeedButton.addEventListener("click", resetFeed);
severityFilter.addEventListener("change", renderFlaggedDashboard);
categoryFilter.addEventListener("change", renderFlaggedDashboard);
blockedList.addEventListener("click", handleModeratorAction);
warningList.addEventListener("click", handleModeratorAction);

renderEmptyScores();
renderFlaggedDashboard();
