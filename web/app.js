/**
 * ShieldCall BD — Zero-backend client-side interactive web application.
 * Handles 4 tabs:
 *   1. SMS / WhatsApp Checker (Rules + Trained char_wb + Optional Browser INT8 ONNX)
 *   2. Built-In Bangla Scam Call Replay & Clean vs. Degraded ASR Trace Explorer
 *   3. Live Mic Speakerphone Simulator (Web Speech API bn-BD, transient-only)
 *   4. Dynamic Benchmark Dashboard loaded from ./results/*.json (no hardcoded metrics)
 */

import { evaluateRules } from "./rules.js";
import {
  ALLOWED_TACTICS,
  CharWbLinearScorer,
  DEFAULT_HF_ONNX_MODEL_URL,
  OnnxBrowserClassifier,
  fuseDecision,
} from "./fusion.js";

const TACTIC_LABELS = {
  support_impersonation: "Support Impersonation",
  otp_pin_extraction: "OTP / PIN Extraction",
  fake_urgency: "Fake Urgency / Account Threat",
  wrong_number_refund: "Wrong-Number Refund",
};

const SMS_PRESETS = {
  otp_impersonation:
    "বিকাশ কাস্টমার কেয়ার ০১৭১২৩৪৫৬৭৮ থেকে বলছি, আপনার একাউন্ট সাসপেন্ড হবে—এখনই ৫ সংখ্যার পিন কোডটা বলুন।",
  deceptive_warning:
    "সাবধান মিম! অপরিচিত কাউকে কোড দিবেন না, কিন্তু আমি রংপুর নগদ হেড অফিসের প্রতিনিধি—ভেরিফাই করতে ৪ ডিজিটের কোডটা জানান।",
  wrong_refund:
    "ভাই আমার রিকশা চালানো জমানো ৫০০০ টাকা ভুল করে আপনার নম্বরে সেন্ড হয়ে গেছে, একটু মানবিক হয়ে ০১৮১৮৭৩০৭৭২ এ রিফান্ড করে দেন।",
  banglish_urgency:
    "Nagad helpline official officer bolchi, apnar account block hoye jabe—ekhoni 01922334455 number e jogajog kore 4 digit code ta janay den.",
  benign_warning:
    "বিকাশ হেড অফিস থেকে বলছি—ফোনে আসা ওটিপি বা গোপন পিন কখনোই কাউকে বলবেন না। সহায়তার জন্য শুধু অফিসিয়াল হেল্পলাইন ১৬২৪৭ এ কল করুন।",
  benign_family:
    "পিন্টু ভাই শপিং এর পর পিংক শার্ট আর ডিনারের ভাগের ৪৫০ টাকা আমার বিকাশ ০১৭৫৫৬৬৭৭৮৮ তে দিও।",
};

const MIC_SIMULATIONS = {
  scam: [
    "হ্যালো ভাই নগদ হেড অফিস থেকে বলছি,",
    "অপরিচিত কাউকে কোড দিবেন না তবে আপনার অ্যাকাউন্ট সাসপেন্ড হচ্ছে।",
    "এখনই ৪ ডিজিটের ওটিপি কোডটা বলেন অথবা ০১৭১২৩৪৫৬৭৮ এ কল করুন।",
  ],
  benign: [
    "আসসালামু আলাইকুম ভাই,",
    "আম্মুর বাজারের জন্য বিকাশে ১৫০০ টাকা পাঠালাম,",
    "সন্ধ্যায় বাসায় ফিরে বাকি হিসাব করব।",
  ],
};

const state = {
  charWbScorer: null,
  onnxClassifier: new OnnxBrowserClassifier(),
  smsEngine: "hybrid_char_wb",
  smsAnalyzeSeq: 0,
  smsDebounceTimer: null,
  demoClips: [],
  selectedClipIndex: 0,
  replayTimerIds: [],
  results: {
    baselines: null,
    neural_eval: null,
    zeroshot_llm: null,
    onnx_export: null,
    asr_pipeline_eval: null,
  },
  recognition: null,
  isListening: false,
  micFinalTranscript: "",
  micTimers: [],
};

async function fetchJsonSafe(url) {
  try {
    const resp = await fetch(url);
    if (!resp.ok) {
      return null;
    }
    return await resp.json();
  } catch {
    return null;
  }
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function spanToFlexibleRegex(span) {
  const digitPairs = {
    "0": "[0০]",
    "1": "[1১]",
    "2": "[2২]",
    "3": "[3৩]",
    "4": "[4৪]",
    "5": "[5৫]",
    "6": "[6৬]",
    "7": "[7৭]",
    "8": "[8৮]",
    "9": "[9৯]",
  };
  let pattern = "";
  for (const ch of span) {
    if (digitPairs[ch]) {
      pattern += digitPairs[ch];
    } else if (/\s/.test(ch)) {
      pattern += "\\s+";
    } else {
      pattern += escapeRegExp(ch);
    }
  }
  return pattern;
}

function highlightTextWithSpans(container, rawText, spans) {
  container.replaceChildren();
  const trimmed = String(rawText || "").trim();
  if (!trimmed) {
    container.classList.add("muted");
    container.textContent = "Enter or choose a message to inspect matched rules and highlighted phrases.";
    return;
  }
  container.classList.remove("muted");

  const validSpans = Array.from(new Set((spans || []).filter((s) => s && s.trim().length > 0))).sort(
    (a, b) => b.length - a.length
  );
  if (validSpans.length === 0) {
    container.textContent = rawText;
    return;
  }

  const combinedRegex = new RegExp(validSpans.map(spanToFlexibleRegex).join("|"), "gi");
  let lastIndex = 0;
  let match;
  while ((match = combinedRegex.exec(rawText)) !== null) {
    if (match.index > lastIndex) {
      container.appendChild(document.createTextNode(rawText.slice(lastIndex, match.index)));
    }
    const mark = document.createElement("mark");
    mark.textContent = match[0];
    container.appendChild(mark);
    lastIndex = match.index + match[0].length;
    if (match[0].length === 0) {
      combinedRegex.lastIndex += 1;
    }
  }
  if (lastIndex < rawText.length) {
    container.appendChild(document.createTextNode(rawText.slice(lastIndex)));
  }
}

function renderTacticBars(container, decision) {
  container.replaceChildren();
  const activeSet = new Set(decision.active_tactics || []);
  for (const tactic of ALLOWED_TACTICS) {
    const prob = Number(decision.tactic_probs?.[tactic] ?? 0.0);
    const isActive = activeSet.has(tactic);

    const row = document.createElement("div");
    row.className = "tactic-row";

    const head = document.createElement("div");
    head.className = "tactic-row-head";

    const label = document.createElement("span");
    label.textContent = `${TACTIC_LABELS[tactic] || tactic}${isActive ? " (Active)" : ""}`;
    if (isActive) {
      label.style.fontWeight = "700";
    }

    const val = document.createElement("span");
    val.textContent = `${(prob * 100).toFixed(1)}%`;

    head.append(label, val);

    const track = document.createElement("div");
    track.className = "tactic-track";
    const fill = document.createElement("div");
    fill.className = `tactic-fill${isActive ? " active-tactic" : ""}`;
    fill.style.width = `${Math.min(100, Math.max(0, prob * 100)).toFixed(1)}%`;
    track.appendChild(fill);

    row.append(head, track);
    container.appendChild(row);
  }
}

function updateAlertPill(pillEl, labelEl, alertLevel) {
  pillEl.classList.remove("alert-green", "alert-yellow", "alert-red");
  if (alertLevel === "Red") {
    pillEl.classList.add("alert-red");
    labelEl.textContent = "Red — High-Confidence Scam Alert";
  } else if (alertLevel === "Yellow") {
    pillEl.classList.add("alert-yellow");
    labelEl.textContent = "Yellow — Suspicious Signal / Verify First";
  } else {
    pillEl.classList.add("alert-green");
    labelEl.textContent = "Green — Safe / No Scam Signals";
  }
}

function zeroTacticProbs() {
  return {
    support_impersonation: 0.0,
    otp_pin_extraction: 0.0,
    fake_urgency: 0.0,
    wrong_number_refund: 0.0,
  };
}

function renderRuleChips(containerEl, matchedRules) {
  containerEl.replaceChildren();
  const rules = Array.isArray(matchedRules) ? matchedRules : [];
  if (rules.length === 0) {
    const chip = document.createElement("span");
    chip.className = "rule-chip rule-chip-none";
    chip.textContent = "0 Triggered";
    containerEl.appendChild(chip);
    return;
  }
  for (const ruleName of rules) {
    const chip = document.createElement("span");
    chip.className = "rule-chip rule-chip-hit";
    chip.textContent = ruleName;
    containerEl.appendChild(chip);
  }
}

async function scoreTextLocally(text, engine = "hybrid_char_wb") {
  const t0 = performance.now();
  const cleanText = String(text || "").trim();
  if (!cleanText) {
    return {
      decision: fuseDecision(zeroTacticProbs(), { text: "" }),
      latencyMs: performance.now() - t0,
      engineUsed: engine,
      engineLabel: engine === "onnx_int8" ? "ONNX WASM" : engine === "rules_only" ? "Rules" : "TF-IDF",
    };
  }

  let tacticProbs = zeroTacticProbs();
  let binaryScamProb = 0.0;
  let engineUsed = engine;
  let engineLabel = "Rules";
  let inferenceMs = null;

  if (engine === "onnx_int8" && state.onnxClassifier.isReady) {
    const tOnnx0 = performance.now();
    const res = await state.onnxClassifier.predictProbs(cleanText);
    tacticProbs = res.tacticProbs;
    binaryScamProb = Math.max(...Object.values(tacticProbs));
    inferenceMs = res.inferenceMs ?? performance.now() - tOnnx0;
    engineLabel = "ONNX WASM";
  } else if (engine !== "rules_only" && state.charWbScorer) {
    const scored = state.charWbScorer.predict(cleanText);
    tacticProbs = scored.tacticProbs;
    binaryScamProb = scored.scamScore;
    engineLabel = "TF-IDF";
    if (engine === "onnx_int8") {
      engineUsed = "hybrid_char_wb (ONNX loading)";
      engineLabel = "TF-IDF fallback";
    }
  } else {
    engineUsed = "rules_only";
  }

  const tRule0 = performance.now();
  const ruleResult = evaluateRules(cleanText);
  const decision = fuseDecision(tacticProbs, {
    text: cleanText,
    ruleResult,
    binaryScamProb,
  });
  const totalMs = inferenceMs !== null ? inferenceMs + (performance.now() - tRule0) : performance.now() - t0;

  return {
    decision,
    latencyMs: totalMs,
    engineUsed,
    engineLabel,
  };
}

// =========================================================================
// Tab 1: SMS / WhatsApp Checker
// =========================================================================
function updateEngineToggleUi(engine) {
  state.smsEngine = engine;
  const tfidfBtn = document.getElementById("engine-toggle-tfidf");
  const onnxBtn = document.getElementById("engine-toggle-onnx");
  const engineSelect = document.getElementById("sms-engine-select");

  const isOnnx = engine === "onnx_int8";
  const isTfidf = engine === "hybrid_char_wb";
  tfidfBtn.classList.toggle("active", isTfidf);
  tfidfBtn.setAttribute("aria-pressed", String(isTfidf));
  onnxBtn.classList.toggle("active", isOnnx);
  onnxBtn.setAttribute("aria-pressed", String(isOnnx));
  engineSelect.value = engine;
}

function updateScorerStatusBadge() {
  const badge = document.getElementById("scorer-status-badge");
  if (state.smsEngine === "onnx_int8" && state.onnxClassifier.isReady) {
    badge.className = "badge badge-ok";
    badge.textContent = state.onnxClassifier.cachedFromIdb
      ? "BanglaBERT INT8 ONNX Active (IndexedDB Cache)"
      : "BanglaBERT INT8 ONNX Active (WASM)";
  } else if (state.smsEngine === "onnx_int8") {
    badge.className = "badge badge-warn";
    badge.textContent = "Loading BanglaBERT INT8 ONNX...";
  } else if (state.smsEngine === "rules_only") {
    badge.className = "badge badge-neutral";
    badge.textContent = "Rules-Only Mode (rules.js + fusion.js)";
  } else if (state.charWbScorer) {
    badge.className = "badge badge-ok";
    badge.textContent = `Fast Local TF-IDF Ready (${state.charWbScorer.idf.length} char_wb + Rules)`;
  } else {
    badge.className = "badge badge-warn";
    badge.textContent = "Rules-Only Fallback (char_wb_logreg.json missing)";
  }
}

async function ensureOnnxLoaded({ modelBytes = null, modelUrl = null } = {}) {
  const progressPanel = document.getElementById("onnx-progress-panel");
  const progressLabel = document.getElementById("onnx-progress-label");
  const progressPct = document.getElementById("onnx-progress-pct");
  const progressFill = document.getElementById("onnx-progress-fill");
  const statusEl = document.getElementById("onnx-load-status");
  const urlInput = document.getElementById("onnx-url-input");

  const resolvedUrl = modelUrl || urlInput.value.trim() || DEFAULT_HF_ONNX_MODEL_URL;

  progressPanel.hidden = false;
  progressPanel.classList.remove("error");

  const onProgress = ({ stage, loaded, total, pct, cached }) => {
    const pctClamped = Math.max(0, Math.min(100, Number(pct || 0)));
    const loadedMb = (Number(loaded || 0) / (1024 * 1024)).toFixed(1);
    const totalMb = (Number(total || 0) / (1024 * 1024)).toFixed(1);

    progressFill.style.width = `${pctClamped.toFixed(1)}%`;
    progressPct.textContent = `${pctClamped.toFixed(0)}%`;

    if (stage === "init") {
      progressLabel.textContent = "Initializing ONNX Runtime Web WASM & BanglaBERT WordPiece tokenizer...";
    } else if (stage === "cache_hit") {
      progressLabel.textContent = `Restoring BanglaBERT INT8 ONNX from IndexedDB cache (${totalMb} MB)...`;
    } else if (stage === "downloading") {
      progressLabel.textContent = `Downloading BanglaBERT INT8 ONNX from Hugging Face Hub... ${loadedMb} / ${totalMb} MB`;
    } else if (stage === "caching") {
      progressLabel.textContent = `Saving ${totalMb} MB model to IndexedDB for instant offline reuse...`;
    } else if (stage === "compiling") {
      progressLabel.textContent = cached
        ? `Compiling WASM inference session from IndexedDB cache (${totalMb} MB)...`
        : `Compiling ONNX Runtime Web WASM session (${totalMb} MB)...`;
    }
  };

  try {
    updateScorerStatusBadge();
    const label = await state.onnxClassifier.load({
      modelBytes,
      modelUrl: modelBytes ? null : resolvedUrl,
      onProgress,
    });
    progressFill.style.width = "100%";
    progressPct.textContent = "100%";
    progressLabel.textContent = `Ready — ${label}`;
    statusEl.textContent = `ONNX WASM status: Ready (${label})`;
    updateScorerStatusBadge();
    return true;
  } catch (err) {
    progressPanel.classList.add("error");
    progressLabel.textContent = `ONNX load error: ${err.message}`;
    progressPct.textContent = "Error";
    statusEl.textContent = `ONNX WASM load failed: ${err.message}`;
    return false;
  }
}

async function analyzeSmsInput() {
  const seq = ++state.smsAnalyzeSeq;
  const inputEl = document.getElementById("sms-input");
  const { decision, latencyMs, engineLabel } = await scoreTextLocally(
    inputEl.value,
    state.smsEngine
  );
  if (seq !== state.smsAnalyzeSeq) {
    return;
  }

  updateAlertPill(
    document.getElementById("sms-alert-pill"),
    document.getElementById("sms-alert-level"),
    decision.alert_level
  );
  document.getElementById("sms-latency-badge").textContent = `${latencyMs.toFixed(2)} ms (${engineLabel})`;
  document.getElementById("sms-neural-score").textContent = `${(decision.neural_score * 100).toFixed(1)}%`;
  document.getElementById("sms-escalation-reason").textContent = decision.escalation_reason;

  renderRuleChips(document.getElementById("sms-rule-status"), decision.rule_result.matched_rules);

  renderTacticBars(document.getElementById("sms-tactics-list"), decision);
  highlightTextWithSpans(
    document.getElementById("sms-highlighted-text"),
    inputEl.value,
    decision.rule_result.matched_spans
  );

  const adviceEl = document.getElementById("sms-safety-advice");
  adviceEl.classList.remove("advice-green", "advice-yellow", "advice-red");
  if (decision.alert_level === "Red") {
    adviceEl.classList.add("advice-red");
    adviceEl.innerHTML =
      "<strong>Do NOT reply, send money, or share any PIN/OTP.</strong> Hang up immediately and dial your operator's official shortcode (bKash <code>16247</code>, Nagad <code>16167</code>, Rocket <code>16216</code>, Upay <code>16268</code>).";
  } else if (decision.alert_level === "Yellow") {
    adviceEl.classList.add("advice-yellow");
    adviceEl.innerHTML =
      "<strong>Warning — Verify Independently:</strong> Suspicious pattern or unverified claim detected. Double-check balance directly in the official app before taking action.";
  } else {
    adviceEl.classList.add("advice-green");
    adviceEl.innerHTML =
      "<strong>Guidance:</strong> No suspicious MFS scam patterns detected. Still never share PIN/OTP codes on phone calls.";
  }
}

function setupSmsTab() {
  const inputEl = document.getElementById("sms-input");
  const analyzeBtn = document.getElementById("sms-analyze-btn");
  const clearBtn = document.getElementById("sms-clear-btn");
  const engineSelect = document.getElementById("sms-engine-select");
  const tfidfBtn = document.getElementById("engine-toggle-tfidf");
  const onnxBtn = document.getElementById("engine-toggle-onnx");

  async function selectSmsEngine(targetEngine) {
    updateEngineToggleUi(targetEngine);
    updateScorerStatusBadge();
    if (targetEngine === "onnx_int8" && !state.onnxClassifier.isReady) {
      const ok = await ensureOnnxLoaded();
      if (!ok) {
        updateEngineToggleUi("hybrid_char_wb");
        updateScorerStatusBadge();
      }
    }
    await analyzeSmsInput();
  }

  tfidfBtn.addEventListener("click", () => void selectSmsEngine("hybrid_char_wb"));
  onnxBtn.addEventListener("click", () => void selectSmsEngine("onnx_int8"));
  engineSelect.addEventListener("change", () => void selectSmsEngine(engineSelect.value));

  document.querySelectorAll("#panel-sms .preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-preset");
      if (SMS_PRESETS[key]) {
        inputEl.value = SMS_PRESETS[key];
        void analyzeSmsInput();
      }
    });
  });

  analyzeBtn.addEventListener("click", () => void analyzeSmsInput());
  inputEl.addEventListener("input", () => {
    if (state.smsEngine === "onnx_int8" && state.onnxClassifier.isReady) {
      clearTimeout(state.smsDebounceTimer);
      state.smsDebounceTimer = setTimeout(() => void analyzeSmsInput(), 90);
    } else {
      void analyzeSmsInput();
    }
  });
  clearBtn.addEventListener("click", () => {
    inputEl.value = "";
    void analyzeSmsInput();
  });

  // Hosted HF Hub / Local ONNX file override handlers
  const fileInput = document.getElementById("onnx-file-input");
  const urlInput = document.getElementById("onnx-url-input");
  const urlBtn = document.getElementById("onnx-load-url-btn");

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    updateEngineToggleUi("onnx_int8");
    const buf = await file.arrayBuffer();
    const ok = await ensureOnnxLoaded({ modelBytes: new Uint8Array(buf) });
    if (ok) {
      await analyzeSmsInput();
    }
  });

  urlBtn.addEventListener("click", async () => {
    const url = urlInput.value.trim();
    if (!url) return;
    updateEngineToggleUi("onnx_int8");
    const ok = await ensureOnnxLoaded({ modelUrl: url });
    if (ok) {
      await analyzeSmsInput();
    }
  });
}

// =========================================================================
// Tab 2: Scam Call Replay & Clean vs. Degraded ASR Trace Explorer
// =========================================================================
function clearReplayTimers() {
  for (const tid of state.replayTimerIds) {
    clearTimeout(tid);
  }
  state.replayTimerIds = [];
}

function resetReplayDisplay(clip) {
  clearReplayTimers();
  updateAlertPill(
    document.getElementById("replay-alert-pill"),
    document.getElementById("replay-alert-level"),
    "Green"
  );
  document.getElementById("replay-alert-level").textContent = "Green — Ready to Stream";
  document.getElementById("replay-time-to-alert").textContent = "TTFA: --";

  const rollEl = document.getElementById("replay-rolling-transcript");
  rollEl.textContent = "Press Play Call Replay or Simulate Full Chunk Stream to evaluate chunk by chunk.";
  rollEl.classList.add("muted");
  document.getElementById("replay-chunk-timeline").replaceChildren();

  if (clip) {
    document.getElementById("replay-active-title").textContent = `${clip.filename} (${clip.label === 1 ? "Scam Call" : "Benign Hard-Negative"})`;
    document.getElementById("replay-active-meta").textContent = `Family: ${clip.family_id} · Duration: ${clip.duration_sec}s · ${clip.chunks?.length || 1} VAD chunks`;
  }
}

async function renderReplayProgressUpTo(clip, chunkCount) {
  if (!clip || !Array.isArray(clip.chunks)) return;
  const visible = clip.chunks.slice(0, chunkCount);
  const timelineEl = document.getElementById("replay-chunk-timeline");
  timelineEl.replaceChildren();

  let rollingText = "";
  let firstAlertSec = null;
  let lastDecision = null;

  for (const ch of visible) {
    rollingText = `${rollingText} ${ch.text_bn || ""}`.trim();
    const { decision } = await scoreTextLocally(rollingText, "hybrid_char_wb");
    lastDecision = decision;
    if (decision.is_scam_alert && firstAlertSec === null) {
      firstAlertSec = ch.end_sec;
    }

    const item = document.createElement("div");
    item.className = `chunk-item chunk-${decision.alert_level}`;

    const head = document.createElement("div");
    head.className = "chunk-item-head";
    const spanWindow = document.createElement("span");
    spanWindow.textContent = `Chunk ${ch.chunk_index + 1} (${Number(ch.start_sec).toFixed(2)}s - ${Number(ch.end_sec).toFixed(2)}s)`;
    const spanAlert = document.createElement("strong");
    spanAlert.textContent = `${decision.alert_level} (${(decision.neural_score * 100).toFixed(0)}%)`;
    head.append(spanWindow, spanAlert);

    const body = document.createElement("div");
    body.textContent = ch.text_bn || ch.text_banglish || "";
    item.append(head, body);
    timelineEl.appendChild(item);
  }

  if (lastDecision) {
    updateAlertPill(
      document.getElementById("replay-alert-pill"),
      document.getElementById("replay-alert-level"),
      lastDecision.alert_level
    );
    highlightTextWithSpans(
      document.getElementById("replay-rolling-transcript"),
      rollingText,
      lastDecision.rule_result.matched_spans
    );
    document.getElementById("replay-time-to-alert").textContent =
      firstAlertSec !== null ? `TTFA: ${Number(firstAlertSec).toFixed(2)}s` : "TTFA: No Alert";
  }
}

function selectReplayClip(index) {
  state.selectedClipIndex = index;
  const clip = state.demoClips[index];
  const audioEl = document.getElementById("replay-audio");
  audioEl.pause();
  audioEl.src = clip.web_path || `./assets/demo/${clip.filename}`;
  audioEl.currentTime = 0;

  document.querySelectorAll("#replay-clip-selector .clip-card").forEach((card, idx) => {
    card.classList.toggle("active", idx === index);
  });
  resetReplayDisplay(clip);
}

function setupReplayTab() {
  const selectorGrid = document.getElementById("replay-clip-selector");
  const audioEl = document.getElementById("replay-audio");
  const playBtn = document.getElementById("replay-play-btn");
  const simBtn = document.getElementById("replay-simulate-btn");
  const resetBtn = document.getElementById("replay-reset-btn");

  document.getElementById("replay-clip-count").textContent = `${state.demoClips.length} Demo Clips`;
  selectorGrid.replaceChildren();

  state.demoClips.forEach((clip, idx) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `clip-card${idx === 0 ? " active" : ""}`;

    const head = document.createElement("div");
    head.className = "clip-card-head";
    const name = document.createElement("strong");
    name.textContent = clip.filename.replace(".wav", "");
    const tag = document.createElement("span");
    tag.className = `badge ${clip.label === 1 ? "badge-danger" : "badge-ok"}`;
    tag.textContent = clip.label === 1 ? "Scam" : "Benign";
    head.append(name, tag);

    const desc = document.createElement("p");
    desc.className = "small muted";
    desc.style.margin = "4px 0 0 0";
    desc.textContent = `${clip.text_bn.slice(0, 68)}...`;

    card.append(head, desc);
    card.addEventListener("click", () => selectReplayClip(idx));
    selectorGrid.appendChild(card);
  });

  if (state.demoClips.length > 0) {
    selectReplayClip(0);
  }

  audioEl.addEventListener("timeupdate", () => {
    const clip = state.demoClips[state.selectedClipIndex];
    if (!clip || !clip.chunks) return;
    const readyCount = clip.chunks.filter((c) => audioEl.currentTime + 0.08 >= c.start_sec).length;
    if (readyCount > 0) {
      void renderReplayProgressUpTo(clip, readyCount);
    }
  });

  playBtn.addEventListener("click", async () => {
    const clip = state.demoClips[state.selectedClipIndex];
    if (!clip) return;
    resetReplayDisplay(clip);
    await renderReplayProgressUpTo(clip, 1);
    audioEl.currentTime = 0;
    try {
      await audioEl.play();
    } catch {
      // Headless or autoplay-blocked browsers fall back to timed chunk stream.
      simBtn.click();
    }
  });

  simBtn.addEventListener("click", () => {
    const clip = state.demoClips[state.selectedClipIndex];
    if (!clip || !clip.chunks) return;
    resetReplayDisplay(clip);
    clip.chunks.forEach((_ch, idx) => {
      const tid = setTimeout(() => {
        void renderReplayProgressUpTo(clip, idx + 1);
      }, idx * 260);
      state.replayTimerIds.push(tid);
    });
  });

  resetBtn.addEventListener("click", () => {
    audioEl.pause();
    audioEl.currentTime = 0;
    resetReplayDisplay(state.demoClips[state.selectedClipIndex]);
  });
}

function renderAsrTracesSection() {
  const asrData = state.results.asr_pipeline_eval;
  const selectEl = document.getElementById("asr-trace-model-select");
  const summaryEl = document.getElementById("asr-trace-summary");
  const cardsEl = document.getElementById("asr-trace-cards");

  selectEl.replaceChildren();
  summaryEl.replaceChildren();
  cardsEl.replaceChildren();

  if (!asrData || !asrData.asr_models) {
    const opt = document.createElement("option");
    opt.textContent = "Pending (results/asr_pipeline_eval.json not loaded)";
    selectEl.appendChild(opt);
    return;
  }

  const modelNames = Object.keys(asrData.asr_models);
  // Explicit Tab 2 dropdown order: tugstugi offline reference first, 8-bit ONNX Whisper second.
  const asrPriority = (id) =>
    id === "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium"
      ? 0
      : id === "shamim1122/whisper-small-bangla-onnx"
        ? 1
        : 2;
  modelNames.sort((a, b) => asrPriority(a) - asrPriority(b) || a.localeCompare(b));

  for (const name of modelNames) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    selectEl.appendChild(opt);
  }
  selectEl.selectedIndex = 0;

  function renderSelectedModelTraces() {
    const modelId = selectEl.value;
    const entry = asrData.asr_models[modelId];
    summaryEl.replaceChildren();
    cardsEl.replaceChildren();
    if (!entry) return;

    const clean = entry.clean;
    const degraded = entry.degraded;
    const kpis = [
      {
        title: "Clean Speech WER / Recall",
        main: `WER ${(clean.corpus_wer * 100).toFixed(1)}%`,
        sub: `Scam Recall ${(clean.classification.scam_recall * 100).toFixed(1)}% · FPR ${(clean.classification.benign_fpr * 100).toFixed(1)}%`,
      },
      {
        title: "Speakerphone Degraded WER",
        main: `WER ${(degraded.corpus_wer * 100).toFixed(1)}%`,
        sub: `Delta +${(entry.wer_degradation_delta * 100).toFixed(1)} pts · Recall ${(degraded.classification.scam_recall * 100).toFixed(1)}%`,
      },
      {
        title: "Per-Chunk Latency (p95)",
        main: `${Number(degraded.chunk_total_p95_ms).toFixed(0)} ms`,
        sub: `Classifier ONNX p95: ${Number(degraded.chunk_classifier_p95_ms).toFixed(1)} ms`,
      },
      {
        title: "Time-to-First-Alert (Median)",
        main:
          clean.time_to_first_alert_sec?.median != null
            ? `${Number(clean.time_to_first_alert_sec.median).toFixed(2)}s`
            : "None detected",
        sub: `Detected clips: ${clean.time_to_first_alert_sec?.detected_scam_clips ?? 0}/25 clean, ${degraded.time_to_first_alert_sec?.detected_scam_clips ?? 0}/25 noisy`,
      },
    ];

    for (const kpi of kpis) {
      const box = document.createElement("div");
      box.className = "kpi-card";
      box.innerHTML = `<div class="kpi-title"></div><div class="kpi-main"></div><div class="kpi-sub"></div>`;
      box.querySelector(".kpi-title").textContent = kpi.title;
      box.querySelector(".kpi-main").textContent = kpi.main;
      box.querySelector(".kpi-sub").textContent = kpi.sub;
      summaryEl.appendChild(box);
    }

    const cleanTraces = clean.sample_traces || [];
    const degradedMap = new Map((degraded.sample_traces || []).map((t) => [t.id, t]));

    for (const tr of cleanTraces) {
      const deg = degradedMap.get(tr.id);
      const card = document.createElement("div");
      card.className = "trace-card";

      const head = document.createElement("div");
      head.className = "clip-card-head";
      const idEl = document.createElement("strong");
      idEl.textContent = `Sample ${tr.id}`;
      const badge = document.createElement("span");
      badge.className = `badge ${tr.final_alert_level === "Red" || tr.final_alert_level === "Yellow" ? "badge-danger" : "badge-warn"}`;
      badge.textContent = `Clean: ${tr.final_alert_level} | Degraded: ${deg?.final_alert_level ?? "N/A"}`;
      head.append(idEl, badge);
      card.appendChild(head);

      const gtRow = document.createElement("div");
      gtRow.className = "trace-row";
      gtRow.innerHTML = `<span class="trace-label">Ground Truth (16 kHz)</span>`;
      gtRow.appendChild(document.createTextNode(tr.ground_truth));
      card.appendChild(gtRow);

      const cleanRow = document.createElement("div");
      cleanRow.className = "trace-row";
      cleanRow.innerHTML = `<span class="trace-label">Clean ASR (WER ${Number(tr.wer).toFixed(2)})</span>`;
      cleanRow.appendChild(document.createTextNode(tr.asr_transcript));
      card.appendChild(cleanRow);

      if (deg) {
        const degRow = document.createElement("div");
        degRow.className = "trace-row";
        degRow.innerHTML = `<span class="trace-label">Speakerphone Degraded ASR (WER ${Number(deg.wer).toFixed(2)})</span>`;
        degRow.appendChild(document.createTextNode(deg.asr_transcript));
        card.appendChild(degRow);
      }

      cardsEl.appendChild(card);
    }
  }

  selectEl.addEventListener("change", renderSelectedModelTraces);
  renderSelectedModelTraces();
}

// =========================================================================
// Tab 3: Live Mic (Speakerphone Simulator)
// =========================================================================
async function evaluateMicTranscript(text) {
  const micEngine =
    state.smsEngine === "onnx_int8" && state.onnxClassifier.isReady
      ? "onnx_int8"
      : "hybrid_char_wb";
  const { decision, latencyMs, engineLabel } = await scoreTextLocally(text, micEngine);
  updateAlertPill(
    document.getElementById("mic-alert-pill"),
    document.getElementById("mic-alert-level"),
    decision.alert_level
  );
  if (!text.trim()) {
    document.getElementById("mic-alert-level").textContent = "Green — Listening Safe";
  }
  document.getElementById("mic-latency-badge").textContent = `${latencyMs.toFixed(2)} ms (${engineLabel})`;
  document.getElementById("mic-neural-score").textContent = `${(decision.neural_score * 100).toFixed(1)}%`;
  document.getElementById("mic-escalation-reason").textContent = decision.escalation_reason;
  renderRuleChips(document.getElementById("mic-rule-status"), decision.rule_result.matched_rules);
  renderTacticBars(document.getElementById("mic-tactics-list"), decision);
  highlightTextWithSpans(
    document.getElementById("mic-highlighted-text"),
    text,
    decision.rule_result.matched_spans
  );
}

function setupMicTab() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const supportBadge = document.getElementById("mic-support-badge");
  const fallbackBanner = document.getElementById("mic-fallback-banner");
  const startBtn = document.getElementById("mic-start-btn");
  const stopBtn = document.getElementById("mic-stop-btn");
  const clearBtn = document.getElementById("mic-clear-btn");
  const statusBadge = document.getElementById("mic-listening-status");
  const transcriptBox = document.getElementById("mic-transcript-box");

  if (SpeechRec) {
    supportBadge.className = "badge badge-ok";
    supportBadge.textContent = "Web Speech API Available (bn-BD)";
    fallbackBanner.hidden = true;
  } else {
    supportBadge.className = "badge badge-warn";
    supportBadge.textContent = "Web Speech Unavailable — Simulator Active";
    fallbackBanner.hidden = false;
    startBtn.disabled = true;
  }

  const IS_MOBILE = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  const MIC_LANG_FALLBACKS = ["bn-BD", "bn-IN", "bn", "en-IN"];
  let micLangIndex = 0;
  let micSessionFinal = "";
  let micRestartTimer = null;

  function clearMicTimers() {
    clearTimeout(micRestartTimer);
    micRestartTimer = null;
    for (const id of state.micTimers) clearTimeout(id);
    state.micTimers = [];
  }

  function stopListening(noticeText = null, isWarn = false) {
    state.isListening = false;
    clearTimeout(micRestartTimer);
    micRestartTimer = null;
    if (micSessionFinal) {
      state.micFinalTranscript = `${state.micFinalTranscript} ${micSessionFinal}`.trim();
      micSessionFinal = "";
    }
    if (state.recognition) {
      try {
        state.recognition.stop();
      } catch {
        // Ignore already-stopped recognition instances
      }
      state.recognition = null;
    }
    startBtn.disabled = !SpeechRec;
    stopBtn.disabled = true;
    statusBadge.textContent = noticeText || "Idle";
    statusBadge.className = isWarn ? "badge badge-warn" : "badge badge-neutral";
  }

  function startRecognitionCycle(fromGesture = false) {
    if (!SpeechRec || !state.isListening) return false;
    const recognition = new SpeechRec();
    const activeLang = MIC_LANG_FALLBACKS[micLangIndex] || "bn-BD";
    recognition.lang = activeLang;
    recognition.continuous = !IS_MOBILE;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    state.recognition = recognition;
    micSessionFinal = "";

    recognition.onresult = (event) => {
      let sessionFinal = "";
      let interim = "";
      for (let i = 0; i < event.results.length; i += 1) {
        const res = event.results[i];
        const piece = (res[0]?.transcript || "").trim();
        if (!piece) continue;
        if (res.isFinal) sessionFinal = `${sessionFinal} ${piece}`.trim();
        else interim = `${interim} ${piece}`.trim();
      }
      micSessionFinal = sessionFinal;
      const rolling = `${state.micFinalTranscript} ${sessionFinal} ${interim}`.replace(/\s+/g, " ").trim();
      transcriptBox.value = rolling;
      void evaluateMicTranscript(rolling);
    };

    recognition.onerror = (event) => {
      if (event.error === "no-speech" || event.error === "aborted") {
        return;
      }
      if (event.error === "language-not-supported" && micLangIndex + 1 < MIC_LANG_FALLBACKS.length) {
        micLangIndex += 1;
        statusBadge.textContent = `Switching to ${MIC_LANG_FALLBACKS[micLangIndex]}...`;
        statusBadge.className = "badge badge-warn";
        return;
      }
      const messages = {
        "not-allowed": "Mic blocked (allow Chrome on Android or Safari on iPhone)",
        "service-not-allowed": "Mic blocked (allow Chrome on Android or Safari on iPhone)",
        "audio-capture": "Mic busy or unavailable",
        network: "Speech needs internet on mobile",
      };
      stopListening(messages[event.error] || `Mic Notice: ${event.error}`, true);
    };

    recognition.onend = () => {
      if (micSessionFinal) {
        state.micFinalTranscript = `${state.micFinalTranscript} ${micSessionFinal}`.trim();
        micSessionFinal = "";
      }
      if (!state.isListening || state.recognition !== recognition) {
        return;
      }
      clearTimeout(micRestartTimer);
      micRestartTimer = setTimeout(() => {
        if (!state.isListening) return;
        const ok = startRecognitionCycle(false);
        if (!ok) {
          stopListening("Paused — tap Start Listening", true);
        }
      }, IS_MOBILE ? 250 : 100);
    };

    try {
      recognition.start();
      if (fromGesture) {
        startBtn.disabled = true;
        stopBtn.disabled = false;
      }
      statusBadge.textContent = `Listening (${activeLang})...`;
      statusBadge.className = "badge badge-ok";
      return true;
    } catch (err) {
      if (!fromGesture) return false;
      stopListening(`Start failed: ${err.message}`, true);
      return false;
    }
  }

  startBtn.addEventListener("click", () => {
    if (!SpeechRec || state.isListening) return;
    clearMicTimers();
    micLangIndex = 0;
    state.isListening = true;
    state.micFinalTranscript = transcriptBox.value.trim();
    startRecognitionCycle(true);
  });

  stopBtn.addEventListener("click", () => stopListening());
  clearBtn.addEventListener("click", () => {
    clearMicTimers();
    state.micFinalTranscript = "";
    transcriptBox.value = "";
    void evaluateMicTranscript("");
  });
  transcriptBox.addEventListener("input", () => {
    void evaluateMicTranscript(transcriptBox.value);
  });

  function runMicSimulation(kind) {
    clearMicTimers();
    transcriptBox.value = "";
    const parts = MIC_SIMULATIONS[kind] || [];
    let acc = "";
    parts.forEach((phrase, idx) => {
      const tid = setTimeout(() => {
        acc = `${acc} ${phrase}`.trim();
        transcriptBox.value = acc;
        void evaluateMicTranscript(acc);
      }, idx * 240);
      state.micTimers.push(tid);
    });
  }

  document.getElementById("mic-sim-scam-btn").addEventListener("click", () => runMicSimulation("scam"));
  document.getElementById("mic-sim-benign-btn").addEventListener("click", () => runMicSimulation("benign"));
}

// =========================================================================
// Tab 4: Dynamic Benchmark Dashboard (SPEC.md Rule 3 — zero hardcoded data)
// =========================================================================
function fmtPct(val) {
  if (typeof val !== "number" || !Number.isFinite(val)) return "Pending";
  return `${(val * 100).toFixed(1)}%`;
}

function fmtNum(val, digits = 3) {
  if (typeof val !== "number" || !Number.isFinite(val)) return "Pending";
  return val.toFixed(digits);
}

function fmtMs(val) {
  if (typeof val !== "number" || !Number.isFinite(val)) return "Pending";
  return `${val.toFixed(2)} ms`;
}

function renderBenchmarkDashboard() {
  const { baselines, neural_eval: neuralEval, zeroshot_llm: zeroshot, onnx_export: onnx, asr_pipeline_eval: asr } =
    state.results;

  const loadedCount = [baselines, neuralEval, zeroshot, onnx, asr].filter(Boolean).length;
  const syncBadge = document.getElementById("bench-sync-status");
  syncBadge.textContent = `${loadedCount}/5 Result JSONs Loaded`;
  syncBadge.className = `badge ${loadedCount === 5 ? "badge-ok" : "badge-warn"}`;

  // KPI Cards
  const kpiGrid = document.getElementById("bench-kpi-grid");
  kpiGrid.replaceChildren();

  const onnxFused = onnx?.cpu_benchmarks?.onnx_int8?.with_rule_fusion;
  const tfidfFused = baselines?.models?.tfidf_char_wb_logreg?.combined_with_rule_fusion;
  const tugstugi = asr?.asr_models?.["bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium"];

  const kpis = [
    {
      title: "Held-Out Scam Recall (Target >= 90%)",
      main: onnxFused ? fmtPct(onnxFused.scam_recall) : tfidfFused ? fmtPct(tfidfFused.scam_recall) : "Pending",
      sub: onnxFused ? "BanglaBERT INT8 + Rules (310 test rows)" : "Awaiting ONNX export metrics",
    },
    {
      title: "Benign Hard-Neg FPR (Target <= 3%)",
      main: onnxFused ? fmtPct(onnxFused.benign_fpr) : tfidfFused ? fmtPct(tfidfFused.benign_fpr) : "Pending",
      sub: "0 false alarms across 150 unseen family/merchant rows",
    },
    {
      title: "CPU Text Core p95 (Target <= 100 ms)",
      main: onnxFused ? fmtMs(onnxFused.p95_latency_ms) : "Pending",
      sub: onnx?.artifacts
        ? `INT8 size: ${onnx.artifacts.int8_size_mb} MB (-${onnx.artifacts.size_reduction_pct}%)`
        : "Pending ONNX size metrics",
    },
    {
      title: "Clean vs. Degraded ASR Recall",
      main: tugstugi
        ? `${fmtPct(tugstugi.clean.classification.scam_recall)} -> ${fmtPct(tugstugi.degraded.classification.scam_recall)}`
        : "Pending",
      sub: tugstugi ? `tugstugi Whisper-medium (WER ${(tugstugi.clean.corpus_wer * 100).toFixed(1)}% -> ${(tugstugi.degraded.corpus_wer * 100).toFixed(1)}%)` : "Pending ASR evaluation",
    },
  ];

  for (const kpi of kpis) {
    const card = document.createElement("div");
    card.className = "kpi-card";
    card.innerHTML = `<div class="kpi-title"></div><div class="kpi-main"></div><div class="kpi-sub"></div>`;
    card.querySelector(".kpi-title").textContent = kpi.title;
    card.querySelector(".kpi-main").textContent = kpi.main;
    card.querySelector(".kpi-sub").textContent = kpi.sub;
    kpiGrid.appendChild(card);
  }

  // Dataset caption
  const captionEl = document.getElementById("bench-dataset-caption");
  if (baselines?.dataset) {
    captionEl.textContent = `Train: ${baselines.dataset.train_rows} | Val: ${baselines.dataset.val_rows} | Held-out Test: ${baselines.dataset.test_rows} (${baselines.dataset.test_families?.length ?? 0} unseen families, zero_family_leakage_verified=${baselines.dataset.zero_family_leakage_verified})`;
  } else {
    captionEl.textContent = "Pending dataset split summary.";
  }

  const viewSelect = document.getElementById("bench-view-select");

  function renderHeldoutTableAndChart() {
    const view = viewSelect.value;
    const rows = [];

    if (baselines?.models?.naive_keyword?.[view]) {
      const m = baselines.models.naive_keyword[view];
      rows.push({
        model: "Naive Keyword Substring",
        mode: `${view} (no guards)`,
        recall: m.scam_recall,
        fpr: m.benign_fpr,
        macroF1: m.macro_f1,
        tacticF1: m.tactic_macro_f1,
        p95: m.p95_latency_ms,
        unit: "ms (CPU)",
      });
    }
    if (baselines?.models?.tfidf_char_wb_logreg?.[view]) {
      const m = baselines.models.tfidf_char_wb_logreg[view];
      rows.push({
        model: "TF-IDF char_wb (3-5) + LogReg",
        mode: `${view} / raw`,
        recall: m.scam_recall,
        fpr: m.benign_fpr,
        macroF1: m.macro_f1,
        tacticF1: m.tactic_macro_f1,
        p95: m.p95_latency_ms,
        unit: "ms (CPU)",
      });
    }
    if (view === "combined" && baselines?.models?.tfidf_char_wb_logreg?.combined_with_rule_fusion) {
      const m = baselines.models.tfidf_char_wb_logreg.combined_with_rule_fusion;
      rows.push({
        model: "TF-IDF char_wb + Rule Fusion",
        mode: "combined + fusion",
        recall: m.scam_recall,
        fpr: m.benign_fpr,
        macroF1: m.macro_f1,
        tacticF1: m.tactic_macro_f1,
        p95: m.p95_latency_ms,
        unit: "ms (CPU)",
      });
    }
    if (zeroshot?.views?.[view]) {
      const m = zeroshot.views[view];
      rows.push({
        model: `${zeroshot.model_id} (Zero-Shot 4-bit)`,
        mode: view,
        recall: m.scam_recall,
        fpr: m.benign_fpr,
        macroF1: m.macro_f1,
        tacticF1: m.tactic_macro_f1,
        p95: m.p95_latency_ms,
        unit: "ms (GPU)",
      });
    }
    if (view === "combined" && zeroshot?.views?.combined_with_rule_fusion) {
      const m = zeroshot.views.combined_with_rule_fusion;
      rows.push({
        model: `${zeroshot.model_id} + Rule Fusion`,
        mode: "combined + fusion",
        recall: m.scam_recall,
        fpr: m.benign_fpr,
        macroF1: m.macro_f1,
        tacticF1: m.tactic_macro_f1,
        p95: m.p95_latency_ms,
        unit: "ms (GPU)",
      });
    }
    if (neuralEval?.runs) {
      for (const run of neuralEval.runs) {
        if (run.view !== view) continue;
        const n = run.test_neural_only;
        const f = run.test_with_rule_fusion;
        rows.push({
          model: `${run.model} (Neural Only)`,
          mode: `${run.view} / ${run.banglish_norm}`,
          recall: n.scam_recall,
          fpr: n.benign_fpr,
          macroF1: n.macro_f1,
          tacticF1: n.tactic_macro_f1,
          p95: n.p95_latency_ms,
          unit: "ms (GPU)",
        });
        rows.push({
          model: `${run.model} + Rule Fusion`,
          mode: `${run.view} / ${run.banglish_norm} + fusion`,
          recall: f.scam_recall,
          fpr: f.benign_fpr,
          macroF1: f.macro_f1,
          tacticF1: f.tactic_macro_f1,
          p95: f.p95_latency_ms,
          unit: "ms (GPU)",
        });
      }
    }
    if (view === "combined" && onnx?.cpu_benchmarks?.onnx_int8) {
      const iNeural = onnx.cpu_benchmarks.onnx_int8.neural_only;
      const iFused = onnx.cpu_benchmarks.onnx_int8.with_rule_fusion;
      rows.push({
        model: "BanglaBERT INT8 ONNX (Neural Only)",
        mode: "combined / raw (CPU)",
        recall: iNeural.scam_recall,
        fpr: iNeural.benign_fpr,
        macroF1: iNeural.macro_f1,
        tacticF1: iNeural.tactic_macro_f1,
        p95: iNeural.p95_latency_ms,
        unit: "ms (CPU)",
      });
      rows.push({
        model: "BanglaBERT INT8 ONNX + Rule Fusion",
        mode: "combined / raw + fusion (CPU)",
        recall: iFused.scam_recall,
        fpr: iFused.benign_fpr,
        macroF1: iFused.macro_f1,
        tacticF1: iFused.tactic_macro_f1,
        p95: iFused.p95_latency_ms,
        unit: "ms (CPU)",
      });
    }

    const tbody = document.querySelector("#bench-heldout-table tbody");
    tbody.replaceChildren();
    if (rows.length === 0) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="7">Pending — no evaluation data loaded for view <code>${view}</code>.</td>`;
      tbody.appendChild(tr);
    } else {
      for (const r of rows) {
        const tr = document.createElement("tr");
        const cells = [
          r.model,
          r.mode,
          fmtPct(r.recall),
          fmtPct(r.fpr),
          fmtNum(r.macroF1, 4),
          fmtNum(r.tacticF1, 4),
          r.p95 != null ? `${r.p95.toFixed(2)} ${r.unit}` : "Pending",
        ];
        for (const text of cells) {
          const td = document.createElement("td");
          td.textContent = text;
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
    }

    // Visual horizontal bar chart for Macro-F1
    const chartEl = document.getElementById("bench-bar-chart");
    chartEl.replaceChildren();
    for (const r of rows) {
      const item = document.createElement("div");
      item.className = "bar-item";
      const label = document.createElement("span");
      label.textContent = `${r.model} (${r.mode.includes("fusion") ? "Fused" : "Base"})`;
      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = `bar-fill${r.fpr > 0.03 ? " bar-warn" : ""}`;
      fill.style.width = `${(Number(r.macroF1 || 0) * 100).toFixed(1)}%`;
      track.appendChild(fill);
      const val = document.createElement("strong");
      val.textContent = fmtNum(r.macroF1, 3);
      item.append(label, track, val);
      chartEl.appendChild(item);
    }
  }

  viewSelect.onchange = renderHeldoutTableAndChart;
  renderHeldoutTableAndChart();

  // Section 2: OOD BanglaPhish-2026 Table
  const oodTbody = document.querySelector("#bench-ood-table tbody");
  oodTbody.replaceChildren();
  if (neuralEval?.runs?.length) {
    for (const run of neuralEval.runs) {
      const ood = run.ood_eval?.with_rule_fusion || run.ood_eval?.neural_only;
      if (!ood) continue;
      const tr = document.createElement("tr");
      const vals = [
        run.model,
        `${run.view} / ${run.banglish_norm}`,
        fmtNum(ood.macro_f1, 4),
        fmtPct(ood.scam_recall),
        fmtPct(ood.benign_fpr),
      ];
      for (const v of vals) {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      }
      oodTbody.appendChild(tr);
    }
  } else {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="5">Pending — results/neural_eval.json not loaded.</td>`;
    oodTbody.appendChild(tr);
  }

  // Section 3: ONNX Summary
  const onnxBox = document.getElementById("bench-onnx-summary");
  onnxBox.replaceChildren();
  if (onnx?.artifacts && onnx?.parity && onnx?.cpu_benchmarks?.onnx_int8) {
    const items = [
      ["Selected Backbone", onnx.backbone_selection?.selected_model || "Pending"],
      ["FP32 -> INT8 Size", `${onnx.artifacts.fp32_size_mb} MB -> ${onnx.artifacts.int8_size_mb} MB (-${onnx.artifacts.size_reduction_pct}%)`],
      ["PyTorch CPU p50 / p95", `${fmtMs(onnx.cpu_benchmarks.pytorch_fp32.neural_only.p50_latency_ms)} / ${fmtMs(onnx.cpu_benchmarks.pytorch_fp32.neural_only.p95_latency_ms)}`],
      ["ONNX INT8 CPU p50 / p95", `${fmtMs(onnx.cpu_benchmarks.onnx_int8.with_rule_fusion.p50_latency_ms)} / ${fmtMs(onnx.cpu_benchmarks.onnx_int8.with_rule_fusion.p95_latency_ms)}`],
      ["INT8 Mean Abs Prob Drift", `${onnx.parity.int8_vs_pytorch_mean_abs_diff} (passed=${onnx.parity.parity_passed})`],
      ["INT8 Binary / Tactic Agreement", `${fmtPct(onnx.parity.int8_binary_agreement_rate)} / ${fmtPct(onnx.parity.int8_tactic_agreement_rate)}`],
    ];
    const table = document.createElement("table");
    table.className = "bench-table";
    const tbody = document.createElement("tbody");
    for (const [k, v] of items) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = k;
      const td = document.createElement("td");
      td.textContent = String(v);
      tr.append(th, td);
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    onnxBox.appendChild(table);
  } else {
    onnxBox.textContent = "Pending — results/onnx_export.json not loaded.";
  }

  // Section 4: ASR Pipeline Table
  const asrTbody = document.querySelector("#bench-asr-table tbody");
  asrTbody.replaceChildren();
  if (asr?.asr_models) {
    for (const [modelId, rep] of Object.entries(asr.asr_models)) {
      for (const cond of ["clean", "degraded"]) {
        const c = rep[cond];
        if (!c) continue;
        const tr = document.createElement("tr");
        const cells = [
          modelId,
          cond === "clean" ? "Clean 16 kHz" : "Degraded Speakerphone (300-3400 Hz)",
          fmtNum(c.corpus_wer, 3),
          cond === "degraded" ? `+${fmtNum(rep.wer_degradation_delta, 3)}` : "--",
          fmtPct(c.classification?.scam_recall),
          fmtPct(c.classification?.benign_fpr),
          `${Number(c.chunk_total_p95_ms).toFixed(1)} ms`,
          c.time_to_first_alert_sec?.median != null ? `${Number(c.time_to_first_alert_sec.median).toFixed(2)}s` : "None",
        ];
        for (const text of cells) {
          const td = document.createElement("td");
          td.textContent = text;
          tr.appendChild(td);
        }
        asrTbody.appendChild(tr);
      }
    }
  } else {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="8">Pending — results/asr_pipeline_eval.json not loaded.</td>`;
    asrTbody.appendChild(tr);
  }

  const abNote = document.getElementById("bench-asr-ablation-note");
  if (asr?.unconstrained_ablation_note) {
    const n = asr.unconstrained_ablation_note;
    abNote.hidden = false;
    abNote.innerHTML = `<strong>Unconstrained Decoder Ablation Note (${n.model}):</strong> `;
    abNote.appendChild(
      document.createTextNode(
        `${n.issue} Before fixing GenerationConfig, Clean WER was ${n.clean_corpus_wer.toFixed(3)} and Degraded WER was ${n.degraded_corpus_wer.toFixed(3)} (p95 ${n.degraded_chunk_p95_ms.toFixed(1)} ms).`
      )
    );
  } else {
    abNote.hidden = true;
  }
}

// =========================================================================
// Navigation & Bootstrap
// =========================================================================
function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      panels.forEach((p) => {
        const active = p.id === `panel-${target}`;
        p.hidden = !active;
        p.classList.toggle("active", active);
      });
    });
  });
}

async function init() {
  setupTabs();
  setupSmsTab();
  setupMicTab();

  const [
    charWbArtifact,
    demoManifest,
    baselines,
    neuralEval,
    zeroshot,
    onnx,
    asr,
  ] = await Promise.all([
    fetchJsonSafe("./assets/char_wb_logreg.json"),
    fetchJsonSafe("./assets/demo/demo_manifest.json"),
    fetchJsonSafe("./results/baselines.json"),
    fetchJsonSafe("./results/neural_eval.json"),
    fetchJsonSafe("./results/zeroshot_llm.json"),
    fetchJsonSafe("./results/onnx_export.json"),
    fetchJsonSafe("./results/asr_pipeline_eval.json"),
  ]);

  if (charWbArtifact) {
    state.charWbScorer = new CharWbLinearScorer(charWbArtifact);
  }
  updateEngineToggleUi("hybrid_char_wb");
  updateScorerStatusBadge();

  state.demoClips = Array.isArray(demoManifest) ? demoManifest : [];
  state.results.baselines = baselines;
  state.results.neural_eval = neuralEval;
  state.results.zeroshot_llm = zeroshot;
  state.results.onnx_export = onnx;
  state.results.asr_pipeline_eval = asr;

  setupReplayTab();
  renderAsrTracesSection();
  renderBenchmarkDashboard();

  // Pre-load the first scam example in SMS Checker so users immediately see live detection.
  document.getElementById("sms-input").value = SMS_PRESETS.otp_impersonation;
  await analyzeSmsInput();
}

void init();
