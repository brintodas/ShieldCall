import { evaluateRules } from "./rules.js";
import { CharWbLinearScorer, fuseDecision } from "./fusion.js";

const $ = (id) => document.getElementById(id);

const COPY = {
  idle: {
    eyebrow: "Ready when you are",
    word: "Listening for scams",
    sub: "Put the call on speaker, press the button and speak or play the call in Bangla.",
  },
  listening: {
    eyebrow: "Listening",
    word: "Say something",
    sub: "Speak in Bangla. The verdict updates as words come in.",
  },
  safe: {
    eyebrow: "Looks fine",
    word: "Sounds normal",
    sub: "Nothing suspicious so far. Keep listening if the call is still going.",
  },
  warn: {
    eyebrow: "Be careful",
    word: "Something is off",
    sub: "Parts of this call match known scam patterns. Don't share anything yet.",
  },
  danger: {
    eyebrow: "Warning",
    word: "Likely a scam",
    sub: "This matches a known mobile banking scam. Hang up.",
  },
};

const REASONS = {
  support_impersonation: "The caller claims to be from bKash, Nagad or customer care.",
  otp_pin_extraction: "They are asking for an OTP, PIN or verification code.",
  fake_urgency: "They are pressuring you with a threat or a deadline.",
  wrong_number_refund: "They say money was sent to you by mistake and ask for it back.",
};

const HELPLINE_REASON =
  "They gave a personal mobile number. Real support only uses 16247, 16167, 16216 or 16268.";

const ADVICE = {
  warn: "Check your balance in the official app before doing anything the caller asks.",
  danger: "Hang up. Never read out an OTP or PIN, and never send money to someone who called you.",
};

const SAMPLES = {
  scam: "হ্যালো ভাই, বিকাশ কাস্টমার কেয়ার থেকে বলছি। আপনার একাউন্ট সাসপেন্ড হয়ে যাবে। এখনই আপনার ৪ ডিজিটের ওটিপি কোডটা বলুন।",
  safe: "আম্মু, বাজারের জন্য বিকাশে পাঁচশো টাকা পাঠিয়েছি। সন্ধ্যায় বাসায় ফিরে বাকি হিসাব করব।",
};

const state = {
  scorer: null,
  recognition: null,
  listening: false,
  finalText: "",
  interimText: "",
  sampleTimer: null,
  lastKey: "",
  renderToken: 0,
};

/* ---------- helpers ---------- */

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function flexibleSpan(span) {
  const pairs = { 0: "[0০]", 1: "[1১]", 2: "[2২]", 3: "[3৩]", 4: "[4৪]", 5: "[5৫]", 6: "[6৬]", 7: "[7৭]", 8: "[8৮]", 9: "[9৯]" };
  let out = "";
  for (const ch of span) {
    if (pairs[ch]) out += pairs[ch];
    else if (/\s/.test(ch)) out += "\\s+";
    else out += escapeRegExp(ch);
  }
  return out;
}

function renderTranscript(finalText, interimText, spans) {
  const el = $("transcript");
  el.replaceChildren();
  const full = `${finalText} ${interimText}`.trim();
  if (!full) {
    el.className = "transcript empty";
    el.textContent = "Words will appear here as they are spoken.";
    return;
  }
  el.className = "transcript";

  const unique = [...new Set((spans || []).filter((s) => s && s.trim()))].sort((a, b) => b.length - a.length);
  const finalPart = finalText.trim();
  const interimPart = interimText.trim();

  const appendMarked = (text, parent) => {
    if (!unique.length) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    const re = new RegExp(unique.map(flexibleSpan).join("|"), "g");
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m[0].length === 0) { re.lastIndex += 1; continue; }
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const mark = document.createElement("mark");
      mark.textContent = m[0];
      parent.appendChild(mark);
      last = m.index + m[0].length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  };

  appendMarked(finalPart, el);
  if (interimPart) {
    const span = document.createElement("span");
    span.className = "interim";
    span.appendChild(document.createTextNode(finalPart ? ` ${interimPart}` : interimPart));
    el.appendChild(span);
  }
}

function setVerdict(key) {
  if (state.lastKey === key) return;
  state.lastKey = key;
  const copy = COPY[key];
  const stateAttr = ["safe", "warn", "danger"].includes(key) ? key : "idle";
  document.body.dataset.state = stateAttr;

  for (const [id, text] of [["eyebrow", copy.eyebrow], ["verdict-word", copy.word], ["verdict-sub", copy.sub]]) {
    const node = $(id);
    node.textContent = text;
    node.classList.remove("swap");
    void node.offsetWidth; // restart the entrance animation
    node.classList.add("swap");
  }
}

function setMeter(score) {
  const pct = Math.max(0, Math.min(100, score * 100));
  $("meter-fill").style.width = `${pct}%`;
  $("meter").setAttribute("aria-valuenow", String(Math.round(pct)));
}

function renderReasons(decision) {
  const wrap = $("reasons-wrap");
  const list = $("reasons");
  const level = decision.alert_level;
  if (level === "Green") {
    wrap.hidden = true;
    list.replaceChildren();
    $("advice").textContent = "";
    return;
  }

  const items = [];
  for (const t of decision.active_tactics) items.push(REASONS[t]);
  if (decision.rule_result.non_official_helpline) items.push(HELPLINE_REASON);

  const signature = items.join("|") + level;
  if (list.dataset.sig !== signature) {
    list.dataset.sig = signature;
    list.replaceChildren();
    items.forEach((text, i) => {
      const li = document.createElement("li");
      li.textContent = text;
      li.style.animationDelay = `${i * 90}ms`;
      list.appendChild(li);
    });
  }
  $("advice").textContent = level === "Red" ? ADVICE.danger : ADVICE.warn;
  wrap.hidden = false;
}

/* ---------- analysis ---------- */

function analyze(text) {
  const clean = text.trim();
  if (!clean) return null;
  let probs = { support_impersonation: 0, otp_pin_extraction: 0, fake_urgency: 0, wrong_number_refund: 0 };
  let score = 0;
  if (state.scorer) {
    const s = state.scorer.predict(clean);
    probs = s.tacticProbs;
    score = s.scamScore;
  }
  const rules = evaluateRules(clean);
  return fuseDecision(probs, { text: clean, ruleResult: rules, binaryScamProb: score });
}

function refresh() {
  const full = `${state.finalText} ${state.interimText}`.trim();
  $("clear-btn").hidden = !full;

  const decision = analyze(full);
  if (!decision) {
    renderTranscript("", "", []);
    setMeter(0);
    renderReasons({ alert_level: "Green" });
    setVerdict(state.listening ? "listening" : "idle");
    return;
  }

  renderTranscript(state.finalText, state.interimText, decision.rule_result.matched_spans);
  setMeter(decision.neural_score);
  renderReasons(decision);
  setVerdict({ Green: "safe", Yellow: "warn", Red: "danger" }[decision.alert_level]);
}

/* ---------- microphone ---------- */

function stopSample() {
  clearInterval(state.sampleTimer);
  state.sampleTimer = null;
}

function setListeningUi(on) {
  state.listening = on;
  const btn = $("mic-btn");
  btn.setAttribute("aria-pressed", String(on));
  btn.setAttribute("aria-label", on ? "Stop listening" : "Start listening");
  $("mic-label").textContent = on ? "Listening… tap to stop" : "Tap to listen";
}

function startListening() {
  const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Rec) return;
  stopSample();
  state.finalText = "";
  state.interimText = "";
  state.lastKey = "";

  const rec = new Rec();
  rec.lang = "bn-BD";
  rec.continuous = true;
  rec.interimResults = true;
  state.recognition = rec;

  rec.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const r = event.results[i];
      if (r.isFinal) state.finalText = `${state.finalText} ${r[0].transcript}`.trim();
      else interim += ` ${r[0].transcript}`;
    }
    state.interimText = interim.trim();
    refresh();
  };

  rec.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      $("mic-label").textContent = "Microphone blocked. Allow access and try again.";
      setListeningUi(false);
      state.recognition = null;
    }
  };

  // Chrome stops after a pause in speech; keep going until the user stops.
  rec.onend = () => {
    if (state.listening && state.recognition === rec) {
      try { rec.start(); } catch { /* already restarting */ }
    }
  };

  try {
    rec.start();
    setListeningUi(true);
    refresh();
  } catch {
    $("mic-label").textContent = "Could not start the microphone.";
  }
}

function stopListening() {
  const rec = state.recognition;
  state.recognition = null;
  setListeningUi(false);
  if (rec) { try { rec.stop(); } catch { /* ignore */ } }
  state.interimText = "";
  refresh();
}

function playSample(kind) {
  if (state.listening) stopListening();
  stopSample();
  state.finalText = "";
  state.interimText = "";
  state.lastKey = "";
  const words = SAMPLES[kind].split(/\s+/);
  let i = 0;
  setVerdict("listening");
  $("mic-label").textContent = "Playing example…";
  state.sampleTimer = setInterval(() => {
    i += 1;
    state.finalText = words.slice(0, i).join(" ");
    refresh();
    if (i >= words.length) {
      stopSample();
      $("mic-label").textContent = "Tap to listen";
    }
  }, 170);
}

/* ---------- init ---------- */

async function init() {
  const mic = $("mic-btn");
  const supported = Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
  if (!supported) {
    mic.disabled = true;
    $("mic-label").textContent = "Not available in this browser";
    $("unsupported").hidden = false;
  }

  mic.addEventListener("click", () => (state.listening ? stopListening() : startListening()));
  $("clear-btn").addEventListener("click", () => {
    stopSample();
    state.finalText = "";
    state.interimText = "";
    state.lastKey = "";
    refresh();
  });
  $("sample-scam").addEventListener("click", () => playSample("scam"));
  $("sample-safe").addEventListener("click", () => playSample("safe"));

  try {
    const resp = await fetch("./assets/char_wb_logreg.json");
    if (resp.ok) state.scorer = new CharWbLinearScorer(await resp.json());
  } catch {
    /* rules still work without the scorer */
  }
  refresh();
}

void init();
