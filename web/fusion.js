/**
 * Hybrid rule + multi-label classifier decision fusion and client-side scorers
 * for ShieldCall BD (ES module).
 *
 * `fuseDecision`, `normalizeTacticProbs`, and `computeNeuralScore` match
 * `src/fusion.py` 1-to-1 per SPEC.md Section 3.
 */

import { evaluateRules } from "./rules.js";

export const ALLOWED_TACTICS = Object.freeze([
  "support_impersonation",
  "otp_pin_extraction",
  "fake_urgency",
  "wrong_number_refund",
]);

export const RULE_PLUS_NEURAL_RED_THRESHOLD = 0.45;
export const NEURAL_ONLY_RED_THRESHOLD = 0.80;
export const NEURAL_ONLY_YELLOW_THRESHOLD = 0.50;

function validateProbability(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0.0 || value > 1.0) {
    throw new Error(`Probability '${name}' must be a finite number in [0.0, 1.0], got ${String(value)}.`);
  }
  return value;
}

export function normalizeTacticProbs(tacticProbs) {
  if (!tacticProbs || typeof tacticProbs !== "object" || Array.isArray(tacticProbs)) {
    throw new Error("tacticProbs must be a plain object mapping tactic names to probabilities.");
  }
  const allowedSet = new Set(ALLOWED_TACTICS);
  const unknownKeys = Object.keys(tacticProbs).filter((k) => !allowedSet.has(k));
  if (unknownKeys.length > 0) {
    throw new Error(`Unknown tactic key(s): ${unknownKeys.join(", ")}.`);
  }

  const normalized = {};
  for (const tactic of ALLOWED_TACTICS) {
    const rawVal = Object.prototype.hasOwnProperty.call(tacticProbs, tactic)
      ? tacticProbs[tactic]
      : 0.0;
    normalized[tactic] = validateProbability(rawVal, tactic);
  }
  return normalized;
}

export function computeNeuralScore(tacticProbs, binaryScamProb = null) {
  const normalized = normalizeTacticProbs(tacticProbs);
  if (binaryScamProb !== null && binaryScamProb !== undefined) {
    return validateProbability(binaryScamProb, "binary_scam_prob");
  }
  return Math.max(0.0, ...Object.values(normalized));
}

export function fuseDecision(
  tacticProbs,
  { text = "", textBn = "", textBanglish = "", ruleResult = null, binaryScamProb = null } = {}
) {
  const normalizedProbs = normalizeTacticProbs(tacticProbs);
  const neuralScore = computeNeuralScore(normalizedProbs, binaryScamProb);
  const resolvedRules =
    ruleResult !== null && ruleResult !== undefined
      ? ruleResult
      : evaluateRules(text, { textBn, textBanglish });

  let alertLevel;
  let escalationReason;
  let tacticThreshold;

  if (resolvedRules.triggered) {
    if (neuralScore >= RULE_PLUS_NEURAL_RED_THRESHOLD) {
      alertLevel = "Red";
      escalationReason = "rule_plus_neural_red";
    } else {
      alertLevel = "Yellow";
      escalationReason = "rule_only_yellow";
    }
    tacticThreshold = RULE_PLUS_NEURAL_RED_THRESHOLD;
  } else {
    if (neuralScore >= NEURAL_ONLY_RED_THRESHOLD) {
      alertLevel = "Red";
      escalationReason = "neural_only_red";
    } else if (neuralScore >= NEURAL_ONLY_YELLOW_THRESHOLD) {
      alertLevel = "Yellow";
      escalationReason = "neural_only_yellow";
    } else {
      alertLevel = "Green";
      escalationReason = "benign_green";
    }
    tacticThreshold = NEURAL_ONLY_YELLOW_THRESHOLD;
  }

  const inferredSet = new Set(resolvedRules.inferred_tactics || []);
  const activeTactics = ALLOWED_TACTICS.filter(
    (tactic) => normalizedProbs[tactic] >= tacticThreshold || inferredSet.has(tactic)
  );

  return {
    alert_level: alertLevel,
    is_scam_alert: alertLevel === "Yellow" || alertLevel === "Red",
    neural_score: neuralScore,
    tactic_probs: normalizedProbs,
    active_tactics: activeTactics,
    rule_result: resolvedRules,
    escalation_reason: escalationReason,
  };
}

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1.0 + ez);
}

/**
 * Exact JavaScript runtime for the exported `char_wb` (3-5) TF-IDF + LogisticRegression
 * model (`web/assets/char_wb_logreg.json`) trained strictly on train.jsonl.
 */
export class CharWbLinearScorer {
  constructor(artifact) {
    if (!artifact || !Array.isArray(artifact.vocab) || !Array.isArray(artifact.idf)) {
      throw new Error("Invalid char_wb_logreg.json artifact.");
    }
    this.ngramMin = Number(artifact.ngram_range?.[0] ?? 3);
    this.ngramMax = Number(artifact.ngram_range?.[1] ?? 5);
    this.sublinearTf = artifact.sublinear_tf !== false;
    this.idf = artifact.idf;
    this.binary = artifact.binary;
    this.tacticHeads = artifact.tactic_heads;
    this.trainRows = artifact.train_rows ?? null;
    this.vocabIndex = new Map();
    for (let i = 0; i < artifact.vocab.length; i += 1) {
      this.vocabIndex.set(artifact.vocab[i], i);
    }
  }

  extractVector(text) {
    const lowered = String(text || "").toLowerCase();
    const words = lowered.trim().split(/\s+/).filter(Boolean);
    const counts = new Map();

    // Matches sklearn.feature_extraction.text.TfidfVectorizer._char_wb_ngrams exactly.
    for (const rawWord of words) {
      const w = ` ${rawWord} `;
      const wLen = w.length;
      for (let n = this.ngramMin; n <= this.ngramMax; n += 1) {
        let offset = 0;
        const firstGram = w.slice(0, n);
        const firstIdx = this.vocabIndex.get(firstGram);
        if (firstIdx !== undefined) {
          counts.set(firstIdx, (counts.get(firstIdx) || 0) + 1);
        }
        while (offset + n < wLen) {
          offset += 1;
          const gram = w.slice(offset, offset + n);
          const idx = this.vocabIndex.get(gram);
          if (idx !== undefined) {
            counts.set(idx, (counts.get(idx) || 0) + 1);
          }
        }
        if (offset === 0) {
          break;
        }
      }
    }

    let normSq = 0.0;
    const weighted = new Map();
    for (const [idx, count] of counts.entries()) {
      const tf = this.sublinearTf ? 1.0 + Math.log(count) : count;
      const val = tf * this.idf[idx];
      weighted.set(idx, val);
      normSq += val * val;
    }

    if (normSq > 0.0) {
      const invNorm = 1.0 / Math.sqrt(normSq);
      for (const [idx, val] of weighted.entries()) {
        weighted.set(idx, val * invNorm);
      }
    }
    return weighted;
  }

  scoreLinearHead(vec, head) {
    let z = Number(head.intercept || 0.0);
    const coef = head.coef;
    for (const [idx, val] of vec.entries()) {
      z += val * coef[idx];
    }
    return sigmoid(z);
  }

  predict(text) {
    const vec = this.extractVector(text);
    const binaryProb = this.scoreLinearHead(vec, this.binary);
    const tacticProbs = {};
    for (const tactic of ALLOWED_TACTICS) {
      tacticProbs[tactic] = this.scoreLinearHead(vec, this.tacticHeads[tactic]);
    }
    const maxTactic = Math.max(0.0, ...Object.values(tacticProbs));
    const scamScore = Math.max(binaryProb, maxTactic);
    return {
      binaryScamProb: binaryProb,
      scamScore,
      tacticProbs,
    };
  }
}

/**
 * Optional client-side INT8 ONNX Runtime Web + Transformers.js WordPiece hook.
 * Lazy-loaded only if the user explicitly loads a local `model_int8.onnx` file
 * or provides a Hugging Face / browser-cached ONNX + tokenizer URL.
 */
export class OnnxBrowserClassifier {
  constructor() {
    this.session = null;
    this.tokenizer = null;
    this.ort = null;
    this.sourceLabel = null;
  }

  get isReady() {
    return Boolean(this.session && this.tokenizer && this.ort);
  }

  async load({ modelBytes = null, modelUrl = null, tokenizerRepo = "csebuetnlp/banglabert" } = {}) {
    const [ortMod, transformersMod] = await Promise.all([
      import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs"),
      import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0"),
    ]);
    const ort = ortMod.default || ortMod;
    this.ort = ort;
    this.tokenizer = await transformersMod.AutoTokenizer.from_pretrained(tokenizerRepo);

    if (modelBytes) {
      this.session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
      });
      this.sourceLabel = "Local ONNX File (WASM)";
    } else if (modelUrl) {
      const response = await fetch(modelUrl);
      if (!response.ok) {
        throw new Error(`Failed to fetch ONNX model (${response.status}): ${modelUrl}`);
      }
      const buffer = await response.arrayBuffer();
      this.session = await ort.InferenceSession.create(buffer, {
        executionProviders: ["wasm"],
      });
      this.sourceLabel = `Remote Cached ONNX (${modelUrl})`;
    } else {
      throw new Error("Provide either a local model_int8.onnx file or an ONNX model URL.");
    }
    return this.sourceLabel;
  }

  async predictProbs(text) {
    if (!this.isReady) {
      throw new Error("ONNX Runtime Web session is not loaded.");
    }
    const encoded = await this.tokenizer(String(text || ""), {
      padding: true,
      truncation: true,
      max_length: 128,
      return_tensor: false,
    });

    const inputIdsRaw = Array.isArray(encoded.input_ids)
      ? encoded.input_ids
      : Array.from(encoded.input_ids.data);
    const attnMaskRaw = Array.isArray(encoded.attention_mask)
      ? encoded.attention_mask
      : Array.from(encoded.attention_mask.data);

    const seqLen = inputIdsRaw.length;
    const inputIds = new BigInt64Array(inputIdsRaw.map((v) => BigInt(v)));
    const attentionMask = new BigInt64Array(attnMaskRaw.map((v) => BigInt(v)));

    const feeds = {
      input_ids: new this.ort.Tensor("int64", inputIds, [1, seqLen]),
      attention_mask: new this.ort.Tensor("int64", attentionMask, [1, seqLen]),
    };
    const outputs = await this.session.run(feeds);
    const logitsTensor = outputs.logits || Object.values(outputs)[0];
    const logits = Array.from(logitsTensor.data);

    const tacticProbs = {};
    for (let i = 0; i < ALLOWED_TACTICS.length; i += 1) {
      tacticProbs[ALLOWED_TACTICS[i]] = sigmoid(Number(logits[i] ?? 0.0));
    }
    return tacticProbs;
  }
}
