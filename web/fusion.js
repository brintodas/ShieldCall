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

export const DEFAULT_HF_ONNX_BASE_URL =
  "https://huggingface.co/brintodas/shieldcall-banglabert-int8-onnx/resolve/main";
export const DEFAULT_HF_ONNX_MODEL_URL = `${DEFAULT_HF_ONNX_BASE_URL}/model_int8.onnx`;
export const DEFAULT_HF_TOKENIZER_JSON_URL = `${DEFAULT_HF_ONNX_BASE_URL}/tokenizer.json`;
export const DEFAULT_HF_VOCAB_TXT_URL = `${DEFAULT_HF_ONNX_BASE_URL}/vocab.txt`;

const ONNX_CACHE_DB_NAME = "shieldcall_onnx_cache_v1";
const ONNX_CACHE_STORE = "artifacts";
const EXPECTED_INT8_BYTES = 186312681;
const ORT_CDN_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

function isBertPunctuationChar(ch) {
  const cp = ch.codePointAt(0);
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /\p{P}/u.test(ch);
}

/**
 * Pure-JS BERT WordPiece tokenizer matching `brintodas/shieldcall-banglabert-int8-onnx`
 * (`BertNormalizer(clean_text=True, lowercase=False)` + `BertPreTokenizer` + WordPiece).
 */
export class BertWordPieceTokenizer {
  constructor(vocabMap, options = {}) {
    if (!(vocabMap instanceof Map) || vocabMap.size === 0) {
      throw new Error("BertWordPieceTokenizer requires a non-empty Map vocabulary.");
    }
    this.vocab = vocabMap;
    this.unkToken = options.unkToken || "[UNK]";
    this.clsToken = options.clsToken || "[CLS]";
    this.sepToken = options.sepToken || "[SEP]";
    this.padToken = options.padToken || "[PAD]";
    this.continuingPrefix = options.continuingPrefix || "##";
    this.maxInputCharsPerWord = Number(options.maxInputCharsPerWord || 100);
    this.lowercase = Boolean(options.lowercase ?? false);

    this.unkId = this.vocab.get(this.unkToken) ?? 1;
    this.clsId = this.vocab.get(this.clsToken) ?? 2;
    this.sepId = this.vocab.get(this.sepToken) ?? 3;
    this.padId = this.vocab.get(this.padToken) ?? 0;
  }

  static fromTokenizerJson(jsonObj) {
    const model = jsonObj?.model;
    if (!model || !model.vocab || typeof model.vocab !== "object") {
      throw new Error("Invalid tokenizer.json payload: missing model.vocab.");
    }
    const vocabMap = new Map();
    for (const [tok, idx] of Object.entries(model.vocab)) {
      vocabMap.set(tok, Number(idx));
    }
    return new BertWordPieceTokenizer(vocabMap, {
      unkToken: model.unk_token || "[UNK]",
      continuingPrefix: model.continuing_subword_prefix || "##",
      maxInputCharsPerWord: model.max_input_chars_per_word || 100,
      lowercase: Boolean(jsonObj?.normalizer?.lowercase ?? false),
    });
  }

  static fromVocabTxt(vocabText) {
    const lines = String(vocabText || "").split(/\r?\n/);
    const vocabMap = new Map();
    lines.forEach((line, idx) => {
      if (line.length > 0 && !vocabMap.has(line)) {
        vocabMap.set(line, idx);
      }
    });
    return new BertWordPieceTokenizer(vocabMap);
  }

  cleanAndPreTokenize(text) {
    // BanglaBERT checkpoints use NFC Bangla script; normalize("NFC") ensures nukta pairs match vocab.
    let normalized = String(text || "").normalize("NFC");
    if (this.lowercase) {
      normalized = normalized.toLowerCase();
    }
    normalized = normalized
      .replace(/[\u0000\uFFFD\p{Cc}]/gu, "")
      .replace(/[\t\n\r\p{Zs}]+/gu, " ")
      .trim();
    if (!normalized) {
      return [];
    }

    const preTokens = [];
    for (const wsWord of normalized.split(" ")) {
      if (!wsWord) continue;
      let buf = "";
      for (const ch of wsWord) {
        if (isBertPunctuationChar(ch)) {
          if (buf) {
            preTokens.push(buf);
            buf = "";
          }
          preTokens.push(ch);
        } else {
          buf += ch;
        }
      }
      if (buf) {
        preTokens.push(buf);
      }
    }
    return preTokens;
  }

  tokenizeWord(word) {
    const chars = Array.from(word);
    if (chars.length > this.maxInputCharsPerWord) {
      return [this.unkId];
    }
    const subIds = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let foundId = null;
      while (start < end) {
        let substr = chars.slice(start, end).join("");
        if (start > 0) {
          substr = `${this.continuingPrefix}${substr}`;
        }
        const tokId = this.vocab.get(substr);
        if (tokId !== undefined) {
          foundId = tokId;
          break;
        }
        end -= 1;
      }
      if (foundId === null) {
        return [this.unkId];
      }
      subIds.push(foundId);
      start = end;
    }
    return subIds;
  }

  encode(text, maxLength = 128) {
    const preTokens = this.cleanAndPreTokenize(text);
    const maxBodyTokens = Math.max(0, maxLength - 2);
    const bodyIds = [];

    for (const tok of preTokens) {
      const pieceIds = this.tokenizeWord(tok);
      for (const pid of pieceIds) {
        if (bodyIds.length >= maxBodyTokens) break;
        bodyIds.push(pid);
      }
      if (bodyIds.length >= maxBodyTokens) break;
    }

    const inputIds = [this.clsId, ...bodyIds, this.sepId];
    const attentionMask = new Array(inputIds.length).fill(1);
    return {
      inputIds,
      attentionMask,
      tokenCount: inputIds.length,
    };
  }
}

function openOnnxCacheDb() {
  if (typeof indexedDB === "undefined") {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(ONNX_CACHE_DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(ONNX_CACHE_STORE)) {
          db.createObjectStore(ONNX_CACHE_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbGet(key) {
  const db = await openOnnxCacheDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(ONNX_CACHE_STORE, "readonly");
      const req = tx.objectStore(ONNX_CACHE_STORE).get(key);
      req.onsuccess = () => {
        db.close();
        resolve(req.result ?? null);
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      db.close();
      resolve(null);
    }
  });
}

async function idbPut(key, value) {
  const db = await openOnnxCacheDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(ONNX_CACHE_STORE, "readwrite");
      const req = tx.objectStore(ONNX_CACHE_STORE).put(value, key);
      req.onsuccess = () => {
        db.close();
        resolve(true);
      };
      req.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}

async function fetchBytesWithProgress(url, onProgress = null, fallbackTotalBytes = EXPECTED_INT8_BYTES) {
  const cacheKey = `bytes:${url}`;
  const cached = await idbGet(cacheKey);
  if (cached instanceof Uint8Array && cached.byteLength > 0) {
    if (onProgress) {
      onProgress({
        stage: "cache_hit",
        loaded: cached.byteLength,
        total: cached.byteLength,
        pct: 100,
        cached: true,
      });
    }
    return { bytes: cached, cached: true };
  }
  if (cached instanceof ArrayBuffer && cached.byteLength > 0) {
    const view = new Uint8Array(cached);
    if (onProgress) {
      onProgress({
        stage: "cache_hit",
        loaded: view.byteLength,
        total: view.byteLength,
        pct: 100,
        cached: true,
      });
    }
    return { bytes: view, cached: true };
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ONNX artifact (${response.status}): ${url}`);
  }

  const contentLength = Number(response.headers.get("content-length") || fallbackTotalBytes || 0);
  if (!response.body || typeof response.body.getReader !== "function") {
    const buf = new Uint8Array(await response.arrayBuffer());
    if (onProgress) {
      onProgress({
        stage: "downloading",
        loaded: buf.byteLength,
        total: buf.byteLength,
        pct: 100,
        cached: false,
      });
    }
    await idbPut(cacheKey, buf);
    return { bytes: buf, cached: false };
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) {
      const total = contentLength > 0 ? Math.max(contentLength, loaded) : loaded;
      const pct = total > 0 ? Math.min(99.5, (loaded / total) * 100) : 0;
      onProgress({
        stage: "downloading",
        loaded,
        total,
        pct,
        cached: false,
      });
    }
  }

  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if (onProgress) {
    onProgress({
      stage: "caching",
      loaded: combined.byteLength,
      total: combined.byteLength,
      pct: 100,
      cached: false,
    });
  }
  await idbPut(cacheKey, combined);
  return { bytes: combined, cached: false };
}

async function loadHostedTokenizer(baseUrl) {
  const cleanBase = String(baseUrl || DEFAULT_HF_ONNX_BASE_URL).replace(/\/+$/, "");
  const jsonUrl = `${cleanBase}/tokenizer.json`;
  const cacheKeyJson = `text:${jsonUrl}`;
  const cachedJsonText = await idbGet(cacheKeyJson);
  if (typeof cachedJsonText === "string" && cachedJsonText.length > 0) {
    return BertWordPieceTokenizer.fromTokenizerJson(JSON.parse(cachedJsonText));
  }

  const respJson = await fetch(jsonUrl);
  if (respJson.ok) {
    const jsonText = await respJson.text();
    await idbPut(cacheKeyJson, jsonText);
    return BertWordPieceTokenizer.fromTokenizerJson(JSON.parse(jsonText));
  }

  // Fallback to vocab.txt if a mirror omits tokenizer.json.
  const vocabUrl = `${cleanBase}/vocab.txt`;
  const cacheKeyVocab = `text:${vocabUrl}`;
  const cachedVocabText = await idbGet(cacheKeyVocab);
  if (typeof cachedVocabText === "string" && cachedVocabText.length > 0) {
    return BertWordPieceTokenizer.fromVocabTxt(cachedVocabText);
  }
  const respVocab = await fetch(vocabUrl);
  if (!respVocab.ok) {
    throw new Error(`Failed to fetch tokenizer.json or vocab.txt from ${cleanBase}`);
  }
  const vocabText = await respVocab.text();
  await idbPut(cacheKeyVocab, vocabText);
  return BertWordPieceTokenizer.fromVocabTxt(vocabText);
}

/**
 * Client-side INT8 ONNX Runtime Web + Pure-JS BanglaBERT WordPiece classifier
 * backed by Hugging Face Hub + IndexedDB browser caching.
 */
export class OnnxBrowserClassifier {
  constructor() {
    this.session = null;
    this.tokenizer = null;
    this.ort = null;
    this.sourceLabel = null;
    this.loadedModelUrl = null;
    this.cachedFromIdb = false;
    this._loadPromise = null;
  }

  get isReady() {
    return Boolean(this.session && this.tokenizer && this.ort);
  }

  async load({
    modelBytes = null,
    modelUrl = DEFAULT_HF_ONNX_MODEL_URL,
    tokenizerBaseUrl = null,
    onProgress = null,
  } = {}) {
    if (!modelBytes && this.isReady && this.loadedModelUrl === modelUrl) {
      return this.sourceLabel;
    }
    if (this._loadPromise) {
      return this._loadPromise;
    }

    const runLoad = async () => {
      if (onProgress) {
        onProgress({ stage: "init", loaded: 0, total: EXPECTED_INT8_BYTES, pct: 0, cached: false });
      }

      const ortMod = await import(`${ORT_CDN_BASE}ort.min.mjs`);
      const ort = ortMod.default || ortMod;
      // Point WASM assets cleanly to CDN and keep single-threaded WASM (no COOP/SharedArrayBuffer required).
      if (ort.env?.wasm) {
        ort.env.wasm.wasmPaths = ORT_CDN_BASE;
        ort.env.wasm.numThreads = 1;
      }
      this.ort = ort;

      const resolvedTokBase =
        tokenizerBaseUrl ||
        (modelUrl && modelUrl.includes("/")
          ? modelUrl.slice(0, modelUrl.lastIndexOf("/"))
          : DEFAULT_HF_ONNX_BASE_URL);

      this.tokenizer = await loadHostedTokenizer(resolvedTokBase);

      let bytesToLoad = modelBytes;
      let cachedHit = false;
      if (!bytesToLoad) {
        const fetched = await fetchBytesWithProgress(
          modelUrl || DEFAULT_HF_ONNX_MODEL_URL,
          onProgress,
          EXPECTED_INT8_BYTES
        );
        bytesToLoad = fetched.bytes;
        cachedHit = fetched.cached;
      }

      if (onProgress) {
        onProgress({
          stage: "compiling",
          loaded: bytesToLoad.byteLength,
          total: bytesToLoad.byteLength,
          pct: 100,
          cached: cachedHit,
        });
      }

      this.session = await ort.InferenceSession.create(bytesToLoad, {
        executionProviders: ["wasm"],
      });

      // Warm up WASM execution once so displayed single-message latency reflects real steady state.
      await this._runInferenceRaw("বিকাশ অফিস থেকে বলছি, আপনার ওটিপি বলেন।");

      this.cachedFromIdb = cachedHit;
      this.loadedModelUrl = modelBytes ? null : (modelUrl || DEFAULT_HF_ONNX_MODEL_URL);
      this.sourceLabel = modelBytes
        ? "Local model_int8.onnx (WASM)"
        : cachedHit
          ? "BanglaBERT INT8 ONNX (IndexedDB Cache · WASM)"
          : "BanglaBERT INT8 ONNX (Hugging Face Hub · Cached in IndexedDB)";
      return this.sourceLabel;
    };

    this._loadPromise = runLoad();
    try {
      return await this._loadPromise;
    } finally {
      this._loadPromise = null;
    }
  }

  async _runInferenceRaw(text) {
    const encoded = this.tokenizer.encode(String(text || ""), 128);
    const seqLen = encoded.inputIds.length;
    const inputIds = new BigInt64Array(encoded.inputIds.map((v) => BigInt(v)));
    const attentionMask = new BigInt64Array(encoded.attentionMask.map((v) => BigInt(v)));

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

  async predictProbs(text) {
    if (!this.isReady) {
      throw new Error("ONNX Runtime Web session is not loaded.");
    }
    const t0 = performance.now();
    const tacticProbs = await this._runInferenceRaw(text);
    return {
      tacticProbs,
      inferenceMs: performance.now() - t0,
    };
  }
}
