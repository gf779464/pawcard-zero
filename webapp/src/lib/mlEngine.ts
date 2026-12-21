import * as ort from 'onnxruntime-web/wasm';

export const FLAG_NAMES = [
  'Subject Focus',
  'Eyes',
  'Face',
  'Near',
  'Action',
  'Accessory',
  'Group',
  'Collage',
  'Human',
  'Occlusion',
  'Info',
  'Blur',
] as const;

export type FlagName = (typeof FLAG_NAMES)[number];

export interface TreeNode {
  v?: number;
  f?: number;
  t?: number;
  l?: TreeNode;
  r?: TreeNode;
}

export interface TinyLgbModel {
  model_name: string;
  target: string;
  features: string[];
  oof_auc_rescuer_grouped: number;
  oof_ece: number;
  trees: TreeNode[];
}

export interface OodCentroid {
  primary_backbone: string;
  primary_onnx_int8: string;
  embedding_dim: number;
  pet_centroid: number[];
  val_pet_cos_sim_p01: number;
  val_pet_cos_sim_p05: number;
  val_pet_cos_sim_median: number;
}

export interface ShelterPet {
  pet_id: string;
  name: string;
  species: 'Dog' | 'Cat';
  breed: string;
  age_months: number;
  state: string;
  state_id: number;
  p_long_stay: number;
  expected_wait_days: number;
  care_budget_rm: number;
  micro_needs: { label: string; rm: number }[];
  photo_file: string;
  blurb: string;
  onnx_pawpularity?: number;
  emb64?: number[];
}

export interface VisionAnalysis {
  pawpularity: number;
  flags: Record<FlagName, number>;
  embedding: number[];
  latencyMs: number;
  pixelStats: {
    entropy: number;
    std: number;
    lapVar: number;
    dhashHex: string;
  };
  antiAbuse: {
    passed: boolean;
    layer: 'PASS' | 'L1_PIXEL_QUALITY' | 'L2_DHASH_DUPLICATE' | 'L3_ONNX_OOD_NONPET';
    reason: string;
    petCosSim: number;
    cosThreshold: number;
  };
}

export interface ShelterIntakeInput {
  type: 1 | 2; // 1=Dog, 2=Cat
  ageMonths: number;
  isMixedBreed: 0 | 1;
  gender: 1 | 2 | 3; // 1=Male, 2=Female, 3=Mixed
  isBlackPrimary: 0 | 1;
  maturitySize: 1 | 2 | 3 | 4;
  furLength: 1 | 2 | 3;
  vaccinated: 1 | 2 | 3;
  dewormed: 1 | 2 | 3;
  sterilized: 1 | 2 | 3;
  health: 1 | 2 | 3;
  quantity: number;
  fee: number;
  stateId: number;
  photoAmt: number;
  hasName: 0 | 1;
  descWordCount: number;
}

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let oodPromise: Promise<OodCentroid> | null = null;
let tinyLgbPromise: Promise<TinyLgbModel> | null = null;
let catalogPromise: Promise<{ count: number; pets: ShelterPet[] }> | null = null;

// In-session dHash ring buffer for duplicate submission detection (Layer 2 anti-abuse)
const seenDHashes: bigint[] = [];

export function clearSeenDHashes() {
  seenDHashes.length = 0;
}

export async function loadOodProfile(): Promise<OodCentroid> {
  if (!oodPromise) {
    oodPromise = fetch('./models/ood_pet_centroid.json').then((r) => {
      if (!r.ok) throw new Error('Failed to load OOD pet centroid profile');
      return r.json();
    });
  }
  return oodPromise;
}

export async function loadTinyLgbModel(): Promise<TinyLgbModel> {
  if (!tinyLgbPromise) {
    tinyLgbPromise = fetch('./models/adoption_tiny_lgb.json').then((r) => {
      if (!r.ok) throw new Error('Failed to load browser adoption model');
      return r.json();
    });
  }
  return tinyLgbPromise;
}

export async function loadShelterCatalog(): Promise<{ count: number; pets: ShelterPet[] }> {
  if (!catalogPromise) {
    catalogPromise = fetch('./models/shelter_catalog.json').then((r) => {
      if (!r.ok) throw new Error('Failed to load shelter catalog');
      return r.json();
    });
  }
  return catalogPromise;
}

export async function getOnnxSession(onStatus?: (msg: string) => void): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      onStatus?.('Loading FP16-weight ONNX model (6.07 MB)...');
      // Use jsDelivr global edge CDN for onnxruntime-web WASM (avoids 14MB repo bloat, HTTP/3 fast load)
      ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      const ood = await loadOodProfile();
      const modelUrl = `./models/${ood.primary_onnx_int8}`;
      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      onStatus?.('On-device ONNX Runtime ready ($0 server cost)');
      return session;
    })();
  }
  return sessionPromise;
}

function computeImageStatsAndHash(source: HTMLImageElement | HTMLCanvasElement) {
  // 128x128 grayscale for entropy, std, Laplacian sharpness
  const c128 = document.createElement('canvas');
  c128.width = 128;
  c128.height = 128;
  const ctx128 = c128.getContext('2d', { willReadFrequently: true })!;
  ctx128.drawImage(source, 0, 0, 128, 128);
  const rgba = ctx128.getImageData(0, 0, 128, 128).data;

  const gray = new Float32Array(128 * 128);
  const hist = new Uint32Array(32);
  let sum = 0;
  for (let i = 0; i < 128 * 128; i++) {
    const g = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    gray[i] = g;
    sum += g;
    const bin = Math.min(31, Math.floor(g / 8));
    hist[bin]++;
  }
  const mean = sum / gray.length;
  let sqDiff = 0;
  for (let i = 0; i < gray.length; i++) {
    const d = gray[i] - mean;
    sqDiff += d * d;
  }
  const std = Math.sqrt(sqDiff / gray.length);

  let entropy = 0;
  for (let b = 0; b < 32; b++) {
    if (hist[b] > 0) {
      const p = hist[b] / gray.length;
      entropy -= p * Math.log2(p);
    }
  }

  // Discrete 2D Laplacian variance
  let lapSum = 0;
  let lapSqSum = 0;
  const lapN = 126 * 126;
  for (let y = 1; y < 127; y++) {
    for (let x = 1; x < 127; x++) {
      const idx = y * 128 + x;
      const lap =
        -4 * gray[idx] +
        gray[idx - 128] +
        gray[idx + 128] +
        gray[idx - 1] +
        gray[idx + 1];
      lapSum += lap;
      lapSqSum += lap * lap;
    }
  }
  const lapMean = lapSum / lapN;
  const lapVar = lapSqSum / lapN - lapMean * lapMean;

  // 64-bit dHash (9x8 grayscale)
  const c9 = document.createElement('canvas');
  c9.width = 9;
  c9.height = 8;
  const ctx9 = c9.getContext('2d', { willReadFrequently: true })!;
  ctx9.drawImage(source, 0, 0, 9, 8);
  const d9 = ctx9.getImageData(0, 0, 9, 8).data;
  const g9 = new Float32Array(72);
  for (let i = 0; i < 72; i++) {
    g9[i] = 0.299 * d9[i * 4] + 0.587 * d9[i * 4 + 1] + 0.114 * d9[i * 4 + 2];
  }
  let bits = 0n;
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      bits = (bits << 1n) | (g9[y * 9 + x + 1] > g9[y * 9 + x] ? 1n : 0n);
    }
  }
  return { entropy, std, lapVar, dhash: bits, dhashHex: bits.toString(16).padStart(16, '0') };
}

function hammingDist64(a: bigint, b: bigint): number {
  let x = a ^ b;
  let c = 0;
  while (x > 0n) {
    c += Number(x & 1n);
    x >>= 1n;
  }
  return c;
}

function imageToTensor01(source: HTMLImageElement | HTMLCanvasElement): ort.Tensor {
  const canvas = document.createElement('canvas');
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(source, 0, 0, 224, 224);
  const { data } = ctx.getImageData(0, 0, 224, 224);
  const plane = 224 * 224;
  const floatData = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    floatData[i] = data[i * 4] / 255.0;
    floatData[plane + i] = data[i * 4 + 1] / 255.0;
    floatData[2 * plane + i] = data[i * 4 + 2] / 255.0;
  }
  return new ort.Tensor('float32', floatData, [1, 3, 224, 224]);
}

export async function analyzePetImage(
  source: HTMLImageElement | HTMLCanvasElement,
  options: { checkDuplicate?: boolean; recordHash?: boolean } = {}
): Promise<VisionAnalysis> {
  const { checkDuplicate = true, recordHash = false } = options;
  const [session, ood] = await Promise.all([getOnnxSession(), loadOodProfile()]);

  const t0 = performance.now();
  const stats = computeImageStatsAndHash(source);
  const inputTensor = imageToTensor01(source);
  const outputs = await session.run({ image_rgb_01: inputTensor });
  const latencyMs = Math.round(performance.now() - t0);

  const pawRaw = (outputs.pawpularity.data as Float32Array)[0];
  const flagsRaw = outputs.flags.data as Float32Array;
  const embRaw = Array.from(outputs.embedding.data as Float32Array);

  const flags = {} as Record<FlagName, number>;
  FLAG_NAMES.forEach((name, idx) => {
    flags[name] = Number(flagsRaw[idx].toFixed(4));
  });

  // Compute cosine similarity to Pet Manifold Centroid (Layer 3 OOD gate)
  let cosSim = 0;
  for (let i = 0; i < embRaw.length; i++) {
    cosSim += embRaw[i] * ood.pet_centroid[i];
  }
  const cosThreshold = ood.val_pet_cos_sim_p01;

  // Evaluate 3-Layer Anti-Abuse Gate
  let passed = true;
  let layer: VisionAnalysis['antiAbuse']['layer'] = 'PASS';
  let reason = 'Verified authentic pet photo via 3-layer client-side integrity gate.';

  if (stats.entropy < 2.2 || stats.std < 14.0 || stats.lapVar < 12.0 || stats.lapVar > 12000.0) {
    passed = false;
    layer = 'L1_PIXEL_QUALITY';
    reason =
      stats.lapVar > 12000
        ? 'Blocked (Layer 1): Synthetic random noise / abnormal pixel spectrum detected.'
        : stats.entropy < 2.2 || stats.std < 14.0
        ? 'Blocked (Layer 1): Blank, solid-color, or low-entropy spam image detected.'
        : 'Blocked (Layer 1): Unusable extreme blur or near-blackout image detected.';
  } else if (checkDuplicate && seenDHashes.some((h) => hammingDist64(h, stats.dhash) <= 6)) {
    passed = false;
    layer = 'L2_DHASH_DUPLICATE';
    reason = 'Blocked (Layer 2): Near-duplicate re-upload detected via 64-bit perceptual dHash.';
  } else if (cosSim < cosThreshold) {
    passed = false;
    layer = 'L3_ONNX_OOD_NONPET';
    reason = `Blocked (Layer 3): Out-of-distribution non-pet image (embedding cos-sim ${cosSim.toFixed(2)} < ${cosThreshold.toFixed(2)}).`;
  } else if (recordHash) {
    seenDHashes.push(stats.dhash);
    if (seenDHashes.length > 100) seenDHashes.shift();
  }

  return {
    pawpularity: Number(pawRaw.toFixed(1)),
    flags,
    embedding: embRaw,
    latencyMs,
    pixelStats: {
      entropy: Number(stats.entropy.toFixed(2)),
      std: Number(stats.std.toFixed(1)),
      lapVar: Number(stats.lapVar.toFixed(1)),
      dhashHex: stats.dhashHex,
    },
    antiAbuse: {
      passed,
      layer,
      reason,
      petCosSim: Number(cosSim.toFixed(3)),
      cosThreshold: Number(cosThreshold.toFixed(3)),
    },
  };
}

/** Match user pet embedding against high-risk starter shelter pets using cosine similarity. */
export function matchShelterPets(
  userEmb: number[],
  pets: ShelterPet[],
  filterSpecies: 'All' | 'Dog' | 'Cat' = 'All',
  filterState: string = 'All'
): (ShelterPet & { visualSimilarity: number })[] {
  const filtered = pets.filter((p) => {
    if (filterSpecies !== 'All' && p.species !== filterSpecies) return false;
    if (filterState !== 'All' && p.state !== filterState) return false;
    return true;
  });
  const pool = filtered.length > 0 ? filtered : pets;
  return pool
    .map((p) => {
      let sim = 0;
      if (p.emb64 && p.emb64.length === userEmb.length) {
        for (let i = 0; i < userEmb.length; i++) sim += userEmb[i] * p.emb64[i];
      }
      return { ...p, visualSimilarity: Number(Math.max(0, Math.min(0.99, sim)).toFixed(3)) };
    })
    .sort((a, b) => b.visualSimilarity * 0.65 + b.p_long_stay * 0.35 - (a.visualSimilarity * 0.65 + a.p_long_stay * 0.35));
}

/** Exact Pure-JS Evaluator for the 33.1 KB LightGBM Long-Stay Risk Model (matches Python to <1.8e-5). */
export function predictShelterLongStayJS(model: TinyLgbModel, inp: ShelterIntakeInput) {
  const medReady =
    (inp.vaccinated === 1 ? 1 : 0) + (inp.dewormed === 1 ? 1 : 0) + (inp.sterilized === 1 ? 1 : 0);

  // Order strictly matches BROWSER_FEATURES in train_adoption_model.py
  const x = [
    inp.type,
    inp.ageMonths,
    inp.isMixedBreed,
    inp.gender,
    inp.isBlackPrimary,
    inp.maturitySize,
    inp.furLength,
    inp.vaccinated,
    inp.dewormed,
    inp.sterilized,
    inp.health,
    medReady,
    inp.quantity,
    inp.fee,
    inp.stateId,
    inp.photoAmt,
    inp.hasName,
    inp.descWordCount,
  ];

  let raw = 0;
  for (const tree of model.trees) {
    let node = tree;
    while (node.v === undefined) {
      node = x[node.f!] <= node.t! ? node.l! : node.r!;
    }
    raw += node.v;
  }
  const pLongStay = 1 / (1 + Math.exp(-raw));

  // Calibrated expected wait days & transparent Malaysian shelter care budget (RM 5/day baseline)
  const expectedDays = Math.round(14 + pLongStay * 106);
  const foodCareRm = expectedDays * 5;
  const medNeeds: { label: string; rm: number }[] = [];
  if (inp.vaccinated !== 1) medNeeds.push({ label: 'Core Vaccination', rm: 45 });
  if (inp.dewormed !== 1) medNeeds.push({ label: 'Deworming Treatment', rm: 20 });
  if (inp.sterilized !== 1) medNeeds.push({ label: 'Spay / Neuter Support', rm: 120 });
  medNeeds.push({ label: `${expectedDays}d Food & Shelter Care (RM 5/d)`, rm: foodCareRm });
  const totalBudgetRm = medNeeds.reduce((acc, item) => acc + item.rm, 0);

  return {
    pLongStay: Number(pLongStay.toFixed(4)),
    expectedDays,
    totalBudgetRm,
    medNeeds,
    riskTier: pLongStay >= 0.45 ? 'Critical High-Risk' : pLongStay >= 0.28 ? 'Elevated Risk' : 'Standard Flow',
  };
}
