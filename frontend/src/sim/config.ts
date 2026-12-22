/** The reading model's tuned constants and calibrations. */

/** Spike rates of one neuromodulatory population measured on the real connectome (see
 * frontend/scripts/calibrate.ts): resting while the fly reads emotionally neutral text,
 * peak while it reads the most strongly charged text. */
export type PoolCalibration = { restingRate: number; peakRate: number };

const TEST_TEXT = `
The dragon roared and the castle shook with fear. Suddenly, the brave knight
drew his sword and charged forward, heart pounding with excitement. It was
the most thrilling battle anyone had ever seen. Afterwards, everyone sat
quietly and stared at the wall for a long, dull, uneventful hour.
`;

/** Re-run `npm run calibrate` after rebuilding the data or changing the input weights. */
const CALIBRATIONS: Record<"reward" | "aversion" | "arousal", PoolCalibration> = {
  reward: { restingRate: 0.0597, peakRate: 0.3276 },
  aversion: { restingRate: 0.0628, peakRate: 0.2896 },
  arousal: { restingRate: 0.0504, peakRate: 0.3149 },
};

export const MODEL_CONFIG = {
  calibrations: CALIBRATIONS,
  testText: TEST_TEXT,
  weightScale: 0.15,
  inputCurrentScale: 30,
  valenceWeight: 1,
  arousalWeight: 1,
  ticksPerWord: 10,
  tickIntervalSeconds: 0.05,
  tokenSeed: 42,
  engagementThreshold: 0.15,
  /** How many recent words the boredom judgment averages over. */
  contextWordCount: 500,
  /** How many recent words the displayed rating, emotions and region activity average over. */
  displayWordCount: 10,
  membraneTimeConstantMs: 20,
  spikeThreshold: 1,
  resetPotential: 0,
  refractoryPeriodMs: 2,
  dtMs: 1,
};

export type ModelConfig = typeof MODEL_CONFIG;
