/** Reads the fly's emotions, dopamine rating, firing rates and engagement out of each tick's
 * spikes. */
import type { TickData } from "../types.ts";
import type { Connectome } from "./bundle.ts";
import type { PoolCalibration } from "./config.ts";
import type { LifNetwork } from "./network.ts";
import { RollingAverage } from "./rollingAverage.ts";

const EMOTIONS = ["reward", "aversion", "arousal"] as const;
const MAX_RATING = 10;

type Emotion = (typeof EMOTIONS)[number];
type EmotionValues = Record<Emotion, number>;

/** The neuron pool each emotion is read from. */
export const EMOTION_POOL_NAMES: Record<Emotion, string> = {
  reward: "valence_positive",
  aversion: "valence_negative",
  arousal: "arousal_input",
};

export type Readout = Pick<TickData, "emotions" | "rating0To10" | "regionActivity" | "neuropilActivity" | "firingRateHz"> & {
  smoothedEngagement: number;
};

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

function rateAboveRest(rate: number, { restingRate, peakRate }: PoolCalibration): number {
  const span = peakRate - restingRate;
  return span <= 0 ? 0 : clamp((rate - restingRate) / span, 0, 1);
}

function ratingOf(emotions: EmotionValues): number {
  return clamp(MAX_RATING / 2 + (MAX_RATING / 2) * (emotions.reward - emotions.aversion), 0, MAX_RATING);
}

function perEmotion(valueOf: (emotion: Emotion) => number): EmotionValues {
  return { reward: valueOf("reward"), aversion: valueOf("aversion"), arousal: valueOf("arousal") };
}

export class ActivityReadout {
  private readonly connectome: Connectome;
  private readonly displayRates: Record<Emotion, RollingAverage>;
  private readonly engagementRates: Record<Emotion, RollingAverage>;
  private readonly engagement: RollingAverage;
  private readonly firingRate: RollingAverage;
  private readonly regionRates: RollingAverage[];
  private readonly regionFractions: Float64Array;

  constructor(connectome: Connectome) {
    const { contextWordCount, displayWordCount, ticksPerWord, regionNames } = connectome.config;
    const displayWindow = displayWordCount * ticksPerWord;
    const engagementWindow = contextWordCount * ticksPerWord;
    const averages = (size: number): Record<Emotion, RollingAverage> => ({
      reward: new RollingAverage(size),
      aversion: new RollingAverage(size),
      arousal: new RollingAverage(size),
    });
    this.connectome = connectome;
    this.displayRates = averages(displayWindow);
    this.engagementRates = averages(engagementWindow);
    this.engagement = new RollingAverage(engagementWindow);
    this.firingRate = new RollingAverage(displayWindow);
    this.regionRates = regionNames.map(() => new RollingAverage(displayWindow));
    this.regionFractions = new Float64Array(regionNames.length);
  }

  /** Reads the last step's spikes, advancing every rolling average by one tick. */
  read(network: LifNetwork): Readout {
    const rawRates = perEmotion((emotion) => this.poolRate(network, EMOTION_POOL_NAMES[emotion]));
    const displayRates = perEmotion((emotion) => this.displayRates[emotion].update(rawRates[emotion]));
    const emotions = this.emotionsOf(displayRates);
    return {
      emotions,
      rating0To10: ratingOf(emotions),
      regionActivity: {
        approach: this.toHz(displayRates.reward),
        avoidance: this.toHz(displayRates.aversion),
        arousal: emotions.arousal,
      },
      neuropilActivity: this.updateRegionRates(network),
      firingRateHz: this.toHz(this.firingRate.update(network.spikeCount / this.connectome.config.neuronCount)),
      smoothedEngagement: this.updateEngagement(rawRates),
    };
  }

  private poolRate(network: LifNetwork, poolName: string): number {
    const pool = this.connectome.pools[poolName];
    let count = 0;
    for (const neuron of pool) count += network.spikes[neuron];
    return pool.length === 0 ? 0 : count / pool.length;
  }

  private emotionsOf(rates: EmotionValues): EmotionValues {
    return perEmotion((emotion) => rateAboveRest(rates[emotion], this.connectome.config.calibrations[emotion]));
  }

  private toHz(spikeFraction: number): number {
    return (spikeFraction * 1000) / this.connectome.config.dtMs;
  }

  private updateRegionRates(network: LifNetwork): Record<string, number> {
    const { regionColumnStarts, regionRows, regionWeights, config } = this.connectome;
    this.regionFractions.fill(0);
    for (let spike = 0; spike < network.spikeCount; spike++) {
      const neuron = network.spiked[spike];
      for (let entry = regionColumnStarts[neuron]; entry < regionColumnStarts[neuron + 1]; entry++) {
        this.regionFractions[regionRows[entry]] += regionWeights[entry];
      }
    }
    return Object.fromEntries(
      config.regionNames.map((name, region) => [name, this.toHz(this.regionRates[region].update(this.regionFractions[region]))]),
    );
  }

  private updateEngagement(rawRates: EmotionValues): number {
    const emotions = this.emotionsOf(perEmotion((emotion) => this.engagementRates[emotion].update(rawRates[emotion])));
    return this.engagement.update((ratingOf(emotions) / MAX_RATING + emotions.arousal) / 2);
  }
}
