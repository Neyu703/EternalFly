/** Port of the backend's reading_session.py: the fly reading a book, one tick at a time. */
import type { TickData } from "../types.ts";
import type { Connectome } from "./bundle.ts";
import { LifNetwork } from "./network.ts";
import { ActivityReadout, EMOTION_POOL_NAMES } from "./readout.ts";
import { fillTokenNoise } from "./text.ts";

/** Half-width of the per-neuron noise every word adds to the sensory pool. */
export const NOISE_HALF_WIDTH = 0.15;

/** Python's round(): halves go to the even neighbour. */
function roundHalfEven(value: number): number {
  const rounded = Math.round(value);
  return rounded - value === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded;
}

export type SessionOptions = {
  connectome: Connectome;
  tokens: string[];
  lexicon: Map<string, number>;
  noiseHalfWidth?: number;
};

export class ReadingSession {
  private readonly connectome: Connectome;
  private readonly lexicon: Map<string, number>;
  private readonly noise: Float32Array;
  private readonly noiseScale: number;
  private readonly network: LifNetwork;
  private readonly readout: ActivityReadout;
  private tokens: string[];
  private tickNumber = 0;
  private wordIndex = 0;
  private ticksIntoWord = 0;
  private isPaused = false;
  private speedMultiplier = 1;
  private lastTick: TickData | null = null;

  constructor({ connectome, tokens, lexicon, noiseHalfWidth = NOISE_HALF_WIDTH }: SessionOptions) {
    this.connectome = connectome;
    this.tokens = tokens;
    this.lexicon = lexicon;
    this.noise = new Float32Array(connectome.pools.sensory_input.length);
    this.noiseScale = noiseHalfWidth * connectome.config.inputCurrentScale;
    this.network = new LifNetwork(connectome);
    this.readout = new ActivityReadout(connectome);
  }

  /** Swaps in a new book, keeping the simulated brain's ongoing state. */
  loadTokens(tokens: string[]): void {
    if (tokens.length === 0) throw new Error("This book has no readable words.");
    this.tokens = tokens;
    this.restart();
  }

  restart(): void {
    this.tickNumber = 0;
    this.wordIndex = 0;
    this.ticksIntoWord = 0;
    this.lastTick = null;
  }

  setPaused(paused: boolean): void {
    this.isPaused = paused;
  }

  setWordsPerMinute(wordsPerMinute: number): void {
    const { ticksPerWord, tickIntervalSeconds } = this.connectome.config;
    const multiplier = wordsPerMinute / (60 / (ticksPerWord * tickIntervalSeconds));
    if (multiplier > 0) this.speedMultiplier = multiplier;
  }

  tick(): TickData {
    if (this.isPaused && this.lastTick) return this.lastTick;
    let result = this.advance();
    for (let extra = 1; extra < this.ticksPerCall() && !result.bookFinished; extra++) result = this.advance();
    return result;
  }

  private ticksPerCall(): number {
    const { ticksPerWord } = this.connectome.config;
    return this.speedMultiplier <= ticksPerWord ? 1 : roundHalfEven(this.speedMultiplier / ticksPerWord);
  }

  private advance(): TickData {
    const bookFinished = this.wordIndex >= this.tokens.length;
    const currentWord = bookFinished ? null : this.tokens[this.wordIndex];
    this.injectWord(currentWord);
    this.network.step();
    const { smoothedEngagement, ...readout } = this.readout.read(this.network);
    const { contextWordCount, ticksPerWord, engagementThreshold } = this.connectome.config;
    const wordsRead = bookFinished ? this.tokens.length : this.wordIndex + 1;
    const result: TickData = {
      ...readout,
      currentWord,
      pageProgress: wordsRead / this.tokens.length,
      wordsRead,
      totalWords: this.tokens.length,
      wantsNewBook: this.tickNumber >= contextWordCount * ticksPerWord && smoothedEngagement < engagementThreshold,
      bookFinished,
    };
    this.tickNumber++;
    if (!bookFinished) this.advanceWordPosition();
    this.lastTick = result;
    return result;
  }

  private advanceWordPosition(): void {
    this.ticksIntoWord++;
    const ticksPerWord = Math.max(1, roundHalfEven(this.connectome.config.ticksPerWord / this.speedMultiplier));
    if (this.ticksIntoWord >= ticksPerWord) {
      this.wordIndex++;
      this.ticksIntoWord = 0;
    }
  }

  /** Writes the word's currents: noise into the sensory pool, its sentiment into the
   * matching dopamine pool and its sentiment's strength into the arousal pool. */
  private injectWord(word: string | null): void {
    const input = this.network.externalInput;
    input.fill(0);
    if (word === null) return;
    const { inputCurrentScale, valenceWeight, arousalWeight, tokenSeed } = this.connectome.config;
    const { pools } = this.connectome;

    fillTokenNoise(this.noise, word, tokenSeed);
    pools.sensory_input.forEach((neuron, position) => {
      input[neuron] = this.noise[position] * this.noiseScale;
    });

    const valence = this.lexicon.get(word.toLowerCase()) ?? 0;
    this.addCurrent(EMOTION_POOL_NAMES.reward, Math.max(0, valence) * valenceWeight * inputCurrentScale);
    this.addCurrent(EMOTION_POOL_NAMES.aversion, Math.max(0, -valence) * valenceWeight * inputCurrentScale);
    this.addCurrent(EMOTION_POOL_NAMES.arousal, Math.abs(valence) * arousalWeight * inputCurrentScale);
  }

  private addCurrent(poolName: string, current: number): void {
    for (const neuron of this.connectome.pools[poolName]) this.network.externalInput[neuron] += current;
  }
}
