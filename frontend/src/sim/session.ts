/** The fly reading a book, one simulation tick at a time. */
import type { TickData } from "../types.ts";
import type { Connectome } from "./bundle.ts";
import { chapterIndexAt, findChapterStarts } from "./chapters.ts";
import { BookMemory } from "./memory.ts";
import { LifNetwork } from "./network.ts";
import { ActivityReadout, EMOTION_POOL_NAMES } from "./readout.ts";
import { fillTokenNoise, valenceAt } from "./text.ts";

/** Half-width of the per-neuron noise every word adds to the sensory pool. */
export const NOISE_HALF_WIDTH = 0.15;
/** How strongly a word without a meaning of its own is coloured by what the fly has learned
 * about it, and by the mood of the scene. */
const ASSOCIATION_GAIN = 2;
const MOOD_GAIN = 0.5;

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
  memory?: BookMemory;
};

export class ReadingSession {
  private readonly connectome: Connectome;
  private readonly lexicon: Map<string, number>;
  private readonly noise: Float32Array;
  private readonly noiseScale: number;
  private readonly network: LifNetwork;
  private readonly readout: ActivityReadout;
  private tokens: string[];
  private chapterStarts: number[];
  private memory: BookMemory;
  private ownValence = 0;
  private feeling = 0;
  private learnedFeeling = 0;
  private tickNumber = 0;
  private wordIndex = 0;
  private ticksIntoWord = 0;
  private isPaused = false;
  private speedMultiplier = 1;
  private lastTick: TickData | null = null;

  constructor({ connectome, tokens, lexicon, noiseHalfWidth = NOISE_HALF_WIDTH, memory = new BookMemory() }: SessionOptions) {
    this.connectome = connectome;
    this.tokens = tokens;
    this.lexicon = lexicon;
    this.noise = new Float32Array(connectome.pools.sensory_input.length);
    this.noiseScale = noiseHalfWidth * connectome.config.inputCurrentScale;
    this.network = new LifNetwork(connectome);
    this.readout = new ActivityReadout(connectome);
    this.chapterStarts = findChapterStarts(tokens);
    this.memory = memory;
    this.resume();
  }

  /** Swaps in a new book and what is remembered of it, keeping the simulated brain's
   * ongoing state. */
  loadTokens(tokens: string[], memory = new BookMemory()): void {
    if (tokens.length === 0) throw new Error("This book has no readable words.");
    this.tokens = tokens;
    this.chapterStarts = findChapterStarts(tokens);
    this.memory = memory;
    this.restart();
    this.resume();
  }

  /** Erases what was learned about this book; reading goes on where it is. */
  forget(): void {
    this.memory = new BookMemory();
    this.memory.data.wordIndex = this.wordIndex;
    this.lastTick = null;
  }

  get memoryData(): BookMemory["data"] {
    return this.memory.data;
  }

  /** Starts over from the first word; what was learned stays. */
  restart(): void {
    this.memory.clearShortTerm();
    this.memory.data.wordIndex = 0;
    this.tickNumber = 0;
    this.wordIndex = 0;
    this.ticksIntoWord = 0;
    this.lastTick = null;
  }

  private resume(): void {
    const { wordIndex } = this.memory.data;
    if (wordIndex < this.tokens.length) this.wordIndex = wordIndex;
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
    if (!bookFinished && this.ticksIntoWord === 0) this.takeInWord();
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
      learnedFeeling: this.learnedFeeling,
      memory: this.memory.report(),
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
      this.memory.data.wordIndex = this.wordIndex;
    }
  }

  /** Decides what the word under the fly's eyes makes it feel, then remembers it. */
  private takeInWord(): void {
    const word = this.tokens[this.wordIndex];
    this.ownValence = valenceAt(this.tokens, this.wordIndex, this.lexicon);
    this.learnedFeeling = this.memory.associationOf(word);
    const context = this.learnedFeeling * ASSOCIATION_GAIN + this.memory.sceneMood * MOOD_GAIN;
    this.feeling = this.ownValence || Math.max(-1, Math.min(1, context));
    this.memory.read(word, this.ownValence, this.feeling, chapterIndexAt(this.chapterStarts, this.wordIndex));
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

    const valence = this.feeling;
    this.addCurrent(EMOTION_POOL_NAMES.reward, Math.max(0, valence) * valenceWeight * inputCurrentScale);
    this.addCurrent(EMOTION_POOL_NAMES.aversion, Math.max(0, -valence) * valenceWeight * inputCurrentScale);
    this.addCurrent(EMOTION_POOL_NAMES.arousal, Math.abs(valence) * arousalWeight * inputCurrentScale);
  }

  private addCurrent(poolName: string, current: number): void {
    for (const neuron of this.connectome.pools[poolName]) this.network.externalInput[neuron] += current;
  }
}
