/** What the fly learns about one book while reading it. This sits next to the connectome,
 * whose synapses stay fixed: it is modelled on the mushroom body (dopamine pairs recent cues
 * with good or bad, a sparse hash of the words recognises a familiar situation). */
import type { MemoryReport } from "../types.ts";
import { hashString } from "./text.ts";

/** How many words back a feeling still reaches, and how fast its reach fades. */
const CUE_WINDOW = 24;
const CUE_DECAY = 0.9;
/** Evidence at which a learned association counts half. */
const CONFIDENCE_EVIDENCE = 3;
/** Share of the scene mood that each new word replaces (a memory of a few hundred words). */
const MOOD_RATE = 1 / 200;
const FINGERPRINT_SIZE = 512;
const FINGERPRINT_BITS_PER_WORD = 4;
/** A chapter needs this many words before it can resemble, or be resembled. */
const MIN_FINGERPRINT_WORDS = 150;
const MIN_RESEMBLANCE = 0.2;
/** Words making up more than this share of everything read ("the", "and") say nothing about
 * a passage. The floor keeps every word telling while little has been read. */
const COMMON_WORD_SHARE = 0.001;
const MIN_SHARE_BASE = 5000;
/** Words heard less often than this don't make the favourites lists. */
const MIN_RANKED_COUNT = 5;
const RANKED_LENGTH = 5;
const RANKING_INTERVAL_WORDS = 100;
/** Grammar words take on feelings too, but make dull favourites. */
const GRAMMAR_WORDS = new Set(
  ("a about after again all also am an and another any are as at be because been before being but by can could did do " +
    "does down each even ever every for from give go had has have he her here him his how i if in into is it its just " +
    "let like may me might more most much must my never no nor not now of off on once one only or other our out over " +
    "own part quite rather said same say shall she should so some such than that the their them then there these they " +
    "thing things this those though thus till to too two under up upon us very was we well were what when where which " +
    "while who whom why will with without would yet you your yourself himself itself themselves myself way round").split(" "),
);

export type WordMemory = { count: number; value: number; evidence: number };
export type ChapterMemory = { words: number; feelingSum: number; fingerprint: Float32Array };

/** The persisted form; structured-cloneable. */
export type MemoryData = {
  words: Map<string, WordMemory>;
  chapters: (ChapterMemory | undefined)[];
  feelingSum: number;
  feelingCount: number;
  totalRead: number;
  wordIndex: number;
};

export function emptyMemoryData(): MemoryData {
  return { words: new Map(), chapters: [], feelingSum: 0, feelingCount: 0, totalRead: 0, wordIndex: 0 };
}

function unit(vector: Float32Array): Float32Array {
  const length = Math.hypot(...vector) || 1;
  return vector.map((value) => value / length);
}

/** Cosine of two vectors after taking away what all of them share. */
function centredCosine(first: Float32Array, second: Float32Array, mean: Float32Array): number {
  let dot = 0;
  let firstNorm = 0;
  let secondNorm = 0;
  for (let index = 0; index < mean.length; index++) {
    const one = first[index] - mean[index];
    const two = second[index] - mean[index];
    dot += one * two;
    firstNorm += one * one;
    secondNorm += two * two;
  }
  return dot === 0 ? 0 : dot / Math.sqrt(firstNorm * secondNorm);
}

/** Position of the earlier fingerprint closest to the last one, or null if none is close. */
function mostSimilarToLast(fingerprints: Float32Array[]): number | null {
  const units = fingerprints.map(unit);
  const mean = new Float32Array(FINGERPRINT_SIZE);
  for (const vector of units) {
    for (let index = 0; index < mean.length; index++) mean[index] += vector[index] / units.length;
  }
  const current = units[units.length - 1];
  let best: number | null = null;
  let bestSimilarity = MIN_RESEMBLANCE;
  for (let other = 0; other < units.length - 1; other++) {
    const similarity = centredCosine(current, units[other], mean);
    if (similarity > bestSimilarity) [best, bestSimilarity] = [other, similarity];
  }
  return best;
}

export class BookMemory {
  readonly data: MemoryData;
  private readonly cues: string[] = [];
  private mood = 0;
  private chapter = -1;
  private resembles: number | null = null;
  private favourites: MemoryReport["favourites"] = [];
  private dreads: MemoryReport["dreads"] = [];
  private wordsSinceRanking = RANKING_INTERVAL_WORDS;

  constructor(data: MemoryData = emptyMemoryData()) {
    this.data = data;
  }

  /** What the word has come to mean in this book, in [-1, 1] against the book's usual tone. */
  associationOf(word: string): number {
    const memory = this.data.words.get(word);
    if (!memory || memory.evidence === 0) return 0;
    const confidence = memory.evidence / (memory.evidence + CONFIDENCE_EVIDENCE);
    return (memory.value - this.baseline()) * confidence;
  }

  /** The mood of the last few hundred words. */
  get sceneMood(): number {
    return this.mood;
  }

  /** Remembers one word as read. ownValence is what the word means by itself (0 if nothing),
   * felt what it made the fly feel, chapter its chapter (-1 before the first). */
  read(word: string, ownValence: number, felt: number, chapter: number): void {
    if (chapter !== this.chapter) this.enterChapter(chapter);
    const memory = this.data.words.get(word) ?? { count: 0, value: 0, evidence: 0 };
    memory.count++;
    this.data.totalRead++;
    this.data.words.set(word, memory);
    if (ownValence !== 0) this.reinforceCues(ownValence);
    this.cues.unshift(word);
    if (this.cues.length > CUE_WINDOW) this.cues.pop();
    this.mood += MOOD_RATE * (felt - this.mood);
    if (chapter >= 0) this.addToChapter(chapter, word, felt, memory.count);
    this.wordsSinceRanking++;
  }

  /** Forgets the passing impressions (recent words, mood), as when the book starts over. */
  clearShortTerm(): void {
    this.cues.length = 0;
    this.mood = 0;
    this.chapter = -1;
    this.resembles = null;
  }

  report(): MemoryReport {
    if (this.wordsSinceRanking >= RANKING_INTERVAL_WORDS) this.rankWords();
    const current = this.data.chapters[this.chapter];
    return {
      knownWords: this.data.words.size,
      sceneMood: this.mood,
      chapter: this.chapter < 0 ? null : this.chapter + 1,
      chapterMood: current && current.words > 0 ? current.feelingSum / current.words : 0,
      resembles: this.resembles === null ? null : this.resembles + 1,
      favourites: this.favourites,
      dreads: this.dreads,
    };
  }

  private baseline(): number {
    return this.data.feelingCount === 0 ? 0 : this.data.feelingSum / this.data.feelingCount;
  }

  /** The dopamine signal: every recently read word moves towards this feeling. */
  private reinforceCues(valence: number): void {
    this.data.feelingSum += valence;
    this.data.feelingCount++;
    let strength = 1;
    for (const cue of this.cues) {
      const memory = this.data.words.get(cue)!;
      memory.evidence += strength;
      memory.value += (strength / memory.evidence) * (valence - memory.value);
      strength *= CUE_DECAY;
    }
  }

  private enterChapter(chapter: number): void {
    this.chapter = chapter;
    this.resembles = null;
  }

  private addToChapter(index: number, word: string, felt: number, timesRead: number): void {
    const chapter = (this.data.chapters[index] ??= {
      words: 0,
      feelingSum: 0,
      fingerprint: new Float32Array(FINGERPRINT_SIZE),
    });
    chapter.words++;
    chapter.feelingSum += felt;
    if (timesRead < COMMON_WORD_SHARE * Math.max(this.data.totalRead, MIN_SHARE_BASE)) {
      // A sparse hash, as the fly's Kenyon cells code an odour.
      let hash = hashString(word);
      for (let bit = 0; bit < FINGERPRINT_BITS_PER_WORD; bit++) {
        chapter.fingerprint[hash % FINGERPRINT_SIZE]++;
        hash = Math.imul(hash ^ (hash >>> 15), 0x2c1b3c6d) >>> 0;
      }
    }
    if (chapter.words % MIN_FINGERPRINT_WORDS === 0) this.resembles = this.mostSimilarChapter(index);
  }

  private mostSimilarChapter(index: number): number | null {
    const comparable: number[] = [];
    for (let other = 0; other < index; other++) {
      if ((this.data.chapters[other]?.words ?? 0) >= MIN_FINGERPRINT_WORDS) comparable.push(other);
    }
    const best = mostSimilarToLast([...comparable, index].map((chapter) => this.data.chapters[chapter]!.fingerprint));
    return best === null ? null : comparable[best];
  }

  private rankWords(): void {
    this.wordsSinceRanking = 0;
    const ranked: { word: string; value: number }[] = [];
    for (const [word, memory] of this.data.words) {
      if (memory.count >= MIN_RANKED_COUNT && !GRAMMAR_WORDS.has(word)) ranked.push({ word, value: this.associationOf(word) });
    }
    ranked.sort((first, second) => second.value - first.value);
    this.favourites = ranked.slice(0, RANKED_LENGTH).filter(({ value }) => value > 0);
    this.dreads = ranked.slice(-RANKED_LENGTH).reverse().filter(({ value }) => value < 0);
  }
}
