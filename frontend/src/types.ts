/** What the simulation reports after each tick. */
export type TickData = {
  currentWord: string | null;
  pageProgress: number;
  wordsRead: number;
  totalWords: number;
  emotions: Record<string, number>;
  rating0To10: number;
  regionActivity: Record<string, number>;
  wantsNewBook: boolean;
  /** Per-neuropil live firing rate in Hz (synapse-weighted over every neuron with synapses
   * there), keyed the same as neuropil-centroids.json. */
  neuropilActivity: Record<string, number>;
  /** Mean firing rate of every simulated neuron, in Hz. */
  firingRateHz: number;
  bookFinished: boolean;
  /** What the current word has come to mean in this book, -1 to 1. */
  learnedFeeling: number;
  memory: MemoryReport;
};

/** What the fly remembers of the book it is reading. */
export type MemoryReport = {
  knownWords: number;
  /** Mood of the last few hundred words, -1 to 1. */
  sceneMood: number;
  /** Numbered from 1; null before the first chapter or in a book without chapters. */
  chapter: number | null;
  chapterMood: number;
  /** An earlier chapter this one reads like. */
  resembles: number | null;
  favourites: { word: string; value: number }[];
  dreads: { word: string; value: number }[];
};

/** The only emotional states the simulated fly brain has circuits for (see
 * sim/readout.ts); no human emotion categories are projected onto it. */
export const EMOTION_NAMES = ["reward", "aversion", "arousal"] as const;

export type EmotionName = (typeof EMOTION_NAMES)[number];
