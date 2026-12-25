/** Tokenizer, word sentiment (VADER lexicon) and per-word noise. */

/** Python's string.punctuation. */
const PUNCTUATION = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
const LEXICON_SCORE_MAGNITUDE = 4;

function stripPunctuation(token: string): string {
  let start = 0;
  let end = token.length;
  while (start < end && PUNCTUATION.includes(token[start])) start++;
  while (end > start && PUNCTUATION.includes(token[end - 1])) end--;
  return token.slice(start, end);
}

/** The words of a text as they are printed, original case and punctuation kept. Pieces that
 * are nothing but punctuation are no words. */
export function splitWords(rawText: string): string[] {
  return rawText.split(/\s+/u).filter((word) => stripPunctuation(word) !== "");
}

/** The tokens the brain is fed for these words, one per word: lowercased, without the
 * punctuation around it. */
export function tokensOf(words: readonly string[]): string[] {
  return words.map((word) => stripPunctuation(word.toLowerCase()));
}

export function tokenizeText(rawText: string): string[] {
  return tokensOf(splitWords(rawText));
}

/** Parses vader_lexicon.txt into word -> valence in [-1, 1]. */
export function parseLexicon(lexiconText: string): Map<string, number> {
  const lexicon = new Map<string, number>();
  for (const line of lexiconText.split(/\r?\n/)) {
    const [word, meanScore] = line.split("\t");
    if (meanScore !== undefined) lexicon.set(word, Number(meanScore) / LEXICON_SCORE_MAGNITUDE);
  }
  return lexicon;
}

/** 32-bit FNV-1a. */
export function hashString(text: string): number {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index++) {
    hash = Math.imul(hash ^ text.charCodeAt(index), 0x01000193);
  }
  return hash >>> 0;
}

const NEGATIONS = new Set(["not", "no", "never", "nor", "neither", "cannot", "without"]);
const NEGATION_REACH = 3;
/** VADER's factor for a negated sentiment word. */
const NEGATION_FACTOR = -0.74;

/** The lexicon valence of tokens[index], turned around when a negation precedes it. */
export function valenceAt(tokens: string[], index: number, lexicon: Map<string, number>): number {
  const valence = lexicon.get(tokens[index]) ?? 0;
  if (valence === 0) return 0;
  const before = tokens.slice(Math.max(0, index - NEGATION_REACH), index);
  const isNegated = before.some((token) => NEGATIONS.has(token) || /n['’]t$/.test(token));
  return isNegated ? valence * NEGATION_FACTOR : valence;
}

/** Fills noise with values in [-1, 1), the same for the same token and seed (mulberry32).
 * Only the distribution matters, as the noise carries no sentiment. */
export function fillTokenNoise(noise: Float32Array, token: string, seed: number): void {
  let state = hashString(`${token}:${seed}`);
  for (let index = 0; index < noise.length; index++) {
    state = (state + 0x6d2b79f5) >>> 0;
    let mixed = Math.imul(state ^ (state >>> 15), state | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    noise[index] = (((mixed ^ (mixed >>> 14)) >>> 0) / 0x100000000) * 2 - 1;
  }
}
