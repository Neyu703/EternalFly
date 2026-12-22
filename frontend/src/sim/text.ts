/** Ports of the backend's tokenizer, sentiment lookup and per-word noise
 * (eternalfly/text_encoder.py and sentiment_lexicon.py). */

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

export function tokenizeText(rawText: string): string[] {
  return rawText.toLowerCase().split(/\s+/u).map(stripPunctuation).filter((token) => token !== "");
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
function hashString(text: string): number {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index++) {
    hash = Math.imul(hash ^ text.charCodeAt(index), 0x01000193);
  }
  return hash >>> 0;
}

/** Fills noise with values in [-1, 1), the same for the same token and seed (mulberry32).
 * The backend draws them with numpy's generator, so single values differ from it; only the
 * distribution matters, as the noise carries no sentiment. */
export function fillTokenNoise(noise: Float32Array, token: string, seed: number): void {
  let state = hashString(`${token}:${seed}`);
  for (let index = 0; index < noise.length; index++) {
    state = (state + 0x6d2b79f5) >>> 0;
    let mixed = Math.imul(state ^ (state >>> 15), state | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    noise[index] = (((mixed ^ (mixed >>> 14)) >>> 0) / 0x100000000) * 2 - 1;
  }
}
