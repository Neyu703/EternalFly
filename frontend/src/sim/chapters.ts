/** Finds chapter headings in a tokenized book. */

const HEADING_WORDS = new Set(["chapter", "kapitel"]);
const CHAPTER_NUMBER_PATTERN = /^(?:\d+|[ivxlc]+)$/;
/** Headings closer together than this are a table of contents, not chapters. */
const MIN_CHAPTER_TOKENS = 20;

/** Token indices at which the chapters start, in reading order. */
export function findChapterStarts(tokens: string[]): number[] {
  const starts: number[] = [];
  for (let index = 0; index + 1 < tokens.length; index++) {
    if (!HEADING_WORDS.has(tokens[index]) || !CHAPTER_NUMBER_PATTERN.test(tokens[index + 1])) continue;
    if (starts.length > 0 && index - starts[starts.length - 1] < MIN_CHAPTER_TOKENS) starts.pop();
    starts.push(index);
  }
  return starts;
}

/** Index into starts of the chapter the token belongs to, -1 before the first one. */
export function chapterIndexAt(starts: number[], tokenIndex: number): number {
  let low = 0;
  let high = starts.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (starts[middle] <= tokenIndex) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}
