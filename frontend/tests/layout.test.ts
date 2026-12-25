import assert from "node:assert/strict";
import { test } from "node:test";
import {
  BookLayout,
  FONT_SIZE,
  LINES_PER_PAGE,
  LINES_PER_SPREAD,
  LINE_SPACING_Z,
  TEXT_BOTTOM_Z,
  TEXT_OUTER_X,
  TEXT_TOP_Z,
  TEXT_WIDTH_X,
  textStartX,
  type PrintedWord,
} from "../src/components/reading/readingLayout.ts";
import { splitWords, tokenizeText, tokensOf } from "../src/sim/text.ts";

// Every character is half an em wide.
const measure = (text: string) => text.length * 0.5;
const leftOf = (word: { centerX: number; width: number }) => word.centerX - word.width / 2;
const rightOf = (word: { centerX: number; width: number }) => word.centerX + word.width / 2;
const textsOf = (line: PrintedWord[]) => line.map((word) => word.text);

function assertClose(actual: number, expected: number): void {
  assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} is not ${expected}`);
}

test("splitWords keeps words as printed, one for every token", () => {
  const raw = '  “Call me Ishmael.” -- "Würde",\r\nshe said... —  Ärger! ΟΔΟΣ 42 !? ';
  const words = splitWords(raw);
  assert.deepEqual(words, ["“Call", "me", "Ishmael.”", '"Würde",', "she", "said...", "—", "Ärger!", "ΟΔΟΣ", "42"]);
  assert.deepEqual(tokensOf(words), ["“call", "me", "ishmael.”", "würde", "she", "said", "—", "ärger", "οδος", "42"]);
  assert.deepEqual(tokensOf(words), tokenizeText(raw));
});

test("splitting the display words again yields the same words", () => {
  const words = splitWords('A "quoted"\u00a0word,\tthen -- more.\n\nDone');
  assert.deepEqual(splitWords(words.join("\n")), words);
});

// Three-letter words: each is 1.5 em wide, followed by a 0.5 em space.
const PER_LINE = Math.floor((TEXT_WIDTH_X / FONT_SIZE + 0.5) / 2);
const uniform = (count: number) => Array.from({ length: count }, (_, i) => `w${String(i % 100).padStart(2, "0")}`);

test("lines break where the next word no longer fits and are justified", () => {
  const words = uniform(PER_LINE * LINES_PER_SPREAD + 3);
  const layout = new BookLayout(words, measure);
  const first = layout.lineWords(0, "left", 0);
  assert.deepEqual(textsOf(first), words.slice(0, PER_LINE));
  assertClose(leftOf(first[0]), textStartX("left"));
  assertClose(rightOf(first[PER_LINE - 1]), textStartX("left") + TEXT_WIDTH_X);
  assertClose(layout.lineWords(0, "right", 0)[0].centerX - first[0].centerX, textStartX("right") - textStartX("left"));
  assert.ok(layout.wordsPerSpread > PER_LINE * (LINES_PER_SPREAD - 1));
  // The last line of the book keeps normal spaces.
  const last = layout.lineWords(1, "left", 0);
  assert.equal(last.length, 3);
  assertClose(leftOf(last[1]) - rightOf(last[0]), 0.5 * FONT_SIZE);
  assert.deepEqual(layout.lineWords(1, "left", 1), []);
});

test("positions follow the line breaks", () => {
  const layout = new BookLayout(uniform(PER_LINE * LINES_PER_SPREAD * 2), measure);
  assert.deepEqual(layout.positionOf(0), { spreadIndex: 0, side: "left", lineIndex: 0, wordIndex: 0 });
  assert.deepEqual(layout.positionOf(PER_LINE * LINES_PER_PAGE + PER_LINE + 1), {
    spreadIndex: 0,
    side: "right",
    lineIndex: 1,
    wordIndex: 1,
  });
  assert.equal(layout.positionOf(PER_LINE * LINES_PER_SPREAD).spreadIndex, 1);
  assert.equal(layout.positionOf(1e9).spreadIndex, 1);
});

test("a line that would need huge spaces stays ragged", () => {
  const long = "x".repeat(Math.floor(TEXT_WIDTH_X / FONT_SIZE / 0.5) - 1);
  const layout = new BookLayout(["a", "b", long], measure);
  const [a, b] = layout.lineWords(0, "left", 0);
  assertClose(leftOf(b) - rightOf(a), 0.5 * FONT_SIZE);
});

test("a word wider than the page is condensed to it, on its own line", () => {
  const url = `https://example.org/${"x".repeat(300)}`;
  const layout = new BookLayout(["see", url, "for"], measure);
  const [long] = layout.lineWords(0, "left", 1);
  assertClose(long.width, TEXT_WIDTH_X);
  assert.deepEqual(textsOf(layout.lineWords(0, "left", 2)), ["for"]);
});

test("the current word box slides along its line and holds at its end", () => {
  const layout = new BookLayout(uniform(PER_LINE * 2), measure);
  const line = layout.lineWords(0, "left", 0);
  const last = PER_LINE - 1;
  assert.deepEqual(layout.wordBoxAtIndex(1), line[1]);
  assertClose(leftOf(layout.wordBoxAtIndex(0.5)), (leftOf(line[0]) + leftOf(line[1])) / 2);
  assert.equal(layout.wordBoxAtIndex(last + 0.5), line[last]);
  assertClose(layout.wordPitchAt(0), leftOf(line[1]) - leftOf(line[0]));
  assert.equal(layout.wordPitchAt(last), 0);
  assert.equal(layout.lineEndIndex(2), last);
  assertClose(rightOf(layout.lineBoxAtIndex(2)), rightOf(line[last]));
});

test("a book shorter than a line ends where its words end", () => {
  const layout = new BookLayout(["Just", "three", "words."], measure);
  assert.equal(layout.lineEndIndex(0), 2);
  assert.equal(layout.wordPitchAt(2), 0);
  assert.equal(layout.wordBoxAtIndex(2.5), layout.lineWords(0, "left", 0)[2]);
  assert.equal(layout.lineEndIndex(99), 2);
});

test("before the book has arrived the pages are blank", () => {
  const layout = new BookLayout([], measure);
  assert.deepEqual(layout.lineWords(0, "left", 0), []);
  assert.equal(layout.wordBoxAtIndex(0).width, 0);
  assert.equal(layout.lineBoxAtIndex(0).width, 0);
  assert.equal(layout.lineEndIndex(0), 0);
});

// Past this |x| the model's pages drop away.
const PAGE_DROP_X = 0.31;

test("a full page's lines stay on the level page and don't overlap", () => {
  const layout = new BookLayout(
    Array.from({ length: 2000 }, () => "somewhat-long-word"),
    measure,
  );
  assert.ok(TEXT_OUTER_X <= PAGE_DROP_X);
  assert.ok(LINE_SPACING_Z > FONT_SIZE);
  for (const side of ["left", "right"] as const) {
    let previousZ = TEXT_TOP_Z;
    for (let lineIndex = 0; lineIndex < LINES_PER_PAGE; lineIndex += 1) {
      const line = layout.lineWords(0, side, lineIndex);
      assert.ok(line.length > 0);
      assert.ok(leftOf(line[0]) >= textStartX(side) - 1e-9);
      assert.ok(rightOf(line[line.length - 1]) <= textStartX(side) + TEXT_WIDTH_X + 1e-9);
      assert.ok(line[0].centerZ > previousZ && line[0].centerZ < TEXT_BOTTOM_Z);
      previousZ = line[0].centerZ;
    }
  }
});
