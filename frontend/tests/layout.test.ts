import assert from "node:assert/strict";
import { test } from "node:test";
import {
  BookLayout,
  TEXT_WIDTH_X,
  WORDS_PER_LINE,
  WORDS_PER_PAGE,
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

test("lines hold the words in order, left-aligned with a normal space", () => {
  const words = Array.from({ length: WORDS_PER_PAGE * 2 + 3 }, (_, index) => `w${index}`);
  const layout = new BookLayout(words, measure);
  const first = layout.lineWords(0, "left", 0);
  assert.deepEqual(textsOf(first), ["w0", "w1", "w2", "w3"]);
  assertClose(leftOf(first[0]), textStartX("left"));
  assertClose(leftOf(first[1]) - rightOf(first[0]), 0.5 * layout.fontSize);
  assertClose(first[0].width, measure("w0") * layout.fontSize);
  assert.equal(layout.lineWords(0, "right", 0)[0].text, `w${WORDS_PER_PAGE}`);
  assert.deepEqual(textsOf(layout.lineWords(1, "left", 0)), ["w80", "w81", "w82"]);
  assert.deepEqual(layout.lineWords(1, "left", 1), []);
});

test("one font size for the book, and only a too wide line is condensed", () => {
  const short = Array.from({ length: 400 }, () => "word");
  const layout = new BookLayout([...short, "words", "longer", "here", "again"], measure);
  const normal = layout.lineWords(0, "left", 0);
  assertClose(normal[0].width, 2 * layout.fontSize);
  const wide = layout.lineWords(5, "left", 0);
  assert.equal(wide[1].text, "longer");
  assert.ok(wide[1].width < measure("longer") * layout.fontSize);
  assertClose(rightOf(wide[3]) - leftOf(wide[0]), TEXT_WIDTH_X);
  // Condensed evenly.
  assertClose(wide[1].width / wide[2].width, 6 / 4);
});

test("a very long word is narrowed alone and the others stay readable", () => {
  const url = `https://example.org/${"x".repeat(300)}`;
  const layout = new BookLayout(["see", url, "for", "more"], measure);
  const [see, long, , more] = layout.lineWords(0, "left", 0);
  assertClose(see.width, 1.5 * layout.fontSize);
  assert.ok(long.width < TEXT_WIDTH_X);
  assertClose(rightOf(more), textStartX("left") + TEXT_WIDTH_X);
});

test("the current word box slides along its line and holds at its end", () => {
  const layout = new BookLayout(["a", "bbbb", "cc", "d", "e"], measure);
  const line = layout.lineWords(0, "left", 0);
  assert.deepEqual(layout.wordBoxAtIndex(1), line[1]);
  assertClose(leftOf(layout.wordBoxAtIndex(0.5)), (leftOf(line[0]) + leftOf(line[1])) / 2);
  assert.equal(layout.wordBoxAtIndex(3.5), line[3]);
  assertClose(layout.wordPitchAt(0), leftOf(line[1]) - leftOf(line[0]));
  assert.equal(layout.wordPitchAt(3), 0);
  assertClose(rightOf(layout.lineBoxAtIndex(2)), rightOf(line[3]));
});

test("a book shorter than a line ends where its words end", () => {
  const layout = new BookLayout(["Just", "three", "words."], measure);
  assert.equal(layout.lineEndIndex(0), 2);
  assert.equal(layout.wordPitchAt(2), 0);
  assert.equal(layout.wordBoxAtIndex(2.5), layout.lineWords(0, "left", 0)[2]);
  assert.equal(layout.lineEndIndex(WORDS_PER_LINE), 2);
});

test("before the book has arrived the pages are blank", () => {
  const layout = new BookLayout([], measure);
  assert.deepEqual(layout.lineWords(0, "left", 0), []);
  assert.equal(layout.wordBoxAtIndex(0).width, 0);
  assert.equal(layout.lineBoxAtIndex(0).width, 0);
  assert.equal(layout.lineEndIndex(0), 0);
});
