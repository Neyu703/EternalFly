/** Where each word the fly reads sits on the open book, in the book model's own frame:
 * x runs across the spread (spine at 0, left page negative), z runs from a page's top
 * edge (far from the camera, negative) to its bottom edge, y is up. The book's words are
 * printed onto a sequence of two-page spreads, a fixed number to a line, so a word's place
 * follows from its index alone, and the fly visibly moves along lines, changes pages and
 * turns them as wordsRead grows. */

import { clamp, lerp } from "../../utils/math.ts";

export const WORDS_PER_LINE = 4;
export const LINES_PER_PAGE = 10;
export const WORDS_PER_PAGE = WORDS_PER_LINE * LINES_PER_PAGE;
export const WORDS_PER_SPREAD = WORDS_PER_PAGE * 2;

export type PageSide = "left" | "right";

/** Text block of one page, measured from the spine outward (|x|) and top to bottom (z). */
export const TEXT_INNER_X = 0.038;
export const TEXT_OUTER_X = 0.31;
export const TEXT_TOP_Z = -0.235;
export const TEXT_BOTTOM_Z = 0.235;
export const TEXT_WIDTH_X = TEXT_OUTER_X - TEXT_INNER_X;
/** A page's outer edge (|x|): the page runs from the spine at 0 out to here. */
export const PAGE_OUTER_X = 0.4;
export const LINE_SPACING_Z = (TEXT_BOTTOM_Z - TEXT_TOP_Z) / LINES_PER_PAGE;

// One font size (page units) for a whole book: the largest at which most lines fit, within
// these limits.
const MIN_FONT_SIZE = 0.022;
const MAX_FONT_SIZE = 0.031;
const FITTING_LINE_SHARE = 0.9;
const SAMPLED_LINE_COUNT = 200;
// A line needing more condensing than this narrows only its widest words, so that one very
// long word doesn't squeeze its neighbours out of sight.
const MIN_EVEN_CONDENSING = 0.75;
const LINE_CACHE_LIMIT = 128;

/** One word's rectangle on the page surface. */
export type WordBox = { centerX: number; centerZ: number; width: number };

/** A word as it is printed: where, and what it says. */
export type PrintedWord = WordBox & { text: string };

/** The width of a text in ems, i.e. at font size 1. */
export type MeasureText = (text: string) => number;

/** A word's place in the spread sequence. */
export type ReadingPosition = { spreadIndex: number; side: PageSide; lineIndex: number; wordIndex: number };

/** Maps the count of words read so far onto the spread, page, line and word being read. */
export function readingPositionOf(wordsRead: number): ReadingPosition {
    const wordIndexInBook = Math.max(0, Math.floor(wordsRead));
    const spreadIndex = Math.floor(wordIndexInBook / WORDS_PER_SPREAD);
    const wordInSpread = wordIndexInBook % WORDS_PER_SPREAD;
    const side: PageSide = wordInSpread < WORDS_PER_PAGE ? "left" : "right";
    const wordInPage = wordInSpread % WORDS_PER_PAGE;
    return {
        spreadIndex,
        side,
        lineIndex: Math.floor(wordInPage / WORDS_PER_LINE),
        wordIndex: wordInPage % WORDS_PER_LINE,
    };
}

/** Left edge (lowest x) of a page's text block; text always flows toward +x. */
export function textStartX(side: PageSide): number {
    return side === "left" ? -TEXT_OUTER_X : TEXT_INNER_X;
}

/** Depth (z) of the middle of a page's lineIndex-th line. */
function lineCenterZ(lineIndex: number): number {
    return TEXT_TOP_Z + (lineIndex + 0.5) * LINE_SPACING_Z;
}

/** The width to cap words at so that widths, each limited to it, add up to available. */
function widthCap(widths: number[], available: number): number {
    const ascending = [...widths].sort((a, b) => a - b);
    let remaining = available;
    for (let index = 0; index < ascending.length; index += 1) {
        const share = remaining / (ascending.length - index);
        if (ascending[index] > share) return share;
        remaining -= ascending[index];
    }
    return Infinity;
}

/** One book set on the pages: left-aligned lines of its real words with a normal space
 * between them, like print. A line too wide for the page is condensed to fit. */
export class BookLayout {
    /** Font size in page units, the same on every page. */
    readonly fontSize: number;
    private readonly words: readonly string[];
    private readonly measure: MeasureText;
    private readonly spaceWidth: number;
    private readonly lines = new Map<number, PrintedWord[]>();

    constructor(words: readonly string[], measure: MeasureText) {
        this.words = words;
        this.measure = measure;
        this.spaceWidth = measure(" ");
        this.fontSize = this.fittingFontSize();
    }

    /** The font size at which most of a sample of lines fit the text width. */
    private fittingFontSize(): number {
        const lineCount = Math.ceil(this.words.length / WORDS_PER_LINE);
        const step = Math.max(1, Math.floor(lineCount / SAMPLED_LINE_COUNT));
        const widths: number[] = [];
        for (let line = 0; line < lineCount; line += step) {
            const texts = this.wordsOfLine(line);
            widths.push(texts.reduce((sum, text) => sum + this.measure(text), this.spaceWidth * (texts.length - 1)));
        }
        widths.sort((a, b) => a - b);
        const typicalWidth = widths[Math.floor((widths.length - 1) * FITTING_LINE_SHARE)] ?? 0;
        return clamp(TEXT_WIDTH_X / typicalWidth, MIN_FONT_SIZE, MAX_FONT_SIZE);
    }

    private wordsOfLine(lineNumber: number): readonly string[] {
        return this.words.slice(lineNumber * WORDS_PER_LINE, (lineNumber + 1) * WORDS_PER_LINE);
    }

    /** The words printed on a page's lineIndex-th line; none past the end of the book. */
    lineWords(spreadIndex: number, side: PageSide, lineIndex: number): PrintedWord[] {
        const lineNumber = spreadIndex * LINES_PER_PAGE * 2 + (side === "left" ? 0 : LINES_PER_PAGE) + lineIndex;
        let line = this.lines.get(lineNumber);
        if (!line) {
            line = this.setLine(this.wordsOfLine(lineNumber), side, lineCenterZ(lineIndex));
            if (this.lines.size >= LINE_CACHE_LIMIT) this.lines.clear();
            this.lines.set(lineNumber, line);
        }
        return line;
    }

    /** Places one line's words from the left edge of the text block. */
    private setLine(texts: readonly string[], side: PageSide, centerZ: number): PrintedWord[] {
        let widths = texts.map((text) => this.measure(text) * this.fontSize);
        let spacing = this.spaceWidth * this.fontSize;
        const spaces = spacing * (texts.length - 1);
        const total = widths.reduce((sum, width) => sum + width, 0);
        if (total + spaces > TEXT_WIDTH_X) {
            const scale = TEXT_WIDTH_X / (total + spaces);
            if (scale >= MIN_EVEN_CONDENSING) {
                widths = widths.map((width) => width * scale);
                spacing *= scale;
            } else {
                const cap = widthCap(widths, TEXT_WIDTH_X - spaces);
                widths = widths.map((width) => Math.min(width, cap));
            }
        }
        let cursorX = textStartX(side);
        return texts.map((text, index) => {
            const width = widths[index];
            const word = { text, centerX: cursorX + width / 2, centerZ, width };
            cursorX += width + spacing;
            return word;
        });
    }

    private lineAt({ spreadIndex, side, lineIndex }: ReadingPosition): PrintedWord[] {
        return this.lineWords(spreadIndex, side, lineIndex);
    }

    /** The word under a fractional word index: between two words of a line it slides from
     * one to the next; at a line's last word it holds until the next line begins. Where
     * nothing is printed (no book yet), an empty box at the start of the line. */
    wordBoxAtIndex(wordIndex: number): WordBox {
        const position = readingPositionOf(wordIndex);
        const line = this.lineAt(position);
        const current = line[position.wordIndex];
        if (!current) return { centerX: textStartX(position.side), centerZ: lineCenterZ(position.lineIndex), width: 0 };
        const next = line[position.wordIndex + 1];
        const fraction = wordIndex - Math.floor(wordIndex);
        if (!next || fraction === 0) return current;
        return {
            centerX: lerp(current.centerX, next.centerX, fraction),
            centerZ: current.centerZ,
            width: lerp(current.width, next.width, fraction),
        };
    }

    /** The line holding the word at wordIndex, as one box from its first to its last word. */
    lineBoxAtIndex(wordIndex: number): WordBox {
        const position = readingPositionOf(wordIndex);
        const line = this.lineAt(position);
        const last = line[line.length - 1];
        const startX = textStartX(position.side);
        const width = last ? last.centerX + last.width / 2 - startX : 0;
        return { centerX: startX + width / 2, centerZ: lineCenterZ(position.lineIndex), width };
    }

    /** Word index of the last word on the line holding wordIndex. */
    lineEndIndex(wordIndex: number): number {
        const wholeIndex = Math.floor(wordIndex);
        const lineEnd = wholeIndex - readingPositionOf(wholeIndex).wordIndex + WORDS_PER_LINE - 1;
        return Math.max(0, Math.min(lineEnd, this.words.length - 1));
    }

    /** How far (page units) the reading moves from the word at wordIndex to the next one
     * on its line; 0 on its last word. */
    wordPitchAt(wordIndex: number): number {
        const position = readingPositionOf(wordIndex);
        const line = this.lineAt(position);
        const current = line[position.wordIndex];
        const next = line[position.wordIndex + 1];
        return current && next ? next.centerX - next.width / 2 - (current.centerX - current.width / 2) : 0;
    }
}
