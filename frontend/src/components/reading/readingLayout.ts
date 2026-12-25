/** Where each word the fly reads sits on the open book, in the book model's own frame:
 * x runs across the spread (spine at 0, left page negative), z runs from a page's top
 * edge (far from the camera, negative) to its bottom edge, y is up. The book is set like
 * print: lines are broken where the next word no longer fits and justified, a fixed number
 * to a page, so that each word has one place and the fly visibly moves along lines, changes
 * pages and turns them as wordsRead grows. */

import { clamp, lerp } from "../../utils/math.ts";

export const LINES_PER_PAGE = 30;
export const LINES_PER_SPREAD = LINES_PER_PAGE * 2;

export type PageSide = "left" | "right";

/** Text block of one page, measured from the spine outward (|x|) and top to bottom (z). */
export const TEXT_INNER_X = 0.028;
export const TEXT_OUTER_X = 0.31;
export const TEXT_TOP_Z = -0.235;
export const TEXT_BOTTOM_Z = 0.235;
export const TEXT_WIDTH_X = TEXT_OUTER_X - TEXT_INNER_X;
/** A page's outer edge (|x|): the page runs from the spine at 0 out to here. */
export const PAGE_OUTER_X = 0.4;
export const LINE_SPACING_Z = (TEXT_BOTTOM_Z - TEXT_TOP_Z) / LINES_PER_PAGE;
/** Font size in page units. */
export const FONT_SIZE = 0.0125;

// A line whose spaces would have to grow beyond this many times their normal width to fill
// it stays ragged instead.
const MAX_SPACE_STRETCH = 3;
// Stands in until there is a book to take the figure from.
const EMPTY_BOOK_WORDS_PER_SPREAD = 500;
const LINE_CACHE_LIMIT = 256;

/** One word's rectangle on the page surface. */
export type WordBox = { centerX: number; centerZ: number; width: number };

/** A word as it is printed: where, and what it says. */
export type PrintedWord = WordBox & { text: string };

/** The width of a text in ems, i.e. at font size 1. */
export type MeasureText = (text: string) => number;

/** A word's place in the spread sequence. */
export type ReadingPosition = { spreadIndex: number; side: PageSide; lineIndex: number; wordIndex: number };

/** Left edge (lowest x) of a page's text block; text always flows toward +x. */
export function textStartX(side: PageSide): number {
    return side === "left" ? -TEXT_OUTER_X : TEXT_INNER_X;
}

/** Depth (z) of the middle of a page's lineIndex-th line. */
function lineCenterZ(lineIndex: number): number {
    return TEXT_TOP_Z + (lineIndex + 0.5) * LINE_SPACING_Z;
}

/** One book set on the pages: justified lines of its real words, like print. */
export class BookLayout {
    /** How many words a spread of this book holds on average. */
    readonly wordsPerSpread: number;
    private readonly words: readonly string[];
    private readonly widthOf: (word: string) => number;
    private readonly spaceWidth: number;
    /** Index of each line's first word. */
    private readonly lineStarts: number[];
    private readonly lines = new Map<number, PrintedWord[]>();

    constructor(words: readonly string[], measure: MeasureText) {
        this.words = words;
        // A book repeats its words, so each is measured once.
        const widths = new Map<string, number>();
        this.widthOf = (word) => {
            let width = widths.get(word);
            if (width === undefined) {
                width = Math.min(measure(word) * FONT_SIZE, TEXT_WIDTH_X);
                widths.set(word, width);
            }
            return width;
        };
        this.spaceWidth = measure(" ") * FONT_SIZE;
        this.lineStarts = this.breakLines();
        this.wordsPerSpread = words.length
            ? (words.length / this.lineStarts.length) * LINES_PER_SPREAD
            : EMPTY_BOOK_WORDS_PER_SPREAD;
    }

    private breakLines(): number[] {
        const starts: number[] = [];
        let used = Infinity;
        this.words.forEach((word, index) => {
            const width = this.widthOf(word);
            if (used + this.spaceWidth + width > TEXT_WIDTH_X) {
                starts.push(index);
                used = width;
            } else used += this.spaceWidth + width;
        });
        return starts;
    }

    /** The number (counted through the whole book) of the line holding a word. */
    private lineNumberOf(wordIndex: number): number {
        let low = 0;
        let high = this.lineStarts.length - 1;
        while (low < high) {
            const middle = Math.ceil((low + high) / 2);
            if (this.lineStarts[middle] <= wordIndex) low = middle;
            else high = middle - 1;
        }
        return low;
    }

    /** Maps the count of words read so far onto the spread, page, line and word being read;
     * past the end of the book it stays on the last word. */
    positionOf(wordsRead: number): ReadingPosition {
        const index = clamp(Math.floor(wordsRead), 0, Math.max(0, this.words.length - 1));
        const lineNumber = this.lineNumberOf(index);
        const lineInSpread = lineNumber % LINES_PER_SPREAD;
        return {
            spreadIndex: Math.floor(lineNumber / LINES_PER_SPREAD),
            side: lineInSpread < LINES_PER_PAGE ? "left" : "right",
            lineIndex: lineInSpread % LINES_PER_PAGE,
            wordIndex: index - (this.lineStarts[lineNumber] ?? 0),
        };
    }

    /** The words printed on a page's lineIndex-th line; none past the end of the book. */
    lineWords(spreadIndex: number, side: PageSide, lineIndex: number): PrintedWord[] {
        const lineNumber = spreadIndex * LINES_PER_SPREAD + (side === "left" ? 0 : LINES_PER_PAGE) + lineIndex;
        let line = this.lines.get(lineNumber);
        if (!line) {
            line = this.setLine(lineNumber, side, lineCenterZ(lineIndex));
            if (this.lines.size >= LINE_CACHE_LIMIT) this.lines.clear();
            this.lines.set(lineNumber, line);
        }
        return line;
    }

    /** Places one line's words across the text block. */
    private setLine(lineNumber: number, side: PageSide, centerZ: number): PrintedWord[] {
        const start = this.lineStarts[lineNumber];
        if (start === undefined) return [];
        const texts = this.words.slice(start, this.lineStarts[lineNumber + 1] ?? this.words.length);
        const widths = texts.map(this.widthOf);
        const total = widths.reduce((sum, width) => sum + width, 0);
        const justified = (TEXT_WIDTH_X - total) / (texts.length - 1);
        const isLast = lineNumber === this.lineStarts.length - 1;
        const spacing = !isLast && justified <= this.spaceWidth * MAX_SPACE_STRETCH ? justified : this.spaceWidth;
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
        const position = this.positionOf(wordIndex);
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
        const position = this.positionOf(wordIndex);
        const line = this.lineAt(position);
        const last = line[line.length - 1];
        const startX = textStartX(position.side);
        const width = last ? last.centerX + last.width / 2 - startX : 0;
        return { centerX: startX + width / 2, centerZ: lineCenterZ(position.lineIndex), width };
    }

    /** Word index of the last word on the line holding wordIndex. */
    lineEndIndex(wordIndex: number): number {
        const lineNumber = this.lineNumberOf(Math.min(Math.floor(wordIndex), this.words.length - 1));
        return Math.max(0, (this.lineStarts[lineNumber + 1] ?? this.words.length) - 1);
    }

    /** How far (page units) the reading moves from the word at wordIndex to the next one
     * on its line; 0 on its last word. */
    wordPitchAt(wordIndex: number): number {
        const position = this.positionOf(wordIndex);
        const line = this.lineAt(position);
        const current = line[position.wordIndex];
        const next = line[position.wordIndex + 1];
        return current && next ? next.centerX - next.width / 2 - (current.centerX - current.width / 2) : 0;
    }
}
