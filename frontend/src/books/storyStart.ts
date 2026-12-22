/** Port of the backend's story_start.py: where a book's story begins, past the front matter. */

export type TocEntry = { title: string; href: string; hasChildren: boolean };
export type SpineDocument = { name: string; heading: string; text: string };

const FRONT_MATTER_TITLES = [
  "(?:front |full |back )?cover(?: page| image)?",
  "(?:half[- ])?title(?: page)?",
  "copyrights?\\b.*|credits",
  "(?:table of )?contents?(?: page)?|table of \\w+(?: page)?|toc",
  "dedication|epigraph|acknowledge?ments?",
  "about (?:the )?(?:authors?|publishers?|this book)",
  "also by\\b.*|(?:by|from) the same author\\b.*|other (?:books|titles|works) by\\b.*",
  "praise|praise for\\b.*",
  "maps?|map of\\b.*",
  "colou?r (?:inserts?|gallery|plates|illustrations?)|gallery|illustrations?",
  "(?:book )?information|synopsis|blurb",
  "preface|foreword|introduction",
  "(?:a )?note (?:from|by) the author|authors?'?s? notes?|(?:a )?note to (?:the )?readers?",
  "translators?'?s? notes?",
  "(?:content |trigger )?warnings?|disclaimer|facts?",
  ".*\\btimeline|timeline\\b.*",
  "dramatis personae|cast of characters|(?:list of )?characters",
  "volume \\d+\\b.*|vol\\.? ?\\d+\\b.*",
  "titel(?:seite|blatt)?|umschlag|impressum|inhalt(?:sverzeichnis)?|widmung|motto",
  "danksagung|vorwort|geleitwort|einleitung|einführung",
  "über (?:den autor|die autorin|die autoren|das buch)",
  "karten?|personen(?:verzeichnis)?|glossar|zeittafel|zeitleiste|hinweis|triggerwarnung",
  "band \\d+\\b.*",
];
const FRONT_MATTER_TITLE_PATTERN = new RegExp(`^(?:${FRONT_MATTER_TITLES.join("|")})$`, "i");
const CHAPTER_LIKE_TITLE_PATTERN =
  /^(?:chapter|chap|ch|kapitel|prolog(?:ue)?|part|teil|book|buch|act|akt|arc|episode|ep|\d+|one|eins)\b/i;
const ROMAN_NUMERAL_TITLE_PATTERN = /^[IVXLCDM]+\b(?!')/;
const FRONT_MATTER_TEXT_PATTERN = /all rights reserved|\bisbn\b|archive of our own|©/i;
const MAX_FRONT_MATTER_WORDS = 400;
const MIN_STORY_WORDS = 50;
const MIN_CHAPTER_WORDS = 50;

const GUTENBERG_START_PATTERN = /^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$/im;
const GUTENBERG_END_PATTERN = /^\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$/im;
const CHAPTER_HEADING_LINE_PATTERN =
  /^[ \t]*(?:chapter|kapitel|prolog(?:ue)?|epilog(?:ue)?|[\p{L}\d_]+es[ \t]+kapitel)(?![\p{L}\d_])[^\n]{0,80}$/gimu;
const FIRST_CHAPTER_HEADING_PATTERN =
  /^[ \t]*(?:(?:chapter|kapitel)[ \t]+(?:1|one|i|eins)\b|erstes[ \t]+kapitel\b|prolog(?:ue)?\b)/i;

function wordCount(text: string): number {
  return text.split(/\s+/u).filter(Boolean).length;
}

function normalizedTitle(title: string): string {
  return title
    .replace(/[’‘]/g, "'")
    .replace(/[“”]/g, '"')
    .split(/\s+/u)
    .filter(Boolean)
    .join(" ")
    .replace(/^[ .:;,\-–—]+|[ .:;,\-–—]+$/g, "");
}

function isFrontMatterTitle(title: string): boolean {
  return FRONT_MATTER_TITLE_PATTERN.test(normalizedTitle(title));
}

function isChapterLikeTitle(title: string): boolean {
  const normalized = normalizedTitle(title);
  return CHAPTER_LIKE_TITLE_PATTERN.test(normalized) || ROMAN_NUMERAL_TITLE_PATTERN.test(normalized);
}

function isFrontMatterText(text: string): boolean {
  return wordCount(text) < MAX_FRONT_MATTER_WORDS && FRONT_MATTER_TEXT_PATTERN.test(text);
}

function decodePath(path: string): string {
  try {
    return decodeURIComponent(path);
  } catch {
    return path;
  }
}

/** Matches an href to a document on its trailing path, so "../Text/ch1.xhtml" resolves too. */
function documentIndexForHref(href: string, documents: SpineDocument[]): number {
  const parts = decodePath(href.split("#")[0])
    .split("/")
    .filter((part) => part !== "" && part !== "." && part !== "..");
  if (parts.length === 0) return -1;
  return documents.findIndex((document) => document.name.split("/").slice(-parts.length).join("/") === parts.join("/"));
}

function storyStartFromToc(toc: TocEntry[], documents: SpineDocument[]): number {
  for (const entry of toc) {
    const index = documentIndexForHref(entry.href, documents);
    if (index < 0) continue;
    if (isFrontMatterTitle(entry.title) || isFrontMatterText(documents[index].text)) continue;
    // A heading that only groups chapters is stepped into.
    if (!entry.hasChildren || isChapterLikeTitle(entry.title)) return index;
  }
  return -1;
}

function isStoryDocument({ heading, text }: SpineDocument): boolean {
  if (isFrontMatterTitle(heading) || isFrontMatterText(text)) return false;
  return isChapterLikeTitle(heading) || wordCount(text) >= MIN_STORY_WORDS;
}

/** Index of the document where the story begins, 0 when nothing qualifies. */
export function storyStartIndex(toc: TocEntry[], documents: SpineDocument[]): number {
  const fromToc = storyStartFromToc(toc, documents);
  return fromToc >= 0 ? fromToc : Math.max(0, documents.findIndex(isStoryDocument));
}

function withoutGutenbergFrame(text: string): string {
  const start = GUTENBERG_START_PATTERN.exec(text);
  const body = start ? text.slice(start.index + start[0].length) : text;
  const end = GUTENBERG_END_PATTERN.exec(body);
  return end ? body.slice(0, end.index) : body;
}

/** The story of a plain-text book, from its first chapter heading followed by prose. */
export function plainTextStory(rawText: string): string {
  const text = withoutGutenbergFrame(rawText.replace(/\r\n?/g, "\n"));
  const headings = [...text.matchAll(CHAPTER_HEADING_LINE_PATTERN)];
  const first = headings.find((heading, position) => {
    const sectionEnd = headings[position + 1]?.index ?? text.length;
    return (
      FIRST_CHAPTER_HEADING_PATTERN.test(heading[0]) &&
      wordCount(text.slice(heading.index + heading[0].length, sectionEnd)) >= MIN_CHAPTER_WORDS
    );
  });
  return first ? text.slice(first.index) : text;
}
