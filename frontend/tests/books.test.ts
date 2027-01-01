import assert from "node:assert/strict";
import { test } from "node:test";
import { deflateRawSync } from "node:zlib";
import { filterBooks, libraryBooksOf } from "../src/books/library.ts";
import { plainTextStory, storyStartIndex } from "../src/books/storyStart.ts";
import { openZip } from "../src/books/zip.ts";

const PROSE = "word ".repeat(60);

/** A ZIP with one stored or deflated entry per file (checksums left empty). */
function zipOf(files: Record<string, string>, method: 0 | 8): ArrayBuffer {
  const local: Buffer[] = [];
  const directory: Buffer[] = [];
  let offset = 0;
  for (const [name, content] of Object.entries(files)) {
    const data = method === 8 ? deflateRawSync(content) : Buffer.from(content);
    const header = Buffer.alloc(30);
    header.writeUInt16LE(name.length, 26);
    const entry = Buffer.alloc(46);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(method, 10);
    entry.writeUInt32LE(data.length, 20);
    entry.writeUInt16LE(name.length, 28);
    entry.writeUInt32LE(offset, 42);
    local.push(header, Buffer.from(name), data);
    directory.push(entry, Buffer.from(name));
    offset += 30 + name.length + data.length;
  }
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(Object.keys(files).length, 10);
  end.writeUInt32LE(offset, 16);
  return new Uint8Array(Buffer.concat([...local, ...directory, end])).buffer;
}

for (const method of [0, 8] as const) {
  test(`openZip reads entries stored with method ${method}`, async () => {
    const archive = openZip(zipOf({ "a.txt": "first", "b/c.txt": "second" }, method));
    assert.equal(new TextDecoder().decode(await archive.get("b/c.txt")!()), "second");
  });
}

test("openZip rejects other files", () => {
  assert.throws(() => openZip(new TextEncoder().encode("not a zip archive at all").buffer), /ZIP/);
});

test("plain text starts at the first chapter with prose, without the Gutenberg frame", () => {
  const text = [
    "license",
    "*** START OF THE PROJECT GUTENBERG EBOOK X ***",
    "Contents",
    "Chapter 1",
    "Chapter 2",
    "Chapter 1",
    PROSE,
    "*** END OF THE PROJECT GUTENBERG EBOOK X ***",
    "more license",
  ].join("\r\n");
  const story = plainTextStory(text);
  assert.ok(story.startsWith("Chapter 1\nword"));
  assert.ok(!story.includes("license"));
});

test("plain text without chapters is read whole", () => {
  assert.equal(plainTextStory("just words"), "just words");
});

test("the story starts at the first table-of-contents entry that is not front matter", () => {
  const documents = [
    { name: "cover.xhtml", heading: "", text: "cover" },
    { name: "Text/ch1.xhtml", heading: "", text: "story" },
  ];
  const toc = [
    { title: "Cover", href: "cover.xhtml", hasChildren: false },
    { title: "Kapitel 1", href: "../Text/ch1.xhtml#start", hasChildren: false },
  ];
  assert.equal(storyStartIndex(toc, documents), 1);
});

test("without a table of contents the first long or chapter document starts the story", () => {
  const documents = [
    { name: "a", heading: "Copyright", text: PROSE },
    { name: "b", heading: "", text: "short" },
    { name: "c", heading: "Prologue", text: "short" },
  ];
  assert.equal(storyStartIndex([], documents), 2);
  assert.equal(storyStartIndex([], documents.slice(0, 2)), 0);
});

test("a Calibre library lists each book once, as its EPUB, with its author", () => {
  const books = libraryBooksOf([
    "Lib/Jane Doe/Zebra (2)/zebra.txt",
    "Lib/Jane Doe/Apple (1)/apple.txt",
    "Lib/Jane Doe/Apple (1)/apple.epub",
    "Lib/Jane Doe/Apple (1)/cover.jpg",
    "Lib/metadata.db",
    "Loose/story.TXT",
  ]);
  assert.deepEqual(books, [
    { filePath: "Lib/Jane Doe/Apple (1)/apple.epub", title: "Apple", author: "Jane Doe" },
    { filePath: "Loose/story.TXT", title: "story.TXT" },
    { filePath: "Lib/Jane Doe/Zebra (2)/zebra.txt", title: "Zebra", author: "Jane Doe" },
  ]);
});

test("the search matches every word in title or author, whatever the case", () => {
  const books = [
    { filePath: "a", title: "Moby Dick", author: "Herman Melville" },
    { filePath: "b", title: "Walden.txt" },
  ];
  assert.deepEqual(filterBooks(books, ""), books);
  assert.deepEqual(filterBooks(books, "  MELVILLE moby "), [books[0]]);
  assert.deepEqual(filterBooks(books, "walden"), [books[1]]);
  assert.deepEqual(filterBooks(books, "moby walden"), []);
});
