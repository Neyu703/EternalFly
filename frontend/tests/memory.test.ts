import assert from "node:assert/strict";
import { test } from "node:test";
import { chapterIndexAt, findChapterStarts } from "../src/sim/chapters.ts";
import { BookMemory } from "../src/sim/memory.ts";
import { bookKeyOf, loadMemory, saveMemory } from "../src/sim/memoryStore.ts";
import { tokenizeText, valenceAt } from "../src/sim/text.ts";

const filler = (prefix: string, count: number) => Array.from({ length: count }, (_, index) => `${prefix}${index}`);

function readAll(memory: BookMemory, words: string[], valences: Record<string, number> = {}, chapter = -1): void {
  for (const word of words) memory.read(word, valences[word] ?? 0, valences[word] ?? 0, chapter);
}

test("chapter headings are found, a table of contents is not", () => {
  const tokens = ["chapter", "1", "chapter", "2", ...filler("a", 30), "chapter", "iv", ...filler("b", 30), "a", "chapter", "of"];
  const starts = findChapterStarts(tokens);
  assert.deepEqual(starts, [2, 34]);
  assert.deepEqual([0, 2, 33, 34, 70].map((index) => chapterIndexAt(starts, index)), [-1, 0, 0, 1, 1]);
});

test("a negation turns a word's valence around", () => {
  const lexicon = new Map([["good", 0.5]]);
  assert.equal(valenceAt(tokenizeText("a good day"), 1, lexicon), 0.5);
  assert.ok(valenceAt(tokenizeText("not very good"), 2, lexicon) < 0);
  assert.ok(valenceAt(tokenizeText("it isn’t good"), 2, lexicon) < 0);
  assert.equal(valenceAt(tokenizeText("plain"), 0, lexicon), 0);
});

test("words before a feeling take it on, against the book's usual tone", () => {
  const memory = new BookMemory();
  const valences = { joy: 0.8, death: -0.8 };
  for (let round = 0; round < 8; round++) {
    readAll(memory, ["lamb", "joy", ...filler("gap", 30), "shark", "death", ...filler("pause", 30)], valences);
  }
  assert.ok(memory.associationOf("lamb") > 0.2);
  assert.ok(memory.associationOf("shark") < -0.2);
  assert.equal(memory.associationOf("unheard"), 0);
  const report = memory.report();
  assert.equal(report.favourites[0].word, "lamb");
  assert.equal(report.dreads[0].word, "shark");
  memory.clearShortTerm();
  assert.equal(memory.sceneMood, 0);
  assert.ok(memory.associationOf("shark") < 0);
});

test("a chapter that reads like an earlier one is recognised", () => {
  const memory = new BookMemory();
  const sea = filler("sea", 160);
  readAll(memory, sea, {}, 0);
  readAll(memory, filler("land", 160), {}, 1);
  readAll(memory, filler("town", 160), {}, 2);
  assert.equal(memory.report().resembles, null);
  readAll(memory, sea, {}, 3);
  assert.deepEqual([memory.report().chapter, memory.report().resembles], [4, 1]);
});

/** Just enough of IndexedDB for one object store. */
function fakeIndexedDb(values: Map<string, unknown>, fails: boolean): IDBFactory {
  const later = (callback: () => void) => queueMicrotask(callback);
  return {
    open() {
      const request: Record<string, any> = {};
      request.result = {
        createObjectStore: () => undefined,
        close: () => undefined,
        transaction() {
          const transaction: Record<string, any> = {
            objectStore: () => ({
              get: (key: string) => ({ result: values.get(key) }),
              put: (value: unknown, key: string) => ({ result: values.set(key, structuredClone(value)) && key }),
            }),
          };
          later(() => (fails ? transaction.onabort() : transaction.oncomplete()));
          return transaction;
        },
      };
      later(() => {
        request.onupgradeneeded?.();
        request.onsuccess();
      });
      return request;
    },
  } as unknown as IDBFactory;
}

test("a book's memory survives saving and loading", async () => {
  globalThis.indexedDB = fakeIndexedDb(new Map(), false);
  const memory = new BookMemory();
  readAll(memory, ["whale"]);
  const key = bookKeyOf(["whale"]);
  assert.notEqual(key, bookKeyOf(["ship"]));
  await saveMemory(key, memory.data);
  assert.equal((await loadMemory(key)).words.get("whale")?.count, 1);
  assert.equal((await loadMemory("other")).words.size, 0);
});

test("without working storage the fly starts blank and reading goes on", async (context) => {
  globalThis.indexedDB = fakeIndexedDb(new Map(), true);
  const warn = context.mock.method(console, "warn", () => undefined);
  assert.equal((await loadMemory("any")).words.size, 0);
  await saveMemory("any", new BookMemory().data);
  assert.equal(warn.mock.callCount(), 1);
});
