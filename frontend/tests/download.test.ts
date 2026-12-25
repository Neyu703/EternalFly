import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { gzipSync } from "node:zlib";
import { downloadBundle } from "../src/sim/bundle.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

function answerWith(response: () => Promise<Response>): void {
  globalThis.fetch = response;
}

const INTERRUPTED = "The connectome download was interrupted. Check your connection.";

test("downloadBundle unpacks the file and reports the bytes received", async () => {
  const compressed = new Uint8Array(gzipSync("connectome"));
  answerWith(async () => new Response(compressed, { headers: { "content-length": String(compressed.length) } }));
  const reports: [number, number][] = [];
  const buffer = await downloadBundle("x", (loaded, total) => reports.push([loaded, total]));
  assert.equal(new TextDecoder().decode(buffer), "connectome");
  assert.deepEqual(reports.at(-1), [compressed.length, compressed.length]);
});

test("downloadBundle names the status of an HTTP error", async () => {
  answerWith(async () => new Response("missing", { status: 404 }));
  await assert.rejects(downloadBundle("x", () => {}), { message: "Connectome download failed (404)" });
});

test("downloadBundle explains a request that never got through", async () => {
  const cause = new TypeError("Failed to fetch");
  answerWith(() => Promise.reject(cause));
  await assert.rejects(downloadBundle("x", () => {}), { message: INTERRUPTED, cause });
});

test("downloadBundle explains a download that broke off", async () => {
  const cause = new TypeError("network error");
  answerWith(async () => new Response(new ReadableStream({ start: (controller) => controller.error(cause) })));
  await assert.rejects(downloadBundle("x", () => {}), { message: INTERRUPTED });
});
