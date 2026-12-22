import assert from "node:assert/strict";
import { test } from "node:test";
import { parseBundle, type Connectome } from "../src/sim/bundle.ts";
import { BookMemory } from "../src/sim/memory.ts";
import { LifNetwork } from "../src/sim/network.ts";
import { RollingAverage } from "../src/sim/rollingAverage.ts";
import { ReadingSession } from "../src/sim/session.ts";
import { fillTokenNoise, parseLexicon, tokenizeText } from "../src/sim/text.ts";

/** A bundle as backend/eternalfly/web_export.py writes it, uncompressed. */
function bundleOf(header: object, arrays: Record<string, Uint8Array | Int16Array | Uint32Array | Float32Array>): ArrayBuffer {
  const sections: Record<string, object> = {};
  let size = 0;
  for (const [name, array] of Object.entries(arrays)) {
    size = Math.ceil(size / 4) * 4;
    const dtype = array.constructor.name.replace("Array", "").toLowerCase();
    sections[name] = { dtype, offset: size, length: array.length };
    size += array.byteLength;
  }
  let json = JSON.stringify({ ...header, sections });
  json = json.padEnd(Math.ceil(json.length / 4) * 4, " ");
  const bytes = new Uint8Array(4 + json.length + size);
  new DataView(bytes.buffer).setUint32(0, json.length, true);
  bytes.set(new TextEncoder().encode(json), 4);
  Object.entries(arrays).forEach(([name, array]) => {
    const { offset } = sections[name] as { offset: number };
    bytes.set(new Uint8Array(array.buffer), 4 + json.length + offset);
  });
  return bytes.buffer;
}

// Neuron 0 excites neurons 1 and 3; four one-neuron pools.
function tinyConnectome(): Connectome {
  return parseBundle(
    bundleOf(
      { neuronCount: 4, regionNames: ["EB"], poolNames: ["sensory_input", "valence_positive", "valence_negative", "arousal_input"] },
      {
        adjacencyColumnStarts: new Uint32Array([0, 2, 2, 2, 2]),
        adjacencyRowDeltas: new Uint32Array([1, 2]),
        adjacencyWeights: new Int16Array([200, 200]),
        regionColumnStarts: new Uint32Array([0, 1, 1, 1, 1]),
        regionRows: new Uint8Array([0]),
        regionWeights: new Float32Array([1]),
        pool_sensory_input: new Uint32Array([0]),
        pool_valence_positive: new Uint32Array([1]),
        pool_valence_negative: new Uint32Array([2]),
        pool_arousal_input: new Uint32Array([3]),
      },
    ),
  );
}

const LEXICON = parseLexicon("good\t4.0\t0\t[]\nbad\t-4.0\t0\t[]\n");

function sessionOver(text: string): ReadingSession {
  return new ReadingSession({ connectome: tinyConnectome(), tokens: tokenizeText(text), lexicon: LEXICON, noiseHalfWidth: 0 });
}

test("parseBundle decodes row deltas into targets", () => {
  assert.deepEqual([...tinyConnectome().targets], [1, 3]);
});

test("parseBundle rejects a missing section", () => {
  assert.throws(() => parseBundle(bundleOf({ poolNames: [] }, {})), /adjacencyColumnStarts/);
});

test("a spike reaches its targets one step later, then the neuron is refractory", () => {
  const network = new LifNetwork(tinyConnectome());
  network.externalInput[0] = 30;
  network.step();
  assert.deepEqual([...network.spikes], [1, 0, 0, 0]);
  network.step();
  assert.deepEqual([...network.spikes], [0, 1, 0, 1]);
  assert.equal(network.spikeCount, 2);
});

test("tokenizeText lowercases and strips punctuation", () => {
  assert.deepEqual(tokenizeText('  "Hello," she said -- I\'m here. '), ["hello", "she", "said", "i'm", "here"]);
});

test("token noise is reproducible and differs between words", () => {
  const [first, second, other] = [new Float32Array(8), new Float32Array(8), new Float32Array(8)];
  fillTokenNoise(first, "cat", 42);
  fillTokenNoise(second, "cat", 42);
  fillTokenNoise(other, "dog", 42);
  assert.deepEqual(first, second);
  assert.notDeepEqual(first, other);
  assert.ok(first.every((value) => value >= -1 && value < 1));
});

test("RollingAverage only covers its window", () => {
  const average = new RollingAverage(2);
  assert.deepEqual([average.update(2), average.update(4), average.update(8)], [2, 3, 6]);
});

test("a good word drives reward, a bad word aversion", () => {
  const tickTwice = (text: string) => {
    const session = sessionOver(text);
    session.tick();
    return session.tick();
  };
  assert.ok(tickTwice("good").emotions.reward > 0);
  assert.equal(tickTwice("good").emotions.aversion, 0);
  assert.ok(tickTwice("bad").emotions.aversion > 0);
});

test("a book is read word by word to its end", () => {
  const session = sessionOver("good bad");
  const ticks = Array.from({ length: 21 }, () => session.tick());
  assert.equal(ticks[0].currentWord, "good");
  assert.equal(ticks[10].currentWord, "bad");
  assert.equal(ticks[20].bookFinished, true);
  assert.equal(ticks[20].currentWord, null);
  assert.equal(ticks[20].pageProgress, 1);
});

test("pause repeats the last tick, restart returns to the first word", () => {
  const session = sessionOver("good bad");
  const first = session.tick();
  session.setPaused(true);
  assert.equal(session.tick(), first);
  session.setPaused(false);
  session.restart();
  assert.equal(session.tick().wordsRead, 1);
});

test("a faster pace shortens words, then skips several per tick", () => {
  const session = sessionOver("a b c d e f g h i j");
  session.setWordsPerMinute(1200);
  assert.equal(session.tick().currentWord, "a");
  assert.equal(session.tick().currentWord, "b");
  session.setWordsPerMinute(2400);
  assert.equal(session.tick().currentWord, "d");
  session.setWordsPerMinute(-1);
  assert.equal(session.tick().currentWord, "f");
});

test("an empty book is refused", () => {
  assert.throws(() => sessionOver("good").loadTokens([]), /no readable words/);
});

test("the fly gets bored once engagement stays below the threshold", () => {
  const connectome = tinyConnectome();
  // A silent network reads as engagement 0.25 (neutral rating, no arousal).
  connectome.config = { ...connectome.config, engagementThreshold: 0.3, contextWordCount: 2 };
  const session = new ReadingSession({ connectome, tokens: tokenizeText("a b c"), lexicon: LEXICON, noiseHalfWidth: 0 });
  const bored = Array.from({ length: 21 }, () => session.tick().wantsNewBook);
  assert.equal(bored.indexOf(true), 20);
});

test("reading resumes where it stopped, and forgetting keeps the place", () => {
  const session = sessionOver("good bad good");
  for (let tick = 0; tick < 11; tick++) session.tick();
  const memory = new BookMemory(session.memoryData);
  const resumed = new ReadingSession({ connectome: tinyConnectome(), tokens: tokenizeText("good bad good"), lexicon: LEXICON, memory });
  assert.equal(resumed.tick().currentWord, "bad");
  resumed.forget();
  const tick = resumed.tick();
  assert.equal(tick.currentWord, "bad");
  assert.equal(tick.memory.knownWords, 0);
  resumed.restart();
  assert.equal(resumed.tick().currentWord, "good");
});
