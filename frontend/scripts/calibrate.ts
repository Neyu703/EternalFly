/** Measures the resting and peak spike rates of the fly's three emotion populations on the
 * real connectome (frontend/public/data/connectome.bin), prints them as the CALIBRATIONS
 * block of src/sim/config.ts and checks what the calibrated emotions show for neutral,
 * positive, negative and mixed passages. Re-run whenever the data, lexicon or input weights
 * change: `npm run calibrate`, optionally with a valence weight as argument. */
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { parseBundle, type Connectome } from "../src/sim/bundle.ts";
import type { PoolCalibration } from "../src/sim/config.ts";
import { ReadingSession } from "../src/sim/session.ts";
import { parseLexicon, tokenizeText } from "../src/sim/text.ts";

const EMOTIONS = ["reward", "aversion", "arousal"] as const;
type Emotions = Record<(typeof EMOTIONS)[number], number>;

const POSITIVE_TEXT = (
  "The knight smiled warmly as sunlight filled the garden. Everyone laughed and " +
  "celebrated the wonderful, joyful morning together, full of hope and delight. "
).repeat(6);
const NEGATIVE_TEXT = (
  "The knight wept bitterly as darkness filled the ruined garden. Everyone screamed " +
  "in terror at the horrible, miserable morning, full of dread and despair. "
).repeat(6);
const NEUTRAL_TEXT = (
  "The knight walked across the garden. The table had four chairs and a lamp. " +
  "The road continued past the bridge toward the old wooden mill building. "
).repeat(6);
const MIXED_TEXT = (
  "The knight smiled warmly at the wonderful feast, then screamed in terror as the horrible fire spread. "
).repeat(8);
// The most strongly charged text there is: every word at the lexicon's extreme.
const PEAK_POSITIVE_TEXT = "wonderful ".repeat(80);
const PEAK_NEGATIVE_TEXT = "horrible ".repeat(80);

// Words read before measuring, so the network has settled into its ongoing activity.
const SETTLING_WORD_COUNT = 30;

function buildSession(connectome: Connectome): ReadingSession {
  const lexiconText = readFileSync(new URL("../src/sim/vader_lexicon.txt", import.meta.url), "utf-8");
  return new ReadingSession({ connectome, tokens: tokenizeText(NEUTRAL_TEXT), lexicon: parseLexicon(lexiconText) });
}

/** The emotions while reading text, averaged over every tick after the settling words. */
function meanEmotions(session: ReadingSession, ticksPerWord: number, text: string): Emotions {
  const tokens = tokenizeText(text);
  session.loadTokens(tokens);
  const ticks = Array.from({ length: tokens.length * ticksPerWord }, () => session.tick());
  const measured = ticks.slice(SETTLING_WORD_COUNT * ticksPerWord);
  const mean = (name: string) => measured.reduce((sum, tick) => sum + tick.emotions[name], 0) / measured.length;
  return { reward: mean("reward"), aversion: mean("aversion"), arousal: mean("arousal") };
}

function measureCalibrations(connectome: Connectome): Record<string, PoolCalibration> {
  // Identity calibrations read the smoothed raw population rates straight out of the emotions.
  const identity = { restingRate: 0, peakRate: 1 };
  const config = { ...connectome.config, calibrations: { reward: identity, aversion: identity, arousal: identity } };
  const session = buildSession({ ...connectome, config });
  const read = (text: string) => meanEmotions(session, config.ticksPerWord, text);
  read(NEUTRAL_TEXT); // settle the freshly started network
  const resting = read(NEUTRAL_TEXT);
  const positive = read(PEAK_POSITIVE_TEXT);
  read(NEUTRAL_TEXT); // let the reward response decay again
  const negative = read(PEAK_NEGATIVE_TEXT);
  const peak: Emotions = {
    reward: positive.reward,
    aversion: negative.aversion,
    arousal: Math.max(positive.arousal, negative.arousal),
  };
  return Object.fromEntries(EMOTIONS.map((name) => [name, { restingRate: resting[name], peakRate: peak[name] }]));
}

function main(): void {
  const file = readFileSync(new URL("../public/data/connectome.bin", import.meta.url));
  const loaded = parseBundle(new Uint8Array(gunzipSync(file)).buffer);
  const valenceWeight = Number(process.argv[2] ?? loaded.config.valenceWeight);
  const connectome = { ...loaded, config: { ...loaded.config, valenceWeight } };

  const calibrations = measureCalibrations(connectome);
  console.log("const CALIBRATIONS = {");
  for (const [name, { restingRate, peakRate }] of Object.entries(calibrations)) {
    console.log(`  ${name}: { restingRate: ${restingRate.toFixed(4)}, peakRate: ${peakRate.toFixed(4)} },`);
  }
  console.log("};");

  const session = buildSession({ ...connectome, config: { ...connectome.config, calibrations: calibrations as typeof connectome.config.calibrations } });
  const read = (text: string) => meanEmotions(session, connectome.config.ticksPerWord, text);
  read(NEUTRAL_TEXT); // settle the freshly started network
  const passages = [
    ["neutral", NEUTRAL_TEXT],
    ["positive", POSITIVE_TEXT],
    ["neutral", NEUTRAL_TEXT],
    ["negative", NEGATIVE_TEXT],
    ["neutral", NEUTRAL_TEXT],
    ["mixed", MIXED_TEXT],
  ];
  for (const [label, text] of passages) {
    const emotions = read(text);
    console.log(`${label.padEnd(9)} ${EMOTIONS.map((name) => `${name} ${emotions[name].toFixed(2)}`).join("  ")}`);
  }
}

main();
