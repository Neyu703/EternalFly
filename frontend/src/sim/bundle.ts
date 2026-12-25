/** Reads the file written by backend/eternalfly/web_export.py (see there for the layout). */

import { MODEL_CONFIG, type ModelConfig } from "./config.ts";

/** What the data file itself says about the network. */
export type ConnectomeShape = { neuronCount: number; regionNames: string[]; poolNames: string[] };

export type Connectome = {
  config: ModelConfig & ConnectomeShape;
  columnStarts: Uint32Array;
  targets: Uint32Array;
  weights: Int16Array;
  regionColumnStarts: Uint32Array;
  regionRows: Uint8Array;
  regionWeights: Float32Array;
  pools: Record<string, Uint32Array>;
};

type Section = { dtype: string; offset: number; length: number };

const ARRAY_TYPES = {
  uint8: Uint8Array,
  int16: Int16Array,
  uint32: Uint32Array,
  float32: Float32Array,
};

/** Turns each column's row differences back into absolute target rows, in place. */
function decodeRowDeltas(columnStarts: Uint32Array, deltas: Uint32Array): Uint32Array {
  for (let column = 0; column < columnStarts.length - 1; column++) {
    for (let entry = columnStarts[column] + 1; entry < columnStarts[column + 1]; entry++) {
      deltas[entry] += deltas[entry - 1];
    }
  }
  return deltas;
}

/** Parses the uncompressed bundle; the arrays are views into buffer. */
export function parseBundle(buffer: ArrayBuffer): Connectome {
  const headerLength = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength))) as ConnectomeShape & {
    sections: Record<string, Section>;
  };
  const { sections, ...shape } = header;
  const config = { ...MODEL_CONFIG, ...shape };
  const dataStart = 4 + headerLength;

  function read<Name extends keyof typeof ARRAY_TYPES>(name: string, dtype: Name): InstanceType<(typeof ARRAY_TYPES)[Name]> {
    const section = sections[name];
    if (section?.dtype !== dtype) throw new Error(`Connectome data: section ${name} is missing or not ${dtype}`);
    return new ARRAY_TYPES[dtype](buffer, dataStart + section.offset, section.length) as InstanceType<
      (typeof ARRAY_TYPES)[Name]
    >;
  }

  const columnStarts = read("adjacencyColumnStarts", "uint32");
  return {
    config,
    columnStarts,
    targets: decodeRowDeltas(columnStarts, read("adjacencyRowDeltas", "uint32")),
    weights: read("adjacencyWeights", "int16"),
    regionColumnStarts: read("regionColumnStarts", "uint32"),
    regionRows: read("regionRows", "uint8"),
    regionWeights: read("regionWeights", "float32"),
    pools: Object.fromEntries(config.poolNames.map((name) => [name, read(`pool_${name}`, "uint32")])),
  };
}

/** Downloads and decompresses the bundle, reporting the compressed bytes received so far
 * (totalBytes is 0 when the server doesn't say). */
export async function downloadBundle(
  url: string,
  onProgress: (loadedBytes: number, totalBytes: number) => void,
): Promise<ArrayBuffer> {
  const interrupted = (cause: unknown): never => {
    throw new Error("The connectome download was interrupted. Check your connection.", { cause });
  };
  const response = await fetch(url).catch(interrupted);
  if (!response.ok || !response.body) throw new Error(`Connectome download failed (${response.status})`);
  const totalBytes = Number(response.headers.get("content-length") ?? 0);
  let loadedBytes = 0;
  const counter = new TransformStream<Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>>({
    transform(chunk, controller) {
      loadedBytes += chunk.byteLength;
      onProgress(loadedBytes, totalBytes);
      controller.enqueue(chunk);
    },
  });
  const body = response.body.pipeThrough(counter).pipeThrough(new DecompressionStream("gzip"));
  return new Response(body).arrayBuffer().catch(interrupted);
}
