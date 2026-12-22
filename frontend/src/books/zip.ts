/** A minimal ZIP reader for EPUBs: stored and deflated entries, no ZIP64 or encryption. */

const END_OF_DIRECTORY_SIGNATURE = 0x06054b50;
const DIRECTORY_ENTRY_SIGNATURE = 0x02014b50;
const END_OF_DIRECTORY_SIZE = 22;
const DIRECTORY_ENTRY_SIZE = 46;
const LOCAL_HEADER_SIZE = 30;
const STORED = 0;
const DEFLATED = 8;

export type ZipArchive = Map<string, () => Promise<Uint8Array<ArrayBuffer>>>;

async function inflate(data: Uint8Array<ArrayBuffer>): Promise<Uint8Array<ArrayBuffer>> {
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function findEndOfDirectory(view: DataView): number {
  // The record is followed only by an optional comment of at most 65535 bytes.
  const lowest = Math.max(0, view.byteLength - END_OF_DIRECTORY_SIZE - 0xffff);
  for (let offset = view.byteLength - END_OF_DIRECTORY_SIZE; offset >= lowest; offset--) {
    if (view.getUint32(offset, true) === END_OF_DIRECTORY_SIGNATURE) return offset;
  }
  throw new Error("Not a ZIP archive.");
}

/** Lists the archive's entries; each is read (and inflated) only when called. */
export function openZip(buffer: ArrayBuffer): ZipArchive {
  const view = new DataView(buffer);
  const end = findEndOfDirectory(view);
  const entryCount = view.getUint16(end + 10, true);
  let offset = view.getUint32(end + 16, true);
  const archive: ZipArchive = new Map();

  for (let entry = 0; entry < entryCount; entry++) {
    if (view.getUint32(offset, true) !== DIRECTORY_ENTRY_SIGNATURE) throw new Error("Damaged ZIP archive.");
    const method = view.getUint16(offset + 10, true);
    const compressedSize = view.getUint32(offset + 20, true);
    const nameLength = view.getUint16(offset + 28, true);
    const extraLength = view.getUint16(offset + 30, true);
    const commentLength = view.getUint16(offset + 32, true);
    const localOffset = view.getUint32(offset + 42, true);
    const name = new TextDecoder().decode(new Uint8Array(buffer, offset + DIRECTORY_ENTRY_SIZE, nameLength));

    archive.set(name, async () => {
      const dataStart =
        localOffset + LOCAL_HEADER_SIZE + view.getUint16(localOffset + 26, true) + view.getUint16(localOffset + 28, true);
      const data = new Uint8Array(buffer, dataStart, compressedSize);
      if (method === STORED) return data;
      if (method === DEFLATED) return inflate(data);
      throw new Error(`Unsupported ZIP compression method ${method}.`);
    });
    offset += DIRECTORY_ENTRY_SIZE + nameLength + extraLength + commentLength;
  }
  return archive;
}
