/** Port of the EPUB text extraction in the backend's text_encoder.py, using DOMParser
 * instead of ebooklib and BeautifulSoup (main thread only). */
import { storyStartIndex, type SpineDocument, type TocEntry } from "./storyStart.ts";
import { openZip, type ZipArchive } from "./zip.ts";

const FAN_FICTION_NOTE_LABELS = new Set(["chapter summary", "chapter notes", "chapter end notes"]);
const DOCUMENT_TYPES = new Set(["application/xhtml+xml", "text/html"]);

type ManifestItem = { path: string; href: string; type: string; properties: string };

async function readText(archive: ZipArchive, path: string): Promise<string> {
  const read = archive.get(path);
  if (!read) throw new Error(`The EPUB is missing ${path}.`);
  return new TextDecoder().decode(await read());
}

async function readXml(archive: ZipArchive, path: string): Promise<Document> {
  return new DOMParser().parseFromString(await readText(archive, path), "application/xml");
}

function elements(root: Document | Element, localName: string): Element[] {
  return Array.from(root.getElementsByTagNameNS("*", localName));
}

function decodedPath(href: string): string {
  try {
    return decodeURIComponent(href);
  } catch {
    return href;
  }
}

/** The archive path of href, taken relative to the folder of basePath. */
function resolvePath(basePath: string, href: string): string {
  return decodedPath(new URL(href, new URL(basePath, "zip:/root/")).pathname).replace(/^\/?root\//, "");
}

function visibleText(node: Node): string {
  const walker = node.ownerDocument!.createTreeWalker(node, NodeFilter.SHOW_TEXT);
  const pieces: string[] = [];
  while (walker.nextNode()) pieces.push(walker.currentNode.textContent ?? "");
  return pieces.join(" ");
}

function plainLabel(element: Element): string {
  return visibleText(element).split(/\s+/u).filter(Boolean).join(" ");
}

/** Removes Archive of Our Own author notes and summaries from a chapter, in place. */
function removeFanFictionNotes(body: Element): void {
  body.querySelectorAll("div.endnote-link").forEach((pointer) => pointer.remove());
  for (const label of Array.from(body.querySelectorAll("p, h3, h4, h5, h6"))) {
    if (!body.contains(label) || !FAN_FICTION_NOTE_LABELS.has(plainLabel(label).toLowerCase())) continue;
    const note = label.nextElementSibling;
    if (note?.tagName === "BLOCKQUOTE") note.remove();
    label.remove();
  }
}

function spineDocument(name: string, html: string): SpineDocument {
  const { body } = new DOMParser().parseFromString(html, "text/html");
  body.querySelectorAll("svg, script, style, noscript").forEach((hidden) => hidden.remove());
  removeFanFictionNotes(body);
  const heading = body.querySelector("h1, h2, h3, h4, h5, h6");
  return { name, heading: heading ? plainLabel(heading) : "", text: visibleText(body) };
}

/** NCX table of contents (EPUB 2) in reading order. */
function ncxEntries(ncx: Document): TocEntry[] {
  return elements(ncx, "navPoint").map((point) => ({
    title: elements(point, "text")[0]?.textContent ?? "",
    href: elements(point, "content")[0]?.getAttribute("src") ?? "",
    hasChildren: elements(point, "navPoint").length > 0,
  }));
}

/** Navigation document table of contents (EPUB 3) in reading order. */
function navEntries(html: string): TocEntry[] {
  const document = new DOMParser().parseFromString(html, "text/html");
  const nav =
    Array.from(document.querySelectorAll("nav")).find((element) => element.getAttribute("epub:type") === "toc") ??
    document.querySelector("nav");
  return Array.from(nav?.querySelectorAll("li") ?? []).map((item) => {
    const label = item.querySelector(":scope > a, :scope > span");
    return {
      title: label ? plainLabel(label) : "",
      href: label?.getAttribute("href") ?? "",
      hasChildren: item.querySelector(":scope > ol") !== null,
    };
  });
}

async function tableOfContents(archive: ZipArchive, items: ManifestItem[]): Promise<TocEntry[]> {
  const ncx = items.find((item) => item.type === "application/x-dtbncx+xml");
  if (ncx) {
    const entries = ncxEntries(await readXml(archive, ncx.path));
    if (entries.length > 0) return entries;
  }
  const nav = items.find((item) => item.properties.split(" ").includes("nav"));
  return nav ? navEntries(await readText(archive, nav.path)) : [];
}

/** The text of the EPUB's documents in reading order, from where the story begins. */
export async function extractEpubText(buffer: ArrayBuffer): Promise<string> {
  const archive = openZip(buffer);
  const container = await readXml(archive, "META-INF/container.xml");
  const packagePath = elements(container, "rootfile")[0]?.getAttribute("full-path");
  if (!packagePath) throw new Error("The EPUB names no package file.");
  const packageFile = await readXml(archive, packagePath);
  const items = new Map<string, ManifestItem>(
    elements(packageFile, "item").map((item) => {
      const href = item.getAttribute("href") ?? "";
      return [
        item.getAttribute("id") ?? "",
        {
          path: resolvePath(packagePath, href),
          href: decodedPath(href),
          type: item.getAttribute("media-type") ?? "",
          properties: item.getAttribute("properties") ?? "",
        },
      ];
    }),
  );

  const documents: SpineDocument[] = [];
  for (const reference of elements(packageFile, "itemref")) {
    const item = items.get(reference.getAttribute("idref") ?? "");
    const isStoryPage =
      item && reference.getAttribute("linear") !== "no" && DOCUMENT_TYPES.has(item.type) && !item.properties.split(" ").includes("nav");
    if (isStoryPage) documents.push(spineDocument(item.href, await readText(archive, item.path)));
  }
  const start = storyStartIndex(await tableOfContents(archive, [...items.values()]), documents);
  return documents
    .slice(start)
    .map((document) => document.text)
    .join(" ");
}
