import * as THREE from "three";
import { createCanvas2D } from "../../utils/scene";
import {
    FONT_SIZE,
    LINES_PER_PAGE,
    PAGE_OUTER_X,
    TEXT_OUTER_X,
    TEXT_TOP_Z,
    TEXT_WIDTH_X,
    textStartX,
    type BookLayout,
    type MeasureText,
    type PageSide,
} from "./readingLayout";

/** "ink": transparent words-only layer lying on the book's own page; "paper": an opaque
 * whole-page sheet (white, tinted by the page material) for the page being turned. */
export type TextureKind = "ink" | "paper";

/** Axis-aligned rectangle of the book model's frame that a texture covers. */
export type PageRegion = { minX: number; maxX: number; minZ: number; maxZ: number };

export const SHEET_OUTER_X = PAGE_OUTER_X;
export const SHEET_MIN_Z = -0.285;
export const SHEET_MAX_Z = 0.285;

const PAGE_NUMBER_Z = 0.262;
const PAGE_NUMBER_FONT_SIZE = 0.014;
const PAGE_FONT_FAMILY = 'Georgia, "Times New Roman", serif';
// Room for glyphs that reach a little past their measured width.
const INK_MARGIN_X = 0.004;
// The ink region reaches a little above the text block and below the page number, so
// neither is cut off at the texture's edge.
const INK_MARGIN_TOP_Z = 0.01;
const INK_MARGIN_BOTTOM_Z = 0.02;
// Keeps the words crisp on the pages' slanted view.
const TEXTURE_ANISOTROPY = 8;
const PIXELS_PER_UNIT = 2000;
const INK_COLOR = "#2b2018";
const TEXTURE_CACHE_LIMIT = 12;
// Text is measured at this size and scaled from there.
const MEASURE_FONT_PX = 100;

/** Measures text as the pages print it. */
export function measurePageText(): MeasureText {
    const { context } = createCanvas2D(1, 1);
    context.font = `${MEASURE_FONT_PX}px ${PAGE_FONT_FAMILY}`;
    return (text) => context.measureText(text).width / MEASURE_FONT_PX;
}

/** The area an "ink" texture spans: the text block plus the page-number line below it. */
export function inkRegion(side: PageSide): PageRegion {
    const minX = textStartX(side) - INK_MARGIN_X;
    return {
        minX,
        maxX: minX + TEXT_WIDTH_X + 2 * INK_MARGIN_X,
        minZ: TEXT_TOP_Z - INK_MARGIN_TOP_Z,
        maxZ: PAGE_NUMBER_Z + INK_MARGIN_BOTTOM_Z,
    };
}

/** The area a "paper" texture spans: the whole page, from the spine to its outer edge. */
export function paperRegion(side: PageSide): PageRegion {
    return side === "left"
        ? { minX: -SHEET_OUTER_X, maxX: 0, minZ: SHEET_MIN_Z, maxZ: SHEET_MAX_Z }
        : { minX: 0, maxX: SHEET_OUTER_X, minZ: SHEET_MIN_Z, maxZ: SHEET_MAX_Z };
}

/** One book's page textures: drawn once each and kept in a small LRU cache (evicted
 * textures are disposed, so long reading sessions don't accumulate GPU memory). Each book
 * has its own, so a new book never shows old pages. */
export class PageTextures {
    private readonly layout: BookLayout;
    private readonly cache = new Map<string, THREE.CanvasTexture>();

    constructor(layout: BookLayout) {
        this.layout = layout;
    }

    /** The texture for one page of one spread. */
    get(kind: TextureKind, spreadIndex: number, side: PageSide): THREE.CanvasTexture {
        const key = `${kind}:${spreadIndex}:${side}`;
        const cachedTexture = this.cache.get(key);
        if (cachedTexture) {
            this.cache.delete(key);
            this.cache.set(key, cachedTexture);
            return cachedTexture;
        }

        const texture = drawPageTexture(this.layout, kind, spreadIndex, side);
        this.cache.set(key, texture);
        if (this.cache.size > TEXTURE_CACHE_LIMIT) {
            const oldestKey = this.cache.keys().next().value as string;
            this.cache.get(oldestKey)?.dispose();
            this.cache.delete(oldestKey);
        }
        return texture;
    }

    dispose(): void {
        this.cache.forEach((texture) => texture.dispose());
        this.cache.clear();
    }
}

/** Puts texture on material, recompiling only when it actually changed. */
export function assignPageTexture(material: THREE.MeshStandardMaterial, texture: THREE.Texture): void {
    if (material.map === texture) return;
    material.map = texture;
    material.needsUpdate = true;
}

/** Draws a page's words and its page number onto a canvas. */
function drawPageTexture(layout: BookLayout, kind: TextureKind, spreadIndex: number, side: PageSide): THREE.CanvasTexture {
    const region = kind === "ink" ? inkRegion(side) : paperRegion(side);
    const { canvas, context } = createCanvas2D(
        Math.round((region.maxX - region.minX) * PIXELS_PER_UNIT),
        Math.round((region.maxZ - region.minZ) * PIXELS_PER_UNIT),
    );

    if (kind === "paper") {
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, canvas.width, canvas.height);
    }
    context.fillStyle = INK_COLOR;
    drawWords(context, region, layout, spreadIndex, side);
    drawPageNumber(context, region, spreadIndex, side);

    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = TEXTURE_ANISOTROPY;
    return texture;
}

/** Prints every word of the page where the layout puts it, positioned relative to region. */
function drawWords(
    context: CanvasRenderingContext2D,
    region: PageRegion,
    layout: BookLayout,
    spreadIndex: number,
    side: PageSide,
): void {
    context.font = `${FONT_SIZE * PIXELS_PER_UNIT}px ${PAGE_FONT_FAMILY}`;
    context.textAlign = "left";
    context.textBaseline = "middle";
    for (let lineIndex = 0; lineIndex < LINES_PER_PAGE; lineIndex += 1) {
        for (const word of layout.lineWords(spreadIndex, side, lineIndex)) {
            context.fillText(
                word.text,
                (word.centerX - word.width / 2 - region.minX) * PIXELS_PER_UNIT,
                (word.centerZ - region.minZ) * PIXELS_PER_UNIT,
                // Condenses the glyphs of a word the layout narrowed to fit its line.
                word.width * PIXELS_PER_UNIT,
            );
        }
    }
}

/** Draws the page's number at the outer end of its page-number line. */
function drawPageNumber(context: CanvasRenderingContext2D, region: PageRegion, spreadIndex: number, side: PageSide): void {
    const pageNumber = spreadIndex * 2 + (side === "left" ? 1 : 2);
    const pageNumberX = side === "left" ? -TEXT_OUTER_X : TEXT_OUTER_X;
    context.font = `${Math.round(PAGE_NUMBER_FONT_SIZE * PIXELS_PER_UNIT)}px ${PAGE_FONT_FAMILY}`;
    context.textAlign = side === "left" ? "left" : "right";
    context.textBaseline = "middle";
    context.fillText(
        String(pageNumber),
        (pageNumberX - region.minX) * PIXELS_PER_UNIT,
        (PAGE_NUMBER_Z - region.minZ) * PIXELS_PER_UNIT,
    );
}
