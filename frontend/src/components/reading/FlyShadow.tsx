import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { placeFlatOnPage, type PageSurface } from "./pageSurface";
import type { ReadingChoreography } from "./ReadingChoreography";
import { PAGE_OUTER_X } from "./readingLayout";
import { clamp01 } from "../../utils/math";
import { FLY_SCALE } from "./flySize";
import { createCanvas2D } from "../../utils/scene";

const SHADOW_LIFT = 0.0012;
const SHADOW_BASE_SIZE = 8.2 * FLY_SCALE;
const SHADOW_MAX_OPACITY = 0.45;
// Height above the page at which the shadow has faded out completely.
const SHADOW_FADE_HEIGHT = 0.32;
// How much wider the shadow gets at SHADOW_FADE_HEIGHT, and its width-to-depth ratio.
const SHADOW_MAX_GROWTH = 1.2;
const SHADOW_ASPECT = 0.72;
// The shadow only lands on the pages; past their edges it fades out over this margin.
const PAGE_HALF_WIDTH = PAGE_OUTER_X;
const PAGE_HALF_DEPTH = 0.3;
const EDGE_FADE_MARGIN = 0.04;

let sharedBlobTexture: THREE.CanvasTexture | null = null;

/** The soft radial shadow blob (dark middle, transparent rim), drawn once and kept for the
 * app's lifetime: it's tiny, and disposing a CanvasTexture that React StrictMode's trial
 * unmount hands back for reuse leaves it blank. */
function blobTexture(): THREE.CanvasTexture {
    if (sharedBlobTexture) return sharedBlobTexture;
    const size = 128;
    const { canvas, context } = createCanvas2D(size, size);
    const gradient = context.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    gradient.addColorStop(0, "rgba(0, 0, 0, 1)");
    gradient.addColorStop(0.45, "rgba(0, 0, 0, 0.55)");
    gradient.addColorStop(1, "rgba(0, 0, 0, 0)");
    context.fillStyle = gradient;
    context.fillRect(0, 0, size, size);
    sharedBlobTexture = new THREE.CanvasTexture(canvas);
    return sharedBlobTexture;
}

/** 1 inside the pages, fading to 0 over EDGE_FADE_MARGIN past an edge. */
function onPageAmount(x: number, z: number): number {
    const overshoot = Math.max(Math.abs(x) - PAGE_HALF_WIDTH, Math.abs(z) - PAGE_HALF_DEPTH, 0);
    return Math.max(0, 1 - overshoot / EDGE_FADE_MARGIN);
}

/** Contact shadow under the fly: tight and dark while it stands on the page, wider and
 * fainter the higher it hops or flies, so its height above the book stays readable. */
export function FlyShadow({ surface, choreography }: { surface: PageSurface; choreography: ReadingChoreography }) {
    const shadowRef = useRef<THREE.Mesh>(null);

    useFrame(() => {
        const shadow = shadowRef.current;
        if (!shadow) return;
        const { x, y, z } = choreography.flyPosition;
        const lift = clamp01((y - surface.heightAt(x, z)) / SHADOW_FADE_HEIGHT);
        placeFlatOnPage(shadow, surface, x, z, SHADOW_LIFT);
        shadow.scale.setScalar(SHADOW_BASE_SIZE * (1 + lift * SHADOW_MAX_GROWTH));
        (shadow.material as THREE.MeshBasicMaterial).opacity = SHADOW_MAX_OPACITY * (1 - lift) * onPageAmount(x, z);
    });

    return (
        <mesh ref={shadowRef} renderOrder={3}>
            <planeGeometry args={[1, SHADOW_ASPECT]} />
            <meshBasicMaterial
                map={blobTexture()}
                transparent
                opacity={0}
                depthWrite={false}
                polygonOffset
                polygonOffsetFactor={-3}
                polygonOffsetUnits={-3}
            />
        </mesh>
    );
}
