import * as THREE from "three";

// Vertices closer than this count as one, as in THREE.EdgesGeometry.
const WELD_PRECISION = 1e4;

/** A directed edge waiting for the triangle on its other side. */
type OpenEdge = { from: number; to: number; triangle: number };

/** Gives every vertex an id that vertices at the same (rounded) position share. */
function weldVertices(position: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) {
    const ids = new Uint32Array(position.count);
    const idByPosition = new Map<string, number>();
    for (let vertex = 0; vertex < position.count; vertex += 1) {
        const x = Math.round(position.getX(vertex) * WELD_PRECISION);
        const y = Math.round(position.getY(vertex) * WELD_PRECISION);
        const z = Math.round(position.getZ(vertex) * WELD_PRECISION);
        const key = `${x},${y},${z}`;
        let id = idByPosition.get(key);
        if (id === undefined) {
            id = idByPosition.size;
            idByPosition.set(key, id);
        }
        ids[vertex] = id;
    }
    return { ids, count: idByPosition.size };
}

/** The line segments where neighbouring faces bend by more than thresholdDegrees, plus
 * open edges: the same output, in the same order, as THREE.EdgesGeometry, but several
 * times faster, because it keys vertices and edges by number instead of by string. */
export function buildContourEdges(geometry: THREE.BufferGeometry, thresholdDegrees: number): THREE.BufferGeometry {
    const index = geometry.getIndex();
    const position = geometry.getAttribute("position");
    const cornerCount = index ? index.count : position.count;
    const thresholdDot = Math.cos(THREE.MathUtils.DEG2RAD * thresholdDegrees);
    const { ids, count } = weldVertices(position);

    // One face normal per triangle, stored at its first corner's offset.
    const normals = new Float64Array(cornerCount);
    const triangle = new THREE.Triangle();
    const normal = new THREE.Vector3();
    const corners = [0, 0, 0];
    // Keyed by start id * count + end id; null once both sides have been seen.
    const edges = new Map<number, OpenEdge | null>();
    const vertices: number[] = [];
    const pushSegment = (from: number, to: number) => {
        vertices.push(position.getX(from), position.getY(from), position.getZ(from));
        vertices.push(position.getX(to), position.getY(to), position.getZ(to));
    };

    for (let first = 0; first < cornerCount; first += 3) {
        for (let corner = 0; corner < 3; corner += 1) corners[corner] = index ? index.getX(first + corner) : first + corner;
        const [a, b, c] = corners;
        // Skip degenerate triangles.
        if (ids[a] === ids[b] || ids[b] === ids[c] || ids[c] === ids[a]) continue;

        triangle.a.fromBufferAttribute(position, a);
        triangle.b.fromBufferAttribute(position, b);
        triangle.c.fromBufferAttribute(position, c);
        triangle.getNormal(normal).toArray(normals, first);

        for (let corner = 0; corner < 3; corner += 1) {
            const from = corners[corner];
            const to = corners[(corner + 1) % 3];
            const reverseKey = ids[to] * count + ids[from];
            const sibling = edges.get(reverseKey);
            if (sibling) {
                const other = sibling.triangle;
                const dot = normal.x * normals[other] + normal.y * normals[other + 1] + normal.z * normals[other + 2];
                if (dot <= thresholdDot) pushSegment(from, to);
                edges.set(reverseKey, null);
            } else {
                const key = ids[from] * count + ids[to];
                if (!edges.has(key)) edges.set(key, { from, to, triangle: first });
            }
        }
    }

    for (const edge of edges.values()) {
        if (edge) pushSegment(edge.from, edge.to);
    }

    const result = new THREE.BufferGeometry();
    result.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
    return result;
}
