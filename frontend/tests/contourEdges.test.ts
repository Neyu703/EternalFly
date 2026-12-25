import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { buildContourEdges } from "../src/components/brain/contourEdges.ts";

/** Asserts the same segments, in the same order, as three's EdgesGeometry. */
function assertSameEdges(geometry: THREE.BufferGeometry): void {
  for (const thresholdDegrees of [1, 30]) {
    const expected = new THREE.EdgesGeometry(geometry, thresholdDegrees).getAttribute("position").array;
    const actual = buildContourEdges(geometry, thresholdDegrees).getAttribute("position").array;
    assert.deepEqual(actual, expected);
  }
}

test("contour edges equal EdgesGeometry on a closed smooth surface, indexed or not", () => {
  const sphere = new THREE.IcosahedronGeometry(1, 3);
  assertSameEdges(sphere);
  sphere.deleteAttribute("normal");
  sphere.deleteAttribute("uv");
  const indexed = mergeVertices(sphere);
  assert.ok(indexed.getIndex());
  assertSameEdges(indexed);
});

test("contour edges equal EdgesGeometry on hard edges and open borders", () => {
  assertSameEdges(new THREE.BoxGeometry(1, 2, 3, 2, 2, 2));
  assertSameEdges(new THREE.PlaneGeometry(2, 1, 3, 2));
});

test("contour edges skip degenerate triangles like EdgesGeometry", () => {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.00001], 3));
  geometry.setIndex([0, 1, 2, 0, 3, 1, 2, 1, 0]);
  assertSameEdges(geometry);
});
