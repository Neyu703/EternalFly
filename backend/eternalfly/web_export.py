"""Packs the connectome cache into the single compressed file the browser version of the
simulation downloads (read by frontend/src/sim/bundle.ts).

Layout of the uncompressed bytes: the header's length (uint32, little-endian), the UTF-8
JSON header padded with spaces to a multiple of 4 bytes, then the binary sections, each
starting at a multiple of 4 bytes. The header's "sections" names every section's dtype,
byte offset (from the first section) and element count."""

import gzip
import json
import struct

import numpy
import scipy.sparse

INT16_LIMITS = numpy.iinfo(numpy.int16)
SECTION_ALIGNMENT = 4


def adjacency_sections(adjacency: scipy.sparse.spmatrix) -> dict[str, numpy.ndarray]:
    """The post x pre synapse matrix as per-presynaptic-neuron target lists: column starts,
    each column's sorted target rows as differences to the previous one (they compress far
    better than absolute rows), and the whole-numbered signed weights. Raises ValueError
    for a weight that int16 can't hold exactly."""
    columns = adjacency.tocsc(copy=True)
    columns.sum_duplicates()
    weights = columns.data.astype(numpy.int16)
    if columns.nnz and (
        columns.data.min() < INT16_LIMITS.min
        or columns.data.max() > INT16_LIMITS.max
        or not numpy.array_equal(weights, columns.data)
    ):
        raise ValueError("adjacency weights must be whole numbers within int16")
    rows = columns.indices.astype(numpy.int64)
    deltas = numpy.diff(rows, prepend=0)
    column_first_entries = columns.indptr[:-1][numpy.diff(columns.indptr) > 0]
    deltas[column_first_entries] = rows[column_first_entries]
    return {
        "adjacencyColumnStarts": columns.indptr.astype(numpy.uint32),
        "adjacencyRowDeltas": deltas.astype(numpy.uint32),
        "adjacencyWeights": weights,
    }


def region_sections(region_weights: scipy.sparse.spmatrix) -> dict[str, numpy.ndarray]:
    """The region x neuron synapse-share matrix, stored per neuron so the browser only
    visits the neurons that spiked. Raises ValueError for more regions than uint8 can index."""
    if region_weights.shape[0] > numpy.iinfo(numpy.uint8).max + 1:
        raise ValueError("at most 256 regions are supported")
    columns = region_weights.tocsc(copy=True)
    columns.sum_duplicates()
    return {
        "regionColumnStarts": columns.indptr.astype(numpy.uint32),
        "regionRows": columns.indices.astype(numpy.uint8),
        "regionWeights": columns.data.astype(numpy.float32),
    }


def pack_bundle(header: dict[str, object], sections: dict[str, numpy.ndarray]) -> bytes:
    """Serialize header and sections in the layout described in the module docstring and
    gzip the result (with a fixed timestamp, so equal input gives equal bytes)."""
    table = {}
    payload = bytearray()
    for name, array in sections.items():
        payload.extend(b"\0" * (-len(payload) % SECTION_ALIGNMENT))
        table[name] = {"dtype": array.dtype.name, "offset": len(payload), "length": int(array.size)}
        payload.extend(array.astype(array.dtype.newbyteorder("<")).tobytes())
    header_bytes = json.dumps({**header, "sections": table}).encode()
    header_bytes += b" " * (-len(header_bytes) % SECTION_ALIGNMENT)
    return gzip.compress(struct.pack("<I", len(header_bytes)) + header_bytes + bytes(payload), mtime=0)
