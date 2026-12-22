import gzip
import json
import struct

import numpy
import pytest
import scipy.sparse

from eternalfly.web_export import adjacency_sections, pack_bundle, region_sections


def test_adjacency_sections_store_targets_per_presynaptic_neuron_as_deltas():
    adjacency = scipy.sparse.csr_matrix(numpy.array([[0, 2, 0], [0, 0, 0], [-3, 5, 0]], dtype=numpy.float64))

    sections = adjacency_sections(adjacency)

    assert sections["adjacencyColumnStarts"].tolist() == [0, 1, 3, 3]
    assert sections["adjacencyRowDeltas"].tolist() == [2, 0, 2]
    assert sections["adjacencyWeights"].tolist() == [-3, 2, 5]


def test_adjacency_sections_of_an_empty_matrix():
    sections = adjacency_sections(scipy.sparse.csr_matrix((2, 2)))

    assert sections["adjacencyRowDeltas"].tolist() == []


@pytest.mark.parametrize("weight", [0.5, 40_000.0, -40_000.0])
def test_adjacency_sections_reject_weights_int16_cannot_hold(weight):
    with pytest.raises(ValueError, match="int16"):
        adjacency_sections(scipy.sparse.csr_matrix(numpy.array([[weight]])))


def test_region_sections_store_weights_per_neuron():
    sections = region_sections(scipy.sparse.csr_matrix(numpy.array([[0.25, 0.75], [0.0, 1.0]])))

    assert sections["regionColumnStarts"].tolist() == [0, 1, 3]
    assert sections["regionRows"].tolist() == [0, 0, 1]
    assert sections["regionWeights"].tolist() == [0.25, 0.75, 1.0]


def test_region_sections_reject_more_regions_than_uint8_indexes():
    with pytest.raises(ValueError, match="256"):
        region_sections(scipy.sparse.csr_matrix((257, 1)))


def test_pack_bundle_aligns_header_and_sections():
    bundle = gzip.decompress(
        pack_bundle(
            {"neuronCount": 1},
            {"first": numpy.array([7], numpy.uint8), "second": numpy.array([1, 2], numpy.uint32)},
        )
    )

    header_length = struct.unpack("<I", bundle[:4])[0]
    header = json.loads(bundle[4 : 4 + header_length])
    data = bundle[4 + header_length :]
    assert header_length % 4 == 0
    assert header["neuronCount"] == 1
    assert header["sections"]["second"] == {"dtype": "uint32", "offset": 4, "length": 2}
    assert numpy.frombuffer(data, numpy.uint32, 2, 4).tolist() == [1, 2]
