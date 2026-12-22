"""One-off script: export the connectome cache (see scripts/build_connectome_cache.py) to
frontend/public/data/connectome.bin, which the app (browser and desktop) simulates on."""

from pathlib import Path

import numpy
import scipy.sparse

from eternalfly.neuropils import ALL_NEUROPIL_NAMES
from eternalfly.web_export import adjacency_sections, pack_bundle, region_sections
from scripts.data_paths import ADJACENCY_CACHE_PATH, POOL_INDICES_CACHE_PATH, REGION_SYNAPSE_WEIGHTS_CACHE_PATH

WEB_DATA_PATH = Path(__file__).resolve().parents[2] / "frontend" / "public" / "data" / "connectome.bin"


def main() -> None:
    """Read the three cache files and write the browser bundle."""
    adjacency = scipy.sparse.load_npz(ADJACENCY_CACHE_PATH)
    with numpy.load(POOL_INDICES_CACHE_PATH) as pools:
        pool_sections = {f"pool_{name}": pools[name].astype(numpy.uint32) for name in pools.files}
        header = {"neuronCount": adjacency.shape[0], "regionNames": ALL_NEUROPIL_NAMES, "poolNames": list(pools.files)}
    sections = {
        **adjacency_sections(adjacency),
        **region_sections(scipy.sparse.load_npz(REGION_SYNAPSE_WEIGHTS_CACHE_PATH)),
        **pool_sections,
    }
    WEB_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    WEB_DATA_PATH.write_bytes(pack_bundle(header, sections))
    print(f"wrote {WEB_DATA_PATH} ({WEB_DATA_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
