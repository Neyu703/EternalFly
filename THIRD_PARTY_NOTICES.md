# Third-party notices

The MIT license in [LICENSE](LICENSE) covers this repository's own code. The items below stay under their own terms.

## VADER lexicon

`frontend/src/sim/vader_lexicon.txt` is the lexicon data file from [vaderSentiment](https://github.com/cjhutto/vaderSentiment) 3.3.2 (C.J. Hutto and E. Gilbert), MIT license:

```text
The MIT License (MIT)

Copyright (c) 2016 C.J. Hutto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 3D models

The files in `frontend/public/models` are not covered by the MIT license. Sources and attributions are listed in [CREDITS.md](frontend/public/models/CREDITS.md): "shy fly" (CC-BY 3.0), "Open Book" (CC0 1.0), and brain meshes derived from FlyWire data with [navis-flybrains](https://github.com/navis-org/navis-flybrains) and [fafbseg-py](https://github.com/navis-org/fafbseg-py). For the FlyWire-derived files the upstream terms apply.

## FlyWire data

The FlyWire connectome data is not included in this repository. The published app (browser version and desktop installer) ships data derived from it, which stays under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with attribution to [FlyWire](https://flywire.ai/).

## Application icons

`frontend/src-tauri/icons` holds the default icons of the [Tauri](https://tauri.app) project template. They belong to the Tauri project.
