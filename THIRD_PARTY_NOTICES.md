# Third-party notices

## TCM (LIC_TCM)

`pasg/models/tcm.py` is adapted from the official implementation of
*Learned Image Compression with Mixed Transformer-CNN Architectures*
(Liu, Sun, Katto, CVPR 2023), https://github.com/jmliu206/LIC_TCM .
The changes are listed at the top of the file.

```
MIT License

Copyright (c) 2023 jmliu206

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

The pretrained TCM checkpoints are distributed by the LIC_TCM authors and are
not included in this repository.

## CompressAI

PASG depends on CompressAI (https://github.com/InterDigitalInc/CompressAI) for
entropy models, the rANS coder and network layers. CompressAI is installed as a
dependency and is not redistributed here; it is licensed under the BSD 3-Clause
Clear License.

## MDSAM

`tools/compute_saliency_mdsam.py` calls the MDSAM salient-object detector
(https://github.com/BellyBeauty/MDSAM). Neither MDSAM code nor its weights are
redistributed; obtain them from the MDSAM repository and follow its terms of
use.

## Kodak image

`assets/kodim24.png` is from the Kodak Lossless True Color Image Suite
(https://r0k.us/graphics/kodak/), released by the Eastman Kodak Company for
unrestricted usage. `assets/kodim24_saliency.npy` was computed from it with
MDSAM.
