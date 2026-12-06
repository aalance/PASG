<div align="center">

# PASG: Packet-Aligned Semantic Grouping

### ROI-First Progressive Packetization and Transmission for Learned Image Codecs over Erasure Channels

**Paper** (link coming soon) &nbsp;|&nbsp; [**Citation**](#citation) &nbsp;|&nbsp; [**Contact**](mailto:lancedhd@163.com)

Haodong Duan, Jian Chen<sup>*</sup>, Jie Jia<br>
College of Computer Science and Engineering, Northeastern University, Shenyang, China<br>
<sup>*</sup> Corresponding author

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CompressAI](https://img.shields.io/badge/CompressAI-1.2-5A6ACF)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="assets/teaser.png" width="92%" alt="Traditional progressive coding vs. PASG over a frozen codec">

</div>

Learned image codecs compress well, but their bitstreams break easily over narrowband, lossy links: one lost packet can desynchronize the autoregressive entropy decoder and ruin everything after it.
**PASG** turns a *frozen* learned codec into a **region-of-interest-first (ROI-first), packet-progressive** stream without retraining a single weight.
The salient part of the image arrives first and decodes exactly, missing data degrades the picture gracefully instead of corrupting it, and the full-quality image builds up as more packets arrive.

## Highlights

- **Retraining-free.** PASG wraps an off-the-shelf [TCM](https://github.com/jmliu206/LIC_TCM) checkpoint. The network is not modified, and with every packet received the output matches the frozen codec's own reconstruction (within 0.01 dB in our audit, at under 1% extra rate).
- **Bit-exact partial decoding.** Encoder and receiver replay the same entropy-coding state, so every completely received group whose dependencies are available decodes *exactly*. Nothing is guessed, and lost packets never desynchronize the rANS decoder.
- **ROI-first delivery.** Latent symbols are grouped by saliency region and channel slice; high-saliency content is sent first, at full depth.
- **Graceful degradation.** Positions that have not arrived hold the entropy model's quantized conditional mean (*mean-fill*), so a lost packet costs detail instead of the whole image.
- **Unequal error protection.** Windowed selective-repeat ARQ spends retransmissions on the groups that later decoding depends on, inside the same airtime budget.
- **Results (from the paper).** Across Kodak, DIV2K and CLIC, PASG improves high-saliency BD-PSNR by **6.1 to 7.1 dB** over uniform delivery on the same frozen codec. On a real LoRa link, ROI-first delivery reaches **2.7 dB higher hi-ROI PSNR** than uniform delivery at **half the airtime** under matched protection. Under matched-airtime packet erasures, PASG also beats the trained progressive codecs DPICT and CTC by **2.4 to 5.1 dB** hi-ROI PSNR.

## How it works

<p align="center">
  <img src="assets/overview.png" width="95%" alt="PASG overview: transmitter, transport, receiver">
</p>

**1. Packet groups.** The analysis transform of TCM produces a latent `y` with five channel slices and a hyperprior `z`. A saliency map is pooled into 64x64-pixel tiles (4x4 latent cells) and split into **high / mid / low** regions holding 3/16, 5/16 and 8/16 of the tiles. Each (region, slice) pair forms one **group**, giving 3 x 5 = 15 groups. Every group is entropy-coded as its own, independently flushed rANS stream.

**2. ROI-first order.** Groups are coded and sent region by region, each region to full depth:

```
header, priority map, z | high_s0 ... high_s4 | mid_s0 ... mid_s4 | low_s0 ... low_s4
```

The *uniform* baseline sends exactly the same bytes slice-major (`high_s0, mid_s0, low_s0, high_s1, ...`). Only the order differs.

**3. Deterministic replay.** Before a group is coded, the encoder builds a *replay tensor*: symbols already committed keep their value, every other position holds the quantized conditional mean. Entropy parameters are computed from this tensor only. The receiver rebuilds the same tensor from what it has decoded, so both sides derive identical rANS tables and a received group decodes bit for bit.

**4. Mean-fill reconstruction.** After the last decodable group, the replay tensor itself (decoded symbols plus conditional means elsewhere) goes through the frozen synthesis transform.

**5. Protection and transport.** Streams are cut into 232-byte frames (10-byte header + 222-byte payload) and assigned to protection classes:

| Class | Streams | Why |
|:--|:--|:--|
| `P0c` | header, priority map, `z`, every region's slice-0 group | needed by everything that follows |
| `P0s` | high-saliency groups, slices 1 to 4 | the region of interest |
| `P1`  | mid-saliency groups, slices 1 to 4 | |
| `P2`  | low-saliency groups, slices 1 to 4 | first to be sacrificed |

The sender transmits windows of 24 frames, the receiver reports what is missing, and lost frames are re-queued at the head of the next window while their class still has send budget. Each retransmission drops one unsent `P2` frame from the tail, so protection *reallocates* a fixed airtime budget instead of enlarging it.

## Installation

```bash
git clone https://github.com/aalance/PASG.git && cd PASG
conda create -n pasg python=3.10 -y && conda activate pasg
pip install torch torchvision          # pick the build for your CUDA version: https://pytorch.org
pip install -e .                       # installs pasg and its dependencies
```

Tested with Python 3.10, CompressAI 1.2.8, and both PyTorch 2.2 / timm 0.9 and PyTorch 2.6 / timm 1.0, on GPU and CPU. `pip install -r requirements.txt` works too if you prefer not to install the package.

### Pretrained codec

PASG runs on the official TCM weights. Download the **MSE, N=128, λ=0.05** checkpoint from the [LIC_TCM repository](https://github.com/jmliu206/LIC_TCM) and put it in `checkpoints/`:

```
checkpoints/mse_lambda_0.05.pth.tar      # md5 d6ed1908b9dcfcec61bf2b41eac8f77a
```

The width `N` is read from the checkpoint, so other TCM rate points load the same way. The numbers in this README were produced with the checkpoint above.

### Saliency maps

PASG needs one importance map per image: an `HxW` array (any range) saved as `.npy`, or a grayscale image. The demo ships one for `kodim24`. The paper uses the [MDSAM](https://github.com/BellyBeauty/MDSAM) salient-object detector; to compute the same maps for your own images:

```bash
git clone https://github.com/BellyBeauty/MDSAM.git /path/to/MDSAM
# download the 512x512 MDSAM checkpoint to /path/to/MDSAM/weights/mdsam_512.pth
pip install opencv-python
python tools/compute_saliency_mdsam.py --images data/kodak --out saliency/kodak --mdsam-dir /path/to/MDSAM
```

Any other saliency, attention or task-specific map works as well; PASG only uses it to rank tiles.

## Quick start

```bash
python demo.py --image assets/kodim24.png --saliency assets/kodim24_saliency.npy \
    --checkpoint checkpoints/mse_lambda_0.05.pth.tar
```

The demo encodes the image, decodes clean progressive prefixes, and then sends the **same frames** in uniform and in ROI-first order over the **same** simulated Gilbert-Elliott channel, stopping at half the airtime of one transmission pass. Expected output (GPU):

```text
kodim24: 768x512, 56583 bytes (1.151 bpp)

Clean channel (ROI-first prefix)
  received            bpp    PSNR  hi-ROI     mid     low
  high              0.154   20.68   36.64   21.51   19.00
  high+mid          0.394   21.97   37.90   37.36   19.02
  all groups        1.151   37.30   38.65   38.15   36.51

Erasure channel: ge_severe, protection=medium, budget=0.50 x single-pass airtime, 265 frames, seed=0
  order             decoded    PSNR  hi-ROI     mid     low
  uniform       2/15 groups   21.17   26.29   25.39   19.00
  roi_first     7/15 groups   21.74   37.54   29.03   19.02
```

With 13% of the bits, the high-saliency region is already about 2 dB from its final quality. Under erasures and a tight airtime budget, ROI-first order delivers the region of interest about **11 dB** better than uniform order on the identical channel realization:

<p align="center">
  <img src="assets/demo_kodim24_ge_severe.png" width="100%" alt="kodim24 over a Gilbert-Elliott channel: uniform vs. PASG">
</p>

Images are written to `outputs/demo/`. Useful options:

| Option | Default | Meaning |
|:--|:--|:--|
| `--channel` | `ge_severe` | `per0.15`, `per0.30` (i.i.d. erasures) or `ge_severe` (bursty Gilbert-Elliott) |
| `--profile` | `medium` | retransmission profile: `none`, `good`, `medium`, `bad` |
| `--budget` | `0.5` | airtime budget as a fraction of one no-retransmission pass (`0` = unlimited) |
| `--rule` | `closure` | receiver rule, `closure` or `prefix` (both bit-exact) |
| `--seed` | `0` | channel realization |
| `--device` | `cuda` if available | `cuda` or `cpu` |

## Python API

```python
import torch
from pasg import PASGCodec, ErasureTrace, packetize, depacketize, simulate
from pasg.importance import load_saliency
from pasg.metrics import load_image, region_masks, evaluate

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = PASGCodec.from_checkpoint("checkpoints/mse_lambda_0.05.pth.tar", device=device)

# Encode: one image plus its saliency map -> 15 ROI-first groups
ref, x = load_image("assets/kodim24.png", device)          # uint8 HxWx3, float [1,3,H,W]
bs = codec.encode(x, load_saliency("assets/kodim24_saliency.npy"))
print(bs.num_bytes(), bs.bpp(), bs.group_names)

# Clean progressive decoding: the first k groups in ROI-first order
x_high = codec.decode(bs, 5)                                # high region, all 5 slices
print(evaluate(x_high, ref, x, region_masks(bs)))           # {'psnr', 'high', 'mid', 'low'}

# Frames on the wire
frames = [p.to_bytes() for p in packetize(bs)]              # 265 frames of <= 232 bytes

# Lossy channel with windowed ARQ
result = simulate(packetize(bs), ErasureTrace.preset("ge_severe", seed=0),
                  order="roi_first", profile="medium")
rx, received = depacketize(result.frames_within(budget_s=None))  # or a budget in seconds
if rx is not None:                                          # None: header, priority map or z lost
    x_hat = codec.decode(rx, received)                      # bit-exact groups + mean-fill
```

`depacketize` accepts raw frame bytes as well as `Packet` objects, so the receiver side can be fed from a real radio. Batch evaluation over a dataset is a loop over these calls.

## Receiver rules

A group can be decoded exactly only when the slices its entropy model conditions on are themselves exact. `PASGCodec.decode` supports two rules (see `pasg.schedule.decodable_groups`):

- **`prefix`**: keep the longest run of received groups in ROI-first order and stop at the first gap.
- **`closure`** (default): keep group (r, s) if it arrived and every group sent before it with a lower slice index is decodable. It never decodes less than `prefix` and is equally bit-exact.

For example, if only `high_s3` is lost, `prefix` keeps `high_s0..high_s2`, while `closure` keeps all groups except `high_s3`, `high_s4`, `mid_s4` and `low_s4`. Everything that is not decoded is mean-filled. Decoding a group whose context is incomplete would desynchronize its rANS stream, so no looser rule is offered.

## Channels and protection

| Channel | Model | Parameters |
|:--|:--|:--|
| `per0.15` | i.i.d. erasures | packet erasure rate 0.15 |
| `per0.30` | i.i.d. erasures | packet erasure rate 0.30 |
| `ge_severe` | Gilbert-Elliott | good to bad 0.10, bad to good 0.30, erasure 2% (good) / 70% (bad), stationary start |

| Profile | Sends per class (`P0c`, `P0s`, `P1`, `P2`) |
|:--|:--|
| `good` | 1, 1, 1, 1 (no retransmission) |
| `medium` | 3, 3, 2, 1 |
| `bad` | 4, 4, 2, 1 |

An `ErasureTrace` is a fixed sequence of per-slot erasure bits, so different send orders and profiles can be compared on exactly the same channel realization. Airtime follows the Semtech LoRa time-on-air formula (SF8, 125 kHz by default) and includes window probe and feedback frames. `TransmissionResult.frames_within(budget_s)` returns what had arrived after a given airtime, so one transmission can be evaluated at many budgets.

## Determinism across devices

rANS decoding is exact only if encoder and decoder compute bit-identical entropy parameters:

- Encode and decode on the **same kind of device** with the same software stack. GPU to GPU on one machine is exact.
- For a real link between two machines, run both ends on **CPU**. Use at least 4 intra-op threads (`torch.set_num_threads(4)`, which `demo.py` does on CPU); we observed rare decoding errors with fewer threads and no warm-up decode.
- `load_tcm` rounds entropy parameters to a 12-bit grid (`entropy_precision_bits=12`); encoder and decoder must use the same value.

## Repository layout

```
pasg/
  codec.py          PASGCodec: grouped encoding, replay, bit-exact partial decoding
  entropy.py        slice-parameter prediction, rANS helpers, mean-fill replay
  importance.py     saliency -> tile priority map (2 bits per tile)
  schedule.py       groups, ROI-first / uniform order, protection classes, receiver rules
  packets.py        framing (10-byte header + CRC), send orders, depacketization
  channel.py        i.i.d. and Gilbert-Elliott erasure traces
  transport.py      windowed selective-repeat ARQ with matched-airtime protection
  metrics.py        image I/O, PSNR and per-region PSNR
  models/tcm.py     TCM model (vendored from LIC_TCM, see THIRD_PARTY_NOTICES.md)
demo.py             end-to-end demo on one image
tools/compute_saliency_mdsam.py   MDSAM saliency maps used in the paper
tests/              unit tests (codec tests are skipped without a checkpoint)
assets/             example image, its saliency map and figures
```

Run the tests with `pip install pytest && pytest -q`. The codec tests run when `checkpoints/mse_lambda_0.05.pth.tar` exists (or `PASG_CHECKPOINT` points to a TCM checkpoint) and are skipped otherwise.

## Scope

This repository contains the method: grouped encoding, replay, decoding, packetization, and a channel and ARQ simulator. The packetizer and simulator are clean reimplementations of the protocol described in the paper. The paper's experiment scripts, the third-party baselines (DPICT, CTC, VaM-PIC, JPEG 2000), the ports to other backbones and the LoRa radio stack are not included, so the code is not meant to reproduce every table digit for digit.

Current limitations: the codec must be channel-autoregressive with a hyperprior (TCM here); the saliency map is computed at the transmitter; partial reception favors the region of interest at the cost of global PSNR, which is the intended trade-off.

## Citation

If you find PASG useful, please cite:

```bibtex
@inproceedings{duan_pasg,
  title     = {{ROI}-First Progressive Packetization and Transmission for Learned Image Codecs over Erasure Channels},
  author    = {Duan, Haodong and Chen, Jian and Jia, Jie},
  booktitle = {TODO},
  year      = {TODO}
}
```

## License and acknowledgements

PASG is released under the [MIT License](LICENSE).

- The TCM model in `pasg/models/tcm.py` is adapted from [LIC_TCM](https://github.com/jmliu206/LIC_TCM) (MIT License); please also cite *Liu et al., Learned Image Compression with Mixed Transformer-CNN Architectures, CVPR 2023*.
- Entropy coding and model layers come from [CompressAI](https://github.com/InterDigitalInc/CompressAI).
- Saliency maps in the paper are computed with [MDSAM](https://github.com/BellyBeauty/MDSAM), which is not redistributed here.
- `assets/kodim24.png` is from the [Kodak image set](https://r0k.us/graphics/kodak/).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## Contact

Questions and issues are welcome on the GitHub issue tracker or by email: lancedhd@163.com.

