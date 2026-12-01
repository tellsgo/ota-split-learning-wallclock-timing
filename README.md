# Timing the backward link in over-the-air split learning: wall-clock convergence under channel aging

The short version's code lives at https://github.com/tellsgo/ota-split-learning-backward-timing.

## Requirements

Python 3.11, `pip install -r requirements.txt`, and a CPU suffice for recomputation and plotting. PyTorch and torchvision are pinned; use the CPU wheel index for CPU-only installations, for example `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`. TeX Live with TikZ, standalone, amsmath and booktabs is required for Figures 2 and 4 and the tables. Timings below are measured CPU seconds (user plus system), excluding installation and dataset downloads; plotting time includes first-time font-cache creation where applicable.

The component environments used incompatible pins: the learning environment used NumPy 1.26.4, SciPy 1.14.1 and Pillow 13.0.0, while the theory and figure environments used NumPy 2.0.2 and SciPy 1.13.1, and the figure environment used Pillow 11.3.0. The combined requirements select the learning versions and Matplotlib 3.9.4.

## Reproduction

Run `bash run_all.sh quick` to recompute theory and learning results and produce all six figures. Run `bash run_all.sh check` to check every non-parameter numerical claim; the three known discrepancies below are reported as FAIL and give the command a nonzero exit status. Set `PYTHON=/path/to/python` to select an environment. Figure and table PDFs are written to `figures/`. Learning results are recomputed from shipped logged outputs; full training was not rerun. The Figure 2 and Figure 4 raster comparisons pass visually, with anti-aliasing differences only (at most 3% of pixels differ by more than 64/255; best shift 0).

| Paper item | Command | CPU seconds | Input |
|---|---|---:|---|
| Figure 1 | `bash run_all.sh figure1` | 9.94 | analytic |
| Figure 2 | `bash run_all.sh figure2` | 0.68 | diagram source; also builds Figure 4 |
| Figure 3 | `bash run_all.sh figure3` | 0.85 | channel profile |
| Figure 4 | `bash run_all.sh figure4` | 0.68 | diagram source; also builds Figure 2 |
| Figure 5 | `bash run_all.sh figure5` | 0.65 | logged output |
| Figure 6 | `bash run_all.sh figure6` | 0.63 | recorded intermediate |
| Table 1 | `bash run_all.sh tables` | 1.33 | analytic |
| Table 2 | `bash run_all.sh tables` | 1.33 | configuration |
| Lemma 1, rotation and moments | `bash run_all.sh theory` | 0.40 | analytic coefficients |
| Proposition 1, invariant ratio | `bash run_all.sh theory` | 0.40 | analytic coefficients |
| Corollary 1, correlation zero | `bash run_all.sh theory` | 0.40 | analytic |
| Lemma 2, one-step bound | `bash run_all.sh theory` | 0.40 | analytic coefficients |
| Theorem 1, wall-clock bound | `bash run_all.sh theory` | 0.40 | analytic coefficients |
| Corollary 2, isotropic spectrum | `bash run_all.sh theory` | 0.40 | analytic |
| Theorem 2, pipelined exchanges | `bash run_all.sh theory` | 0.40 | analytic coefficients and block boundaries |
| CIFAR-10 accuracy and relative updates | `bash run_all.sh learning` | 2.08 | logged output |
| CDL minima, qualifying pairs and waiting intervals | `bash run_all.sh learning` | 2.08 | logged output and channel profile |
| Waiting thresholds and confidence interval | `bash run_all.sh learning` | 2.08 | logged output |
| Near-zero pilot improvement and paired wins | `bash run_all.sh learning` | 2.08 | logged output |
| Supplementary Section S1, proofs | `bash run_all.sh theory` | 0.40 | numerical coefficients; proofs are in the paper |
| Supplementary Section S2, sign, phase and timing | `bash run_all.sh theory` | 0.40 | analytic |
| Supplementary Section S3, shared backward slot | `bash run_all.sh theory` and `bash run_all.sh learning` | 2.48 | analytic and logged output |
| MNIST training smoke run, 250 steps | `bash run_all.sh smoke_train` | 1.15 | dataset; excludes download |
| Full MNIST arm | `bash run_all.sh train_mnist` | not measured | training |
| Full CIFAR-10 arm | `bash run_all.sh train_cifar` | not measured | training |
| Full CDL CIFAR-10 arm | `bash run_all.sh train_cifar_cdl` | not measured | training |

The training targets select one arm and seed. CIFAR targets default to CUDA and accept `DEVICE=cpu`; the underlying entry points expose other arms and seeds. The CIFAR seed master entropy was not found; the entry points use the documented substitute, entropy 0, so new runs will not reproduce the original random streams. The near-zero pilot percentage depends on an averaging convention not specified in the paper. Table PDFs compile, but page-layout equivalence was not measured.

## Known discrepancies

- ID 77: the paper reports 4 qualifying pairs; the definition in the text gives 6, and 4 only if only the first minimum below 0.1 is counted.
- ID 220: the paper says “at most 2.09%”; the computed maximum is 2.0914%.
- ID 304: the paper states b > 0.227; the exact boundary is 0.227095.

## Third-party datasets

CIFAR-10 and MNIST are downloaded at run time; no datasets or model checkpoints are included. CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html; the original distributor does not specify a clear license. MNIST: http://yann.lecun.com/exdb/mnist/; the original page does not specify clear terms; [TensorFlow's distribution documentation](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data) identifies CC BY-SA 3.0. Check the terms of the distribution used.

Citation: to be added.
