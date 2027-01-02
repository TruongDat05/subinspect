# SubInspect

[Paper (PDF)](paper/SubInspect.pdf) · [LaTeX source](paper/SubInspect.tex) · [Figure 1](paper/figures/Figure_1.pdf)

SubInspect studies how local image features affect defect detection and localization when only a few normal examples are available. It builds on [SubspaceAD](https://arxiv.org/abs/2602.23013v3) and extends the evaluation protocol to metal parts in MPDD.

The implementation fits a separate PCA model to either frozen DINOv2 patch descriptors or local HOG descriptors for each product category. Squared reconstruction errors give descriptor scores. The image score averages raw descriptor scores at or above their 99th percentile, **before** spatial reconstruction or smoothing. Pixel metrics use raw maps and ground truth at each image's original resolution.

The DINOv2 protocol is **`paper-v1`**; the local gradient baseline is **`hog-v1`**. They share support selection, rotations, PCA, raw-score evaluation and aggregation. Each branch fits its own mean and basis; features and scores are never fused. Only **MVTec AD and MPDD** are supported. These implementations are not a claim of identical results to the authors' released implementation.

**Status:** Both DINOv2 + PCA and HOG + PCA are implemented. Benchmark results on the real datasets are pending.

The linked SubInspect manuscript is an earlier draft and still describes the previous released-code protocol. Use this README and the configurations below for the current implementation; do not mix results from the two protocols.

## Quick start

Use Python 3.11 or later. The [version constraints](constraints-tested.txt) were tested on Linux with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-tested.txt -e '.[test]'
python -m pytest -q
```

Download [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) or [MPDD](https://github.com/stepanje/MPDD) and point `--root` to the directory containing the categories. Keep the original splits. For MPDD, use either `validation/` or `test/` for held-out images.

First check the hardware choice, validate the data, and run one-shot inspection on the bottle category:

```bash
subinspect doctor --config configs/mvtec.yaml
subinspect check --config configs/mvtec.yaml --root datasets/mvtec
subinspect run --config configs/mvtec.yaml --root datasets/mvtec --category bottle --k 1 --seed 42 --output results/paper-v1
```

For MPDD, use [configs/mpdd.yaml](configs/mpdd.yaml), `datasets/mpdd` and a category such as `bracket_black`. The first run may download the [DINOv2-G checkpoint](https://huggingface.co/facebook/dinov2-with-registers-giant/tree/8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb).

For HOG, use [configs/mvtec_hog.yaml](configs/mvtec_hog.yaml) or [configs/mpdd_hog.yaml](configs/mpdd_hog.yaml). This branch computes real local gradient descriptors on CPU and needs no model download:

```bash
subinspect doctor --config configs/mvtec_hog.yaml
subinspect run --config configs/mvtec_hog.yaml --root datasets/mvtec --category bottle --k 1 --seed 42 --output results/paired
subinspect run --config configs/mpdd_hog.yaml --root datasets/mpdd --category bracket_black --k 1 --seed 42 --output results/paired
```

Keep the same `image_res`, `aug_count`, category, shot and seed across the two branch configurations. Their support manifests then contain the same ordered IDs and rotation angles. Replay consumes those recorded views. `method` defaults to `dinov2` for older configurations; the HOG YAMLs explicitly select `method: hog`.

Giant float32 weights alone exceed 4 GiB. On a 4 GiB GPU, `device: auto` selects CPU; it does not substitute a smaller backbone. CPU runs are supported but substantially slower. `doctor` does not download weights and its memory reserve is a heuristic, not a measured peak requirement.

## Evaluation

The protocol uses 1, 2 or 4 normal images per category and five seeds (42 through 46). Each run records the support images and rotation angles for replay. The evaluator reports image AUROC, image average precision, pixel AUROC and AU-PRO. It averages categories equally within each seed, then reports the mean and sample standard deviation across seeds.

Canonical settings are frozen DINOv2-G, input 672×672, **1-based blocks 22–28**, mean feature fusion, original support plus 30 rotations (transistor: originals only), and PCA explained variance 0.99. PCA and projection use float64. Localization uses bilinear upsampling to native resolution and a Gaussian with sigma 4, radius 16 and reflected boundaries. Exact AU-PRO integrates all tied-score groups up to FPR 0.3, with equal 8-connected-region weights.

HOG uses the same original support views and PIL bicubic RGB resize. On the full image it computes grayscale `0.299R + 0.587G + 0.114B`, centered differences with replicated boundaries, unsigned 9-bin circular orientation votes and hard 8×8 cells. A 32×32 window contains nine overlapping 2×2-cell blocks, each normalized with L2-Hys (clip 0.2, epsilon 1e-5). Concatenating blocks gives **324 dimensions**. Window stride 16 yields **41×41 descriptors** at 672 px. There is no gamma correction, whole-window normalization or spatial interpolation between orientation cells.

Each HOG window residual contributes uniformly over its 32×32 footprint. Dividing by the actual pixel coverage (one, two or four windows) forms the dense input-resolution map. This map is resized to native resolution and smoothed by the same Gaussian as DINOv2. HOG image scores pool the raw **window** residuals before coverage reconstruction. Directly resizing the 41×41 window grid would not implement the specified overlap rule. HOG descriptors and both PCA/projection stages use float64.

The paper leaves some conventions ambiguous. This implementation interprets layers 22–28 as 1-based block outputs (`hidden_states[0]` is the embedding), uses NumPy's linear 99th percentile and includes all tied patch scores at the cutoff. Gaussian radius 16 and reflected boundaries are explicit implementation choices. These choices differ from the released script's negative layer indices, dense-map pooling and 3×3 blur. Perfect binary maps have AU-PRO 1.0; constant tied maps have AU-PRO@0.3 0.15 under linear tie-group interpolation.

After the first real category run is checked, launch the complete grids separately:

```bash
subinspect benchmark --config configs/mvtec.yaml --root datasets/mvtec --output results/paired
subinspect benchmark --config configs/mpdd.yaml --root datasets/mpdd --output results/paired
subinspect benchmark --config configs/mvtec_hog.yaml --root datasets/mvtec --output results/paired
subinspect benchmark --config configs/mpdd_hog.yaml --root datasets/mpdd --output results/paired
```

Each method has 225 category/shot/seed runs on MVTec AD and 90 on MPDD. Interrupted or invalid runs are recomputed, and complete runs with matching configuration, source and data fingerprints are reused. A complete summary requires all category/seed pairs for a shot count. Methods have separate output directories and summaries:

```text
<output>/<dataset>/<method>/summary.json
<output>/<dataset>/<method>/<category>/k<k>/seed<seed>/<identity>/
```

`method` is `dinov2` or `hog`. This layout prevents one branch's aggregate from overwriting the other. Existing DINOv2 artifact directories remain independently verifiable; new runs use the method-qualified layout.

The tested execution platform is Linux. A per-run file lock rejects a second process trying to overwrite the same active run. `progress.log` records support extraction, PCA completion, test batches and metric evaluation.

Each run saves `pca.npz`, an ordered support manifest, per-image scores and compressed patch-score/native-mask predictions. Every model, prediction and panel file has a SHA-256 checksum. Native maps are reconstructed from patch scores to avoid saving hundreds of dense copies per category. Metric accumulation uses temporary disk files under the run directory and releases them on completion or failure; provide working disk space for `8 × negative pixels + 16 × positive pixels` bytes per active run.

Verify a run without the dataset, weights or network:

```bash
subinspect verify --run /path/to/the/run-directory
```

The command checks artifact hashes, PCA consistency and independently recomputes all four metrics from the saved patch scores and masks. Replay consumes the recorded support IDs and angles, rather than sampling a new plan:

```bash
subinspect replay --manifest /path/to/the/run-directory/manifest.json --root datasets/mvtec --output results/replay
subinspect aggregate --config configs/mvtec.yaml --root datasets/mvtec --output results/paper-v1
```

Runs whose saved protocol differs from the selected branch's `paper-v1` or `hog-v1` protocol are rejected by replay/verification. Source, dependency or configuration changes can produce a new run identity; retain a fixed checkout and environment during a benchmark.

An independent offline check constructs the complete threshold curve on small fixtures, including perfect maps, constant ties and unequal regions:

```bash
python tools/verify_metrics.py
```

Passing tests validates the checked behavior; benchmark accuracy with pretrained Giant still requires the real datasets and actual runs.

To exercise real HOG extraction, fitting, inference, verification, resume and replay on both dataset layouts without downloading data or weights:

```bash
python tools/smoke_hog.py
```

The default smoke uses 672 px, 30 rotations and one shot. It generates clearly labeled synthetic images and writes artifacts plus `summary.json` under the ignored `results/hog-smoke/` directory. Its metric values verify execution only; they are not MVTec AD or MPDD benchmark results.

Run `subinspect --help` for benchmark, replay and aggregation commands.

## License

Adapted from [CLendering/SubspaceAD](https://github.com/CLendering/SubspaceAD/tree/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7) under the [Apache License 2.0](LICENSE).
