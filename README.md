# Post-hoc XAI Benchmark for CNN Image Classifiers

Supplementary code for the paper:

> *Cross-Domain Benchmarking of Post-hoc Explainability Methods for CNN-Based Image Classification*

The project compares 13 post-hoc explanation methods, quantitatively (4 metrics) and qualitatively (attribution
maps), on CNN models that share their convolutional blocks and classification head, trained on three image domains.
The shared design reduces, but does not remove, the effect of the model on differences between domains. Each domain reproduces the
configuration used to produce the results reported in the paper.

| Case study | Data | Task | Input |
| --- | --- | --- | --- |
| EuroSAT | Sentinel-2 multispectral patches | 10-class land use (softmax) | 64×64×13 |
| Pneumonia | Pediatric chest X-rays | NORMAL vs PNEUMONIA (sigmoid) | 244×244×1 |
| Leaf disease | PlantVillage leaf images | 15-class disease (softmax) | 64×64×3 |

## Models

All three domains use the same backbone, defined in `model/cnn.py`: four Conv2D blocks (32, 64, 128 and 256
filters, 3×3 kernels, each followed by BatchNorm and 2×2 max-pooling, with dropout 0.2 after the first and third
blocks), global average pooling, a 64-unit dense layer with L2 regularization and dropout 0.5, and a classification
head. Only the input shape, the output head and the training setup follow each dataset:

| | EuroSAT | Pneumonia | Leaf disease |
| --- | --- | --- | --- |
| Conv padding | same | valid | valid |
| Output | 10-way softmax | 1 sigmoid unit | 15-way softmax |
| Loss | categorical CE, label smoothing 0.2 | binary CE | categorical CE |
| Optimizer | Adam, lr 1e-5, weight decay 1e-3 | Adam, lr 1e-3 | Adam, lr 1e-3 |
| Extra | activity L2 (1e-5), mixed precision (evaluated in float32), class weights, augmentation | class weights | augmentation |

## Explanation methods

The same methods and settings (`xai/config.py`) are used in every domain, plus a random map as reference:

| Method | Family |
| --- | --- |
| Saliency | Gradient |
| SmoothGrad | Gradient |
| Integrated Gradients | Gradient |
| Grad-CAM | CAM |
| Grad-CAM++ | CAM |
| Score-CAM | CAM |
| SHAP (GradientExplainer) | Perturbation |
| LIME | Perturbation |
| Occlusion | Perturbation |
| LRP, with Basic, Epsilon, Gamma and Alpha-Beta rules | Relevance |
| Random (reference) | - |

## Quantitative evaluation

Every method explains the predicted class of correctly classified, class-balanced test images. Maps are taken in
absolute value and summed over channels; the baseline is the zero image in model-input space.

| Metric | Description | Better |
| --- | --- | --- |
| Faithfulness | Area under p0 - p as the top-ranked pixels are inserted into the baseline (10 steps) | lower |
| Selectivity | Area between the least- and most-relevant-first patch-deletion curves, divided by p0 (ABPC) | higher |
| Robustness | Mean SSIM between the normalised map and maps of 10 noisy copies (sigma = 0.1 x value range) | higher |
| Sensitivity | Mean absolute difference between the normalised map and maps of 5 noisy copies (sigma = 0.05 x range) | lower |

Faithfulness and selectivity are summarised only over images whose baseline score is below half the image's
score (`n_informative`). The chest X-ray model predicts PNEUMONIA for the zero image, so X-ray faithfulness covers
NORMAL images only, and `checks/rescore_reference.py` scores selectivity of PNEUMONIA images with real NORMAL X-rays as the
baseline. The summary also gives `faithfulness_norm` (faithfulness divided by the score gap between image and
baseline) and `robustness_pooled` (SSIM on maps resized to
a common 16x16 grid, so every method is compared at the same resolution). Constant maps are counted in
`n_constant` and left out of every metric. Selectivity ranks patches by their mean attribution, so partial edge
patches are not pushed to the end. Per-image values, runtimes and GPU memory go to `results/<domain>/per_image.csv`.

## Qualitative evaluation

Attribution maps of every method are overlaid on the input image for side-by-side visual comparison. The
evaluation stores every map it scores in `results/<domain>/maps/`; `xai.visualization.save_attribution_maps` turns
them into figures. The notebooks additionally show Grad-CAM/Grad-CAM++ across convolutional layers and maps
for confidently classified examples.

## Repository structure

```
├── data/README.md              dataset download and folder layout
├── model/
│   ├── cnn.py                  per-domain CNN architectures and training callbacks
│   ├── runtime.py              seeding and GPU setup
│   └── loaders/                eurosat.py, pneumonia.py, leaf_disease.py
├── xai/
│   ├── config.py               methods, metric and per-domain settings
│   ├── domains.py              data, model, sampling and background per domain
│   ├── explainers.py           the 13 explainers plus the random reference
│   ├── lrp.py                  layer-wise relevance propagation (Basic, Epsilon, Gamma, Alpha-Beta)
│   ├── evaluator.py            metrics, resumable run loop, summary with bootstrap CIs
│   └── visualization.py        attribution-map figures and plotting helpers
├── splits/                     fixed split manifests and EuroSAT training statistics
├── notebooks/                  one end-to-end notebook per case study
├── split_pneumonia.py          patient-level split of the chest X-ray release
├── train_{eurosat,pneumonia,leaf}.py
├── evaluate.py                 benchmark run per domain
├── analysis.py                 statistical tests
├── sensitivity.py              one-factor sensitivity of the rankings
├── make_figures.py             qualitative figures
├── checks/                     reference runs and checks behind statements in the paper
├── models/                     created by the training scripts
└── results/                    created by the evaluation scripts
```

## Reproducing the results

Tested with Python 3.12 and 3.13 (the reported runs, on Kaggle T4 GPUs). A GPU is recommended for training.

```bash
pip install -r requirements.txt
```

**1. Get the data** into `data/` as described in [`data/README.md`](data/README.md).

**2. Train** (writes `models/<domain>.keras` and its training history):

```bash
python train_eurosat.py
python split_pneumonia.py      # patient-level split, already in splits/pneumonia_split.csv
python train_pneumonia.py
python train_leaf.py
```

**3. Evaluate** (writes `results/<domain>/per_image.csv`, `summary.csv`, `sample.csv`, `run_info.json` and the
maps):

```bash
python evaluate.py --domain eurosat
python evaluate.py --domain pneumonia
python evaluate.py --domain leaf
```

Runs are resumable: rerunning skips (image, method) pairs already in `per_image.csv`. Use `--methods`,
`--metrics`, `--per_class` or `--limit` for partial runs; `--help` lists all options.

**4. Statistics, sensitivity and figures** (reads the files from step 3):

```bash
python analysis.py                          # Friedman, Wilcoxon-Holm, Cliff's delta, cost: ranks, pairwise, best_vs_all, cost
python sensitivity.py --domain leaf         # ranking under changed seeds, settings, steps, patch, baseline, noise
python -m checks.check_smooth_random --domain leaf  # Random (CAM grid) reference
python -m checks.rescore_reference                  # X-ray PNEUMONIA selectivity with NORMAL references
python make_figures.py --domain leaf        # qualitative figure from the stored maps
```

The other scripts in `checks/` reproduce the checks quoted in the paper text and run the same way from the
repository root: `classification_report` (test-set report and confusion matrix), `check_leaf_localisation` (share of top attributions on the leaf), `check_pneumonia_artifacts`
(patient overlap, baseline predictions, border band, laterality marker, Score-CAM masks), `check_reference_baseline`
and `check_reference_stability` (NORMAL reference baseline), `check_one_per_patient` (X-ray tests with one image per
patient), and the object-level check: `make_lung_masks` (lung masks of the evaluated X-rays), `check_map_sanity`
(share of the strongest attributions on the leaf or in the lungs, trained and randomly initialised network) and
`summarize_map_sanity`.

**5. Explore**: each notebook in `notebooks/` walks through data loading, classification performance,
attribution maps and the metric table for its case study, using the trained model from step 2.

## Citation

If you use this code, please cite this repository. Citation details are in [`CITATION.cff`](CITATION.cff), also
available through GitHub's "Cite this repository" button.

## License

Code is released under the MIT License. The datasets keep their own licenses, listed in
[`data/README.md`](data/README.md).
