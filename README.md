# WaveFill-Net
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25107432.svg)](https://doi.org/10.5281/zenodo.25107432)

**Imputing a missing laser wavelength so that a tree-species classifier trained on complete
multispectral LiDAR can be reused unchanged.**

Multispectral airborne laser scanners record each point at several wavelengths. When one
wavelength is unavailable, classifiers trained on complete data lose accuracy. WaveFill-Net is
a small per-point imputer (0.14 M parameters) that predicts the channels of the missing
wavelength from the point coordinates and the remaining wavelengths. Instead of reproducing
the measured values, it is trained **through the frozen classifier**: the classifier's features
of the filled tree must match its features of the complete tree. The imputer is built from
Kolmogorov–Arnold network (KAN) layers modulated by a context pooled over the whole tree, in
two variants, **CM-FastKAN** and **CM-ReLU-KAN**.

![WaveFill-Net pipeline](docs/images/pipeline.png)

## Results

6326 trees of nine species, scanned by **HeliALS** (1550 / 905 / 532 nm) and **Optech Titan**
(1550 / 1064 / 532 nm). Average overall accuracy (%) over the three missing-wavelength
scenarios, mean ± SD over five seeds:

| Method | HeliALS PTv2 | HeliALS DGCNN | HeliALS PointNet | Titan PTv2 | Titan DGCNN | Titan PointNet |
|---|---|---|---|---|---|---|
| kNN imputation | 66.54 ± 1.32 | 51.91 ± 1.55 | 48.86 ± 4.35 | 68.77 ± 1.71 | 62.61 ± 1.90 | 60.65 ± 1.88 |
| ModDrop | 67.01 ± 3.17 | 62.69 ± 2.86 | 65.00 ± 0.74 | 70.03 ± 2.96 | 63.79 ± 1.80 | 67.05 ± 0.95 |
| DGD student | 67.39 ± 2.34 | 63.02 ± 1.63 | 52.30 ± 15.11 | 71.80 ± 2.29 | 65.08 ± 2.43 | 65.87 ± 1.77 |
| **CM-FastKAN** (ours) | 74.38 ± 2.40 | 59.86 ± 3.40 | 64.27 ± 1.45 | 72.89 ± 1.42 | 64.06 ± 2.08 | 67.01 ± 1.01 |
| **CM-ReLU-KAN** (ours) | 74.92 ± 1.97 | 59.42 ± 3.12 | 65.88 ± 1.57 | 72.70 ± 1.66 | 64.81 ± 1.81 | 67.60 ± 1.44 |
| *Retrained per wavelength* | 73.60 ± 1.46 | 69.69 ± 1.46 | 70.61 ± 1.06 | 72.85 ± 0.86 | 68.31 ± 0.60 | 69.01 ± 1.18 |
| *Complete input* | 76.75 ± 3.04 | 71.78 ± 1.81 | 72.67 ± 2.33 | 75.65 ± 1.59 | 72.71 ± 1.18 | 72.47 ± 1.14 |

With Point Transformer V2, one frozen classifier with WaveFill-Net is within 1 point of
three classifiers retrained for each missing wavelength. With every backbone, it is more
accurate than every imputation baseline (zero, mean, linear regression, kNN, missForest,
HyperImpute and ReMasker over five seeds; DiffPuter, run with one seed, on that seed).

**Classifier-targeted, not radiometric.** Training the same network to reproduce the measured
values lowers its fill error but also its accuracy: what matters is what the classifier uses.

![Fill error against accuracy](docs/images/rmse_vs_accuracy.png)

**Example test trees** (HeliALS, 1550 nm missing): the filled intensity and the classifier's
prediction for kNN, the reconstruction-loss imputer and WaveFill-Net.

![Example test trees](docs/images/tree_examples.png)

## Installation

Two conda environments: `myenv` (PyTorch 2.4, CUDA 11.8) for everything, and `hyperimpute`
(CPU) for the HyperImpute baseline only.

```bash
conda env create -f environment/myenv.yml
conda env create -f environment/hyperimpute.yml
```

The notes at the top of each file list the extra package indexes. PTv2 needs the `pointops`
CUDA extension, built from source (Pointcept, `libs/pointops`). The scripts find both
environments through conda; set `PY` and `HYP_PY` to use other Python interpreters.

## Data

The trees and their train / test flags come from the multispectral dataset of arXiv
[2504.14337](https://arxiv.org/abs/2504.14337) (`data/*.csv`).

```bash
# HeliALS: raw LAS files -> data/helials/npy_benchmark
python data_prep/prepare_helials.py --input-folder /path/to/raw/HeliALS/las \
    --output-folder data/helials/npy_benchmark \
    --partition-csv data/training-and-test-segments-with-species.csv --target-points 1024
# Optech Titan: data/titan/raw_las -> data/titan/npy
python -m data_prep.prepare_titan
```

Every tree is reduced to 1024 points, with xyz on the unit sphere and spectral values scaled
with bounds from the non-test trees only. The split (`splits/benchmark_split.csv`) keeps the
5261 test trees fixed and re-draws 958 training / 107 validation trees for each seed.

## Pretrained checkpoints

Release [v1.0](https://github.com/said-ohamouddou/WaveFill-Net/releases/tag/v1.0) holds,
for both datasets, the three backbones and the five seeds:
- the frozen classifiers trained on complete trees, `runs/<dataset>/<backbone>/full/seed<s>/model.pt`;
- the CM-FastKAN (`cmkan`) and CM-ReLU-KAN (`cmrelukan`) imputers trained through them,
  `runs/<dataset>/<backbone>/imputers/<method>/seed<s>/imputer.pt`.

Both are the reported checkpoints (highest validation accuracy). Download the archives and
`SHA256SUMS.txt` into the repository root:

```bash
sha256sum -c SHA256SUMS.txt
unzip WaveFill-Net_checkpoints_helials.zip
unzip WaveFill-Net_checkpoints_titan.zip
```

An imputer works only with the classifier it was trained through (same dataset, backbone and
seed). With the prepared data in place, the training command finds the checkpoints and only
evaluates them on the test set:

```bash
python -m wavefill_net.train --dataset helials --backbone ptv2 --method cmkan
```

## Training and evaluation

All commands run from the repository root and take `--dataset helials|titan`.

```bash
# one stage at a time
python train_classifiers.py --dataset helials --method full              # frozen classifiers
python -m wavefill_net.train --dataset helials --method cmkan            # WaveFill-Net
python -m baselines.classical_fill --dataset helials --fill knn          # a baseline
python make_tables.py --dataset helials                                  # result tables

# everything (resumable; finished runs are skipped)
bash smoke_test.sh helials        # every stage at a tiny budget, under an hour
bash run_all.sh                   # every method, dataset and backbone, five seeds
bash ablation_studies/objective.sh
bash ablation_studies/context.sh
python -m ablation_studies.transfer

python -m pytest tests            # unit tests (GPU)
```

`--help` lists the options of each script; `--seeds`, `--tag` and `--force` are shared.
Results go to `runs/<dataset>/<backbone>/` and the tables to its `tables/` folder.

## Evaluation protocol

- **Same data:** every method uses the same split, and seed *s* means the same training trees,
  the same torch seed and, for imputers, the frozen classifier of seed *s*.
- **Same selection:** every learned method keeps the checkpoint with the highest validation
  accuracy (DiffPuter: lowest validation loss); no method is selected on test data.
- **Same metrics:** overall accuracy and macro-F1 with each wavelength missing, averaged over
  the three wavelengths within a seed, then mean ± SD over seeds; the RMSE of the filled
  values; end-to-end time per tree on the same machine.
- **Same capacity:** all WaveFill-Net variants have about the parameter count of a 256-wide MLP.

## License

[MIT](LICENSE)
