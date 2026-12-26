# MEDUSA-HR

### Machine learning Enabled Deisotoping and Untargeted Spectra Analysis for High-Resolution Mass Spectrometry

This is the official code repository for the *Nature Communications* article:

> **[Automatic recognition of Pd ions in high-resolution mass spectra of multicomponent samples without visible fine isotope structures](https://www.nature.com/articles/s41467-026-77431-1)**
> Pavel E. Gurevich, Konstantin S. Kozlov, Artem S. Silverstov, Lev E. Nersesyan, Nikita I. Kolomoets, Valentina V. Ilyushenkova, Julia V. Burykina, Daniil A. Boiko, Artem P. Vorozhtsov, and Valentine P. Ananikov. *Nature Communications* **17**, 10748 (2026). DOI: [10.1038/s41467-026-77431-1](https://doi.org/10.1038/s41467-026-77431-1).

MEDUSA-HR extends the original [MEDUSA](https://github.com/Ananikov-Lab/medusa) framework to high-resolution mass spectrometry (HR-MS) for automated deisotoping, element recognition (Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br), and formula presence verification in multicomponent spectra.

---

## Installation

First, create an environment and install the required dependencies (recommended: Python 3.9):

```bash
conda env create -f environment.yml
conda activate medusa_hr
```

Or using `pip` (Python 3.9, `pip 24.0`):

```bash
pip install -r requirements.txt
```

Next, install the package in editable mode to make both the Python API and the `medusa` command-line tool available in your environment:

```bash
pip install -e . --no-deps
```

Alternatively, you can still register the package via the legacy `.pth` installer (`python install_package.py install` / `uninstall` / `check`) and invoke the CLI as `python -m mass_automation ...`.

To verify the environment setup, run:

```bash
python test_env.py
medusa --help
```

---

## Command-Line Interface (CLI)

MEDUSA-HR provides the `medusa` command (also available via `python -m mass_automation`) supporting `.mzXML` files as well as two-column tabular spectra (`.csv`, `.tsv`, `.txt` with `m/z` and `intensity`). See [docs/cli.rst](docs/cli.rst) for the complete reference.

### 1. Full spectrum analysis (`analyze`)

Deisotopes a spectrum with `MultiDeisotoper` and predicts target elements for each isotopic distribution:

```bash
medusa analyze spectrum.mzXML --output results.csv --plot pd_hits.png --plot-element Pd --threshold 0.5
```

Filter results to specific elements or switch among the 5 bundled neural architectures (`two_encoders_augmented`, `two_encoders`, `single_encoder`, `two_channels`, `mlp`), or pass custom finetuned weights:

```bash
medusa analyze spectrum.csv --filter-element Pd --model two_encoders --output pd_only.json
medusa analyze spectrum.mzXML --weights custom.ckpt --elements Pd,Ni,Cu,Ag,Cl,Br --output out.csv
```

### 2. Predict elements for isolated isotopic distributions (`predict-iso`)

Run element classification directly on peak lists or a CSV/JSON batch file:

```bash
medusa predict-iso \
  --mz "396.04815,397.05459,398.04022,399.05305,400.04995" \
  --ints "1.0,0.22053,0.98608,0.21574,0.02625"

medusa predict-iso --input distributions.csv --output predictions.json
```

### 3. Verify presence of molecular formulas (`check`)

Check one or multiple formulas against an experimental spectrum using `check_presence` and optionally render comparison plots:

```bash
medusa check spectrum.mzXML --formula C27H36N2H:1 --plot compare.png
medusa check spectrum.csv --formulas-file candidates.txt --output check_results.csv --plot-dir plots/
```

### 4. Standalone deisotoping (`deisotope`)

Run graph-based deisotoping (`MultiDeisotoper`), export cluster summaries and per-peak cluster assignments (directly compatible with `medusa predict-iso --input`), and optionally save a labeled spectrum plot:

```bash
medusa deisotope spectrum.mzXML --output clusters.csv --peaks-output labeled_peaks.csv --plot deisotoped.png
```

---

## Python API

### Simple operations with mass-spectra

To open an `.mzXML` experiment:

```python
from mass_automation.experiment import Experiment

exp = Experiment('/path/to/spectrum.mzXML', n_scans=128, n_points=6)
spectrum = exp[0]
masses = spectrum.masses
ints = spectrum.ints
```

To load a single spectrum from a two-column `.csv`, `.tsv`, or `.txt` file:

```python
from mass_automation.experiment import Spectrum

spectrum = Spectrum.from_csv('/path/to/spectrum.csv')
```

See more details on working with MEDUSA in [documentation](docs/quick_start.rst).

### Elements identification

To run the neural-network classifier on an isotopic distribution:

```python
from mass_automation.formula.hr.nn_model import ElementClassifier
from mass_automation.formula.hr.final_architectures import LTTwoEncoders

model = ElementClassifier(
    Model=LTTwoEncoders,
    weights="data/models_hr/NNModels/two_encoders_augmented_1.ckpt",
)

mz = [...]    # list or array of m/z values (2 to 25 peaks)
ints = [...]  # list or array of peak intensities (normalized automatically)
isodistribution = (mz, ints)

probas = model.predict_proba(isodistribution)
preds = model.predict(isodistribution, threshold=0.5)
```

- Model evaluation on the experimental test dataset is demonstrated in [nn_model_usage.ipynb](research/pd_finder/nn_model_usage.ipynb).
- The end-to-end spectrum processing pipeline is demonstrated in [full_pipeline.ipynb](research/pd_finder/full_pipeline.ipynb).

### Model training and finetuning

Model training and finetuning for onboarding new elements are implemented in [finetune.py](research/new_element_onboarding/finetune.py). For details, see [research/new_element_onboarding/README.md](research/new_element_onboarding/README.md).

### Dataset generation

Synthetic isotopic distribution dataset generation is implemented in [dataset_generator.py](research/dataset_generation/dataset_generator.py). For details, see [research/dataset_generation/README.md](research/dataset_generation/README.md).

### Data

Model architectures discussed in the paper are available in [final_architectures.py](mass_automation/formula/hr/final_architectures.py). Their weights are available in [data/models_hr/NNModels](data/models_hr/NNModels).

Test datasets are available in [data/datasets/test_dataset_hr.pkl](data/datasets/test_dataset_hr.pkl) and [data/datasets/test_dataset_hr_extended.pkl](data/datasets/test_dataset_hr_extended.pkl).

### Classical ML models

Classical machine learning models (including the combined estimator used by the sklearn-based element classifier) are **not** shipped in this repository. Download them from Zenodo: [https://doi.org/10.5281/zenodo.20445747](https://doi.org/10.5281/zenodo.20445747).

To use the classical `ElementClassifier` in [`mass_automation/formula/hr/model.py`](mass_automation/formula/hr/model.py), set the path to your downloaded `.pkl` file in [`mass_automation/formula/hr/__init__.py`](mass_automation/formula/hr/__init__.py):

```python
COMB_CLASSICAL_MODEL_PATH = "/path/to/classic/ml/model.pkl"  # e.g. path to ML_combination.pkl from the Zenodo archive
```

Then:

```python
from mass_automation.formula.hr.model import ElementClassifier

clf = ElementClassifier()
# clf(isodistribution) or clf.predict_proba(...) — see model.py
```

The neural-network workflow and CLI above use `mass_automation.formula.hr.nn_model.ElementClassifier` and do **not** require this step; only the classical sklearn-based classifier reads `COMB_CLASSICAL_MODEL_PATH`.

---

## Citation

If you use MEDUSA-HR in your research, please cite our *Nature Communications* paper (machine-readable metadata is also provided in [CITATION.cff](CITATION.cff)):

```bibtex
@article{Gurevich2026MedusaHR,
  author  = {Gurevich, Pavel E. and Kozlov, Konstantin S. and Silverstov, Artem S. and Nersesyan, Lev E. and Kolomoets, Nikita I. and Ilyushenkova, Valentina V. and Burykina, Julia V. and Boiko, Daniil A. and Vorozhtsov, Artem P. and Ananikov, Valentine P.},
  title   = {Automatic recognition of Pd ions in high-resolution mass spectra of multicomponent samples without visible fine isotope structures},
  journal = {Nature Communications},
  year    = {2026},
  month   = {sep},
  volume  = {17},
  number  = {1},
  pages   = {10748},
  doi     = {10.1038/s41467-026-77431-1},
  url     = {https://www.nature.com/articles/s41467-026-77431-1}
}
```
