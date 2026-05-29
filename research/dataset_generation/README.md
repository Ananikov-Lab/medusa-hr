# Dataset Generation

Here we present a pipeline for generating a dataset of mass spectrometry data. The pipeline is implemented in the `dataset_generator.py` file. It uses formulae from the PubChem database and generates isotopic distributions of the compounds. The dataset is saved in the `data` directory. 

## Usage

To run the pipeline, activate the conda  `medusa_hr` environment and run the following command:

```bash
python dataset_generator.py
```

The code makes checkpoints during generation in case of crash and has two CLI arguments:
- `--no-resume`: Start fresh without loading checkpoint (default: resume from checkpoint)
- `--fresh-start`: Delete existing checkpoint and start completely fresh

Pipeline configuration is set in the `config.json` file.

- `target_elements`: the list of target elements.
- `non_targets_max_size`: the maximum number of compounds without target elements to include in the dataset.
- `targets_max_size`: the maximum number of compounds with given target element to include in the dataset.
- `min_fwhm`: the minimum fwhm to use in Lorentzian convolution.
- `max_mass`: the maximum mass of compound to include in the dataset.
- `save_dir`: the directory to save the dataset.
- `dataset_name`: the name of the dataset.
- `formula_path`: the path to the file with formulae.
- `save_interval`: the interval to save checkpoint.
- `progress_interval`: the interval to print progress.

Logs are saved in the `logs` directory.

## Dataset structure

The dataset is a list of dictionaries with the following keys:
- `formula`, str: formula of the compound.
- `mz`, ndarray[float]: the m/z values of the isotopic distribution.
- `intensity`, ndarray[float]: the intensities of the isotopic distribution.
- `targets`, tuple[int]: the targets of the compound.


## Check Element Presence

If you want to regenerate dataset with new target elements, you can use the `check_element_presence.py` script to check how many compounds in the formulae dataset contain the given target element.

```bash
python check_element_presence.py <element>
```

The script will print the number to the console.