# New elements onboarding 

## 1. Data requirements

* Data should be in the format of a list of dictionaries.
* Each dictionary should contain the following keys:
    - "mz": list of m/z values
    - "intensity": list of intensities
    - "formula": formula of the compound

### Train data generation with our pipeline

To generate the train data, you can use our pipeline. For more details, see the [README](../../research/dataset_generation/README.md) file.

## 2. Model requirements

* The finetuning code is implemented specifically for the LTTwoEncoders model.

## 3. Usage

1. The finetuning code is implemented in the `finetune.py` file. It has two CLI arguments:
    - `--mode`: the mode of the finetuning. It can be `retrain` for retraining the model from scratch, `finetune` for finetuning the model with frozen conv layers, or `both` for both experiments.
    - `--config`: the path to the configuration file.

2. The configuration file is a JSON file that contains the following keys:
    - `train_data_path`: the path to the training data.
    - `test_data_path`: the path to the test data.
    - `pretrained_ckpt_path`: the path to the pretrained model (need for `finetune` and `both` modes).
    - `retrain_save_path`: the path to save the retrained model.
    - `finetune_save_path`: the path to save the finetuned model.
    - `retrain_name`: the name of the retrained model.
    - `finetune_name`: the name of the finetuned model.
    - `lr`: the learning rate.
    - `max_epochs`: the maximum number of epochs.
    - `batch_size`: the batch size.
    - `val_split`: the validation split.
    - `test_like_val`: whether to use the test data as the validation data (for logging purposes).
    - `n_elements`: the number of target elements.
    - `elements_list`: the list of target elements.
    - `accelerator`: the accelerator to use. **PAY ATTENTION** that medusa_hr environment has `torch` that works with CUDA 10. So, it won't work with more recent versions of CUDA. Thus, it is recommended to use `cpu` accelerator.
    - `devices`: the devices to use.

3. To use the script, activate the conda  `medusa_hr` environment and run the following command <u>from `research/new_element_onboarding/` directory</u>:

```bash
python finetune.py --mode <mode> --config <config_file>
```

4. The training logs will be saved in the `logs` directory. You can use the `tensorboard` command to view the logs:

```bash
tensorboard --logdir=./logs
```

5. The models will be saved in the `checkpoints` directory.

## 4. Our results

We performed the toy experiment for the new element onboarding:

* We took original training set, but excluded all bromine (Br) compounds, and trained our dual encoder model from scratch on this data.
* Next, we added 100, 500, 1000, 5000, and 8000 bromine compounds to the training set, and  trained from scratch / finetuned the model with frozen conv layers on each of these subsets. 
* We took 100 epochs for retraining and 50 epochs for finetuning. Learning rate was 2e-5 for retraining and 1e-5 for finetuning.
* Experiment configurations are available in the `configs` directory (e.g. `configs/train_add_100_br_config.json`).
* Br ROC AUC values are presented in the table below (random seed 42):

| Number of labeled Br compounds | ROC AUC retrained | ROC AUC finetuned |
|------------------------------------|---------|---------|
| 100                                | 0.9243 | **0.9441** |
| 500                                | **0.9712** | 0.9695 |
| 1000                               | 0.9662 | **0.9690** |
| 5000                               | 0.9693 | **0.9739** |
| 8000                               | 0.9761 | **0.9789** |

## 5. General tips for adding new elements

1. First of all, check the isotopic distribution of desired element. If element is monoisotopic, the model will not be able to recognize it.
2. Good results were achieved even with 100 Br compounds. However, it may depend on the element's isotopic distribution.
3. For bromine, finetuning generally worked better than retraining from scratch. However, for some other elements (e.g. Pd, Cl) the best results were achieved by retraining from scratch. In terms of loss function, finetuning works better than retraining. 
4. For most elements, performance increased when bromine compounds were labeled. Contrastive learning works! 