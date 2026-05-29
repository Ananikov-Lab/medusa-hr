import argparse
from mass_automation.formula.hr.final_architectures import LTTwoEncoders
import pickle as pkl
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
try:
    from .utils import train_test
except ImportError:
    from research.new_element_onboarding.utils import train_test
import torch
import json
import os


def get_pretrained_n_elements(state_dict: dict) -> int:

    final_layer_key = None
    for key in state_dict.keys():
        if key.startswith('mlp.') and key.endswith('.weight') and 'Linear' not in key:

            layer_idx = int(key.split('.')[1])
            if final_layer_key is None or layer_idx > int(final_layer_key.split('.')[1]):
                final_layer_key = key
    
    if final_layer_key is None:
        raise ValueError("Could not find final layer in state dict")
    

    final_layer_weight = state_dict[final_layer_key]
    n_elements = final_layer_weight.shape[0]  
    
    print(f"Detected {n_elements} elements in pretrained model from layer '{final_layer_key}'")
    return n_elements


def save_model_with_hyperparams(model: LTTwoEncoders, save_path: str) -> None:
    """
    Save model weights along with hyperparameters.
    
    Args:
        model: LTTwoEncoders model instance
        save_path: Path to save the model checkpoint
    """
    checkpoint = {
        'state_dict': model.state_dict(),
        'hyperparameters': {
            'elements_list': model.elements_list,
            'n_elements': model.n_elements,
            'lr': model.lr if hasattr(model, 'lr') else None,
        }
    }
    os.makedirs(save_path[:save_path.rfind("/")], exist_ok=True)
    torch.save(checkpoint, save_path)
    print(f"Model and hyperparameters saved to: {save_path}")


def load_model_hyperparams(checkpoint_path: str) -> dict:
    """
    Load hyperparameters from a model checkpoint.
    
    Args:
        checkpoint_path: Path to the model checkpoint
        
    Returns:
        Dictionary containing hyperparameters
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    if 'hyperparameters' in checkpoint:
        return checkpoint['hyperparameters']
    else:
        state_dict = checkpoint if isinstance(checkpoint, dict) and 'state_dict' not in checkpoint else checkpoint.get('state_dict', checkpoint)
        n_elements = get_pretrained_n_elements(state_dict)
        ELEMENTS = ["Pd", "Ni", "Cu", "Ir", "Ag", "Ru", "Cl"]
        dummy_elements_list = [ELEMENTS[i] for i in range(n_elements)]
        print("Warning: Loading old checkpoint format. Using dummy elements list.")
        return {
            'elements_list': dummy_elements_list,
            'n_elements': n_elements,
            'lr': None
        }


def freeze_conv_layers(model: LTTwoEncoders) -> None:
    """
    Freeze convolutional layers (conv_ints and conv_dm) while keeping MLP layers trainable.
    
    Args:
        model: LTTwoEncoders model instance
    """
    # Freeze convolutional layers
    for param in model.conv_ints.parameters():
        param.requires_grad = False
    for param in model.conv_dm.parameters():
        param.requires_grad = False
    
    # Ensure MLP layers remain trainable
    for param in model.mlp.parameters():
        param.requires_grad = True


def replace_final_layer(model: LTTwoEncoders, new_output_size: int, elements_list: list) -> None:
    """
    Replace the final layer of the MLP with a new layer for transfer learning.
    
    Args:
        model: LTTwoEncoders model instance
        new_output_size: Number of output classes for the new task
        elements_list: List of elements for the model
    """
    import torch.nn as nn
    
    mlp_layers = list(model.mlp.children())
    mlp_layers[-1] = nn.Linear(64, new_output_size)
    model.mlp = nn.Sequential(*mlp_layers)
    model.n_elements = new_output_size
    model.elements_list = elements_list
    
    print(f"Final layer replaced: 64 -> {new_output_size} classes")


def setup_trainer(experiment_name: str, max_epochs: int, accelerator: str,
                                        devices: int, log_savedir:str) -> pl.Trainer:
    """
    Setup PyTorch Lightning trainer with TensorBoard logging and checkpointing.
    
    Args:
        experiment_name: Name for the experiment
        max_epochs: Maximum number of training epochs
        accelerator: PyTorch Lightning accelerator (e.g., "gpu", "cpu")
        devices: Number of devices to use
        
    Returns:
        Configured PyTorch Lightning trainer
    """
    tb_logger = TensorBoardLogger(
        save_dir=log_savedir,
        name=experiment_name,
        version=None,
        default_hp_metric=False
    )
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"./checkpoints/{experiment_name}",
        filename="{epoch:02d}-{val_loss:.2f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
        save_last=True,
        save_weights_only=False,
        every_n_epochs=1
    )
    
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        logger=tb_logger,
        callbacks=[checkpoint_callback],
        accelerator=accelerator,
        devices=devices,
        deterministic=True,
        log_every_n_steps=10
    )
    return trainer


def run_retrain_experiment(dataset: torch.utils.data.DataLoader, config: dict) -> None:
    """
    Run experiment 1: Retrain model from scratch.
    
    Args:
        dataset: Training and validation dataset
        config: Configuration dictionary containing all experiment parameters
    """
    print("\n" + "="*50)
    print("EXPERIMENT 1: Retraining from scratch")
    print("="*50)
    
    model_retrain = LTTwoEncoders(lr=config["lr"], elements_list=config["elements_list"])
    
    trainer_retrain = setup_trainer(config["retrain_name"], config["max_epochs"], 
                                   config["accelerator"], config["devices"], config["tb_logs_path"])
    model_retrain.load_metrics()
    trainer_retrain.fit(model_retrain, dataset)
    trainer_retrain.test(model_retrain, dataset)
    
    save_model_with_hyperparams(model_retrain, config["retrain_save_path"])
    print("Experiment 1 completed. Model weights and hyperparameters saved.")


def run_finetune_experiment(dataset: torch.utils.data.DataLoader, config: dict) -> None:
    """
    Run experiment 2: Fine-tune with frozen conv layers.
    
    Args:
        dataset: Training and validation dataset
        config: Configuration dictionary containing all experiment parameters
    """
    print("\n" + "="*50)
    print("EXPERIMENT 2: Fine-tuning with frozen conv layers")
    print("="*50)
    print(f"Loading pretrained model from: {config['pretrained_ckpt_path']}")
    
    pretrained_hyperparams = load_model_hyperparams(config["pretrained_ckpt_path"])
    pretrained_n_elements = pretrained_hyperparams['n_elements']
    pretrained_elements_list = pretrained_hyperparams['elements_list']
    
    print(f"Loaded pretrained hyperparameters:")
    print(f"  - n_elements: {pretrained_n_elements}")
    print(f"  - elements_list: {pretrained_elements_list}")

    assert_msg = "For finetuning new set of elements should start exactly as an original elements set"
    assert config["elements_list"][:len(pretrained_elements_list)] == pretrained_elements_list, assert_msg

    model_finetune = LTTwoEncoders(lr=config["lr"] / 2, elements_list=pretrained_elements_list)
    checkpoint = torch.load(config["pretrained_ckpt_path"], map_location="cpu")
    state_dict = checkpoint.get('state_dict', checkpoint)  # Handle both old and new formats
    model_finetune.load_state_dict(state_dict)
    print("Pretrained weights loaded successfully!")
    
    if config["n_elements"] != pretrained_n_elements:
        replace_final_layer(model_finetune, config["n_elements"], config["elements_list"])
    else:
        model_finetune.elements_list = config["elements_list"]
        print(f"Architecture dimensions match ({pretrained_n_elements} elements). Using pretrained final layer.")
    
    freeze_conv_layers(model_finetune)
    
    trainable_params = sum(p.numel() for p in model_finetune.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model_finetune.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    trainer_finetune = setup_trainer(config["finetune_name"], config["max_epochs"] // 2, 
                                    config["accelerator"], config["devices"], config["tb_logs_path"])  
    model_finetune.load_metrics()
    trainer_finetune.fit(model_finetune, dataset)
    trainer_finetune.test(model_finetune, dataset)
    
    save_model_with_hyperparams(model_finetune, config["finetune_save_path"])
    print("Experiment 2 completed. Model weights and hyperparameters saved.")


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(
        description="Element Onboarding Training Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["retrain", "finetune", "both"],
        required=True,
        help="Training mode: 'retrain' (from scratch), 'finetune' (frozen conv), or 'both'"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to configuration JSON file (default: config.json)"
    )
    return parser.parse_args()


def main():
    print("CODE STARTS")
    """
    Main function to run selected experiment(s):
    1. Retrain model from scratch with new data
    2. Freeze conv layers and finetune FC layers on new data
    """
    args = parse_arguments()
    
    try:
        with open(args.config, "r") as f:
            CONFIG = json.load(f)
        print(f"Configuration loaded from: {args.config}")
    except FileNotFoundError:
        print(f"Error: Configuration file '{args.config}' not found.")
        return
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in configuration file '{args.config}': {e}")
        return

    pl.seed_everything(42)
    
    with open(CONFIG["train_data_path"], "rb") as f:
        train_data = pkl.load(f)
    with open(CONFIG["test_data_path"], "rb") as f:
        test_data = pkl.load(f)

    dataset = train_test(train_data, CONFIG, exp_data=test_data, 
                        with_m=True, aug=None, )
    
    print("Starting Element Onboarding Experiments...")
    print(f"Training data size: {len(train_data)}")
    print(f"Test data size: {len(test_data)}")
    print(f"Selected mode: {args.mode}")
    
    if args.mode == "retrain":
        run_retrain_experiment(dataset, CONFIG)
    elif args.mode == "finetune":
        run_finetune_experiment(dataset, CONFIG)
    elif args.mode == "both":
        run_retrain_experiment(dataset, CONFIG)
        run_finetune_experiment(dataset, CONFIG)
    
    print("\n" + "="*50)
    print("EXPERIMENT(S) COMPLETED!")
    print("="*50)
    print("Training logs saved to ./logs/ directory.")
    print("Use 'tensorboard --logdir=./logs' to view training metrics.")
    print("Model checkpoints saved in ./checkpoints/ directory.")


if __name__ == "__main__":
    main()