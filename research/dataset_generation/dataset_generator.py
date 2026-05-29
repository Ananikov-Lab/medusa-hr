from typing import Tuple, List, Dict, Any, Union, Optional, Set
import numpy as np
import pandas as pd
import pickle as pkl
from mass_automation.formula import Formula
from tqdm.autonotebook import tqdm
from pyteomics import mass
import json
import logging
import time
import argparse
from pathlib import Path
from mass_automation.formula.check_formula import del_isotopologues

np.random.seed(0)


script_dir = Path(__file__).parent.resolve()
fwhm_path = script_dir / "data" / "fwhm_model_linear.pkl"
config_path = script_dir / "config.json"

with open(fwhm_path, 'rb') as f:
    FWHM_PRED = pkl.load(f)

with open(config_path, "r") as f:
    CONFIG = json.load(f)


def _setup_logging() -> logging.Logger:
    """
    Set up file-only logging configuration.
    
    Returns:
        Configured logger instance
    """
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logger = logging.getLogger('dataset_generator')
    logger.setLevel(logging.INFO)
    
    logger.handlers.clear()
    
    log_file = log_dir / f"dataset_generation_{int(time.time())}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False
    
    logger.info(f"Logging initialized. Log file: {log_file}")
    logger.info(f"Configuration: {CONFIG}")
    
    return logger


logger = _setup_logging()
    

def get_only_fwhm(pred: np.ndarray) -> float:
    """
    Get a random FWHM value from predictions, applying minimum threshold.
    
    Args:
        pred: Array of FWHM predictions
        
    Returns:
        Single FWHM value
    """
    pred = pred.copy() 
    pred[pred < CONFIG["min_fwhm"]] = CONFIG["min_fwhm"]
    return np.random.choice(pred)

def pred(masses: np.ndarray, ints: np.ndarray, model: Any = FWHM_PRED) -> np.ndarray:
    """
    Predict FWHM values using trained model.
    
    Args:
        masses: Array of masses
        ints: Array of intensities
        model: Trained FWHM prediction model
        
    Returns:
        Array of FWHM predictions
    """
    features = pd.DataFrame({'m/z': np.sqrt(masses), 'Intensity': ints})
    return model.predict(features)


def cauchy(x: np.ndarray, x0: float, gamma: float) -> np.ndarray:
    """
    Cauchy (Lorentzian) distribution function.
    
    Args:
        x: Input values
        x0: Peak center
        gamma: Half-width at half-maximum
        
    Returns:
        Cauchy distribution values
    """
    return (gamma / ((x - x0)**2 + gamma**2)) / np.pi


def isotope_treshold(masses: np.ndarray, ints: np.ndarray, treshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter isotopes below threshold.
    
    Args:
        masses: Array of masses
        ints: Array of intensities
        treshold: Threshold percentage
        
    Returns:
        Filtered masses and intensities
    """
    threshold_value = treshold * ints.max() / 100
    mask = ints >= threshold_value
    return masses[mask], ints[mask]


def cauchy_conv(masses: np.ndarray, ints: np.ndarray, 
                treshold: Optional[float] = None, int_percent: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convolve isotope distribution with Cauchy peaks.
    
    Args:
        masses: Array of masses
        ints: Array of intensities
        treshold: Optional threshold for filtering
        int_percent: Whether to return intensities as percentages
        
    Returns:
        Mass grid and convolved intensities
    """
    if treshold:
        masses, ints = isotope_treshold(masses, ints, treshold)
    
    mass_grid = np.arange(masses[0] - 0.5, masses[-1] + 0.5, 0.0005)
    ints = ints * 10**4.5
    fwhm = pred(masses, ints)
    fwhm = get_only_fwhm(fwhm)
    
    gamma = fwhm / 2
    mass_diff = mass_grid[:, np.newaxis] - masses[np.newaxis, :]
    cauchy_peaks = (gamma / (mass_diff**2 + gamma**2)) / np.pi
    intensity = np.sum(ints * cauchy_peaks, axis=1)
    
    intensity /= intensity.max()
    if int_percent:
        intensity *= 100
    return mass_grid, intensity


def cauchy_deconv(masses: np.ndarray, intens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mz_final, peaks_final = [0], [0]
    step_0 = intens[1] - intens[0]
    for i in range(1, len(intens) - 1):
        step_1 = intens[i+1] - intens[i]
        if np.sign(step_0) == 1 and np.sign(step_1) != 1:
            if masses[i] - mz_final[-1] < 0.2:
                if peaks_final[-1] < intens[i]:
                    peaks_final[-1] = intens[i]
                    mz_final[-1] = masses[i]
                step_0 = step_1
                continue
            mz_final.append(masses[i])
            peaks_final.append(intens[i])
        step_0 = step_1
    
    mz_final = np.array(mz_final)
    return mz_final[1:], np.array(peaks_final[1:])



def encoding(keys: List[str]) -> Tuple[int, ...]:
    target = CONFIG["target_elements"]
    code = tuple([1 if elem in keys else 0 for elem in target])
    return code


def add_mass_error(masses: np.ndarray) -> np.ndarray:
    masses += np.random.normal(0, 0.01/3, len(masses))
    return masses


def add_charges(masses: np.ndarray) -> np.ndarray:
    dice = np.random.uniform(-50, 50)
    if dice < -30:
        return masses / 2
    elif dice >= -30 and dice < -20:
        return masses / 3
    return masses


def divide_elements(file: str) -> List[str]:
    """
    Divide molecular formulas by target elements and collect statistics.
    
    Args:
        file: Path to file containing molecular formulas
        
    Returns:
        List of selected molecular formulas
    """
    logger.info(f"Starting compound selection from file: {file}")
    elems = {elem: 0 for elem in CONFIG["target_elements"] + ["Org"]}
    
    compounds = list()
    total_processed = 0
    mass_filtered = 0
    
    with open(file, 'r') as form_file:
        forms = form_file.readlines()
        logger.info(f"Total formulas to process: {len(forms)}")
        
        for form in forms:
            total_processed += 1
            try:
                mas = mass.calculate_mass(formula=form)
                formula = Formula(form).dict_formula
                
                if mas > CONFIG["max_mass"]:
                    mass_filtered += 1
                    continue
                
                if not set(formula.keys()).intersection(set(elems.keys())):
                    if elems['Org'] < CONFIG["non_targets_max_size"]:
                        elems['Org'] += 1
                        compounds.append(form[:-1])
                    continue
                    
                for elem in formula.keys():
                    if elem in elems.keys():
                        if elems[elem] < CONFIG["targets_max_size"]:
                            elems[elem] += 1
                            if form[:-1] not in compounds:
                                compounds.append(form[:-1])
                                
            except Exception as e:
                logger.error(f"Error processing formula '{form.strip()}': {e}")
                continue
    
    logger.info("=== COMPOUND SELECTION STATISTICS ===")
    logger.info(f"Total formulas processed: {total_processed}")
    logger.info(f"Filtered by mass (>{CONFIG['max_mass']}): {mass_filtered}")
    logger.info(f"Total compounds selected: {len(compounds)}")
    logger.info("Compounds per target element:")
    
    for elem, count in elems.items():
        logger.info(f"  {elem}: {count}")
    
    logger.info("=== END STATISTICS ===")
    
    return compounds


def formula_to_data(compounds: List[str], resume_from_checkpoint: bool = True) -> List[Dict[str, Any]]:
    """
    Convert list of molecular formulas to mass spectrometry dataset with checkpoint support.
    
    Args:
        compounds: List of molecular formula strings
        resume_from_checkpoint: Whether to attempt resuming from checkpoint
        
    Returns:
        List of processed compound data dictionaries
    """
    if resume_from_checkpoint:
        dataset, processed_compounds = _load_checkpoint(CONFIG['save_dir'], CONFIG['dataset_name'])
        remaining_compounds = _filter_remaining_compounds(compounds, processed_compounds)
    else:
        logger.info("Starting fresh (checkpoint resuming disabled)")
        dataset = []
        processed_compounds = set()
        remaining_compounds = compounds
    
    initial_dataset_size = len(dataset)
    total_compounds = len(compounds)
    remaining_count = len(remaining_compounds)
    
    logger.info(f"Dataset generation: {remaining_count} compounds to process "
               f"(Total: {total_compounds}, Already done: {total_compounds - remaining_count})")
    
    if remaining_count == 0:
        logger.info("All compounds already processed, nothing to do")
        return dataset
    
    start_time = time.time()
    successful_processed = 0
    error_count = 0
    
    for counter, compound in enumerate(tqdm(remaining_compounds), 1):
        try: 
            formula_obj = Formula(compound)
            y = encoding(formula_obj.dict_formula.keys()) 
            masses, ints = Formula(compound, charge=1).isodistribution()
            masses, ints = del_isotopologues(masses, ints)
            if len(ints) > 25: # Our fixed_size vectors have 25 size for mz and ints
                error_count += 1
                logger.error(f"Error processing compound '{compound}': len(ints) = {len(ints)} > 25")
                processed_compounds.add(compound)  # Mark as processed even if failed
                continue
            masses, ints = cauchy_conv(masses, ints)
            masses, ints = cauchy_deconv(masses, ints)
            masses = add_mass_error(add_charges(masses))
            
            dataset.append({
                "formula": compound,
                "mz": masses,
                "intensity": ints,
                "targets": y
            })
            processed_compounds.add(compound)
            successful_processed += 1

              
        except (IndexError, ValueError, TypeError) as e:
            error_count += 1
            logger.error(f"Error processing compound '{compound}': {type(e).__name__}: {e}")
            processed_compounds.add(compound)  # Mark as processed even if failed
            continue

        if counter % CONFIG["progress_interval"] == 0:
            elapsed_time = time.time() - start_time
            rate = counter / elapsed_time
            total_processed = initial_dataset_size + successful_processed + error_count
            logger.info(f"Progress: {counter}/{remaining_count} new compounds processed "
                       f"({counter/remaining_count*100:.1f}% of remaining) - "
                       f"Total dataset: {len(dataset)} compounds - "
                       f"Rate: {rate:.1f} compounds/sec - "
                       f"Successful: {successful_processed}, Errors: {error_count}")
        
        if counter % CONFIG["save_interval"] == 0:
            logger.info(f"Saving checkpoint at {counter} new compounds ({len(dataset)} total)")
            _save_checkpoint(dataset, processed_compounds, CONFIG['save_dir'], CONFIG['dataset_name'])
    
    total_time = time.time() - start_time
    logger.info(f"Dataset generation completed in {total_time:.2f} seconds")
    logger.info(f"New compounds processed: {successful_processed} successful, {error_count} errors")
    logger.info(f"Total dataset size: {len(dataset)} compounds")
    
    logger.info("Performing final saves")
    _save_checkpoint(dataset, processed_compounds, CONFIG['save_dir'], CONFIG['dataset_name'])
    _save_dataset(dataset, CONFIG['save_dir'], CONFIG['dataset_name'])
    
    return dataset


def _save_dataset(dataset: List[Dict[str, Any]], save_dir: str, dataset_name: str) -> None:
    """
    Helper function to save dataset to pickle file.
    
    Args:
        dataset: List of compound data dictionaries
        save_dir: Directory to save the dataset
        dataset_name: Name of the dataset file
    """
    try:
        with open(f"{save_dir}/{dataset_name}.pkl", 'wb') as fp:
            pkl.dump(dataset, fp)
        logger.info(f"Successfully saved {len(dataset)} compounds to {save_dir}/{dataset_name}.pkl")
    except Exception as e:
        logger.error(f"Failed to save dataset: {type(e).__name__}: {e}")
        raise


def _save_checkpoint(dataset: List[Dict[str, Any]], processed_compounds: Set[str], save_dir: str, dataset_name: str) -> None:
    """
    Save checkpoint with dataset and list of processed compounds.
    
    Args:
        dataset: Current dataset
        processed_compounds: Set of already processed compound formulas
        save_dir: Directory to save checkpoint
        dataset_name: Base name for checkpoint files
    """
    try:
        checkpoint_data = {
            'dataset': dataset,
            'processed_compounds': processed_compounds,
            'checkpoint_size': len(dataset)
        }
        
        checkpoint_file = f"{save_dir}/{dataset_name}_checkpoint.pkl"
        with open(checkpoint_file, 'wb') as fp:
            pkl.dump(checkpoint_data, fp)
        
        logger.info(f"Checkpoint saved: {len(dataset)} compounds, {len(processed_compounds)} processed")
        
    except Exception as e:
        logger.error(f"Failed to save checkpoint: {type(e).__name__}: {e}")
        raise


def _load_checkpoint(save_dir: str, dataset_name: str) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Load checkpoint data if it exists.
    
    Args:
        save_dir: Directory containing checkpoint
        dataset_name: Base name for checkpoint files
        
    Returns:
        Tuple of (dataset, processed_compounds_set) or ([], set()) if no checkpoint
    """
    checkpoint_file = f"{save_dir}/{dataset_name}_checkpoint.pkl"
    
    try:
        if Path(checkpoint_file).exists():
            with open(checkpoint_file, 'rb') as fp:
                checkpoint_data = pkl.load(fp)
            
            dataset = checkpoint_data.get('dataset', [])
            processed_compounds = checkpoint_data.get('processed_compounds', set())
            
            logger.info(f"Checkpoint loaded: {len(dataset)} compounds in dataset, "
                       f"{len(processed_compounds)} compounds processed")
            return dataset, processed_compounds
        else:
            logger.info("No checkpoint found, starting fresh")
            return [], set()
            
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {type(e).__name__}: {e}")
        logger.info("Starting fresh due to checkpoint loading error")
        return [], set()


def _filter_remaining_compounds(compounds: List[str], processed_compounds: Set[str]) -> List[str]:
    """
    Filter out already processed compounds.
    
    Args:
        compounds: Full list of compounds to process
        processed_compounds: Set of already processed compounds
        
    Returns:
        List of remaining compounds to process
    """
    remaining = [comp for comp in compounds if comp not in processed_compounds]
    
    if len(remaining) < len(compounds):
        skipped = len(compounds) - len(remaining)
        logger.info(f"Resuming: {skipped} compounds already processed, {len(remaining)} remaining")
    
    return remaining


def main() -> None:
    """
    Main function to run the complete dataset generation pipeline.
    """

    parser = argparse.ArgumentParser(description='Dataset Generator')
    parser.add_argument('--no-resume', action='store_true', 
                       help='Start fresh without loading checkpoint (default: resume from checkpoint)')
    parser.add_argument('--fresh-start', action='store_true',
                       help='Delete existing checkpoint and start completely fresh')
    
    args = parser.parse_args()
    
    total_start_time = time.time()
    logger.info("=== DATASET GENERATION PIPELINE STARTED ===")
    

    if args.fresh_start:
        logger.info("Fresh start requested - removing existing checkpoint")
        checkpoint_file = f"{CONFIG['save_dir']}/{CONFIG['dataset_name']}_checkpoint.pkl"
        if Path(checkpoint_file).exists():
            Path(checkpoint_file).unlink()
            logger.info(f"Removed checkpoint file: {checkpoint_file}")
        resume_from_checkpoint = False
    else:
        resume_from_checkpoint = not args.no_resume
    
    logger.info(f"Checkpoint resume mode: {'Enabled' if resume_from_checkpoint else 'Disabled'}")
    
    try:
        f = CONFIG["formula_path"]
        compounds = divide_elements(f)
        
        dataset = formula_to_data(compounds, resume_from_checkpoint=resume_from_checkpoint)
        
        logger.info("Performing final dataset save")
        with open(f"{CONFIG['save_dir']}/{CONFIG['dataset_name']}.pkl", 'wb') as fp:
            pkl.dump(dataset, fp)
        
        total_time = time.time() - total_start_time
        logger.info("=== DATASET GENERATION PIPELINE COMPLETED ===")
        logger.info(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        logger.info(f"Total compounds in final dataset: {len(dataset)}")
        logger.info(f"Final dataset saved to: {CONFIG['save_dir']}/{CONFIG['dataset_name']}.pkl")
        logger.info(f"Checkpoint file: {CONFIG['save_dir']}/{CONFIG['dataset_name']}_checkpoint.pkl")
        
    except Exception as e:
        total_time = time.time() - total_start_time
        logger.error(f"Pipeline failed after {total_time:.2f} seconds: {type(e).__name__}: {e}")
        raise

if __name__ == "__main__":
    main()