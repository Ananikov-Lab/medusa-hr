from torch.utils.data import random_split, TensorDataset, DataLoader
import pytorch_lightning as pl
import numpy as np
import torch
from mass_automation.formula import Formula
from typing import List, Dict, Tuple, Optional, Union


def make_sample(masses: np.ndarray, ints: np.ndarray, with_m: bool = True) -> List[float]:
    
    """
    Making sample for loading into model. 
    
    Parameters
    ----------
    masses : numpy array, values of m/z of peaks in isodistribution
    ints   : numpy array, values of intensities of peaks in isodistribution 
    with_m : bool. If True, includes masses in final vector for training.

    Returns
    -------
    If with_m == True: 
        list of size 75, containing ints, delta m/z and m/z values
    Else:
        list of size 49, containing ints and delta m/z values
    """
    
    dif_mas = np.diff(masses)
    sample = np.zeros(49, dtype=np.float32)
    li = len(ints)
    lm = li - 1
    
    i_center = (li+1)//2 - 1
    i_start = 12 - i_center
    i_finish = 12 + (li//2)
    
    sample[i_start:i_finish+1] = ints
    
    m_center = (lm)//2 - 1
    m_start = 36 - m_center
    m_finish = 36 + (lm+1)//2
    
    sample[m_start:m_finish+1] = dif_mas
    
    if with_m:
        sample = np.append(sample, 0)
        m = np.zeros(25)
        m[i_start:i_finish+1] = masses/1000
        sample = np.concatenate([sample, m])
        
    return list(sample)


class Data(pl.LightningDataModule):
    def __init__(self, batch_size: int, X: np.ndarray, y: np.ndarray, exp_data: Dict[Tuple, Tuple], 
                 val_split: float = 0.2, elem_list: Optional[List[str]] = None, test_like_val: bool = False) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_classes = 8
        self.X, self.y = torch.tensor(X).to(torch.float32), torch.tensor(y).to(torch.float32)
        self.exp_data = np.array(formula_to_data(exp_data, elem_list), dtype=object)
        self.val_split = val_split
        self.test_like_val = test_like_val
    
    def prepare_data(self) -> None:
        self.test_X = torch.tensor(np.array([self.exp_data[:, 0][i] 
                                             for i in range(len(self.exp_data[:, 0]))])).to(torch.float32)
        self.test_y = torch.tensor(np.array([self.exp_data[:, 1][i] 
                                             for i in range(len(self.exp_data[:, 0]))])).to(torch.float32)
        
    
    def setup(self, stage: Optional[str] = None) -> None:
        # Assign train/val datasets for use in dataloaders
        generator = torch.Generator().manual_seed(42)
        dataset = TensorDataset(self.X, self.y)
        train_size = int(len(dataset)*(1 - self.val_split))
        val_size = len(dataset) - train_size
        self.train, self.val = random_split(dataset, 
                [train_size, val_size], generator=generator)
        if self.test_like_val:
            self.train = dataset
            self.val = TensorDataset(self.test_X, self.test_y)
            
        self.test = TensorDataset(self.test_X, self.test_y)
    
    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train, batch_size=self.batch_size, shuffle=True, num_workers=6)

    def val_dataloader(self) -> DataLoader:
        if self.test_like_val:
            batch_size = len(self.val)
        else:
            batch_size = self.batch_size
        return DataLoader(self.val, batch_size=batch_size, num_workers=6)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test, batch_size=len(self.test), num_workers=6)
    


def _process_train_data(train_data: List[Dict[str, Union[float, str]]], 
               config: Dict[str, Union[str, int, float, List[str]]], 
               with_m: bool = True, 
               aug: Optional[Tuple] = None
               ) -> tuple[np.ndarray]:
    X = []
    y = []
    elem_count = None
    if config.get("element_limit") is not None:
        element, limit = config.get("element_limit")
        elem_count = 0

    for elem in train_data:
        ints, mz, formula = elem["intensity"], elem["mz"], elem["formula"]
        if elem_count is not None:
            if element in list(Formula(formula).dict_formula.keys()):
                if elem_count >= limit:
                    continue
                else:
                    elem_count += 1

        labels = get_labels(formula, config["elements_list"])
        if aug is not None:
            ints, mz = aug[0](ints, mz, *aug[1:])
        x = make_sample(mz, ints, with_m=with_m)
        X.append(x)
        y.append(labels)

    X = np.array(X)
    y = np.array(y)
    return X, y


def train_test(train_data: List[Dict[str, Union[float, str]]], 
               config: Dict[str, Union[str, int, float, List[str]]], 
               exp_data: Optional[Dict[Tuple, Tuple]] = None, 
               with_m: bool = True, 
               aug: Optional[Tuple] = None
               ) -> Data:
    X, y = _process_train_data(train_data, config, with_m, aug)
    return Data(config["batch_size"], X, y, exp_data, 
                val_split=config["val_split"], elem_list=config["elements_list"],
                test_like_val=config["test_like_val"])



def encoding(keys: List[str], elem_list: List[str]) -> Tuple[int, ...]:
    """
    Making encoding of elements in keys. 
    
    Parameters
    ----------
    keys : array of elements that contains in particular compound

    Returns
    -------
    Tuple of size 8, where 1 on i-th position means that i-th element contains in compound,
                           0 otherwise.
    """
    code = tuple([1 if elem in keys else 0 for elem in elem_list])
    return code


def formula_to_data(compounds: Dict[Tuple, Tuple], elem_list: List[str], 
                    with_m: bool = True) -> List[List[Union[List[float], Tuple[int, ...]]]]:
    '''
    Transforms raw experimental data to test dataset
    {...(filename_i, formula_i, charge_i) : (m/z_i, ints_i)...} -> 
                                        [...[input_vector_i, labels_i]...]
    '''
    dataset = []
    for compound in compounds:    
        filename, formula, charge = compound
        try: 
            y = encoding(Formula(formula).dict_formula.keys(), elem_list) 
            masses, ints = compounds[compound]
            ints = ints / max(ints)
            x = make_sample(masses, ints, with_m=with_m)
            assert min(x) >= 0, f'something wrong: {x}, it is compound {compound}'
            dataset.append([x, y])
                
        except (ValueError, TypeError, IndexError) as e:
            print(e)
            continue
        
    return dataset


def get_labels(formula: str, elem_list: List[str]) -> Tuple[int, ...]:
    formula = Formula(formula)
    new_labels = encoding(formula.dict_formula.keys(), elem_list)
    return new_labels
