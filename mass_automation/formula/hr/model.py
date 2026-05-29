import pickle as pkl

import numpy as np

from . import COMB_CLASSICAL_MODEL_PATH


def calculate_features(mass: np.ndarray, intens: np.ndarray) -> np.ndarray:
    """Calculates features to make predictions using classical machine learning models.
    
    Parameters
    ----------
    intens : np.ndarray
        The intensity of the peaks
    mass : np.ndarray
        The masses of the peaks
        
    Returns
    -------
    np.ndarray 
        The array of calculated features
    """
    intens = intens / intens.max()
    dm = np.diff(mass)

    if dm.size > 1:
        shift = (25 - len(intens) + 1) // 2
        data = np.zeros((49,))
        data[shift : shift + len(intens)] = intens
        data[25 + shift : 25 + shift + len(dm)] = dm
        return data.reshape((1, 49))


class ModelsCombination:
    """Class for best classical machine learning estimators for each element.
    
    Attributes
    ----------
    
    models : list
        The list of estimators with the best score for each element.
    """

    def __init__(self, models):
        self.models = models

    def __getitem__(self, idx):
        return self.models[idx]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts elements presence.
        
        Parameters
        --------
        X : np.ndarray
            Features containing mass differences and intensity.
        
        Returns
        -------
        np.ndarray
           The array of element presence: 1 if element is in the isotopic distribution, otherwise 0
        
        """
        return np.concatenate(
            [model.predict(X).reshape(len(X), 1) for model in self.models], axis=1
        )

    def predict_proba(self, X):
        """Predicts the probability of the presence of elements.
        
        Parameters
        --------
        X : np.ndarray
            Features containing mass differences and intensity.
        
        Returns
        -------
        np.ndarray
           The array of the probability of the pesence of elements
        
        """
        return np.concatenate(
            [model.predict_proba(X)[:, 1].reshape(len(X), 1) for model in self.models],
            axis=1,
        )


class ElementClassifier:
    """Class for classical machine learning element predictor.
    
    Attributes
    ----------
    model : ModelsCombination
        The classical machine learning model that predicts presence of Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br.    
    """

    def __init__(self):
        with open(COMB_CLASSICAL_MODEL_PATH, "rb") as file:
            self.model = pkl.load(file)

    def __call__(self, isodistribution: np.ndarray) -> np.ndarray:
        """Predicts the presence of Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br by isotopic distribution. 
        
        Parameters
        ----------
        
        isodistribution : np.ndarray
            The isotopic distribution.
           
        Returns
        -------
        
        np.ndarray
            The array of element presence: 1 if element is in the isotopic distribution, otherwise 0
            
        """
        masses, ints = isodistribution
        features = calculate_features(masses, ints)
        return self.model.predict_proba(features)
