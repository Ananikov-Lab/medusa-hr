import numpy as np
import torch
from torch import nn

import os
import sys

sys.path.append(".")

from .final_architectures import *
import warnings
warnings.filterwarnings("ignore")


def calculate_features(masses:np.ndarray, ints:np.ndarray):
    """
    Calculates features to make predictions using neural network models.
    
    Parameters
    ----------
    ints : np.ndarray
        The intensities of the peaks
    masses : np.ndarray
        m/z values of the peaks
        
    Returns
    -------
    np.ndarray 
        The array of calculated features
    """
    
    dif_mas = np.diff(masses)
    sample = np.zeros(50, dtype=np.float32)
    mas = np.zeros(25)
    
    li = len(ints)
    lm = li-1
    i_center = (li+1)//2 - 1
    i_start = 12 - i_center
    i_finish = 12 + (li//2)
    
    mas[i_start:i_finish+1] = masses/1000
    sample[i_start:i_finish+1] = ints
    
    m_center = (lm)//2 - 1
    m_start = 36 - m_center
    m_finish = 36 + (lm+1)//2
    
    sample[m_start:m_finish+1] = dif_mas
    features = np.concatenate([sample, mas])
    
    return features


class ElementClassifier(nn.Module):
    def __init__(self, Model=LTTwoEncoders, 
                 weights='data/models_hr/NNModels/two_encoders_augmented_1.ckpt'):

        super().__init__()
        self.model = Model()
        try:
            self.model.load_state_dict(torch.load(weights))
        except:
            self.model = self.model.load_from_checkpoint(weights)


        self.model.eval()       
        self.elements = ['Pd', 'Ni', 'Cu', 'Ir', 'Ag', 'Ru', 'Cl', 'Br']
            
            
    def predict_proba(self, isodistribution:tuple[np.ndarray])->dict:
        """
        Predicts the presence probabilities of Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br by isotopic distribution. 
        
        Parameters
        ----------
        
        isodistribution : np.ndarray or array-like
            The isotopic distribution. Array of the form: [masses, intensities]
           
        Returns
        -------
        
        dict, where keys are Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br and values are probabilities.
            
        """
        masses, ints = isodistribution
        features = calculate_features(masses, ints).reshape(-1, 75)
        features = torch.from_numpy(features).to(torch.float32)
        
        with torch.no_grad():
            self.pred_prob = torch.sigmoid(self.model(features)).view(8)
            
        
        return dict(zip(self.elements, self.pred_prob.numpy()))
    
    
    def predict(self, isodistribution:tuple[np.ndarray], threshold:float=0.5):
        """
        Predicts the presence of Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br by isotopic distribution. 
        
        Parameters
        ----------
        
        isodistribution : np.ndarray or array-like
            The isotopic distribution. Array of the form: [masses, intensities]
           
        Returns
        -------
        
        dict, where keys are Pd, Ni, Cu, Ir, Ag, Ru, Cl, Br and values are predictions: is in the isotopic distribution, otherwise 0.
            
        """
        masses, ints = isodistribution
        features = calculate_features(masses, ints).reshape(-1, 75)
        features = torch.from_numpy(features).to(torch.float32)
        
        with torch.no_grad():
            self.prediction = torch.sigmoid(self.model(features)).view(8)
            self.prediction = (self.prediction >= threshold).to(torch.int32)
            
        return dict(zip(self.elements, self.prediction.numpy().astype(np.int32)))

        
# for test
# It should predict precense of the Br

if __name__ == "__main__":

    masses = np.array((396.0481505062103, 397.05459210732226, 398.04022019231223, 399.05304547605556, 400.04995189577363))

    ints = np.array((1.0, 0.2205348, 0.98608446, 0.21574354, 0.026254399))

    isodistribution = (masses, ints)

    clf = ElementClassifier()
    print(clf.predict_proba(isodistribution))
    print(clf.predict(isodistribution))

