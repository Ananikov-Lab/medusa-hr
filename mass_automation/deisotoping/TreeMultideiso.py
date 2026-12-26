import pickle as pkl
import sys

import numpy as np
from tqdm.auto import tqdm
sys.path.append("..")
from ..experiment import Spectrum
from .process import find_spec_peaks

AVERAGE_MASS_HR = 1.0012


class MultiDeisotoper:

    """A class used for deisotoping of multiple-charged spectrum
    based on graph search algorithm

    Attributes
    ----------
    model : dict
        The dictionary, which contains model parameters and ML model, if necessary.

    max_charge : int
        The maximum charge which is presented in spectrum

    """

    def __init__(self, model=None, max_charge=2):
        """
        Parameters
        ----------
        model : dict
            The dictionary, which contains model parameters and ML model, if necessary.
            Dictionary structure:
            { "min_distance" : 0.01,
              "delta" : 0.0372,
              "model" : Machine learning model object }
        """
        self.model = model
        self.max_charge = max_charge
        self.denoised_labels = np.array([])
        
    def find_peaks(self, spectrum: Spectrum, **find_peak_kwargs) -> np.ndarray:
        """
        Peak finding implementation
        Parameters
        ----------
        spectrum: Spectrum
            The spectrum, which should be processed by the peak finding algorithm.
        Returns
        -------
        np.ndarray
            The array of peaks' indices.
        """

        min_dist = self.model["min_distance"]
        peaks = find_spec_peaks(spectrum, min_distance=min_dist, **find_peak_kwargs)
        denoised_labels = np.zeros(len(spectrum.masses)) - 1
        if peaks[2].size > 0:
            denoised_labels[peaks[2].astype(int)] = 0
        self.denoised_labels = denoised_labels
        return peaks

    def load(self, path=None, min_distance=0.01, delta=0.0372):
        """
        Loading the model

        Parameters
        ----------
        path: str
            The path to the pkl file, which contains the model dictionary.

        min_distance: float
        delta: float
            Default values in case of absence of model
        """
        if path is None:
            self.model = {"min_distance": min_distance, "delta": delta}
        else:
            if self.model is None:
                with open(path, "rb") as f:
                    self.model = pkl.load(f)
            else:
                raise ValueError("Already loaded")

        return self

    def make_links(self, spectrum: Spectrum, **find_peak_kwargs):
        """
        Creation of adjacency list for graph interpretation of spectrum

        Parameters
        ----------
        spectrum: Spectrum
            The considered spectrum

        Returns
        -------
        list[tuple(int, list[tuple(int, int, float)])]
            Adjacency list for considered spectrum
        """

        peaks = self.find_peaks(spectrum, **find_peak_kwargs)
        m = peaks[0]
        n = len(m)
        adj_list = list()
        delta = self.model["delta"]
        for i in range(n):
            link = list()
            for j in range(i + 1, n):
                for z in range(1, self.max_charge + 1):
                    probe = abs(m[j] - m[i] - AVERAGE_MASS_HR / z)
                    if probe < delta:
                        link.append((z, j, probe))
            adj_list.append((i, link))
        return adj_list

    def normalize_labels(self, labels):
        """
        Normalization of the array of labels by replacing the set of its unique values
        by ascending sequence of integers

        Parameters
        ----------
        labels: list
            An array of labels
        Returns
        -------
            Normalized array of labels
        """

        u = np.unique(labels)
        transform_pattern = dict()
        for i in range(len(u)):
            transform_pattern[u[i]] = i
        fixed = np.zeros(len(labels)) - 1
        for k, v in transform_pattern.items():
            fixed[labels == k] = v
        return fixed

    def run(self, spectrum: Spectrum, charged=False, **find_peak_kwargs) -> np.ndarray:
        """
        Spectrum deisotoping function.
        Tree search algorithm which returns the list of possible deisotoping variants

        Parameters
        ----------
        spectrum: Spectrum
            The considered spectrum
        charged: bool
            true for labeling by charge, false for labeling by isotope clustering
        find_peak_kwargs includes:
            algorithm : {‘std’, ‘hist’, ‘quantile’, 'manual'}, default=’std’
                If 'std', minimal intensity is set as spectra ints median + double standard
                deviation.
                If 'hist', minimal intensity peak threshold is set as the first bin edge in spectra
                of intensities.
                If 'quantile', minimal intensity is set as parameter alpha quantile.
                If None, minimal intensity is set manually.
            verbose : bool
                    If True, show TQDM bars.
            alpha : float       
                Argument in quantile function. Used in 'quantile' algorithm. 
            threshold : float
                Minimal peak intensity threshold value in 'manual' algorithm.


        Returns
        -------
        np.ndarray
            Labeling of spectrum signals
        """

        peaks = self.find_peaks(spectrum, **find_peak_kwargs)

        m = peaks[0]
        n = len(m)
        preds = np.zeros(spectrum.masses.size) - 1
        if n == 0:
            return preds
        # The forest is represented as an adjacency list. Each node contains a list of references to another nodes.
        adj_list = self.make_links(spectrum, **find_peak_kwargs)

        charged_preds = np.zeros(spectrum.masses.size) - 1
        deisotoped = np.zeros(n) - 1
        deisotoped_charged = np.zeros(n) - 1
        used = [0] * n  # List of already deisotoped peaks 0 - not deisotoped 1 - deisotoped
        paths = []  # List of possible paths

        """
        Depth-first search recursive implementation
        
        Parameters
        ----------
        
        node: tuple[int, list[tuple[int, int, float]]]
            Current vertex
        charge: int
            Theoretical charge of the path
        path: str
            All vertex which belong to path at this step
        mean: float
            Sum of all edges' weights. The value is divided by length
            of the path at the moment of adding to the list of paths
        """

        def search(node, charge=-1, path="", mean=0.0):
            curr_path = path + str(node[0]) + " "
            c = 0  # This counter is checking whether we came to the end of branch or not
            if node[1]:
                for nd in node[1]:
                    if not used[nd[1]] and nd[0] == charge:
                        c += 1
                        search(
                            adj_list[nd[1]],
                            charge=nd[0],
                            path=curr_path,
                            mean=mean + nd[2],
                        )
            if not c:
                if charge <= 1:
                    mean /= len(curr_path.split())
                    paths.append((list(map(int, curr_path.split())), mean, 1))
                if (
                    charge > 1 and len(curr_path.split()) > 2
                ):  # Multiple-charged cluster, which
                    mean /= len(curr_path.split())  # consists of 2 peaks is disregarded
                    paths.append((list(map(int, curr_path.split())), mean, charge))

        counter = 0
        for z in range(self.max_charge, 0, -1):
            for i in tqdm(range(n)):
                if used[i]:
                    continue
                search(adj_list[i], charge=z)
                if not paths:
                    continue
                paths.sort(key=lambda x: (-x[1]))
                chosen_path = paths.pop()
                if not chosen_path[0]:
                    continue
                for v in chosen_path[0]:
                    deisotoped[v] = counter
                    deisotoped_charged[v] = chosen_path[-1]
                    used[v] = 1
                counter += 1
                paths.clear()

        preds[peaks[2]] = deisotoped

        deisotoped_charged[deisotoped_charged == -1] = 1
        charged_preds[peaks[2]] = deisotoped_charged

        return preds if not charged else charged_preds

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)
