from copy import copy
import os, sys
import numpy as np

sys.path.append(os.path.abspath(os.path.join('..', '..', '..')))
from mass_automation.formula import Formula

target = ["Pd", "Ni", "Cu", "Ir", "Ag", "Ru", "Cl", "Br"]
element_presence = lambda x: list(Formula(x).dict_formula.keys())


def maxis2vector(mass, intens):
    intens = intens / intens.max()
    dm = np.diff(mass)
    if dm.size >= 1:
        shift = (25 - len(intens) + 1) // 2
        data = np.zeros((49,))
        data[shift : shift + len(intens)] = intens
        data[25 + shift : 25 + shift + len(dm)] = dm
        return data.reshape((1, 49))


def formula2target(formula):
    elements = element_presence(formula)
    return tuple([1 if i in elements else 0 for i in target])
