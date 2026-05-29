from mass_automation.experiment import Experiment
from mass_automation.deisotoping.TreeMultideiso import MultiDeisotoper
from mass_automation.formula.hr.nn_model import ElementClassifier
from mass_automation.formula.hr.final_architectures import LTTwoEncoders
import numpy as np
import os
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

def pred_one_spec(model:ElementClassifier, spectrum, isodistributions, pd_threshold=None):    
          
    spec = spectrum
    preds = isodistributions
    mz = np.copy(spec.masses)
    ints = np.copy(spec.ints)
    ints /= max(ints)
    items = set(preds)
    items.remove(-1.0)
    
    distr_masses = []
    distr_ints = []
    predicts = []

    for item in tqdm(items):
        idxs = np.where(preds==item)[0]
        # if len(idxs) < 2:
        #     continue
        current_mas = mz[idxs]
        current_ints = ints[idxs]
        max_int = max(current_ints)
        
        if len(current_mas) <= 1 or len(current_mas) > 25:
            continue
        probas = model.predict_proba((current_mas, current_ints / max_int))
        pred_values = np.array(list(probas.values()))      
        predicts.append(pred_values)
        distr_masses.append(current_mas)
        distr_ints.append(current_ints)

    return predicts, distr_masses, distr_ints


def spec_preds_plot(
    spec,
    preds,
    distr_masses,
    distr_ints,
    elems_needed,
    color: str = 'red',
    label: str = 'Pd',
    threshold: float = 0.25,
    savepath: str = None,
    y_max: float = 1.01,
    font_size: int = 16
) -> None:

    mz = spec.masses
    ints = spec.ints
    ints = ints / max(ints)
    preds = np.copy(preds)
    preds[preds < threshold] = 0

    plt.figure(figsize=(15, 3))
    plt.plot(mz, ints, color='black', linewidth=0.5)
    plt.scatter(-1, -1, color=color, cmap='rainbow', label=label)

    max_i = 0
    for i in range(len(preds)):
        pred = preds[i] * elems_needed
        nonzero = pred[np.nonzero(pred)]
        if nonzero.size > 0:
            proba = nonzero.prod()
        else:
            proba = 0
        current_mas = distr_masses[i]
        current_ints = distr_ints[i]
        plt.scatter(current_mas, current_ints, alpha=proba, color=color, cmap='rainbow')
        if np.all(current_mas <= 280) and np.all(current_mas >= 152):
            max_i = max(max_i, current_ints.max())

    plt.legend(loc='upper right', fontsize=24)
    plt.xlabel('m/z', fontsize=font_size)
    plt.ylabel('Relative intensities', fontsize=font_size)
    plt.ylim(-max_i / 100, max_i + max_i / 25)
    plt.xlim(152, 280)
    plt.xticks(fontsize=font_size)
    plt.yticks(fontsize=font_size)
    if savepath is not None:
        plt.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close()



def main():
    ROOT_DIR = "/mnt/hdd_2/GurevichPE/review_spectra/PdX2"
    MACHINE_NAMES = ["maxis", "microtof", "solarix",]
    EXP_NAMES = ["VI_NatCom_PdCl2_DMF_10-5_neg.mzXML", "PdCl2_10-5.mzXML", "PdCl2_10-5_neg_000001.mzXML",]
    ALPHAS = [0.9947, 0.985, 0.99974]

    model = ElementClassifier(LTTwoEncoders,
                          weights="../../../data/models_hr/NNModels/two_encoders_augmented_1.ckpt")
    d = MultiDeisotoper() # Load deisotoper
    d.load()

    elems_needed = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    import json

    results = {}

    for machine, exp, a in zip(MACHINE_NAMES, EXP_NAMES, ALPHAS):
        spec_path = f"{ROOT_DIR}/{machine}/{exp}"
        spectra = Experiment(spec_path)
        full_spectrum = spectra.summarize()
        isodistributions = d.run(full_spectrum, False, algorithm="quantile", alpha=a)
        preds, distr_masses, distr_ints = pred_one_spec(model, full_spectrum, isodistributions)
        savepath = f"./results/{machine}_{exp[:-6]}.pdf"
        spec_preds_plot(full_spectrum, preds, distr_masses, distr_ints, elems_needed, savepath=savepath)
        # Convert numpy arrays to lists for JSON serialization
        preds_list = [p.tolist() if hasattr(p, "tolist") else p for p in preds]
        mz_list = [m.tolist() if hasattr(m, "tolist") else m for m in distr_masses]
        ints_list = [i.tolist() if hasattr(i, "tolist") else i for i in distr_ints]
        results[exp] = {
            "preds": preds_list,
            "mz": mz_list,
            "ints": ints_list
        }

    output_path = os.path.join("./results", "predictions.json")
    with open(output_path, "w") as json_file:
        json.dump(results, json_file, indent=2)

if __name__ == "__main__":
    main()