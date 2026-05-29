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

    for item in items:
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


def spec_preds_plot(spec, preds, distr_masses, distr_ints, elems_needed, 
                    color='red', label='Pd', threshold=0.3, savepath=None,
                    y_max=1.01):    
    mz = spec.masses
    ints = spec.ints
    ints /= max(ints)
    preds = np.copy(preds)
    preds[preds < threshold] = 0

    plt.figure(figsize=(15, 5))

    plt.plot(mz, ints, color='black', linewidth=0.5)
    plt.scatter(-1, -1, color=color, cmap='rainbow', label=label)
    max_i = 0
    for i in range(len(preds)):
        pred = preds[i] * elems_needed
        nonzero = pred[np.nonzero(pred)]
        if nonzero:
            proba = pred[np.nonzero(pred)].prod()
        else:
            proba = 0
        current_mas = distr_masses[i]
        current_ints = distr_ints[i]
        plt.scatter(current_mas, current_ints, alpha=proba, color=color, cmap='rainbow')
        if all(current_mas <= 500) and all(current_mas >= 480):
            max_i = max(max_i, current_ints.max())
    plt.legend(loc='upper right')
    plt.xlabel('m/z')
    plt.ylabel('Relative intensities')
    max_i = 1
    plt.ylim(-max_i / 100, max_i + max_i / 100)
  #  plt.xlim(480, 500)
    if savepath is not None:
        plt.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close()



def main():
    ROOT_DIR = "/mnt/hdd_2/GurevichPE/review_spectra/PdX2/solarix/nature_comm_revision/"
    EXP_NAME = "Pdl2"
    model = ElementClassifier(LTTwoEncoders,
                          weights="../../../data/models_hr/NNModels/two_encoders_augmented_1.ckpt")
    d = MultiDeisotoper() # Load deisotoper
    d.load()

    elems_needed = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    import json

    results = {}

    for f in tqdm(os.listdir(ROOT_DIR)):
        if f.endswith(".mzXML") and (EXP_NAME in f):
            spec_path = os.path.join(ROOT_DIR, f)
            spectra = Experiment(spec_path)
            full_spectrum = spectra.summarize()
            isodistributions = d.run(full_spectrum, False, algorithm="quantile", alpha=0.999)
            preds, distr_masses, distr_ints = pred_one_spec(model, full_spectrum, isodistributions)

            savepath = f"./results/{f[:-6]}.pdf"
            spec_preds_plot(full_spectrum, preds, distr_masses, distr_ints, elems_needed, savepath=savepath)

            # Convert numpy arrays to lists for JSON serialization
            preds_list = [p.tolist() if hasattr(p, "tolist") else p for p in preds]
            mz_list = [m.tolist() if hasattr(m, "tolist") else m for m in distr_masses]
            ints_list = [i.tolist() if hasattr(i, "tolist") else i for i in distr_ints]

            results[f] = {
                "preds": preds_list,
                "mz": mz_list,
                "ints": ints_list
            }

    output_path = os.path.join("./results", "predictions.json")
    with open(output_path, "w") as json_file:
        json.dump(results, json_file, indent=2)

if __name__ == "__main__":
    main()