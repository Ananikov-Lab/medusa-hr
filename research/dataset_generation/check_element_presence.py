import json
import argparse
from tqdm.auto import tqdm
import sys 
sys.path.insert(0, '../../')
from mass_automation.formula import Formula

def main():
    with open("config.json", "r") as f:
        CONFIG = json.load(f)
    parser = argparse.ArgumentParser()
    parser.add_argument("element", type=str)
    args = parser.parse_args()
    elem = args.element
    elem_count = 0
    with open(CONFIG["formula_path"], "r") as f:
        formulae = f.readlines()
        for formula in tqdm(formulae):
            elems = list(Formula(formula).dict_formula.keys())
            if elem in elems:
                elem_count += 1
    print(f"{elem_count} compounds in dataset contain the target element ({elem}).")


if __name__ == "__main__":
    main()