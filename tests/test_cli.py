import csv
import json
import pickle as pkl
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from mass_automation.cli import main as cli_main
from mass_automation.experiment import Spectrum
from mass_automation.formula import Formula
from mass_automation.formula.check_formula import del_isotopologues
from mass_automation.formula.hr.nn_model import (
    DEFAULT_ELEMENTS,
    MODEL_REGISTRY,
    ElementClassifier,
    calculate_features,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BR_MASSES = np.array(
    [
        396.0481505062103,
        397.05459210732226,
        398.04022019231223,
        399.05304547605556,
        400.04995189577363,
    ]
)
BR_INTS = np.array([1.0, 0.2205348, 0.98608446, 0.21574354, 0.026254399])


def _make_profile_spectrum_csv(
    path: Path,
    formulas: list,
    mz_min: float = 200.0,
    mz_max: float = 650.0,
    step: float = 0.002,
    sigma: float = 0.004,
    scale: float = 1e5,
) -> Path:
    grid = np.arange(mz_min, mz_max, step, dtype=np.float64)
    intensities = np.full_like(grid, 10.0)

    for formula_str, charge in formulas:
        f = Formula(formula_str, charge=charge)
        masses, peaks = f.isodistribution()
        masses, peaks = del_isotopologues(masses, peaks)
        for m, p in zip(masses, peaks):
            if p < 0.0001:
                continue
            window = np.abs(grid - m) <= 6 * sigma
            intensities[window] += (
                scale * p * np.exp(-0.5 * ((grid[window] - m) / sigma) ** 2)
            )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mz", "intensity"])
        for m_val, i_val in zip(grid, intensities):
            writer.writerow([f"{m_val:.5f}", f"{i_val:.3f}"])
    return path


def test_citation_cff_valid():
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.is_file()
    data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
    assert data["cff-version"] == "1.2.0"
    assert len(data["authors"]) == 10
    pref = data["preferred-citation"]
    assert pref["doi"] == "10.1038/s41467-026-77431-1"
    assert pref["journal"] == "Nature Communications"
    assert pref["volume"] == 17
    assert pref["start"] == 10748
    assert pref["url"] == "https://www.nature.com/articles/s41467-026-77431-1"
    assert len(pref["authors"]) == 10


def test_nn_model_relative_weights_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clf = ElementClassifier()
    probas = clf.predict_proba((BR_MASSES, BR_INTS))
    assert set(probas.keys()) == set(DEFAULT_ELEMENTS)
    assert probas["Br"] > 0.5


def test_nn_model_normalization_sorting_and_validation():
    clf = ElementClassifier()
    p_norm = clf.predict_proba((BR_MASSES, BR_INTS))
    p_scaled = clf.predict_proba((BR_MASSES, BR_INTS * 2.5e6))
    p_unsorted = clf.predict_proba((BR_MASSES[::-1], BR_INTS[::-1]))

    for elem in DEFAULT_ELEMENTS:
        assert np.isclose(p_norm[elem], p_scaled[elem], atol=1e-6)
        assert np.isclose(p_norm[elem], p_unsorted[elem], atol=1e-6)

    with pytest.raises(ValueError, match="between 2 and 25"):
        calculate_features(np.array([400.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="between 2 and 25"):
        calculate_features(np.linspace(400.0, 425.0, 26), np.ones(26))
    with pytest.raises(ValueError, match="same length"):
        calculate_features(np.array([400.0, 401.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="positive"):
        calculate_features(np.array([400.0, 401.0]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="non-negative"):
        calculate_features(np.array([400.0, 401.0]), np.array([1.0, -0.5]))


@pytest.mark.parametrize("model_name", list(MODEL_REGISTRY.keys()))
def test_nn_model_all_five_architectures_cpu(model_name):
    clf = ElementClassifier(Model=model_name)
    probas = clf.predict_proba((BR_MASSES, BR_INTS * 1000.0))
    assert len(probas) == 8
    assert all(0.0 <= val <= 1.0 for val in probas.values())
    preds = clf.predict((BR_MASSES, BR_INTS), threshold=0.5)
    assert all(val in (0, 1) for val in preds.values())


def test_nn_model_on_experimental_test_dataset():
    dataset_path = REPO_ROOT / "data" / "datasets" / "test_dataset_hr.pkl"
    if not dataset_path.is_file():
        pytest.skip("test_dataset_hr.pkl not present")

    with dataset_path.open("rb") as handle:
        dataset = pkl.load(handle)

    clf = ElementClassifier()
    tested = 0
    for (_fname, formula_str, _charge), (masses, ints) in dataset.items():
        if "Pd" in formula_str and 2 <= len(masses) <= 25:
            probas = clf.predict_proba((masses, ints))
            assert 0.0 <= probas["Pd"] <= 1.0
            tested += 1
            if tested >= 3:
                break
    assert tested > 0


def test_spectrum_from_csv_formats(tmp_path):
    csv_file = tmp_path / "spec.csv"
    csv_file.write_text("# comment\nmz,intensity\n302.0,50\n300.0,100\n301.0,20\n", encoding="utf-8")
    spec_csv = Spectrum.from_csv(csv_file)
    assert np.allclose(spec_csv.masses, [300.0, 301.0, 302.0])
    assert np.allclose(spec_csv.ints, [100.0, 20.0, 50.0])

    tsv_file = tmp_path / "spec.tsv"
    tsv_file.write_text("400.1\t10\n401.1\t20\n", encoding="utf-8")
    spec_tsv = Spectrum.from_csv(tsv_file)
    assert len(spec_tsv.masses) == 2

    txt_file = tmp_path / "spec.txt"
    txt_file.write_text("500.0  15.5\n501.0  30.0\n", encoding="utf-8")
    spec_txt = Spectrum.from_csv(txt_file)
    assert len(spec_txt.masses) == 2


def test_cli_predict_iso_inline_csv_and_json(tmp_path, capsys):
    out_json = tmp_path / "inline.json"
    rc = cli_main(
        [
            "predict-iso",
            "--mz",
            ",".join(str(x) for x in BR_MASSES),
            "--ints",
            ",".join(str(x * 1e4) for x in BR_INTS),
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["prob_Br"] > 0.5
    assert "Br" in data[0]["predicted_elements"]

    batch_csv = tmp_path / "batch.csv"
    with batch_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "mz", "intensity"])
        for m, i in zip(BR_MASSES, BR_INTS):
            writer.writerow(["br_ion", m, i * 500])
        pd_m, pd_i = del_isotopologues(*Formula("C20H24N2PdCl", charge=1).isodistribution())
        for m, i in zip(pd_m, pd_i):
            writer.writerow(["pd_ion", m, i * 800])

    out_csv = tmp_path / "batch_out.csv"
    rc = cli_main(["predict-iso", "--input", str(batch_csv), "--output", str(out_csv)])
    assert rc == 0
    with out_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["id"] for r in rows] == ["br_ion", "pd_ion"]
    assert float(rows[0]["prob_Br"]) > 0.5
    assert float(rows[1]["prob_Pd"]) > 0.5

    batch_json = tmp_path / "batch.json"
    batch_json.write_text(
        json.dumps([{"id": "j1", "mz": BR_MASSES.tolist(), "ints": BR_INTS.tolist()}]),
        encoding="utf-8",
    )
    rc = cli_main(["predict-iso", "--input", str(batch_json)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "j1" in captured.out


def test_cli_deisotope_and_analyze_end_to_end(tmp_path):
    spec_csv = _make_profile_spectrum_csv(
        tmp_path / "pd_spec.csv",
        formulas=[("C20H24N2PdCl", 1)],
        mz_min=420.0,
        mz_max=450.0,
        step=0.002,
        sigma=0.004,
    )

    clusters_csv = tmp_path / "clusters.csv"
    peaks_csv = tmp_path / "peaks.csv"
    deiso_png = tmp_path / "deiso.png"
    rc = cli_main(
        [
            "deisotope",
            str(spec_csv),
            "--algorithm",
            "manual",
            "--intensity-threshold",
            "500",
            "--output",
            str(clusters_csv),
            "--peaks-output",
            str(peaks_csv),
            "--plot",
            str(deiso_png),
            "--annotate",
        ]
    )
    assert rc == 0
    assert clusters_csv.is_file() and clusters_csv.stat().st_size > 0
    assert peaks_csv.is_file() and peaks_csv.stat().st_size > 0
    assert deiso_png.is_file() and deiso_png.stat().st_size > 0

    # Pipe deisotope --peaks-output directly into predict-iso --input
    piped_json = tmp_path / "piped_preds.json"
    rc = cli_main(["predict-iso", "--input", str(peaks_csv), "--output", str(piped_json)])
    assert rc == 0
    piped_rows = json.loads(piped_json.read_text(encoding="utf-8"))
    assert len(piped_rows) >= 1
    assert any(row["prob_Pd"] > 0.5 for row in piped_rows)

    # Full analyze command
    analyze_csv = tmp_path / "analyze.csv"
    analyze_png = tmp_path / "analyze.png"
    rc = cli_main(
        [
            "analyze",
            str(spec_csv),
            "--algorithm",
            "manual",
            "--intensity-threshold",
            "500",
            "--output",
            str(analyze_csv),
            "--plot",
            str(analyze_png),
            "--plot-element",
            "Pd",
            "--threshold",
            "0.5",
        ]
    )
    assert rc == 0
    assert analyze_png.is_file() and analyze_png.stat().st_size > 0
    with analyze_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 1
    assert any(float(r["prob_Pd"]) > 0.5 for r in rows)


def test_cli_check_single_and_multiple_formulas(tmp_path):
    spec_csv = _make_profile_spectrum_csv(
        tmp_path / "mix.csv",
        formulas=[("C27H36N2H", 1), ("C7H10NNiO2", 1)],
        mz_min=190.0,
        mz_max=405.0,
        step=0.0005,
        sigma=0.002,
    )

    single_json = tmp_path / "single_check.json"
    single_png = tmp_path / "single_check.png"
    rc = cli_main(
        [
            "check",
            str(spec_csv),
            "--formula",
            "C27H36N2H:1",
            "--distance",
            "10",
            "--output",
            str(single_json),
            "--plot",
            str(single_png),
        ]
    )
    assert rc == 0
    single_rows = json.loads(single_json.read_text(encoding="utf-8"))
    assert len(single_rows) == 1
    assert single_rows[0]["cosine_distance"] < 0.05
    assert single_rows[0]["matched_peaks_pct"] >= 80.0
    assert single_png.is_file() and single_png.stat().st_size > 0

    formulas_txt = tmp_path / "formulas.txt"
    formulas_txt.write_text("# candidate list\nC27H36N2H 1\nC7H10NNiO2:1\n", encoding="utf-8")
    multi_csv = tmp_path / "multi_check.csv"
    plot_dir = tmp_path / "check_plots"
    rc = cli_main(
        [
            "check",
            str(spec_csv),
            "--formulas-file",
            str(formulas_txt),
            "--distance",
            "10",
            "--output",
            str(multi_csv),
            "--plot-dir",
            str(plot_dir),
        ]
    )
    assert rc == 0
    with multi_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(float(r["cosine_distance"]) < 0.05 for r in rows)
    assert len(list(plot_dir.glob("*.png"))) == 2


def test_cli_subprocess_help_from_tmp(tmp_path):
    res = subprocess.run(
        [sys.executable, "-m", "mass_automation", "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    for cmd in ("analyze", "predict-iso", "check", "deisotope"):
        assert cmd in res.stdout

    medusa_bin = shutil.which("medusa")
    if medusa_bin:
        res_bin = subprocess.run(
            [medusa_bin, "--help"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_bin.returncode == 0
        assert "analyze" in res_bin.stdout


def test_finetune_hyperparameters_checkpoint_and_mismatch(tmp_path):
    import torch
    from mass_automation.formula.hr.final_architectures import LTTwoEncoders

    custom_elems = ["Pd", "Ni", "Cu", "Ir", "Ag", "Ru", "Cl"]
    model7 = LTTwoEncoders(elements_list=custom_elems)
    ckpt_path = tmp_path / "finetuned_7elem.pt"
    torch.save(
        {
            "state_dict": model7.state_dict(),
            "hyperparameters": {
                "elements_list": custom_elems,
                "n_elements": len(custom_elems),
            },
        },
        ckpt_path,
    )

    clf7 = ElementClassifier(Model=LTTwoEncoders, weights=str(ckpt_path))
    assert clf7.elements == custom_elems
    probas = clf7.predict_proba((BR_MASSES, BR_INTS))
    assert list(probas.keys()) == custom_elems

    with pytest.raises(ValueError, match="predict 7 element"):
        ElementClassifier(
            Model=LTTwoEncoders, weights=str(ckpt_path), elements=DEFAULT_ELEMENTS
        )


def test_cli_deisotope_singletons_charged_and_zero_peaks(tmp_path, capsys):
    spec_csv = _make_profile_spectrum_csv(
        tmp_path / "pd_plus_lone.csv",
        formulas=[("C20H24N2PdCl", 1)],
        mz_min=415.0,
        mz_max=450.0,
        step=0.002,
        sigma=0.004,
    )
    # Add an isolated singleton peak at m/z 418.0
    rows = spec_csv.read_text(encoding="utf-8").splitlines()
    updated = [rows[0]]
    for line in rows[1:]:
        m_str, i_str = line.split(",")
        m_val, i_val = float(m_str), float(i_str)
        if abs(m_val - 418.0) <= 0.024:
            i_val += 5e4 * np.exp(-0.5 * ((m_val - 418.0) / 0.004) ** 2)
        updated.append(f"{m_val:.5f},{i_val:.3f}")
    spec_csv.write_text("\n".join(updated) + "\n", encoding="utf-8")

    # 1. deisotope --peaks-output with singleton -> predict-iso --input must skip singleton cleanly
    peaks_csv = tmp_path / "peaks_with_singleton.csv"
    rc = cli_main(
        [
            "deisotope",
            str(spec_csv),
            "--algorithm",
            "manual",
            "--intensity-threshold",
            "500",
            "--peaks-output",
            str(peaks_csv),
        ]
    )
    assert rc == 0
    piped_json = tmp_path / "piped.json"
    rc = cli_main(["predict-iso", "--input", str(peaks_csv), "--output", str(piped_json)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "skipped" in captured.err.lower()
    piped_rows = json.loads(piped_json.read_text(encoding="utf-8"))
    assert any(r["prob_Pd"] > 0.5 for r in piped_rows)

    # 2. deisotope --charged --plot --annotate must not raise IndexError/ValueError
    charged_png = tmp_path / "charged.png"
    rc = cli_main(
        [
            "deisotope",
            str(spec_csv),
            "--algorithm",
            "manual",
            "--intensity-threshold",
            "500",
            "--charged",
            "--plot",
            str(charged_png),
            "--annotate",
        ]
    )
    assert rc == 0
    assert charged_png.is_file() and charged_png.stat().st_size > 0

    # 3. Zero-peak deisotoping + empty filtered CSV header preservation
    empty_csv = tmp_path / "empty_analyze.csv"
    rc = cli_main(
        [
            "analyze",
            str(spec_csv),
            "--algorithm",
            "manual",
            "--intensity-threshold",
            "1e12",
            "--output",
            str(empty_csv),
        ]
    )
    assert rc == 0
    header_line = empty_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "cluster_id" in header_line and "prob_Pd" in header_line


def test_cli_check_out_of_range_and_validation_errors(tmp_path, capsys):
    spec_csv = tmp_path / "low_mz.csv"
    spec_csv.write_text("mz,intensity\n100.0,10\n100.5,20\n101.0,10\n", encoding="utf-8")

    # Out-of-range formula plot should not crash with NaN axis limits
    oor_png = tmp_path / "oor.png"
    rc = cli_main(
        ["check", str(spec_csv), "--formula", "C27H36N2H:1", "--plot", str(oor_png)]
    )
    assert rc == 0
    assert oor_png.is_file() and oor_png.stat().st_size > 0

    # charge=0 in formulas-file returns clean exit code 2
    bad_formulas = tmp_path / "bad_formulas.txt"
    bad_formulas.write_text("C27H36N2H 0\n", encoding="utf-8")
    rc = cli_main(["check", str(spec_csv), "--formulas-file", str(bad_formulas)])
    assert rc == 2
    assert "non-zero" in capsys.readouterr().err.lower()

    # Invalid formula returns clean exit code 2
    rc = cli_main(["check", str(spec_csv), "--formula", "Zz99Q:1"])
    assert rc == 2
    assert "invalid" in capsys.readouterr().err.lower()

    # Escaped '\t' delimiter works cleanly
    tsv_spec = tmp_path / "tab_spec.txt"
    tsv_spec.write_text("mz\tintensity\nDa\tcounts\n100.0\t10\n101.0\t20\n", encoding="utf-8")
    spec = Spectrum.from_csv(tsv_spec, delimiter="\\t")
    assert len(spec.masses) == 2


def test_cli_mzxml_scan_range_validation(tmp_path, capsys):
    pyopenms = pytest.importorskip("pyopenms")
    exp = pyopenms.MSExperiment()
    for scale in (100.0, 200.0, 50.0):
        s = pyopenms.MSSpectrum()
        s.setMSLevel(1)
        s.set_peaks((np.array([300.0, 301.0, 302.0]), np.array([scale, scale * 0.5, scale * 0.1])))
        exp.addSpectrum(s)
    mzxml_path = tmp_path / "three_scans.mzXML"
    pyopenms.MzXMLFile().store(str(mzxml_path), exp)

    for bad_range in (["-1", "2"], ["2", "1"], ["1", "1"], ["0", "5"]):
        rc = cli_main(
            ["deisotope", str(mzxml_path), "--scan-range", *bad_range, "--algorithm", "manual", "--intensity-threshold", "10"]
        )
        assert rc == 2
        assert "invalid" in capsys.readouterr().err.lower()

    rc = cli_main(
        ["deisotope", str(mzxml_path), "--scan-range", "0", "2", "--algorithm", "manual", "--intensity-threshold", "10"]
    )
    assert rc == 0
