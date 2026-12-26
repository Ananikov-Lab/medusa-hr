"""Command-line interface for MEDUSA-HR."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

SUPPORTED_TABLE_EXTENSIONS = {".csv", ".tsv", ".txt"}
SUPPORTED_SPECTRUM_EXTENSIONS = {".mzxml", *SUPPORTED_TABLE_EXTENSIONS}
MODEL_CHOICES = (
    "two_encoders_augmented",
    "two_encoders",
    "single_encoder",
    "two_channels",
    "mlp",
)
PEAK_ALGORITHMS = ("quantile", "std", "hist", "manual")


def _ensure_headless_matplotlib() -> None:
    """Configure matplotlib to use a non-interactive backend before importing pyplot."""
    import matplotlib

    matplotlib.use("Agg", force=True)


def _parse_float_list(raw: str, name: str) -> List[float]:
    tokens = [tok for tok in re.split(r"[\s,;]+", raw.strip()) if tok]
    if not tokens:
        raise ValueError(f"--{name} must contain at least one numeric value.")
    try:
        return [float(tok) for tok in tokens]
    except ValueError as exc:
        raise ValueError(f"Could not parse numeric values for --{name}: {raw!r}") from exc


def _parse_elements_arg(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    elements = [item.strip() for item in re.split(r"[\s,;]+", raw.strip()) if item.strip()]
    if not elements:
        raise ValueError("--elements must specify at least one element symbol.")
    return elements


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(str(h)) for h in headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    header_line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "  ".join("-" * widths[i] for i in range(len(headers)))
    body_lines = [
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        for row in str_rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _write_records(
    records: Sequence[Dict[str, Any]],
    output_path: Union[str, Path],
    fieldnames: Optional[Sequence[str]] = None,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix == ".json":
        with path.open("w", encoding="utf-8") as handle:
            json.dump(list(records), handle, indent=2)
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        resolved_fields = (
            list(fieldnames)
            if fieldnames is not None
            else (list(records[0].keys()) if records else [])
        )
        with path.open("w", encoding="utf-8", newline="") as handle:
            if resolved_fields:
                writer = csv.DictWriter(
                    handle, fieldnames=resolved_fields, delimiter=delimiter
                )
                writer.writeheader()
                writer.writerows(records)
    else:
        raise ValueError(
            f"Unsupported output extension '{path.suffix}'. Use .csv, .tsv, or .json."
        )


def _load_spectrum(
    path: str,
    scan: Optional[int] = None,
    scan_range: Optional[Tuple[int, int]] = None,
    no_subtract: bool = False,
    delimiter: Optional[str] = None,
    verbose: bool = False,
):
    from .experiment import Experiment, Spectrum

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Spectrum file not found: '{file_path}'")

    suffix = file_path.suffix.lower()
    if suffix == ".mzxml":
        if scan is not None and scan_range is not None:
            raise ValueError("Use either --scan or --scan-range, not both.")
        exp = Experiment(str(file_path), format="mzXML", verbose=verbose)
        if exp.len == 0:
            raise ValueError(f"No spectra found in '{file_path}'.")
        if scan is not None:
            if scan < 0 or scan >= exp.len:
                raise ValueError(
                    f"--scan {scan} is out of range for '{file_path}' (0..{exp.len - 1})."
                )
            return exp[scan]
        if scan_range is not None:
            start, end = scan_range
            if start < 0 or end <= start or end > exp.len:
                raise ValueError(
                    f"--scan-range {start} {end} is invalid for '{file_path}' "
                    f"(valid: 0 <= START < END <= {exp.len})."
                )
            return exp.summarize(start, end, subtract=not no_subtract)
        return exp.summarize(subtract=not no_subtract)

    if suffix in SUPPORTED_TABLE_EXTENSIONS:
        if scan is not None or scan_range is not None:
            print(
                "Note: --scan and --scan-range only apply to .mzXML files and are ignored for tabular spectra.",
                file=sys.stderr,
            )
        return Spectrum.from_csv(file_path, delimiter=delimiter)

    supported = ", ".join(sorted(SUPPORTED_SPECTRUM_EXTENSIONS))
    raise ValueError(
        f"Unsupported spectrum format '{file_path.suffix}'. Supported formats: {supported}."
    )


def _run_deisotoping(
    spectrum,
    min_distance: float,
    delta: float,
    max_charge: int,
    charged: bool,
    algorithm: str,
    alpha: Optional[float],
    intensity_threshold: Optional[float],
):
    from .deisotoping.TreeMultideiso import MultiDeisotoper

    if algorithm == "manual" and intensity_threshold is None:
        raise ValueError("--intensity-threshold is required when --algorithm manual is selected.")

    deisotoper = MultiDeisotoper(max_charge=max_charge)
    deisotoper.load(min_distance=min_distance, delta=delta)

    peak_kwargs: Dict[str, Any] = {}
    if algorithm == "manual":
        peak_kwargs["algorithm"] = None
        peak_kwargs["threshold"] = intensity_threshold
    else:
        peak_kwargs["algorithm"] = algorithm
        if alpha is not None:
            peak_kwargs["alpha"] = alpha
        if intensity_threshold is not None:
            peak_kwargs["threshold"] = intensity_threshold

    return deisotoper.run(spectrum, charged=charged, **peak_kwargs)


def _build_classifier(
    model_name: str,
    weights: Optional[str],
    elements: Optional[List[str]],
):
    from .formula.hr.nn_model import ElementClassifier

    return ElementClassifier(Model=model_name, weights=weights, elements=elements)


def _plot_analyze_predictions(
    spectrum,
    clusters: Sequence[Dict[str, Any]],
    elements_to_plot: Sequence[str],
    threshold: float,
    plot_path: str,
    x_left: Optional[float] = None,
    x_right: Optional[float] = None,
    y_max: Optional[float] = None,
) -> None:
    _ensure_headless_matplotlib()
    import matplotlib.pyplot as plt
    import numpy as np

    mz = np.asarray(spectrum.masses, dtype=np.float64)
    ints = np.asarray(spectrum.ints, dtype=np.float64)
    max_int = float(np.max(ints)) if ints.size > 0 else 1.0
    rel_ints = ints / max_int if max_int > 0 else ints

    left = float(mz[0]) if x_left is None else x_left
    right = float(mz[-1]) if x_right is None else x_right
    mask = (mz >= left) & (mz <= right)

    palette = [
        "#d62728",
        "#1f77b4",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
    ]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(mz[mask], rel_ints[mask], color="black", linewidth=0.6)

    for idx, elem in enumerate(elements_to_plot):
        color = palette[idx % len(palette)]
        ax.scatter([], [], color=color, label=elem)
        for cluster in clusters:
            prob = float(cluster["probas"].get(elem, 0.0))
            if prob < threshold:
                continue
            c_mz = cluster["mz"]
            c_ints = cluster["rel_ints"]
            in_window = (c_mz >= left) & (c_mz <= right)
            if np.any(in_window):
                ax.scatter(
                    c_mz[in_window],
                    c_ints[in_window],
                    alpha=min(max(prob, 0.15), 1.0),
                    color=color,
                    s=28,
                    zorder=3,
                )

    ax.set_xlim(left, right)
    if y_max is not None:
        ax.set_ylim(-0.05, y_max)
    else:
        ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("m/z")
    ax.set_ylabel("Relative intensity")
    ax.legend(loc="upper right")
    fig.tight_layout()

    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _cmd_analyze(args: argparse.Namespace) -> int:
    import numpy as np

    spectrum = _load_spectrum(
        args.spectrum,
        scan=args.scan,
        scan_range=tuple(args.scan_range) if args.scan_range else None,
        no_subtract=args.no_subtract,
        delimiter=args.delimiter,
        verbose=args.verbose,
    )
    labels = _run_deisotoping(
        spectrum,
        min_distance=args.min_distance,
        delta=args.delta,
        max_charge=args.max_charge,
        charged=False,
        algorithm=args.algorithm,
        alpha=args.alpha,
        intensity_threshold=args.intensity_threshold,
    )

    elements_override = _parse_elements_arg(args.elements)
    clf = _build_classifier(args.model, args.weights, elements_override)
    model_elements = list(clf.elements)

    filter_elements = [el.strip() for el in (args.filter_element or []) if el.strip()]
    for el in filter_elements:
        if el not in model_elements:
            raise ValueError(
                f"Filter element '{el}' is not in model elements: {', '.join(model_elements)}."
            )

    mz = np.asarray(spectrum.masses, dtype=np.float64)
    ints = np.asarray(spectrum.ints, dtype=np.float64)
    global_max = float(np.max(ints)) if ints.size > 0 else 1.0
    rel_ints = ints / global_max if global_max > 0 else ints

    unique_labels = sorted(int(lbl) for lbl in set(labels) if lbl >= 0)
    all_records: List[Dict[str, Any]] = []
    plot_clusters: List[Dict[str, Any]] = []

    for cluster_id in unique_labels:
        idxs = np.where(labels == cluster_id)[0]
        if idxs.size < 2 or idxs.size > 25:
            continue

        c_mz = mz[idxs]
        c_rel_ints = rel_ints[idxs]
        if float(np.max(c_rel_ints)) <= 0:
            continue

        probas = clf.predict_proba((c_mz, c_rel_ints))
        predicted = [elem for elem in model_elements if probas[elem] >= args.threshold]
        base_idx = int(np.argmax(c_rel_ints))

        record: Dict[str, Any] = {
            "cluster_id": cluster_id,
            "n_peaks": int(idxs.size),
            "base_mz": round(float(c_mz[base_idx]), 5),
            "mz_min": round(float(np.min(c_mz)), 5),
            "mz_max": round(float(np.max(c_mz)), 5),
            "max_rel_intensity": round(float(np.max(c_rel_ints)), 6),
            "predicted_elements": ",".join(predicted),
        }
        for elem in model_elements:
            record[f"prob_{elem}"] = round(float(probas[elem]), 4)

        all_records.append(record)
        plot_clusters.append({"mz": c_mz, "rel_ints": c_rel_ints, "probas": probas})

    all_records.sort(key=lambda row: row["base_mz"])

    if filter_elements:
        filtered_records = [
            row
            for row in all_records
            if any(
                elem in row["predicted_elements"].split(",")
                for elem in filter_elements
            )
        ]
    else:
        filtered_records = all_records

    if args.all or filter_elements:
        display_records = filtered_records
    else:
        display_records = [row for row in filtered_records if row["predicted_elements"]]

    if display_records:
        headers = ["cluster_id", "n_peaks", "base_mz", "max_rel_int", "predicted", "top_probs"]
        table_rows = []
        for row in display_records:
            top_pairs = sorted(
                ((el, row[f"prob_{el}"]) for el in model_elements),
                key=lambda kv: kv[1],
                reverse=True,
            )[:3]
            top_str = ", ".join(f"{el}:{prob:.3f}" for el, prob in top_pairs)
            table_rows.append(
                [
                    row["cluster_id"],
                    row["n_peaks"],
                    f"{row['base_mz']:.4f}",
                    f"{row['max_rel_intensity']:.4f}",
                    row["predicted_elements"] or "-",
                    top_str,
                ]
            )
        print(_format_table(headers, table_rows))
    else:
        print(
            f"No isotopic distributions matched (evaluated {len(all_records)} clusters "
            f"at threshold={args.threshold})."
        )

    if args.output:
        records_to_save = filtered_records if filter_elements else all_records
        analyze_fields = [
            "cluster_id",
            "n_peaks",
            "base_mz",
            "mz_min",
            "mz_max",
            "max_rel_intensity",
            "predicted_elements",
            *(f"prob_{elem}" for elem in model_elements),
        ]
        _write_records(records_to_save, args.output, fieldnames=analyze_fields)
        print(f"Saved {len(records_to_save)} rows to {args.output}")

    if args.plot:
        plot_elements = [el.strip() for el in (args.plot_element or []) if el.strip()]
        if not plot_elements:
            plot_elements = ["Pd"] if "Pd" in model_elements else [model_elements[0]]
        for el in plot_elements:
            if el not in model_elements:
                raise ValueError(
                    f"Plot element '{el}' is not in model elements: {', '.join(model_elements)}."
                )
        _plot_analyze_predictions(
            spectrum=spectrum,
            clusters=plot_clusters,
            elements_to_plot=plot_elements,
            threshold=args.threshold,
            plot_path=args.plot,
            x_left=args.x_left,
            x_right=args.x_right,
            y_max=args.y_max,
        )
        print(f"Saved plot to {args.plot}")

    return 0


def _load_isodistributions_from_file(path: str) -> List[Tuple[str, List[float], List[float]]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: '{file_path}'")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        items = payload if isinstance(payload, list) else [payload]
        out: List[Tuple[str, List[float], List[float]]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at entry {idx} in '{file_path}'.")
            mz_vals = (
                item["mz"]
                if "mz" in item and item["mz"] is not None
                else item.get("masses")
            )
            int_vals = (
                item["ints"]
                if "ints" in item and item["ints"] is not None
                else item.get("intensity", item.get("intensities"))
            )
            if mz_vals is None or int_vals is None:
                raise ValueError(
                    f"JSON entry {idx} in '{file_path}' must contain 'mz' and 'ints' (or 'intensity')."
                )
            entry_id = str(item.get("id", item.get("formula", f"item_{idx}")))
            out.append((entry_id, [float(x) for x in mz_vals], [float(x) for x in int_vals]))
        return out

    if suffix in SUPPORTED_TABLE_EXTENSIONS:
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_lines = [
                line.strip()
                for line in handle
                if line.strip() and not line.lstrip().startswith("#")
            ]
        if not raw_lines:
            raise ValueError(f"Input file '{file_path}' is empty.")

        sample_line = raw_lines[1] if len(raw_lines) > 1 else raw_lines[0]
        delimiter = None
        for cand in ("\t", ",", ";"):
            if cand in sample_line:
                delimiter = cand
                break

        def _split(line: str) -> List[str]:
            if delimiter is None:
                return line.split()
            return next(csv.reader([line], delimiter=delimiter))

        first_parts = [p.strip() for p in _split(raw_lines[0])]
        has_header = False
        id_col: Optional[int] = None
        mz_col = 0
        int_col = 1

        try:
            float(first_parts[0])
            float(first_parts[1])
        except (ValueError, IndexError):
            has_header = True
            lower_headers = [p.lower() for p in first_parts]
            for name in ("id", "group", "cluster_id", "label", "formula", "name"):
                if name in lower_headers:
                    id_col = lower_headers.index(name)
                    break
            for name in ("mz", "m/z", "mass", "masses"):
                if name in lower_headers:
                    mz_col = lower_headers.index(name)
                    break
            else:
                mz_col = 1 if id_col == 0 else 0
            for name in ("intensity", "ints", "int", "intensities", "rel_intensity"):
                if name in lower_headers:
                    int_col = lower_headers.index(name)
                    break
            else:
                int_col = mz_col + 1

        data_lines = raw_lines[1:] if has_header else raw_lines
        if not has_header and len(first_parts) >= 3:
            # Support headerless 3-column format: id, mz, intensity
            try:
                float(first_parts[1])
                float(first_parts[2])
                id_col, mz_col, int_col = 0, 1, 2
            except ValueError:
                pass

        grouped: Dict[str, Tuple[List[float], List[float]]] = {}
        order: List[str] = []
        for line_no, line in enumerate(data_lines, start=2 if has_header else 1):
            parts = [p.strip() for p in _split(line)]
            if len(parts) <= max(mz_col, int_col):
                continue
            group_id = parts[id_col] if id_col is not None else file_path.stem
            try:
                mz_val = float(parts[mz_col])
                int_val = float(parts[int_col])
            except ValueError as exc:
                raise ValueError(
                    f"Could not parse numeric m/z & intensity on line {line_no} of '{file_path}': {line!r}"
                ) from exc
            if group_id not in grouped:
                grouped[group_id] = ([], [])
                order.append(group_id)
            grouped[group_id][0].append(mz_val)
            grouped[group_id][1].append(int_val)

        if not order:
            raise ValueError(f"No valid isotopic distribution rows found in '{file_path}'.")
        return [(gid, grouped[gid][0], grouped[gid][1]) for gid in order]

    raise ValueError(
        f"Unsupported input file extension '{file_path.suffix}'. Use .csv, .tsv, .txt, or .json."
    )


def _cmd_predict_iso(args: argparse.Namespace) -> int:
    import numpy as np

    if args.input and (args.mz or args.ints):
        raise ValueError("Provide either --input or (--mz and --ints), not both.")
    if not args.input and not (args.mz and args.ints):
        raise ValueError("Provide either --input PATH or both --mz and --ints.")

    if args.input:
        entries = _load_isodistributions_from_file(args.input)
    else:
        masses = _parse_float_list(args.mz, "mz")
        ints = _parse_float_list(args.ints, "ints")
        entries = [("input", masses, ints)]

    elements_override = _parse_elements_arg(args.elements)
    clf = _build_classifier(args.model, args.weights, elements_override)
    model_elements = list(clf.elements)

    records: List[Dict[str, Any]] = []
    skipped_out_of_range = 0
    is_batch = bool(args.input) and len(entries) > 1
    for entry_id, masses, ints in entries:
        m_arr = np.asarray(masses, dtype=np.float64)
        i_arr = np.asarray(ints, dtype=np.float64)
        if is_batch and (
            m_arr.size < 2
            or m_arr.size > 25
            or m_arr.size != i_arr.size
            or i_arr.size == 0
            or float(np.max(i_arr)) <= 0
        ):
            skipped_out_of_range += 1
            continue
        probas = clf.predict_proba((m_arr, i_arr))
        predicted = [elem for elem in model_elements if probas[elem] >= args.threshold]
        base_idx = int(np.argmax(i_arr))
        row: Dict[str, Any] = {
            "id": entry_id,
            "n_peaks": int(m_arr.size),
            "base_mz": round(float(m_arr[base_idx]), 5),
            "predicted_elements": ",".join(predicted),
        }
        for elem in model_elements:
            row[f"prob_{elem}"] = round(float(probas[elem]), 4)
        records.append(row)

    if skipped_out_of_range:
        print(
            f"Note: skipped {skipped_out_of_range} distribution(s) outside the valid 2..25 peak range.",
            file=sys.stderr,
        )
    if not records:
        raise ValueError(
            "No valid isotopic distributions (2..25 peaks with positive intensity) found to classify."
        )

    headers = ["id", "n_peaks", "base_mz", "predicted", *model_elements]
    table_rows = [
        [
            row["id"],
            row["n_peaks"],
            f"{row['base_mz']:.4f}",
            row["predicted_elements"] or "-",
            *(f"{row[f'prob_{el}']:.3f}" for el in model_elements),
        ]
        for row in records
    ]
    print(_format_table(headers, table_rows))

    if args.output:
        pred_fields = [
            "id",
            "n_peaks",
            "base_mz",
            "predicted_elements",
            *(f"prob_{elem}" for elem in model_elements),
        ]
        _write_records(records, args.output, fieldnames=pred_fields)
        print(f"Saved {len(records)} rows to {args.output}")

    return 0


def _parse_formula_spec(spec: str, default_charge: int) -> Tuple[str, int]:
    text = spec.strip()
    if not text:
        raise ValueError("Empty formula specification.")
    if ":" in text:
        formula_str, charge_str = text.rsplit(":", 1)
        formula_str = formula_str.strip()
        try:
            charge = int(charge_str.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid charge in formula specification '{spec}' (expected FORMULA:CHARGE)."
            ) from exc
        if charge == 0:
            raise ValueError(f"Charge must be non-zero in '{spec}'.")
        return formula_str, charge
    return text, default_charge


def _load_formulas_from_file(path: str, default_charge: int) -> List[Tuple[str, int]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Formulas file not found: '{file_path}'")

    with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
        raw_lines = [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]

    if not raw_lines:
        raise ValueError(f"Formulas file '{file_path}' is empty.")

    suffix = file_path.suffix.lower()
    formulas: List[Tuple[str, int]] = []

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        first_parts = [p.strip() for p in next(csv.reader([raw_lines[0]], delimiter=delimiter))]
        lower_headers = [p.lower() for p in first_parts]
        has_header = "formula" in lower_headers
        formula_col = lower_headers.index("formula") if has_header else 0
        charge_col = lower_headers.index("charge") if has_header and "charge" in lower_headers else (
            1 if (not has_header and len(first_parts) >= 2) else None
        )
        start_idx = 1 if has_header else 0
        for line in raw_lines[start_idx:]:
            parts = [p.strip() for p in next(csv.reader([line], delimiter=delimiter))]
            if not parts or not parts[formula_col]:
                continue
            charge = default_charge
            if charge_col is not None and len(parts) > charge_col and parts[charge_col]:
                charge = int(parts[charge_col])
            if charge == 0:
                raise ValueError(
                    f"Charge must be non-zero for formula '{parts[formula_col]}' in '{file_path}'."
                )
            formulas.append(_parse_formula_spec(parts[formula_col], charge))
    else:
        for line in raw_lines:
            parts = line.split()
            if len(parts) >= 2 and re.fullmatch(r"[+-]?\d+", parts[1]):
                charge = int(parts[1])
                if charge == 0:
                    raise ValueError(f"Charge must be non-zero in '{file_path}': {line!r}")
                formulas.append((parts[0], charge))
            else:
                formulas.append(_parse_formula_spec(parts[0], default_charge))

    if not formulas:
        raise ValueError(f"No formulas parsed from '{file_path}'.")
    return formulas


def _safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "formula"


def _cmd_check(args: argparse.Namespace) -> int:
    from .formula import Formula
    from .formula.check_formula import check_presence

    if args.charge == 0:
        raise ValueError("--charge must be non-zero.")

    formula_specs: List[Tuple[str, int]] = []
    for raw_formula in args.formula or []:
        formula_specs.append(_parse_formula_spec(raw_formula, args.charge))
    if args.formulas_file:
        formula_specs.extend(_load_formulas_from_file(args.formulas_file, args.charge))

    if not formula_specs:
        raise ValueError("Provide at least one --formula or --formulas-file.")

    if args.plot and len(formula_specs) > 1:
        raise ValueError(
            "--plot supports a single formula. Use --plot-dir when checking multiple formulas."
        )

    spectrum = _load_spectrum(
        args.spectrum,
        scan=args.scan,
        scan_range=tuple(args.scan_range) if args.scan_range else None,
        no_subtract=args.no_subtract,
        delimiter=args.delimiter,
        verbose=args.verbose,
    )

    if args.plot or args.plot_dir:
        _ensure_headless_matplotlib()
        from .formula.plot import plot_compare

    plot_dir_path: Optional[Path] = None
    if args.plot_dir:
        plot_dir_path = Path(args.plot_dir)
        plot_dir_path.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for formula_str, charge in formula_specs:
        try:
            formula_obj = Formula(formula_str, charge=charge)
        except Exception as exc:
            raise ValueError(f"Invalid molecular formula '{formula_str}': {exc}") from exc
        cos_dist, _real_coords, matched_frac, mass_delta = check_presence(
            spectrum,
            formula_obj,
            cal_error=args.cal_error,
            dist_error=args.dist_error,
            distance=args.distance,
            max_peaks=args.max_peaks,
            delta_calc_method=args.delta_calc_method,
        )

        record = {
            "formula": formula_obj.str_formula,
            "charge": int(charge),
            "monoisotopic_mz": round(float(formula_obj.monoisotopic_mass), 5),
            "cosine_distance": round(float(cos_dist), 6),
            "matched_peaks_pct": round(float(matched_frac) * 100.0, 2),
            "mass_error_ppm": round(float(mass_delta), 3),
        }
        records.append(record)

        target_plot: Optional[Path] = None
        if args.plot:
            target_plot = Path(args.plot)
            target_plot.parent.mkdir(parents=True, exist_ok=True)
        elif plot_dir_path is not None:
            target_plot = plot_dir_path / f"{_safe_filename(formula_obj.str_formula)}_z{charge}.png"

        if target_plot is not None:
            plot_compare(
                spectrum,
                formula_obj,
                cal_error=args.cal_error,
                dist_error=args.dist_error,
                distance=args.distance,
                max_peaks=args.max_peaks,
                delta_calc_method=args.delta_calc_method,
                path=str(target_plot),
                y_max=args.y_max,
                show=False,
            )

    headers = ["formula", "charge", "mono_mz", "cosine_dist", "matched_%", "error_ppm"]
    table_rows = [
        [
            row["formula"],
            row["charge"],
            f"{row['monoisotopic_mz']:.4f}",
            f"{row['cosine_distance']:.5f}",
            f"{row['matched_peaks_pct']:.1f}",
            f"{row['mass_error_ppm']:.2f}",
        ]
        for row in records
    ]
    print(_format_table(headers, table_rows))

    if args.output:
        check_fields = [
            "formula",
            "charge",
            "monoisotopic_mz",
            "cosine_distance",
            "matched_peaks_pct",
            "mass_error_ppm",
        ]
        _write_records(records, args.output, fieldnames=check_fields)
        print(f"Saved {len(records)} rows to {args.output}")
    if args.plot:
        print(f"Saved comparison plot to {args.plot}")
    if plot_dir_path is not None:
        print(f"Saved {len(records)} comparison plot(s) to {plot_dir_path}")

    return 0


def _cmd_deisotope(args: argparse.Namespace) -> int:
    import numpy as np

    spectrum = _load_spectrum(
        args.spectrum,
        scan=args.scan,
        scan_range=tuple(args.scan_range) if args.scan_range else None,
        no_subtract=args.no_subtract,
        delimiter=args.delimiter,
        verbose=args.verbose,
    )
    labels = _run_deisotoping(
        spectrum,
        min_distance=args.min_distance,
        delta=args.delta,
        max_charge=args.max_charge,
        charged=args.charged,
        algorithm=args.algorithm,
        alpha=args.alpha,
        intensity_threshold=args.intensity_threshold,
    )

    mz = np.asarray(spectrum.masses, dtype=np.float64)
    ints = np.asarray(spectrum.ints, dtype=np.float64)

    if args.min_peaks < 1:
        raise ValueError("--min-peaks must be >= 1.")

    unique_labels = sorted(int(lbl) for lbl in set(labels) if lbl >= 0)
    cluster_records: List[Dict[str, Any]] = []
    peak_records: List[Dict[str, Any]] = []

    for lbl in unique_labels:
        idxs = np.where(labels == lbl)[0]
        if idxs.size < args.min_peaks:
            continue
        c_mz = mz[idxs]
        c_ints = ints[idxs]
        base_idx = int(np.argmax(c_ints))
        cluster_records.append(
            {
                "label": lbl,
                "n_peaks": int(idxs.size),
                "base_mz": round(float(c_mz[base_idx]), 5),
                "mz_min": round(float(np.min(c_mz)), 5),
                "mz_max": round(float(np.max(c_mz)), 5),
                "max_intensity": round(float(np.max(c_ints)), 4),
            }
        )
        for m_val, i_val in zip(c_mz, c_ints):
            peak_records.append(
                {
                    "id": lbl,
                    "mz": round(float(m_val), 6),
                    "intensity": round(float(i_val), 6),
                }
            )

    cluster_records.sort(key=lambda row: row["base_mz"])

    if cluster_records:
        headers = ["label", "n_peaks", "base_mz", "mz_min", "mz_max", "max_intensity"]
        table_rows = [
            [
                row["label"],
                row["n_peaks"],
                f"{row['base_mz']:.4f}",
                f"{row['mz_min']:.4f}",
                f"{row['mz_max']:.4f}",
                f"{row['max_intensity']:.2f}",
            ]
            for row in cluster_records
        ]
        print(_format_table(headers, table_rows))
    else:
        print("No isotopic clusters detected.")

    if args.output:
        cluster_fields = ["label", "n_peaks", "base_mz", "mz_min", "mz_max", "max_intensity"]
        _write_records(cluster_records, args.output, fieldnames=cluster_fields)
        print(f"Saved {len(cluster_records)} cluster(s) to {args.output}")
    if args.peaks_output:
        if args.charged:
            print(
                "Note: --charged groups peaks by charge state rather than isotopic cluster; "
                "omit --charged to export per-cluster distributions for 'medusa predict-iso --input'.",
                file=sys.stderr,
            )
        _write_records(peak_records, args.peaks_output, fieldnames=["id", "mz", "intensity"])
        print(f"Saved {len(peak_records)} labeled peak(s) to {args.peaks_output}")
    if args.plot:
        _ensure_headless_matplotlib()
        from .plot import plot_spectrum

        plot_path = Path(args.plot)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_spectrum(
            spectrum,
            labels=labels,
            x_left=args.x_left,
            x_right=args.x_right,
            y_max=args.y_max,
            path=str(plot_path),
            show=False,
            annotate_distributions=args.annotate,
        )
        print(f"Saved deisotoping plot to {args.plot}")

    return 0


def _add_spectrum_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "spectrum",
        help="Path to input mass spectrum (.mzXML, .csv, .tsv, or .txt).",
    )
    parser.add_argument(
        "--scan",
        type=int,
        default=None,
        help="0-based scan index to extract from .mzXML (default: summarize all scans).",
    )
    parser.add_argument(
        "--scan-range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help="Scan index range [START, END) to summarize for .mzXML.",
    )
    parser.add_argument(
        "--no-subtract",
        action="store_true",
        help="Disable background subtraction when summarizing a scan range in .mzXML.",
    )
    parser.add_argument(
        "--delimiter",
        default=None,
        help="Column delimiter for tabular spectra (.csv/.tsv/.txt). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show progress bars when loading .mzXML files.",
    )


def _add_deisotoping_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-distance",
        type=float,
        default=0.01,
        help="Minimum m/z distance between neighbouring peaks (default: 0.01).",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.0372,
        help="Allowed m/z tolerance for isotope spacing links (default: 0.0372).",
    )
    parser.add_argument(
        "--max-charge",
        type=int,
        default=2,
        help="Maximum ion charge state considered during graph deisotoping (default: 2).",
    )
    parser.add_argument(
        "--algorithm",
        choices=PEAK_ALGORITHMS,
        default="quantile",
        help="Peak picking thresholding algorithm (default: quantile).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Quantile parameter for --algorithm quantile (default: 0.995).",
    )
    parser.add_argument(
        "--intensity-threshold",
        type=float,
        default=None,
        help="Manual intensity threshold (required for --algorithm manual).",
    )


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="two_encoders_augmented",
        help="Neural network architecture (default: two_encoders_augmented).",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to custom .ckpt/.pt model weights (defaults to bundled weights for --model).",
    )
    parser.add_argument(
        "--elements",
        default=None,
        help="Comma-separated target element symbols for custom/finetuned models (e.g. 'Pd,Ni,Cu,Ir,Ag,Ru,Cl,Br').",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for positive element prediction (default: 0.5).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medusa",
        description="MEDUSA-HR: High-resolution mass spectrometry deisotoping, element recognition, and formula verification.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. analyze
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Run full pipeline: load spectrum -> deisotope -> predict elements.",
    )
    _add_spectrum_args(p_analyze)
    _add_deisotoping_args(p_analyze)
    _add_model_args(p_analyze)
    p_analyze.add_argument(
        "--filter-element",
        action="append",
        default=None,
        help="Show/save only clusters predicted to contain this element (repeatable).",
    )
    p_analyze.add_argument(
        "--all",
        action="store_true",
        help="Print all evaluated clusters to stdout, including those with no predicted elements.",
    )
    p_analyze.add_argument(
        "--output",
        default=None,
        help="Save results to a .csv, .tsv, or .json file.",
    )
    p_analyze.add_argument(
        "--plot",
        default=None,
        help="Save spectrum plot with highlighted element predictions to PNG.",
    )
    p_analyze.add_argument(
        "--plot-element",
        action="append",
        default=None,
        help="Element to highlight on --plot (repeatable; default: Pd).",
    )
    p_analyze.add_argument("--x-left", type=float, default=None, help="Left m/z limit for --plot.")
    p_analyze.add_argument("--x-right", type=float, default=None, help="Right m/z limit for --plot.")
    p_analyze.add_argument("--y-max", type=float, default=None, help="Upper relative-intensity limit for --plot.")
    p_analyze.set_defaults(func=_cmd_analyze)

    # 2. predict-iso
    p_pred = subparsers.add_parser(
        "predict-iso",
        help="Predict target elements from isolated isotopic distribution(s).",
    )
    p_pred.add_argument(
        "--mz",
        default=None,
        help="Comma- or space-separated peak m/z values (use together with --ints).",
    )
    p_pred.add_argument(
        "--ints",
        default=None,
        help="Comma- or space-separated peak intensities (use together with --mz).",
    )
    p_pred.add_argument(
        "--input",
        default=None,
        help="Path to .csv/.tsv/.txt (columns [id,]mz,intensity) or .json file.",
    )
    _add_model_args(p_pred)
    p_pred.add_argument(
        "--output",
        default=None,
        help="Save predictions to a .csv, .tsv, or .json file.",
    )
    p_pred.set_defaults(func=_cmd_predict_iso)

    # 3. check
    p_check = subparsers.add_parser(
        "check",
        help="Verify presence of one or more molecular formulas in a spectrum.",
    )
    _add_spectrum_args(p_check)
    p_check.add_argument(
        "--formula",
        action="append",
        default=None,
        help="Molecular formula to check (repeatable; optional ':charge' suffix, e.g. 'C27H36N2H:1').",
    )
    p_check.add_argument(
        "--formulas-file",
        default=None,
        help="Path to .txt (one formula per line) or .csv/.tsv (columns formula[,charge]).",
    )
    p_check.add_argument(
        "--charge",
        type=int,
        default=1,
        help="Default ion charge when not specified per formula (default: 1).",
    )
    p_check.add_argument(
        "--cal-error",
        type=float,
        default=0.006,
        help="Calibration m/z tolerance around the first peak (default: 0.006).",
    )
    p_check.add_argument(
        "--dist-error",
        type=float,
        default=0.003,
        help="Allowed m/z spacing error for subsequent isotope peaks (default: 0.003).",
    )
    p_check.add_argument(
        "--distance",
        type=int,
        default=50,
        help="Peak-finding minimum index distance passed to scipy.signal.find_peaks (default: 50).",
    )
    p_check.add_argument(
        "--max-peaks",
        type=int,
        default=5,
        help="Maximum number of candidate first peaks to test (default: 5).",
    )
    p_check.add_argument(
        "--delta-calc-method",
        choices=("only_max", "all_peaks"),
        default="only_max",
        help="Method for mass error (ppm) calculation (default: only_max).",
    )
    p_check.add_argument(
        "--output",
        default=None,
        help="Save verification results to a .csv, .tsv, or .json file.",
    )
    p_check.add_argument(
        "--plot",
        default=None,
        help="Save comparison plot PNG (for a single formula).",
    )
    p_check.add_argument(
        "--plot-dir",
        default=None,
        help="Directory to save comparison plot PNGs (works for one or multiple formulas).",
    )
    p_check.add_argument(
        "--y-max",
        choices=("total_slice", "detected"),
        default="total_slice",
        help="Experimental y-axis scaling for comparison plots (default: total_slice).",
    )
    p_check.set_defaults(func=_cmd_check)

    # 4. deisotope
    p_deiso = subparsers.add_parser(
        "deisotope",
        help="Run graph-based MultiDeisotoper on a spectrum.",
    )
    _add_spectrum_args(p_deiso)
    _add_deisotoping_args(p_deiso)
    p_deiso.add_argument(
        "--charged",
        action="store_true",
        help="Label peaks by predicted charge state instead of isotope cluster ID.",
    )
    p_deiso.add_argument(
        "--min-peaks",
        type=int,
        default=1,
        help="Minimum peaks per cluster to include in summary and --peaks-output (default: 1).",
    )
    p_deiso.add_argument(
        "--output",
        default=None,
        help="Save cluster summary table to a .csv, .tsv, or .json file.",
    )
    p_deiso.add_argument(
        "--peaks-output",
        default=None,
        help="Save labeled peaks (id, mz, intensity) to .csv/.tsv/.json (compatible with predict-iso --input).",
    )
    p_deiso.add_argument(
        "--plot",
        default=None,
        help="Save deisotoped spectrum plot to PNG.",
    )
    p_deiso.add_argument("--x-left", type=float, default=None, help="Left m/z limit for --plot.")
    p_deiso.add_argument("--x-right", type=float, default=None, help="Right m/z limit for --plot.")
    p_deiso.add_argument("--y-max", type=float, default=None, help="Upper intensity limit for --plot (-1 for local max).")
    p_deiso.add_argument(
        "--annotate",
        action="store_true",
        help="Annotate isotope cluster IDs on --plot.",
    )
    p_deiso.set_defaults(func=_cmd_deisotope)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
