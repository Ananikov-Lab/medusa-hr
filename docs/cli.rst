======================
Command-Line Interface
======================

MEDUSA-HR ships with a command-line interface (``medusa``) for running high-resolution mass spectrum deisotoping, neural-network element recognition, and molecular formula verification directly from the terminal.

Installation
============

After installing dependencies from ``environment.yml`` or ``requirements.txt``, install the package entry point:

.. code-block:: bash

    pip install -e . --no-deps

This registers the ``medusa`` command in your environment. You can also invoke the CLI without installing entry points (for example, when using ``install_package.py``) via:

.. code-block:: bash

    python -m mass_automation --help

Supported Spectrum Formats
==========================

The ``analyze``, ``check``, and ``deisotope`` commands accept:

* **``.mzXML``**: multi-scan spectra loaded via ``Experiment`` (requires ``pyopenms``). By default, all scans are summed via ``Experiment.summarize()``. Use ``--scan N`` for a single 0-based scan or ``--scan-range START END`` (optionally with ``--no-subtract``) to summarize a scan window.
* **``.csv``, ``.tsv``, ``.txt``**: single-spectrum two-column tables (``m/z``, ``intensity``). Delimiters (``,``, tab, ``;``, or whitespace), optional headers, and ``#`` comment lines are detected automatically; pass ``--delimiter`` to override.

Available Models
================

``analyze`` and ``predict-iso`` support all five bundled neural architectures in ``data/models_hr/NNModels/``:

* ``two_encoders_augmented`` *(default)* — ``LTTwoEncoders`` (``two_encoders_augmented_1.ckpt``)
* ``two_encoders`` — ``TwoEncoders`` (``two_encoders_best.pt``)
* ``single_encoder`` — ``SingleEncoder`` (``single_encoder_best.pt``)
* ``two_channels`` — ``TwoChannels`` (``two_channels_best.pt``)
* ``mlp`` — ``MLP`` (``mlp_best.pt``)

To use a custom or finetuned checkpoint (for instance, trained with ``research/new_element_onboarding/finetune.py``), pass ``--weights /path/to/model.ckpt`` and, if the target element set differs from the default ``Pd,Ni,Cu,Ir,Ag,Ru,Cl,Br`` (or is not embedded in checkpoint hyperparameters), ``--elements Pd,Ni,...``.

Commands
========

``medusa analyze``
------------------

Runs the complete HR-MS element recognition pipeline: load spectrum, deisotope with ``MultiDeisotoper``, and classify each isotopic cluster (2–25 peaks) with ``ElementClassifier``.

.. code-block:: bash

    medusa analyze spectrum.mzXML \
        --algorithm quantile \
        --threshold 0.5 \
        --output results.csv \
        --plot pd_predictions.png \
        --plot-element Pd

Key options:

* ``--scan INT`` / ``--scan-range START END`` / ``--no-subtract`` — scan selection for ``.mzXML``.
* ``--min-distance FLOAT`` (default ``0.01``), ``--delta FLOAT`` (default ``0.0372``), ``--max-charge INT`` (default ``2``).
* ``--algorithm {quantile,std,hist,manual}`` (default ``quantile``), ``--alpha FLOAT``, ``--intensity-threshold FLOAT``.
* ``--model``, ``--weights``, ``--elements``, ``--threshold FLOAT`` (default ``0.5``).
* ``--filter-element SYMBOL`` (repeatable) — restrict printed and saved rows to clusters predicted positive for the specified element(s).
* ``--all`` — print all evaluated clusters to stdout (by default, stdout displays only clusters with at least one positive prediction, while ``--output`` saves all evaluated clusters unless ``--filter-element`` is given).
* ``--output PATH`` — write ``.csv``, ``.tsv``, or ``.json``.
* ``--plot PATH`` — save highlighted spectrum PNG (headless ``Agg`` backend). Supports ``--plot-element`` (repeatable, default ``Pd``), ``--x-left``, ``--x-right``, and ``--y-max``.

``medusa predict-iso``
----------------------

Predicts element probabilities and binary calls directly for one or more isolated isotopic distributions (2–25 peaks; peak intensities are normalized automatically).

Inline single distribution:

.. code-block:: bash

    medusa predict-iso \
        --mz "396.04815,397.05459,398.04022,399.05305,400.04995" \
        --ints "1.0,0.22053,0.98608,0.21574,0.02625"

Batch input from CSV/TSV or JSON:

.. code-block:: bash

    medusa predict-iso --input distributions.csv --output predictions.json

Supported ``--input`` formats:

* **CSV/TSV/TXT**: two columns ``mz,intensity`` (single distribution) or three columns ``id,mz,intensity`` (multiple distributions grouped by ``id``/``group``/``cluster_id``/``label``/``formula``). Files exported by ``medusa deisotope --peaks-output`` can be passed directly here; in multi-distribution batch files, clusters outside the valid 2–25 peak range (such as singletons) are skipped with a summary note on ``stderr``.
* **JSON**: a single object ``{"mz": [...], "ints": [...]}`` (or ``"intensity"``) or a list of such objects with optional ``"id"`` / ``"formula"`` keys.

``medusa check``
----------------

Verifies whether one or more molecular formulas are present in a spectrum via ``check_presence`` (cosine distance, matched peaks percentage, and mass error in ppm).

.. code-block:: bash

    # Single formula with comparison plot
    medusa check spectrum.mzXML --formula C27H36N2H:1 --plot compare.png

    # Multiple formulas from CLI and/or file
    medusa check spectrum.csv \
        --formula C27H36N2PdCl:1 \
        --formulas-file candidates.csv \
        --output check_results.csv \
        --plot-dir plots/

Formula specification formats:

* ``--formula FORMULA`` (repeatable): accepts an optional ``:charge`` suffix (e.g., ``C27H36N2H2:2``); otherwise uses ``--charge`` (default ``1``).
* ``--formulas-file PATH``: plain-text ``.txt`` (one formula per line, optionally ``FORMULA CHARGE`` or ``FORMULA:CHARGE``; ``#`` comments ignored) or ``.csv``/``.tsv`` with ``formula`` and optional ``charge`` columns.

Key options:

* ``--cal-error FLOAT`` (default ``0.006``), ``--dist-error FLOAT`` (default ``0.003``), ``--distance INT`` (default ``50``), ``--max-peaks INT`` (default ``5``), ``--delta-calc-method {only_max,all_peaks}`` (default ``only_max``).
* ``--output PATH`` (``.csv``, ``.tsv``, or ``.json``).
* ``--plot PATH`` (single formula) or ``--plot-dir DIR`` (one or more formulas), plus ``--y-max {total_slice,detected}``.

``medusa deisotope``
--------------------

Runs graph-based deisotoping (``MultiDeisotoper``) and exports cluster summaries, labeled peak tables, and/or an annotated spectrum plot.

.. code-block:: bash

    medusa deisotope spectrum.mzXML \
        --output clusters.csv \
        --peaks-output labeled_peaks.csv \
        --plot deisotoped.png \
        --annotate

Key options:

* ``--min-distance``, ``--delta``, ``--max-charge``, ``--algorithm``, ``--alpha``, ``--intensity-threshold``.
* ``--charged`` — label peaks by predicted charge state rather than cluster ID.
* ``--min-peaks INT`` (default ``1``) — minimum number of peaks per cluster to include in the summary table and ``--peaks-output`` (set to ``2`` to exclude singleton peaks).
* ``--output PATH`` — cluster summary table (``.csv``, ``.tsv``, ``.json``).
* ``--peaks-output PATH`` — per-peak table with columns ``id,mz,intensity`` for non-noise peaks (compatible with ``medusa predict-iso --input`` when ``--charged`` is not set).
* ``--plot PATH`` — save spectrum plot via ``plot_spectrum`` with optional ``--x-left``, ``--x-right``, ``--y-max``, and ``--annotate``.
