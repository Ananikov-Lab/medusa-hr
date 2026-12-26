=========
MEDUSA-HR
=========
Machine learning Enabled Deisotoping and Untargeted Spectra Analysis for High-Resolution Mass Spectrometry
---------------------------------------------------------------------------------------------------------

What is this?
=============

.. image:: medusa_toc.png
    :width: 100%

|

This is the official documentation and code repository for the *Nature Communications* article:

`Automatic recognition of Pd ions in high-resolution mass spectra of multicomponent samples without visible fine isotope structures <https://www.nature.com/articles/s41467-026-77431-1>`_ (*Nature Communications* **17**, 10748, 2026; DOI: ``10.1038/s41467-026-77431-1``).

Mass spectrometry (MS) is a convenient, highly sensitive, and reliable method for the analysis of complex mixtures, which is vital for materials science, life sciences fields such as metabolomics and proteomics, and mechanistic research in chemistry. Although it is one of the most powerful methods for individual compound detection, complete signal assignment in complex mixtures is still a great challenge. MEDUSA-HR extends the MEDUSA framework to high-resolution mass spectrometry, combining graph-based multicharge deisotoping with deep-learning element recognition and formula verification.

Usage examples
==============

* For Python API basics, see :doc:`quick_start`.
* For command-line usage (``medusa analyze``, ``predict-iso``, ``check``, ``deisotope``), see :doc:`cli`.
* End-to-end notebooks are provided in the ``research`` folder.


Research code
=============

Notebooks and scripts to reproduce the results and figures are provided in the ``research`` folder. Contact authors for more details.

Contribution
============

Feel free to make a PR, if you want to add some new feature, or fix a bug. If it's a feature, please write corresponding docstrings and tests, and make sure, that everything works as expected.


About us
========

The project was built in prof. Ananikov group in the Zelinsky Institute of Organic Chemistry. Read more at http://ananikovlab.ru


.. toctree::
    :hidden:

    quick_start
    cli
    mass_automation
