import matplotlib.pyplot as plt
import numpy as np

from mass_automation.formula.check_formula import (check_presence,
                                                   del_isotopologues)

from ..experiment import Spectrum
from . import Formula


def plot_compare(
    spectrum: Spectrum,
    formula: Formula,
    cal_error=0.006,
    dist_error=0.003,
    distance=50,
    max_peaks=5,
    delta_calc_method="all_peaks",
    path=None,
    figsize=(10, 7),
    return_masses=False,
    y_max="total_slice",
    show=True,
):
    """ Spectra comparison visualization.

    Parameters
    ----------
    spectrum : Spectrum
        The spectrum, where algorithm tries to detect the substance.
    formula : Formula
        The Formula class of the substance.
    cal_error : float
        The radius of the first peak' vicinity (default is 0.006).
    dist_error : float
        The possible error in distance between the peaks, characterizes the radius of the second and the next
        peak's vicinity (default is 0.001).
    distance : int
        The parameter, used in peak finding algorithm. (default is 50).
    max_peaks : int
        Limits the number of possible first peaks (default is 5).
    delta_calc_method: Literal["all_peaks", "only_max"]
        Registered error m/z calculation (Default is "all_peaks").
    path : str
        Saves plotting figure in png with dpi = 300.
    figsize: tuple[int]
        Figure size. (default is (10, 7)).
    return_masses: bool
        If True, show m/z values on figures.
    y_max: Literal["detected", "total_slice"]
    show: bool
        plt.show() method if true
    

    """

    hfont = {"fontname": "Arial", "fontsize": "12"}
    sfont = {"fontname": "Arial", "fontsize": "9"}
    teor_masses, teor_ints = formula.isodistribution()
    teor_masses, teor_ints = del_isotopologues(teor_masses, teor_ints)
    # import ipdb; ipdb.set_trace()
    cosine_distance, real_coords, mtchd_p_per, mass_delta = check_presence(
        spectrum, formula, cal_error, dist_error, distance, max_peaks, delta_calc_method
    )
    real_masses, real_ints = real_coords
    plt.figure(figsize=figsize)
    x_left = int(round(teor_masses[0] - 1, 0))
    x_right = int(round(teor_masses[-1] + 1, 0))
    xticks = np.linspace(x_left, x_right, x_right - x_left + 1)
    ax1 = plt.subplot(212)
    ax1.vlines(teor_masses, 0, teor_ints)
    for i in range(len(teor_masses)):
        ax1.annotate(
            f"{round(teor_masses[i], 4):.4f}",
            (teor_masses[i], teor_ints[i] + 0.04),
            ha="center",
            **sfont,
        )
    ax1.set_xlim(x_left, x_right)
    ax1.plot([x_left, x_right], [0, 0])
    ax1.set_ylim(0, 1.1)
    ax1.set_xticks(xticks)
    ax1.annotate(
        "Calculated ", (x_right, teor_ints.max()), weight="bold", ha="right", **hfont
    )

    ax2 = plt.subplot(211)
    ax2.plot(spectrum.masses, spectrum.ints)
    finite_real = np.isfinite(real_masses) & np.isfinite(real_ints)
    if np.any(finite_real):
        ax2.scatter(real_masses[finite_real], real_ints[finite_real], c="orange")
        real_max_for_offset = float(np.max(real_ints[finite_real]))
        for m_val, i_val in zip(real_masses[finite_real], real_ints[finite_real]):
            ax2.annotate(
                f"{round(m_val, 4):.4f}",
                (m_val, i_val + 0.04 * real_max_for_offset),
                ha="center",
                **sfont,
            )
    ax2.set_xlim(x_left, x_right)
   
    finite_real_ints = real_ints[np.isfinite(real_ints)]
    fallback_margin = (
        float(np.max(finite_real_ints))
        if finite_real_ints.size > 0 and float(np.max(finite_real_ints)) > 0
        else 1.0
    )
    if y_max == "total_slice":
        plot_slice_condition = (spectrum.masses >= x_left) & (spectrum.masses <= x_right)
        slice_ints = spectrum.ints[plot_slice_condition]
        slice_finite = slice_ints[np.isfinite(slice_ints)]
        if slice_finite.size > 0 and float(np.max(slice_finite)) > 0:
            y_margin = float(np.max(slice_finite))
        else:
            y_margin = fallback_margin
    elif y_max == "detected":
        y_margin = fallback_margin
    else:
        raise ValueError(f"Unknown y_max: {y_max}")
    
    ax2.set_ylim(0, 1.1 * y_margin)
    ax2.set_xticks(xticks)
    ax1.set_xlabel("m/z", **hfont)
    ax2.annotate(
        "Experimental ", (x_right, y_margin), ha="right", weight="bold", **hfont
    )
    ax2.annotate(
        r"$\Delta$" + f" = {round(mass_delta, 2)} ppm ",
        (x_right, 0.5 * y_margin),
        ha="right",
        **hfont,
    )
    ax2.annotate(
        "Cos. dist. = {:.1e} ".format(cosine_distance),
        (x_right, 0.57 * y_margin),
        ha="right",
        **hfont,
    )
    ax2.annotate(
        f"Matched peaks percentage = {round(mtchd_p_per*100, 1)} %",
        (x_right, 0.64 * y_margin),
        ha="right",
        **hfont,
    )

    if path:
        plt.savefig(path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close()

    if return_masses:
        return real_masses
