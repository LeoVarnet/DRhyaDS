import os
import glob

from pyTMST import AMa_spectrum, f0M_spectrum
import librosa
import numpy as np
from numpy import polynomial as polynomial
import scipy
from matplotlib import pyplot as plt
import pickle

#-------------------------------------------------------------------------------------------------------------------------
# Smoothing methods
#-------------------------------------------------------------------------------------------------------------------------
def smooth_avg(d, options):
    """
        This is just a rolling avg with a rect window of size W
    """
    W = options["wlen"]
    padded = np.pad(d, W, mode='edge')
    smoothed = np.convolve(np.ones(W)/W, padded, mode='valid')[int(W/2):-(int(W/2)+1)]
    return smoothed

#-------------------------------------------------------------------------------------------------------------------------
# Baseline removal methods
#-------------------------------------------------------------------------------------------------------------------------

def baseline_remove_polyfit(s, options):
    """
        Fit a polynomial of degree options["polyfitDegree"] to s and remove it from s.
    """
    polyfitDegree = options["polyfitDegree"]

    p = polynomial.Polynomial.fit(range(len(s)), s, 5)
    polyFit = p(range(len(s)))
    flat = s - polyFit
    return flat

def baseline_remove_monotone_minimum(s, options):
    """
        Estimate the baseline as the monotone minimum of s and remove it from s
    """
    r = np.empty(s.shape)
    i = 0
    while i < len(s):
        A = s[i]
        r[i] = A
        if i < len(s)-1 and s[i+1] - s[i] < 0:
            while i < len(s)-1 and s[i+1]-s[i] < 0:
                r[i] = s[i]
                i = i+1
        else:
            while i < len(s) and s[i] >= A:
                r[i] = A
                i = i+1
    s = s - r
    return s

def baseline_remove_smoothed(s, options):
    """
        Estimate baseline as smoothed signal, then remove baseline from signal.
    """
    wlen = options["wlen"]
    b = smooth_avg(s, {"wlen": wlen})
    return s - b

def baseline_remove_smoothed_local_minima(s, options):
    """
        Estimate baseline with minimum filter with window size W, then moving average.
        Then remove the baseline from the signal
    """
    wlen = options["wlen"]

    b = scipy.ndimage.minimum_filter1d(s, wlen, axis=0)
    b = smooth_avg(b, {"wlen": wlen})
    return s - b

#-------------------------------------------------------------------------------------------------------------------------
# Peak selection methods
#-------------------------------------------------------------------------------------------------------------------------

def find_peaks_scipy(s, options):

    wlen = options["wlen"]

    locs, prop = scipy.signal.find_peaks(s, height=0, width=0, prominence=0, wlen=wlen)

    peaks = prop['peak_heights']
    prominences = prop['prominences']

    if "sortBy" not in options or options["sortBy"] == "height":
        sortIdx = np.flip(np.argsort(peaks))
    elif options["sortBy"] == "prominence":
        sortIdx = np.flip(np.argsort(prominences))
    elif options["sortBy"] == "width":
        widths, _, _, _ = scipy.signal.peak_widths(s, locs, wlen = wlen)
        sortIdx = np.flip(np.argsort(widths))
    else:
        print("error: invalid 'sortBy' options")
        exit(-1)

    peaks = peaks[sortIdx][0:3]
    locs = locs[sortIdx][0:3]

    if(len(locs) != 3):
        print("error, len(locs) != 3")
        exit(-1)

    return locs, peaks

# def find_peaks(d, maxPeaks, minWidth):
#     peaks = []
#     locs = []

#     # find all local maxima
#     for i in range(len(d)):
#         if i != 0 and i != len(d)-1 and d[i] > d[i-1] and d[i] >= d[i+1]:
#             peaks.append(d[i])
#             locs.append(i)

#     peaks = np.array(peaks)
#     locs = np.array(locs, dtype=np.int64)
#     widths = np.empty(locs.shape)

#     for iloc, loc in enumerate(locs):
#         peak = d[loc]

#         # compute prominence of peaks
#         leftBound = 0
#         rightBound = len(d)-1

#         for i in range(loc-1, -1, -1):
#             if d[i] >= peak:
#                 leftBound = i
#                 break

#         for i in range(loc+1, len(d)):
#             if d[i] >= peak:
#                 rightBound = i
#                 break

#         minLeft = np.min(d[leftBound:loc])
#         minRight = np.min(d[loc:rightBound])

#         refLevel = max(minLeft, minRight)
#         prominence = peak - refLevel

#         # find crossing with width reference line
#         widthRef = peak - 0.5*prominence

#         leftCross = 0
#         rightCross = len(d)-1

#         #TODO: linear interpolation to find the crossing
#         for i in range(loc-1, -1, -1):
#             if d[i] <= widthRef:
#                 leftCross = i
#                 break

#         for i in range(loc+1, len(d)):
#             if d[i] <= widthRef:
#                 rightCross = i
#                 break

#         widths[iloc] = rightCross - leftCross

#     # prune peaks less than minWidth
#     cond = widths >= minWidth
#     peaks = peaks[cond]
#     locs = locs[cond]

#     # sort peaks and take the first npeaks
#     sortIndices = np.flip(np.argsort(peaks))
#     peaks = peaks[sortIndices]
#     locs = locs[sortIndices]

#     peaks = peaks[0:min(maxPeaks, len(peaks))]
#     locs = locs[0:min(maxPeaks, len(locs))]

#     peaks = np.pad(peaks, (0, maxPeaks - len(peaks)), constant_values=0)
#     locs = np.pad(locs, (0, maxPeaks - len(locs)), constant_values=-1)

#     return (peaks, locs)

from scipy.signal._peak_finding import _identify_ridge_lines
from scipy.signal._wavelets import _cwt, _ricker

def find_peaks_cwt(s, options):
    cwt_widths = np.array(options["cwt_widths"])
    max_distances = cwt_widths/4
    gap_thresh = np.ceil(cwt_widths[0])

    cwt_dat = _cwt(s, _ricker, cwt_widths)
    ridge_lines = _identify_ridge_lines(cwt_dat, max_distances, gap_thresh)

    #   Ridge lines are (from _peak_finding.py):
    #   "A tuple of 2 1-D sequences. `ridge_lines`[ii][0] are the rows of the
    #   ii-th ridge-line, `ridge_lines`[ii][1] are the columns. Empty if none
    #   found.  Each ridge-line will be sorted by row (increasing), but the
    #   order of the ridge lines is not specified."
    #
    #   (In fact it is a list of lists of 2 1-D sequence)
    #
    #   The location of the max on each ridge lines gives the peaks centroid
    #   The location of the ridge line at the finest scale gives the location of the peak's tip
    #   Length of ridge line can be used as a measure of peak "strength" or "prominence"
    #   We can also compute SNR to sort peaks.

    ridge_len = np.array([len(x[0]) for x in ridge_lines], dtype=np.int32)
    locs = np.array([x[1][0] for x in ridge_lines])
    sortIdx = np.flip(np.argsort(ridge_len))

    locs = locs[sortIdx][0:3]
    peaks = s[locs][0:3]

    return locs, peaks

#-------------------------------------------------------------------------------------------------------------------------
# Functions for plotting peaks and peak histograms
#-------------------------------------------------------------------------------------------------------------------------

def plot_peaks(axs,
               f_spectrums,
               AMspecs,
               find_peaks,
               find_options,
               baseline_remove = None,
               baseline_options = None,
               smooth = None,
               smooth_options = None):
    """
        Plot spectrum peaks and peak locations histogram for a set of spectrums
        (e.g. all spectrum for a given language), using find_peaks method with options
    """
    AMlocs = []

    for f_spectra, AMspec in zip(f_spectrums, AMspecs):

        cutoff = np.nonzero(f_spectra > 100)[0][0]

        f_spectra = f_spectra[:cutoff]
        AMspec = AMspec[:cutoff]
        logAMspec = 10*np.log10(AMspec)
        s = logAMspec

        # smooth
        if smooth != None:
            s = smooth(s, smooth_options)

        # baseline removal
        if baseline_remove != None:
            s = baseline_remove(s, baseline_options)

        # peak selection
        locs, peaks = find_peaks(s, find_options)

        AMlocs.extend(f_spectra[locs])

        axs[0].plot(f_spectra, logAMspec)
        axs[0].scatter(f_spectra[locs], peaks - s[locs] + logAMspec[locs], marker=7, color='red', zorder=len(AMspecs))

    axs[1].hist(AMlocs, bins=f_spectra)


def plot_peaks_per_language(corpus,
                            name,
                            find_peaks,
                            find_options,
                            baseline_remove = None,
                            baseline_options = None,
                            smooth = None,
                            smooth_options = None):
    """
        Plot peaks and peak histogram for each language, using find_peaks method with options.
    """

    print(f"Computing peaks with method {name}...", end='', flush=True)

    fig, axs = plt.subplots(len(corpus.keys()), 2, figsize=(5, 10), layout="constrained")

    for langIndex, (lang, specList) in enumerate(corpus.items()):
        names, f_spectrums, AMspecs = zip(*specList)

        plot_peaks(axs[langIndex], f_spectrums, AMspecs, find_peaks, find_options, baseline_remove, baseline_options, smooth, smooth_options)

        axs[langIndex][0].set_title(lang)
        axs[langIndex][0].set_xscale('log')
        axs[langIndex][1].set_xscale('log')

    print("done")

    fig.suptitle(name)

#-------------------------------------------------------------------------------------------------------------------------
# Main program
#-------------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    # Load corpus
    corpusPk = "crossling.pk"
    print("Loading corpus AM spectrums...", end='', flush=True)
    with open(corpusPk, "rb") as f:
        corpus = pickle.load(f)
    print("ok")

    # only keep the first set
    corpus = {k:v for (k,v) in corpus.items() if k not in ["Marathi", "Turkish", "Zulu", "Basque"] }

    # Plot histograms

    plot_peaks_per_language(corpus,
                            "fit5_scipy_height_w4_p4_l20",
                            find_peaks_scipy,
                            {
                                "wlen": 20,
                                "sortBy": "height"
                            },
                            baseline_remove_polyfit,
                            {
                                "polyfitDegree": 5
                            })


    plot_peaks_per_language(corpus,
                            "fit5_scipy_width_w4_p4_l20",
                            find_peaks_scipy,
                            {
                                "wlen": 20,
                                "sortBy": "width"
                            },
                            baseline_remove_polyfit,
                            {
                                "polyfitDegree": 5
                            })

    plot_peaks_per_language(corpus,
                            "fit5_scipy_prom_w4_p4_l20",
                            find_peaks_scipy,
                            {
                                "wlen": 20,
                                "sortBy": "prominence"
                            },
                            baseline_remove_polyfit,
                            {
                                "polyfitDegree": 5
                            })


    plot_peaks_per_language(corpus,
                            "cwt_w_1-100",
                            find_peaks_cwt,
                            {
                                "cwt_widths": range(1, 100)
                            })


    # plot_peaks_per_language(corpus,
    #                         "mmin_scipy_w4_p4_l20",
    #                         find_peaks_scipy,
    #                         {
    #                             "width": 4,
    #                             "prominence": 4,
    #                             "wlen": 20
    #                         },
    #                         baseline_remove_monotone_minimum)

    # plot_peaks_per_language(corpus,
    #                         "smooth_scipy_w4_p4_l20",
    #                         find_peaks_scipy,
    #                         {
    #                             "width": 4,
    #                             "prominence": 4,
    #                             "wlen": 20
    #                         },
    #                         baseline_remove_smoothed,
    #                         {
    #                             "wlen": 20
    #                         })

    # plot_peaks_per_language(corpus,
    #                         "slmin_scipy_w4_p4_l20",
    #                         find_peaks_scipy,
    #                         {
    #                             "width": 4,
    #                             "prominence": 4,
    #                             "wlen": 20
    #                         },
    #                         baseline_remove_smoothed_local_minima,
    #                         {
    #                             "wlen": 20
    #                         })

    plt.show()
