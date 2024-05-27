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
# Baseline removal methods
#-------------------------------------------------------------------------------------------------------------------------

def baseline_remove_polyfit(s, options):
    polyfitDegree = options["polyfitDegree"]

    p = polynomial.Polynomial.fit(range(len(s)), s, 5)
    polyFit = p(range(len(s)))
    flat = s - polyFit
    return flat

def monotone_minimum(x):
    r = np.empty(x.shape)
    i = 0
    while i < len(x):
        A = x[i]
        r[i] = A
        if x[i+1] - x[i] < 0:
            while i < len(x)-1 and x[i+1]-x[i] < 0:
                r[i] = x[i]
                i = i+1
        else:
            while i < len(x) and x[i] >= A:
                r[i] = A
                i = i+1
    return(r)

def smooth_data(d):
    #TODO: better smoothing function
    W = 10
    padded = np.pad(d, 10, mode='edge')
    smoothed = np.convolve(np.ones(W)/W, padded, mode='valid')[5:-6]
    return smoothed

def smoothed_local_minima(x, w):
    r = scipy.ndimage.minimum_filter1d(x, w, axis=0)
    return(smooth_data(r))

#-------------------------------------------------------------------------------------------------------------------------
# Peak selection methods
#-------------------------------------------------------------------------------------------------------------------------

def find_peaks_scipy(s, options):
    width = options["width"]
    prominence = options["prominence"]
    wlen = options["wlen"]

    locs, prop = scipy.signal.find_peaks(s, height=0, width=width, prominence=prominence, wlen=wlen)

    peaks = prop['peak_heights']
    prominences = prop['prominences']
    sortIdx = np.flip(np.argsort(peaks))

    peaks = peaks[sortIdx][0:3]
    locs = locs[sortIdx][0:3]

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


#-------------------------------------------------------------------------------------------------------------------------
# Functions for plotting peaks and peak histograms
#-------------------------------------------------------------------------------------------------------------------------

def plot_peaks(axs,
               f_spectrums,
               AMspecs,
               find_peaks,
               find_options,
               baseline_remove = None,
               baseline_options = None):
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

        # baseline removal
        s = logAMspec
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
                            baseline_options = None):
    """
        Plot peaks and peak histogram for each language, using find_peaks method with options.
    """

    print(f"Computing peaks with method {name}...", end='', flush=True)

    fig, axs = plt.subplots(len(corpus.keys()), 2, figsize=(5, 10), layout="constrained")

    for langIndex, (lang, specList) in enumerate(corpus.items()):
        names, f_spectrums, AMspecs = zip(*specList)

        plot_peaks(axs[langIndex], f_spectrums, AMspecs, find_peaks, find_options, baseline_remove, baseline_options)

        axs[langIndex][0].set_title(lang)
        axs[langIndex][0].set_xscale('log')
        axs[langIndex][1].set_xscale('log')

    print("done")

    fig.suptitle(name)
    plt.show()

#-------------------------------------------------------------------------------------------------------------------------
# Main program
#-------------------------------------------------------------------------------------------------------------------------

# Load corpus
corpusPk = "crossling.pk"
print("Loading corpus AM spectrums...", end='', flush=True)
with open(corpusPk, "rb") as f:
    corpus = pickle.load(f)
print("ok")


# Plot histograms

plot_peaks_per_language(corpus,
                        "fit5_scipy_w4_p4_l20",
                        find_peaks_scipy,
                        {
                            "width": 4,
                            "prominence": 4,
                            "wlen": 20
                        },
                        baseline_remove_polyfit,
                        {
                            "polyfitDegree": 5
                        })
