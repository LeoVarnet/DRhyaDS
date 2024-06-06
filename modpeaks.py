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
    """
        Select peaks based on height, width, or prominence, as computed by scipy.signal.find_peaks
    """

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

#-----------------------------------------
# Continuous Wavelet Transform method
#-----------------------------------------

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

#-----------------------------------------
# Methods proposed by Palshikar, 2009

def find_peaks_asd(s, options):
    """
        Select peaks based on the average of the signed distance to peak in a given window
        (Palshikar, 2009)
    """
    wlen = options["wlen"]

    locs, _ = scipy.signal.find_peaks(s)

    asd = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))
        w = s[start:end]
        p = s[loc]
        asd[i] = np.mean(p - w)

    sortIdx = np.flip(np.argsort(asd))

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

    return locs, peaks

def find_peaks_masdlr(s, options):
    """
        Select peaks based on the average of the max signed distances to peak on its left and right
        (Palshikar, 2009)
    """
    wlen = options["wlen"]

    locs, _ = scipy.signal.find_peaks(s)

    masd = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))
        left = s[start:loc]
        right = s[loc+1:end]
        p = s[loc]
        masd[i] = 0.5*(np.max(p - left) + np.max(p - right))

    sortIdx = np.flip(np.argsort(masd))

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

    return locs, peaks


def find_peaks_asd(s, options):
    """
        Select peaks based on the average of the signed distance to peak in a given window
        (Palshikar, 2009)
    """
    wlen = options["wlen"]

    locs, _ = scipy.signal.find_peaks(s)

    asd = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))
        w = s[start:end]
        p = s[loc]
        asd[i] = np.mean(p - w)

    sortIdx = np.flip(np.argsort(asd))

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

    return locs, peaks


def find_peaks_sda(s, options):
    """
        Select peaks based on the signed distance from average of neighbors
        (Palshikar, 2009)
    """
    wlen = options["wlen"]

    locs, _ = scipy.signal.find_peaks(s)

    sda = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))
        w = s[start:end]
        p = s[loc]
        sda[i] = p - np.mean(w)

    sortIdx = np.flip(np.argsort(sda))

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

    return locs, peaks



def find_peaks_entropy(s, options):
    """
        Select peaks based on the difference between the entropy computed with and without the central peak
        (Palshikar, 2009)
    """
    wlen = options["wlen"]

    locs, _ = scipy.signal.find_peaks(s)

    # filter out locs for which we don't have enough neighbours
    locs = np.array([l for l in locs if l > int(wlen/2) and l < len(s)-int(wlen/2)])

    entropyDiff = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))

        w0 = s[start:end]
        w1 = np.concatenate((s[start:loc], s[loc+1:end]))
        peak = s[loc]

        kernel0 = scipy.stats.gaussian_kde(w0)
        kernel1 = scipy.stats.gaussian_kde(w1)
        e0 = scipy.stats.entropy(kernel0(w0))
        e1 = scipy.stats.entropy(kernel1(w1))

        entropyDiff[i] = e0 - e1

    sortIdx = np.flip(np.argsort(entropyDiff))

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

    return locs, peaks

# end Palishkar methods
#--------------------------------

def find_peaks_stddev(s, options):
    """
        Select peaks based on peak's number of standard deviations from the mean
    """
    wlen = options["wlen"]

    locs, _ = scipy.signal.find_peaks(s)

    # filter out locs for which we don't have enough neighbours
    locs = np.array([l for l in locs if l > int(wlen/2) and l < len(s)-int(wlen/2)])

    ndev = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))
        w = s[start:end]
        p = s[loc]
        mean = np.mean(w)
        std = np.std(w)
        ndev[i] = (p - mean)/std

    sortIdx = np.flip(np.argsort(ndev))

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

    return locs, peaks


def find_peaks_iwv(s, options):
    """
        Select peaks based on intensity weighted variance
        (Jarman et al., 2003)
    """
    wlen = options["wlen"]

    if wlen % 2 == 0:
        wlen += 1

    locs, _ = scipy.signal.find_peaks(s)

    # filter out locs for which we don't have enough neighbours
    locs = np.array([l for l in locs if l > int(wlen/2) and l < len(s)-int(wlen/2)])

    ivw = np.empty((len(locs)))

    for i, loc in enumerate(locs):
        start = max(0, loc - int(wlen/2))
        end = min(loc + int(wlen/2) + 1, len(s))
        w = s[start:end]
        p = s[loc]
        m = int(wlen/2)

        ivw[i] = np.sum(w * np.square(np.arange(wlen) - m))/np.sum(w)

    sortIdx = np.argsort(ivw)

    locs = locs[sortIdx][0:3]
    peaks = s[locs]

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


    # plot_peaks_per_language(corpus,
    #                         "fit5_scipy_width_w4_p4_l20",
    #                         find_peaks_scipy,
    #                         {
    #                             "wlen": 20,
    #                             "sortBy": "width"
    #                         },
    #                         baseline_remove_polyfit,
    #                         {
    #                             "polyfitDegree": 5
    #                         })

    # plot_peaks_per_language(corpus,
    #                         "fit5_scipy_prom_w4_p4_l20",
    #                         find_peaks_scipy,
    #                         {
    #                             "wlen": 20,
    #                             "sortBy": "prominence"
    #                         },
    #                         baseline_remove_polyfit,
    #                         {
    #                             "polyfitDegree": 5
    #                         })


    # plot_peaks_per_language(corpus,
    #                         "cwt_w_1-100",
    #                         find_peaks_cwt,
    #                         {
    #                             "cwt_widths": range(1, 100)
    #                         })

    # plot_peaks_per_language(corpus,
    #                         "fit5_masdlr_w10",
    #                         find_peaks_masdlr,
    #                         {
    #                             "wlen": 10
    #                         },
    #                         baseline_remove_polyfit,
    #                         {
    #                             "polyfitDegree": 5
    #                         })

    # plot_peaks_per_language(corpus,
    #                         "fit5_asd_w10",
    #                         find_peaks_asd,
    #                         {
    #                             "wlen": 10
    #                         },
    #                         baseline_remove_polyfit,
    #                         {
    #                             "polyfitDegree": 5
    #                         })

    plot_peaks_per_language(corpus,
                            "fit5_sda_w10",
                            find_peaks_asd,
                            {
                                "wlen": 10
                            },
                            baseline_remove_polyfit,
                            {
                                "polyfitDegree": 5
                            })

    # plot_peaks_per_language(corpus,
    #                         "fit5_entropy_w10",
    #                         find_peaks_entropy,
    #                         {
    #                             "wlen": 10
    #                         },
    #                         baseline_remove_polyfit,
    #                         {
    #                             "polyfitDegree": 5
    #                         })

    # plot_peaks_per_language(corpus,
    #                         "fit5_std_w20",
    #                         find_peaks_stddev,
    #                         {
    #                             "wlen": 20
    #                         },
    #                         baseline_remove_polyfit,
    #                         {
    #                             "polyfitDegree": 5
    #                         })

    plot_peaks_per_language(corpus,
                            "fit5_ivw_w21",
                            find_peaks_iwv,
                            {
                                "wlen": 21
                            },
                            baseline_remove_polyfit,
                            {
                                "polyfitDegree": 5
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
