import os
import glob
import argparse

import math
from pyTMST import AMa_spectrum, f0M_spectrum
import librosa
import numpy as np
from numpy import polynomial as polynomial
import scipy
from matplotlib import pyplot as plt
import pickle
import json

#-------------------------------------------------------------------------------------------------------------------------
# Smoothing methods
#-------------------------------------------------------------------------------------------------------------------------

def avg_AMa_from_signal(sig, sr):
    rms = np.sqrt(np.mean(sig*sig))
    sig /= rms

    AMspec, fc, f_spectrum, step = AMa_spectrum(sig, sr)
    avgAMa = np.mean(AMspec, 1)

    cutoff = np.nonzero(f_spectrum > 100)[0][0]
    f_spectrum = f_spectrum[:cutoff]
    avgAMa = avgAMa[:cutoff]

    return (avgAMa, f_spectrum)

def avg_AMa(path, maxLen = 30):
    sig, sr = librosa.load(path, sr=None)

    maxSamples = sr * maxLen
    sig = sig[:min(len(sig), maxSamples)]

    return avg_AMa_from_signal(sig, sr)

def plot_corpus_internal(corpus):

    for lang, specList in corpus.items():
        names, f_spectrums, AMspecs = zip(*specList)
        f_spectra = f_spectrums[0]
        avgAMspec = np.mean(AMspecs, axis=0)
        plt.plot(f_spectra, 20*np.log10(avgAMspec), label=lang)

    plt.xscale('log')
    plt.legend()
    plt.show()

def process_single(recording):
    print(f"processing recording '{recording}'...", end='', flush=True)

    avgAMa, f_spectra = avg_AMa(recording)
    print("done")

    return f_spectra, avgAMa

def process_corpus(corpusDir, sliceDuration = -1, exclude_langs = []):

    result = dict()

    count = len(glob.glob("**/*.wav", root_dir=corpusDir, recursive=True))
    index = 1

    for lang in [x for x in os.listdir(corpusDir) if x.startswith(".") == False and x not in exclude_langs]:
        print(f"processing lang {lang}:")

        path = corpusDir + '/' + lang
        files = glob.glob("*.wav", root_dir=path)

        specList = []

        for recording in files:

            sig, sr = librosa.load(path + '/' + recording, sr=None)

            sliceLen = min(len(sig), sr * sliceDuration) if sliceDuration > 0 else len(sig)
            numSlices = int(math.ceil(len(sig) / sliceLen))

            for i in range(numSlices):
                print(f"[{index}/{count}] processing recording '{recording} (slice {i+1}/{numSlices})'...", end='', flush=True)

                sigSlice = sig[i * sliceLen : min(len(sig), (i+1)*sliceLen)]
                ### ADDED BY LEO
                if sliceDuration > 0:
                    # print(len(sr * sliceDuration))
                    # print(len(sigSlice))
                    np.multiply(sigSlice,scipy.signal.windows.hann(len(sigSlice)))
                ### END: ADDED BY LEO
                avgAMa, f_spectra = avg_AMa_from_signal(sigSlice, sr)

                name = f"{recording}_{i}" if sliceDuration > 0 else recording
                specList.append({"name": name, "f_spectrum": f_spectra, "AMa": avgAMa})
                print("done")

            index += 1

        result[lang] = specList

    return result
    # if args.plot:
    #     plot_corpus_internal(result)

    # if args.out:
    #     with open(args.out, 'wb') as f:
    #         pickle.dump(result, f)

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

import pywt

def find_peaks_cwt(s, options):
    wmin = options["wmin"]
    wmax = options["wmax"]

    # compute scales from min and max width
    # s0 = smin
    # nmax = np.log2(smax/smin)
    # steps = np.floor(nmax/dj)
    # scales = s0*(2**(np.arange(steps)*dj))

    # a scale of 1 corresponds to a peak width of 2 (mexhat has zero crossings at -1 and 1)

    widths = np.arange(wmin, wmax)
    scales = widths/2

    # pad signal to avoid edge effects and compute CWT
    padWidth = 16 * np.ceil(np.max(scales)).astype('int')
    paddedSig = pywt.pad(s, padWidth, 'constant')

    #paddedCWTData, _ = pywt.cwt(paddedSig, scales, 'mexh')

    paddedCWTData = _cwt(paddedSig, _ricker, widths)

    cwtData = paddedCWTData[:, padWidth:-padWidth]

    # extract ridge lines
    max_distances = widths / 4
    gap_thresh = np.ceil(widths[0])
    ridge_lines = _identify_ridge_lines(cwtData, max_distances, gap_thresh)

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

    if "peak_estimate" not in options or options["peak_estimate"] == "fine":
        locs = np.array([x[1][0] for x in ridge_lines])
        peak_scale_indices = np.array([x[0][0] for x in ridge_lines])

    elif options["peak_estimate"] == "centroid":
        locs = []
        peak_scale_indices = []

        for r in ridge_lines:
            ridge_values = [cwtData[r[0][i]][r[1][i]] for i in range(len(r[0]))]

            maxIndex = np.argmax(ridge_values)

            locs.append(r[1][maxIndex])
            peak_scale_indices.append(r[0][maxIndex])

        locs = np.array(locs)
        peak_scale_indices = np.array(peak_scale_indices)
    else:
        raise Exception("error: in find_peaks_cwt \"peak_estimate\" option must be \"fine\", \"centroid\", or None.")

    sortIdx = np.flip(np.argsort(ridge_len))

    locs = locs[sortIdx][0:3]
    peak_scale_indices = peak_scale_indices[sortIdx][0:3]
    peaks = s[locs][0:3]



    #NOTE: plot cwt coeffs and ridge lines
    if "show_ridge_lines" in options:
        peak_colors=['red', 'green', 'blue']

        fig, ax = plt.subplots(1, 1)
        ax.imshow(cwtData)

        selected_ridge_lines = [
            ridge_lines[sortIdx[0]],
            ridge_lines[sortIdx[1]],
            ridge_lines[sortIdx[2]],
        ]

        ax.plot(selected_ridge_lines[0][1], selected_ridge_lines[0][0], color=peak_colors[0])
        ax.plot(selected_ridge_lines[1][1], selected_ridge_lines[1][0], color=peak_colors[1])
        ax.plot(selected_ridge_lines[2][1], selected_ridge_lines[2][0], color=peak_colors[2])

#        for r in ridge_lines:
#            ax.plot(r[1], r[0])

        ax.scatter(locs, peak_scale_indices, marker=7, c=peak_colors)


    return locs, peaks, peak_scale_indices, scales, cwtData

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
        locs, peaks, *rest = find_peaks(s, find_options)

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

def compute_peaks(corpus):

    for method in enumerate(methods):

        name = method[0]
        args = method[1:]

        for langItem in corpus.items():
            lang, specList = langItem

            for recItem in specList:
                name, f_spectrum, AMspec = recItem

                cutoff = np.nonzero(f_spectrum > 100)[0][0]

                f_spectrum = f_spectrum[:cutoff]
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
                locs, peaks, *rest = find_peaks(s, find_options)

                recItem.extend(locs, peaks, *rest)

    return corpus

def plot_peaks_histogram(ax,
                         f_spectrums,
                         AMspecs,
                         find_peaks,
                         find_options,
                         baseline_remove = None,
                         baseline_options = None,
                         smooth = None,
                         smooth_options = None):
    """
        Plot peak histogram for a set of spectrums (e.g. all spectrum for a given language),
        using find_peaks method with options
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
        locs, peaks, *rest = find_peaks(s, find_options)

        AMlocs.extend(f_spectra[locs])

    ax.hist(AMlocs, bins=f_spectra)


def reconstruct_from_cwt(cwtData, scales):

    r = np.sum(cwtData/np.reshape(scales, (len(scales), 1))**1.5, axis = 0)

    # compute fft of wavelet
    psi, x = pywt.ContinuousWavelet('mexh').wavefun(10)
    sr = 1/np.abs(x[1]-x[0])
    psiw = scipy.fft.fft(psi)

    # only keep stricly positive freqs
    psiw = psiw[0:int(len(psiw)/2)]
    w = 2*np.pi*np.arange(len(psiw))/(2*len(psiw))*sr
    psiw = psiw[1:]
    w = w[1:]

    # rough rectangle integration to compute admissibility constant C_psi
    Cw = -np.sum(np.conjugate(psiw)/w) * (w[1]-w[0])
    Cw = Cw.real if abs(Cw.imag) < 1e-10 else Cw

    # scale r by C_psi
    r = r * 2 / Cw

    return r


def plot_peaks_on_spectra(ax,
                          specFreqs,
                          AMspecs,
                          find_peaks,
                          find_options,
                          baseline_remove = None,
                          baseline_options = None,
                          smooth = None,
                          smooth_options = None):

    for freqs, AMspec in zip(specFreqs, AMspecs):

        cutoff = np.nonzero(freqs > 100)[0][0]

        freqs = freqs[:cutoff]
        AMspec = AMspec[:cutoff]
        logAMspec = 10*np.log10(AMspec)
        s = logAMspec

        # smooth
        if smooth != None:
            s = smooth(s, smooth_options)

        # baseline removal
        if baseline_remove != None:
            s = baseline_remove(s, baseline_options)
            ax.plot(freqs, s)

        # peak selection
        if find_peaks == find_peaks_cwt:
            find_options["show_ridge_lines"] = True

        locs, peaks, *rest = find_peaks(s, find_options)

        peak_colors=['red', 'green', 'blue']

        if len(rest):
            peak_scale_indices, scales, cwtData = rest

            #TEST reconstruction
            #r = reconstruct_from_cwt(cwtData, scales)
            #ax.plot(freqs, r)

            # NOTE reconstruct with only coeffs corresponding to peak widths
            for i, scaleIndex in enumerate(peak_scale_indices):
                print(f"scaleIndex: {scaleIndex} ({peak_colors[i]})")

                peakCoeffs = cwtData[scaleIndex:]
                peakScales = scales[scaleIndex:]

                print("peak coeffs:")
                print(peakCoeffs)
                print("peak scales:")
                print(peakScales)


                r = reconstruct_from_cwt(peakCoeffs, peakScales)
                print(r)

                #ax.plot(freqs, r, color = peak_colors[i])

                ax.plot(freqs, cwtData[scaleIndex]/scales[scaleIndex]**0.5, color=peak_colors[i])

        ax.plot(freqs, logAMspec)
        ax.scatter(freqs[locs], peaks - s[locs] + logAMspec[locs], marker=7, c=peak_colors, zorder=len(AMspecs))

    ax.set_xscale('log')

#-------------------------------------------------------------------------------------------------------------------------
# Main program
#-------------------------------------------------------------------------------------------------------------------------

# Methods / parameters under test

methods_scipy = [
    [
        "fit5_scipy_height_w4_p4_l20",
        find_peaks_scipy,
        {
            "wlen": 20,
            "sortBy": "height"
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],

    #NOTE: different smoothing functions
    [
        "mmin_scipy_w4_p4_l20",
        find_peaks_scipy,
        {
            "width": 4,
            "prominence": 4,
            "wlen": 20
        },
        baseline_remove_monotone_minimum
    ],
    [
        "smooth_scipy_w4_p4_l20",
        find_peaks_scipy,
        {
            "width": 4,
            "prominence": 4,
            "wlen": 20
        },
        baseline_remove_smoothed,
        {
            "wlen": 20
        }
    ],
    [
        "slmin_scipy_w4_p4_l20",
        find_peaks_scipy,
        {
            "width": 4,
            "prominence": 4,
            "wlen": 20
        },
        baseline_remove_smoothed_local_minima,
        {
            "wlen": 20
        }
    ],
    [
        "fit5_scipy_width_w4_p4_l20",
        find_peaks_scipy,
        {
            "wlen": 20,
            "sortBy": "width"
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
]

methods_exp = [
    # NOTE: these don't work very well at all...
    [
        "fit5_entropy_w10",
        find_peaks_entropy,
        {
            "wlen": 10
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
    [
        "fit5_std_w20",
        find_peaks_stddev,
        {
            "wlen": 20
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
    [
        "fit5_ivw_w21",
        find_peaks_iwv,
        {
            "wlen": 21
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ]
]

methods_palishkar = [
    # Palishkar, 2009
    [
        "fit5_scipy_prom_w4_p4_l20",
        find_peaks_scipy,
        {
            "wlen": 20,
            "sortBy": "prominence"
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
    [
        "fit5_masdlr_w10",
        find_peaks_masdlr,
        {
            "wlen": 10
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
    [
        "fit5_asd_w10",
        find_peaks_asd,
        {
            "wlen": 10
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
    [
        "fit5_sda_w10",
        find_peaks_asd,
        {
            "wlen": 10
        },
        baseline_remove_polyfit,
        {
            "polyfitDegree": 5
        }
    ],
]

methods = [
    [
        "cwt_s0.1-20_dj0.1",
        find_peaks_cwt,
        {
            "wmin": 1,
            "wmax": 20,
        }
    ],
    [
        "cwt_s0.1-20_dj0.1_centroid",
        find_peaks_cwt,
        {
            "wmin": 1,
            "wmax": 20,
            "peak_estimate": "centroid",
        }
    ],

]

def plot_single_spectrum_peaks_for_all_methods(title, specFreqs, AMspec):
    """
        Plot the peaks selected by each method on a single spectrum
    """

    fig, axs = plt.subplots(len(methods), 1, figsize=(10, 10), layout="constrained")
    for line, method in enumerate(methods):
        name = method[0]
        args = method[1:]

        print(f"computing peaks with method {name}...", end="", flush=True)
        plot_peaks_on_spectra(axs[line], [specFreqs], [AMspec], *args)
        axs[line].set_title(name)

        print("done")

    fig.suptitle(title);
    plt.show()

def plot_sanity_check_modnoise():
    sr = 8000
    n = 4*sr
    t = np.arange(n)/sr
    noise = np.random.random(size=(n))*2 - 1
    mod0 = np.sin(2*3.14159*1*t)
    mod1 = np.sin(2*3.14159*4*t)
    mod2 = np.sin(2*3.14159*10*t)

    modf = 0.2
    sig = noise * (1+modf*mod0) * (1+modf*mod1) * (1+modf*mod2)

    AMspec, freqs = avg_AMa_from_signal(sig, sr)

    plt.plot(t, noise)
    plt.plot(t, sig)
    plot_single_spectrum_peaks_for_all_methods("Modulated Noise", freqs, AMspec)

    plt.show();

def compute_peaks_from_AMa(f_spectrum,
                           AMspec,
                           find_peaks,
                           find_options,
                           baseline_remove = None,
                           baseline_options = None,
                           smooth = None,
                           smooth_options = None):
    logAMspec = 10*np.log10(AMspec)
    s = logAMspec

    # smooth
    if smooth != None:
        s = smooth(s, smooth_options)

    # baseline removal
    if baseline_remove != None:
        s = baseline_remove(s, baseline_options)

    # peak selection
    locs, peaks, *rest = find_peaks(s, find_options)

    peak_data = {"locs": locs, "peaks": peaks}

    if len(rest):
        peak_scale_indices, scales, cwtData = rest
        peak_data.update({"cwt_scales": scales, "cwtData": cwtData, "cwt_peak_indices": peak_scale_indices})

    return peak_data

def compute_peaks(corpus):

    for method in methods:
        method_name = method[0]
        args = method[1:]

        print(f"Computing peaks with method {method_name}...", end='', flush=True)

        for specList in corpus.values():
            for rec in specList:

                f_spectrum = rec["f_spectrum"]
                AMspec = rec["AMa"]

                peak_data = compute_peaks_from_AMa(f_spectrum, AMspec, *args)

                rec.update({method_name: peak_data})

        print("done")

    return corpus

def plot_method_lang_histograms(corpus):

    # plot histograms
    fig, axs = plt.subplots(len(corpus.keys()), len(methods), figsize=(3 * len(methods), 10), layout="constrained", squeeze=False)

    for col, method in enumerate(methods):

        method_name = method[0]
        args = method[1:]

        print(f"Computing peaks with method {method_name}...", end='', flush=True)

        for line, (lang, specList) in enumerate(corpus.items()):

            f_spectrum = []
            AMlocs = []
            for rec in specList:
                f_spectrum = rec["f_spectrum"]
                locs = rec[method_name]["locs"]

                AMlocs.extend(f_spectrum[locs])

            ax = axs[line][col]
            ax.hist(AMlocs, bins=f_spectrum)
            ax.set_xscale('log')

        print("done")

    for col, method in enumerate(methods):
        axs[0][col].set_title(method[0])

    for line, lang in enumerate(corpus.keys()):
        axs[line][0].set_ylabel(lang)

    plt.show()


class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--out")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--cache-spectra")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--slice", default=-1, type=int)
    parser.add_argument("input")

    args = parser.parse_args()

    if args.single:
        ext = os.path.splitext(args.input)[1]

        if ext == ".wav":
            name = os.path.basename(args.input)
            freqs, AMspec = process_single(args.input)

            if args.out:

                print(f"Caching results to {args.out} ...", end='', flush=True)
                with open(args.out, 'wb') as f:
                    pickle.dump((name, freqs, AMspec), f)
                print("ok")
            else:
                print("note: you can pass --out argument to store pre-processed recording to a file.")
        else:
            print("Loading AM spectrum...", end='', flush=True)
            with open(args.input, "rb") as f:
                name, freqs, AMspec = pickle.load(f)
            print("ok")

        plot_single_spectrum_peaks_for_all_methods(name, freqs, AMspec)

    else:
        if os.path.isdir(args.input):
            print("Preprocessing corpus...")
            corpus = process_corpus(args.input, args.slice, exclude_langs = ["Marathi", "Turkish", "Zulu", "Basque"])
            print("ok")

            if args.cache_spectra:
                print(f"Caching spectra to {args.cache_spectra} ...", end='', flush=True)

                with open(args.cache_spectra, 'wb') as f:
                    pickle.dump(corpus, f)
                print("ok")
            else:
                print("note: you can pass --out argument to store pre-processed corpus to a file.")

        elif os.path.exists(args.input):
            print("Loading corpus AM spectra...", end='', flush=True)
            with open(args.input, "rb") as f:
                corpus = pickle.load(f)
            print("ok")
        else:
            print(f"Error: couldn't find corpus {args.input}")
            exit(-1)

        corpus = compute_peaks(corpus)

        if args.out:
            print(f"Writing results to {args.out} ...", end='', flush=True)

            if args.json:
                with open(args.out, 'w') as f:
                    json.dump(corpus, f, cls=NumpyEncoder)
            else:
                with open(args.out, 'wb') as f:
                   pickle.dump(corpus, f)

            print("ok")

        plot_method_lang_histograms(corpus)
