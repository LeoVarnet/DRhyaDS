import os
import glob
import argparse
import math
from pyTMST import AMa_spectrum, f0M_spectrum
import librosa
import numpy as np
from numpy import polynomial as polynomial
import scipy
from scipy.signal._peak_finding import _identify_ridge_lines
from scipy.signal._wavelets import _cwt, _ricker
import pywt
from matplotlib import pyplot as plt
import json
import time
import concurrent
#--------------------------------------------------------------------
# pyTMST helpers
#--------------------------------------------------------------------

def avg_AMa_from_signal(sig, sr):
    AMspec, fc, freqs, step = AMa_spectrum(sig, sr)
    avgAMa = np.mean(AMspec, 1)

    # We're only interested in the lower part of the spectrum, so trim all freq bins > 100Hz
    nonzero = np.nonzero(freqs > 100)
    if len(nonzero[0]) != 0:
        cutoff = np.nonzero(freqs > 100)[0][0]
        freqs = freqs[:cutoff]
        avgAMa = avgAMa[:cutoff]

    return (avgAMa, freqs)

def f0M_from_signal(sig, sr):

    try:
        f0Mspec, freqs, _ = f0M_spectrum(sig, sr)

        # We're only interested in the lower part of the spectrum, so trim all freq bins > 100Hz
        nonzero = np.nonzero(freqs > 100)
        if len(nonzero[0]) != 0:
            cutoff = np.nonzero(freqs > 100)[0][0]
            freqs = freqs[:cutoff]
            f0Mspec = f0Mspec[:cutoff]

    except IndexError:
        f0Mspec = []
        freqs = []

    return (f0Mspec, freqs)

#--------------------------------------------------------------------
# Compute AMa and f0M spectra for a corpus
#--------------------------------------------------------------------

def compute_spectra_from_slice(path, recording, sliceIndex, offset, duration):

    name = f"{recording}_{sliceIndex}" if duration > 0 else recording

    sig, sr = librosa.load(path + '/' + recording,
                           sr=None,
                           offset = offset,
                           duration = duration if duration > 0 else None)

    # windowing
    if duration > 0:
        sig = np.multiply(sig,scipy.signal.windows.hann(len(sig)))

    # compute spectra.
    rms = np.sqrt(np.mean(sig*sig))
    if rms == 0:
        # ignore zero slices
        return name, None, None
    else:
        sig /= rms

        avgAMa, freqs = avg_AMa_from_signal(sig, sr)
        f0M, _ = f0M_from_signal(sig, sr)

        # append item to result
        spectra = dict()
        if len(avgAMa):
            spectra['AMa'] = {
                "spectrum": avgAMa
            }
        if len(f0M):
            spectra['f0M'] = {
                "spectrum": f0M
            }

        entry = {
            name : spectra
        }

        return name, entry, freqs

def seconds_to_dhms(seconds):
    seconds = int(seconds)
    minutes = int(seconds / 60)
    seconds -= minutes * 60
    hours = int(minutes / 60)
    minutes -= hours * 60
    days = int(hours / 24)
    hours -= days * 24

    return days, hours, minutes, seconds


def compute_spectra(corpusDir, sliceDuration = None, exclude_langs = []):

    result = dict()
    freqs = []

    count = len(glob.glob("**/*.wav", root_dir=corpusDir, recursive=True))
    index = 1

    for lang in [x for x in os.listdir(corpusDir) if x.startswith(".") == False and x not in exclude_langs]:
        print(f"Processing lang {lang}...", end = '', flush=True)

        path = corpusDir + '/' + lang
        files = glob.glob("*.wav", root_dir=path)

        # make slices and submit them for processing
        sliceCount = 0
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)
        futures = []

        for recording in files:
            duration = librosa.get_duration(path = path + '/' + recording)

            numSlices = int(math.ceil(duration / sliceDuration)) if sliceDuration != None else 1
            sliceCount += numSlices

            for i in range(numSlices):
                offset = i*sliceDuration if sliceDuration != None else 0
                f = executor.submit(compute_spectra_from_slice, path, recording, i, offset, sliceDuration)
                futures.append(f)

            index += 1

        print(f"submitted {sliceCount} slices");

        # collect results in specDict
        resultIt = concurrent.futures.as_completed(futures)
        specDict = dict()

        startTime = time.time()

        for index, f in enumerate(resultIt):
            name, entry, freqs = f.result()

            if entry != None:
                specDict.update(entry)
                globalFreqs = freqs #NOTE(martin): freqs is always the same if defined
            else:
                print(f"Warning: {name} ignored because it only has null samples")

            estSpeed = (index+1)/(time.time() - startTime)
            days, hours, minutes, seconds = seconds_to_dhms((sliceCount - index - 1) / estSpeed)

            print(f"[{index+1}/{sliceCount}] processed '{name}' (ETC={days}d{hours}h{minutes}m{seconds}s)")

        result[lang] = specDict

    result = {
        "freqs": globalFreqs,
        "langs": result,
    }

    return result


def compute_spectra_for_single_file(path, sliceDuration = None, exclude_langs = []):

    result = dict()
    freqs = []

    fileName = os.path.basename(path)
    path = os.path.dirname(path)

    print(f"Processing {fileName}...", end = '', flush=True)

    # make slices and submit them for processing
    sliceCount = 0
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    futures = []

    duration = librosa.get_duration(path = path + '/' + fileName)

    numSlices = int(math.ceil(duration / sliceDuration)) if sliceDuration != None else 1
    sliceCount += numSlices

    for i in range(numSlices):
        offset = i*sliceDuration if sliceDuration != None else 0
        f = executor.submit(compute_spectra_from_slice, path, fileName, i, offset, sliceDuration)
        futures.append(f)

    print(f"submitted {sliceCount} slices");

    # collect results in specDict
    resultIt = concurrent.futures.as_completed(futures)
    specDict = dict()

    startTime = time.time()

    for index, f in enumerate(resultIt):
        name, entry, freqs = f.result()

        if entry != None:
            specDict.update(entry)
            globalFreqs = freqs #NOTE(martin): freqs is always the same if defined
        else:
            print(f"Warning: {name} ignored because it only has null samples")

        estSpeed = (index+1)/(time.time() - startTime)
        days, hours, minutes, seconds = seconds_to_dhms((sliceCount - index - 1) / estSpeed)

        print(f"[{index+1}/{sliceCount}] processed '{name}' (ETC={days}d{hours}h{minutes}m{seconds}s)")

    result['n/a'] = specDict

    result = {
        "freqs": globalFreqs,
        "langs": result,
    }

    return result



#-------------------------------------------------------------------------------------------------------------------------
# Smoothing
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

#----------------------------------------------------------------------------------------------------
# Peak selection methods
#----------------------------------------------------------------------------------------------------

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


# Continuous Wavelet Transform Peak selection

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

#----------------------------------------------------------------------------------------------------
# Find peaks in corpus' spectra using a set of methods
#----------------------------------------------------------------------------------------------------

def find_peaks_for_spectrum(freqs,
                            spectrum,
                            find_peaks,
                            find_options,
                            baseline_remove = None,
                            baseline_options = None,
                            smooth = None,
                            smooth_options = None):

    raw = 10*np.log10(spectrum)
    s = raw

    # smooth
    if smooth != None:
        s = smooth(s, smooth_options)

    # baseline removal
    if baseline_remove != None:
        s = baseline_remove(s, baseline_options)

    # peak selection
    locs, peaks, *rest = find_peaks(s, find_options)

    # re-adjust peaks on raw signal
    peaks = peaks - s[locs] + raw[locs]

    peak_data = {"locs": locs, "peaks": peaks}

    # if len(rest):
    #     peak_scale_indices, scales, cwtData = rest
    #     peak_data.update({"cwt_scales": scales, "cwtData": cwtData, "cwt_peak_indices": peak_scale_indices})

    return peak_data

def find_peaks_from_corpus(corpus, methods):

    freqs = corpus["freqs"]
    langs = corpus["langs"]

    for lang in langs.values():
        for rec in lang.values():
            # compute AMa peaks
            if 'AMa' in rec:
                AMa = rec['AMa']
                AMaPeaks = dict()

                for method in methods:
                    method_name = method[0]
                    args = method[1:]

                    peak_data = find_peaks_for_spectrum(freqs, AMa['spectrum'], *args)
                    AMaPeaks.update({method_name: peak_data})

                AMa['peaks'] = AMaPeaks

            # compute f0M peaks
            if 'f0M' in rec:
                f0M = rec["f0M"]
                f0MPeaks = dict()

                for method in methods:
                    method_name = method[0]
                    args = method[1:]

                    peak_data = find_peaks_for_spectrum(freqs, f0M['spectrum'], *args)
                    f0MPeaks.update({method_name: peak_data})

                f0M['peaks'] = f0MPeaks
    return corpus

#----------------------------------------------------------------------------------------------------
# Plotting functions
#----------------------------------------------------------------------------------------------------

def plot_peaks_on_spectrum(title, freqs, obj):

    spectrum = obj['spectrum']
    peaks = obj['peaks']
    logSpec = 10*np.log10(spectrum)


    fig, axs = plt.subplots(len(peaks), 1, figsize=(10, 10), layout="constrained")
    if len(peaks) == 1:
        axs = [axs]

    for line, (methodName, methodPeaks) in enumerate(peaks.items()):

        locs = methodPeaks['locs']
        peakValues = methodPeaks['peaks']

        ax = axs[line]

        ax.plot(freqs, logSpec)
        ax.scatter(freqs[locs], peakValues, marker=7, c='red')
        ax.set_xscale('log')
        ax.set_title(methodName)

    fig.suptitle(title);

#----------------------------------------------------------------------------------------------------
# wip: debug plotting for cwt method
#----------------------------------------------------------------------------------------------------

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

# def plot_peaks_on_spectra(ax,
#                           specFreqs,
#                           AMspecs,
#                           find_peaks,
#                           find_options,
#                           baseline_remove = None,
#                           baseline_options = None,
#                           smooth = None,
#                           smooth_options = None):

#     for freqs, AMspec in zip(specFreqs, AMspecs):

#         logAMspec = 10*np.log10(AMspec)
#         s = logAMspec

#         # smooth
#         if smooth != None:
#             s = smooth(s, smooth_options)

#         # baseline removal
#         if baseline_remove != None:
#             s = baseline_remove(s, baseline_options)
#             ax.plot(freqs, s)

#         # peak selection
#         if find_peaks == find_peaks_cwt:
#             find_options["show_ridge_lines"] = True

#         locs, peaks, *rest = find_peaks(s, find_options)

#         peak_colors=['red', 'green', 'blue']

#         if len(rest):
#             peak_scale_indices, scales, cwtData = rest

#             #TEST reconstruction
#             #r = reconstruct_from_cwt(cwtData, scales)
#             #ax.plot(freqs, r)

#             # NOTE reconstruct with only coeffs corresponding to peak widths
#             for i, scaleIndex in enumerate(peak_scale_indices):
#                 print(f"scaleIndex: {scaleIndex} ({peak_colors[i]})")

#                 peakCoeffs = cwtData[scaleIndex:]
#                 peakScales = scales[scaleIndex:]

#                 print("peak coeffs:")
#                 print(peakCoeffs)
#                 print("peak scales:")
#                 print(peakScales)


#                 r = reconstruct_from_cwt(peakCoeffs, peakScales)
#                 print(r)

#                 #ax.plot(freqs, r, color = peak_colors[i])

#                 ax.plot(freqs, cwtData[scaleIndex]/scales[scaleIndex]**0.5, color=peak_colors[i])

#         ax.plot(freqs, logAMspec)
#         ax.scatter(freqs[locs], peaks - s[locs] + logAMspec[locs], marker=7, c=peak_colors, zorder=len(AMspecs))

#     ax.set_xscale('log')

#----------------------------------------------------------------------------------------------------
# wip: sanity check plot
#----------------------------------------------------------------------------------------------------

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

    methods = [
        [
            "cwt_s0.1-20_dj0.1",
            find_peaks_cwt,
            {
                "wmin": 1,
                "wmax": 20,
            }
        ]
    ]

    plot_single_spectrum_peaks_for_all_methods("Modulated Noise", freqs, AMspec, methods)

    plt.show();


#----------------------------------------------------------------------------------------------------
# JSON-Numpy Encoder / Decoders
#----------------------------------------------------------------------------------------------------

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

class NumpyDecoder(json.JSONDecoder):
    """ Special json decoder, loads numeric lists into numpy arrays """
    def __init__(self, **kwargs):
        kwargs["object_pairs_hook"] = self.object_pairs_hook
        super().__init__(**kwargs)

    def object_pairs_hook(self, tuples):
        res = []
        for k, v in tuples:
            if isinstance(v, list) and len(v) > 0 and isinstance(v[0], (int, float)):
                res.append((k, np.asarray(v)))
            else:
                res.append((k, v))

        return dict(res)

#-------------------------------------------------------------------------------------------------------------------------
# Main program
#-------------------------------------------------------------------------------------------------------------------------

# Methods / parameters under test
# methods_scipy = [
#     [
#         "fit5_scipy_height_w4_p4_l20",
#         find_peaks_scipy,
#         {
#             "wlen": 20,
#             "sortBy": "height"
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],

#     #NOTE: different smoothing functions
#     [
#         "mmin_scipy_w4_p4_l20",
#         find_peaks_scipy,
#         {
#             "width": 4,
#             "prominence": 4,
#             "wlen": 20
#         },
#         baseline_remove_monotone_minimum
#     ],
#     [
#         "smooth_scipy_w4_p4_l20",
#         find_peaks_scipy,
#         {
#             "width": 4,
#             "prominence": 4,
#             "wlen": 20
#         },
#         baseline_remove_smoothed,
#         {
#             "wlen": 20
#         }
#     ],
#     [
#         "slmin_scipy_w4_p4_l20",
#         find_peaks_scipy,
#         {
#             "width": 4,
#             "prominence": 4,
#             "wlen": 20
#         },
#         baseline_remove_smoothed_local_minima,
#         {
#             "wlen": 20
#         }
#     ],
#     [
#         "fit5_scipy_width_w4_p4_l20",
#         find_peaks_scipy,
#         {
#             "wlen": 20,
#             "sortBy": "width"
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
# ]

# methods_exp = [
#     # NOTE: these don't work very well at all...
#     [
#         "fit5_entropy_w10",
#         find_peaks_entropy,
#         {
#             "wlen": 10
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
#     [
#         "fit5_std_w20",
#         find_peaks_stddev,
#         {
#             "wlen": 20
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
#     [
#         "fit5_ivw_w21",
#         find_peaks_iwv,
#         {
#             "wlen": 21
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ]
# ]

# methods_palishkar = [
#     # Palishkar, 2009
#     [
#         "fit5_scipy_prom_w4_p4_l20",
#         find_peaks_scipy,
#         {
#             "wlen": 20,
#             "sortBy": "prominence"
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
#     [
#         "fit5_masdlr_w10",
#         find_peaks_masdlr,
#         {
#             "wlen": 10
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
#     [
#         "fit5_asd_w10",
#         find_peaks_asd,
#         {
#             "wlen": 10
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
#     [
#         "fit5_asd_w10",
#         find_peaks_asd,
#         {
#             "wlen": 10
#         },
#         baseline_remove_polyfit,
#         {
#             "polyfitDegree": 5
#         }
#     ],
# ]

# methods_cwt = [
#     [
#         "cwt_s0.1-20_dj0.1",
#         find_peaks_cwt,
#         {
#             "wmin": 1,
#             "wmax": 20,
#         }
#     ],
#     [
#         "cwt_s0.1-20_dj0.1_centroid",
#         find_peaks_cwt,
#         {
#             "wmin": 1,
#             "wmax": 20,
#             "peak_estimate": "centroid",
#         }
#     ],

# ]

def run_compute_spectra(args):
    if os.path.isfile(args.input):
        # input is a single audio file
        print(f"Preprocessing single file {args.input}...")
        corpus = compute_spectra_for_single_file(args.input, sliceDuration=args.slice)

    elif os.path.isdir(args.input):
        # input is a corpus directory
        print("Preprocessing corpus...")
        corpus = compute_spectra(args.input, sliceDuration=args.slice)

    else:
        print(f"Error: couldn't find corpus {args.input}")
        exit(-1)

    print("ok")
    print(f"Writing spectra to {args.out}...", end='', flush=True)
    with open(args.out, 'w') as f:
        json.dump(corpus, f, cls=NumpyEncoder)
    print("ok")


def run_find_peaks(args):
    print("Loading corpus spectra...", end='', flush=True)
    with open(args.spectra, 'rb') as f:
        corpus = json.load(f, cls=NumpyDecoder)
    print("ok")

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
         ]
    ]

    corpusWithPeaks = find_peaks_from_corpus(corpus, methods)

    print(f"Writing results to {args.out} ...", end='', flush=True)
    with open(args.out, 'w') as f:
        json.dump(corpusWithPeaks, f, cls=NumpyEncoder)
    print("ok")


def run_plot_peaks(args):

    print("Loading corpus peaks and spectra...", end='', flush=True)
    with open(args.peaks, 'rb') as f:
        corpus = json.load(f, cls=NumpyDecoder)
    print("ok")

    rec = None
    for lang in corpus['langs'].values():
        if args.name in lang:
            rec = lang[args.name]
            break

    if rec == None:
        print(f"Error: could not find recording '{args.name}' in corpus spectra")
        exit(-1)

    if len(rec['AMa']):
        plot_peaks_on_spectrum('AMa spectrum', corpus['freqs'], rec['AMa'])
    else:
        print(f"Warning: no AMa spectrum found for {args.name}")

    if len(rec['f0M']):
        plot_peaks_on_spectrum('f0M spectrum', corpus['freqs'], rec['f0M'])
    else:
        print(f"Warning: no f0M spectrum found for {args.name}")

    plt.show()


def plot_lang_histogram_for_spectrum_kind(spectrumKind, langs, methodCount, freqs):

    fig, axs = plt.subplots(len(langs.keys()), methodCount, figsize=(3 * methodCount, 10), layout="constrained", squeeze=False)

    for line, (lang, specList) in enumerate(langs.items()):

        # collect peak locations per peak-finding method
        peakMethods = dict()

        for rec in specList.values():
            if spectrumKind in rec:
                peaks = rec[spectrumKind]['peaks']

                for methodName, methodPeaks in peaks.items():
                    if methodName not in peakMethods:
                        peakMethods[methodName] = []

                    peakMethods[methodName].extend(freqs[methodPeaks['locs']])

        # plot histogram for this language
        axs[line][0].set_ylabel(lang)

        for col, (methodName, peaks) in enumerate(peakMethods.items()):
            ax = axs[line][col]
            ax.hist(peaks, bins = freqs)
            ax.set_xscale('log')

            axs[0][col].set_title(methodName)

    fig.suptitle(f"{spectrumKind} Peaks Histogram");
    plt.show()


def run_plot_histograms(args):

    print("Loading corpus peaks and spectra...", end='', flush=True)
    with open(args.peaks, 'rb') as f:
        corpus = json.load(f, cls=NumpyDecoder)
    print("ok")

    # prepare subplots

    freqs = corpus['freqs']
    langs = corpus['langs']

    methodCount = 0

    firstLang = next(iter(langs.values()))
    for rec in firstLang.values():
        if 'AMa' in rec:
            methodCount = len(rec['AMa']['peaks'])
            break

    plot_lang_histogram_for_spectrum_kind('AMa', langs, methodCount, freqs)
    plot_lang_histogram_for_spectrum_kind('f0M', langs, methodCount, freqs)



def run_debug_plot_cwt(args):
    pass


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description = "This script offers several subcommands to find and compare peaks in AMa and f0M spectra of a cross-linguistic speech corpora using a collection of peak-finding methods")
    subparsers = parser.add_subparsers(required = True)

    # compute-spectra command
    computeSpectraParser = subparsers.add_parser("compute-spectra",
                                                 description = "Compute AMa and f0M spectra from a corpus or single file")
    computeSpectraParser.add_argument("--out",
                                      required = True,
                                      help = "output file containing the corpus' spectra")

    computeSpectraParser.add_argument("input",
                                      help = "corpus directory or single wav file")

    computeSpectraParser.add_argument("--slice",
                                      default = 4,
                                      help = "slice length, in seconds (default = 4s). Input recordings will be divided into slices of that length, and each slice is used to produce an AMa and f0M spectrum.")
    computeSpectraParser.set_defaults(func = run_compute_spectra)

    # find-peaks command
    findPeaksParser = subparsers.add_parser("find-peaks",
                                            description = "Find peaks in AMa and f0M spectra using a collection of peak-finding methods")
    findPeaksParser.add_argument("--out",
                                 required = True,
                                 help = "output json file containing the spectra and peaks")

    findPeaksParser.add_argument("spectra",
                                 help = "input spectra file, as produced by the compute-spectra command")

    findPeaksParser.set_defaults(func = run_find_peaks)

    # plot-peaks command
    plotSpectraParser = subparsers.add_parser("plot-peaks",
                                              description = "Plot peaks on spectra for a given recording")
    plotSpectraParser.add_argument("--name",
                                   required = True,
                                   help = "name of the recording to plot")

    plotSpectraParser.add_argument("--method",
                                   required = False,
                                   help = "select a single peak-finding method to plot")

    plotSpectraParser.add_argument("peaks",
                                   help = "peaks file, as produced by the find-peaks command")

    plotSpectraParser.set_defaults(func = run_plot_peaks)

    # plot-histogram command
    plotHistParser = subparsers.add_parser("plot-histograms",
                                           description = "Plot a peak histogram for each language, using peaks found by the CWT method")
    plotHistParser.add_argument("peaks",
                                help = "peaks file, as produced by the find-peaks command")

    plotHistParser.set_defaults(func = run_plot_histograms)

    # debug-plot-cwt
    debugPlotCWTParser = subparsers.add_parser("debug-plot-cwt",
                                               description = "Produces a debug plot of the CWT method showing how it selects peaks in the wavelet spectrogram")
    debugPlotCWTParser.add_argument("--name",
                                    required = True,
                                    help = "name of the recording to plot")

    debugPlotCWTParser.add_argument("spectra",
                                    help = "spectra file, as produced by the compute-spectra command")

    debugPlotCWTParser.set_defaults(func = run_debug_plot_cwt)

    args = parser.parse_args()
    args.func(args)
