import os
import sys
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
from scipy.stats import norm
import pywt
from sklearn import mixture
from matplotlib import pyplot as plt
from matplotlib import ticker
import json
import time
import concurrent
import itertools
#--------------------------------------------------------------------
# pyTMST helpers
#--------------------------------------------------------------------

def avg_AMa_from_signal(sig, sr, window=None):
    #NOTE: pyTMST's default mfmin, mfmax, modbank_Nmod are 0.5, 200, 200
    # we want to shift the frequency scale to the left to get a 0.1-100 range,
    # keeping the same step, so that we get the same freqs in the 0.5-100 range
    # as default args
    extLeft = 54
    extRight = -23
    mfmin = np.power(10, (np.log10(0.5) - extLeft*(np.log10(200) - np.log10(0.5))/200))
    mfmax = np.power(10, (np.log10(200) + extRight*(np.log10(200) - np.log10(0.5))/200))
    N = 200 + extLeft + extRight

    AMspec, fc, freqs, step = AMa_spectrum(sig, sr, mfmin=mfmin, mfmax=mfmax, modbank_Nmod = N, window=window)
    avgAMa = np.mean(AMspec, 1)

    return (avgAMa, freqs)

def f0M_from_signal(sig, sr):

    extLeft = 54
    extRight = -23
    mfmin = np.power(10, (np.log10(0.5) - extLeft*(np.log10(200) - np.log10(0.5))/200))
    mfmax = np.power(10, (np.log10(200) + extRight*(np.log10(200) - np.log10(0.5))/200))
    N = 200 + extLeft + extRight

    try:
        f0Mspec, freqs, _ = f0M_spectrum(sig, sr, mfmin=mfmin, mfmax=mfmax, modbank_Nmod = N)

    except IndexError:
        f0Mspec = []
        freqs = []

    return (f0Mspec, freqs)

#--------------------------------------------------------------------
# silence-based slicing
#--------------------------------------------------------------------

def slice_on_silences(sig, sr, minSilenceLength, minGroupLength, margin, maxGroupLength):
    """
        Slices sig into intonational groups based on silences. Each group is at least minGroupLenght long,
        and groups are separated by silences that are at least minSilenceLenght long.
        Groups begins and ends overlap with previous and following silence for a duration equal to the margin parameter.

        Returns a list of (begin, end) indices of groups
    """

    margin = max(margin, minSilenceLength / 2)

    # compare signal moving rms to global rms
    globalRMS = np.sqrt(np.mean(sig*sig))
    movingRMS = np.sqrt(smooth_avg(sig*sig, {"wlen": 0.08*sr}))
    gate = movingRMS > 0.1*globalRMS

    # only keep silences greater than minSilenceLength, and make group at least minGroupLength long

    runs = [list(g) for k, g in itertools.groupby(gate)]
    groupGate = []
    groupDuration = 0

    for r in runs:
        if r[0] == 1:
            extendLen = int(min(len(r), (maxGroupLength - groupDuration)*sr))
            while extendLen < len(r):
                print("a:")
                print(maxGroupLength)
                print(groupDuration)
                print(len(r))
                print(extendLen)

                groupGate.extend(r[:extendLen-2])
                groupGate.extend([0, 0])
                groupDuration = 0
                r = r[extendLen:]
                extendLen = int(min(len(r), (maxGroupLength - groupDuration)*sr))

            groupGate.extend(r)
            groupDuration += len(r) / sr
        elif groupDuration == 0:
            groupGate.extend(r)
        elif len(r) < minSilenceLength * sr or groupDuration < minGroupLength:
            extendLen = int(min(len(r), (maxGroupLength - groupDuration)*sr))
            while extendLen < len(r):
                groupGate.extend([1]*(extendLen-2))
                groupGate.extend([0, 0])
                groupDuration = 0
                r = r[extendLen:]
                extendLen = int(min(len(r), (maxGroupLength - groupDuration)*sr))

            groupGate.extend([1]*len(r))
            groupDuration += len(r) / sr
        else:
            groupGate.extend(r)
            groupDuration = 0

    # compute group begin/end indices
    edges = [idx+1 for idx in range(0, len(groupGate)-1) if groupGate[idx] != groupGate[idx+1]]

    if len(edges) == 0:
        edges = [0, len(groupGate)]
    else:
        if groupGate[edges[0]] == 0:
            # we start with a ones run, so add the first begin index
            edges = [0, *edges]
        if groupGate[edges[-1]] == 1:
            # we finish with a ones run, so add the last end index
            edges = [*edges, len(groupGate)]

    print(edges)

    # group edges by begin/end pairs
    groupIndices = list(zip(*[iter(edges)]*2))

    # extend groups a little bit to make sure they start and end inside silence, but make sure
    # they don't overlap
    extIndices = []
    mlen = int(sr*margin)

    for idx, (b, e) in enumerate(groupIndices):
        b = max(0, b - mlen) if (idx == 0 or b - mlen > groupIndices[idx-1][1]) else b
        e = min(len(sig), e + mlen) if (idx+1 == len(groupIndices) or e + mlen < groupIndices[idx+1][0]) else e
        extIndices.append((b, e))

    return extIndices


def make_slices(path, sliceDuration = None, sliceOnSilence = False, sliceMax = None):

    duration = librosa.get_duration(path = path)

    if sliceDuration is None:
        sliceDuration = duration

    if sliceMax is None:
        sliceMax = duration

    if not sliceOnSilence or sliceDuration is None:
        numSlices = int(math.ceil(duration / sliceDuration))
        slices = [(i*sliceDuration, min(duration, (i+1)*sliceDuration)) for i in range(numSlices)]
    else:
        sig, sr = librosa.load(path = path, sr = None)
        slices = slice_on_silences(sig, sr, minSilenceLength = 0.1, minGroupLength = sliceDuration, maxGroupLength = sliceMax,margin = 0.01)
        # convert to seconds
        slices = [(b / sr, e / sr) for (b, e) in slices]

    return slices

#--------------------------------------------------------------------
# Compute AMa and f0M spectra for a corpus
#--------------------------------------------------------------------

def compute_spectra_from_slice(path, recording, sliceIndex, offset, duration, windowName = None):

    name = f"{recording}_{sliceIndex}"

    sig, sr = librosa.load(os.path.join(path, recording),
                           sr=None,
                           offset = offset,
                           duration = duration)
    #keep rawSig for f0M
    rawSig = sig

    # windowing
    if windowName == 'hann':
        window = scipy.signal.windows.hann(len(sig))
    elif windowName == 'tukey':
        window = scipy.signal.windows.tukey(len(sig), 0.1)
    else:
        window = None

    # compute spectra.
    rms = np.sqrt(np.mean(sig*sig))
    if rms == 0:
        # ignore zero slices
        return name, None, None
    else:
        sig /= rms

        avgAMa, freqs = avg_AMa_from_signal(sig, sr, window=window)
        f0M, _ = f0M_from_signal(rawSig, sr)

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

def compute_spectra(corpusDir, sliceDuration = None, sliceOnSilence = False, sliceMax = None, window=None):

    result = dict()
    freqs = []

    print(f"slicing: {'auto' if sliceOnSilence else 'fixed'}, min slice length: {sliceDuration}, window: {window}")
    # record slices durations for stats
    durations = []

    for lang in [x for x in os.listdir(corpusDir) if x.startswith(".") == False]:
        print(f"Processing lang {lang}...", end = '', flush=True)

        dirPath = os.path.join(corpusDir, lang)
        files = glob.glob("*.wav", root_dir=dirPath)

        # make slices and submit them for processing
        sliceCount = 0
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)
        futures = []

        for recording in files:
            slices = make_slices(os.path.join(dirPath, recording), sliceDuration, sliceOnSilence, sliceMax)
            sliceCount += len(slices)
            durations.extend([e - b for (b, e) in slices])

            for i, (b, e) in enumerate(slices):
                f = executor.submit(compute_spectra_from_slice, dirPath, recording, i, b, e - b, window)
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

        result[lang] = specDict

    print(f"slice stats:")
    print(f"  min: {np.min(durations)}")
    print(f"  max: {np.min(durations)}")
    print(f"  mean: {np.min(durations)}")
    print(f"  std: {np.min(durations)}")

    sliceStats = {
        "min": np.min(durations),
        "max": np.max(durations),
        "mean": np.mean(durations),
        "std": np.std(durations),
    }

    result = {
        "freqs": globalFreqs,
        "sliceStats": sliceStats,
        "langs": result,
    }

    return result

def compute_spectra_for_single_file(path, sliceDuration = None, sliceOnSilence = False, sliceMax = None, window = None):

    result = dict()
    freqs = []

    fileName = os.path.basename(path)
    dirPath = os.path.dirname(path)

    print(f"slicing: {'auto' if sliceOnSilence else 'fixed'}, min slice length: {sliceDuration}, window: {window}")

    print(f"Processing {fileName}...", end = '', flush=True)

    slices = make_slices(path, sliceDuration, sliceOnSilence, sliceMax)


    # submit slices for processing
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    futures = []

    for i, (b, e) in enumerate(slices):
        f = executor.submit(compute_spectra_from_slice, dirPath, fileName, i, b, e - b, window)
        futures.append(f)

    print(f"submitted {len(slices)} slices");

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
        days, hours, minutes, seconds = seconds_to_dhms((len(slices) - index - 1) / estSpeed)

        print(f"[{index+1}/{len(slices)}] processed '{name}' (ETC={days}d{hours}h{minutes}m{seconds}s)")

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
    W = math.ceil(W / 2) * 2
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

def find_peaks_scipy(s, options, maxPeakCount):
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

    peaks = peaks[sortIdx][0:maxPeakCount]
    locs = locs[sortIdx][0:maxPeakCount]
    prominences = prominences[sortIdx][0:maxPeakCount]

    return locs, peaks, prominences

def find_peaks_asd(s, options, maxPeakCount):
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

    locs = locs[sortIdx][0:maxPeakCount]
    peaks = s[locs]
    asd = asd[sortIdx][0:maxPeakCount]

    return locs, peaks, asd

def find_peaks_sda(s, options, maxPeakCount):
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

    locs = locs[sortIdx][0:maxPeakCount]
    peaks = s[locs]
    sda = sda[sortIdx][0:maxPeakCount]

    return locs, peaks, sda

def find_peaks_masdlr(s, options, maxPeakCount):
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

    locs = locs[sortIdx][0:maxPeakCount]
    peaks = s[locs]
    masd = masd[sortIdx][0:maxPeakCount]

    return locs, peaks, masd

def find_peaks_entropy(s, options, maxPeakCount):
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

    locs = locs[sortIdx][0:maxPeakCount]
    peaks = s[locs]
    entropyDiff = entropyDiff[sortIdx][0:maxPeakCount]

    return locs, peaks, entropyDiff

def find_peaks_stddev(s, options, maxPeakCount):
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

    locs = locs[sortIdx][0:maxPeakCount]
    peaks = s[locs]
    ndev = ndev[sortIdx][0:maxPeakCount]

    return locs, peaks, ndev

def find_peaks_iwv(s, options, maxPeakCount):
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

    locs = locs[sortIdx][0:maxPeakCount]
    peaks = s[locs]
    ivw = ivw[sortIdx][0:maxPeakCount]

    return locs, peaks, ivw


# Continuous Wavelet Transform Peak selection

def find_peaks_cwt(s, options, maxPeakCount):
    wmin = options["wmin"]
    wmax = options["wmax"]

    # a scale of 1 corresponds to a peak width of 2 (mexhat has zero crossings at -1 and 1)
    scales = np.arange(wmin, wmax)

    # pad signal to avoid edge effects and compute CWT
    padWidth = 32 * np.ceil(np.max(scales)).astype('int')
    paddedSig = pywt.pad(s, padWidth, 'constant')

    paddedCWTData = _cwt(paddedSig, _ricker, scales)

    cwtData = paddedCWTData[:, padWidth:-padWidth]

    # extract ridge lines
    max_distances = scales / 4
    gap_thresh = np.ceil(scales[0])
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
    #   TODO: We could also compute SNR to sort peaks.

    # sort by ridge length and select the first maxPeakCount
    ridge_len = np.array([len(x[0]) for x in ridge_lines], dtype=np.int32)
    sortIdx = np.flip(np.argsort(ridge_len))[0:maxPeakCount]
    ridge_lines = [ridge_lines[i] for i in sortIdx]

    # Filter by SNR, according to Du et al. definition, which defines signal strenght as the maximum coefficient along
    # the ridge, whereas scipy takes the coeff at the smallest scale on the ridge
    num_points = cwtData.shape[1]
    window_size = int(np.ceil(num_points / 10))

    hf_window, odd = divmod(window_size, 2)
    min_snr = options["min_snr"] if "min_snr" in options else 1

    row_one = cwtData[0, :]
    noises = np.empty_like(row_one)
    for ind, val in enumerate(row_one):
        window_start = max(ind - hf_window, 0)
        window_end = min(ind + hf_window + odd, num_points)
        noises[ind] = np.percentile(row_one[window_start:window_end], 95)

    def filt_func(line):
        ridge_values = [cwtData[line[0][i]][line[1][i]] for i in range(len(line[0]))]
        snr = abs(np.max(ridge_values) / noises[line[1][0]])
        if snr < min_snr:
            return False
        return True

    ridge_lines = list(filter(filt_func, ridge_lines))
    ridge_len = np.array([len(x[0]) for x in ridge_lines], dtype=np.int32)

    # estimate peak locations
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

    # now sort by peak location
    sortIdx = np.argsort(locs)

    ridge_lines = [ ridge_lines[i] for i in sortIdx]
    ridge_len = [ridge_len[i] for i in sortIdx]
    locs = locs[sortIdx]
    peaks = s[locs] if len(locs) else []
    peak_scale_indices = peak_scale_indices[sortIdx]

    return locs, peaks, ridge_len, peak_scale_indices, scales, cwtData, ridge_lines

#----------------------------------------------------------------------------------------------------
# Find peaks in corpus' spectra using a set of methods
#----------------------------------------------------------------------------------------------------

def find_peaks_for_spectrum(freqs,
                            spectrum,
                            method,
                            maxPeakCount,
                            trim_low,
                            trim_high):

    find_peaks = method["selection"][0]
    find_options = method["selection"][1]

    if 'baselineRemoval' in method:
        baseline_remove = method["baselineRemoval"][0]
        baseline_options = method["baselineRemoval"][1]
    else:
        baseline_remove = None
        baseline_options = None

    if 'smooth' in method:
        smooth = method['smooth'][0]
        smooth_options = method['smooth'][1]
    else:
        smooth = None
        smooth_options = None

    raw = 10*np.log10(spectrum)
    s = raw

    # smooth
    if smooth != None:
        s = smooth(s, smooth_options)

    # baseline removal
    if baseline_remove != None:
        tmp = s
        s = baseline_remove(s, baseline_options)
        baseline = tmp - s

    # peak selection
    trimLowIndex = np.argmax(freqs >= trim_low)
    trimHighIndex = np.argmax(freqs > trim_high) if trim_high != 0 else len(freqs)
    if trimHighIndex == 0:
        trimHighIndex = len(freqs)
    trimS = s[trimLowIndex: trimHighIndex]

    locs, peaks, ratings, *rest = find_peaks(trimS, find_options, maxPeakCount)
    locs += trimLowIndex

    # re-adjust peaks on raw signal
    peaks = peaks - s[locs] + raw[locs] if len(locs) else []

    peak_data = {"locs": locs, "peaks": peaks, "ratings": ratings }

    if baseline_remove != None:
        peak_data.update({ "baseline": baseline })

    # if len(rest):
    #     peak_scale_indices, scales, cwtData = rest
    #     peak_data.update({"cwt_scales": scales, "cwtData": cwtData, "cwt_peak_indices": peak_scale_indices})

    return peak_data

def find_peaks_from_corpus(corpus, methods, maxPeakCount, trimLow, trimHigh):

    freqs = corpus["freqs"]
    langs = corpus["langs"]

    for lang in langs.values():
        for rec in lang.values():
            # compute AMa peaks
            if 'AMa' in rec:
                AMa = rec['AMa']
                AMaPeaks = dict()

                for method_name, method in methods.items():
                    peak_data = find_peaks_for_spectrum(freqs, AMa['spectrum'], method, maxPeakCount, trimLow, trimHigh)
                    AMaPeaks.update({method_name: peak_data})

                AMa['peaks'] = AMaPeaks

            # compute f0M peaks
            if 'f0M' in rec:
                f0M = rec["f0M"]
                f0MPeaks = dict()

                for method_name, method in methods.items():
                    peak_data = find_peaks_for_spectrum(freqs, f0M['spectrum'], method, maxPeakCount, trimLow, trimHigh)
                    f0MPeaks.update({method_name: peak_data})

                f0M['peaks'] = f0MPeaks
    return corpus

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

defaultMethods = {
    "cwt": {
        "selection": [
            find_peaks_cwt,
            {
                "wmin": 1,
                "wmax": 20,
                "peak_estimate": "fine",
                "min_snr": 2
            }
        ]
    },
    "prominence": {
        "selection": [
            find_peaks_scipy,
            {
                "wlen": 40,
                "sortBy": "prominence"
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ],
    },
    "width": {
        "selection": [
            find_peaks_scipy,
            {
                "wlen": 40,
                "sortBy": "width"
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ],
    },
    "asd": {
        "selection": [
            find_peaks_asd,
            {
                "wlen": 40,
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ]
    },
    "sda": {
        "selection": [
            find_peaks_sda,
            {
                "wlen": 40,
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ]
    },
    "masdlr": {
        "selection": [
            find_peaks_masdlr,
            {
                "wlen": 40,
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ]
    },
    "entropy": {
        "selection": [
            find_peaks_entropy,
            {
                "wlen": 40,
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ]
    },
    "stddev": {
        "selection": [
            find_peaks_stddev,
            {
                "wlen": 40,
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ]
    },
    "iwv": {
        "selection": [
            find_peaks_iwv,
            {
                "wlen": 40,
            }
        ],
        "baselineRemoval": [
            baseline_remove_polyfit,
            {
                "polyfitDegree": 5
            }
        ]
    }
}

def run_compute_spectra(args):
    if os.path.isfile(args.input):
        # input is a single audio file
        print(f"Preprocessing single file {args.input}...")
        corpus = compute_spectra_for_single_file(args.input,
                                                 sliceDuration=args.slice,
                                                 sliceOnSilence = args.slice_on_silence,
                                                 sliceMax = args.slice_max,
                                                 window=args.window)

    elif os.path.isdir(args.input):
        # input is a corpus directory
        print("Preprocessing corpus...")
        corpus = compute_spectra(args.input,
                                 sliceDuration=args.slice,
                                 sliceOnSilence = args.slice_on_silence,
                                 sliceMax = args.slice_max,
                                 window=args.window)

    else:
        print(f"Error: couldn't find corpus {args.input}")
        exit(-1)

    print("ok")

    corpus = {'argv': sys.argv, **corpus}

    print(f"Writing spectra to {args.out}...", end='', flush=True)
    with open(args.out, 'w') as f:
        json.dump(corpus, f, cls=NumpyEncoder)
    print("ok")

def load_spectra(path):
    print("Loading corpus spectra...", end='', flush=True)
    with open(path, 'rb') as f:
        corpus = json.load(f, cls=NumpyDecoder)
    print("ok")
    return corpus

def run_store_peaks(args):
    corpus = load_spectra(args.spectra)

    corpusWithPeaks = find_peaks_from_corpus(corpus, defaultMethods, args.peak_count, args.trim_low, args.trim_high)

    print(f"Writing results to {args.out} ...", end='', flush=True)
    with open(args.out, 'w') as f:
        json.dump(corpusWithPeaks, f, cls=NumpyEncoder)
    print("ok")

def run_plot_peaks(args):

    corpus = load_spectra(args.spectra)

    freqs = corpus['freqs']

    rec = None
    for lang in corpus['langs'].values():
        if args.name in lang:
            rec = lang[args.name]
            break

    if rec == None:
        print(f"Error: could not find recording '{args.name}' in corpus spectra")
        exit(-1)

    for specKind in ['AMa', 'f0M']:
        if specKind not in rec:
            print(f"Warning: no {specKind} spectrum found for {args.name}")

    spectraKinds = ['AMa'] if args.only_ama else ['AMa', 'f0M']

    if args.method is None:
        methods = defaultMethods
        fig, axs = plt.subplots(len(methods), len(spectraKinds), figsize=(10, 10), layout='constrained', squeeze=False)
    else:
        methods = {
            args.method: defaultMethods[args.method]
        }
        fig, axs = plt.subplots(len(spectraKinds), 1, figsize = (10, len(spectraKinds)*5), layout='constrained', squeeze=False)
        if len(spectraKinds) > 1:
            axs = [[axs[0][0], axs[1][0]]]

    for methodIndex, (methodName, method) in enumerate(methods.items()):
        for specIndex, specKind in enumerate(spectraKinds):
            if specKind in rec:
                spectrum = rec[specKind]['spectrum']
                peaks = find_peaks_for_spectrum(freqs, spectrum, method, args.peak_count, args.trim_low, args.trim_high)

                ax = axs[methodIndex][specIndex]

                logSpec = 10*np.log10(spectrum)
                locs = peaks['locs']
                peakValues = peaks['peaks']

                ax.plot(freqs, logSpec)

                if args.show_baseline and 'baseline' in peaks:
                    # show the baseline computed by the peak-finding method, if any
                    ax.plot(freqs, peaks['baseline'], ls='--')

                if args.show_filtered:
                    # filter the spectrum with a lowpass filter
                    sos = scipy.signal.butter(6, Wn = 0.1, btype='lowpass', output='sos')
                    filtered = scipy.signal.sosfiltfilt(sos, logSpec)
                    ax.plot(freqs, filtered, ls='--', color='black')

                if len(locs):
                    ax.scatter(freqs[locs], [np.max(logSpec)]*len(peakValues), marker=7, c='red', s=80)

                ax.set_xscale('log')
                ax.set_xlabel('frequency (Hz)')
                ax.set_ylabel('amplitude (dB)')

                if not args.no_title:
                    ax.set_title(f"{specKind} Peaks ({methodName})")

    plt.show()

def plot_histogram_and_gmm(ax, freqs, peakFreqs, gmmCount, reliable_lower_bound, title, labelAxes=False, no_gmm=False):

    if not no_gmm:
        # fit gaussian mixture over peaks
        minAic = np.inf
        minNComp = 0
        minG = None

        components = range(1, 8) if gmmCount is None else [gmmCount]

        print("GMM fit:")
        for nComp in components:
            g = mixture.GaussianMixture(n_components=nComp, covariance_type='full', random_state = 6)
            X = [[x] for x in np.log10(peakFreqs)]
            g.fit(X)

            aic = g.aic(np.asarray(X))
            print(f"  n={nComp}, aic={aic:.2f}")

            if aic < minAic:
                minNComp = nComp
                minAic = aic
                minG = g

                means = g.means_.ravel()
                covariances = g.covariances_.ravel()
                weights = g.weights_.ravel()

        print(f"GMM best fit: {minNComp}")
        print("GMM params:")
        for i in range(0, minNComp):
            print(f"  mean: {means[i]}, cov: {covariances[i]}, weight: {weights[i]}")

        # bootstrap
        bootstrapMeans = []
        for bootIdx in range(1,100):
            resample = np.random.choice(peakFreqs, size=len(peakFreqs), replace=True)

            g = mixture.GaussianMixture(n_components=minNComp, covariance_type='full', random_state = 6)
            X = [[x] for x in np.log10(resample)]
            g.fit(X)
            bootstrapMeans.append(np.sort(g.means_.ravel()))

        bootstrapMeans = np.array(bootstrapMeans)
        bootstrapCI = np.percentile(bootstrapMeans, [2.5, 97.5], axis = 0)

        print(f"Bootstrap CIs: ")
        for i in range(0, minNComp):
            print(f"  {bootstrapCI[:,i]}")

        # compute sum of gaussian pdfs and scale by the total area of bins
        pdf = norm.pdf(np.log10(freqs), float(means[0]), np.sqrt(float(covariances[0])))*weights[0]
        for i in range(1, minNComp):
            pdf += norm.pdf(np.log10(freqs), float(means[i]), np.sqrt(float(covariances[i])))*weights[i]

        scale = len(peakFreqs)*(np.log10(freqs[1]) - np.log10(freqs[0]))
        pdf = pdf * scale

        ax.plot(freqs, pdf, color='red')
        for i in range(0, minNComp):
            y = np.max(pdf)
            ax.plot(np.pow(10, bootstrapCI[:,i]), [y, y], color='orange', marker='.')

        ax.text(0.01, 0.99, f"n = {minNComp}", verticalalignment='top',transform=ax.transAxes, color='red')

    ax.hist(peakFreqs, bins = freqs)
    ax.set_xscale('log')

    if args.normalize_peaks:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax / 8)

    if labelAxes:
        if args.normalize_peaks:
            ax.set_xlabel('frequency relative to main peak (ratio)')
        else:
            ax.set_xlabel('frequency (Hz)')
        ax.set_ylabel('peak count')

    if reliable_lower_bound !=0:
        xmin, xmax = ax.get_xlim()
        ax.axvspan(1e-12, reliable_lower_bound, color='blue', alpha=0.2, zorder=0)
        ax.set_xlim(xmin, xmax)

    ax.set_title(title)


def run_plot_histograms(args):

    corpus = load_spectra(args.spectra)

    if args.lang == None and args.method == None:
        print("error: you must use at least one of --lang or --method arguments.")
        exit(-1)

    # prepare subplots
    freqs = corpus['freqs']

    if args.lang == None:
        langs = corpus['langs']
    else:
        langs = { args.lang: corpus['langs'][args.lang] }

    if args.method == None:
        methods = defaultMethods
    else:
        methods = { args.method : defaultMethods[args.method] }

    specKinds = ['AMa'] if args.only_ama else ['AMa', 'f0M']

    rows = len(methods) if args.sum_langs else len(langs)*len(methods)
    columns = len(specKinds)

    fig, axs = plt.subplots(rows, columns, layout="constrained", squeeze=False)
    fig.set_figwidth(10)

    if rows > 1:
        fig.set_figheight(10)

    for methodIndex, (methodName, method) in enumerate(methods.items()):
        for specIndex, specKind in enumerate(specKinds):

            allNormalizedMin = 1
            allNormalizedMax = 1
            allLangFreqs = []

            for langIndex, (lang, slices) in enumerate(langs.items()):

                normalizedMin = 1
                normalizedMax = 1
                peakFreqs = []

                for rec in slices.values():
                    if specKind in rec:
                        spectrum = rec[specKind]['spectrum']
                        recPeaks = find_peaks_for_spectrum(freqs, spectrum, method, args.peak_count, args.trim_low, args.trim_high)
                        if len(recPeaks['locs']):
                            if args.normalize_peaks:
                                # normalized peak freqs to the freq of strongest peaks
                                strongestIdx = np.argmax(recPeaks['ratings'])
                                strongestFreq = freqs[recPeaks['locs'][strongestIdx]]
                                normalizedPeakFreqs = freqs[recPeaks['locs']] / strongestFreq
                                peakFreqs.extend(normalizedPeakFreqs)
                                # extend the normalized freq bounds
                                normalizedMin = np.minimum(normalizedMin, np.min(normalizedPeakFreqs))
                                normalizedMax = np.maximum(normalizedMax, np.max(normalizedPeakFreqs))
                            else:
                                peakFreqs.extend(freqs[recPeaks['locs']])

                print(f"lang: {lang}, spectrum: {specKind}, method: {methodName}")
                print(f"found {len(peakFreqs)} peaks (avg {len(peakFreqs)/len(slices)} peaks per slice)")


                if not args.sum_langs:
                    ax = axs[langIndex*len(method)+methodIndex][specIndex]
                    title = f"{lang} {specKind} Peaks ({methodName})"
                    labelAxes = len(methods)*len(langs) == 1
                    plotFreqs = np.geomspace(normalizedMin, normalizedMax) if args.normalize_peaks else freqs
                    plot_histogram_and_gmm(ax, plotFreqs, peakFreqs, args.gmm_count, args.reliable_lower_bound, title, labelAxes, args.no_gmm)

                allLangFreqs.extend(peakFreqs)
                allNormalizedMin = np.minimum(allNormalizedMin, normalizedMin)
                allNormalizedMax = np.maximum(allNormalizedMax, normalizedMax)

            if args.sum_langs:
                ax = axs[methodIndex][specIndex]
                title = f"{specKind} Peaks ({methodName})"
                plotFreqs = np.geomspace(normalizedMin, normalizedMax) if args.normalize_peaks else freqs
                plot_histogram_and_gmm(ax, plotFreqs, allLangFreqs, args.gmm_count, args.reliable_lower_bound, title, labelAxes=True)

    plt.show()

def run_plot_cwt(args):
    corpus = load_spectra(args.spectra)

    freqs = corpus['freqs']

    spectrum = None
    for lang in corpus['langs'].values():
        if args.name in lang:
            if 'AMa' not in lang[args.name]:
                print(f"Error: could not find AMa spectrum for slice {args.name}")
                exit(-1)

            spectrum = lang[args.name]['AMa']['spectrum']
            break

    if spectrum is None:
        print(f"Error: could not find slice '{args.name}' in corpus spectra")
        exit(-1)

    s = 10*np.log10(spectrum)

    trimLowIndex = np.argmax(freqs >= args.trim_low)
    trimHighIndex = np.argmax(freqs > args.trim_high) if args.trim_high != 0 else len(freqs)
    if trimHighIndex == 0:
        trimHighIndex = len(freqs)

    trimS = s[trimLowIndex: trimHighIndex]
    trimFreqs = freqs[trimLowIndex: trimHighIndex]

    cwtParams = defaultMethods['cwt']['selection'][1]

    locs, peaks, ridge_len, peak_scale_indices, scales, cwtData, ridge_lines = find_peaks_cwt(trimS, cwtParams, args.peak_count)
    locs += trimLowIndex

    print(f"freqs: {freqs[locs] if len(locs) else []}")
    print(f"peaks: {peaks}")

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 10))
    peak_colors=['red', 'green', 'blue', 'orange', 'purple'][0:len(locs)]

    # show spectrum
    ax0.plot(trimFreqs, trimS)
    if len(locs):
        #ax0.scatter(freqs[locs], peaks, marker=7, c=peak_colors)
        ax0.scatter(freqs[locs], [np.max(s)]*len(peaks), marker=7, c=peak_colors, s=80)

    if args.show_filtered:
        # filter the spectrum with a lowpass filter
        sos = scipy.signal.butter(6, Wn = 0.1, btype='lowpass', output='sos')
        filtered = scipy.signal.sosfiltfilt(sos, s)
        ax0.plot(freqs, filtered, ls='--', color='black')

    ax0.set_xscale('log')
    ax0.xaxis.set_major_locator(ticker.LogLocator(base=10))
    ax0.set_xlabel('Frequency (Hz)')
    ax0.set_ylabel('Amplitude (dB)')

    # show ridge lines
    Y = np.repeat(np.transpose([np.arange(0, len(scales))]), repeats = len(trimFreqs), axis=1)
    X = np.repeat(np.asarray([trimFreqs]), repeats = len(scales), axis=0)
    ax1.pcolormesh(X, Y, cwtData)

    for i in range(0, len(locs)):
        ax1.plot(trimFreqs[ridge_lines[i][1]], ridge_lines[i][0], color=peak_colors[i])

    if len(locs):
        ax1.scatter(freqs[locs], peak_scale_indices, marker=7, c=peak_colors)

    ax1.set_xscale('log')
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_ylabel('Wavelet Scale')

    # align subfigures x axis
    ax0.set_xlim(ax1.get_xlim())

    # adjust layout and show
    fig.tight_layout()
    plt.subplots_adjust(hspace=0.2)
    plt.show()


def run_list_slices(args):
    corpus = load_spectra(args.spectra)

    if 'argv' in corpus:
        print('command: ' + ' '.join(corpus['argv']))

    for lang in corpus['langs'].values():
        for name in lang.keys():
            print(name)

def run_plot_waveform(args):
    sig, sr = librosa.load(args.file, sr = None)
    time = np.arange(0, len(sig)) / sr

    fig, ax = plt.subplots(layout="constrained")

    ax.plot(time, sig, color='firebrick')
    ax.margins(x=0)

    if args.show_slices:
        slices = make_slices(args.file, args.slice, args.slice_on_silence, args.slice_max)
        slices = [(int(b*sr), int(e*sr)) for b, e in slices]

        print(slices)
        # construct 'gate' signal to show groups

        if args.slice_on_silence:
            gate = [0] * slices[0][0]
            for b, e in slices:
                gate.extend([0] * (b - len(gate)))
                gate.extend([1] * (e - b))
            gate.extend([0]*(len(time) - len(gate)))
        else:
            gate = []
            for b, e in slices:
                gate.extend([1] * (e - b - 1))
                gate.extend([0])

        ax.plot(time, gate, color='green')

    ax.set_xlabel('time (s)')
    ax.set_ylabel('amplitude')
    ax.get_figure().set_figwidth(10)
#    ax.get_figure().tight_layout()
    plt.show()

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
                                      default = None,
                                      type = float,
                                      help = "slice length, in seconds. Input recordings will be divided into slices of that length, and each slice is windowed and used to produce an AMa and f0M spectrum.")

    computeSpectraParser.add_argument("--slice-on-silence",
                                      action='store_true',
                                      help = "Automatically slice recordings based on silences. In this case, --slice controls the minimum duration of slices, and slices are not windowed.")

    computeSpectraParser.add_argument("--slice-max",
                                      default = None,
                                      type = float,
                                      help = "if --slice-on-silence is provided, sets the maximum duration of slices.")

    computeSpectraParser.add_argument("--window",
                                      default=None,
                                      choices=['rect', 'hann', 'tukey'],
                                      help = "Select the type of window to use to window slices before compute AMa spectrum")

    computeSpectraParser.set_defaults(func = run_compute_spectra)

    # plot-peaks command
    plotSpectraParser = subparsers.add_parser("plot-peaks",
                                              description = "Plot peaks on spectra for a given recording")
    plotSpectraParser.add_argument("--name",
                                   required = True,
                                   help = "name of the recording to plot")

    plotSpectraParser.add_argument('--method',
                                   help = "plot peaks using a single peak-finding method")

    plotSpectraParser.add_argument('--only-ama',
                                   action = 'store_true',
                                   help = "plot only AMa spectrum")

    plotSpectraParser.add_argument('--no-title',
                                   action = 'store_true',
                                   help = "do not show figure title")

    plotSpectraParser.add_argument("--show-baseline",
                                   action = 'store_true',
                                   help = "show estimated spectrum baseline")

    plotSpectraParser.add_argument("--show-filtered",
                                   action = 'store_true',
                                   help = "show a filtered version of the spectrum")

    plotSpectraParser.add_argument("spectra",
                                   help = "spectra file, as produced by the compute-spectra command")

    plotSpectraParser.add_argument('--peak-count',
                                   type = int,
                                   default = 3,
                                   help = "max number of peaks to select from each spectra")

    plotSpectraParser.add_argument("--trim-low",
                                   type = float,
                                   default = 0,
                                   help = "trim frequencies below that bound before computing peaks. Ignored if zero.")

    plotSpectraParser.add_argument("--trim-high",
                                   type = float,
                                   default = 0,
                                   help = "trim frequencies above that bound before computing peaks. Ignored if zero.")

    plotSpectraParser.set_defaults(func = run_plot_peaks)

    # plot-histogram command
    plotHistParser = subparsers.add_parser("plot-histograms",
                                           description = "Plot a peak histogram for each language, using peaks found by the CWT method")
    plotHistParser.add_argument("spectra",
                                help = "spectra file, as produced by the compute-spectra command")

    plotHistParser.add_argument("--lang",
                                help = "plot histograms only for selected language")

    plotHistParser.add_argument("--method",
                                help = "plot histograms only for selected peak-finding method")

    plotHistParser.add_argument("--sum-langs",
                                action = "store_true",
                                help = "aggregate all languages into a single histogram")

    plotHistParser.add_argument('--only-ama',
                                action = 'store_true',
                                help = "plot only AMa histograms")

    plotHistParser.add_argument('--peak-count',
                                type = int,
                                default = 3,
                                help = "max number of peaks to select from each spectra")

    plotHistParser.add_argument('--gmm-count',
                                type = int,
                                default = None,
                                help = "fix the number of gaussians to use for GMM fit")

    plotHistParser.add_argument('--normalize-peaks',
                                action = 'store_true',
                                help = "normalize peak frequencies for each spectrum on the frequency of the most prominent peak")

    plotHistParser.add_argument('--no-gmm',
                                action = 'store_true',
                                help = 'do not fit gaussian mixture model')    

    plotHistParser.add_argument('--reliable-lower-bound',
                                type = float,
                                default = 0,
                                help = 'set a shaded region in the lower frequencies, to indicate a reliable region with the desired lower bound')

    plotHistParser.add_argument("--trim-low",
                                type = float,
                                default = 0,
                                help = "trim frequencies below that bound before computing peaks. Ignored if zero.")

    plotHistParser.add_argument("--trim-high",
                                type = float,
                                default = 0,
                                help = "trim frequencies above that bound before computing peaks. Ignored if zero.")

    plotHistParser.set_defaults(func = run_plot_histograms)

    # plot-cwt
    debugPlotCWTParser = subparsers.add_parser("plot-cwt",
                                               description = "Produces a debug plot of the CWT method showing how it selects peaks in the wavelet spectrogram")
    debugPlotCWTParser.add_argument("--name",
                                    required = True,
                                    help = "name of the recording to plot")

    debugPlotCWTParser.add_argument("spectra",
                                    help = "spectra file, as produced by the compute-spectra command")

    debugPlotCWTParser.add_argument('--peak-count',
                                    type = int,
                                    default = 3,
                                    help = "max number of peaks to select from each spectra")

    debugPlotCWTParser.add_argument("--trim-low",
                                   type = float,
                                   default = 0,
                                   help = "trim frequencies below that bound before computing peaks. Ignored if zero.")

    debugPlotCWTParser.add_argument("--trim-high",
                                   type = float,
                                   default = 0,
                                   help = "trim frequencies above that bound before computing peaks. Ignored if zero.")

    debugPlotCWTParser.add_argument("--show-filtered",
                                   action = 'store_true',
                                   help = "show a filtered version of the spectrum")

    debugPlotCWTParser.set_defaults(func = run_plot_cwt)

    # list slice names
    listSlicesParser = subparsers.add_parser("list-slices",
                                             description = "List the names of the slices in a spectra file produced by the compute-spectra command")
    listSlicesParser.add_argument("spectra",
                                  help = "spectra file")
    listSlicesParser.set_defaults(func = run_list_slices)


    # plot waveform
    plotWaveform = subparsers.add_parser("plot-waveform",
                                         description = "Plot a waveform from an audio file")
    plotWaveform.add_argument("file",
                              help = "audio file to plot")

    plotWaveform.add_argument("--show-slices",
                              action = 'store_true',
                              help = "show the result of slicing, as it would be applied in compute-spectra")

    plotWaveform.add_argument("--slice",
                                      default = None,
                                      type = float,
                                      help = "slice length, in seconds.")

    plotWaveform.add_argument("--slice-on-silence",
                                      action='store_true',
                                      help = "Automatically slice recordings based on silences. In this case, --slice controls the minimum duration of slices.")

    plotWaveform.add_argument("--slice-max",
                              default = None,
                              type = float,
                              help = "if --slice-on-silence is provided, sets the maximum duration of slices.")


    plotWaveform.set_defaults(func = run_plot_waveform)

    # store-peaks command
    findPeaksParser = subparsers.add_parser("store-peaks",
                                            description = "Find peaks in AMa and f0M spectra using a collection of peak-finding methods and store them in a JSON file for later processing")
    findPeaksParser.add_argument("--out",
                                 required = True,
                                 help = "output json file containing the spectra and peaks")

    findPeaksParser.add_argument('--peak-count',
                                 default = 3,
                                 type = int,
                                 help = "max number of peaks to select from each spectra")

    findPeaksParser.add_argument("spectra",
                                 help = "input spectra file, as produced by the compute-spectra command")

    findPeaksParser.add_argument("--trim-low",
                                   type = float,
                                   default = 0,
                                   help = "trim frequencies below that bound before computing peaks. Ignored if zero.")

    findPeaksParser.add_argument("--trim-high",
                                   type = float,
                                   default = 0,
                                   help = "trim frequencies above that bound before computing peaks. Ignored if zero.")

    findPeaksParser.set_defaults(func = run_store_peaks)

    args = parser.parse_args()
    args.func(args)
