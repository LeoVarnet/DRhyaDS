import os
import glob

from pyTMST import AMa_spectrum, f0M_spectrum
import librosa
import numpy as np
from numpy import polynomial as polynomial
import scipy
from matplotlib import pyplot as plt

def smooth_data(d):
    #TODO: better smoothing function
    W = 10
    padded = np.pad(d, 10, mode='edge')
    smoothed = np.convolve(np.ones(W)/W, padded, mode='valid')[5:-6]
    return smoothed

def find_peaks(d, maxPeaks, minWidth):
    peaks = []
    locs = []

    # find all local maxima
    for i in range(len(d)):
        if i != 0 and i != len(d)-1 and d[i] > d[i-1] and d[i] >= d[i+1]:
            peaks.append(d[i])
            locs.append(i)

    peaks = np.array(peaks)
    locs = np.array(locs, dtype=np.int64)
    widths = np.empty(locs.shape)

    for iloc, loc in enumerate(locs):
        peak = d[loc]

        # compute prominence of peaks
        leftBound = 0
        rightBound = len(d)-1

        for i in range(loc-1, -1, -1):
            if d[i] >= peak:
                leftBound = i
                break

        for i in range(loc+1, len(d)):
            if d[i] >= peak:
                rightBound = i
                break

        minLeft = np.min(d[leftBound:loc])
        minRight = np.min(d[loc:rightBound])

        refLevel = max(minLeft, minRight)
        prominence = peak - refLevel

        # find crossing with width reference line
        widthRef = peak - 0.5*prominence

        leftCross = 0
        rightCross = len(d)-1

        #TODO: linear interpolation to find the crossing
        for i in range(loc-1, -1, -1):
            if d[i] <= widthRef:
                leftCross = i
                break

        for i in range(loc+1, len(d)):
            if d[i] <= widthRef:
                rightCross = i
                break

        widths[iloc] = rightCross - leftCross

    # prune peaks less than minWidth
    cond = widths >= minWidth
    peaks = peaks[cond]
    locs = locs[cond]

    # sort peaks and take the first npeaks
    sortIndices = np.flip(np.argsort(peaks))
    peaks = peaks[sortIndices]
    locs = locs[sortIndices]

    peaks = peaks[0:min(maxPeaks, len(peaks))]
    locs = locs[0:min(maxPeaks, len(locs))]

    peaks = np.pad(peaks, (0, maxPeaks - len(peaks)), constant_values=0)
    locs = np.pad(locs, (0, maxPeaks - len(locs)), constant_values=-1)

    return (peaks, locs)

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

def smoothed_local_minima(x, w):
    r = scipy.ndimage.minimum_filter1d(x, w, axis=0)
    return(smooth_data(r))



corpusDir = "../Corpus test"
recording = "frl1151.wav"

print(f"processing file '{recording}'...", end='', flush=True)
# load sound and normalize by RMS
path = os.path.join(corpusDir, recording)
sig, sr = librosa.load(path, sr=None)

rms = np.sqrt(np.mean(sig*sig))
sig /= rms

AMspec, fc, f_spectra, step = AMa_spectrum(sig, sr)
AMspec = np.mean(AMspec, 1)

print("ok")


smoothed = smooth_data(10*np.log10(AMspec))

p = polynomial.Polynomial.fit(f_spectra, 10*np.log10(AMspec), 5)
polyFit = p(f_spectra)

monotoneMin = monotone_minimum(10*np.log10(AMspec))

smoothedMin = smoothed_local_minima(10*np.log10(AMspec), 8)

Npeaks = 3
AMpeaks, AMlocs = find_peaks(smooth_data(10*np.log10(AMspec)) - smoothed, maxPeaks=Npeaks, minWidth=3)


plt.plot(f_spectra, 10*np.log10(AMspec), label='AM spectrum', color='red')
plt.scatter(f_spectra[AMlocs], AMpeaks + smoothed[AMlocs], marker=7, color='red')

plt.plot(f_spectra, smoothed, color='grey', label='smoothed AM spectrum')

#plt.plot(f_spectra, polyFit, color='green', label='baseline')
plt.plot(f_spectra, monotoneMin, color='blue', label='monotone min')
plt.plot(f_spectra, smoothedMin, color='orange', label='smoothed min')

plt.plot(f_spectra, 10*np.log10(AMspec) - smoothed, color='cyan', label='AM spectrum - smoothed')
#plt.plot(f_spectra, 10*np.log10(AMspec) - polyFit, color='magenta', label='AM spectrum - baseline')
plt.plot(f_spectra, 10*np.log10(AMspec) - monotoneMin, color='olive', label='AM spectrum - monotone min')
plt.plot(f_spectra, 10*np.log10(AMspec) - smoothedMin, color='purple', label='AM spectrum - smoothed min')

plt.xscale('log')
plt.legend()
plt.show()
