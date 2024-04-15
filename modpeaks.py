import os
import glob

from pyTMST import AMa_spectrum, f0M_spectrum
import librosa
import numpy as np
from matplotlib import pyplot as plt


corpusDir = "../Corpus test"

files = glob.glob("*.wav", root_dir=corpusDir)


AMspectrums = []

for recording in files:
    print(f"processing file '{recording}'...", end='', flush=True)
    # load sound and normalize by RMS
    path = os.path.join(corpusDir, recording)
    sig, sr = librosa.load(path, sr=None)

    rms = np.sqrt(np.mean(sig*sig))
    sig /= rms

    AMspec, fc, f_spectra, step = AMa_spectrum(sig, sr)
    AMspec = np.mean(AMspec, 1)

    AMspectrums.append(AMspec)
    print("ok")

AMspectrums = np.asarray(AMspectrums)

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
    locs = np.array(locs)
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

smoothedMeanAMspec = smooth_data(10*np.log10(np.mean(AMspectrums, 0)))


Npeaks = 3
AMpeaks = np.empty((len(AMspectrums), Npeaks))
AMlocs = np.empty((len(AMspectrums), Npeaks), dtype=int)


for i, AMspec in enumerate(AMspectrums):
    AMpeaks[i], AMlocs[i] = find_peaks(smooth_data(10*np.log10(AMspec)) - smoothedMeanAMspec, maxPeaks=Npeaks, minWidth=3)

# plt AM spectrums

colors = ['red', 'green', 'blue', 'orange', 'magenta', 'cyan']

# for i, AMspec in enumerate(AMspectrums):
#     plt.plot(f_spectra, 10*np.log10(AMspec), color=colors[i % len(colors)])

#     plt.plot(f_spectra, smooth_data(10*np.log10(AMspec)) - smoothedMeanAMspec, color=colors[i % len(colors)])

#     plt.scatter(f_spectra[AMlocs[i]], AMpeaks[i], marker=7, color=colors[i % len(colors)])
#     plt.scatter(f_spectra[AMlocs[i]], AMpeaks[i] + smoothedMeanAMspec[AMlocs[i]], marker=7, color=colors[i % len(colors)])


plt.plot(f_spectra, 10*np.log10(AMspectrums[0]), label='AM spectrum', color='red')
plt.scatter(f_spectra[AMlocs[0]], AMpeaks[0] + smoothedMeanAMspec[AMlocs[0]], marker=7, color='red')

plt.plot(f_spectra, smooth_data(10*np.log10(AMspectrums[0])), label='smoothed AM spectrum')

plt.plot(f_spectra, smooth_data(10*np.log10(AMspectrums[0])) - smoothedMeanAMspec, label='smoothed - mean', color='magenta')
plt.scatter(f_spectra[AMlocs[0]], AMpeaks[0], marker=7, color='magenta')




plt.plot(f_spectra, smoothedMeanAMspec, color='black', label='mean AM spectrum')



plt.xscale('log')
plt.legend()
plt.show()
