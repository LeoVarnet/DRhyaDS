import argparse
import os
import glob

from pyTMST import AMa_spectrum
import librosa
import numpy as np
from matplotlib import pyplot as plt

import pickle

def avg_AMa(path):
    sig, sr = librosa.load(path, sr=None)

    rms = np.sqrt(np.mean(sig*sig))
    sig /= rms

    AMspec, fc, f_spectra, step = AMa_spectrum(sig, sr)
    avgAMa = np.mean(AMspec, 1)
    return (avgAMa, f_spectra)

def plot_corpus_internal(corpus):

    for lang, specList in corpus.items():
        names, f_spectrums, AMspecs = zip(*specList)
        f_spectra = f_spectrums[0]
        avgAMspec = np.mean(AMspecs, axis=0)
        plt.plot(f_spectra, 20*np.log10(avgAMspec), label=lang)

    plt.xscale('log')
    plt.legend()
    plt.show()

def process_corpus(args):

    result = dict()

    count = len(glob.glob("**/*.wav", root_dir=args.corpus, recursive=True))
    index = 1

    for lang in [x for x in os.listdir(args.corpus) if x.startswith(".") == False]:
        print(f"processing lang {lang}:")

        path = args.corpus + '/' + lang
        files = glob.glob("*.wav", root_dir=path)

        f_spectra = []
        specList = []

        for recording in files:
            print(f"[{index}/{count}] processing recording '{recording}'...", end='', flush=True)

            avgAMa, f_spectra = avg_AMa(path + '/' + recording)
            specList.append((recording, f_spectra, avgAMa))
            index += 1
            print("done")

        result[lang] = specList

    if args.plot:
        plot_corpus_internal(result)

    if args.out:
        with open(args.out, 'wb') as f:
            pickle.dump(result, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--out", required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("corpus")
    parser.set_defaults(func=process_corpus)

    args = parser.parse_args()
    args.func(args)
