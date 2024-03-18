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

def plot_corpus(args):
    with open(args.file, "rb") as f:
        corpus = pickle.load(f)
    plot_corpus_internal(corpus)

def plot_corpus_internal(corpus):

    for lang, (f_spectra, AMa) in corpus.items():
        plt.plot(f_spectra, 20*np.log10(AMa), label=lang)

    plt.xscale('log')
    plt.legend()
    plt.show()

def process_corpus(args):

    result = dict()

    if args.single_file:
        avgAMa, f_spectra = avg_AMa(args.corpus)

        result[args.corpus] = avgAMa

        plt.plot(f_spectra, avgAMa)
        plt.xscale('log')
        plt.show()

    else:
        count = len(glob.glob("**/*.wav", root_dir=args.corpus, recursive=True))
        index = 1

        for lang in os.listdir(args.corpus):
            path = args.corpus + '/' + lang

            AMspecList = []
            f_spectra = []

            files = glob.glob("*.wav", root_dir=path)

            for recording in files:
                print(f"[{index}/{count}] processing recording '{recording}'...", end='', flush=True)

                avgAMa, f_spectra = avg_AMa(path + '/' + recording)
                AMspecList.append(avgAMa)
                index += 1
                print("done")

            result[lang] = (f_spectra, np.mean(np.asarray(AMspecList), 0))

    if args.plot:
        plot_corpus_internal(result)

    if args.out:
        with open(args.out, 'wb') as f:
            pickle.dump(result, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(required=True)

    process_cmd = subparsers.add_parser("process")
    process_cmd.add_argument("--single-file", action="store_true")
    process_cmd.add_argument("--plot", action="store_true")
    process_cmd.add_argument("--out")
    process_cmd.add_argument("corpus")
    process_cmd.set_defaults(func=process_corpus)

    plot_cmd = subparsers.add_parser("plot")
    plot_cmd.add_argument("file")
    plot_cmd.set_defaults(func=plot_corpus)

    args = parser.parse_args()
    args.func(args)
