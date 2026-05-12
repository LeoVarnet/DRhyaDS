The `modpeaks.py` script exposes several commands to compute the AMa and f0M spectra over a multi-lingual corpus, find peaks in each spectrum using a collection of peak-finding methods, and plotting peaks on spectra and peak histograms. 

## Installation

- Clone the repository: `git clone https://github.com/LeoVarnet/DRhyaDS.git`
- Open a terminal and go to the repository: `cd path/to/DRhyaDS`
- Setup the python environment: 
	- Create a new environment: `python -m venv path/to/env`
	- Activate the environment: `source path/to/env/bin/activate` (on Linux and macOS) or `path/to/env/bin/activate` (on Windows)
	- Install the required dependencies: `python -m pip install -r requirements.txt`

## Reproducing the Figures

TODO: review once we know which figure we use

To use the script you must first activate the python environment. On the terminal, run `source path/to/env/myenv/bin/activate` (on Linux and macOS) or `path/to/env/scripts/activate` (on Windows).

To compute the AMa and f0M spectra of the corpus, run the following command:

```python modpeaks.py compute-spectra path/to/corpus --out spectra.json```

This will slice each audio recording in the corpus into 4s slices, compute the AMa and f0M spectra of each slice, and store the results in a `spectra.json` file. This operation can be quite long, depending on the size of the corpus.

To find the peaks in the corpus' spectra using a collection of peak-finding methods, and store them in a `peaks.json` file, run the following command: 

```python modpeaks.py find-peaks spectra.json --out peaks.json```

You can then plot a histogram of peaks for each language of the corpus: 

```python modpeaks.py plot-histograms peaks.json```

You can also look at the peaks found by different methods on a single sample:

```python modpeaks.py plot-peaks --name sample.wav_0 peaks.json```

## Command Line Options

TODO: detail all CLI options for users who wish to use the script beyond reproducing the paper's figures

## Directory Structure of the Corpus

TODO: document the expected directory structure of the corpus

## Format of the Spectra and Peaks Files

TODO: detail the spectra file format