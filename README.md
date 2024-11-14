## Install

- Clone the repo: `git clone https://github.com/LeoVarnet/DRhyaDS.git`
- Open a terminal and go to the repo: `cd path/to/DRhyaDS`
- Setup the python environment: `python setup-env.py myenv`. This will create a python virtual environment in the directory named `myenv` and install all dependencies in this environment.


## Run

- Activate the python environment: `myenv\scripts\activate` (on Windows) or `source myenv/bin/activate` (on macOS)
- Run the modpeaks script on a corpus: `python modpeaks.py path/to/corpus --out results.out`. This will compute the AMa spectrums for the whole corpus and put the results in `results.out`
- Plot a results file: `python crossling_avg_AMa.py plot results.out`.

- Compute on a list of corpora, with slicing: python modpeaks.py --out germancorpus.pk --slice 5 germancorpus
- Compute on a corpus python modpeaks.py nom-du-dossier-corpus
- Compute on a single wav file: python modpeaks.py --single mon-fichier.wav

- python modpeaks.py --cache-spectra AMa_14-17.pk --slice 5 --out peaks_14-17.json --json "C:\Users\LSP005\ownCloud\Corpora\MINICORP"
