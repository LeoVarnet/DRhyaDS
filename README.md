# README


The `modpeaks.py` script exposes several commands to compute the AMa and f0M spectra over a multi-lingual corpus and find peaks in those spectra using a collection of peak-finding methods.

## Requirements

The script and its dependencies require Python 3.14. To check your version of Python, type:

```
python --version
```

## Installation

- Clone the repository: `git clone https://github.com/LeoVarnet/DRhyaDS.git`
- Setup the python environment: 
	- Create a new environment: `python3.14 -m venv path_to_env`
	- Activate the environment: `source path/to/env/bin/activate` (on Linux and macOS) or `path_to_env\Scripts\activate` (on Windows)
	- Go to the repository: `cd path_to_DRhyaDS`
	- Install the required dependencies: `python -m pip install -r requirements.txt`

TODO: explain how/where to get the Corpora

## Reproducing the Figures

TODO: review once we know exactly which figure we use and how they're named	
## Usage

To use the script you must first activate the python environment. On the terminal, run `source path_to_env/myenv/bin/activate` (on Linux and macOS) or `path_to_env\Scripts\activate` (on Windows).

### Computing AMa and f0M spectra

To compute the AMa and f0M spectra of a corpus, run the following command:

```
python modpeaks.py compute-spectra --out spectra.json [--slice N] [--slice-on-silence] corpus 
```

`corpus` is a path to the corpus to process. The corpus can either be a single `.wav` file, or a folder with one sub-folder per language, each containing a number of `.wav` files. The result is stored in `spectra.json`.

By default each `.wav` file in the corpus is used to generate an AMa and an f0M spectrum. If recordings are long, you can slice them by passing the additional `--slice N` argument. This will split each recording into slices of `N` seconds, window them with a Hann window, and compute an AMa and an f0M spectrum for each separate slice. 

You can additionally pass the `--slice-on-silence` flag, in which case the script will split recordings in slices of at least `N` seconds, that start and end in silence (it will also eliminate slices that are entirely quiet). In this case slices are not windowed before compute their modulation spectra.

### Plotting Peaks

You can use the command `plot-peaks` to plot a single recording's AMa and f0M spectra, along with the peaks found by various peak-finding algorithms:

```
python modpeaks.py plot-peaks --name NAME [--method METHOD] [--only-ama] [--show-filtered] spectra.json
```

- `spectra.json` is a spectra file produced by the `compute-spectra` command.
- The `--name NAME` argument selects a slice named `NAME` in `spectra.json` to plot.
- The optional `--method METHOD` argument selects a single peak-finding method to plot. Valid values for `METHOD` include:
    - `cwt`: Find peaks based on the Continuous Wavelet Transform (Pan Du et al., 2006).
    - `prominence`: Use scipy's `find_peaks` function to find peaks based on a prominence metrics derived from relative peak heights and widths.
    - `width`: Use scipy's `find_peaks` function to find peaks based on peak widths.
    - `asd`: Select peaks using average of signed distance of local maxima to neighboring samples (Palshikar, 2009).
    - `sda`: Select peaks using signed distance of local maxima to average of neighboring samples (Palshikar, 2009).  
    - `masdlr`: Select peaks using the average of the max signed distances to local maxima on its left and right (Palshikar, 2009).
    - `entropy`: Select peaks based on the difference between the entropy computed with and without the central peak (Palshikar, 2009).
    - `stddev`: Select peaks based on peak's number of standard deviations from the mean.
    - `iwv`: Select peaks based on intensity weighted variance (Jarman et al., 2003).

- The optional `--only-ama` flag plots only the AMa spectrum.
- The optional `--show-filtered` flags plots a low-pass filtered verion of the spectrum over the original spectrum to visually show bumps and troughs in the spectrum.

### Plotting Peak Histograms

To plot a histogram of AMa and f0M peaks for each language and each peak-finding method, use the `plot-histograms` command:

```
python modpeaks.py plot-histograms [--lang LANG] 
                                   [--method METHOD]
                                   [--only-ama]
                                   [--sum-langs]
                                   [--peak-count PEAK_COUNT]
                                   [--gmm-count GMM_COUNT]
                                   [--normalize-peaks]
                                   [--trim-low TRIM_LOW]
                                   [--trim-high TRIM_HIGH]
                                   [--no-gmm]
                                   [--reliable-lower-bound RELIABLE_LOWER_BOUND]
                                   spectra.json
```

- `spectra.json` is a spectra file generated with the `compute-spectra` command.
- `--lang LANG` selects a single language `LANG` to plot (if omitted, all languages are plotted).
- `--method METHOD` selects a single method `METHOD` to plot (if omitted, all methods are plotted).
- `--only-ama` only plot AMa peaks histograms.
- `--sum-langs` plots a single histogram (per method/spectrum type) that aggregates peaks accross all languages.
- `--peak-count` specifies the maximum number of peaks to retain per spectrum.
- `--gmm-count` specifies a fixed number of gaussian to fit to each histogram. If left undefined, `modpeaks` tries to fit gaussian mixture models with 1 to 7 gaussian, and retains the best fit according to the akaike information criterion.
- `--normalize-peaks` normalizes the frequencies of the peaks of each spectrum on the frequency of its strongest peak.
- `--trim-high` and `--trim-low` restrict the search range for the peaks
- `--no-gmm` avoids plotting the gaussian mixture model
- `--reliable-lower-bound` displays the unreliable frequencies as a shaded area

You must use at least one of `--lang` or `--method` arguments.

For each selected language and method, the script plots a histogram of peaks found in the AMa and f0M spectra. It also tries to fit a gaussian mixture model over the histogram to evaluate predominent peak regions. 

### Plotting Peaks on a CWT Scaleogram

You can plot a Continuous Wavelet Transform Scaleogram along with the "ridges" used to select peaks using the `plot-cwt` command.

```
python modpeaks.py plot-cwt --name NAME spectra.json
```

- `spectra.json` is a spectra file produced by the `compute-spectra` command.
- `--name NAME` selects a slice named `NAME` in `spectra.json` to plot.

### Misc Commands

#### Listing corpus slices

To list the names of slices present in a `spectra.json` file, use the `list-slices` command.

```
python modpeaks.py list-slices spectra.json
```

#### Plotting a file's waveform and view how it's sliced

To plot an audio file's waveform and optionally show how it's sliced by the script's slicing algorithm, use the `plot-waveform` command.

```
python modpeaks.py plot-waveform [--show-slices] [--slice N] [--slice-on-silence] file
```

- `file` is the `.wav` file to plot.
- If `--show-slices`, the script also plots a boolean signal showing the slices selected by the slicing algorithm, according to the `--slice` and `--slice-on-silence` arguments.
 
#### Storing Peaks in a JSON file

To find peaks and store them in a json file for later processing, use the `store-peaks` command.

```
python modpeaks.py store-peaks spectra.json --out peaks.json
```

- `spectra.json` is a spectra file produced by the `compute-spectra` command.
- `peaks.json` is the file where the peaks are stored.


## Format of the Spectra Files

TODO: detail the spectra file format
