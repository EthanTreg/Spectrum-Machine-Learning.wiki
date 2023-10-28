# Using the Pre-Trained FSP-Net

The network has been trained on a simple 5-parameter model from Xspec, _TBabs(simplcutx_\otimes_ezdiskbb)_.  
Therefore, weights are provided if this is the desired model for parameter prediction.

$\otimes$

There is a configuration file, `config.yaml` that has several variables that can be changed.
There are 5 sections within `config.yaml`:
* `global-variables` - Variables shared across different scripts
* `spectrum-fit` - Main autoencoder script for `spectrum_fit.py`
* `data-preprocessing` - Data preprocessing script for `data_preprocessing.py`
* `synthesize-spectra` - Synthesising synthetic spectra script for `synthesize_spectra.py`
* `network-optimizer` - Network optimisation script for `network_optimizer.py`

These sections will be referenced throughout this `README`.  
Some parameters found in each section may be set under `global-variables`.

All file paths can be absolute or relative.

# Data Requirements

To generate parameters on a dataset, first make sure that data has been **properly preprocessed**.  
* The network is designed for an input spectrum of **size 240**.  
* All spectra **must be saved** in a `.pickle` file
  as a numpy array of **dimensions** $n \times 240$ in a dictionary with the key `spectra`
* The network is designed for the data to be **pre-normalised**;
  however, the network may still perform well or require retraining, pre-processing follows:
  1. Divide spectrum and background by their respective exposure time
  2. Subtract background from the spectrum
  3. Bin the spectrum and divide by the energy of each bin
  4. Divide by the number of detectors
  5. Remove energies outside the range of 0.3 - 10 keV

If these requirements are not met,
modules from `data_preprocessing.py` can be used to perform all the necessary preprocessing.

# Data Preprocessing

If your data doesn't meet the requirements above,
`data_preprocessing.py` can produce the necessary data type.

1. Set data paths in `data-preprocessing`:
   * `spectra-directory`: _spectra fits files path_
   * `background-directory`: _background fits files path
     \+ background path in spectra fits file_
   * `processed-path`: _processed output file path_
   * Other settings are optional to change
2. Run `python3 -m fspnet.data_preprocessing` from the root directory
   or import using `from fspnet.data_preprocessing import preprocess`  
   The config file path can be added as an optional argument, the default is `../config.yaml`

# Network Configuration

To configure the network, first, check the settings under `spectrum-fit`:
* `training` options:
  * `encoder-load`: 1
  * `encoder-name`: 'Encoder V8'
  * `network-configs-directory`: `'../network_configs/'`,
    make sure this directory exists/is correct and contains the file `Encoder V8.json`
* `data` options:
  * `encoder-data-path`: _path to your data file
    containing the spectra that you want parameters for_

All other options should be fine as defaults or aren't required.

# Fitting the Data

There are two methods to fit data:
* Run `spectrum_fit.py`: Provides several analysis results;
  however, this makes it slower and more configuration settings are required,
  this is **not recommended**, but is useful to see how functions can be used
* Import `from fspnet.spectrum_fit import predict_parameters`:
  Fast, integrates with code and is the **recommended approach**

Both approaches take the optional argument of the configuration file path with the default of
`../config.yaml`.  
Both approaches also output the predicted parameters to
`spectrum-fit`&rarr;`output`&rarr;`parameter-predictions-path`.  
The output file contains the spectrum name or file number
and the predicted values for the free parameters as a `.csv` file.