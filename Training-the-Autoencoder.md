If your data does match the conditions that the network was trained for,
or you want to adapt the network, then the network can be retrained.

The autoencoder is trained in a semi-supervised manner to enforce the latent space to be physical.  
This is done by first training the decoder using supervised learning on synthetic data.  
Once the decoder is trained, it can be used to train the encoder using unsupervised learning
by training the network as an autoencoder.

# Generating Synthetic Data

Synthetic spectra is generated using Xspec with the model that you want to fit.  
This can be done independently; however, the data needs to meet the requirements as mentioned in
[Data Requirements](https://github.com/EthanTreg/Spectrum-Machine-Learning/blob/master/README.md#311-data-requirements).  
Alternatively, the script `synthesize_spectra.py` can be used to generate the spectra for you.

1. Configure settings in `synthesize-spectra`:
   * `synthesize` options:
     * `synthetic-number`: _recommended 100,000_, the more, the better, but the slower the training
   * `data` options:
     * `spectra-directory`: _real spectra fits files path_
   * `model`:
     * `parameters-number`: _number of free parameters_
     * `model-name`: _Xspec name of the model_
     * `custom-model-name`: _Xspec name of custom model to be imported_
     * `model-directory`: _custom model directory path_
     * `log-parameters`: _list of indices of logged parameters_,
       index **starts from 0**
     * `parameter-limits`: _list of dictionaries of free parameter limits_,
       dictionary must contain the upper and lower limit to sample from
     * `fixed-parameters`: _dictionary of index and value for fixed parameters_,
       index **starts from 1**
   * `output`:
     * `synthetic-path`: _path to save synthetic spectra file_
2. Run `synthesize_spectra.npy`, can be provided with optional configuration file path argument,
   default is `../config.yaml`

`synthesize_spectra.py` will generate a `.pickle` file containing
the preprocessed spectral data, parameters and uncertainties for use in training.

# Training the Autoencoder

There are two methods to train the autoencoder:
* Run `spectrum_fit.py`: Provides several analysis results;
  however, this makes it slower and more configuration settings are required,
  this is **not recommended**
* Import `from fspnet.spectrum_fit import initialization;
  from fspnet.utils.training import training; from fspnet.utils.utils import open_config`:
  More control, can be implemented into existing code, and will be faster, this is **recommended**

The following steps assumes you are using the recommended method.

1. Configure settings in `spectrum-fit`:
    * `training` options:
      * `decoder-save`: 2
      * `encoder-save`: 2
      * `decoder-load`: 0
      * `encoder-load`: 0
      * `epochs`: _recommended 100_, more is better, but takes longer and has diminishing returns
      * `network-configs-directory`: `'../network_configs/'`,
      make sure this directory exists/is correct and contains the files `Encoder V8.json` & `Decoder V8.json`
    * `data` options:
      * `decoder-data-path`: _synthetic spectra file path_
      * `encoder-data-path`: _spectra path_
    * `model` options:
      * `parameters-number`: _number of free parameters in the model_
      * `model-name`: _Xspec name of the model_, same as used for generating synthetic spectra
      * `custom-model-name`: _Xspec name of custom model to be imported_,
        same as used for generating synthetic spectra
      * `model-directory`: _custom model directory path_,
        same as used for generating synthetic spectra
      * `log-parameters`: _list of **free** parameter with indices **starting from 0**_,
        used for any parameter that spans a large range,
        doesn't have to be the same as used for generating synthetic spectra
      * `fixed-parameters`: _dictionary of index and value for fixed parameters_,
        index **starts from 1**
    * `output` options:
      * `network-states-directory`: _path to save network training progress_
2. Load `config.yaml` by calling `open_config` with the parameters _key_ and _config_path_,
   this will return the configuration path (not needed) and dictionary (`config`), 
3. Retrieve the following variables from `config`:
    * `epochs = config['training']['epochs']`
    * `d_save_num = config['training']['decoder-save']`
    * `e_save_num = config['training']['encoder-save']`
    * `states_dir = config['output']['network-states-directory']`
4. Initialise the data and decoder by calling
   `initialization` with the parameters _name_ and _config_,
   this will return the decoder (`decoder`) data loaders (`d_loaders`)
   and the decoder network as the second and third index, respectively.
5. Initialise the data and encoder as done in step 2, but with the additional argument
   `transform=d_loaders[0].dataset.dataset.transform`,
   and retrieving the fourth index for the device (`device`).
6. Train the decoder by calling `training` with the parameters:
    * `(0, epochs)`
    * `d_loaders`
    * `decoder`
    * `device`
    * `states_dir=state_dir`
7. Repeat the same for the encoder, but with the additional argument `surrogate=decoder`

**Example code**:

```python
from fspnet.spectrum_fit import initialization
from fspnet.utils.training import training
from fspnet.utils.utils import open_config

config_path = './config.yaml'

# Open configuration file
_, config = open_config('spectrum-fit', config_path)

# Load parameters
epochs = config['training']['epochs']
d_save_num = config['training']['decoder-save']
e_save_num = config['training']['encoder-save']
states_dir = config['output']['network-states-directory']

# Initialise networks
d_loaders, decoder = initialization('decoder', config)[2:]
*_, e_loaders, encoder = initialization(
    'encoder',
    config_path,
    transform=d_loaders[0].dataset.dataset.transform
)

# Train networks
training(
    (0, epochs),
    d_loaders,
    decoder,
    save_num=d_save_num,
    states_dir=states_dir,
)
training(
    (0, epochs),
    e_loaders,
    encoder,
    save_num=e_save_num,
    states_dir=states_dir,
    surrogate=decoder,
)
```

Both networks should now be trained and their states should be saved to `network-states-directory`
with the file name `Decoder V8_2.pth` & `Encoder V8_2.pth`.

To generate the spectra parameter predictions, go to section
[Fitting the Data](https://github.com/EthanTreg/Spectrum-Machine-Learning/blob/master/README.md#314-fitting-the-data),
but replace `encoder-load` with 2.

# Running Scripts via Command Line

Every script directly under fspnet can be run via the command line using the command:  
`python3 -m fspnet.[script name] [--option name] [option value]`  
All have the optional argument `--config_path`, which is the path to the configuration file,  
default is `../config.yaml`.