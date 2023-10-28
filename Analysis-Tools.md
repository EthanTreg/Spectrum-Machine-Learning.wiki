There are several functions included that can help with training the network and
measuring the performance.

### 4.1 Plotting Reconstructions and Loss per Epoch

The module `fspnet.utils.plots` contains the function `plot_training`,
which will plot the reconstructions and losses per epoch for a network.  
**Training the network is not required**
as the function `training` will still return the required outputs
when loading from a pre-trained network.

**Example code**:

```python
from fspnet.utils.training import training
from fspnet.utils.plots import plot_training

# Get predictions and spectra for the decoder
decoder_return = training(...)

plot_training('Decoder', config['output']['plots-directory'], *decoder_return)
```

### 4.2 Comparing Parameter Predictions Against Fitted Parameters

If you have previously fitted parameters,
you can compare the performance of the network for each parameter using the functions
`plot_param_comparison`, `plot_param_distribution`, and `plot_param_pairs`
from the module `fspnet.utils.plots`.

`plot_param_comparison` is used to plot parameter predictions
against fitted parameters for each parameter.

`plot_param_distribution` shows how the parameter predictions are distributed
compared to the fitted parameters.

`plot_param_pairs` shows the distributions of each parameter along the diagonal
and the correlations between each parameter for one or two datasets.

To get the predictions, the function `predict_parameters` from `fspnet.spectrum_fit`
can be used as mentioned in
[Fitting the Data](How-to-Use#fitting-the-data).

In addition to this, one parameter in the `spectrum-fit` config file needs configuring:
* `model` options:
    * `parameter-names`: _list of names for each parameter_

All plots will be saved to `spectrum-fit`&rarr;`output`&rarr;`plots-directory`.

**Example code**

```python
from fspnet.spectrum_fit import predict_parameters
from fspnet.utils.plots import plot_param_comparison, plot_param_distribution, plot_param_pairs

param_names = config['model']['parameter-names']

predict_parameters(config=config)

plot_param_comparison(param_names, config)
plot_param_distribution(
    'Encoder Parameter Distribution',
    [config['data']['encoder-data-path'], config['output']['parameter-predictions-path']],
    config,
    labels=('Target', 'Predictions'),
)
plot_param_pairs(
    [config['data']['encoder-data-path'], config['output']['parameter-predictions-path']],
    config,
    labels=('Target', 'Predictions'),
)
```

### 4.3 Calculating & Plotting the Saliency

Saliency maps can be used to infer the influence of the input on the output.  
This can be useful to see what the network is trying to improve the most,
but it can be quite ambiguous.

There are two functions to calculate the saliency that come from `fspnet.utils.analysis`,
`decoder_saliency` and `autoencoder_saliency`.  
The autoencoder saliency can be plotted using `plot_saliency` from `fspnet.utils.plots`.

**Example code**:

```python
from fspnet.spectrum_fit import initialization
from fspnet.utils.plots import plot_saliency
from fspnet.utils.analysis import autoencoder_saliency, decoder_saliency

plots_dir = config['output']['plots-directory']

# Initialise networks
*_, d_loaders, decoder = initialization(...)
*_, e_loaders, encoder = initialization(...)

# Calculate saliencies
decoder_saliency(d_loaders[1], decoder)
saliency_output = autoencoder_saliency(e_loaders[1], encoder, decoder)
plot_saliency(plots_dir, *saliency_output)
```

### 4.4 Getting the PGStatistics of the Encoder

To measure the performance of the encoder,
`pyxspec_test` from `fspnet.utils.training` can be used to generate a reduced Poisson data,
Gaussian noise statistics (PGStats) values for each prediction and return the median value.  
`pyxspec_test` uses PyXspec, which is slow, so it tries to leverage multiprocessing;
therefore, the more CPU cores, the faster this process will be.

The function takes either an array of parameters or the path to the parameters file.
The function will create a `.csv` file that will have
the spectrum name/number, predicted parameters and PGStat. 
The directory location is specified in
`spectrum-fit`&rarr;`output`&rarr;`worker-directory`

**Example code**:

```python
from fspnet.utils.training import pyxspec_test
from fspnet.spectrum_fit import predict_parameters

# Generate parameter predictions
predict_parameters(config=config)

# Individual results will be saved to '../data/worker/Encoder_output.csv
pyxspec_test(
    config['output']['worker-directory'],
    config['output']['parameter-predictions-path'],
    cpus=cpus, 
    job_name='Encoder_output',
)
```