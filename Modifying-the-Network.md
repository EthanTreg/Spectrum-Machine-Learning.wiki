The code is designed to try and be as general as possible;
therefore, it should be very easy to change the architecture.  

# Manually Configuring the Network

The architecture for the decoder and encoder are under the `network_configs` directory
and are saved as `.json` files.  

**File Construction**  
The file is structured as a dictionary containing two subdirectories:
* `net`: Parameters for the network, currently only has one option,
  `dropout_prob`, which is the dropout probability
* `layers`: List of dictionaries containing information on each layer,
  where the first layer takes the input and the last layer produces the output

**Layer Compatibilities**  
`reshape` layers are required for changing from linear layers to other layer types.  
Linear layers take inputs of dimension $N\times L$ (2D),
where $N$ is the batch size and $L$ is the length of the input.  
Other layer types take input of $N\times C\times L$ (3D), where $C$ is the number of channels.  
The input and output of the network are also 2D.

Going from 2D to 3D can be done by using `reshape` with `output = [1, -1]`.  
Going from 3D to 2D, `reshape` will use `output = [-1]`

**Layer Types**  
`layers` has several options, each with their own options:
* `linear`: Linear with SELU:
    * `factor`: optional float, _output size_ = `factor` $\times$ _network output size_,
      will be used if provided, else `features` will be used
    * `features`: optional integer, output size, won't be used if `factor` is provided
    * `dropout`: boolean = False, probability equals `dropout_prob`
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = True, if a SELU activation should be used
* `convolutional`: Convolution with padding using replicate and ELU:
    * `filters`: integer, number of convolutional filters
    * `dropout`: boolean = True, probability equals `dropout_prob`
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = True, if an ELU activation should be used
    * `kernel`: integer = 3, kernel size
    * `stride`: integer = 1, stride of the kernel
    * `padding`: integer or string = 'same',
      input padding, can an integer or _same_ where _same_ preserves the input shape
* `recurrent`: Recurrent layer with ELU:
    * `dropout`: boolean = True, probability equals `dropout_prob`, requires `layers` > 1
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = True, if an ELU activation should be used
    * `layers`: integer = 2, number of GRU layers
    * `filters`: integer = 1, number of output filters;
    * `method`: string = 'gru', type of recurrent layer, can be _gru_, _lstm_ or _rnn_
    * `bidirectional`: string = None,
      if a bidirectional GRU should be used and method for combining the two directions,
      can be _sum_, _mean_ or _concatenation_
* `conv_upscale`: Scales the layer input by two using convolution and pixel shuffle,
  uses stride of 1, same padding and no dropout, uses ELU
    * `filters`: integer, number of convolutional filters
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = true, ELU activation
    * `kernel`: integer = 3, kernel size
* `conv_transpose`: Scales the layer input by two using transpose convolution,
  uses kernel size of 2 and stride 2, uses ELU
    * `filters`: integer, number of convolutional filters
    * `dropout`: boolean = True, probability equals `dropout_prob`
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = True, if an ELU activation should be used
* `upsample`: Linear interpolation scales layer input by two
* `conv_depth_downscale`: Reduces $C$ to one, uses kernel size of 1, same padding and ELU
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = True, if an ELU activation should be used
* `conv_downscale`: Downscales the layer input by two through strided convolution,
  uses kernel size of 2, padding of 1 using replicate and stride 2, uses ELU
    * `filters`: integer, number of convolutional filters
    * `dropout`: boolean = True, probability equals `dropout_prob`
    * `batch_norm`: boolean = False, if batch normalisation should be used
    * `activation`: boolean = True, if an ELU activation should be used
* `pool`: Downscales the layer input by two using max pooling
* `reshape`: Reshapes the dimensions
    * `output`: tuple[integer] or tuple[integer, integer], dimensions of the output of the layer,
      ignoring the first dimension of $N$
* `sample`: Predicts the mean and standard deviation of a Gaussian distribution
  and randomly samples from it for a variational autoencoder
    * `factor`: optional float, _output size_ = `factor` $\times$ _network output size_,
      will be used if provided, else `features` will be used
    * `features`: optional integer, output size, won't be used if `factor` is provided
* `extract`: Extracts values from the previous layer to pass to the output
    * `number`: integer, number of values to extract from the previous layer
* `clone`: Clones a number of features from the previous layer
    * `number`: integer, number of values to clone from the previous layer
* `index`: Slices the output from the previous layer
    * `number`: integer, index slice number
    * `greater`: boolean = True, if slice should be values greater or less than _number_
* `concatenate`: Concatenates the previous layer with a specified layer
    * `layer`: integer, layer index to concatenate the previous layer with
* `shortcut`: Adds the previous layer with the specified layer
    * `layer`: integer, layer index to add to the previous layer
* `skip`: Passes the output from `layer` into the next layer
    * `layer`: integer, layer index to get the output from

# Optimising Hyperparameters using Optuna

Network optimisation using [Optuna](https://optuna.org/) has been implemented in an early state;
however, it is currently not very modular;
therefore, it will likely require extra work to make it compatible
with different optimisation methods.  
The script for network optimisation is `fspnet.network_optimizer`.  
It can save the optimisation progress
and produce several plots to visualise the optimal hyperparameters.

Currently, only changing the learning rate, number of convolutional filters
and convolutional layers in two parts in the network are supported.

The function `optimize_network` can be imported to integrate network optimisation.  
`optimize_network` returns a dictionary containing the parameters from the best trial.

Several parameters in the `network-optimizer` config file need configuring:
* `optimization` options:
    * `name`: _name of the network to optimize_
* `output` options:
    * `network-states-directory`: _path to the directory containing the network states_

**Example code**

```python
from fspnet.network_optimizer import optimize_network
from fspnet.spectrum_fit import initialization

loaders = initialization(...)[-2]

optimize_network(config, loaders)
```