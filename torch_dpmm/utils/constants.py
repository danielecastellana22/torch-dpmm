import numpy as np
import torch as th

__all__ = ['EPS', 'LOG_2', 'LOG_PI', 'LOG_2PI', 'PI', 'DTYPE', 'SUPPORTED_DTYPES']

# default dtype of the models: every parameter, buffer and input is float32, whatever torch's default dtype is (also
# faster on GPU). A model can be built in float64 instead (dtype argument): it is slower, but the natural parameters of
# the Gaussian models lose much less precision on large datasets (see todo.md).
DTYPE = th.float32
SUPPORTED_DTYPES = (th.float32, th.float64)

EPS = 10**-6
LOG_2 = np.log(2)
LOG_PI = np.log(np.pi)
LOG_2PI = np.log(2) + np.log(np.pi)
PI = np.pi