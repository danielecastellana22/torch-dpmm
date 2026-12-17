import numpy as np
import torch as th

__all__ = ['EPS', 'LOG_2', 'LOG_PI', 'LOG_2PI', 'PI', 'DTYPE']

# every parameter, buffer and input of the models is float32, whatever torch's default dtype is (also faster on GPU)
DTYPE = th.float32

EPS = 10**-6
LOG_2 = np.log(2)
LOG_PI = np.log(np.pi)
LOG_2PI = np.log(2) + np.log(np.pi)
PI = np.pi