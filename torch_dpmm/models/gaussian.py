import torch as th
from .base import DPMM
from torch_dpmm.bayesian_distributions import FullNormalINIW, DiagonalNormalNIW, SingleNormalNIW, UnitNormalSpherical
from sklearn.cluster import kmeans_plusplus
from torch_dpmm.utils.constants import DTYPE


__all__ = ['FullGaussianDPMM', 'DiagonalGaussianDPMM', 'UnitGaussianDPMM', 'IsotropicGaussianDPMM']


def _get_gaussian_init_vals(x, D, mask, dtype, v_c=None, v_n=None):
    """
    Computes initial values for a Gaussian mixture model's parameters, such as
    tau (cluster means), c, B (cluster variances), and n, based on the given
    inputs and initialization method.

    Parameters:
    x: Optional[torch.Tensor]
        Input tensor representing the data points. If provided, it will be used
        to calculate initialization values.
    D: int
        Dimensionality of the input data.
    mask: torch.Tensor
        Binary mask tensor indicating which clusters to initialize. Its sum
        represents the number of clusters to initialize.
    dtype: torch.dtype
        The dtype of the model (float32 or float64).
    v_c: Optional[int]
        Value used for initializing c. Defaults to 1.
    v_n: Optional[int]
        Value used for initializing n. Defaults to D + 2.

    Raises:
    ValueError
        If the mask sum indicates that there are no clusters to initialize.

    Returns:
    tuple
        A tuple containing:
        - tau (torch.Tensor): Initialized cluster means with shape [K_to_init, D].
        - c (torch.Tensor): Initialized values for parameter c for each cluster.
        - B (torch.Tensor): Initialized cluster variance scalar.
        - n (torch.Tensor): Initialized values for parameter n for each cluster.
    """
    if v_c is None:
        v_c = 1

    if v_n is None:
        v_n = D+2

    K_to_init = th.sum(mask).item()
    if K_to_init == 0:
        raise ValueError('There are no clusters to initialise!')

    # compute initialisation for tau
    if x is None:
        tau = th.zeros([K_to_init, D], dtype=dtype, device=mask.device)
    else:
        x_np = x.detach().cpu().numpy()
        # k-means++ draws its seed from torch's RNG, so th.manual_seed makes the initialisation reproducible
        seed = int(th.randint(0, 2 ** 31 - 1, (1,)).item())
        # initialisation makes the difference: we should cover the input space
        if x_np.shape[0] >= K_to_init:
            # there are enough sample to init all K_to_init clusters
            mean_np, _ = kmeans_plusplus(x_np, K_to_init, random_state=seed)
            tau = th.tensor(mean_np, dtype=dtype, device=mask.device)
        else:
            # there are few samples
            to_init = x_np.shape[0]
            mean_np, _ = kmeans_plusplus(x_np, to_init, random_state=seed)
            tau = th.zeros([K_to_init, D], dtype=dtype, device=mask.device)
            tau[:to_init] = th.tensor(mean_np, dtype=dtype, device=mask.device)

    # compute initialisation for B: the variance of x pooled over all its entries. Together with n = D + 2 it gives
    # the expected precision (D + 2) / var(x): a wide start, so that the components compete and the extra ones are
    # pruned (narrower, data-driven starts split the true clusters; see todo.md)
    B = th.tensor(1.0, dtype=dtype, device=mask.device)
    if x is not None and x.numel() > 1:
        var_x = th.var(x.to(dtype))
        if var_x > 0:  # constant data: keep 1
            B = var_x.to(mask.device) * B

    # compute initialisation for c
    c = v_c * th.ones([K_to_init], dtype=dtype, device=mask.device)

    # compute initialisation for n
    n = v_n * th.ones([K_to_init], dtype=dtype, device=mask.device)

    return tau, c, B, n


def _check_strength(var_prior_strength):
    if not th.all(th.as_tensor(var_prior_strength) > 0):
        raise ValueError(f'var_prior_strength must be positive, got {var_prior_strength}.')


def _as_tensor(var_prior):
    # lists and arrays become tensors (a list times a number would repeat the list instead of scaling it); float64, so
    # that a float64 model gets the prior at full precision (the validation converts it to the dtype of the model)
    return var_prior if isinstance(var_prior, th.Tensor) else th.as_tensor(var_prior, dtype=th.float64)


# From the interpretable prior to the common params of the NIW priors. For every model:
#   mu0 = mu_prior, lambda = mu_prior_strength (mu | Sigma ~ N(mu0, Sigma / lambda)),
#   E[Sigma] = var_prior and E[Sigma_dd]^2 / Var(Sigma_dd) = var_prior_strength (the relative precision kappa of
#   the covariance around its mean: its standard deviation is var_prior / sqrt(kappa)).
# Every kappa > 0 gives a valid prior with finite mean and variance.

def _to_full_common_params(D, mu_prior, mu_prior_strength, var_prior, var_prior_strength):
    # Sigma ~ IW(Phi, nu): E[Sigma] = Phi / (nu - D - 1), Var(Sigma_dd) = 2 E[Sigma_dd]^2 / (nu - D - 3)
    _check_strength(var_prior_strength)
    kappa = var_prior_strength
    nu = 2 * kappa + D + 3
    Phi = _as_tensor(var_prior) * (2 * kappa + 2)
    return mu_prior, mu_prior_strength, Phi, nu


def _to_diagonal_common_params(D, mu_prior, mu_prior_strength, var_prior, var_prior_strength):
    # s_d ~ IG(nu / 2, Phi_d / 2), shape a = nu / 2: E[s_d] = Phi_d / (nu - 2), Var(s_d) = E[s_d]^2 / (a - 2)
    _check_strength(var_prior_strength)
    kappa = var_prior_strength
    nu = 2 * kappa + 4
    Phi = _as_tensor(var_prior) * (2 * kappa + 2)
    return mu_prior, mu_prior_strength, Phi, nu


def _to_isotropic_common_params(D, mu_prior, mu_prior_strength, var_prior, var_prior_strength):
    # s ~ IG(D nu / 2, D p / 2) (per-dimension units, see SingleNIW), shape a = D nu / 2:
    # E[s] = p / (nu - 2 / D), Var(s) = E[s]^2 / (a - 2)
    _check_strength(var_prior_strength)
    kappa = var_prior_strength
    nu = (2 * kappa + 4) / D
    p = _as_tensor(var_prior) * (2 * kappa + 2) / D
    return mu_prior, mu_prior_strength, p, nu




class FullGaussianDPMM(DPMM):
    """
    Represents a Gaussian Dirichlet Process Mixture Model (DPMM) with full covariance
    matrices.

    This class extends the base DPMM class and is specifically designed for use with Gaussian
    distributions possessing full covariance matrices. It allows the initialization of the
    model's hyperparameters and provides methods to handle parameters associated with
    the emission distributions. The model is commonly used for clustering and density
    estimation tasks when the data is expected to follow a Gaussian distribution.

    Attributes:
        K (int): The number of mixture components.
        D (int): The dimensionality of the data.
        alphaDP (float): The concentration parameter of the Dirichlet Process.
    """

    def __init__(self, K, D, alphaDP, mu_prior, mu_prior_strength, var_prior, var_prior_strength,
                 dtype=DTYPE):
        """
        Initializes an instance of the FullGaussianDPMM class.

        This constructor sets up a Bayesian nonparametric model using a Dirichlet Process with a Gaussian
        likelihood and an inverse Wishart prior. It prepares the prior parameters based on the provided
        information and initializes the variational parameters for inference.

        Parameters:
            K (int): Number of clusters to use (truncation level for DP).
            D (int): Dimensionality of the data.
            alphaDP (float): Concentration parameter for the Dirichlet Process.
            mu_prior (Union[float, array-like]): Prior mean of the cluster means (D).
            mu_prior_strength (float): Precision of the cluster means around mu_prior, relative to their covariance:
                mu | Sigma ~ N(mu_prior, Sigma / mu_prior_strength).
            var_prior (Union[float, array-like]): Expected covariance matrix E[Sigma] (a scalar is var_prior * I).
            var_prior_strength (float): Relative precision of Sigma around its mean, > 0:
                E[Sigma_dd]^2 / Var(Sigma_dd). Its standard deviation is var_prior / sqrt(var_prior_strength).
            dtype (th.dtype): float32 (default) or float64. float64 is slower, but needed for large datasets: the
                natural parameters accumulate the statistics of all the samples and lose precision in float32.
        """
        mu0, lam, Phi, nu = _to_full_common_params(D, mu_prior, mu_prior_strength, var_prior, var_prior_strength)
        super(FullGaussianDPMM, self).__init__(K, D, alphaDP, FullNormalINIW, [mu0, lam, Phi, nu], dtype)
        self.init_var_params()

    def _get_init_vals_emission_var_eta(self, x: th.Tensor | None, mask):
        tau, c, B, n = _get_gaussian_init_vals(x, self.D, mask, self.dtype)
        B = th.diag_embed(B*th.ones_like(tau))
        return self.emission_distr_class.common_to_natural([tau, c, B, n])


class DiagonalGaussianDPMM(DPMM):
    """
    Represents a Dirichlet Process Mixture Model with diagonal Gaussian components.

    Detailed description of the class, its purpose, and usage.
    The DiagonalGaussianDPMM class is specifically designed to model data using
    diagonal Gaussian distributions as the components within a Dirichlet Process
    framework. The class supports initialization with specified hyperparameters
    and prior distributions for flexibility in various applications.

    Attributes:
        K (int): Number of components for the initialization of the model.
        D (int): Dimensionality of the data.
        alphaDP (float): Concentration parameter for the Dirichlet Process.
    """
    def __init__(self, K, D, alphaDP, mu_prior, mu_prior_strength, var_prior, var_prior_strength,
                 dtype=DTYPE):
        """
        Initializes a DiagonalGaussianDPMM class instance.

        The DiagonalGaussianDPMM class represents a Dirichlet Process Mixture Model
        with diagonal Gaussian components. The initialization incorporates prior
        distributions and hyperparameters for the model.

        Parameters:
            K (int): Number of components for the initialization of the model.
            D (int): Dimensionality of the data.
            alphaDP (float): Concentration parameter for the Dirichlet Process.
            mu_prior (float or array): Prior mean of the cluster means (D).
            mu_prior_strength (float): Precision of the cluster means around mu_prior, relative to their variances:
                mu_d | s_d ~ N(mu_prior_d, s_d / mu_prior_strength).
            var_prior (float or array): Expected variance of each dimension E[s_d] (a scalar or D values).
            var_prior_strength (float): Relative precision of each s_d around its mean, > 0: E[s_d]^2 / Var(s_d).
                Its standard deviation is var_prior / sqrt(var_prior_strength).
            dtype (th.dtype): float32 (default) or float64. float64 is slower, but needed for large datasets: the
                natural parameters accumulate the statistics of all the samples and lose precision in float32.
        """
        mu0, lam, Phi, nu = _to_diagonal_common_params(D, mu_prior, mu_prior_strength, var_prior,
                                                       var_prior_strength)
        super(DiagonalGaussianDPMM, self).__init__(K, D, alphaDP, DiagonalNormalNIW, [mu0, lam, Phi, nu], dtype)
        self.init_var_params()

    def _get_init_vals_emission_var_eta(self, x: th.Tensor = None, mask=None):
        tau, c, B, n = _get_gaussian_init_vals(x, self.D, mask, self.dtype)
        B = B*th.ones_like(tau)
        return self.emission_distr_class.common_to_natural([tau, c, B, n])


class IsotropicGaussianDPMM(DPMM):
    """
    Represents a Dirichlet Process Mixture Model (DPMM) with Isotropic Gaussian components.

    This class implements a Dirichlet Process Mixture Model where the data distribution in each cluster is modeled
    by a Gaussian distribution. The model uses a Normal-Inverse-Wishart prior for the emission distribution's sufficient
    statistics. It extends the base DPMM class and initializes its parameters and hyperparameters according to
    the provided prior specifications.

    Attributes:
        K (int): Number of initial clusters in the mixture model.
        D (int): Dimensionality of the data points.
        alphaDP (float): Concentration parameter for the Dirichlet Process.
        emission_distr_class (type): The type class describing the emission model distribution.
    """
    def __init__(self, K, D, alphaDP, mu_prior, mu_prior_strength, var_prior, var_prior_strength,
                 dtype=DTYPE):
        """
        Initializes a Single-Gaussian Dirichlet Process Mixture Model (DPMM) with specified parameters.

        Parameters:
        K : int
            The number of components in the mixture model.
        D : int
            The dimensionality of the data.
        alphaDP : float
            The concentration parameter of the Dirichlet Process.
        mu_prior : float or list[float]
            Prior mean of the cluster means (D).
        mu_prior_strength : float
            Precision of the cluster means around mu_prior, relative to their variance:
            mu | s ~ N(mu_prior, s / mu_prior_strength I).
        var_prior : float
            Expected variance E[s] of the covariance s I.
        var_prior_strength : float
            Relative precision of s around its mean, > 0: E[s]^2 / Var(s). Its standard deviation is
            var_prior / sqrt(var_prior_strength).
        dtype : th.dtype
            float32 (default) or float64. float64 is slower, but needed for large datasets: the natural parameters
            accumulate the statistics of all the samples and lose precision in float32.

        Raises:
        TypeError
            If the provided parameters do not match expected types.
        ValueError
            If invalid parameter values are supplied, such as negative strengths or mismatched dimensions
            for mu_prior or var_prior.

        """
        mu0, lam, p, nu = _to_isotropic_common_params(D, mu_prior, mu_prior_strength, var_prior, var_prior_strength)
        super(IsotropicGaussianDPMM, self).__init__(K, D, alphaDP, SingleNormalNIW, [mu0, lam, p, nu], dtype)
        self.init_var_params()

    def _get_init_vals_emission_var_eta(self, x: th.Tensor | None, mask):
        tau, c, B, n = _get_gaussian_init_vals(x, self.D, mask, self.dtype)
        B = B * th.ones_like(c)
        return self.emission_distr_class.common_to_natural([tau, c, B, n])


class UnitGaussianDPMM(DPMM):
    """
    Represents a Dirichlet Process Mixture Model (DPMM) with unitary Gaussian components,
    i.e., Gaussian with identity covariance matrix.


    A specialized version of the Dirichlet Process Mixture Model (DPMM) where
    the emission distributions are unit Gaussian distributions. The unit Gaussian
    distributions are parameterized using natural parameters, and the model supports
    mean and variance initialization based on data. This class extends the base
    DPMM class by defining specific settings for Gaussian emissions and their
    corresponding natural parameter initialization.

    Attributes:
        None
    """
    def __init__(self, K, D, alphaDP, mu_prior, mu_prior_strength, dtype=DTYPE):
        """
        Initialize a UnitGaussianDPMM instance.

        This constructor initializes a Dirichlet Process Mixture Model (DPMM) with
        Gaussian components assuming a spherical covariance structure. The parameters
        provided define the prior for the Gaussian components and control the overall
        DPMM structure.

        Parameters:
        K : int
            Number of initial clusters.
        D : int
            Dimensionality of the data.
        alphaDP : float
            Concentration parameter for the Dirichlet Process.
        mu_prior : float
            Mean of the Gaussian prior distribution.
        mu_prior_strength : float
            Strength (precision) of the Gaussian prior.
        dtype : th.dtype
            float32 (default) or float64.

        Raises:
            No explicit errors are raised by this method directly.
        """
        mu0, lam = mu_prior, mu_prior_strength
        super(UnitGaussianDPMM, self).__init__(K, D, alphaDP, UnitNormalSpherical, [mu0, lam], dtype)
        self.init_var_params()

    def _get_init_vals_emission_var_eta(self, x: th.Tensor | None, mask):
        tau, c, _, _ = _get_gaussian_init_vals(x, self.D, mask, self.dtype)
        return self.emission_distr_class.common_to_natural([tau, c])