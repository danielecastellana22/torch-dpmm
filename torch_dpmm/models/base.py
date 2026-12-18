from typing import Type
import warnings
import weakref
import torch as th
import torch.nn as nn
from torch_dpmm.utils.misc import log_normalise
from torch_dpmm.bayesian_distributions import BayesianDistribution, CategoricalSBP
from torch.autograd.function import once_differentiable
from torch.autograd import Function
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch_dpmm.utils.constants import DTYPE, SUPPORTED_DTYPES
import torch_dpmm


def _is_plain_sgd(optimizer, group):
    return (type(optimizer) is th.optim.SGD and group.get('momentum', 0) == 0 and group.get('weight_decay', 0) == 0
            and not group.get('nesterov', False) and not group.get('maximize', False))


# optimisers already checked, so each one is checked (and warns) only once
_checked_optimizers = weakref.WeakSet()


def _check_optimizer_hook(optimizer, args, kwargs):
    """
    Global optimiser step pre-hook: warns when the variational parameters of a DPMM are updated by anything other
    than plain SGD. Their gradient is a natural gradient, and only a plain SGD step turns it into the variational
    update eta <- (1 - lr) * eta + lr * eta_hat.
    """
    if optimizer in _checked_optimizers:
        return
    _checked_optimizers.add(optimizer)
    for group in optimizer.param_groups:
        if any(getattr(p, '_is_dpmm_var_eta', False) for p in group['params']) and not _is_plain_sgd(optimizer, group):
            warnings.warn(
                f'The variational parameters of a DPMM are optimised with {type(optimizer).__name__} '
                f'(momentum={group.get("momentum")}, weight_decay={group.get("weight_decay")}, '
                f'nesterov={group.get("nesterov")}, maximize={group.get("maximize")}). Their gradient is a natural '
                'gradient: only plain SGD (no momentum, no weight decay, no nesterov, no maximize) gives the '
                'variational update. Use th.optim.SGD(model.parameters(), lr) with 0 < lr <= 1.',
                UserWarning, stacklevel=3)
            return


register_optimizer_step_pre_hook(_check_optimizer_hook)


class DPMMFunction(Function):
    """
    Implements the necessary functions for the Variational Inference (VI) update of
    a Dirichlet Process Mixture Model (DPMM).

    This class overrides PyTorch's autograd capabilities to perform the classical variational parameters update.
    During the forward pass, it computes the ELBO of the data, and all the sufficient statistics.
    Conversely, in the backward-pass, it applies the variational parameters update formula by using the sufficient statistics.

    The class works with different emission distribution.

    Minibatch training (Stochastic Variational Inference): `scale` is dataset_size / batch_size. The sufficient
    statistics of the batch and the data terms of the ELBO are multiplied by it, so that each batch gives an
    unbiased estimate of the full-dataset quantities. With full-batch training `scale` is 1.

    The gradient returned by backward is a natural gradient: an SGD step with learning rate lr performs the SVI
    update eta <- (1 - lr) * eta + lr * eta_hat. Only plain SGD (no momentum, no weight decay) preserves this.

    `ref` is the reference frame of the emission parameters (K x D, see BayesianDistribution._has_location), or None
    for the origin: the emission eta (variational and prior) are the natural parameters of the distribution of
    (mu - ref), and the sufficient statistics are computed on x - ref. The update is linear in eta within the frame.

    Attributes:
        None
    """
    @staticmethod
    def forward(ctx, data, emission_distr_class, prior_eta, scale, ref, *var_eta):
        mix_weights_prior_eta, emission_prior_eta = prior_eta[:2], prior_eta[2:]
        mix_weights_var_eta, emission_var_eta = var_eta[:2], var_eta[2:]
        pi_contribution = CategoricalSBP.expected_log_params(mix_weights_var_eta)[0]
        data_contribution = emission_distr_class.expected_data_loglikelihood(data, emission_var_eta, ref)

        log_unnorm_r = pi_contribution.unsqueeze(0) + data_contribution
        log_r, log_Z = log_normalise(log_unnorm_r)
        r = th.exp(log_r)

        # compute the elbo: the terms that depend on the data are rescaled to the full dataset
        data_terms = ((r * data_contribution).sum()
                      # KL(q(z) || p(z)) where z is the cluster assignment
                      + (r.sum(0) * pi_contribution).sum() - (r * log_r).sum())
        elbo = (scale * data_terms
                - CategoricalSBP.kl_div(mix_weights_var_eta, mix_weights_prior_eta).sum()
                - emission_distr_class.kl_div(emission_var_eta, emission_prior_eta).sum())

        ctx.save_for_backward(r, data, *var_eta)
        ctx.emission_distr_class = emission_distr_class
        ctx.prior_eta = prior_eta
        ctx.scale = scale
        ctx.ref = None if ref is None else ref.clone()

        # normalise by the number of elements of the whole dataset
        return r, -elbo / (scale * th.numel(data)), log_Z

    @staticmethod
    @once_differentiable
    def backward(ctx, pi_grad, elbo_grad, log_Z_grad):
        emission_distr_class = ctx.emission_distr_class
        prior_eta = ctx.prior_eta
        r, data, *var_eta = ctx.saved_tensors

        var_eta_suff_stasts = CategoricalSBP.compute_posterior_suff_stats(r) + \
                              emission_distr_class.compute_posterior_suff_stats(r, data, ctx.ref)

        var_eta_updates = [prior_eta[i] + ctx.scale * var_eta_suff_stasts[i] for i in range(len(prior_eta))]

        # read the flag at call time, so that set_debug_mode() works whenever it is called
        if torch_dpmm._DEBUG_MODE:
            K, D = r.shape[-1], data.shape[-1]
            sbp_updates = var_eta_updates[:2]
            emiss_updates = var_eta_updates[2:]
            CategoricalSBP.validate_common_params(K, D, CategoricalSBP.natural_to_common(sbp_updates), data.dtype)
            emission_distr_class.validate_common_params(K, D, emission_distr_class.natural_to_common(emiss_updates),
                                                        data.dtype)

        # The natural gradient is the difference between the current value and the new one
        # We also consider elbo_grad to mimic the backpropagation. It should be always 1.
        var_eta_grads = [(var_eta[i] - var_eta_updates[i]) * elbo_grad for i in range(len(var_eta))]

        # there is no gradient for the data x, the emission class, the prior, the scale and the reference frame
        return (None, None, None, None, None) + tuple(var_eta_grads)


class DPMM(nn.Module):
    """
    Implementation of a Dirichlet Process Mixture Model (DPMM) in a PyTorch framework.

    This class leverages Bayesian distributions and stick-breaking processes for
    defining mixture models. It manages priors for both mixture weights and emissions
    by allowing EM-like updates using variational inference. Meant to be subclassed
    for specific emission distributions.

    Attributes:
        K (int): Number of mixture components.
        D (int): Size of output vector.
        emission_distr_class (Type[BayesianDistribution]): Class of the emission distribution.
        mix_weights_var_eta (list[nn.Parameter]): Variational parameters for mixture weights.
        emission_var_eta (list[nn.Parameter]): Variational parameters for emission distribution.
    """
    def __init__(self, K, D, alphaDP,
                 emission_distr_class: Type[BayesianDistribution], emission_prior_theta: list[th.Tensor],
                 dtype: th.dtype = DTYPE):
        """
        Initializes an instance of the class with specified parameters for a Bayesian mixture model.

        This initializer sets up the number of components (K), the size of the output vector (D), and
        configures the specified Bayesian emission distribution. It also initializes the prior and
        variational parameters for both the mixture weights and the emission distributions, ensuring
        compatibility and proper parameterization based on the given prior natural parameters.

        Attributes:
        K: int
            The number of mixture components in the model.
        D: int
            The dimensionality of the output vector.
        emission_distr_class: Type[BayesianDistribution]
            The class representing the Bayesian emission distribution.
        emission_prior_theta: list[th.Tensor]
            The prior natural parameters for the emission distribution.

        Parameters:
        K: int
            Number of mixture components.
        D: int
            Dimensionality of the output vector.
        alphaDP: float
            Concentration parameter for the Dirichlet Process.
        emission_distr_class: Type[BayesianDistribution]
            Class representing the emission distribution, which needs to come with required methods
            for parameter validation and transformation.
        emission_prior_theta: list[th.Tensor]
            List of tensors representing the prior common parameters for the emission distributions.
        dtype: th.dtype
            float32 (default) or float64: dtype of the parameters, of the buffers and of the computations.

        Raises:
        TypeError: If emission_distr_class is not a subclass of BayesianDistribution.
        ValueError: If any parameter does not meet the expected requirements by the Bayesian structures
            or validation methods.
        """
        super().__init__()
        if dtype not in SUPPORTED_DTYPES:
            raise TypeError(f'dtype must be th.float32 or th.float64, got {dtype}.')

        self.K = K  # number of mixture components
        self.D = D  # size of output vector
        self.emission_distr_class = emission_distr_class

        # store the prior nat params of the mixture weights and create the variational parameters
        mix_weights_prior_theta = CategoricalSBP.validate_common_params(K, D, [1, alphaDP], dtype)
        self.mix_weights_var_eta = []
        for i, p in enumerate(CategoricalSBP.common_to_natural(mix_weights_prior_theta)):
            b_name = f'mix_prior_eta_{i}'
            p_name = f'mix_var_eta_{i}'
            self.register_buffer(b_name, p.contiguous())
            self.register_parameter(p_name, self._new_var_eta(p))
            self.mix_weights_var_eta.append(self.get_parameter(p_name))

        emission_prior_theta = emission_distr_class.validate_common_params(K, D, emission_prior_theta, dtype)
        self.emission_var_eta = []
        for i, p in enumerate(emission_distr_class.common_to_natural(emission_prior_theta)):
            b_name = f'emission_prior_eta_{i}'
            p_name = f'emission_var_eta_{i}'
            self.register_buffer(b_name, p.contiguous())
            self.register_parameter(p_name, self._new_var_eta(p))
            self.emission_var_eta.append(self.get_parameter(p_name))

        # reference frame of the emission parameters (see BayesianDistribution._has_location): the variational eta
        # are measured from emission_ref, moved to the mean of each component at every forward. The prior buffers
        # stay in the origin frame and are moved to emission_ref when needed.
        has_location = emission_distr_class._has_location
        self.register_buffer('emission_ref', th.zeros(K, D, dtype=dtype) if has_location else None)
            
    @property
    def dtype(self) -> th.dtype:
        """The dtype the model works in (th.float32 or th.float64): of its parameters, buffers and computations."""
        return self.mix_weights_var_eta[0].dtype

    def _check_dtype(self):
        # the model works in float32 or float64: model.double() and model.float() switch between them, other dtypes
        # (model.half(), model.to(th.bfloat16), ...) are not supported
        dtypes = {t.dtype for t in list(self.parameters()) + list(self.buffers())}
        if len(dtypes) != 1 or not dtypes <= set(SUPPORTED_DTYPES):
            raise TypeError(f'{type(self).__name__} works in th.float32 or th.float64, but its parameters are '
                            f'{", ".join(str(d) for d in sorted(dtypes, key=str))} (e.g. after model.half()). '
                            f'Convert it with model.float() or model.double(); the input data can have any dtype.')

    @staticmethod
    def _new_var_eta(prior_eta_i):
        p = nn.Parameter(th.empty_like(prior_eta_i))
        # marks the parameter for the optimiser check (see _check_optimizer_hook)
        p._is_dpmm_var_eta = True
        return p

    @property
    def mix_weights_prior_eta(self):
        """
        Fetches the prior distribution values for mixture weights.

        This property retrieves a list of prior distribution parameters (eta) for
        the mixture weights. The values are obtained from buffers named
        `mix_prior_eta_<index>`, where `<index>` corresponds to each component
        index in the mixture model. These buffers are expected to store the
        previously defined or updated parameters for the mixture weights prior.

        Returns
        -------
        list
            A list of prior distribution parameters (eta) for the mixture weights.
        """
        return [self.get_buffer(f'mix_prior_eta_{i}') for i in range(len(self.mix_weights_var_eta))]

    @property
    def emission_prior_eta(self):
        """The natural parameters of the emission prior, in the origin frame."""
        return [self.get_buffer(f'emission_prior_eta_{i}') for i in range(len(self.emission_var_eta))]

    def _emission_prior_eta_in_frame(self):
        # the prior in the frame of the variational parameters
        if self.emission_ref is None:
            return self.emission_prior_eta
        return self.emission_distr_class.change_frame(self.emission_prior_eta, self.emission_ref)

    @th.no_grad()
    def _recentre(self):
        """
        Moves the reference frame of each component to its current mean, so that the natural parameters stay small
        (eta_1 = 0 and eta_3 = B for a NIW). q does not change, only its coordinates. Done at every forward: the
        update of the following optimiser step is then computed and applied in the same frame.
        """
        if self.emission_ref is None:
            return
        cls = self.emission_distr_class
        theta = cls._exp_distr_class.natural_to_common(list(self.emission_var_eta))
        delta = theta[0]
        if not th.any(delta != 0):
            # already centred (no update since the last forward): leave the parameters untouched, so that the
            # tensors saved by a previous forward stay valid for its backward
            return
        self.emission_ref += delta
        theta[0] = th.zeros_like(delta)
        for p, v in zip(self.emission_var_eta, cls._exp_distr_class.common_to_natural(theta)):
            p.copy_(v)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before the reference frame (v0.0.7 and older) have no emission_ref: their parameters are
        # in the origin frame
        key = prefix + 'emission_ref'
        if self.emission_ref is not None and key not in state_dict:
            state_dict[key] = th.zeros_like(self.emission_ref)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x, dataset_size=None):
        """
        Computes the cluster assignments and the loss (negative ELBO) of the data x.

        Calling backward() on the loss stores in the .grad of each variational parameter its natural gradient:
        a plain SGD step (no momentum, no weight decay) then performs the variational update. Any other optimiser
        raises a warning at its first step.

        x is converted to the dtype of the model (float32 unless it was built with dtype=th.float64).

        Parameters:
        x: tensor of shape N x D, the data (or a minibatch of it).
        dataset_size: number of samples of the whole dataset, when x is a minibatch of it (Stochastic Variational
          Inference). The sufficient statistics of x are rescaled by dataset_size / N. Defaults to N, i.e.
          full-batch training.

        Returns:
        A tuple (r, loss, log_Z): the responsibilities r (N x K), the negative ELBO normalised by the number of
        elements of the whole dataset (dataset_size x D), and the log normaliser of the assignments (N).
        """
        self._check_dtype()
        x = x.to(self.dtype)
        self._recentre()
        scale = 1.0 if dataset_size is None else dataset_size / x.shape[0]
        return DPMMFunction.apply(x, self.emission_distr_class,
                                  self.mix_weights_prior_eta + self._emission_prior_eta_in_frame(),  # concatenate
                                  scale, self.emission_ref,
                                  *(self.mix_weights_var_eta + self.emission_var_eta))  # concatenate the eta lists

    def init_var_params(self, x=None, mask=None, mix_init_theta=None, emission_init_theta=None):
        """
        Initializes variational parameters with optional initial values.

        This method sets the initial values for the variational parameters of the
        mixture model and emission distributions. It allows optional initial
        values for the mixture weights and emission distributions. If no
        initial values are provided, default values or computed values are
        assigned to the variational parameters.

        Parameters:
            x: Optional[torch.Tensor]
                Data tensor used for initializing emission variational parameters,
                if emission_init_theta is not provided.
            mask: Optional[torch.BoolTensor]
                Boolean tensor indicating which components are valid or active.
                Defaults to all components being valid.
            mix_init_theta: Optional[Any]
                Common parameter for initializing the mixture weights in natural
                parameter space.
            emission_init_theta: Optional[Any]
                Common parameter for initializing the emission distributions in natural
                parameter space.

        Raises:
            ValueError: If input parameters fail validation checks in the respective
                        distribution classes.
        """
        self._check_dtype()
        if x is not None:
            x = x.to(self.dtype)
        if mask is None:
            mask = th.ones(self.K, dtype=th.bool, device=self.mix_weights_var_eta[0].device)

        K = th.sum(mask)
        mix_init_eta = None
        if mix_init_theta is not None:
            mix_init_theta = CategoricalSBP.validate_common_params(K, self.D, mix_init_theta, self.dtype)
            mix_init_eta = CategoricalSBP.common_to_natural(mix_init_theta)

        for i, p in enumerate(self.mix_weights_var_eta):
            if mix_init_eta is not None:
                p.data[mask] = mix_init_eta[i]
            else:
                p.data[mask] = 1

        if emission_init_theta is not None:
            emission_init_theta = self.emission_distr_class.validate_common_params(K, self.D, emission_init_theta,
                                                                                    self.dtype)
        else:
            emission_init_theta = self._get_init_vals_emission_var_theta(x, mask)
        emission_init_theta = list(emission_init_theta)

        if self.emission_ref is not None:
            # each initialised component starts in its own frame, centred on its initial mean
            self.emission_ref[mask] = emission_init_theta[0].to(self.emission_ref)
            emission_init_theta[0] = th.zeros_like(emission_init_theta[0])
        emission_init_eta = self.emission_distr_class.common_to_natural(emission_init_theta)

        for i, p in enumerate(self.emission_var_eta):
            p.data[mask] = emission_init_eta[i]

    def _get_init_vals_emission_var_theta(self, x, mask):
        """
        Initial values of the emission variational parameters, in their common parametrisation (the location, if
        any, in the origin frame), for the components in mask.

        This method calculates initialization values using provided data and mask inputs.

        Raises
        ------
        NotImplementedError
            Indicates that this method must be implemented in subclasses.
        """
        raise NotImplementedError('This should be implmented in the sublcasses!')

    @th.no_grad()
    def get_var_params(self):
        """
        Returns the variational parameters of the model in their common (non-natural) parameterization
        by converting the stored natural parameters. This method utilizes the natural-to-common parameter
        transformation functions defined within the relevant classes.

        Returns:
            Generator: A generator that yields the detached variational parameters in their common
            parameterization.
        """
        emission_params = self.emission_distr_class.natural_to_common(self.emission_var_eta)
        if self.emission_ref is not None:
            emission_params[0] = self.emission_ref + emission_params[0]
        params = CategoricalSBP.natural_to_common(self.mix_weights_var_eta) + emission_params

        return (p.detach() for p in params)

    @th.no_grad()
    def get_num_active_components(self, threshold=0.01):
        """
        Computes the number of active components in a categorical mixture model.

        The function calculates the expected parameters of the mixture weights using
        the Stick-breaking Process (SBP) and counts the number of components that
        have an expected probability greater than `threshold`. It is intended to provide a
        measure of the significant or active components in the mixture.

        Parameters
        ----------
        threshold : float
            Minimum expected weight of an active component (default 0.01).

        Returns
        -------
        int
            The number of active components in the mixture model.
        """
        r = CategoricalSBP.expected_params(self.mix_weights_var_eta)[0]
        return th.sum(r > threshold).item()

    @th.no_grad()
    def get_expected_params(self):
        """
        Fetches the expected parameters for the distributions.

        This function retrieves the expected parameters for the mixing weights
        and emission distributions using the specified internal variables.
        The resulting values are detached from the computation graph.

        Returns:
            tuple: A tuple containing two elements:
                - A tensor representing the detached expected parameters for
                  the mixing weights.
                - A list of tensors representing the detached expected parameters
                  for the emission distributions.
        """
        r = CategoricalSBP.expected_params(self.mix_weights_var_eta)[0].detach()
        expected_emission_params = [v.detach() for v in self.emission_distr_class.expected_params(self.emission_var_eta)]
        if self.emission_ref is not None:
            # the expected location is measured from the reference frame
            expected_emission_params[0] = self.emission_ref + expected_emission_params[0]

        return r, expected_emission_params

