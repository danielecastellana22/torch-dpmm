import torch as th
from .base import BayesianDistribution
from torch_dpmm.exp_family import Beta

__all__ = ['CategoricalSBP']


class CategoricalSBP(BayesianDistribution):
    r"""
    This class represent a Categorical distribution with a Stick Breaking Process as a prior.
    P(x | pi) = Cat(pi)
    Q(pi | u,v) = SBP(u,v)
    """
    _exp_distr_class = Beta

    @classmethod
    def expected_data_loglikelihood(cls, obs_data, eta):
        raise NotImplementedError('To be implemented!')

    @classmethod
    def expected_params(cls, eta: list[th.Tensor]) -> list[th.Tensor]:
        # the sticks v_k ~ Beta(u_k, v_k) are independent: E[pi_k] = E[v_k] prod_{j<k} E[1 - v_j]
        # (not exp(E[log pi_k]), which is lower, most of all for small components)
        u, v = cls.natural_to_common(eta)
        log_E_v = th.log(u) - th.log(u + v)
        log_E_one_minus_v = th.log(v) - th.log(u + v)
        return [th.exp(log_E_v + th.cumsum(log_E_one_minus_v, dim=0) - log_E_one_minus_v)]

    @classmethod
    def expected_log_params(cls, eta) -> list[th.Tensor]:
        exp_T_x = cls._exp_distr_class.expected_T_x(eta)
        expected_log_pi = exp_T_x[0]
        expected_log_one_minus_pi = th.cumsum(exp_T_x[1], dim=0) - exp_T_x[1]

        return [expected_log_pi + expected_log_one_minus_pi]

    @classmethod
    def compute_posterior_suff_stats(cls, assignments, obs_data=None) -> list[th.Tensor]:
        assert obs_data is None
        N_k = th.sum(assignments, dim=0)  # has shape K
        return [N_k, (th.sum(N_k) - th.cumsum(N_k, 0))]
