import torch as th
from .base import BayesianDistribution
from torch_dpmm.exp_family import FullNIW, DiagonalNIW, SingleNIW, SphericalNormal
from torch_dpmm.utils.constants import *
from torch_dpmm.utils.mat_utils import *


__all__ = ['FullNormalINIW', 'DiagonalNormalNIW', 'SingleNormalNIW', 'UnitNormalSpherical']


def _shifted_chunks(assignments, obs_data, ref, max_elements=2 ** 24):
    # yields (r^T, (x - ref)^T) for chunks of the data, of shapes K x 1 x chunk and K x D x chunk (samples last, as in
    # FullNormalINIW.expected_data_loglikelihood: faster reductions and batched products): the statistics are
    # accumulated on the data shifted to each component's frame (shifting the sums afterwards would bring the
    # cancellation back); chunks bound the memory to about max_elements entries
    BS, K = assignments.shape
    D = obs_data.shape[-1]
    chunk = max(1, max_elements // (K * D))
    for s in range(0, BS, chunk):
        yield assignments[s:s + chunk].T.unsqueeze(1), obs_data[s:s + chunk].T.unsqueeze(0) - ref.unsqueeze(-1)


def _shifted_suff_stats(assignments, obs_data, ref, second_moment):
    # N_k, sum_i r_ik d_ik and sum_i second_moment(r_ik d_ik, d_ik) with d_ik = x_i - ref_k, both K x D x chunk
    N_k = th.sum(assignments, dim=0)
    first, second = 0, 0
    for r, d in _shifted_chunks(assignments, obs_data, ref):
        rd = r * d
        first = first + rd.sum(-1)
        second = second + second_moment(rd, d)
    return N_k, first, second


def _expand_and_compute_diff(obs_data, tau, c, B, n):
    BS, D = obs_data.shape
    # do the broadcast to consider BS dimension
    diff = obs_data.unsqueeze(1) - tau.unsqueeze(0)  # has shape BS x K x D
    B = B.unsqueeze(0).expand((BS,) + B.shape)  # has shape BS x K x D x D
    n = n.unsqueeze(0)
    c = c.unsqueeze(0)
    return diff, c, B, n


class FullNormalINIW(BayesianDistribution):
    """
    This class represent a full multivariate normal with NormalInverseWishart distribution as a prior.
    P(x | mu, Sigma) = N(mu, Sigma)
    Q(mu, Sigma | mu0, lam, nu, Phi) = NIW(mu0, lam, nu, Phi)
    """

    _exp_distr_class = FullNIW
    _has_location = True

    @classmethod
    def expected_params(cls, eta: list[th.Tensor]) -> list[th.Tensor]:
        tau, c, B, n = cls.natural_to_common(eta)
        D = tau.shape[-1]
        exp_Sigma = B / (n - D - 1).view(-1, 1, 1)

        return [tau, exp_Sigma]

    @classmethod
    def compute_posterior_suff_stats(cls, assignments, obs_data, ref=None) -> list[th.Tensor]:
        if ref is not None:
            N_k, mean_obs_data, cov_obs_data = _shifted_suff_stats(
                assignments, obs_data, ref, lambda rd, d: rd @ d.mT)
            return [mean_obs_data, N_k, cov_obs_data, N_k]
        N_k = th.sum(assignments, dim=0)  # has shape K
        mean_obs_data = th.matmul(assignments.T, obs_data)
        cov_obs_data = th.einsum("bk,bk...->k...",
                                 assignments, FullMatOps.v_vT(obs_data).unsqueeze(1))
        return [mean_obs_data, N_k, cov_obs_data, N_k]

    @classmethod
    def expected_data_loglikelihood(cls, obs_data: th.Tensor, eta: list[th.Tensor], ref=None) -> th.Tensor:
        exp_distr_class = cls._exp_distr_class
        D = obs_data.shape[-1]
        tau, c, B, n = exp_distr_class.natural_to_common(eta)
        if ref is not None:
            tau = ref + tau
        # (x-tau)^T B^-1 (x-tau) = |L^-1 (x-tau)|^2 with B = L L^T: one Cholesky per cluster and one triangular solve
        # for all the samples (solving a D x D system for every (sample, cluster) pair is 6-190x slower)
        L = th.linalg.cholesky(B)
        diff = (obs_data.unsqueeze(0) - tau.unsqueeze(1)).transpose(1, 2)  # has shape K x D x BS
        mahalanobis_dist = th.linalg.solve_triangular(L, diff, upper=False).pow(2).sum(1).T  # has shape BS x K
        # E_q [(x-mu)^T (cPrec)^-1 (x-mu)] = D/c + (x-mu)^T (nB^-1) (x-mu) = D/c + n (x-mu)^T (B^-1) (x-mu)
        E_mahalanobis_dist = 0.5 * (D / c + n * mahalanobis_dist)
        return 0.5 * (- D * LOG_2PI) + exp_distr_class.expected_T_x(eta, 3) - E_mahalanobis_dist


class DiagonalNormalNIW(BayesianDistribution):
    r"""
    This class represent a diagonal multivariate normal with an independent Normal-Inverse-Gamma prior per dimension.
    P(x | mu, diag(s)) = N(mu, diag(s))
    Q(mu, s | mu0, lam, Phi, nu) = prod_d N(mu_d | mu0_d, s_d / lam) IG(s_d | nu / 2, Phi_d / 2)
    """

    _exp_distr_class = DiagonalNIW
    _has_location = True

    @classmethod
    def expected_params(cls, eta: list[th.Tensor]) -> list[th.Tensor]:
        tau, c, B, n = cls.natural_to_common(eta)
        D = tau.shape[-1]
        # E[s_d] of IG(n / 2, B_d / 2) = B_d / (n - 2)
        exp_Sigma = th.diag_embed(B) / (n - 2).view(-1, 1, 1)

        return [tau, exp_Sigma]

    @classmethod
    def compute_posterior_suff_stats(cls, assignments, obs_data, ref=None) -> list[th.Tensor]:
        if ref is not None:
            N_k, mean_obs_data, cov_obs_data = _shifted_suff_stats(
                assignments, obs_data, ref, lambda rd, d: (rd * d).sum(-1))
            return [mean_obs_data, N_k, cov_obs_data, N_k]
        N_k = th.sum(assignments, dim=0)  # has shape K
        mean_obs_data = th.matmul(assignments.T, obs_data)
        cov_obs_data = th.einsum("bk,bk...->k...", assignments, DiagonalMatOps.v_vT(obs_data).unsqueeze(1))
        return [mean_obs_data, N_k, cov_obs_data, N_k]

    @classmethod
    def expected_data_loglikelihood(cls, obs_data: th.Tensor, eta: list[th.Tensor], ref=None) -> th.Tensor:
        exp_distr_class = cls._exp_distr_class
        D = obs_data.shape[-1]
        theta = exp_distr_class.natural_to_common(eta)
        if ref is not None:
            theta[0] = ref + theta[0]
        diff, c, B, n = _expand_and_compute_diff(obs_data, *theta)
        # E_q [(x-mu)^T (cPrec)^-1 (x-mu)] = D/c + (x-mu)^T (nB^-1) (x-mu) = D/c + n (x-mu)^T (B^-1) (x-mu)
        E_mahalanobis_dist = 0.5 * (D / c + n * DiagonalMatOps.vT_inv_M_v(B, diff))
        return 0.5 * (- D * LOG_2PI) + exp_distr_class.expected_T_x(eta, 3) - E_mahalanobis_dist


class SingleNormalNIW(BayesianDistribution):
    r"""
    This class represent a diagonal multivariate normal with NormalInverseWishart distribution as a prior.
    P(x | mu, s * I ) = N(mu, s * I)
    Q(mu, s | mu0, lam, nu, p) = NIW(mu0, lam, nu, p)
    """

    _exp_distr_class = SingleNIW
    _has_location = True

    @classmethod
    def expected_params(cls, eta: list[th.Tensor]) -> list[th.Tensor]:
        tau, c, s, n = cls.natural_to_common(eta)
        D = tau.shape[-1]
        # E[s] of IG(D n / 2, D s / 2) = s / (n - 2 / D)
        exp_Sigma = th.diag_embed(s.view(-1, 1).expand(-1, D) / (n - 2 / D).view(-1, 1))

        return [tau, exp_Sigma]

    @classmethod
    def compute_posterior_suff_stats(cls, assignments, obs_data, ref=None) -> list[th.Tensor]:
        if ref is not None:
            N_k, mean_obs_data, cov_obs_data = _shifted_suff_stats(
                assignments, obs_data, ref, lambda rd, d: (rd * d).sum(-1))
            return [mean_obs_data, N_k, cov_obs_data.mean(-1), N_k]
        N_k = th.sum(assignments, dim=0)  # has shape K
        mean_obs_data = th.matmul(assignments.T, obs_data)
        cov_obs_data = th.einsum("bk,bk...->k...", assignments, (obs_data**2).unsqueeze(1))
        return [mean_obs_data, N_k, cov_obs_data.mean(-1), N_k]

    @classmethod
    def expected_data_loglikelihood(cls, obs_data: th.Tensor, eta: list[th.Tensor], ref=None) -> th.Tensor:
        exp_distr_class = cls._exp_distr_class
        theta = exp_distr_class.natural_to_common(eta)
        if ref is not None:
            theta[0] = ref + theta[0]
        theta[2] = theta[2].unsqueeze(1) * th.ones_like(theta[0])
        diff, c, B, n = _expand_and_compute_diff(obs_data, *theta)
        # E_q [(x-mu)^T (cPrec)^-1 (x-mu)] = D/c + (x-mu)^T (nB^-1) (x-mu) = D/c + n (x-mu)^T (B^-1) (x-mu)
        D = obs_data.shape[-1]
        E_mahalanobis_dist = 0.5 * (D / c + n * DiagonalMatOps.vT_inv_M_v(B, diff))
        return 0.5 * (- D * LOG_2PI) + exp_distr_class.expected_T_x(eta, 3) - E_mahalanobis_dist


class UnitNormalSpherical(BayesianDistribution):
    r"""
    This class represent a multivariate normal with identity covariance matrix with a prior only the mean.
    P(x | mu) = N(mu, I)
    Q(mu | mu0, lam) = N(mu0, 1/lam I) this is spherical normal distribution
    """

    _exp_distr_class = SphericalNormal
    _has_location = True

    @classmethod
    def expected_data_loglikelihood(cls, obs_data: th.Tensor, eta: list[th.Tensor], ref=None) -> th.Tensor:
        exp_distr_class = cls._exp_distr_class
        tau, lam = exp_distr_class.natural_to_common(eta)
        if ref is not None:
            tau = ref + tau
        BS, D = obs_data.shape
        # do the broadcast to consider BS dimension
        diff = obs_data.unsqueeze(1) - tau.unsqueeze(0)  # has shape BS x K x D
        # E_q [(x-mu)^T (x-mu)] = D/lam + (x-tau)^T (x-tau): the D/lam term is the uncertainty on the mean
        E_mahalanobis_dist = 0.5 * (D / lam + th.sum(diff**2, -1))
        return - 0.5 * (D * LOG_2PI) - E_mahalanobis_dist

    @classmethod
    def expected_log_params(cls, eta: list[th.Tensor]) -> list[th.Tensor]:
        raise ValueError('Not needed!')

    @classmethod
    def expected_params(cls, eta: list[th.Tensor]) -> list[th.Tensor]:
        mu, lam = cls.natural_to_common(eta)
        return [mu, th.diag_embed(th.ones_like(mu, requires_grad=False))]

    @classmethod
    def compute_posterior_suff_stats(cls, assignments: th.Tensor, obs_data: th.Tensor,
                                     ref: th.Tensor = None) -> list[th.Tensor]:
        N_k = th.sum(assignments, dim=0)  # has shape K
        # sum_i r_ik (x_i - ref_k) = sum_i r_ik x_i - N_k ref_k: no product of x, so no cancellation to avoid
        mean_obs_data = th.matmul(assignments.T, obs_data)
        if ref is not None:
            mean_obs_data = mean_obs_data - N_k.unsqueeze(-1) * ref
        return [mean_obs_data, N_k]