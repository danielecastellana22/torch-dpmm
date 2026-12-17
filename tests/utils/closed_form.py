"""
Closed-form references for the Normal-Inverse-Gamma based priors, written from scratch (no torch_dpmm code).

NIG(mu0, lam, a, b) over (mu, s): s ~ IG(a, b), mu | s ~ N(mu0, s / lam I).
The diagonal NIW of torch_dpmm with common params [mu0, lam, Phi, nu] is one NIG per dimension:
s_d ~ IG(nu / 2, Phi_d / 2), mu_d | s_d ~ N(mu0_d, s_d / lam).
"""
import math
import torch as th
from torch.distributions import Beta, kl_divergence


def nig_kl_div(mu_0, lam_0, a_0, b_0, mu_1, lam_1, a_1, b_1):
    # KL(IG_0 || IG_1) + E_{s ~ IG_0}[ KL(N_0 || N_1) ]
    D = mu_0.shape[-1]
    kl_ig = ((a_0 - a_1) * th.digamma(a_0) - th.lgamma(a_0) + th.lgamma(a_1)
             + a_1 * (th.log(b_0) - th.log(b_1)) + a_0 * (b_1 - b_0) / b_0)
    kl_normal = 0.5 * (D * lam_1 / lam_0 + lam_1 * (a_0 / b_0) * th.sum((mu_1 - mu_0) ** 2, -1)
                       - D + D * th.log(lam_0 / lam_1))
    return kl_ig + kl_normal


def diagonal_niw_kl_div(mu_0, lam_0, Phi_0, nu_0, mu_1, lam_1, Phi_1, nu_1):
    # sum over the dimensions of one-dimensional NIG KLs; mu and Phi are K x D, lam and nu are K
    D = mu_0.shape[-1]
    per_dim = lambda v: v.unsqueeze(-1).expand(-1, D)
    kl = nig_kl_div(mu_0.unsqueeze(-1), per_dim(lam_0), per_dim(nu_0) / 2, Phi_0 / 2,
                    mu_1.unsqueeze(-1), per_dim(lam_1), per_dim(nu_1) / 2, Phi_1 / 2)
    return kl.sum(-1)


def diagonal_E_log_det_prec(Phi, nu):
    # E[log det Sigma^-1] = sum_d E[log 1/s_d] = sum_d (digamma(nu / 2) - log(Phi_d / 2))
    return (th.digamma(nu / 2).unsqueeze(-1) - th.log(Phi / 2)).sum(-1)


def diagonal_E_log_x(x, mu0, lam, Phi, nu):
    # E[log N(x | mu, diag(s))], BS x K
    D = x.shape[-1]
    sq = th.sum((x.unsqueeze(1) - mu0.unsqueeze(0)) ** 2 / Phi.unsqueeze(0), -1)
    return (-0.5 * D * math.log(2 * math.pi) + 0.5 * diagonal_E_log_det_prec(Phi, nu)
            - 0.5 * (D / lam + nu * sq))


def diagonal_dpmm_r_and_elbo(x, u, v, alphaDP, emission_post, emission_prior):
    # responsibilities and ELBO / (N * D) of a truncated stick-breaking DPMM with diagonal Gaussian emissions
    K = u.shape[0]
    E_log_v = th.digamma(u) - th.digamma(u + v)
    E_log_1mv = th.digamma(v) - th.digamma(u + v)
    E_log_pi = E_log_v + th.cumsum(E_log_1mv, 0) - E_log_1mv
    E_log_x = diagonal_E_log_x(x, *emission_post)
    log_r = th.log_softmax(E_log_pi + E_log_x, -1)
    r = log_r.exp()

    tau0, c0, B0, n0 = emission_prior
    prior = (tau0.expand(K, -1), c0.expand(K), B0.expand(K, -1), n0.expand(K))
    elbo = ((r * E_log_x).sum() + (r * E_log_pi).sum() - (r * log_r).sum()
            - kl_divergence(Beta(u, v), Beta(th.ones(K), alphaDP * th.ones(K))).sum()
            - diagonal_niw_kl_div(*emission_post, *prior).sum())
    return r, elbo / x.numel()
