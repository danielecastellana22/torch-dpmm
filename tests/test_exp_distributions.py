import torch as th
from torch.distributions import Beta as th_Beta, MultivariateNormal
from torch.distributions import kl_divergence
from torch_dpmm.exp_family import Beta, FullNIW, DiagonalNIW, SingleNIW, SphericalNormal
from torch_dpmm.utils.misc import batched_trace_square_mat, multidigamma
from .utils.closed_form import nig_kl_div, diagonal_niw_kl_div


B, K, D = 100, 20, 4


def batch_mahalanobis_dist(M, v, is_M_diagonal):
    r"""
        Compute v^T M^ v. We assume that M and v have been already broadcasted.
    """
    if is_M_diagonal:
        assert M.ndim == v.ndim
        return th.sum((v ** 2) * M, -1)
    else:
        assert M.ndim == v.ndim+1
        M = M.expand(v.shape[:-1] + (-1,) * (M.ndim - v.ndim + 1))
        return (v.unsqueeze(-2) @ (M @ v.unsqueeze(-1))).squeeze(-1, -2)


def wishart_kl_div(n0, V0, n1, V1, is_V1_diagonal=False, are_both_V_diagonals=False):
    D = V0.shape[-1]

    if are_both_V_diagonals:
        t1 = 0.5 * n1 * (-th.log(V1).sum(-1) + th.log(V0).sum(-1))
        t2 = 0.5 * n0 * ((V0 / V1).sum(-1) - D)
    elif is_V1_diagonal:
        t1 = 0.5 * n1 * (-th.log(V1).sum(-1) + th.linalg.slogdet(V0)[1])
        t2 = 0.5 * n0 * (batched_trace_square_mat(V0, diag_coeff=1 / V1) - D)
    else:
        V1_inv_V0 = th.linalg.solve(V1, V0)
        t1 = 0.5 * n1 * (-th.linalg.slogdet(V1)[1] + th.linalg.slogdet(V0)[1])
        t2 = 0.5 * n0 * (batched_trace_square_mat(V1_inv_V0) - D)

    t3 = th.special.multigammaln(0.5 * n1, D) - th.special.multigammaln(0.5 * n0, D)
    t4 = 0.5 * (n0 - n1) * multidigamma(0.5 * n0, D)

    return -t1 + t2 + t3 + t4


def mv_normal_wishart_kl_div(mu0, c0, n0, V0, mu1, c1, n1, V1, is_V0_diagonal=False, is_V1_diagonal=False):
    D = mu0.shape[-1]
    E_kl_mv = 0.5 * (c1 * n0 * batch_mahalanobis_dist(V0, mu1 - mu0, is_V0_diagonal) +
                     D * (c1 / c0 + th.log(c0) - th.log(c1) - 1))

    return E_kl_mv + wishart_kl_div(n0, V0, n1, V1, is_V1_diagonal=is_V1_diagonal,
                                    are_both_V_diagonals=is_V0_diagonal and is_V1_diagonal)


def test_beta_kl():
    # test beta_kl_div
    alpha_0, beta_0 = th.rand(K), th.rand(K)
    alpha_1, beta_1 = th.rand(K), th.rand(K)
    my_kl = Beta.kl_div(Beta.common_to_natural([alpha_0, beta_0]),
                        Beta.common_to_natural([alpha_1, beta_1]))
    th_kl = kl_divergence(th_Beta(alpha_0, beta_0), th_Beta(alpha_1, beta_1))
    assert th.isclose(my_kl.sum(), th_kl.sum()), "Beta_kl"


def test_unit_var_normal_kl():
    mu_0, lam_0 = th.randn(K, D), 1+th.rand(K)
    mu_1, lam_1 = th.randn(K, D), 1+th.rand(K)
    Sigma_0, Sigma_1 = th.diag_embed(1/lam_0.view(-1,1).expand(-1, D)), th.diag_embed(1/lam_1.view(-1,1).expand(-1, D))
    my_kl = SphericalNormal.kl_div(SphericalNormal.common_to_natural([mu_0, lam_0]),
                                   SphericalNormal.common_to_natural([mu_1, lam_1]))
    th_kl = kl_divergence(MultivariateNormal(mu_0, Sigma_0), MultivariateNormal(mu_1, Sigma_1))
    assert th.isclose(my_kl.sum(), th_kl.sum()), "Unit variance Normal kl"


def test_NIW_full_kl():
    a, b = th.randn(K, D, D) + 3 * th.diag_embed(th.ones(K, D)), th.randn(K, D, D) + 3 * th.diag_embed(th.ones(K, D))
    mu_0, lam_0, Phi_0, nu_0 = (th.rand(K, D), th.rand(K), th.einsum('bij,bkj->bik', a, a), D + th.randint(2, D, [K]))
    mu_1, lam_1, Phi_1, nu_1 = (th.rand(K, D), th.rand(K), th.einsum('bij,bkj->bik', b, b), D + th.randint(2, D, [K]))
    my_kl2 = mv_normal_wishart_kl_div(mu_0, lam_0, nu_0, th.linalg.inv(Phi_0), mu_1, lam_1, nu_1, th.linalg.inv(Phi_1),
                                      is_V1_diagonal=False, is_V0_diagonal=False)
    my_kl = FullNIW.kl_div(
        FullNIW.common_to_natural([mu_0, lam_0, Phi_0, nu_0]),
        FullNIW.common_to_natural([mu_1, lam_1, Phi_1, nu_1]))

    assert th.isclose(my_kl.sum(), my_kl2.sum()), "mv_normal_inverse_wishart_kl with full cov matrices"


def test_NIW_diagonal_kl():
    # one Normal-Inverse-Gamma per dimension
    mu_0, lam_0, Phi_0_diag, nu_0 = (th.rand(K, D), th.rand(K) + .1, th.rand(K, D) + .1, D + th.randint(2, D, [K]))
    mu_1, lam_1, Phi_1_diag, nu_1 = (th.rand(K, D), th.rand(K) + .1, th.rand(K, D) + .1, D + th.randint(2, D, [K]))
    my_kl = DiagonalNIW.kl_div(
        DiagonalNIW.common_to_natural([mu_0, lam_0, Phi_0_diag, nu_0]),
        DiagonalNIW.common_to_natural([mu_1, lam_1, Phi_1_diag, nu_1]))
    my_kl2 = diagonal_niw_kl_div(mu_0, lam_0, Phi_0_diag, nu_0.float(), mu_1, lam_1, Phi_1_diag, nu_1.float())

    assert th.allclose(my_kl, my_kl2, rtol=1e-4, atol=1e-4), "diagonal normal-inverse-gamma kl"


def test_NIW_single_kl():
    # SingleNIW [mu0, lam, p, nu] is the NIG with a = D nu / 2, b = D p / 2
    mu_0, lam_0, p_0, nu_0 = (th.rand(K, D), th.rand(K) + .1, th.rand(K) + .1, D + th.randint(2, D, [K]))
    mu_1, lam_1, p_1, nu_1 = (th.rand(K, D), th.rand(K) + .1, th.rand(K) + .1, D + th.randint(2, D, [K]))

    my_kl = SingleNIW.kl_div(
        SingleNIW.common_to_natural([mu_0, lam_0, p_0, nu_0]),
        SingleNIW.common_to_natural([mu_1, lam_1, p_1, nu_1]))
    my_kl2 = nig_kl_div(mu_0, lam_0, D * nu_0 / 2, D * p_0 / 2, mu_1, lam_1, D * nu_1 / 2, D * p_1 / 2)

    assert th.allclose(my_kl, my_kl2, rtol=1e-4, atol=1e-4), "normal_inverse_gamma_kl"


def test_niw_densities_match_scipy():
    # h(x) exp(eta . T(x) - A(eta)) must be the true density: checks h, T and A together
    import math
    import numpy as np
    from scipy.stats import invwishart, multivariate_normal, invgamma

    def code_log_pdf(cls, theta, x):
        eta = cls.common_to_natural([t.double() for t in theta])
        x = [v.double() for v in x]
        out = th.log(cls._h_x(x)) - cls._A_eta(eta)
        for e, t in zip(eta, cls._T_x(x)):
            p = e * t
            out = out + (p.reshape(p.shape[0], -1).sum(-1) if p.ndim > 1 else p)
        return out.item()

    Dm, lam, nu = 3, 2.0, 7.0
    mu0, mu = th.randn(1, Dm), th.randn(1, Dm)
    a = th.randn(Dm, Dm)
    Phi = a @ a.T + th.eye(Dm)
    Sigma = th.tensor(invwishart.rvs(nu, Phi.numpy(), random_state=0), dtype=th.float32)
    ref = (invwishart.logpdf(Sigma.numpy(), nu, Phi.numpy())
           + multivariate_normal.logpdf(mu[0].numpy(), mu0[0].numpy(), Sigma.numpy() / lam))
    my = code_log_pdf(FullNIW, [mu0, th.tensor([lam]), Phi[None], th.tensor([nu])], [mu, Sigma[None]])
    assert math.isclose(my, ref, abs_tol=1e-4), 'full NIW density'

    Phi_d, s_d = th.rand(1, Dm) + .5, th.rand(1, Dm) + .3
    ref = sum(invgamma.logpdf(s_d[0, d].item(), nu / 2, scale=Phi_d[0, d].item() / 2)
              + multivariate_normal.logpdf(mu[0, d].item(), mu0[0, d].item(), s_d[0, d].item() / lam) for d in range(Dm))
    my = code_log_pdf(DiagonalNIW, [mu0, th.tensor([lam]), Phi_d, th.tensor([nu])], [mu, s_d])
    assert math.isclose(my, ref, abs_tol=1e-4), 'diagonal NIW density'

    p, s = 1.3, 0.8
    ref = (invgamma.logpdf(s, Dm * nu / 2, scale=Dm * p / 2)
           + multivariate_normal.logpdf(mu[0].numpy(), mu0[0].numpy(), s / lam * np.eye(Dm)))
    my = code_log_pdf(SingleNIW, [mu0, th.tensor([lam]), th.tensor([p]), th.tensor([nu])], [mu, th.tensor([s])])
    assert math.isclose(my, ref, abs_tol=1e-4), 'isotropic NIW density'
