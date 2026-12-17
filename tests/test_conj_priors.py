from .utils.misc import *
from .utils.closed_form import diagonal_E_log_det_prec, diagonal_E_log_x
from torch_dpmm.bayesian_distributions import CategoricalSBP, UnitNormalSpherical, DiagonalNormalNIW, FullNormalINIW
th.manual_seed(1234)


def test_e_log_pi():
    # it does not depend on diagonal/full
    bnpy_hmodel, x, stick_post, emisssion_post, stick_prior, emission_prior = create_data_and_bnpy_model(
        is_diagonal=True)
    my_val = CategoricalSBP.expected_log_params(CategoricalSBP.common_to_natural(list(stick_post)))[0]
    bnpy_val = get_bnpy_E_log_pi(bnpy_hmodel)
    assert th.all(th.isclose(my_val, th.tensor(bnpy_val).float())), f"E_log_pi is not correct"


def test_common_natural_conversions():
    for m_type in ['diagonal', 'full']:
        is_diagonal = 'diagonal' == m_type
        bnpy_hmodel, x, stick_post, emisssion_post, stick_prior, emission_prior = create_data_and_bnpy_model(
            is_diagonal=is_diagonal)
        conj_distr = DiagonalNormalNIW if is_diagonal else FullNormalINIW

        # test common to natural
        my_emission_eta = conj_distr.common_to_natural(list(emisssion_post))
        my_emission_theta = conj_distr.natural_to_common(my_emission_eta)
        bnpy_emission_eta = get_bnpy_common_to_natural(bnpy_hmodel)
        params_name = ['tau', 'c', 'B', 'n']
        for i in range(len(params_name)):
            name = params_name[i]
            my_eta_val = my_emission_eta[i]
            bnpy_eta_val = bnpy_emission_eta[i]
            my_theta_val = my_emission_theta[i]
            origina_val = emisssion_post[i]
            if name == 'B' and is_diagonal:
                bnpy_eta_val = np.diagonal(bnpy_eta_val, axis1=-2, axis2=-1)

            assert th.all(th.isclose(my_eta_val, th.tensor(bnpy_eta_val).float())),\
                f"{m_type}: common_to_natural on {name} is not correct"

            assert th.all(th.isclose(my_theta_val, th.as_tensor(origina_val).float())), \
                f"{m_type}: natural_to_common on {name} is not correct"


def test_e_log_prec():
    for m_type in ['diagonal', 'full']:
        is_diagonal = 'diagonal' == m_type
        bnpy_hmodel, x, stick_post, emisssion_post, stick_prior, emission_prior = create_data_and_bnpy_model(
            is_diagonal=is_diagonal)
        conj_distr = DiagonalNormalNIW if is_diagonal else FullNormalINIW
        eta = conj_distr.common_to_natural(list(emisssion_post))
        my_val = 2*conj_distr._exp_distr_class.expected_T_x(eta, 3)
        if is_diagonal:
            # independent inverse gammas per dimension (bnpy's reference is the full model at diagonal matrices)
            bnpy_val = diagonal_E_log_det_prec(emisssion_post[2], emisssion_post[3])
        else:
            bnpy_val = get_bnpy_E_log_prec(bnpy_hmodel)
        assert th.all(th.isclose(my_val, th.as_tensor(bnpy_val).float(), atol=1e-5)), \
            f"{m_type}: E_log_perc is not correct"


def test_e_log_x():
    for m_type in ['diagonal', 'full']:
        is_diagonal = 'diagonal' == m_type
        bnpy_hmodel, x, stick_post, emisssion_post, stick_prior, emission_prior = create_data_and_bnpy_model(
            is_diagonal=is_diagonal)
        conj_distr = DiagonalNormalNIW if is_diagonal else FullNormalINIW
        eta = conj_distr.common_to_natural(list(emisssion_post))
        my_val = conj_distr.expected_data_loglikelihood(x, eta)
        if is_diagonal:
            bnpy_val = diagonal_E_log_x(x, *emisssion_post)
        else:
            bnpy_val = get_bnpy_E_log_x(bnpy_hmodel, x)
        assert th.all(th.isclose(my_val, th.as_tensor(bnpy_val).float(), atol=1e-5)), f"{m_type}: E_log_x is not correct"


def test_e_log_x_unit_var():
    bnpy_hmodel, x, stick_post, emisssion_post, stick_prior, emission_prior = create_data_and_bnpy_model(
        is_diagonal=True)
    emisssion_post = emisssion_post[:2]
    eta = UnitNormalSpherical.common_to_natural(list(emisssion_post))
    my_val = UnitNormalSpherical.expected_data_loglikelihood(x, eta)
    from torch.distributions import MultivariateNormal as MVN
    th_val = MVN(emisssion_post[0], th.diag_embed(th.ones_like(eta[0]))).log_prob(x.unsqueeze(1))
    # E_mu[log N(x | mu, I)] = log N(x | tau, I) - D / (2 lam), since mu ~ N(tau, 1/lam I)
    D, lam = x.shape[-1], emisssion_post[1]
    th_val = th.as_tensor(th_val).float() - 0.5 * D / lam
    assert th.all(th.isclose(my_val, th_val)), f"UnitVarNormalPrior: E_log_x is not correct"
