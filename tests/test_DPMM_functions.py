import torch as th
th.manual_seed(1234)
from .utils.misc import *
from .utils.closed_form import diagonal_dpmm_r_and_elbo
from torch_dpmm.models.base import DPMMFunction
from torch_dpmm.bayesian_distributions import CategoricalSBP, DiagonalNormalNIW, FullNormalINIW


def _do_test(is_diagonal):
    m_type = 'Diagonal' if is_diagonal else 'Full'

    class FakeCtx:
        def __init__(self):
            self.saved_tensors = []

        def save_for_backward(self, *args):
            self.saved_tensors = args


    lr = 0.01

    bnpy_hmodel, x, stick_post, comm_emisssion_post, stick_prior, emission_prior = create_data_and_bnpy_model(
        is_diagonal=is_diagonal)

    alphaDP, = stick_prior
    K, D = comm_emisssion_post[0].shape

    emission_distr_class = DiagonalNormalNIW if is_diagonal else FullNormalINIW
    my_mix_prior_eta = CategoricalSBP.common_to_natural([th.ones(K), alphaDP * th.ones(K)])
    my_emission_prior_eta = emission_distr_class.common_to_natural(emission_prior)
    my_mix_var_eta = CategoricalSBP.common_to_natural(list(stick_post))
    my_emission_var_eta = emission_distr_class.common_to_natural(list(comm_emisssion_post))
    my_eta = my_mix_var_eta + my_emission_var_eta
    ctx = FakeCtx()
    my_pi, my_elbo_loss, _ = DPMMFunction.forward(ctx, x, emission_distr_class,
                                                  my_mix_prior_eta + my_emission_prior_eta,
                                                  1.0, None,
                                                  *my_eta)
    # the diagonal model's responsibilities differ from bnpy's (see below): bnpy's update is computed from ours
    resp = my_pi.detach().double().numpy() if is_diagonal else None
    bnpy_pi, bnpy_elbo, _, bnpy_prev_nat_params, bnpy_new_nat_params, bnpy_nat_updates = get_bnpy_train_it_results(
        bnpy_hmodel, x, lr, resp)

    # test pi and elbo. bnpy has no diagonal model here (its full model at diagonal matrices uses the D x D Wishart
    # normaliser), so the diagonal model is checked against the closed form; the updates are checked against bnpy.
    if is_diagonal:
        bnpy_pi, bnpy_elbo = diagonal_dpmm_r_and_elbo(x, *stick_post, alphaDP, comm_emisssion_post, emission_prior)
    assert th.all(th.isclose(my_pi, th.as_tensor(bnpy_pi).float(), atol=1e-3)), f"{m_type}: pi is not correct"
    # forward returns -ELBO / (N * D); bnpy's ELBO is normalised by N * D as well
    assert th.isclose(-my_elbo_loss, th.tensor(float(bnpy_elbo)), rtol=1e-4), f"{m_type}: elbo is not correct"

    # test the update
    my_nat_grads = DPMMFunction.backward(ctx, None, th.tensor(1.0), None)[5:]
    my_new_nat_params = [my_eta[i] - lr * my_nat_grads[i] for i in range(len(my_eta))]
    my_nat_updates = [my_eta[i] - my_nat_grads[i] for i in range(len(my_nat_grads))]
    params_name = ['u', 'v', 'tau', 'c', 'B', 'n']
    for i in range(len(params_name)):
        name = params_name[i]

        my_prev_val = my_eta[i]
        my_new_val = my_new_nat_params[i]

        bnpy_prev_val = th.tensor(bnpy_prev_nat_params[i]).float()
        bnpy_new_val = th.tensor(bnpy_new_nat_params[i]).float()
        if name == 'B' and is_diagonal:
            bnpy_prev_val = th.diagonal(bnpy_prev_val, dim1=-2, dim2=-1)
            bnpy_new_val = th.diagonal(bnpy_new_val, dim1=-2, dim2=-1)

        assert th.all(th.isclose(my_prev_val, th.as_tensor(bnpy_prev_val).float(), atol=1e-3)),\
            f'{name}: different initial values'

        if i >= 2:
            my_up_val = my_nat_updates[i]
            bnpy_up_val = th.tensor(bnpy_nat_updates[i - 2]).float()
            if name == 'B' and is_diagonal:
                bnpy_up_val = th.diagonal(bnpy_up_val, dim1=-2, dim2=-1)
            assert th.all(th.isclose(my_up_val, bnpy_up_val, atol=1e-3)), \
                f'{name}: different grad values'

        assert th.all(th.isclose(my_new_val, bnpy_new_val, atol=1e-3)), \
            f'{name}: different new values'


def test_diagonal_gaussian_dpmm_computation():
    _do_test(True)


def test_full_gaussian_dpmm_computation():
    _do_test(False)
