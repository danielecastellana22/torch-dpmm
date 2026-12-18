import pytest
import torch as th
import torch_dpmm
from torch_dpmm.models import FullGaussianDPMM, DiagonalGaussianDPMM, IsotropicGaussianDPMM, UnitGaussianDPMM
from torch_dpmm.exp_family import Beta, FullNIW, DiagonalNIW, SingleNIW, SphericalNormal

K, D = 6, 3
NIW_PRIOR = dict(var_prior=1, var_prior_strength=1)
MODELS = [(FullGaussianDPMM, NIW_PRIOR), (DiagonalGaussianDPMM, NIW_PRIOR),
          (IsotropicGaussianDPMM, NIW_PRIOR), (UnitGaussianDPMM, {})]
MODEL_IDS = [m.__name__ for m, _ in MODELS]


def _make_model(model_class, kwargs, x):
    m = model_class(K=K, D=D, alphaDP=1, mu_prior=0, mu_prior_strength=0.1, **kwargs)
    m.init_var_params(x)
    return m


def _one_step(m, x, lr=1.0, dataset_size=None):
    opt = th.optim.SGD(m.parameters(), lr=lr)
    opt.zero_grad()
    _, loss, _ = m(x, dataset_size=dataset_size)
    loss.backward()
    opt.step()
    return loss.detach()


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_minibatch_scaling(model_class, kwargs):
    # a dataset made of the same batch repeated m times: a full-batch step must be identical
    # to a minibatch step on the batch alone, rescaled to the dataset size
    th.manual_seed(0)
    batch = th.randn(50, D)
    m_rep = 4
    full_data = batch.repeat(m_rep, 1)

    th.manual_seed(1)
    m_full = _make_model(model_class, kwargs, batch)
    m_mini = _make_model(model_class, kwargs, batch)
    m_mini.load_state_dict(m_full.state_dict())

    loss_full = _one_step(m_full, full_data)
    loss_mini = _one_step(m_mini, batch, dataset_size=full_data.shape[0])

    assert th.isclose(loss_full, loss_mini, rtol=1e-5), 'loss differs'
    for (name, p_full), p_mini in zip(m_full.named_parameters(), m_mini.parameters()):
        assert th.allclose(p_full, p_mini, rtol=1e-4, atol=1e-4), f'{name} differs'


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_dataset_size_default_is_full_batch(model_class, kwargs):
    th.manual_seed(0)
    x = th.randn(40, D)
    m1 = _make_model(model_class, kwargs, x)
    m2 = _make_model(model_class, kwargs, x)
    m2.load_state_dict(m1.state_dict())
    assert th.equal(_one_step(m1, x), _one_step(m2, x, dataset_size=x.shape[0]))
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert th.equal(p1, p2)


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_training_finds_the_clusters(model_class, kwargs):
    th.manual_seed(0)
    centers = th.tensor([[6., 6., 0.], [-6., 0., 6.], [0., -6., -6.]])
    x = th.cat([th.randn(200, D) + c for c in centers])
    m = _make_model(model_class, kwargs, x)
    losses = [_one_step(m, x, lr=0.8).item() for _ in range(100)]
    assert losses[-1] < losses[0]
    # a true cluster may end up split between two components (a local optimum that VI leaves slowly),
    # so check the means: every significant component lies on a true centre, and every centre is covered
    weights, (means, _) = m.get_expected_params()
    significant = means[weights > 0.05]
    dist = th.cdist(significant, centers)
    assert th.all(dist.min(1).values < 1.0), 'a significant component is far from every true centre'
    assert th.all(dist.min(0).values < 1.0), 'a true centre is not covered by any significant component'


def test_debug_mode_set_after_import():
    th.manual_seed(0)
    x = th.randn(100, D)
    m = _make_model(FullGaussianDPMM, NIW_PRIOR, x)
    # an update that violates the constraints: a negative count makes n <= D + 1
    try:
        torch_dpmm.set_debug_mode()
        with pytest.raises(ValueError):
            _one_step(m, x, dataset_size=-1000)
    finally:
        torch_dpmm._DEBUG_MODE = False


_K, _D = 4, 3


def _random_theta():
    a = th.randn(_K, _D, _D)
    return {
        Beta: [th.rand(_K) + .5, th.rand(_K) + .5],
        FullNIW: [th.randn(_K, _D), th.rand(_K) + .5, a @ a.transpose(-1, -2) + _D * th.eye(_D), _D + 2 + th.rand(_K)],
        DiagonalNIW: [th.randn(_K, _D), th.rand(_K) + .5, th.rand(_K, _D) + .5, _D + 2 + th.rand(_K)],
        SingleNIW: [th.randn(_K, _D), th.rand(_K) + .5, th.rand(_K) + .5, _D + 2 + th.rand(_K)],
        SphericalNormal: [th.randn(_K, _D), th.rand(_K) + .5],
    }


@pytest.mark.parametrize('distr_class', [Beta, FullNIW, DiagonalNIW, SingleNIW, SphericalNormal],
                         ids=lambda c: c.__name__)
def test_expected_T_x_is_gradient_of_A(distr_class):
    # exponential family identity: E[T(x)] = dA(eta) / d eta
    th.manual_seed(0)
    theta = [t.double() for t in _random_theta()[distr_class]]
    eta = [e.detach().clone().requires_grad_(True) for e in distr_class.common_to_natural(theta)]
    grads = th.autograd.grad(distr_class._A_eta(eta).sum(), eta)
    exp_T = distr_class.expected_T_x([e.detach() for e in eta])
    for i, (g, t) in enumerate(zip(grads, exp_T)):
        assert th.allclose(g, t, atol=1e-10), f'{distr_class.__name__}: E[T_{i}] differs from dA/deta_{i}'


def test_spherical_normal_T_x():
    x = th.randn(5, _D)
    full = SphericalNormal._T_x([x])
    for i in range(2):
        assert th.allclose(SphericalNormal._T_x([x], i), full[i])


def test_niw_h_x_returns_a_value():
    a = th.randn(_K, _D, _D)
    mu, Sigma = th.randn(_K, _D), a @ a.transpose(-1, -2) + _D * th.eye(_D)
    h = FullNIW._h_x([mu, Sigma])
    assert h is not None and h.shape == (_K,)



# The isotropic prior (SingleNIW) is a Normal-Inverse-Gamma in per-dimension units: with common params
# [mu0, lam, p, nu], s ~ IG(a, b) with a = D nu / 2, b = D p / 2, and mu | s ~ N(mu0, s / lam I).

def test_isotropic_posterior_is_the_conjugate_one():
    # one full update with a single cluster must give the closed-form Normal-Inverse-Gamma posterior
    from torch_dpmm.bayesian_distributions import SingleNormalNIW
    th.manual_seed(0)
    N, Dx = 30, 4
    x = (2 + 0.5 * th.randn(N, Dx)).double()
    mu0, lam0, p0, nu0 = th.randn(1, Dx).double(), th.tensor([0.7]).double(), th.tensor([1.3]).double(), th.tensor([6.0]).double()
    prior_eta = SingleNormalNIW.common_to_natural([mu0, lam0, p0, nu0])
    suff = SingleNormalNIW.compute_posterior_suff_stats(th.ones(N, 1).double(), x)
    mu_n, lam_n, p_n, nu_n = SingleNormalNIW.natural_to_common([e + t for e, t in zip(prior_eta, suff)])

    # standard NIG posterior on (a, b) = (D nu / 2, D p / 2)
    lam_exp = lam0 + N
    mu_exp = (lam0 * mu0 + x.sum(0)) / lam_exp
    a_exp = Dx * nu0 / 2 + N * Dx / 2
    b_exp = Dx * p0 / 2 + 0.5 * ((x ** 2).sum() + lam0 * (mu0 ** 2).sum() - lam_exp * (mu_exp ** 2).sum())
    for name, got, exp in [('mu', mu_n, mu_exp), ('lambda', lam_n, lam_exp),
                           ('a', Dx * nu_n / 2, a_exp), ('b', Dx * p_n / 2, b_exp)]:
        assert th.allclose(got, exp), f'posterior {name} is not the conjugate one'


def test_isotropic_expected_loglikelihood():
    # E_q[log N(x | mu, s I)] in closed form
    from torch_dpmm.bayesian_distributions import SingleNormalNIW
    th.manual_seed(0)
    BS, Kx, Dx = 7, 3, 4
    x = th.randn(BS, Dx)
    mu0, lam, p, nu = th.randn(Kx, Dx), th.rand(Kx) + .5, th.rand(Kx) + .5, Dx + 2 + 3 * th.rand(Kx)
    my_val = SingleNormalNIW.expected_data_loglikelihood(x, SingleNormalNIW.common_to_natural([mu0, lam, p, nu]))

    a, b = Dx * nu / 2, Dx * p / 2
    E_log_s, E_inv_s = th.log(b) - th.digamma(a), a / b
    sq = th.sum((x.unsqueeze(1) - mu0.unsqueeze(0)) ** 2, -1)
    expected = -0.5 * Dx * th.log(th.tensor(2 * th.pi)) - 0.5 * Dx * E_log_s - 0.5 * (Dx / lam + E_inv_s * sq)
    assert th.allclose(my_val, expected, atol=1e-5)


def test_isotropic_expected_variance():
    from torch_dpmm.bayesian_distributions import SingleNormalNIW
    Dx = 3
    mu0, lam, p, nu = th.randn(2, Dx), th.ones(2), th.tensor([2.0, 6.0]), th.tensor([5.0, 8.0])
    _, exp_Sigma = SingleNormalNIW.expected_params(SingleNormalNIW.common_to_natural([mu0, lam, p, nu]))
    a, b = Dx * nu / 2, Dx * p / 2
    assert th.allclose(exp_Sigma, th.diag_embed((b / (a - 1)).view(-1, 1).expand(-1, Dx)))


def test_unit_expected_loglikelihood():
    # E_q[log N(x | mu, I)] with mu ~ N(tau, 1/lam I), in closed form
    from torch_dpmm.bayesian_distributions import UnitNormalSpherical
    th.manual_seed(0)
    BS, Kx, Dx = 7, 3, 4
    x = th.randn(BS, Dx)
    tau, lam = th.randn(Kx, Dx), th.rand(Kx) + .5
    my_val = UnitNormalSpherical.expected_data_loglikelihood(x, UnitNormalSpherical.common_to_natural([tau, lam]))

    sq = th.sum((x.unsqueeze(1) - tau.unsqueeze(0)) ** 2, -1)
    expected = -0.5 * Dx * th.log(th.tensor(2 * th.pi)) - 0.5 * (sq + Dx / lam)
    assert th.allclose(my_val, expected, atol=1e-5)


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_always_float32(model_class, kwargs):
    # the model is float32 whatever torch's default dtype and the dtype of the data
    default_dtype = th.get_default_dtype()
    th.set_default_dtype(th.float64)
    try:
        th.manual_seed(0)
        x = th.randn(50, 3, dtype=th.float64)
        m = model_class(K=4, D=3, alphaDP=1, mu_prior=th.zeros(3, dtype=th.float64), mu_prior_strength=0.1, **kwargs)
        m.init_var_params(x)
        r, loss, log_Z = m(x)
        loss.backward()
        tensors = list(m.parameters()) + list(m.buffers()) + [p.grad for p in m.parameters()] + [r, loss, log_Z]
        assert all(t.dtype == th.float32 for t in tensors)
    finally:
        th.set_default_dtype(default_dtype)


def _steps(m, x, optimizer, n=2):
    for _ in range(n):
        optimizer.zero_grad()
        m(x)[1].backward()
        optimizer.step()


@pytest.mark.parametrize('make_optimizer, should_warn', [
    (lambda p: th.optim.SGD(p, lr=0.5), False),
    (lambda p: th.optim.SGD(p, lr=0.5, momentum=0.9), True),
    (lambda p: th.optim.SGD(p, lr=0.5, weight_decay=0.1), True),
    (lambda p: th.optim.Adam(p, lr=0.5), True),
], ids=['plain_sgd', 'momentum', 'weight_decay', 'adam'])
def test_optimizer_check(make_optimizer, should_warn):
    import warnings
    th.manual_seed(0)
    x = th.randn(50, 3)
    m = _make_model(UnitGaussianDPMM, {}, x)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _steps(m, x, make_optimizer(m.parameters()), n=3)
    dpmm_warnings = [wi for wi in w if 'natural gradient' in str(wi.message)]
    # at most once per optimiser
    assert len(dpmm_warnings) == (1 if should_warn else 0)


def test_optimizer_check_ignores_other_parameters():
    # an optimiser that does not touch the DPMM parameters never warns, and per-group settings are respected
    import warnings
    th.manual_seed(0)
    x = th.randn(50, 3)
    m = _make_model(UnitGaussianDPMM, {}, x)
    net = th.nn.Linear(3, 3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        opt_net = th.optim.Adam(net.parameters())
        net(x).sum().backward()
        opt_net.step()
        # one SGD with plain settings for the DPMM and momentum for the network
        opt = th.optim.SGD([{'params': m.parameters()}, {'params': net.parameters(), 'momentum': 0.9}], lr=0.5)
        _steps(m, x, opt)
    assert not [wi for wi in w if 'natural gradient' in str(wi.message)]


def test_num_active_components_threshold():
    m = _make_model(UnitGaussianDPMM, {}, th.randn(50, D))
    # with all components at their initial value the stick-breaking weights decrease geometrically
    w = m.get_expected_params()[0]
    for threshold in [0.0, 0.01, float(w.max())]:
        assert m.get_num_active_components(threshold) == int((w > threshold).sum())
    assert m.get_num_active_components() == m.get_num_active_components(0.01)


def test_expected_mixture_weights():
    # E[pi] against a Monte Carlo estimate from the stick-breaking construction
    from torch_dpmm.bayesian_distributions import CategoricalSBP
    th.manual_seed(0)
    u, v = th.tensor([30., 20., 5., 1., 2.]), th.tensor([70., 50., 30., 40., 3.])
    my_val = CategoricalSBP.expected_params(CategoricalSBP.common_to_natural([u, v]))[0]
    sticks = th.distributions.Beta(u, v).sample([400000])
    pi = sticks * th.cumprod(th.cat([th.ones(sticks.shape[0], 1), 1 - sticks[:, :-1]], 1), 1)
    assert th.allclose(my_val, pi.mean(0), rtol=1e-2, atol=1e-4)


def test_diagonal_expected_variance():
    from torch_dpmm.bayesian_distributions import DiagonalNormalNIW
    mu0, lam, Phi, nu = th.randn(2, 3), th.ones(2), th.rand(2, 3) + .5, th.tensor([5.0, 8.0])
    _, exp_Sigma = DiagonalNormalNIW.expected_params(DiagonalNormalNIW.common_to_natural([mu0, lam, Phi, nu]))
    # E[s_d] of IG(nu/2, Phi_d/2) = (Phi_d/2) / (nu/2 - 1)
    assert th.allclose(exp_Sigma, th.diag_embed(Phi / (nu - 2).unsqueeze(-1)))


def test_converting_the_dtype():
    # model.double() and model.float() switch the dtype of the model; other dtypes give a clear error
    m = _make_model(UnitGaussianDPMM, {}, th.randn(50, D))
    m.double()
    assert m.dtype == th.float64
    assert m(th.randn(10, D))[1].dtype == th.float64
    m.half()
    with pytest.raises(TypeError, match='float64'):
        m(th.randn(10, D))
    with pytest.raises(TypeError, match='float64'):
        m.init_var_params(th.randn(10, D))
    m.float()
    assert m.dtype == th.float32
    m(th.randn(10, D, dtype=th.float64))  # works again, and the data dtype does not matter


def test_unsupported_dtype_argument():
    with pytest.raises(TypeError, match='dtype'):
        FullGaussianDPMM(K=K, D=D, alphaDP=1, mu_prior=0, mu_prior_strength=0.1, dtype=th.float16, **NIW_PRIOR)


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_float64_model(model_class, kwargs):
    # dtype=th.float64: parameters, buffers, gradients and outputs are float64, whatever the dtype of the data, and
    # training gives the same results as in float32 when float32 is precise enough
    th.manual_seed(0)
    x = th.cat([th.randn(40, D) + 4 * th.randn(1, D) for _ in range(3)])
    models = {}
    for dtype in [th.float32, th.float64]:
        th.manual_seed(1)
        m = model_class(K=K, D=D, alphaDP=1, mu_prior=0, mu_prior_strength=0.1, dtype=dtype, **kwargs)
        m.init_var_params(x)
        for _ in range(5):
            _one_step(m, x)
        r, loss, log_Z = m(x)
        loss.backward()
        tensors = list(m.parameters()) + list(m.buffers()) + [p.grad for p in m.parameters()] + [r, loss, log_Z]
        assert m.dtype == dtype and all(t.dtype == dtype for t in tensors)
        models[dtype] = m
    for p32, p64 in zip(models[th.float32].parameters(), models[th.float64].parameters()):
        assert th.allclose(p32.double(), p64, rtol=1e-4, atol=1e-4)


def _large_cluster_data(N, Dx=2, value=300.):
    th.manual_seed(0)
    x = th.randn(N, Dx, dtype=th.float64)
    x[:, 0] = value  # a channel constant inside the cluster, away from 0
    return x


def _exact_niw_B(x, lam0=0.01, Phi0=4.):
    # exact NIW posterior of one cluster: B = Phi0 + S + lam0 N / (lam0 + N) (xbar - mu0)(xbar - mu0)^T, mu0 = 0
    N, Dx = x.shape
    xbar = x.mean(0)
    return Phi0 * th.eye(Dx, dtype=th.float64) + (x - xbar).T @ (x - xbar) + lam0 * N / (lam0 + N) * th.outer(xbar, xbar)


@pytest.mark.parametrize('dtype', [th.float32, th.float64], ids=['float32', 'float64'])
def test_large_dataset(dtype):
    # Measured from the origin, eta_3 accumulates sum_i x_i x_i^T and B = eta_3 - lam tau tau^T cancels: in float32
    # the error grows with N |mean|^2 and B is no longer positive definite. In the per-component frame it is exact.
    from torch_dpmm.bayesian_distributions import FullNormalINIW
    x = _large_cluster_data(100000)
    m = FullGaussianDPMM(K=1, D=2, alphaDP=1, mu_prior=0, mu_prior_strength=0.01, var_prior=1, var_prior_strength=1,
                         dtype=dtype)
    m.init_var_params(x)
    _one_step(m, x)  # K = 1: one step with lr = 1 gives the exact posterior
    B = FullNormalINIW.natural_to_common(m.emission_var_eta)[2][0].double()
    assert th.allclose(B, _exact_niw_B(x), rtol=1e-6 if dtype == th.float64 else 1e-4, atol=1e-3)
    _, loss, _ = m(x)
    assert th.isfinite(loss)
    # the old computation, in the origin frame, loses B in float32
    if dtype == th.float32:
        r = th.ones(x.shape[0], 1)
        eta_hat = [p + s for p, s in zip(m.emission_prior_eta,
                                         FullNormalINIW.compute_posterior_suff_stats(r, x.float()))]
        assert th.linalg.eigvalsh(FullNormalINIW.natural_to_common(eta_hat)[2][0].double()).min() < 0


@pytest.mark.parametrize('model_class', [FullGaussianDPMM, DiagonalGaussianDPMM, IsotropicGaussianDPMM])
def test_large_dataset_training_float32(model_class):
    # a large cluster with a constant channel far from 0, and a second cluster: float32 training gives the same
    # result as float64 (before the reference frame: Cholesky error for the full model, NaN or wrong results for the
    # other two)
    x = th.cat([_large_cluster_data(20000), th.randn(5000, 2, dtype=th.float64) - 5])
    out = {}
    for dtype in [th.float32, th.float64]:
        th.manual_seed(0)
        m = model_class(K=3, D=2, alphaDP=1, mu_prior=0, mu_prior_strength=0.01, var_prior=1, var_prior_strength=1,
                        dtype=dtype)
        m.init_var_params(x)
        for _ in range(10):
            _one_step(m, x)
        out[dtype] = [m(x)[1].double()] + [v.double() for v in m.get_expected_params()[1]]
    for v32, v64 in zip(out[th.float32], out[th.float64]):
        assert th.allclose(v32, v64, rtol=1e-4, atol=1e-4)


def _origin_frame(m):
    # the same model without the reference frame: its parameters are measured from the origin (as before v0.0.8)
    m.emission_ref = None
    return m


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_reference_frame_gives_the_same_training(model_class, kwargs):
    # in float64 the frame changes nothing but the rounding: full batch and minibatches, lr < 1
    th.manual_seed(0)
    x = th.cat([th.randn(40, D) + 4 * th.randn(1, D) for _ in range(3)]).double()
    out = []
    for use_frame in [True, False]:
        th.manual_seed(1)
        m = model_class(K=K, D=D, alphaDP=1, mu_prior=0.5, mu_prior_strength=0.1, dtype=th.float64, **kwargs)
        if not use_frame:
            _origin_frame(m)
        m.init_var_params(x)
        losses = [_one_step(m, x, lr=0.7) for _ in range(4)]
        losses += [_one_step(m, x[i::2], lr=0.5, dataset_size=x.shape[0]) for i in [0, 1, 0]]
        out.append([th.stack(losses), m(x)[0]] + m.get_expected_params()[1] + list(m.get_var_params()))
    for a, b in zip(*out):
        assert th.allclose(a, b, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_recentring_does_not_change_q(model_class, kwargs):
    th.manual_seed(0)
    x = th.randn(60, D).double() + 3
    m = model_class(K=K, D=D, alphaDP=1, mu_prior=0, mu_prior_strength=0.1, dtype=th.float64, **kwargs)
    m.init_var_params(x)
    _one_step(m, x, lr=0.6)  # after a step the components are no longer centred on their frame
    cls = m.emission_distr_class

    def state():
        kl = cls.kl_div(list(m.emission_var_eta), m._emission_prior_eta_in_frame())
        return list(m.get_var_params()) + m.get_expected_params()[1] + [kl]

    before = state()
    assert th.any(m.emission_var_eta[0] != 0)
    m._recentre()
    assert th.all(m.emission_var_eta[0] == 0)  # eta_1 = lam (tau - ref) = 0
    for a, b in zip(before, state()):
        assert th.allclose(a, b, rtol=1e-10, atol=1e-10)


def test_load_state_dict_without_reference_frame():
    # checkpoints from before the frame have no emission_ref: their parameters are in the origin frame
    th.manual_seed(0)
    x = th.randn(60, D) + 3
    old = _origin_frame(_make_model(FullGaussianDPMM, NIW_PRIOR, x))
    _one_step(old, x)
    sd = old.state_dict()
    assert 'emission_ref' not in sd
    new = FullGaussianDPMM(K=K, D=D, alphaDP=1, mu_prior=0, mu_prior_strength=0.1, **NIW_PRIOR)
    new.load_state_dict(sd)
    for a, b in zip(old.get_expected_params()[1], new.get_expected_params()[1]):
        assert th.allclose(a, b)
    assert th.allclose(old(x)[1], new(x)[1])


@pytest.mark.parametrize('emission_class_name', ['FullNormalINIW', 'DiagonalNormalNIW', 'SingleNormalNIW',
                                                 'UnitNormalSpherical'])
def test_shifted_statistics(emission_class_name, monkeypatch):
    # the statistics in the frame are those of x - ref, and do not depend on the chunking
    from torch_dpmm.bayesian_distributions import mv_normal
    cls = getattr(mv_normal, emission_class_name)
    th.manual_seed(0)
    x, r, ref = th.randn(50, D).double(), th.rand(50, K).double(), th.randn(K, D).double()
    stats = cls.compute_posterior_suff_stats(r, x, ref)
    expected = [th.stack([cls.compute_posterior_suff_stats(r[:, k:k + 1], x - ref[k])[i][0] for k in range(K)])
                for i in range(len(stats))]
    monkeypatch.setattr(mv_normal._shifted_chunks, '__defaults__', (7,))  # chunks of one row
    chunked = cls.compute_posterior_suff_stats(r, x, ref)
    for a, b, c in zip(stats, expected, chunked):
        assert th.allclose(a, b) and th.allclose(c, b)

def test_constraint_errors_name_the_distribution():
    from torch_dpmm.exp_family import Beta
    with pytest.raises(ValueError, match='alpha of Beta'):
        Beta.validate_common_params(3, 2, [-th.ones(3), th.ones(3)])
    with pytest.raises(ValueError, match='of FullNIW'):
        FullNIW.validate_common_params(3, 2, [0, 1, -1, 5])


def test_positive_definite_requires_symmetry():
    from torch_dpmm.utils.constraints import PositiveDefinite
    a = th.randn(4, 3, 3)
    spd = a @ a.transpose(-1, -2) + th.eye(3)
    assert PositiveDefinite()(spd)
    asym = spd.clone()
    asym[:, 0, 2] += 1.0  # eigvalsh would ignore the upper triangle
    assert not PositiveDefinite()(asym)
    # float rounding in a symmetric product is accepted
    b = th.randn(4, 3, 7)
    assert PositiveDefinite()(b @ b.transpose(-1, -2) + 1e-3 * th.eye(3))


@pytest.mark.parametrize('model_class', [FullGaussianDPMM, DiagonalGaussianDPMM, IsotropicGaussianDPMM])
@pytest.mark.parametrize('kappa', [0.3, 1.0, 50.0])
def test_prior_has_the_requested_mean_and_relative_precision(model_class, kappa):
    # E[Sigma] = var_prior and E[Sigma_dd]^2 / Var(Sigma_dd) = var_prior_strength, for any dimension
    Dp, var_prior = 5, 2.5
    m = model_class(K=2, D=Dp, alphaDP=1, mu_prior=0, mu_prior_strength=1, var_prior=var_prior,
                    var_prior_strength=kappa)
    exp_Sigma = m.emission_distr_class.expected_params(m.emission_prior_eta)[1]
    assert th.allclose(exp_Sigma, var_prior * th.eye(Dp).expand(2, -1, -1), rtol=1e-5)

    _, _, Phi, nu = m.emission_distr_class.natural_to_common(m.emission_prior_eta)
    if model_class is FullGaussianDPMM:
        rel_prec = (nu - Dp - 3) / 2          # inverse Wishart: Var(Sigma_dd) = 2 E[Sigma_dd]^2 / (nu - D - 3)
    elif model_class is DiagonalGaussianDPMM:
        rel_prec = nu / 2 - 2                 # IG with shape a: Var = E^2 / (a - 2)
    else:
        rel_prec = Dp * nu / 2 - 2
    assert th.allclose(rel_prec, th.full_like(rel_prec, kappa), rtol=1e-5)


def test_prior_mean_and_relative_precision_monte_carlo():
    # sample the full prior: checks the inverse-Wishart formulas used by the mapping
    th.manual_seed(0)
    Dp, kappa = 3, 6.0
    a = th.randn(Dp, Dp)
    var_prior = a @ a.T / Dp + th.eye(Dp)
    m = FullGaussianDPMM(K=1, D=Dp, alphaDP=1, mu_prior=0, mu_prior_strength=1, var_prior=var_prior,
                         var_prior_strength=kappa)
    _, _, Phi, nu = m.emission_distr_class.natural_to_common(m.emission_prior_eta)
    prec = th.distributions.Wishart(nu[0].double(), precision_matrix=Phi[0].double()).sample([400000])
    Sigma = th.linalg.inv(prec)
    d = th.diagonal(Sigma, dim1=-2, dim2=-1)
    assert th.allclose(Sigma.mean(0).float(), var_prior, atol=0.03)
    assert th.allclose((d.mean(0) ** 2 / d.var(0)).float(), th.full((Dp,), kappa), rtol=0.05)


@pytest.mark.parametrize('model_class', [FullGaussianDPMM, DiagonalGaussianDPMM, IsotropicGaussianDPMM])
def test_var_prior_strength_must_be_positive(model_class):
    with pytest.raises(ValueError, match='var_prior_strength'):
        model_class(K=2, D=3, alphaDP=1, mu_prior=0, mu_prior_strength=1, var_prior=1, var_prior_strength=0)


@pytest.mark.parametrize('model_class', [FullGaussianDPMM, DiagonalGaussianDPMM, IsotropicGaussianDPMM])
def test_init_expected_precision_is_from_the_pooled_variance(model_class):
    # every component starts with E[Sigma^-1] = (D + 2) / var(x) I, var(x) pooled over all the entries of x
    th.manual_seed(0)
    x = th.randn(300, D) * th.tensor([0.5, 1.0, 2.0]) + 5 * th.randn(1, D)
    m = _make_model(model_class, NIW_PRIOR, x)
    _, c, B, n = m.emission_distr_class.natural_to_common(m.emission_var_eta)
    expected = (D + 2) / th.var(x)
    if model_class is FullGaussianDPMM:
        E_prec = n.view(-1, 1, 1) * th.linalg.inv(B)
        assert th.allclose(E_prec, expected * th.eye(D).expand_as(E_prec), rtol=1e-4)
    elif model_class is DiagonalGaussianDPMM:
        assert th.allclose(n.view(-1, 1) / B, expected.expand_as(B), rtol=1e-4)
    else:
        assert th.allclose(n / B, expected.expand_as(B), rtol=1e-4)
    assert th.allclose(c, th.ones_like(c))


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_init_is_reproducible_with_torch_seed(model_class, kwargs):
    import numpy as np
    x = th.randn(200, D)
    params = []
    for numpy_seed in [1, 2]:
        np.random.seed(numpy_seed)  # k-means++ must not depend on NumPy's global RNG
        th.manual_seed(0)
        params.append([p.detach().clone() for p in _make_model(model_class, kwargs, x).parameters()])
    assert all(th.equal(a, b) for a, b in zip(*params))


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_init_with_few_samples(model_class, kwargs):
    # fewer samples than components (every sample is a centre) and a single sample: still a valid start
    for n_samples in [K - 2, 1]:  # (one sample of D values still has a pooled variance)
        m = _make_model(model_class, kwargs, th.randn(n_samples, D))
        m.emission_distr_class.validate_common_params(
            K, D, m.emission_distr_class.natural_to_common([p.detach() for p in m.emission_var_eta]))
        r, loss, _ = m(th.randn(10, D))
        assert th.isfinite(loss) and th.all(th.isfinite(r))


@pytest.mark.parametrize('model_class, kwargs', MODELS, ids=MODEL_IDS)
def test_init_and_training_with_degenerate_dimensions(model_class, kwargs):
    # a dimension with zero variance (and fully constant data) must still give a valid start and finite training
    th.manual_seed(0)
    x = th.randn(200, D)
    x[:, 1] = 3.0
    for data in [x, th.full((50, D), 2.0)]:
        m = _make_model(model_class, kwargs, data)
        m.emission_distr_class.validate_common_params(
            K, D, m.emission_distr_class.natural_to_common([p.detach() for p in m.emission_var_eta]))
        for _ in range(5):
            loss = _one_step(m, data)
        assert th.isfinite(loss)


def test_var_prior_as_list():
    # a list is a value, not something to repeat
    m = DiagonalGaussianDPMM(K=2, D=3, alphaDP=1, mu_prior=[0, 1, 2], mu_prior_strength=1, var_prior=[1, 2, 3],
                             var_prior_strength=1)
    exp_Sigma = m.emission_distr_class.expected_params(m.emission_prior_eta)[1]
    assert th.allclose(th.diagonal(exp_Sigma, dim1=-2, dim2=-1), th.tensor([1., 2., 3.]).expand(2, -1))
    m = FullGaussianDPMM(K=2, D=3, alphaDP=1, mu_prior=0, mu_prior_strength=1,
                         var_prior=[[2, 1, 0], [1, 2, 0], [0, 0, 1]], var_prior_strength=1)
    exp_Sigma = m.emission_distr_class.expected_params(m.emission_prior_eta)[1]
    assert th.allclose(exp_Sigma, th.tensor([[2., 1, 0], [1, 2, 0], [0, 0, 1]]).expand(2, -1, -1), rtol=1e-5)
