"""Tests des pertes PINN et de la continuation exacte d'Adam."""

import copy

import pytest
import torch

from poisson_project.problems_torch import u_exacte_torch
from poisson_project.training import (
    loss_edp, loss_bord, pertes_pinn, entrainer_adam
)
from poisson_project.sampling import (
    generate_interior_points, generate_square_perimeter_points
)
from poisson_project.pinn import PINN, PINN_Dirichlet


def points_interieurs(n=24):
    generator = torch.Generator().manual_seed(42)
    return generate_interior_points(n, generator=generator)


def test_loss_edp_solution_exacte():
    resultat = loss_edp(u_exacte_torch, points_interieurs(100))
    torch.testing.assert_close(
        resultat, torch.zeros_like(resultat), rtol=0, atol=1e-14
    )


def test_loss_bord_dirichlet():
    model = PINN_Dirichlet().double()
    X_bord = generate_square_perimeter_points(101)
    resultat = loss_bord(model, X_bord)
    torch.testing.assert_close(
        resultat, torch.zeros_like(resultat), rtol=0, atol=1e-14
    )


def test_decomposition_perte():
    model = PINN().double()
    X_bord = generate_square_perimeter_points(5)
    L_total, L_edp, L_bord = pertes_pinn(
        model, points_interieurs(), X_bord=X_bord, lambda_bord=10.0
    )
    torch.testing.assert_close(
        L_total, L_edp + 10.0*L_bord, rtol=0, atol=1e-14
    )


def test_dirichlet_exact_sans_bord():
    model = PINN_Dirichlet().double()
    L_total, L_edp, L_bord = pertes_pinn(model, points_interieurs())
    assert torch.equal(L_total, L_edp)
    assert L_bord.item() == 0.0
    assert L_bord.shape == ()
    assert L_bord.dtype == L_edp.dtype
    assert L_bord.device == L_edp.device


@pytest.mark.parametrize("lambda_bord", [-1.0, float("nan"), float("inf")])
def test_poids_invalide(lambda_bord):
    with pytest.raises(ValueError):
        pertes_pinn(PINN().double(), points_interieurs(), lambda_bord=lambda_bord)


def test_bord_absent_avec_penalisation():
    with pytest.raises(ValueError):
        pertes_pinn(PINN().double(), points_interieurs(), lambda_bord=10.0)


def test_generateur_points_reproductible():
    X1 = points_interieurs(10)
    X2 = points_interieurs(10)
    assert torch.equal(X1, X2)
    assert X1.shape == (10, 2)
    assert torch.all((X1 >= 0) & (X1 < 1))


@pytest.mark.parametrize("n", [0, -3, 1.5, True])
def test_generateur_points_n_invalide(n):
    with pytest.raises(ValueError):
        generate_interior_points(n)


def test_entrainement_adam():
    torch.manual_seed(42)
    model = PINN_Dirichlet().double()
    poids_initiaux = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model, historique = entrainer_adam(
        model, points_interieurs(), optimizer, K=10, log_every=5
    )

    assert any(
        not torch.equal(p_init, p.detach())
        for p_init, p in zip(poids_initiaux, model.parameters())
    )
    assert historique["iteration"] == [5, 10]
    for key in ("loss_total", "loss_edp", "loss_bord"):
        assert len(historique[key]) == 2
        assert all(isinstance(value, float) for value in historique[key])


def test_multi_phases():
    torch.manual_seed(42)
    model1 = PINN_Dirichlet().double()
    model2 = PINN_Dirichlet().double()
    model2.load_state_dict(copy.deepcopy(model1.state_dict()))
    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    X_int = points_interieurs()

    model1, hist1 = entrainer_adam(
        model1, X_int, optimizer1, K=20, log_every=5
    )
    model2, hist2a = entrainer_adam(
        model2, X_int, optimizer2, K=12, log_every=5
    )
    model2, hist2b = entrainer_adam(
        model2, X_int, optimizer2, K=8, log_every=5,
        iteration_initiale=12,
    )

    assert all(
        torch.equal(p1, p2)
        for p1, p2 in zip(model1.parameters(), model2.parameters())
    ), "L'entraînement en deux phases produit des paramètres différents."
    assert hist1["iteration"] == hist2a["iteration"] + hist2b["iteration"]
    for key in ("loss_total", "loss_edp", "loss_bord"):
        assert hist1[key] == hist2a[key] + hist2b[key]

    # Comparaison des moments et compteurs d'Adam.
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        state1, state2 = optimizer1.state[p1], optimizer2.state[p2]
        for name in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(state1[name], state2[name])
