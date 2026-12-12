"""Tests des étapes L-BFGS, des compteurs et des pertes diagnostiques."""

import torch
import pytest

from poisson_project.pinn import PINN_Dirichlet
from poisson_project.sampling import generate_interior_points
from poisson_project.training import entrainer_lbfgs, pertes_pinn


def jeu_lbfgs():
    torch.manual_seed(42)
    model = PINN_Dirichlet().double()
    X_int = generate_interior_points(
        100, generator=torch.Generator().manual_seed(42)
    )
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=5,
        history_size=20, line_search_fn="strong_wolfe"
    )
    return model, X_int, optimizer


def test_entrainement_lbfgs_modifie_parametres():
    model, X_int, optimizer = jeu_lbfgs()
    initiaux = [p.detach().clone() for p in model.parameters()]
    model, _ = entrainer_lbfgs(model, X_int, optimizer, K=3)
    assert any(not torch.equal(p0, p1) for p0, p1 in zip(initiaux, model.parameters()))


def test_lbfgs_compteur_evaluations():
    model, X_int, optimizer = jeu_lbfgs()
    _, hist = entrainer_lbfgs(model, X_int, optimizer, K=3)
    assert hist["iteration"] == [1, 2, 3]
    assert len(hist["evaluation"]) == 3
    assert hist["evaluation"][-1] >= 3
    assert all(a < b for a, b in zip(hist["evaluation"], hist["evaluation"][1:]))
    for key in ("loss_total", "loss_edp", "loss_bord"):
        assert len(hist[key]) == 3
        assert all(isinstance(v, float) for v in hist[key])


def test_lbfgs_perte_finale_coherente():
    model, X_int, optimizer = jeu_lbfgs()
    _, hist = entrainer_lbfgs(model, X_int, optimizer, K=3)
    total, edp, bord = pertes_pinn(model, X_int)
    for key, mesure in zip(("loss_total", "loss_edp", "loss_bord"), (total, edp, bord)):
        torch.testing.assert_close(
            torch.tensor(hist[key][-1], dtype=mesure.dtype), mesure.detach(), rtol=0, atol=1e-14
        )


def test_lbfgs_reduit_perte_sur_exemple():
    model, X_int, optimizer = jeu_lbfgs()
    perte_initiale = pertes_pinn(model, X_int)[0].item()
    entrainer_lbfgs(model, X_int, optimizer, K=3)
    perte_finale = pertes_pinn(model, X_int)[0].item()
    assert perte_finale < perte_initiale


def test_lbfgs_refuse_adam():
    model, X_int, _ = jeu_lbfgs()
    faux_optimiseur = torch.optim.Adam(model.parameters(), lr=1e-3)
    with pytest.raises(TypeError, match="LBFGS"):
        entrainer_lbfgs(model, X_int, faux_optimiseur, K=3)
