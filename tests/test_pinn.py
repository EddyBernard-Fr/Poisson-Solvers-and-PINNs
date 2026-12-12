"""Tests des réseaux PINN, de la différentiation automatique et des points de bord."""

import pytest
import torch

from poisson_project.pinn import PINN, PINN_Dirichlet, laplacian_batch, residual
from poisson_project.problems_torch import u_exacte_torch, f_poisson_2d_torch
from poisson_project.sampling import generate_square_perimeter_points


def points_aleatoires(n=100):
    """Fournit n points reproductibles en double précision pour les tests."""
    generateur = torch.Generator().manual_seed(42)
    return torch.rand(n, 2, dtype=torch.float64, generator=generateur)


@pytest.mark.parametrize("model_class", [PINN, PINN_Dirichlet])
def test_size_in_out(model_class):
    model = model_class().double()
    sortie = model(points_aleatoires())
    assert sortie.shape == (100, 1)
    assert sortie.dtype == torch.float64


@pytest.mark.parametrize("model_class", [PINN, PINN_Dirichlet])
def test_nombre_parametres_entrainables(model_class):
    model = model_class()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 2241


def test_conditions_limites():
    X_bord = generate_square_perimeter_points(101)
    assert X_bord.shape == (400, 2)
    assert torch.unique(X_bord, dim=0).shape[0] == 400

    modele = PINN_Dirichlet().double()
    with torch.no_grad():
        valeurs_bord = modele(X_bord)
    torch.testing.assert_close(
        valeurs_bord, torch.zeros_like(valeurs_bord), rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("points_per_side", [2, 3, 11, 101])
def test_nombre_points_bord(points_per_side):
    points = generate_square_perimeter_points(points_per_side)
    assert points.shape == (4 * (points_per_side - 1), 2)
    assert torch.unique(points, dim=0).shape[0] == len(points)
    sur_bord = ((points[:, 0] == 0) | (points[:, 0] == 1)
                | (points[:, 1] == 0) | (points[:, 1] == 1))
    assert torch.all(sur_bord).item()


def test_laplacien_polynomial():
    def v(X):
        x = X[:, 0:1]
        y = X[:, 1:2]
        return x**2 + 3*y**2

    resultat = laplacian_batch(v, points_aleatoires())
    torch.testing.assert_close(
        resultat, torch.full((100, 1), 8.0, dtype=torch.float64),
        rtol=0, atol=1e-12,
    )


def test_laplacien_solution_exacte():
    X = points_aleatoires()
    torch.testing.assert_close(
        laplacian_batch(u_exacte_torch, X),
        -2 * torch.pi**2 * u_exacte_torch(X),
        rtol=0, atol=1e-12,
    )


def test_second_membre_solution_exacte():
    X = points_aleatoires()
    torch.testing.assert_close(
        f_poisson_2d_torch(X),
        2 * torch.pi**2 * u_exacte_torch(X),
        rtol=0, atol=1e-12,
    )


def test_residu_solution_exacte():
    X = points_aleatoires()
    resultat = residual(u_exacte_torch, X)
    torch.testing.assert_close(
        resultat, torch.zeros_like(resultat), rtol=0, atol=1e-12
    )


def test_residu_retropropagation():
    modele = PINN_Dirichlet().double()
    X = points_aleatoires(12)
    perte = residual(modele, X).square().mean()
    perte.backward()
    gradients = [p.grad for p in modele.parameters()]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().max() > 0
               for g in gradients)
