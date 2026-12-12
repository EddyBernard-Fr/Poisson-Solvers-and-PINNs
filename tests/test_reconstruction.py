"""Tests unitaires des deux reconstructions continues sur maillage carré."""

import numpy as np
import pytest

from poisson_project.reconstruction import (
    interpoler_df_bilineaire,
    interpoler_ef_p1,
)


@pytest.mark.parametrize("interpoler", [interpoler_df_bilineaire, interpoler_ef_p1])
def test_reproduction_affine(interpoler):
    """Les reconstructions reproduisent une fonction affine exacte."""
    n = 5
    t = np.linspace(0, 1, n + 2)
    xx, yy = np.meshgrid(t, t, indexing="xy")
    U_noeuds = (2 + 3*xx - 4*yy).ravel()
    X = np.array([[0, 0], [1, 1], [.25, .6], [.75, .12], [0, .34]])
    attendu = 2 + 3*X[:, 0] - 4*X[:, 1]
    np.testing.assert_allclose(interpoler(U_noeuds, X, n), attendu, atol=1e-14)


@pytest.mark.parametrize("interpoler", [interpoler_df_bilineaire, interpoler_ef_p1])
def test_valeurs_nodales_et_bord(interpoler):
    """Reproduction des valeurs aux nœuds et de la condition au bord."""
    n = 3
    V = np.zeros((n + 2, n + 2))
    V[1:-1, 1:-1] = np.arange(1, n*n + 1).reshape(n, n)
    t = np.linspace(0, 1, n + 2)
    xx, yy = np.meshgrid(t, t, indexing="xy")
    X = np.column_stack((xx.ravel(), yy.ravel()))
    np.testing.assert_allclose(interpoler(V, X, n), V.ravel(), atol=1e-14)


def test_p1_et_bilineaire_sont_differents_entre_les_noeuds():
    """Une bosse au sommet NE donne des valeurs locales différentes."""
    n = 1
    V = np.zeros((3, 3))
    V[1, 1] = 1.0
    # Dans la cellule inférieure gauche : s=0.8, t=0.2.
    X = np.array([[.4, .1]])
    np.testing.assert_allclose(interpoler_ef_p1(V, X, n), [0.2], atol=1e-14)
    np.testing.assert_allclose(interpoler_df_bilineaire(V, X, n), [0.16], atol=1e-14)


@pytest.mark.parametrize("interpoler", [interpoler_df_bilineaire, interpoler_ef_p1])
def test_point_hors_domaine(interpoler):
    with pytest.raises(ValueError):
        interpoler(np.zeros((4, 4)), np.array([[1.1, 0.5]]), n=2)
