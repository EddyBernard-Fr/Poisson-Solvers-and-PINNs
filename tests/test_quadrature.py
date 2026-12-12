import numpy as np
import math
import pytest

from poisson_project.quadrature import second_membre_local_centre, integrer_triangle_dunavant_7, regle_dunavant_7
from poisson_project.problems import f_poisson_2d


def test_second_membre_poisson():
    P = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    V = second_membre_local_centre(P, f_poisson_2d)

    V_attendu = np.full(3, np.pi**2 / 4)

    np.testing.assert_allclose(
        V, V_attendu,
        rtol=0, atol=1e-14
    )

def test_second_membre_nul():

    P = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0]
        ])

    def f(x, y):
        return np.zeros_like(x)

    V = second_membre_local_centre(P, f)

    V_attendu = np.zeros(3)

    np.testing.assert_allclose(V, V_attendu, rtol=0, atol=1e-14)


def test_second_membre_ones():

    def f(x,y):
            return np.ones_like(x)

    P1 = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0]
        ])

    V1 = second_membre_local_centre(P1, f)

    V_attendu1 = np.full(3, 1/6)

    np.testing.assert_allclose(V1, V_attendu1, rtol=0, atol=1e-14)

    P2 = np.array([
                [1.0, 1.0],
                [3.0, 1.0],
                [1.0, 2.0]
            ])
    
    V2 = second_membre_local_centre(P2, f)
    
    V_attendu2 = np.full(3, 1/3)
    
    np.testing.assert_allclose(V2, V_attendu2, rtol=0, atol=1e-14)

@pytest.mark.parametrize(
    "p, q",
    [
        (p, q)
        for p in range(6)
        for q in range(6-p)
    ]
)
def test_dunavant_polynomes(p, q):

    P = np.array([
        [0., 0.],
        [1., 0.],
        [0., 1.]
    ])

    def g(x, y):
        return x**p * y**q

    resultat = integrer_triangle_dunavant_7(P, g)

    attendu = (
        math.factorial(p) * math.factorial(q)
        / math.factorial(p + q + 2)
    )

    np.testing.assert_allclose(
        resultat, attendu,
        rtol=0, atol=1e-13
    )


def test_somme_poids():

    L, w = regle_dunavant_7()

    np.testing.assert_allclose(
        np.sum(w), 1,
        rtol=0, atol=1e-13
    )


def test_somme_coordonnees_barycentrique():

    L, _ = regle_dunavant_7()

    np.testing.assert_allclose(
        L.sum(axis = 1), 1,
        rtol=0, atol=1e-13
    )


def test_points_quadrature_dans_triangle():

    P = np.array([
            [0., 0.],
            [1., 0.],
            [0., 1.]
        ])

    # Coordonnées des points de quadrature
    L, _ = regle_dunavant_7()
    Q = L @ P
        
    x = Q[:, 0]
    y = Q[:, 1]

    assert np.all(x >= 0)
    assert np.all(y >= 0)
    assert np.all(x+y <= 1)


def test_dunavant_fonction_constante_scalaire():

    P = np.array([
        [0., 0.],
        [1., 0.],
        [0., 1.]
    ])

    resultat = integrer_triangle_dunavant_7(
        P,
        lambda x, y: 1.0
    )

    np.testing.assert_allclose(
        resultat,
        0.5,
        rtol=0,
        atol=1e-13
    )



def test_dunavant_triangle_quelconque():

    P = np.array([
        [1., 1.],
        [3., 1.],
        [1., 2.]
    ])

    def g(x, y):
        return x+y

    resultat = integrer_triangle_dunavant_7(P, g)

    np.testing.assert_allclose(
        resultat, 3,
        rtol=0, atol=1e-13
    )