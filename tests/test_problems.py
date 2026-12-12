import numpy as np
import pytest

from poisson_project.problems import u_exacte_2d, u_exacte_1d, f_poisson_1d, f_poisson_2d, gradient_u_exacte_2d


def test_solution_centre():
    valeur = u_exacte_2d(0.5, 0.5)

    np.testing.assert_allclose(valeur, 1.0, atol=1e-14)


@pytest.mark.parametrize("alpha, beta",[(0.0, 0.0),(1.0, 1.0),(2.0, -1.0),(-3.0, 4.0)])

def test_solution_1d_limit_conditions(alpha, beta):
    valeur_bord_gauche = u_exacte_1d(0, alpha, beta)
    valeur_bord_droit = u_exacte_1d(1, alpha, beta)

    np.testing.assert_allclose(valeur_bord_gauche, alpha, atol=1e-14)

    np.testing.assert_allclose(valeur_bord_droit, beta, atol=1e-14)


def test_solution_2d_limit_conditions():
    valeur_bottom = u_exacte_2d(0.5, 0)
    valeur_right = u_exacte_2d(1, 0.5)
    valeur_top = u_exacte_2d(0.5, 1)
    valeur_left = u_exacte_2d(0, 0.5)

    np.testing.assert_allclose(valeur_bottom, 0, atol=1e-14)

    np.testing.assert_allclose(valeur_right, 0, atol=1e-14)

    np.testing.assert_allclose(valeur_top, 0, atol=1e-14)
    
    np.testing.assert_allclose(valeur_left, 0, atol=1e-14)


def test_second_membre_1d():
    valeur_gauche = f_poisson_1d(0)
    valeur_centre = f_poisson_1d(0.5)
    valeur_droite = f_poisson_1d(1)

    np.testing.assert_allclose(valeur_gauche, 0.0, atol=1e-14)

    np.testing.assert_allclose(valeur_centre, np.pi**2, atol=1e-14)

    np.testing.assert_allclose(valeur_droite, 0.0, atol=1e-14)


def test_second_membre_2d():
    valeur_coin_inf_gauche = f_poisson_2d(0, 0)
    valeur_coin_inf_droit = f_poisson_2d(1, 0)
    valeur_coin_sup_gauche = f_poisson_2d(0, 1)
    valeur_coin_sup_droit = f_poisson_2d(1, 1)
    valeur_centre = f_poisson_2d(0.5, 0.5)

    np.testing.assert_allclose(valeur_coin_inf_gauche, 0.0, atol=1e-14)

    np.testing.assert_allclose(valeur_coin_inf_droit, 0.0, atol=1e-14)

    np.testing.assert_allclose(valeur_coin_sup_gauche, 0.0, atol=1e-14)

    np.testing.assert_allclose(valeur_coin_sup_droit, 0.0, atol=1e-14)

    np.testing.assert_allclose(valeur_centre, 2*np.pi**2, atol=1e-14)


def test_second_membre_2d_point_interieur():

    resultat = f_poisson_2d(0.5, 1/6)

    np.testing.assert_allclose(resultat, np.pi**2, rtol=0, atol=1e-14)


def test_solution_exacte_2d_point_interieur():

    resultat = u_exacte_2d(0.5, 1/6)

    np.testing.assert_allclose(resultat, 0.5, rtol=0, atol=1e-14)


def test_vectorisation_1d():
    entree = np.array([0.0, 0.5, 1.0])
    resultat_solution = u_exacte_1d(entree)
    resultat_second_membre = f_poisson_1d(entree) 
    
    # Vérifie que la forme et le type sont conservés
    assert isinstance(resultat_solution, np.ndarray)
    assert resultat_solution.shape == entree.shape
    assert isinstance(resultat_second_membre, np.ndarray)
    assert resultat_second_membre.shape == entree.shape
    
    # Vérifie que chaque élément correspond au calcul scalaire individuel
    attendu = np.array([u_exacte_1d(val) for val in entree])
    np.testing.assert_allclose(resultat_solution, attendu)
    attendu = np.array([f_poisson_1d(val) for val in entree])
    np.testing.assert_allclose(resultat_second_membre, attendu)


def test_vectorisation_2d():
    entree_2d = np.array([
        [0.0, 0.1],
        [0.25, 0.4],
        [0.5, 0.65],
        [0.8, 0.9],
        [0.95, 1.0]
    ])
    x = entree_2d[:, 0] 
    y = entree_2d[:, 1]
    resultat_solution = u_exacte_2d(x, y)
    resultat_second_membre = f_poisson_2d(x, y) 
    
    # Vérifie que la forme et le type sont conservés
    assert isinstance(resultat_solution, np.ndarray)
    assert resultat_solution.shape == x.shape
    assert isinstance(resultat_second_membre, np.ndarray)
    assert resultat_second_membre.shape == x.shape
    
    # Vérifie que chaque élément correspond au calcul scalaire individuel
    attendu = np.array([u_exacte_2d(xi, yi) for xi, yi in entree_2d])
    np.testing.assert_allclose(resultat_solution, attendu)
    attendu = np.array([f_poisson_2d(xi, yi) for xi, yi in entree_2d])
    np.testing.assert_allclose(resultat_second_membre, attendu)


def test_vectorisation_grille_2d():

    x = np.array([0.0, 0.5, 1.0])
    y = np.array([0.0, 0.5, 1.0])

    X, Y = np.meshgrid(x, y, indexing="ij")

    U = u_exacte_2d(X, Y)

    attendu = np.array([
        [0., 0., 0.],
        [0., 1., 0.],
        [0., 0., 0.]
    ])

    assert U.shape == (3, 3)

    np.testing.assert_allclose(
        U,
        attendu,
        rtol=0,
        atol=1e-14
    )


def test_broadcasting_2d():

    x = np.array([0.0, 0.5, 1.0])
    y = np.array([0.25, 0.5])

    U = u_exacte_2d(
        x[:, None],
        y[None, :]
    )

    assert U.shape == (3, 2)

    attendu = np.array([
        [0., 0.],
        [np.sqrt(2)/2, 1.],
        [0., 0.]
    ])

    np.testing.assert_allclose(
        U,
        attendu,
        rtol=0,
        atol=1e-14
    )


def test_gradient_u_exacte_2d():

    grad_0 = gradient_u_exacte_2d(0,0)

    attendu_0 = (0, 0)

    np.testing.assert_allclose(
            grad_0,
            attendu_0,
            rtol=0,
            atol=1e-14
        )

    grad_un_demi = gradient_u_exacte_2d(0.5,0.5)
    
    attendu_un_demi = (0, 0)
    
    np.testing.assert_allclose(
            grad_un_demi,
            attendu_un_demi,
            rtol=0,
            atol=1e-14
        )

    grad_1 = gradient_u_exacte_2d(1,1)
    
    attendu_1 = (0, 0)
    
    np.testing.assert_allclose(
            grad_1,
            attendu_1,
            rtol=0,
            atol=1e-14
        )

    grad_un_quart = gradient_u_exacte_2d(0.25,0.25)
    
    attendu_un_quart = (np.pi/2, np.pi/2)
    
    np.testing.assert_allclose(
            grad_un_quart,
            attendu_un_quart,
            rtol=0,
            atol=1e-14
        )  

        
    grad_un_quart_un_demi = gradient_u_exacte_2d(0.25,0.5)
     
    attendu_un_quart_un_demi = (np.pi * np.sqrt(2)/2, 0)
     
    np.testing.assert_allclose(
             grad_un_quart_un_demi,
             attendu_un_quart_un_demi,
             rtol=0,
             atol=1e-14
         )    


    grad_un_demi_un_quart = gradient_u_exacte_2d(0.5,0.25)
    
    attendu_un_demi_un_quart = (0, np.pi * np.sqrt(2)/2)
    
    np.testing.assert_allclose(
            grad_un_demi_un_quart,
            attendu_un_demi_un_quart,
            rtol=0,
            atol=1e-14
        )  


def test_size_gradient_u_exacte_2d():

    X = np.array([0, 0.25, 0.5, 1.])
    Y = np.array([0, 0.25, 0.5, 1.])

    np.testing.assert_allclose(
            gradient_u_exacte_2d(X, Y).shape,
            (4, 2),
            rtol=0,
            atol=1e-14
        )