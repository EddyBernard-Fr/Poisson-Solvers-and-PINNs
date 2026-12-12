import numpy as np
import scipy.sparse as sp
import pytest
from poisson_project.finite_differences import construire_matrice_df_2d, resoudre_poisson_df_2d, points_interieurs_df_2d, construire_second_membre_df_2d
from poisson_project.problems import f_poisson_2d, u_exacte_2d

def test_matrice_df_dimensions():
    
    n = 5
    A = construire_matrice_df_2d(n)

    assert A.shape == (n*n, n*n)


def test_coef_matrice_df():
    
    n = 5
    h = 1./(n+1)
    A = construire_matrice_df_2d(n)

    # Extraction de la diagonale principale
    diagonale = A.diagonal()
    
    np.testing.assert_allclose(A.diagonal(), np.full(n*n, 4/h**2), rtol=0, atol=1e-12)

    M = A.toarray() if hasattr(A, "toarray") else np.asarray(A)

    # Voisins diagonaux (coins de grille : nord-est, sud-ouest, etc.)
    # Le schéma standard à 5 points ne relie PAS les points en diagonale sur la grille.
    for decalage in [n - 1, n + 1, -(n - 1), -(n + 1)]:
        if abs(decalage) < n**2:
            assert np.all(np.diag(M, k=decalage) == 0), f"Erreur : des voisins diagonaux sont reliés (diagonale {decalage} non nulle)."

    # 2. Vérification de l'absence de connexion entre fin de ligne et début de ligne suivante
    # Un point en fin de ligne j a l'indice k = j * n + (n - 1) = (j + 1) * n - 1.
    # Le point suivant dans le vecteur (k + 1) est le début de la ligne j + 1.
    for j in range(n - 1):
        fin_ligne = (j + 1) * n - 1
        debut_suivante = fin_ligne + 1

        assert M[fin_ligne, debut_suivante] == 0, (
            f"Erreur : connexion parasite détectée entre l'indice {fin_ligne} (fin"
            f" ligne {j}) et {debut_suivante} (début ligne {j+1})."
        )
        assert M[debut_suivante, fin_ligne] == 0, (
            f"Erreur : connexion parasite détectée entre l'indice {debut_suivante}"
            f" (début ligne {j+1}) et {fin_ligne} (fin ligne {j})."
        )

    # 3. Vérification des voisins horizontaux valides (à l'intérieur d'une même ligne)
    for j in range(n):
        for i in range(n - 1):
            k = j * n + i
            assert (
                M[k, k + 1] != 0 and M[k + 1, k] != 0
            ), f"Connexion horizontale manquante entre les points ({i},{j}) et ({i+1},{j})."


    for j in range(n):
        for i in range(n):
            k = j*n + i

            if i < n-1:
                np.testing.assert_allclose(
                    A[k, k+1], -1/h**2,
                    rtol=0, atol=1e-12
                )

            if j < n-1:
                np.testing.assert_allclose(
                    A[k, k+n], -1/h**2,
                    rtol=0, atol=1e-12
                )

    assert sp.isspmatrix_csr(A)
    assert A.nnz == 5*n*n - 4*n

def test_matrice_df_symetrie():
    
    n = 5
    h = 1./(n+1)
    A = construire_matrice_df_2d(n).toarray()
    np.testing.assert_allclose(A, A.T, rtol=0, atol=1e-14)


def test_matrice_df_definie_positive():

    n = 5
    h = 1./(n+1)
    A = construire_matrice_df_2d(5).toarray()
    valeurs_propres = np.linalg.eigvalsh(A)

    assert np.all(valeurs_propres > 0)


def test_spectre_matrice_df():
    n = 4
    h = 1./(n+1)
    A = construire_matrice_df_2d(n).toarray()

    W = np.linalg.eigvalsh(A)
    vp = np.zeros(n**2)
    counter = 0

    for k in range(n):
        for l in range(n):
            vp[counter] = (4./h**2)*(np.sin((k+1) * np.pi * h/2)**2 + np.sin((l+1) * np.pi * h/2)**2)
            counter = counter + 1

    np.testing.assert_allclose(W, np.sort(vp), rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize(
    "n, erreur_attendue",
    [
        (10, 0.0066868283079905),
        (20, 0.0018566664657398)
    ]
)

def test_solveur_df(n, erreur_attendue):

    U = resoudre_poisson_df_2d(n, f_poisson_2d)
    XY = points_interieurs_df_2d(n)
    U_exacte = u_exacte_2d(XY[:,0], XY[:,1])
    
    erreur = np.max(np.abs(U - U_exacte))

    np.testing.assert_allclose(
        erreur,
        erreur_attendue,
        rtol=1e-6,
        atol=1e-10
    )

    A = construire_matrice_df_2d(n)
    F = construire_second_membre_df_2d(n)

    residu = np.max(np.abs(A @ U - F))

    np.testing.assert_allclose(residu, 0, rtol=0, atol=1e-8)

    

def test_second_membre_personnalise():
    n = 3

    def f_test(x, y):
        return x + 2*y

    XY = points_interieurs_df_2d(n)

    F = construire_second_membre_df_2d(n, f_test)

    F_attendu = XY[:, 0] + 2*XY[:, 1]

    np.testing.assert_allclose(
        F, F_attendu, rtol=0, atol=1e-14
    )


def test_solveur_second_membre_personnalise():
    n = 3

    def f_test(x, y):
        return x + 2*y

    U = resoudre_poisson_df_2d(n, f_test)
    A = construire_matrice_df_2d(n)
    XY = points_interieurs_df_2d(n)

    F_attendu = XY[:, 0] + 2*XY[:, 1]

    np.testing.assert_allclose(
        A @ U,
        F_attendu,
        rtol=0,
        atol=1e-12
    )


def test_numerotation_points_df_2d():

    XY = points_interieurs_df_2d(3)

    attendu = np.array([
        [0.25, 0.25],
        [0.50, 0.25],
        [0.75, 0.25],
        [0.25, 0.50],
        [0.50, 0.50],
        [0.75, 0.50],
        [0.25, 0.75],
        [0.50, 0.75],
        [0.75, 0.75]
    ])

    assert XY.shape == (9, 2)

    np.testing.assert_allclose(
        XY, attendu,
        rtol=0, atol=1e-15
    )