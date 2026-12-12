
import pytest
import numpy as np
import scipy.sparse as sp

from poisson_project.finite_elements import construire_maillage, matrice_rigidite_locale, gradients_locaux, assembler_systeme_ef_2d, indices_interieurs_ef_2d, resoudre_poisson_ef_2d
from poisson_project.problems import f_poisson_2d, u_exacte_2d
from poisson_project.finite_differences import construire_matrice_df_2d
from poisson_project.evaluation import erreurs_ef_2d

@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_dimensions_maillage(n):

    C, I = construire_maillage(n)

    assert C.shape == ((n+2)**2, 2)
    assert I.shape == (2*(n+1)**2, 3)

    assert np.all(I >= 0)
    assert np.all(I < len(C))


def test_matrice_rigidite_locale_reference():

    h = 0.2

    P = np.array([
        [0.0, 0.0],
        [h, 0.0],
        [h, h]
    ])

    K = matrice_rigidite_locale(P)

    attendu = 0.5 * np.array([
        [ 1, -1,  0],
        [-1,  2, -1],
        [ 0, -1,  1]
    ])

    np.testing.assert_allclose(
        K, attendu,
        rtol=0, atol=1e-14
    )


# Symétrie : K^T = (K^T)^T
def test_symetrie_locale():
    h = 0.2
    
    P = np.array([
        [0.0, 0.0],
        [h, 0.0],
        [h, h]
    ])
    
    K = matrice_rigidite_locale(P)

    assert np.allclose(K, K.T, atol=1e-12), "La matrice K^T n'est pas symétrique."


# Somme nulle des lignes : K^T @ 1 = 0
def test_somme_nulle_lignes_locale():
    h = 0.2
        
    P = np.array([
        [0.0, 0.0],
        [h, 0.0],
        [h, h]
    ])
        
    K = matrice_rigidite_locale(P)
    vecteur_un = np.ones(3)
    assert np.allclose(K @ vecteur_un, np.zeros(3), atol=1e-12), ("La somme des lignes de K^T n'est pas nulle.")


# Semi-définition positive : c^T K^T c >= 0 (et valeurs propres >= 0)
def test_semi_definie_positive_locale():
    h = 0.2
        
    P = np.array([
        [0.0, 0.0],
        [h, 0.0],
        [h, h]
    ])
        
    K = matrice_rigidite_locale(P)

    # Vérification via les valeurs propres (K_T étant symétrique, on utilise eigvalsh)
    valeurs_propres = np.linalg.eigvalsh(K)
    assert np.all(valeurs_propres >= -1e-12), (f"Valeurs propres négatives détectées : {valeurs_propres}")

    # Vérification aléatoire de la forme quadratique c^T K^T c >= 0
    rng = np.random.default_rng(42)
    for _ in range(50):
        c = rng.standard_normal(3)
        energie = c.T @ K @ c
        assert energie >= -1e-12, f"Énergie négative trouvée : {energie}"


# Noyau constitué uniquement des vecteurs constants : ker(K^T) = Vect{(1, 1, 1)}
def test_noyau_vecteurs_constants_locale():

    P = np.array([
        [0.0, 0.0],
        [0.2, 0.0],
        [0.2, 0.2]
    ])

    K = matrice_rigidite_locale(P)

    np.testing.assert_allclose(
        K @ np.ones(3),
        np.zeros(3),
        rtol=0,
        atol=1e-12
    )

    assert np.linalg.matrix_rank(K, tol=1e-12) == 2


def test_orientation_triangles():

    C, I = construire_maillage(4)

    for sommets in I:
        P = C[sommets]

        B = np.column_stack((
            P[1] - P[0],
            P[2] - P[0]
        ))

        assert np.linalg.det(B) > 0


#  Conservation de l'aire totale du domaine [0, 1]^2
@pytest.mark.parametrize("n", [1, 4, 10])
def test_somme_aires_carre_unite(n):
    C, I = construire_maillage(n)

    aire_totale = 0

    for sommets in I:
        P = C[sommets]

        B = np.column_stack((
            P[1] - P[0],
            P[2] - P[0]
        ))

        aire_totale += 0.5 * abs(np.linalg.det(B))

    aire_attendue = 1.0  # Aire du carré [0, 1]^2

    assert np.isclose(aire_totale, aire_attendue, atol=1e-12), (f"Pour n={n}, somme des aires = {aire_totale}, attendu = {aire_attendue}")


@pytest.mark.parametrize("P", [
    np.array([
        [0.0, 0.0],
        [0.2, 0.0],
        [0.2, 0.2]
    ]),
    np.array([
        [0.1, 0.2],
        [0.8, 0.3],
        [0.2, 0.9]
    ]),
    np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0]
    ])
])
def test_gradients_barycentriques(P):

    G = gradients_locaux(P)

    assert G.shape == (3, 2)

    # Partition de l'unité
    np.testing.assert_allclose(
        G.sum(axis=0),
        np.zeros(2),
        rtol=0,
        atol=1e-12
    )

    # Reproduction des coordonnées affines
    np.testing.assert_allclose(
        P.T @ G,
        np.eye(2),
        rtol=0,
        atol=1e-12
    )


@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_aires_triangles(n):

    C, I = construire_maillage(n)

    P = C[I]

    v1 = P[:, 1] - P[:, 0]
    v2 = P[:, 2] - P[:, 0]

    detB = (
        v1[:, 0] * v2[:, 1]
        - v1[:, 1] * v2[:, 0]
    )

    h = 1.0 / (n+1)

    np.testing.assert_allclose(
        detB,
        np.full(len(I), h**2),
        rtol=0,
        atol=1e-12
    )


# Symétrie : K = K^T
def test_symetrie_globale():

    n=4
    C, I = construire_maillage(n)
    K, _ = assembler_systeme_ef_2d(C, I, f_poisson_2d)

    assert np.allclose(K.toarray(), K.toarray().T, rtol=0, atol=1e-12), "La matrice K n'est pas symétrique."


# Somme nulle des lignes : K^T @ 1 = 0
def test_somme_nulle_lignes_globale():

    n=4
    C, I = construire_maillage(n)
    K, _ = assembler_systeme_ef_2d(C, I, f_poisson_2d)
    
    vecteur_un = np.ones(len(C))
    assert np.allclose(K @ vecteur_un, np.zeros(len(C)), atol=1e-12), ("La somme des lignes de K n'est pas nulle.")


# Semi-définition positive : c^T K^T c >= 0 (et valeurs propres >= 0)
def test_definie_positive_matrice_reduite():
    
    n=4
    C, I = construire_maillage(n)
    K, _ = assembler_systeme_ef_2d(C, I, f_poisson_2d)
    idx = indices_interieurs_ef_2d(n)
        
    K_reduite = K[idx][:, idx]

    # Vérification via les valeurs propres (K_réduite étant symétrique, on utilise eigvalsh)
    valeurs_propres = np.linalg.eigvalsh(K_reduite.toarray())
    assert np.all(valeurs_propres > 1e-12), (f"Valeurs propres négatives détectées : {valeurs_propres}")


def test_residu_algebrique_ef():
    
    n=4
    C, I = construire_maillage(n)
    K, F = assembler_systeme_ef_2d(C, I, f_poisson_2d)
    idx = indices_interieurs_ef_2d(n)
        
    K_reduite = K.tocsr()[idx][:, idx]
    F_reduit = F[idx]
    
    C, I, U_complet = resoudre_poisson_ef_2d(n, f_poisson_2d)
        
    np.testing.assert_allclose(
            np.max(np.abs(K_reduite @ U_complet[idx] - F_reduit)),
            0,
            rtol=0,
            atol=1e-12
        )

def test_non_regression_ef():
    
    n=4
    C, I, U_complet = resoudre_poisson_ef_2d(n, f_poisson_2d)
        
    np.testing.assert_allclose(
            np.max(np.abs(U_complet - u_exacte_2d(C[:, 0], C[:, 1]))),
            0.05110665618,
            rtol=0,
            atol=1e-11
        )


def test_comparaison_matrices_df_ef():
    n = 4
    h = 1.0 / (n+1)

    C, I = construire_maillage(n)
    K, _ = assembler_systeme_ef_2d(C, I)

    idx = indices_interieurs_ef_2d(n)
    K_reduite = K[idx][:, idx]

    A_df = construire_matrice_df_2d(n)

    np.testing.assert_allclose(
        K_reduite.toarray(),
        h**2 * A_df.toarray(),
        rtol=0,
        atol=1e-12
    )





@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_assemblage_second_membre_constant(n):

    C, I = construire_maillage(n)

    K, F = assembler_systeme_ef_2d(
        C, I,
        lambda x, y: 1.0
    )

    h = 1.0 / (n + 1)
    idx = indices_interieurs_ef_2d(n)

    # La matrice doit être au format CSR
    assert sp.isspmatrix_csr(K)

    # Intégrale globale de la partition de l'unité
    np.testing.assert_allclose(
        np.sum(F), 1.0,
        rtol=0, atol=1e-12
    )

    # Contribution aux sommets intérieurs
    np.testing.assert_allclose(
        F[idx],
        np.full(n*n, h**2),
        rtol=0, atol=1e-12
    )


def test_conditions_dirichlet_ef():
    C, I, U = resoudre_poisson_ef_2d(4)

    x, y = C[:, 0], C[:, 1]

    sur_bord = (
        np.isclose(x, 0)
        | np.isclose(x, 1)
        | np.isclose(y, 0)
        | np.isclose(y, 1)
    )

    np.testing.assert_array_equal(
        U[sur_bord],
        np.zeros(np.count_nonzero(sur_bord))
    )


def test_solveur_second_membre_nul():
    C, I, U = resoudre_poisson_ef_2d(
        4,
        lambda x, y: 0.0
    )

    np.testing.assert_allclose(
        U,
        np.zeros(len(C)),
        rtol=0,
        atol=1e-14
    )


def test_indice_interieur():

    idx = indices_interieurs_ef_2d(2)

    np.testing.assert_allclose(
        idx,
        [5, 6, 9, 10],
        rtol=0,
        atol=1e-14
    )



@pytest.mark.parametrize("n", [1, 4, 10])
def test_reproduction_affine(n):

    # Fonction affine exacte
    def v(x, y):
        return 1.0 + 2.0*x - 3.0*y

    # Son gradient constant
    def gradient_v(x, y):
        return np.stack((
            2.0 * np.ones_like(x),
            -3.0 * np.ones_like(y)
        ), axis=-1)

    # Construction du maillage
    C, I = construire_maillage(n)

    # Valeurs exactes aux sommets
    U = v(C[:, 0], C[:, 1])

    # Erreurs de l'interpolant P1
    E_L2, E_H1 = erreurs_ef_2d(
        C, I, U,
        u_exacte=v,
        gradient_exact=gradient_v
    )

    np.testing.assert_allclose(
        E_L2, 0.0,
        rtol=0, atol=1e-12
    )

    np.testing.assert_allclose(
        E_H1, 0.0,
        rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("n", [1, 4, 10])
def test_reproduction_quadratique(n):

    # Fonction affine exacte
    def v(x, y):
        return x**2 + y**2

    # Son gradient constant
    def gradient_v(x, y):
        return np.stack((
            2.0 * x,
            2.0 * y
        ), axis=-1)

    # Construction du maillage
    C, I = construire_maillage(n)

    # Valeurs exactes aux sommets
    U = v(C[:, 0], C[:, 1])

    # Erreurs de l'interpolant P1
    E_L2, E_H1 = erreurs_ef_2d(
        C, I, U,
        u_exacte=v,
        gradient_exact=gradient_v
    )

    assert E_L2 > 0
    assert E_H1 > 0
    

def test_erreurs_connues():

    C, I, U_complet = resoudre_poisson_ef_2d(4, )
    erreurs_L2, erreurs_H1 = erreurs_ef_2d(C, I, U_complet, )

    np.testing.assert_allclose(
            erreurs_L2, 0.061753,
            rtol=1e-3, atol=1e-12
        )

    np.testing.assert_allclose(
            erreurs_H1, 0.682089,
            rtol=1e-3, atol=1e-12
        )


def test_erreurs_decroissante():

    liste_n = [4, 8, 16]

    erreurs_L2 = []
    erreurs_H1 = []

    for n in liste_n:
        # Résoudre l'EDP
        
        C, I, U_complet = resoudre_poisson_ef_2d(n, )

        # Calculer les erreurs fonctionnelles
        
        erreurs_L2_n, erreurs_H1_n = erreurs_ef_2d(C, I, U_complet, )

        # Enregistrer les résultats
        erreurs_L2.append(erreurs_L2_n)
        erreurs_H1.append(erreurs_H1_n)

    erreurs_L2 = np.asarray(erreurs_L2)
    erreurs_H1 = np.asarray(erreurs_H1)

    assert np.all(np.diff(erreurs_L2) < 0)
    assert np.all(np.diff(erreurs_H1) < 0)