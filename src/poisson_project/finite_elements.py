"""Éléments finis P1 pour le problème de Poisson en dimension 2.

Ce module construit un maillage triangulaire structuré du carré unité,
calcule les gradients et matrices de rigidité élémentaires, assemble le
système global et résout le problème avec conditions de Dirichlet homogènes.
L'intégration numérique du second membre local est définie dans le
module ``quadrature``.
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from poisson_project._validation import _valider_n
from poisson_project.problems import f_poisson_2d
from poisson_project.quadrature import second_membre_local_centre


def construire_maillage(n):
    """Construit une triangulation structurée du carré unité.

    Parameters
    ----------
    n : int
        Nombre de sommets strictement intérieurs par direction (n >= 1).
        Le pas du maillage vaut h = 1/(n+1).

    Returns
    -------
    C : numpy.ndarray, shape ((n+2)**2, 2)
        Coordonnées de tous les sommets, y compris ceux du bord.
        ``C[k]`` contient les coordonnées (x, y) du sommet k.
    I : numpy.ndarray, shape (2*(n+1)**2, 3)
        Connectivité des triangles : chaque ligne donne les trois indices
        de sommets d'un triangle, dans le sens trigonométrique.

    Raises
    ------
    ValueError
        Si n n'est pas un entier strictement positif.

    Notes
    -----
    Avec m = n+2, le sommet de coordonnées (i*h, j*h) porte l'indice
    k = j*m + i, pour 0 <= i,j < m. L'indice i (direction x) varie
    en premier.

    Chaque cellule carrée, dont le sommet inférieur gauche a l'indice k,
    est coupée suivant la diagonale inférieur gauche -- supérieur droit.
    Les deux triangles ont pour indices de sommets :

        (k, k+1, k+m+1) et (k, k+m+1, k+m).

    Le maillage possède (n+2)**2 sommets et 2*(n+1)**2 triangles.
    Chaque triangle a une aire égale à h**2/2.
    """
    _valider_n(n)

    m = n + 2

    x = np.linspace(0.0, 1.0, m)
    y = np.linspace(0.0, 1.0, m)
    XX, YY = np.meshgrid(x, y, indexing="xy")
    C = np.column_stack((XX.ravel(), YY.ravel()))

    j, i = np.meshgrid(
        np.arange(n + 1),
        np.arange(n + 1),
        indexing="ij",
    )
    k = (j * m + i).ravel()

    I = np.empty((2 * (n + 1)**2, 3), dtype=int)
    I[0::2] = np.column_stack((k, k + 1, k + m + 1))
    I[1::2] = np.column_stack((k, k + m + 1, k + m))

    return C, I


def gradients_locaux(P):
    """Calcule les gradients des trois fonctions de base P1 d'un triangle.

    Parameters
    ----------
    P : numpy.ndarray, shape (3, 2)
        Coordonnées des trois sommets du triangle, dans l'ordre local
        P1, P2, P3. Les sommets doivent être non alignés.

    Returns
    -------
    G : numpy.ndarray, shape (3, 2)
        Matrice dont la ligne a contient les deux composantes du gradient
        de la fonction de base barycentrique locale phi_a (a = 1, 2, 3).
        Chaque gradient est constant sur le triangle.

    Raises
    ------
    numpy.linalg.LinAlgError
        Si la matrice géométrique est singulière (triangle dégénéré).

    Notes
    -----
    Sur le triangle de référence de sommets (0,0), (1,0), (0,1),
    les gradients des fonctions de base sont les lignes de

        G_ref = [[-1, -1], [1, 0], [0, 1]].

    En posant B = [P2-P1, P3-P1] (les vecteurs sont les colonnes),
    la transformation affine donne G = G_ref @ inv(B).
    La fonction utilise une résolution linéaire plutôt qu'une
    inversion explicite. L'orientation des sommets peut être quelconque.
    """
    B = np.column_stack((P[1] - P[0], P[2] - P[0]))
    G_ref = np.array([
        [-1.0, -1.0],
        [ 1.0,  0.0],
        [ 0.0,  1.0],
    ])

    return np.linalg.solve(B.T, G_ref.T).T


def matrice_rigidite_locale(P):
    """Construit la matrice de rigidité d'un élément triangulaire P1.

    Parameters
    ----------
    P : numpy.ndarray, shape (3, 2)
        Coordonnées des trois sommets non alignés du triangle.

    Returns
    -------
    K : numpy.ndarray, shape (3, 3)
        Matrice de rigidité locale du Laplacien, de coefficients

            K[a, b] = intégrale_T grad(phi_a) . grad(phi_b) dx dy.

    Raises
    ------
    numpy.linalg.LinAlgError
        Si le triangle est dégénéré et que la matrice géométrique
        est singulière.

    Notes
    -----
    Avec B = [P2-P1, P3-P1] et G la matrice des gradients locaux,

        aire(T) = abs(det(B))/2,
        K = aire(T) * G @ G.T.

    Cette formule est exacte : les gradients des fonctions P1 sont
    constants sur le triangle. La matrice est symétrique,
    semi-définie positive, de rang 2, et son noyau est engendré
    par le vecteur (1, 1, 1). La matrice ne dépend pas du choix
    de l'orientation, à permutation correspondante des indices près.
    """
    B = np.column_stack((P[1] - P[0], P[2] - P[0]))
    aire = 0.5 * abs(np.linalg.det(B))
    G = gradients_locaux(P)

    return aire * (G @ G.T)


def assembler_systeme_ef_2d(C, I, f=f_poisson_2d):
    """Assemble la matrice de rigidité et le second membre globaux P1.

    Parameters
    ----------
    C : numpy.ndarray, shape (N, 2)
        Coordonnées des N sommets du maillage. ``C[k]`` contient les
        coordonnées du sommet d'indice global k.
    I : numpy.ndarray, shape (M, 3)
        Connectivité des M triangles. ``I[t]`` contient les trois indices
        globaux des sommets du triangle t, tous distincts et valides.
        Les triangles sont supposés non dégénérés.
    f : callable, optional
        Second membre f(x, y), évalué aux centres de gravité des triangles.
        Il doit accepter deux coordonnées scalaires et renvoyer un scalaire.
        Par défaut, ``f_poisson_2d``.

    Returns
    -------
    K : scipy.sparse.csr_matrix, shape (N, N)
        Matrice de rigidité globale, assemblée avant l'imposition des
        conditions de Dirichlet, au format creux CSR.
    F : numpy.ndarray, shape (N,)
        Vecteur global du second membre, assemblé avec une quadrature
        au centre de gravité sur chaque triangle.

    Notes
    -----
    La matrice élémentaire K_T est calculée exactement pour les fonctions
    P1, dont les gradients sont constants par triangle. Pour le second
    membre local, on utilise l'approximation

        F_T[a] ≈ (aire(T) / 3) * f(G_T),    a = 0, 1, 2,

    où G_T est le centre de gravité du triangle.

    La matrice K est symétrique et semi-définie positive sur un maillage
    conforme non dégénéré ; les constantes appartiennent à son noyau.
    Aucune condition aux limites n'est imposée à ce stade. La réduction
    aux sommets intérieurs est effectuée dans ``resoudre_poisson_ef_2d``.

    Les formes et les indices des tableaux d'entrée ne sont pas vérifiés
    explicitement par cette fonction.
    """
    K = lil_matrix((len(C), len(C)), dtype=np.float64)
    F = np.zeros(len(C), dtype=np.float64)

    for sommets in I:
        P = C[sommets]
        K[np.ix_(sommets, sommets)] += matrice_rigidite_locale(P)
        F[sommets] += second_membre_local_centre(P, f)

    return K.tocsr(), F


def indices_interieurs_ef_2d(n):
    """Renvoie les indices globaux des sommets strictement intérieurs.

    Parameters
    ----------
    n : int
        Nombre de sommets strictement intérieurs par direction, n >= 1.

    Returns
    -------
    idx : numpy.ndarray, shape (n*n,)
        Indices globaux des degrés de liberté intérieurs, dans l'ordre
        où l'abscisse varie en premier, puis l'ordonnée.

    Raises
    ------
    ValueError
        Si n n'est pas un entier strictement positif.

    Notes
    -----
    Le maillage comporte m = n+2 sommets par direction, y compris le bord.
    Un sommet intérieur (i, j), avec 1 <= i,j <= n, a pour indice global

        k = j*m + i.

    Les sommets du bord sont exclus, conformément à l'imposition de
    conditions de Dirichlet homogènes par élimination des inconnues.
    """
    _valider_n(n)

    m = n + 2
    indices = np.arange(m*m).reshape(m, m)
    idx = indices[1:-1, 1:-1].ravel()

    return idx


def resoudre_poisson_ef_2d(n, f=f_poisson_2d):
    """Résout le problème de Poisson 2D par éléments finis P1.

    Parameters
    ----------
    n : int
        Nombre de sommets intérieurs par direction, n >= 1. Le pas de
        maillage structuré vaut h = 1/(n+1).
    f : callable, optional
        Second membre de l'équation -Delta u = f sur (0, 1)^2.
        Il doit accepter deux coordonnées scalaires et renvoyer un scalaire.
        Par défaut, ``f_poisson_2d``.

    Returns
    -------
    C : numpy.ndarray, shape ((n+2)**2, 2)
        Coordonnées de tous les sommets du maillage, y compris le bord.
    I : numpy.ndarray, shape (2*(n+1)**2, 3)
        Connectivité des triangles, avec des indices dans ``C``.
    U_complet : numpy.ndarray, shape ((n+2)**2,)
        Valeurs nodales de la solution approchée. Les valeurs aux sommets
        du bord sont exactement nulles.

    Raises
    ------
    ValueError
        Si n n'est pas un entier strictement positif.

    Notes
    -----
    On cherche u_h dans l'espace des éléments finis P1 continus,
    s'annulant au bord de (0, 1)^2, tel que

        intégrale_Omega grad(u_h) . grad(v_h)
            = intégrale_Omega f * v_h,

    pour toute fonction test v_h du même espace. Le second membre est
    approché par la quadrature au centre de gravité de chaque triangle.

    Après assemblage, on extrait les indices intérieurs idx et on résout

        K[idx, idx] * U_int = F[idx]

    avec ``scipy.sparse.linalg.spsolve``. Les valeurs au bord sont ensuite
    réinsérées comme zéros. La matrice réduite est symétrique définie
    positive pour le maillage considéré.
    """
    _valider_n(n)

    C, I = construire_maillage(n)
    K, F = assembler_systeme_ef_2d(C, I, f)
    idx = indices_interieurs_ef_2d(n)

    K_reduite = K[idx][:, idx]
    F_reduit = F[idx]

    U = spsolve(K_reduite, F_reduit)
    U_complet = np.zeros(len(F))
    U_complet[idx] = U

    return C, I, U_complet
