"""Quadrature numérique locale pour les éléments finis triangulaires P1.

Les fonctions de ce module évaluent les contributions au second membre
sur des triangles du plan. L'assemblage global est réalisé dans le module
``finite_elements``.
"""

import numpy as np


def second_membre_local_centre(P, f):
    """Approche le second membre élémentaire P1 par la règle du centre.

    Parameters
    ----------
    P : numpy.ndarray, shape (3, 2)
        Coordonnées des trois sommets d'un triangle non dégénéré. Leur
        orientation peut être quelconque.
    f : callable
        Fonction f(x, y), acceptant deux coordonnées scalaires et
        renvoyant une valeur scalaire du second membre.

    Returns
    -------
    F_local : numpy.ndarray, shape (3,)
        Approximation des trois intégrales de f * phi_a sur le triangle,
        dans l'ordre des sommets P[0], P[1] et P[2].

    Notes
    -----
    Pour les trois fonctions barycentriques P1, on cherche les intégrales

        F_local[a] = intégrale_T f(x, y) * phi_a(x, y) dx dy.

    En notant G_T le centre de gravité et aire(T) l'aire du triangle,
    la quadrature au centre de gravité donne

        F_local[a] ≈ (aire(T) / 3) * f(G_T),  a = 0, 1, 2.

    La règle du centre de gravité intègre exactement les fonctions affines.
    Appliquée à f * phi_a, elle est donc exacte pour f constant, mais pas
    nécessairement pour f affine non constant ou pour une fonction générale.

    Le triangle doit être non dégénéré, mais cette condition n'est pas
    vérifiée explicitement par la fonction.
    """
    B = np.column_stack((P[1] - P[0], P[2] - P[0]))
    aire = 0.5 * abs(np.linalg.det(B))
    G = P.mean(axis=0)

    return np.full(3, (aire / 3.0) * f(G[0], G[1]))


def regle_dunavant_7():
    """
    Fournit la règle de quadrature triangulaire de Dunavant
    à sept points, exacte pour les polynômes de degré total
    inférieur ou égal à 5.

    Returns
    -------
    L : numpy.ndarray, shape (7, 3)
        Coordonnées barycentriques des sept points de quadrature.
        Chaque ligne (lambda_1, lambda_2, lambda_3) vérifie
        lambda_1 + lambda_2 + lambda_3 = 1.

    w : numpy.ndarray, shape (7,)
        Poids de quadrature associés aux sept points.

    Notes
    -----
    Les poids sont normalisés de sorte que leur somme soit 1.

    Pour un triangle T de sommets P1, P2, P3, la règle s'écrit :

        integral_T g(x, y) dx dy
            ~= aire(T) * somme_r w[r] * g(Q_r),

    avec Q_r = somme_a L[r, a] * P_a.

    Cette fonction renvoie les poids et coordonnées
    indépendamment de la géométrie du triangle.
    """

    # Quadrature triangulaire à 7 points
    a = 0.470142064105115
    b = 0.059715871789770
    c = 0.101286507323456
    d = 0.797426985353087
    
    L = np.array([
        [1/3, 1/3, 1/3],
        [b, a, a],
        [a, b, a],
        [a, a, b],
        [d, c, c],
        [c, d, c],
        [c, c, d]
    ])
    
    w = np.array(
        [0.225]
        + [0.132394152788506]*3
        + [0.125939180544827]*3
    )

    return L, w


def integrer_triangle_dunavant_7(P, g):
    """
    Approche l'intégrale d'une fonction sur un triangle
    par la règle de Dunavant à sept points.

    Parameters
    ----------
    P : numpy.ndarray, shape (3, 2)
        Coordonnées des trois sommets d'un triangle
        non dégénéré.

    g : callable
        Fonction à intégrer, de signature g(x, y).

        Les arguments x et y sont des tableaux NumPy
        de forme (7,).

        La fonction doit renvoyer un tableau de valeurs
        compatible avec cette forme, ou un scalaire
        si elle est constante.

    Returns
    -------
    resultat : numpy.float64
        Approximation numérique de l'intégrale de g
        sur le triangle.

    Notes
    -----
    Les points de quadrature sont obtenus à partir des
    coordonnées barycentriques :

        Q = L @ P.

    L'intégrale est approchée par

        aire(T) * somme_r w[r] * g(Q_r).

    La formule est exacte pour les polynômes de degré
    total inférieur ou égal à 5, à l'arrondi près.

    L'aire est calculée avec la valeur absolue du
    déterminant, ce qui rend le résultat indépendant
    de l'orientation des sommets.
    """

    L, w = regle_dunavant_7()

    B = np.column_stack((P[1]-P[0], P[2]-P[0]))
    aire = 0.5 * abs(np.linalg.det(B))

    # Coordonnées des points de quadrature
    Q = L @ P
    
    x = Q[:, 0]
    y = Q[:, 1]

    valeurs = np.asarray(g(x, y), dtype=float)
    valeurs = np.broadcast_to(valeurs, w.shape)

    return aire * np.dot(w, valeurs)

    
    
