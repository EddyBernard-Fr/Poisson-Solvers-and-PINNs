import numpy as np

from poisson_project.quadrature import integrer_triangle_dunavant_7, regle_dunavant_7
from poisson_project.problems import u_exacte_2d, gradient_u_exacte_2d
from poisson_project.finite_elements import gradients_locaux


def erreurs_ef_2d(
    C, I, U,
    u_exacte=u_exacte_2d,
    gradient_exact=gradient_u_exacte_2d
):
    E_L2_carre = 0.0
    E_H1_carre = 0.0

    L, w = regle_dunavant_7()

    for sommets in I:
        P = C[sommets]
        U_local = U[sommets]

        # Géométrie du triangle
        B = np.column_stack((
            P[1] - P[0],
            P[2] - P[0]
        ))
        aire = 0.5 * abs(np.linalg.det(B))

        # Points de quadrature
        Q = L @ P
        x, y = Q[:, 0], Q[:, 1]

        # Solution EF aux points de quadrature
        U_quadrature = L @ U_local

        # Gradient EF constant sur le triangle
        grad_U = U_local @ gradients_locaux(P)

        # Erreur ponctuelle L² au carré
        differences_L2 = (
            u_exacte(x, y) - U_quadrature
        )**2

        # Erreur ponctuelle H¹ au carré
        differences_grad = (
            gradient_exact(x, y) - grad_U
        )

        differences_H1 = np.sum(
            differences_grad**2, axis=1
        )

        # Contributions locales
        E_L2_carre += aire * np.dot(w, differences_L2)
        E_H1_carre += aire * np.dot(w, differences_H1)

    return np.sqrt(E_L2_carre), np.sqrt(E_H1_carre)

        

        
