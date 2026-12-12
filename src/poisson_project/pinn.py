"""Réseaux PINN et opérateurs différentiels pour le problème de Poisson 2D.

Les architectures utilisent trois couches cachées de 32 neurones Tanh.
Les réseaux attendent des points de forme (N, 2) et renvoient (N, 1).
L'apprentissage et la génération de points sont gérés dans d'autres modules.
"""

import torch
from torch import nn

from poisson_project.problems_torch import f_poisson_2d_torch


class PINN(nn.Module):
    """Réseau entièrement connecté approchant une fonction scalaire en 2D.

    Parameters
    ----------
    Aucun paramètre de construction : architecture fixée à 2-32-32-32-1.

    Notes
    -----
    Trois couches cachées utilisent l'activation Tanh. Le réseau possède
    2 241 paramètres entraînables. Aucune condition aux limites n'est
    imposée par son architecture.

    PyTorch initialise les paramètres en float32 par défaut ; utiliser
    ``PINN().double()`` pour effectuer les calculs en float64.
    """

    def __init__(self):
        """Construit les couches linéaires et les activations du réseau."""
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, X):
        """Évalue le réseau sur un ensemble de points.

        Parameters
        ----------
        X : torch.Tensor, shape (N, 2)
            Coordonnées (x, y). Son type et son appareil doivent être
            compatibles avec ceux des paramètres du réseau.

        Returns
        -------
        torch.Tensor, shape (N, 1)
            Valeurs approchées aux N points.
        """
        return self.reseau(X)


class PINN_Dirichlet(PINN):
    """PINN satisfaisant exactement des conditions de Dirichlet homogènes.

    Notes
    -----
    Sur le carré unité [0, 1]^2, la sortie vaut

        u_theta(x, y) = 16*x*(1-x)*y*(1-y)*N_theta(x, y).

    Le facteur multiplicatif s'annule sur les quatre côtés et vaut 1
    au centre. Les 2 241 paramètres sont ceux de ``PINN`` ; aucun
    paramètre n'est ajouté. Cette architecture n'impose pas les
    conditions aux limites sur un carré arbitraire.
    """

    def forward(self, X):
        """Évalue la solution approchée avec condition de bord exacte.

        Parameters
        ----------
        X : torch.Tensor, shape (N, 2)
            Points du carré unité, ou points où évaluer la formule.

        Returns
        -------
        torch.Tensor, shape (N, 1)
            Valeurs du réseau multipliées par le facteur de bord.
        """
        x = X[:, 0:1]
        y = X[:, 1:2]
        facteur = 16 * x * (1 - x) * y * (1 - y)
        return facteur * super().forward(X)


def laplacian_batch(func, xy):
    """Calcule le Laplacien spatial d'une fonction scalaire en dimension 2.

    Parameters
    ----------
    func : callable
        Fonction différentiable PyTorch recevant un tenseur (N, 2)
        et renvoyant (N, 1). Chaque sortie doit dépendre uniquement
        du point de la ligne correspondante (indépendance des points).
    xy : torch.Tensor, shape (N, 2)
        Points d'évaluation. Les coordonnées sont clonées, détachées,
        puis marquées avec ``requires_grad=True``.

    Returns
    -------
    torch.Tensor, shape (N, 1)
        Valeurs de d²func/dx² + d²func/dy² aux points fournis.

    Notes
    -----
    Le calcul repose sur ``torch.autograd.grad`` et conserve le graphe
    différentiable, y compris vers les paramètres d'un réseau PINN.
    Les appels utilisent des produits vecteur-jacobienne avec des
    vecteurs de 1 ; ils donnent des dérivées par point uniquement
    lorsque les sorties des lignes du batch sont indépendantes.

    Ne pas appeler cette fonction sous ``torch.no_grad()``.
    """
    xy = xy.clone().detach().requires_grad_(True)
    z = func(xy)

    grad = torch.autograd.grad(
        outputs=z,
        inputs=xy,
        grad_outputs=torch.ones_like(z),
        create_graph=True,
    )[0]

    grad_x = grad[:, 0:1]
    grad2_x = torch.autograd.grad(
        outputs=grad_x,
        inputs=xy,
        grad_outputs=torch.ones_like(grad_x),
        create_graph=True,
    )[0]

    grad_y = grad[:, 1:2]
    grad2_y = torch.autograd.grad(
        outputs=grad_y,
        inputs=xy,
        grad_outputs=torch.ones_like(grad_y),
        create_graph=True,
    )[0]

    return grad2_x[:, 0:1] + grad2_y[:, 1:2]


def residual(model, X, f=f_poisson_2d_torch):
    """Calcule le résidu ponctuel de l'équation -Delta(u) = f.

    Parameters
    ----------
    model : callable
        Réseau PINN ou fonction PyTorch différentiable de signature
        ``model(X)``, avec une sortie de forme (N, 1).
    X : torch.Tensor, shape (N, 2)
        Coordonnées des points de collocation.
    f : callable, optional
        Second membre acceptant un tenseur (N, 2) et renvoyant (N, 1).
        Par défaut : second membre trigonométrique de Poisson 2D.

    Returns
    -------
    torch.Tensor, shape (N, 1)
        Valeurs de ``-laplacian_batch(model, X) - f(X)``.

    Notes
    -----
    Ce résidu est ponctuel : son carré moyen sur un échantillon de
    collocation constituera la perte EDP dans le module d'entraînement.
    """
    return -laplacian_batch(model, X) - f(X)
