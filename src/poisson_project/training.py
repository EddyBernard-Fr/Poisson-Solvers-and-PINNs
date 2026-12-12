"""Fonctions de perte PINN et entraînements Adam et L-BFGS.

Deux formulations sont prises en charge pour -Delta(u) = f sur le carré :
condition de Dirichlet homogène pénalisée ou imposée par l'architecture.
La génération des points et la définition des réseaux sont séparées.
"""

import math
from numbers import Real

import torch

from poisson_project.pinn import residual
from poisson_project._validation import _valider_n


def loss_edp(model, X_int):
    """Calcule la moyenne empirique du carré du résidu de Poisson.

    Parameters
    ----------
    model : callable
        Réseau ou fonction PyTorch différentiable, associant une sortie
        de forme (N, 1) à des points de forme (N, 2).
    X_int : torch.Tensor, shape (N, 2)
        Points de collocation, avec N >= 1.

    Returns
    -------
    torch.Tensor, shape ()
        Perte ``mean((-Delta(model)(X_int) - f(X_int))**2)``.

    Notes
    -----
    Les dérivées secondes par rapport aux coordonnées sont calculées
    par ``residual`` ; le graphe de différentiation par rapport aux
    paramètres du réseau est conservé. Ne pas appeler sous
    ``torch.no_grad()``.
    """
    return torch.mean(residual(model, X_int)**2)


def loss_bord(model, X_bord):
    """Calcule la perte quadratique pour un bord de Dirichlet homogène.

    Parameters
    ----------
    model : callable
        Réseau ou fonction PyTorch de signature ``model(X)``.
    X_bord : torch.Tensor, shape (M, 2)
        Points de bord, avec M >= 1.

    Returns
    -------
    torch.Tensor, shape ()
        Moyenne des carrés de ``model(X_bord)``.

    Notes
    -----
    Cette fonction suppose une donnée au bord nulle. Elle ne s'applique
    pas directement à un problème de Dirichlet non homogène.
    """
    return torch.mean(model(X_bord)**2)


def _poids_bord_numerique(lambda_bord):
    """Convertit un poids de pénalisation scalaire en float fini et positif."""
    if isinstance(lambda_bord, torch.Tensor):
        if lambda_bord.numel() != 1:
            raise ValueError("lambda_bord doit être un scalaire.")
        lambda_bord = lambda_bord.detach().item()

    if isinstance(lambda_bord, bool) or not isinstance(lambda_bord, Real):
        raise TypeError("lambda_bord doit être un réel scalaire.")

    lambda_val = float(lambda_bord)
    if not math.isfinite(lambda_val) or lambda_val < 0:
        raise ValueError("lambda_bord doit être fini et positif ou nul.")
    return lambda_val


def pertes_pinn(model, X_int, *, X_bord=None, lambda_bord=0.0):
    """Calcule les composantes de la fonction objectif PINN.

    Parameters
    ----------
    model : callable
        Modèle PyTorch différentiable.
    X_int : torch.Tensor, shape (N, 2)
        Points intérieurs servant à calculer la perte EDP.
    X_bord : torch.Tensor, shape (M, 2) or None, optional
        Points de bord ; ``None`` pour la formulation à conditions
        de Dirichlet imposées exactement.
    lambda_bord : float or scalar torch.Tensor, optional
        Poids non négatif et fini de la pénalisation au bord.
        S'il est strictement positif, ``X_bord`` doit être fourni.

    Returns
    -------
    L_total : torch.Tensor, shape ()
        ``L_edp + lambda_bord * L_bord``.
    L_edp : torch.Tensor, shape ()
        Moyenne empirique du carré du résidu de l'EDP.
    L_bord : torch.Tensor, shape ()
        Moyenne empirique du carré de la valeur au bord ; tenseur nul
        sur le même appareil et au même type que ``L_edp`` si
        ``X_bord is None``.

    Raises
    ------
    TypeError
        Si le poids n'est pas un nombre réel scalaire.
    ValueError
        Si le poids est négatif, non fini, ou positif sans points du bord.

    Notes
    -----
    Si ``lambda_bord == 0`` mais que ``X_bord`` est fourni, la perte
    au bord reste calculée et peut être surveillée sans influer
    sur l'objectif. Le poids est un hyperparamètre fixe : un tenseur
    utilisé pour le fournir est converti en nombre Python.
    """
    lambda_val = _poids_bord_numerique(lambda_bord)
    if X_bord is None and lambda_val > 0:
        raise ValueError("lambda_bord > 0 exige X_bord non nul.")

    L_edp = loss_edp(model, X_int)
    if X_bord is None:
        L_bord = torch.zeros((), dtype=L_edp.dtype, device=L_edp.device)
    else:
        L_bord = loss_bord(model, X_bord)

    L_total = L_edp + lambda_val * L_bord
    return L_total, L_edp, L_bord


def entrainer_adam(
    model,
    X_int,
    optimizer,
    K,
    *,
    X_bord=None,
    lambda_bord=0.0,
    log_every=50,
    iteration_initiale=0,
):
    """Effectue K mises à jour Adam en réutilisant l'optimiseur fourni.

    Parameters
    ----------
    model : torch.nn.Module
        Réseau PINN à entraîner. Ses paramètres sont modifiés sur place.
    X_int : torch.Tensor, shape (N, 2)
        Points de collocation fixés pour toute la phase d'entraînement.
    optimizer : torch.optim.Optimizer
        Optimiseur préalablement construit sur ``model.parameters()``.
        Le réutiliser préserve les moments et le compteur d'étapes d'Adam.
    K : int
        Nombre strictement positif de mises à jour à effectuer.
    X_bord : torch.Tensor, shape (M, 2) or None, optional
        Points du bord pour la formulation pénalisée.
    lambda_bord : float, optional
        Poids non négatif de la perte au bord.
    log_every : int, optional
        Intervalle strictement positif entre enregistrements.
    iteration_initiale : int, optional
        Numéro global de l'itération précédant cette phase (0 par défaut).
        Pour reprendre l'affichage après une phase de 12 étapes,
        fournir ``iteration_initiale=12`` à la suivante.

    Returns
    -------
    model : torch.nn.Module
        Même objet réseau, avec paramètres mis à jour.
    historique : dict[str, list]
        Historique avec les clés ``iteration``, ``loss_total``,
        ``loss_edp`` et ``loss_bord``. Les pertes sont des ``float``
        Python indépendants du graphe autograd.

    Notes
    -----
    À chaque itération, les pertes sont calculées *avant* la mise à jour
    Adam, mais enregistrées après l'appel à ``optimizer.step()``. Pour
    mesurer la perte réellement finale, la recalculer une fois à la fin.
    Les itérations enregistrées sont des numéros globaux si
    ``iteration_initiale`` est fourni ; la fonction ne vérifie pas
    automatiquement la cohérence de ce numéro avec l'état d'Adam.
    """
    _valider_n(K)
    _valider_n(log_every)
    if (
        isinstance(iteration_initiale, bool)
        or not isinstance(iteration_initiale, int)
        or iteration_initiale < 0
    ):
        raise ValueError("iteration_initiale doit être un entier positif ou nul.")

    # Valider la configuration même si l'on n'enregistre qu'une seule perte.
    lambda_val = _poids_bord_numerique(lambda_bord)
    if X_bord is None and lambda_val > 0:
        raise ValueError("lambda_bord > 0 exige X_bord non nul.")

    historique = {
        "iteration": [],
        "loss_total": [],
        "loss_edp": [],
        "loss_bord": [],
    }

    for i in range(K):
        optimizer.zero_grad()
        L_total, L_edp, L_bord = pertes_pinn(
            model, X_int, X_bord=X_bord, lambda_bord=lambda_val
        )
        L_total.backward()
        optimizer.step()

        iteration = iteration_initiale + i + 1
        if iteration % log_every == 0:
            historique["iteration"].append(iteration)
            historique["loss_total"].append(L_total.item())
            historique["loss_edp"].append(L_edp.item())
            historique["loss_bord"].append(L_bord.item())

    return model, historique


def entrainer_lbfgs(
    model, X_int, optimizer, K, *, X_bord=None, lambda_bord=0.0
):
    """Raffine un PINN par K appels à l'optimiseur L-BFGS.

    Parameters
    ----------
    model : torch.nn.Module
        Réseau à entraîner, modifié sur place.
    X_int : torch.Tensor, shape (N, 2)
        Points de collocation fixes pendant toutes les évaluations.
    optimizer : torch.optim.LBFGS
        Optimiseur construit sur les paramètres de ``model``. Son état
        interne est conservé pendant les appels successifs à ``step``.
    K : int
        Nombre strictement positif d'appels externes à ``optimizer.step``.
    X_bord : torch.Tensor, shape (M, 2) or None, optional
        Points de bord, pour la formulation pénalisée.
    lambda_bord : float, optional
        Poids fini et non négatif de la perte de bord.

    Returns
    -------
    model : torch.nn.Module
        Le modèle entraîné (même objet que celui fourni).
    historique : dict[str, list]
        Contient ``iteration`` (numéro d'appel à ``step``), ``evaluation``
        (nombre cumulé d'appels à la closure) et les pertes ``loss_total``,
        ``loss_edp`` et ``loss_bord`` évaluées *après* chaque appel à ``step``.
        Les pertes sont des nombres Python indépendants du graphe autograd.

    Raises
    ------
    TypeError
        Si ``optimizer`` n'est pas une instance de ``torch.optim.LBFGS``.
    ValueError
        Si ``K`` est invalide, ou si la pénalisation est incohérente.

    Notes
    -----
    La closure recalcule la perte et ses gradients autant de fois que
    nécessaire à L-BFGS. Le compteur ``evaluation`` représente seulement
    ses appels : les K réévaluations diagnostiques après ``step`` ne sont
    pas incluses. Elles ne déclenchent pas de ``backward()``.

    Une entrée de l'historique correspond aux paramètres conservés en fin
    d'appel à ``step`` : ce n'est pas nécessairement la valeur retournée
    par ``optimizer.step(closure)``. Ne pas exécuter la fonction sous
    ``torch.no_grad()``, car le résidu PINN requiert les dérivées secondes.

    Si cette fonction est rappelée avec le même optimiseur, son état L-BFGS
    reste conservé, mais les numéros ``iteration`` et ``evaluation``
    recommencent à 1 et à 0 dans le nouvel historique.
    """
    if not isinstance(optimizer, torch.optim.LBFGS):
        raise TypeError("optimizer doit être une instance de torch.optim.LBFGS.")
    _valider_n(K)
    lambda_val = _poids_bord_numerique(lambda_bord)
    if X_bord is None and lambda_val > 0:
        raise ValueError("lambda_bord > 0 exige X_bord non nul.")

    n_evaluations = 0

    def closure():
        nonlocal n_evaluations
        optimizer.zero_grad()
        L_total, _, _ = pertes_pinn(
            model, X_int, X_bord=X_bord, lambda_bord=lambda_val
        )
        L_total.backward()
        n_evaluations += 1
        return L_total

    historique = {
        "iteration": [],
        "evaluation": [],
        "loss_total": [],
        "loss_edp": [],
        "loss_bord": [],
    }

    for k in range(K):
        optimizer.step(closure)

        L_total, L_edp, L_bord = pertes_pinn(
            model, X_int, X_bord=X_bord, lambda_bord=lambda_val
        )
        historique["iteration"].append(k + 1)
        historique["evaluation"].append(n_evaluations)
        historique["loss_total"].append(L_total.item())
        historique["loss_edp"].append(L_edp.item())
        historique["loss_bord"].append(L_bord.item())

    return model, historique
