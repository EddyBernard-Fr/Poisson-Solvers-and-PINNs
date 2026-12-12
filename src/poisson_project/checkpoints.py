"""Sauvegarde et restauration de checkpoints pour l'entraînement des PINNs.

Ce module permet de reprendre sur CPU un entraînement interrompu en
conservant les paramètres du réseau, l'état de l'optimiseur Adam, les points
de collocation et l'état du générateur aléatoire global de PyTorch.

Notes
-----
Les checkpoints sont destinés à des expériences sur CPU. Ils ne sauvegardent
pas les états des générateurs CUDA, NumPy ou Python ``random``. Pour une
reprise reproductible, le modèle, l'optimiseur, les données et le protocole
d'entraînement doivent rester compatibles avec ceux de la sauvegarde.
"""

from pathlib import Path

import torch


def sauvegarder_checkpoint(
    chemin,
    model,
    optimizer,
    iteration,
    X_int,
    config=None,
):
    """Sauvegarde l'état nécessaire à la reprise d'un entraînement PINN.

    Parameters
    ----------
    chemin : str or pathlib.Path
        Chemin du fichier checkpoint, généralement avec l'extension ``.pt``.
        Le répertoire parent est créé s'il n'existe pas.
    model : torch.nn.Module
        Réseau dont les paramètres et les buffers doivent être sauvegardés.
    optimizer : torch.optim.Optimizer
        Optimiseur associé aux paramètres de ``model``. Son état comprend,
        notamment pour Adam, les moments et les compteurs d'itérations.
    iteration : int
        Nombre total de mises à jour d'optimisation déjà effectuées.
    X_int : torch.Tensor, shape (N, 2)
        Points de collocation intérieurs utilisés pendant l'entraînement.
        Une copie détachée est enregistrée afin de pouvoir les réutiliser
        sans les régénérer lors de la reprise.
    config : dict or None, optional
        Configuration de l'expérience (architecture, hyperparamètres,
        coefficients de perte, etc.). Par défaut, un dictionnaire vide.
        Les valeurs doivent être compatibles avec le chargement PyTorch
        utilisant ``weights_only=True``.

    Returns
    -------
    None

    Notes
    -----
    L'état aléatoire sauvegardé est celui du générateur global CPU de
    PyTorch au moment de l'appel. Il ne couvre ni les générateurs locaux
    (``torch.Generator``), ni les générateurs CUDA, NumPy ou Python.

    Pour une reprise exacte, appeler cette fonction après une mise à jour
    complète de l'optimiseur, et conserver le même protocole de calcul.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
        "X_int": X_int.detach().clone(),
        "rng_state": torch.get_rng_state(),
        "config": config if config is not None else {},
    }

    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, chemin)


def charger_checkpoint(chemin, model, optimizer):
    """Restaure un modèle, son optimiseur et l'état aléatoire PyTorch CPU.

    Parameters
    ----------
    chemin : str or pathlib.Path
        Chemin du checkpoint créé par :func:`sauvegarder_checkpoint`.
    model : torch.nn.Module
        Nouvelle instance du réseau, de même architecture que celle
        enregistrée, dans laquelle charger les paramètres et les buffers.
    optimizer : torch.optim.Optimizer
        Nouvel optimiseur construit à partir des paramètres de ``model``.
        Il doit être compatible avec l'optimiseur sauvegardé.

    Returns
    -------
    model : torch.nn.Module
        Modèle fourni, modifié sur place et restauré depuis le checkpoint.
    optimizer : torch.optim.Optimizer
        Optimiseur fourni, modifié sur place et restauré depuis le checkpoint.
    infos : dict
        Métadonnées de reprise contenant les clés suivantes :

        - ``iteration`` : nombre de mises à jour déjà effectuées ;
        - ``X_int`` : points de collocation intérieurs enregistrés ;
        - ``config`` : configuration de l'expérience.

    Notes
    -----
    Le fichier est chargé sur CPU avec ``weights_only=True``. L'appel
    ``torch.set_rng_state`` remplace l'état du générateur global CPU du
    processus ; il peut donc affecter les tirages aléatoires suivants.

    L'optimiseur doit référencer les paramètres de ``model`` **avant** le
    chargement. La restauration de son état ne réassocie pas automatiquement
    ses groupes de paramètres à un autre modèle.

    Le chargement de l'état de l'optimiseur restaure aussi les paramètres
    de ses groupes, notamment le taux d'apprentissage. La fonction ne
    restaure pas l'état des générateurs CUDA, NumPy ou Python ``random``.

    Un checkpoint doit provenir d'une source de confiance ; le mode
    ``weights_only=True`` limite les objets chargeables sans constituer
    une garantie générale de sécurité pour un fichier non fiable.
    """
    checkpoint = torch.load(
        chemin,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["rng_state"])

    infos = {
        "iteration": checkpoint["iteration"],
        "X_int": checkpoint["X_int"],
        "config": checkpoint["config"],
    }

    return model, optimizer, infos
