import pytest
import torch

from poisson_project.evaluation_pinn import grille_validation_pinn, erreurs_pinn 
from poisson_project.sampling import generate_square_perimeter_points
from poisson_project.problems_torch import u_exacte_torch

from poisson_project.pinn import PINN_Dirichlet

def test_grille_validation_pinn():
    """1. Vérifie la forme et les bornes [0, 1] de la grille de validation."""
    grille = grille_validation_pinn(51)

    assert isinstance(grille, torch.Tensor), "La sortie doit être un tenseur PyTorch."
    assert grille.shape == (2601, 2), f"Forme attendue (2601, 2), obtenue {grille.shape}."
    assert torch.all(grille >= 0.0) and torch.all(grille <= 1.0), (
        "Toutes les coordonnées doivent appartenir à l'intervalle [0, 1]."
    )


def test_solution_exacte_erreurs_nulles():
    """2. Vérifie que la solution exacte donne des erreurs nulle et EQM nulle à l'arrondi près."""
    X_val = grille_validation_pinn(51)
    X_bord = generate_square_perimeter_points(101)
    
    Erreurs = erreurs_pinn(u_exacte_torch, X_val, X_bord)

    assert torch.isclose(
        torch.as_tensor(Erreurs["E_inf"]), torch.tensor(0.0, dtype=X_val.dtype), atol=1e-7
    ), f"Erreur maximale attendue ~0, obtenue {Erreurs["E_inf"]}."
    assert torch.isclose(
        torch.as_tensor(Erreurs["E_EQM"]), torch.tensor(0.0, dtype=X_val.dtype), atol=1e-14
    ), f"EQM attendue ~0, obtenue {Erreurs["E_EQM"]}."


def test_pinn_dirichlet_bord_nul():
    """3. Vérifie que PINN_Dirichlet impose exactement 0 sur le bord avant tout entraînement."""
    modele = PINN_Dirichlet().double()


    # Construction des points sur les 4 bords du carré [0, 1]^2
    points_bord = generate_square_perimeter_points(101)

    with torch.no_grad():
        predictions_bord = modele(points_bord)

    assert torch.all(predictions_bord == 0.0), (
        f"L'erreur au bord doit être exactement nulle (max = {predictions_bord.abs().max()})."
    )


def test_formules_erreur_decalage_constant():
    """4. Vérifie que v = u + c donne E_inf = |c| et E_EQM = c^2."""
    grille = grille_validation_pinn(51)
    points_bord = generate_square_perimeter_points(101)
    c = -2.5  # Constante non nulle (fonctionne aussi pour c > 0)

    # Petite fonction PyTorch représentant v = u + c
    def v_decalage(xy: torch.Tensor) -> torch.Tensor:
        return u_exacte_torch(xy) + c

    Erreurs = erreurs_pinn(v_decalage, grille, points_bord)

    attendu_inf = abs(c)
    attendu_eqm = c ** 2

    assert torch.isclose(
        torch.as_tensor(Erreurs["E_inf"]), torch.tensor(attendu_inf, dtype=grille.dtype), rtol=1e-6, atol=1e-6
    ), f"E_inf attendu : {attendu_inf}, obtenu : {Erreurs["E_inf"]}."
    assert torch.isclose(
        torch.as_tensor(Erreurs["E_EQM"]), torch.tensor(attendu_eqm, dtype=grille.dtype), rtol=1e-6, atol=1e-6
    ), f"E_EQM attendue : {attendu_eqm}, obtenue : {Erreurs["E_EQM"]}."
