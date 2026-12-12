"""Benchmark du problème de Poisson 2D : différences finies, éléments finis et PINN.

Les trois méthodes sont évaluées sur la MÊME grille 51x51. La solution
DF est reconstruite par interpolation bilinéaire ; la solution EF P1,
par interpolation affine sur les triangles du maillage du projet.

Le PINN à Dirichlet exact est entraîné depuis une initialisation fixée,
d'abord avec Adam (3 000 mises à jour), puis L-BFGS (20 appels à step).
Les temps PINN incluent cet entraînement ; les temps DF/EF incluent
l'assemblage et la résolution du système, mais pas la validation.

Exécution depuis la racine du dépôt :
    python experiments/step4_benchmark_df_ef_pinn.py
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from poisson_project.evaluation_pinn import erreurs_pinn, grille_validation_pinn
from poisson_project.finite_differences import resoudre_poisson_df_2d
from poisson_project.finite_elements import resoudre_poisson_ef_2d
from poisson_project.pinn import PINN_Dirichlet
from poisson_project.problems import u_exacte_2d
from poisson_project.reconstruction import (
    interpoler_df_bilineaire,
    interpoler_ef_p1,
)
from poisson_project.sampling import (
    generate_interior_points,
    generate_square_perimeter_points,
)
from poisson_project.training import entrainer_adam, entrainer_lbfgs, loss_edp


# Configurations explicites, comme dans les expériences précédentes.
LISTE_N = [8, 16, 32, 64]
N_VALIDATION = 51
N_CARTE = 32
GRAINE = 42
N_INTERIEUR_PINN = 1000
K_ADAM = 3000
K_LBFGS = 20


def mesures_discretes(U_val, U_bord, U_exact):
    """Calcule les mêmes trois indicateurs discrets que ``erreurs_pinn``.

    Parameters
    ----------
    U_val : array_like, shape (N,)
        Valeurs approchées sur la grille de validation.
    U_bord : array_like, shape (M,)
        Valeurs approchées sur les points communs du bord.
    U_exact : array_like, shape (N,)
        Valeurs de la solution exacte sur la grille de validation.

    Returns
    -------
    dict[str, float]
        ``E_inf`` : maximum de l'erreur absolue sur la grille ;
        ``E_EQM`` : moyenne empirique de l'erreur au carré ;
        ``E_bord_inf`` : maximum absolu des valeurs au bord.
    """
    difference = np.asarray(U_val).ravel() - np.asarray(U_exact).ravel()
    return {
        "E_inf": float(np.max(np.abs(difference))),
        "E_EQM": float(np.mean(difference**2)),
        "E_bord_inf": float(np.max(np.abs(U_bord))),
    }


def main():
    racine = Path(__file__).resolve().parents[1]
    dossier_resultats = racine / "results" / "generated"
    dossier_figures = racine / "figures" / "generated"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    dossier_figures.mkdir(parents=True, exist_ok=True)

    if N_CARTE not in LISTE_N:
        raise ValueError("N_CARTE doit être une valeur de LISTE_N.")

    # Points identiques pour les trois méthodes, y compris au bord.
    X_val_torch = grille_validation_pinn(N_VALIDATION)
    X_bord_torch = generate_square_perimeter_points(101)
    X_val = X_val_torch.cpu().numpy()
    X_bord = X_bord_torch.cpu().numpy()
    U_exact = u_exacte_2d(X_val[:, 0], X_val[:, 1])

    resultats = []
    cartes = {}
    champs = {}

    # Différences finies et éléments finis pour plusieurs pas h.
    for n in LISTE_N:
        h = 1.0 / (n + 1)

        debut = perf_counter()
        U_interieur_df = resoudre_poisson_df_2d(n)
        temps_df = perf_counter() - debut

        # Indices DF : k = i + n*j. Dans reshape(n,n), j est le premier axe.
        U_noeuds_df = np.pad(U_interieur_df.reshape(n, n), 1)

        debut = perf_counter()
        U_df = interpoler_df_bilineaire(U_noeuds_df, X_val, n)
        U_df_bord = interpoler_df_bilineaire(U_noeuds_df, X_bord, n)
        erreurs_df = mesures_discretes(U_df, U_df_bord, U_exact)
        temps_eval_df = perf_counter() - debut

        resultats.append({
            "methode": "DF bilineaire", "n": n, "h": h,
            "inconnues_ou_parametres": n*n,
            "temps_calcul_s": temps_df,
            "temps_evaluation_s": temps_eval_df,
            "evaluations_gradient": np.nan,
            "perte_edp": np.nan,
            **erreurs_df,
        })

        debut = perf_counter()
        _, _, U_noeuds_ef = resoudre_poisson_ef_2d(n)
        temps_ef = perf_counter() - debut

        debut = perf_counter()
        U_ef = interpoler_ef_p1(U_noeuds_ef, X_val, n)
        U_ef_bord = interpoler_ef_p1(U_noeuds_ef, X_bord, n)
        erreurs_ef = mesures_discretes(U_ef, U_ef_bord, U_exact)
        temps_eval_ef = perf_counter() - debut

        resultats.append({
            "methode": "EF P1", "n": n, "h": h,
            "inconnues_ou_parametres": n*n,
            "temps_calcul_s": temps_ef,
            "temps_evaluation_s": temps_eval_ef,
            "evaluations_gradient": np.nan,
            "perte_edp": np.nan,
            **erreurs_ef,
        })

        if n == N_CARTE:
            cartes["DF"] = np.abs(U_df - U_exact).reshape(N_VALIDATION, N_VALIDATION).T
            cartes["EF P1"] = np.abs(U_ef - U_exact).reshape(N_VALIDATION, N_VALIDATION).T
            champs["U_DF"] = U_df
            champs["U_EF"] = U_ef

        print(f"n={n:3d} : DF E_inf={erreurs_df['E_inf']:.3e}, "
              f"EF E_inf={erreurs_ef['E_inf']:.3e}")

    # Entraînement complet du PINN pour mesurer le coût depuis zéro.
    torch.manual_seed(GRAINE)
    model = PINN_Dirichlet().double()
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    generateur = torch.Generator().manual_seed(GRAINE)
    X_int = generate_interior_points(N_INTERIEUR_PINN, generator=generateur)
    nb_parametres = sum(p.numel() for p in model.parameters() if p.requires_grad)

    debut = perf_counter()
    model, _ = entrainer_adam(model, X_int, optimizer_adam, K=K_ADAM, log_every=50)
    temps_adam = perf_counter() - debut
    perte_adam = loss_edp(model, X_int).item()

    debut = perf_counter()
    erreurs_adam = erreurs_pinn(model, X_val_torch, X_bord_torch)
    with torch.no_grad():
        U_adam = model(X_val_torch).reshape(-1).cpu().numpy()
    temps_eval_adam = perf_counter() - debut

    resultats.append({
        "methode": "PINN Adam", "n": np.nan, "h": np.nan,
        "inconnues_ou_parametres": nb_parametres,
        "temps_calcul_s": temps_adam,
        "temps_evaluation_s": temps_eval_adam,
        "evaluations_gradient": K_ADAM,
        "perte_edp": perte_adam,
        **erreurs_adam,
    })
    cartes["PINN Adam"] = np.abs(U_adam - U_exact).reshape(N_VALIDATION, N_VALIDATION).T
    champs["U_PINN_Adam"] = U_adam

    # Continuer L-BFGS à partir du MÊME réseau préentraîné, sans le réinitialiser.
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=5,
        history_size=20, line_search_fn="strong_wolfe",
    )
    debut = perf_counter()
    model, hist_lbfgs = entrainer_lbfgs(model, X_int, optimizer_lbfgs, K=K_LBFGS)
    temps_lbfgs = perf_counter() - debut
    perte_lbfgs = loss_edp(model, X_int).item()

    debut = perf_counter()
    erreurs_lbfgs = erreurs_pinn(model, X_val_torch, X_bord_torch)
    with torch.no_grad():
        U_lbfgs = model(X_val_torch).reshape(-1).cpu().numpy()
    temps_eval_lbfgs = perf_counter() - debut

    resultats.append({
        "methode": "PINN Adam+L-BFGS", "n": np.nan, "h": np.nan,
        "inconnues_ou_parametres": nb_parametres,
        "temps_calcul_s": temps_adam + temps_lbfgs,
        "temps_evaluation_s": temps_eval_lbfgs,
        "evaluations_gradient": K_ADAM + hist_lbfgs["evaluation"][-1],
        "perte_edp": perte_lbfgs,
        **erreurs_lbfgs,
    })
    cartes["PINN Adam+L-BFGS"] = np.abs(U_lbfgs - U_exact).reshape(N_VALIDATION, N_VALIDATION).T
    champs["U_PINN_LBFGS"] = U_lbfgs

    df = pd.DataFrame(resultats)
    df["RMSE"] = np.sqrt(df["E_EQM"])
    print("\nComparaison des méthodes :")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    df.to_csv(dossier_resultats / "benchmark_df_ef_pinn.csv", index=False)

    # Conserver les champs et cartes pour d'éventuelles figures ultérieures.
    np.savez_compressed(
        dossier_resultats / "benchmark_df_ef_pinn_champs.npz",
        X_val=X_val, U_exact=U_exact, **champs,
    )

    # Figure 1 : erreurs sur une même grille, en fonction du pas des méthodes classiques.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    couleurs = {"DF bilineaire": "tab:blue", "EF P1": "tab:orange"}
    for ax, grandeur, titre in zip(
        axes,
        ("E_inf", "E_EQM"),
        ("Erreur maximale discrète", "Erreur quadratique moyenne"),
    ):
        for methode, couleur in couleurs.items():
            sous_df = df.loc[df["methode"] == methode].sort_values("h")
            ax.loglog(
                sous_df["h"], sous_df[grandeur], "o-",
                color=couleur, label=methode,
            )
        for methode, style, couleur in (
            ("PINN Adam", "--", "tab:green"),
            ("PINN Adam+L-BFGS", ":", "tab:red"),
        ):
            erreur_pinn = df.loc[df["methode"] == methode, grandeur].iloc[0]
            ax.axhline(erreur_pinn, ls=style, color=couleur, label=methode)
        ax.set_title(titre)
        ax.set_xlabel("Pas h des maillages DF / EF (aucun h pour le PINN)")
        ax.set_ylabel(grandeur)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle("Poisson 2D : DF / EF P1 / PINN sur 51×51 points de validation")
    fig.tight_layout()
    fig.savefig(dossier_figures / "benchmark_erreurs_vs_h.png", dpi=300)
    plt.close(fig)

    # Figure 2 : coût mesuré pour calculer les solutions, hors validation.
    fig, ax = plt.subplots(figsize=(9, 6))
    for methode, couleur in couleurs.items():
        sous_df = df.loc[df["methode"] == methode].sort_values("temps_calcul_s")
        ax.loglog(
            sous_df["temps_calcul_s"], sous_df["E_inf"], "o-",
            color=couleur, label=methode,
        )
        for _, ligne in sous_df.iterrows():
            ax.annotate(f"n={int(ligne['n'])}",
                        (ligne["temps_calcul_s"], ligne["E_inf"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
    for methode, couleur, marqueur in (
        ("PINN Adam", "tab:green", "s"),
        ("PINN Adam+L-BFGS", "tab:red", "D"),
    ):
        ligne = df.loc[df["methode"] == methode].iloc[0]
        ax.loglog(ligne["temps_calcul_s"], ligne["E_inf"],
                  marker=marqueur, linestyle="None", markersize=9,
                  color=couleur, label=methode)
    ax.set_xlabel("Temps de calcul de la solution (s) — hors validation")
    ax.set_ylabel(r"Erreur maximale discrète $E_\infty$")
    ax.set_title("Coût de résolution DF / EF versus entraînement PINN")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(dossier_figures / "benchmark_temps_vs_erreur.png", dpi=300)
    plt.close(fig)

    # Figure 3 : mêmes couleurs pour les quatre cartes d'erreur absolue.
    noms = ("DF", "EF P1", "PINN Adam", "PINN Adam+L-BFGS")
    vmax = max(float(np.max(carte)) for carte in cartes.values())
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True, sharey=True)
    for ax, nom in zip(axes, noms):
        image = ax.imshow(
            cartes[nom], origin="lower", extent=[0, 1, 0, 1],
            vmin=0.0, vmax=vmax, cmap="viridis",
        )
        ax.set_title(f"{nom} (n={N_CARTE})" if nom in ("DF", "EF P1") else nom)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(image, ax=axes, label="Erreur absolue", shrink=0.85, pad=0.02)
    fig.savefig(
        dossier_figures / "benchmark_cartes_erreurs.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)

    print("\nCSV : results/generated/benchmark_df_ef_pinn.csv")
    print("Figures : figures/generated/benchmark_*.png")
    print("NB : les temps PINN incluent l'entraînement complet ; ceux des DF/EF, le solveur.")
    print("Les E_inf et E_EQM sont DISCRETS sur la même grille, pas des normes continues.")


if __name__ == "__main__":
    main()
