import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from poisson_project.finite_elements import resoudre_poisson_ef_2d
from poisson_project.evaluation import erreurs_ef_2d




def main():

    RACINE = Path(__file__).resolve().parents[1]

    DOSSIER_RESULTATS = RACINE / "results" / "generated"
    DOSSIER_FIGURES = RACINE / "figures" / "generated"

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)


    liste_n = [4, 8, 16, 32]

    h = []
    erreurs_L2 = []
    erreurs_H1 = []

    for n in liste_n:
        # Résoudre l'EDP
        
        C, I, U_complet = resoudre_poisson_ef_2d(n)

        # Calculer les erreurs fonctionnelles
        
        erreurs_L2_n, erreurs_H1_n = erreurs_ef_2d(C, I, U_complet)

        # Enregistrer les résultats
        h.append(1./(n+1))
        erreurs_L2.append(erreurs_L2_n)
        erreurs_H1.append(erreurs_H1_n)

    h = np.asarray(h)
    erreurs_L2 = np.asarray(erreurs_L2)
    erreurs_H1 = np.asarray(erreurs_H1)

    # Calculer les ordres
    P_L2 = (np.log(erreurs_L2[:-1] / erreurs_L2[1:])/ np.log(h[:-1] / h[1:]))
    P_H1 = (np.log(erreurs_H1[:-1] / erreurs_H1[1:])/ np.log(h[:-1] / h[1:]))

    # Construire le tableau

    df = pd.DataFrame({
        "n": liste_n,
        "h": h,
        "Erreur L2": erreurs_L2,
        "Ordre expérimental L2": np.r_[np.nan, P_L2],
        "Semi-erreur H1": erreurs_H1,
        "Ordre expérimental H1": np.r_[np.nan, P_H1]
    })

    print(df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6e}"
    ))

    df.to_csv(
        DOSSIER_RESULTATS / "convergence_fem_2d.csv",
        index=False
    )

    # Construire et sauvegarder le graphique
    C2 = erreurs_L2[-1] / h[-1]**2
    C1 = erreurs_H1[-1] / h[-1]

    reference_L2 = C2 * h**2
    reference_H1 = C1 * h

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.loglog(
        h,
        erreurs_L2,
        "o-",
        color="blue",
        linewidth=2,
        markersize=7,
        label=r"Erreur $L^2$ (éléments finis $P_1$)"
    )

    ax.loglog(
        h,
        reference_L2,
        "--",
        color="red",
        linewidth=2,
        label=r"Référence $\propto h^2$"
    )

    ax.loglog(
        h,
        erreurs_H1,
        "o-",
        color="green",
        linewidth=2,
        markersize=7,
        label=r"Semi-erreur $H^1$ (éléments finis $P_1$)"
    )

    ax.loglog(
        h,
        reference_H1,
        "--",
        color="purple",
        linewidth=2,
        label=r"Référence $\propto h$"
    )

    ax.set_title(
        "Convergence des éléments finis P1 en dimension 2"
    )

    ax.set_xlabel("Pas de discrétisation h")
    ax.set_ylabel("Erreur")

    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    ax.legend()

    fig.tight_layout()


    fig.savefig(
        DOSSIER_FIGURES / "convergence_fem_2d.png",
        dpi=300,
        bbox_inches="tight"
    )
    
    plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()