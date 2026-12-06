"""Strojenie hiperparametrów drzewa CART, walidacja krzyżowa i zamrożenie modelu (Zadanie Z5).

UWAGA METODOLOGICZNA:
Skrypt wykorzystuje WYŁĄCZNIE zbiór treningowy (ml/podzial.json -> train_ids).
Zbiór testowy (test_ids) pozostaje zamknięty do zadania Z6.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

KATALOG_ML = Path(__file__).resolve().parent
KLASA_ROC = "rower w plenerze"  # jawnie wybrana klasa dodatnia do krzywej ROC (OvR)


def zbuduj_potok(symb, seed):
    kod = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), symb)],
        remainder="passthrough",
    )
    return Pipeline([
        ("kod", kod),
        ("drzewo", DecisionTreeClassifier(random_state=seed)),
    ])


def wybierz_najlepsze_ustawienie(wyniki_df):
    """Wybiera ustawienie o najwyższym macro-F1 w CV; przy remisie (<= 1e-6) wybiera prostszy model."""
    max_cv = wyniki_df["macro_f1_cv_srednia"].max()
    kandydaci = wyniki_df[wyniki_df["macro_f1_cv_srednia"] >= max_cv - 1e-6].copy()
    kandydaci["_depth_sort"] = kandydaci["max_depth"].apply(lambda d: 999 if pd.isna(d) else int(d))
    kandydaci["_leaf_sort"] = -kandydaci["min_samples_leaf"].astype(int)
    kandydaci = kandydaci.sort_values(["_depth_sort", "_leaf_sort"])
    wiersz = kandydaci.iloc[0]
    best_depth = None if pd.isna(wiersz["max_depth"]) else int(wiersz["max_depth"])
    best_leaf = int(wiersz["min_samples_leaf"])
    return (
        best_depth,
        best_leaf,
        float(wiersz["macro_f1_cv_srednia"]),
        float(wiersz["macro_f1_cv_odch"]),
        len(kandydaci) > 1,
    )


def fmt_pl(val, digits=3):
    return f"{val:.{digits}f}".replace(".", ",")


def strojenie():
    df = pd.read_csv(KATALOG_ML / "dane.csv", encoding="utf-8")
    podzial = json.loads((KATALOG_ML / "podzial.json").read_text(encoding="utf-8"))
    slownik = json.loads((KATALOG_ML / "slownik_danych.json").read_text(encoding="utf-8"))

    cechy_x = podzial["cechy_X"]
    cel_y = podzial["etykieta_y"]
    seed = podzial["random_state"]
    symb = [c for c in cechy_x if slownik["kolumny"][c]["typ"] == "wybor"]

    # WYŁĄCZNIE zbiór treningowy (test_ids pozostają zamknięte do Z6)
    train_df = df[df["sample_id"].isin(podzial["train_ids"])].reset_index(drop=True)
    X_train = train_df[cechy_x]
    y_train = train_df[cel_y]
    grupy_train = train_df[cechy_x].astype(str).agg("|".join, axis=1)

    potok = zbuduj_potok(symb, seed)
    siatka = {
        "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
        "drzewo__min_samples_leaf": [1, 3, 5, 10],
    }
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    szukaj = GridSearchCV(
        potok,
        siatka,
        scoring="f1_macro",
        cv=cv,
        return_train_score=True,
    )
    szukaj.fit(X_train, y_train, groups=grupy_train)

    cv_df = pd.DataFrame(szukaj.cv_results_)
    wyniki = pd.DataFrame({
        "max_depth": cv_df["param_drzewo__max_depth"],
        "min_samples_leaf": cv_df["param_drzewo__min_samples_leaf"].astype(int),
        "macro_f1_trening": cv_df["mean_train_score"].round(4),
        "macro_f1_cv_srednia": cv_df["mean_test_score"].round(4),
        "macro_f1_cv_odch": cv_df["std_test_score"].round(4),
        "ranga": cv_df["rank_test_score"].astype(int),
    }).sort_values(["ranga", "min_samples_leaf"]).reset_index(drop=True)
    wyniki.to_csv(KATALOG_ML / "wyniki_cv.csv", index=False, encoding="utf-8")

    # Wybór finalnego ustawienia (z rozstrzyganiem remisów na korzyść prostszego modelu)
    best_depth, best_leaf, best_cv_mean, best_cv_std, byl_remis = wybierz_najlepsze_ustawienie(
        pd.DataFrame({
            "max_depth": cv_df["param_drzewo__max_depth"],
            "min_samples_leaf": cv_df["param_drzewo__min_samples_leaf"],
            "macro_f1_cv_srednia": cv_df["mean_test_score"],
            "macro_f1_cv_odch": cv_df["std_test_score"],
        })
    )

    wybrany_model = zbuduj_potok(symb, seed)
    wybrany_model.set_params(
        drzewo__max_depth=best_depth,
        drzewo__min_samples_leaf=best_leaf,
    )

    # Predykcje out-of-fold na zbiorze treningowym
    y_oof = cross_val_predict(wybrany_model, X_train, y_train, cv=cv, groups=grupy_train)
    y_oof_proba = cross_val_predict(
        wybrany_model, X_train, y_train, cv=cv, groups=grupy_train, method="predict_proba"
    )

    # Dopasowanie finalnego (zamrożonego) modelu na całym zbiorze treningowym
    wybrany_model.fit(X_train, y_train)
    klasy = list(wybrany_model.classes_)
    drzewo = wybrany_model.named_steps["drzewo"]

    # Metryki out-of-fold
    acc_oof = float(accuracy_score(y_train, y_oof))
    bal_acc_oof = float(balanced_accuracy_score(y_train, y_oof))
    macro_f1_oof = float(f1_score(y_train, y_oof, average="macro"))
    weighted_f1_oof = float(f1_score(y_train, y_oof, average="weighted"))
    auc_macro_ovr = (
        float(roc_auc_score(y_train, y_oof_proba, multi_class="ovr", average="macro"))
        if set(klasy) == set(y_train.unique())
        else None
    )

    raport_dict = classification_report(y_train, y_oof, labels=klasy, output_dict=True, zero_division=0)
    macierz = confusion_matrix(y_train, y_oof, labels=klasy)

    # Wykres 1: macro-F1 na treningu i w walidacji względem max_depth (dla min_samples_leaf=1)
    glebokosci_kolejnosc = [2, 3, 4, 5, 6, 8, None]
    pod_df = cv_df[cv_df["param_drzewo__min_samples_leaf"] == 1].copy()
    etykiety_x, tr_vals, cv_vals, cv_stds = [], [], [], []
    for d in glebokosci_kolejnosc:
        if d is None:
            w = pod_df[pod_df["param_drzewo__max_depth"].isna()].iloc[0]
            etykiety_x.append("bez limitu")
        else:
            w = pod_df[pod_df["param_drzewo__max_depth"] == d].iloc[0]
            etykiety_x.append(str(d))
        tr_vals.append(float(w["mean_train_score"]))
        cv_vals.append(float(w["mean_test_score"]))
        cv_stds.append(float(w["std_test_score"]))

    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    x_pos = np.arange(len(etykiety_x))
    ax.plot(x_pos, tr_vals, marker="D", linewidth=2, color="#9ab8e6", label="trening")
    ax.plot(x_pos, cv_vals, marker="s", linewidth=2.2, color="#2b5ca8", label="walidacja (CV)")
    ax.fill_between(
        x_pos,
        np.array(cv_vals) - np.array(cv_stds),
        np.array(cv_vals) + np.array(cv_stds),
        color="#2b5ca8",
        alpha=0.12,
        label="CV ± odch. std.",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(etykiety_x)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("max_depth (min_samples_leaf = 1)")
    ax.set_ylabel("macro-F1")
    ax.set_title("Wpływ głębokości drzewa CART na macro-F1 (trening vs 5-fold StratifiedGroupKFold)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "glebokosc.png")
    plt.close(fig)

    # Wykres 2: Krzywa ROC (OvR) dla jawnie wybranej klasy dodatniej
    idx_klasy = klasy.index(KLASA_ROC)
    y_bin = (y_train == KLASA_ROC).astype(int)
    support_roc = int(y_bin.sum())
    fpr, tpr, _ = roc_curve(y_bin, y_oof_proba[:, idx_klasy])
    roc_auc_klasy = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=200)
    ax.plot(
        fpr, tpr, color="#2b5ca8", linewidth=2.5,
        label=f"ROC: {KLASA_ROC} (OvR), AUC = {fmt_pl(roc_auc_klasy)}",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8c9ba5", linewidth=1.5, label="losowy model (AUC = 0,500)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("odsetek fałszywych alarmów (FPR)")
    ax.set_ylabel("czułość (TPR)")
    ax.set_title(f"Krzywa ROC (one-vs-rest) — klasa: {KLASA_ROC}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    opis_box = (
        f"Klasa dodatnia: {KLASA_ROC}\n"
        f"Strategia: one-vs-rest (OvR)\n"
        f"Support (trening): {support_roc} / {len(y_train)}\n"
        f"Zbiór: CV out-of-fold (5 foldów)\n"
        f"AUC = {fmt_pl(roc_auc_klasy)}"
    )
    ax.text(
        0.48, 0.24, opis_box,
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f4f7fb", "edgecolor": "#b8c7dc"},
    )
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "roc.png")
    plt.close(fig)

    # Zamrożenie modelu i zapis metadanych
    joblib.dump(wybrany_model, KATALOG_ML / "model.joblib")

    uzasadnienie = (
        f"Wybrano max_depth={best_depth}, min_samples_leaf={best_leaf} na podstawie najwyższego wyniku "
        f"macro-F1 w 5-krotnej walidacji StratifiedGroupKFold ({best_cv_mean:.4f} ± {best_cv_std:.4f})"
        + (" oraz zasady wyboru prostszego modelu przy remisie." if byl_remis else ".")
    )

    model_info = {
        "algorytm": "Pipeline(OneHotEncoder + DecisionTreeClassifier)",
        "parametry": {
            "max_depth": best_depth,
            "min_samples_leaf": best_leaf,
            "random_state": seed,
        },
        "glebokosc_rzeczywista": int(drzewo.get_depth()),
        "liczba_lisci": int(drzewo.get_n_leaves()),
        "walidacja": {
            "metoda": "StratifiedGroupKFold(n_splits=5, shuffle=True)",
            "grupy": "krotka 5 cech wejściowych (brak wspólnych wejść między foldami)",
            "metryka_wyboru": "f1_macro",
            "random_state": seed,
            "liczba_probek_treningowych": int(len(X_train)),
            "zbior_testowy_uzyty": False,
        },
        "wynik_cv_macro_f1": {
            "srednia": round(best_cv_mean, 4),
            "odchylenie_std": round(best_cv_std, 4),
        },
        "uzasadnienie_wyboru": uzasadnienie,
        "metryki_out_of_fold": {
            "accuracy": round(acc_oof, 4),
            "balanced_accuracy": round(bal_acc_oof, 4),
            "macro_f1": round(macro_f1_oof, 4),
            "weighted_f1": round(weighted_f1_oof, 4),
            "auc_macro_ovr": round(auc_macro_ovr, 4) if auc_macro_ovr is not None else None,
        },
        "roc_wybrana_klasa": {
            "klasa_dodatnia": KLASA_ROC,
            "strategia": "one-vs-rest",
            "support_trening": support_roc,
            "zbior": "CV out-of-fold (5 foldów na zbiorze treningowym)",
            "auc": round(roc_auc_klasy, 4),
        },
        "lista_klas": klasy,
        "raport_klas_oof": {
            k: {
                "precision": round(float(raport_dict[k]["precision"]), 4),
                "recall": round(float(raport_dict[k]["recall"]), 4),
                "f1": round(float(raport_dict[k]["f1-score"]), 4),
                "support": int(raport_dict[k]["support"]),
            }
            for k in klasy
        },
        "macierz_pomylek_oof": {
            "etykiety": klasy,
            "wiersze_prawda_kolumny_predykcja": macierz.tolist(),
        },
    }
    (KATALOG_ML / "model_info.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== ZADANIE Z5: STROJENIE DRZEWA CART (TYLKO ZBIÓR TRENINGOWY) ===")
    print(f"Próbek treningowych: {len(X_train)} | unikalnych grup: {grupy_train.nunique()}")
    print("\nWyniki GridSearchCV (top 10):")
    print(wyniki.head(10).to_string(index=False))
    print("\nKrzywa głębokości (min_samples_leaf=1):")
    print(wyniki[wyniki["min_samples_leaf"] == 1].sort_values("max_depth", na_position="last").to_string(index=False))
    print(
        f"\nWybrany model: max_depth={best_depth}, min_samples_leaf={best_leaf} "
        f"(CV macro-F1 = {best_cv_mean:.4f} ± {best_cv_std:.4f})"
    )
    print(f"Struktura zamrożonego drzewa: głębokość={drzewo.get_depth()}, liści={drzewo.get_n_leaves()}")
    print(
        f"\nMetryki out-of-fold: accuracy={acc_oof:.4f}, balanced_accuracy={bal_acc_oof:.4f}, "
        f"macro-F1={macro_f1_oof:.4f}, weighted-F1={weighted_f1_oof:.4f}, AUC macro OvR={auc_macro_ovr:.4f}"
    )
    print("\nRaport klas (out-of-fold):")
    print(classification_report(y_train, y_oof, labels=klasy, digits=3, zero_division=0))
    print("Macierz pomyłek out-of-fold (wiersze=prawda, kolumny=predykcja):")
    print(pd.DataFrame(macierz, index=klasy, columns=[k[:8] for k in klasy]).to_string())
    print(
        f"\nROC ({KLASA_ROC}, OvR, support={support_roc}, CV out-of-fold): AUC = {roc_auc_klasy:.4f}"
    )
    print("\nZapisano: ml/wyniki_cv.csv, ml/glebokosc.png, ml/roc.png, ml/model.joblib, ml/model_info.json")


if __name__ == "__main__":
    strojenie()
