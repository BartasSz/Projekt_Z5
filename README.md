# Doradca sportowy — Zadanie Z5 (Ocena modelu, walidacja krzyżowa i dobór parametrów)

Projekt realizowany w ramach przedmiotu **Inżynieria wiedzy i maszynowe uczenie** (Wydział Informatyki UKW, Spotkanie 5). Rozszerza system regułowy `Doradca sportowy` (`wiedza/doradca_sportowy.json`, 22 reguły, 11 klas decyzyjnych) oraz potok uczenia z zadania Z4 o strojenie hiperparametrów drzewa decyzyjnego CART wyłącznie na zbiorze treningowym, ocenę wieloklasową z predykcji *out-of-fold*, krzywą ROC (OvR) i zamrożenie finalnego modelu.

## Struktura repozytorium

* `wiedza/doradca_sportowy.json` — baza wiedzy systemu ekspertowego (5 atrybutów wejściowych, 1 wniosek pośredni `tryb_treningu`, cel `aktywnosc`),
* `se/silnik.py`, `se/weryfikacja.py` — silnik wnioskujący w przód i wstecz z modułem wyjaśnień oraz weryfikator bazy wiedzy (0 błędów, 0 uwag),
* `app.py` — interfejs webowy aplikacji w bibliotece Streamlit,
* `ml/generator.py`, `ml/dane.csv`, `ml/luki.json`, `ml/slownik_danych.json`, `ml/podzial.json` — zbiór danych (`1000` próbek, `843` unikalne kombinacje wejść, `0` luk) oraz warstwowy podział grupowy `800` trening / `200` test (zbiór testowy pozostaje zamknięty do zadania Z6),
* `ml/trening.py`, `ml/drzewo.txt`, `ml/drzewo.png` — bazowe drzewo CART (`max_depth=4`) z zadania Z4,
* `ml/strojenie.py` — strojenie `GridSearchCV` (28 ustawień, 5-fold `StratifiedGroupKFold`, `scoring="f1_macro"`), predykcje *out-of-fold*, generowanie wykresów i zamrożenie modelu,
* `ml/wyniki_cv.csv` — pełna tabela wyników `macro-F1` (trening oraz CV średnia ± odch. std.) dla wszystkich 28 kombinacji hiperparametrów,
* `ml/glebokosc.png` — wykres wpływu głębokości `max_depth` na `macro-F1` (trening vs walidacja krzyżowa),
* `ml/roc.png` — krzywa ROC *one-vs-rest* dla klasy `rower w plenerze` (`support = 27`, zbiór CV *out-of-fold*, `AUC = 0,9815`),
* `ml/model.joblib` — zamrożony potok `Pipeline(OneHotEncoder + DecisionTreeClassifier)` dopasowany na całym zbiorze treningowym (`800` próbek),
* `ml/model_info.json` — komplet metadanych modelu, parametrów, listy 11 klas, raportu klas *out-of-fold* oraz macierzy pomyłek `11 × 11`.

## Uruchomienie

```bash
python ml/strojenie.py
```

---

## Podsumowanie strojenia i uzasadnienie wyboru modelu

* **Protokół bez przecieku:** Wszystkie obliczenia wykonano wyłącznie na `800` próbkach treningowych (`ml/podzial.json -> train_ids`, `675` unikalnych grup wejść). Zbiór testowy (`test_ids`, `200` próbek) nie został ani razu użyty i pozostaje zamknięty do zadania Z6.
* **Walidacja krzyżowa:** 5-krotny `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` z grupowaniem po krotkach wszystkich 5 cech wejściowych (brak wspólnych kombinacji wejść między foldami) oraz kodowaniem `OneHotEncoder` wewnątrz `Pipeline`.
* **Wybrany model:** `max_depth=None`, `min_samples_leaf=1`, `random_state=42` (rzeczywista głębokość drzewa po dopasowaniu: **8**, liczba liści: **24**).
* **Uzasadnienie wyboru:**
  1. Ustawienie uzyskało najwyższą wartość ustalonej przed strojeniem metryki `macro-F1` w walidacji krzyżowej: **`0,9896 ± 0,0091`** (wobec `0,9848 ± 0,0106` dla `max_depth=8, min_samples_leaf=1`, `0,9750 ± 0,0090` dla `min_samples_leaf=3` oraz `0,6735 ± 0,0225` dla bazowego `max_depth=4` z zadania Z4).
  2. Minimalna luka między treningiem (`1,0000`) a walidacją (`0,9896`) oraz niskie odchylenie standardowe (`0,0091`) potwierdzają brak przeuczenia — wynika to z deterministycznego, pozbawionego szumu charakteru etykiet generowanych przez silnik regułowy.
  3. Zbyt silna regularyzacja (`min_samples_leaf = 5` lub `10`) obniża `macro-F1` do `0,9517` i `0,9448`, utrudniając poprawne wydzielenie rzadszych klas (np. `trening na siłowni plenerowej`, `support = 14`).

## Kluczowe metryki *out-of-fold* (zbiór treningowy, `N = 800`)

* **Accuracy:** `0,9900` (`792 / 800` poprawnych predykcji, `8` pomyłek)
* **Balanced accuracy:** `0,9879`
* **Macro-F1:** `0,9899` | **Weighted-F1:** `0,9900`
* **AUC macro OvR:** `0,9934`
* **Krzywa ROC (klasa dodatnia `rower w plenerze`, OvR, `support = 27`, CV *out-of-fold*):** `AUC = 0,9815` (`TPR = 0,963`, `FPR = 0,000`)
* **Najsłabsza klasa:** `bieganie` (`F1 = 0,973`, `recall = 0,957`, `support = 93`) — pomyłki dotyczą granicznych progów temperatury (`10 °C` i `15 °C`) między trybem plenerowym a domowym.
* **Najkosztowniejsza pomyłka w dziedzinie:** polecenie aktywności w plenerze przy warunkach wymagających treningu w domu (zaledwie `2 / 800` przypadki: `rozciąganie -> spacer` oraz `trening domowy -> bieganie`).
