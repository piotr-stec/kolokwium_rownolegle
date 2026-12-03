# Kolokwium z OpenMP (7 grudnia, 13:45) – kompletne przygotowanie

Materiał oparty na rozdziale 4 skryptu prof. Stpiczyńskiego („Programowanie w OpenMP”, zadania 4.1–4.19 + przykłady)
oraz zadaniach z Teams (26.10 – π Monte Carlo, 9.11 – własna redukcja, 16.11 – rekurencja z taskami).
**Każdy plik `.cpp` jest samodzielny, skompilowany i przetestowany** (samosprawdzenie wyniku na końcu: `OK`/`BLAD`),
a w komentarzach na górze wyjaśnia *co, dlaczego i jakie są pułapki*.

## Struktura

| katalog | zawartość | zadania |
|---|---|---|
| [`00_teoria/`](00_teoria) | **ściąga**: wszystkie pragmy i klauzule, tabele „co z czym”, 25 pytań z odpowiedziami, tabela „co wypisze program”, szablony rozwiązań, **errata skryptu** | – |
| [`01_podstawy/`](01_podstawy) | `parallel`, `num_threads`, `if`, `private/firstprivate/lastprivate/shared/default(none)/threadprivate/copyin`, kompilacja warunkowa | 4.17, Listing 4.1–4.2 |
| [`02_petle_for/`](02_petle_for) | `for`, `schedule` (static/dynamic/guided/runtime – z wizualizacją podziału), `nowait`, `ordered`, `collapse`, `lastprivate` | 4.1, 4.16 |
| [`03_redukcje/`](03_redukcje) | `reduction` (+ − * && max…), π (Wallis, Monte Carlo, prostokąty), iloczyn skalarny, długość wektora, średnia, **redukcja bez klauzuli** (critical/atomic/lock/tablica) i **redukcja drzewiasta** | 4.3, 4.4, 4.5, 4.7, 4.8, 4.9, 4.10, 4.11, 4.12, **26.10, 9.11** |
| [`04_sekcje_single_master/`](04_sekcje_single_master) | `sections`, `parallel sections`, `single`, `master`, `copyprivate` | 4.6 |
| [`05_synchronizacja/`](05_synchronizacja) | wyścig danych, `critical` (nazwane), `atomic`, zamki, `barrier`, `flush`, `ordered`, warianty max/min | 4.6.x |
| [`06_tablice_macierze/`](06_tablice_macierze) | max z \|a\|, `czyRowne`, `minIndeks`, `maxS`, mnożenie macierzy (3 warianty + pomiary), AXPY/DOT/GEMV | 4.2, 4.13, 4.14, 4.15, 4.18 |
| [`07_przyklady_ze_skryptu/`](07_przyklady_ze_skryptu) | Jacobi (poprawiony), równanie ciepła 1-D/2-D, całka metodą trapezów | 4.8.2, 4.8.3, 4.19 |
| [`08_taski/`](08_taski) | `task`, `taskwait`, `taskgroup`, `if/final`, `taskloop`, `depend`; Fibonacci, **merge sort z progiem**, quicksort | **16.11** |
| [`09_twoje_rozwiazania_z_zajec/`](09_twoje_rozwiazania_z_zajec) | kopie Twoich plików z uwagami i odnośnikami do ulepszonych wersji | – |
| [`10_cwiczenia_w_stylu_kolokwium/`](10_cwiczenia_w_stylu_kolokwium) | histogram, liczby pierwsze, suma prefiksowa, min/max z indeksami, Simpson, „co wypisze program?” | – |

## Jak uruchamiać

```bash
cd kolokwium
./run_all.sh                       # kompiluje i uruchamia WSZYSTKO (ok. 1 min), kończy komunikatem "WSZYSTKO OK"
./run_all.sh 03_redukcje           # tylko jeden katalog
OMP_NUM_THREADS=8 ./run_all.sh     # inna liczba wątków
g++-16 -fopenmp -O2 03_redukcje/01_zad4_3_suma_4_watki.cpp -o /tmp/a && /tmp/a   # pojedynczy plik
```
Kompilator: `g++-16` z Homebrew (systemowy `clang` na macOS nie ma OpenMP). Inny: `CXX=g++-15 ./run_all.sh`.

## Proponowany plan nauki (5 dni)

| dzień | cel | co robić |
|---|---|---|
| **1** | podstawy | przeczytaj [`00_teoria/01_dyrektywy_i_klauzule.md`](00_teoria/01_dyrektywy_i_klauzule.md) sekcje 0–2; uruchom i *przeczytaj* `01_podstawy/*`, `02_petle_for/*`. Zapamiętaj tabelę `schedule`. |
| **2** | redukcje i synchronizacja | sekcje 3, 6 ściągi; `03_redukcje/*` (zrób sam 4.3, 4.4, 4.9, 9.11 bez zerkania), `05_synchronizacja/*` |
| **3** | sekcje, tablice, macierze | `04_*`, `06_*`; napisz sam `minIndeks`, `czyRowne`, `maxS`, `mnozMacierze` |
| **4** | taski + przykłady ze skryptu | sekcja 4 ściągi; `08_taski/*` (merge sort z progiem – umieć napisać z pamięci), `07_*` |
| **5** | powtórka | [`00_teoria/02_pytania_pulapki_errata.md`](00_teoria/02_pytania_pulapki_errata.md) – odpowiedz na pytania na głos; `10_cwiczenia_*` bez podglądania; „co wypisze program” |

## Co *na pewno* trzeba umieć napisać z głowy (kolokwium = programowanie)

1. `parallel for` + `reduction(+:s)` – suma, iloczyn skalarny, średnia, całka (rectangles/trapezy), π.
2. Max / min / max|a| na trzy sposoby: `reduction(max)`, prywatne max + `critical`, tablica częściowych.
3. Redukcja **bez** `reduction`: prywatna suma + `critical`/`atomic` (+ drzewo z barierami).
4. `parallel sections` z kilkoma funkcjami; to samo przez `task`.
5. Mnożenie macierzy – równoległa zewnętrzna pętla, poprawny zasięg `j`, `l`.
6. Monte Carlo z prywatnym generatorem i `reduction(+)`.
7. Rekurencja z `task`, `taskwait` i **progiem**: merge sort / quicksort / fibonacci.
8. Czytać kod i mówić, co jest wyścigiem, co jest prywatne, gdzie jest bariera.

## Uwaga o jakości
* Czasy w programach zależą od maszyny (tu: Apple M-series, 4 wątki w `run_all.sh`).
* Programy z wyścigami (`06_zad4_9`, `01_critical_atomic_lock`) celowo pokazują błędne wyniki – to demonstracje.
* `OMP_CANCELLATION=true ./run_all.sh 06_tablice_macierze` – potrzebne tylko dla wariantu `cancel` w zad. 4.14.
