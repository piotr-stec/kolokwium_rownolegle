# Twoje rozwiązania z zajęć – kopie + uwagi

Pliki to **kopie** Twoich oryginałów (oryginały w katalogu nadrzędnym nietknięte).
Poniżej: co jest dobrze, co warto poprawić, gdzie jest ulepszona wersja.

| plik | zadanie | ocena | co poprawić / dopowiedzieć | lepsza wersja |
|---|---|---|---|---|
| `zad41.cpp` | 4.1 | działa | `rand()` ma wspólny stan – wyścig (formalnie błąd, w praktyce „działa”); `b[i] = rand()%10` – OK dla zakresu <0;10). Brak `nowait` jest bezpieczny, tylko wolniejszy. Dobrze, że jeden `parallel` + dwa `for`. | [`../02_petle_for/02_zad4_1_dodawanie_tablic.cpp`](../02_petle_for/02_zad4_1_dodawanie_tablic.cpp) |
| `zad42.cpp` | 4.2 | **poprawne** | `priv_max = 0` jest OK, bo szukamy max z `|a[i]|` ≥ 0. Wzorzec `private max + nowait + critical` dokładnie jak w skrypcie. Pamiętaj, że to samo robi `reduction(max:m)`. | [`../06_tablice_macierze/01_zad4_2_maxAbs_i_4_18_maxS.cpp`](../06_tablice_macierze/01_zad4_2_maxAbs_i_4_18_maxS.cpp) |
| `zad46.cpp` | 4.6 | **poprawne** | `parallel sections` + 5 × `section` – dokładnie to, o co chodzi („nie wymuszać osobnego wątku na funkcję”). Warto znać alternatywę: taski. | [`../04_sekcje_single_master/01_zad4_6_sections.cpp`](../04_sekcje_single_master/01_zad4_6_sections.cpp) |
| `zad48.cpp` | 4.8 / 26.10 | **poprawne** | `rand_r(&seed)` z prywatnym ziarnem + `reduction(+:punkty)` na `parallel` – dobre. Uwagi: (1) `unsigned seed = omp_get_thread_num()` → wątek 0 ma ziarno 0 (słaba jakość) – lepiej `seed = baza + 7919*tid`; (2) `n` jest `long long`, a funkcja bierze `long` (na macOS/Linux 64-bit to to samo, ale w razie przeniesienia na Windows – nie); (3) `rand_r` to POSIX, nie standard C++ – przenośnie `std::mt19937`. | [`../03_redukcje/04_zad4_8_pi_monte_carlo.cpp`](../03_redukcje/04_zad4_8_pi_monte_carlo.cpp) |
| `sortowanie.cpp` | 16.11 | działa, **można przyspieszyć** | Próg `PROG` jest – ✔. Wąskie gardło: `vector<int> pom` + `push_back` w KAŻDYM scalaniu (alokacje!) → bufor pomocniczy alokuj raz. Dodatkowo: insertion sort dla małych tablic, `taskwait` jest ✔. `shared(a)` jest zbędne (wektor przez referencję i tak shared). | [`../08_taski/03_zad16_11_merge_sort.cpp`](../08_taski/03_zad16_11_merge_sort.cpp) |

## Szybka lista „co powiedzieć na kolokwium, gdy pytają o Twój kod”
* `parallel` – tworzy zespół, `for` – dzieli iteracje (BEZ tworzenia zespołu), `single` – jeden wątek, `task` – zadanie w kolejce.
* Dlaczego `#pragma omp single` wokół wywołania rekurencji z taskami? – żeby **jeden** wątek zapoczątkował drzewo zadań, a pozostałe je „wykradały”.
* Dlaczego `taskwait`? – `scal` potrzebuje gotowych obu połówek.
* Dlaczego próg? – narzut zadania (alokacja, kolejka, synchronizacja) ≈ setki ns; zadanie na 10 elementów to więcej narzutu niż pracy.
