# Pytania teoretyczne, pułapki, wzorce rozwiązań i errata skryptu

## A. Typowe pytania i krótkie odpowiedzi

**1. Czym różni się `parallel` od `parallel for`?**
`parallel` tworzy zespół wątków i KAŻDY wykonuje cały blok. `for` (w środku `parallel`) dzieli iteracje pętli między wątki zespołu. `parallel for` to skrót, gdy w regionie jest tylko ta jedna pętla.

**2. Różnica `private` / `firstprivate` / `lastprivate` / `shared`?**
`private` – własna, niezainicjowana kopia; `firstprivate` – własna kopia z wartością z mastera; `lastprivate` – własna kopia + po pętli oryginał dostaje wartość z logicznie ostatniej iteracji; `shared` – jedna kopia dla wszystkich (wymaga synchronizacji przy zapisie).

**3. Które zmienne są domyślnie prywatne?**
Zmienna sterująca pętli `omp for` (tylko ta zewnętrzna!), zmienne zadeklarowane wewnątrz bloku strukturalnego, zmienne lokalne funkcji wywoływanej z regionu.

**4. Co robi `reduction(+:s)`?**
Prywatna kopia `s` w każdym wątku zainicjowana elementem neutralnym (0 dla +), wątek akumuluje lokalnie, na końcu kopie są scalane operatorem do oryginału (łącznie z jego wartością początkową).

**5. Wartości początkowe prywatnych kopii w reduction?**
`+ - | ^ || ` → 0; `* && ` → 1; `&` → same jedynki; `max` → najmniejsza wartość typu; `min` → największa.

**6. `critical` vs `atomic`?**
`critical` – dowolny blok, wzajemne wykluczanie (zamek); `atomic` – pojedyncza aktualizacja zmiennej (`x op= expr`, `x++`), zwykle instrukcja sprzętowa, szybsze. Wszystkie `critical` bez nazwy to jedna wspólna sekcja; nazwane (`critical(a)`, `critical(b)`) – niezależne.

**7. Co to jest niejawna bariera i gdzie występuje?**
Na końcu `parallel`, `for`, `sections`, `single`. NIE ma jej po `master`, `critical`, `atomic`, `section` ani na wejściu do żadnej konstrukcji. `nowait` znosi ją dla `for`/`sections`/`single`.

**8. `single` a `master`?**
`single` – dowolny jeden wątek, bariera na końcu; `master` – zawsze wątek 0, brak bariery.

**9. Kiedy `schedule(static)`, a kiedy `dynamic`?**
`static` – równy koszt iteracji (najmniejszy narzut, deterministyczny przydział). `static,1` – koszt monotonicznie rośnie/maleje. `dynamic`/`guided` – nieprzewidywalny koszt iteracji; `guided` ma mniejszy narzut niż `dynamic`.

**10. Do czego `ordered`?**
Fragment ciała pętli wykonywany w kolejności iteracji; wymaga klauzuli `ordered` na `for` i dyrektywy `ordered` wokół fragmentu.

**11. Co to jest wyścig danych? Jak go uniknąć?**
Dwa wątki jednocześnie, min. jeden zapisuje tę samą komórkę, brak synchronizacji. Unikanie: `private`/`reduction`, `atomic`, `critical`, zamki, podział danych tak, by wątki pisały do rozłącznych komórek.

**12. Co to jest false sharing?**
Różne wątki piszą do różnych zmiennych leżących w tej samej linii cache (64 B) → linia „skacze” między rdzeniami → spowolnienie, mimo braku wyścigu. Lek: padding (`alignas(64)`), prywatne zmienne lokalne.

**13. Co się stanie, gdy `barrier` jest w `if (omp_get_thread_num()==0)`?**
Zakleszczenie (deadlock): reszta wątków nigdy nie dotrze do bariery, a bariera czeka na wszystkie.

**14. Do czego `if` w `parallel`?**
Warunkowe uruchomienie równoległe: gdy wyrażenie jest fałszywe, blok wykonuje 1 wątek (np. dla małych n narzut równoległości się nie opłaca).

**15. Co robi `collapse(k)`?**
Skleja `k` zagnieżdżonych (idealnie zagnieżdżonych) pętli w jedną przestrzeń iteracji do podziału między wątki.

**16. Jak działają taski? Czym się różnią od `sections`?**
`task` – zadanie tworzone dynamicznie (dowolna liczba, także w rekurencji i pętlach), trafia do kolejki zespołu; `sections` – STAŁA liczba bloków znana w czasie kompilacji. Taski mają `taskwait`, `depend`, `if/final`.

**17. Po co `single` w `parallel + single + task`?**
By jeden wątek wygenerował zadania; inaczej każdy z T wątków utworzyłby własny komplet.

**18. Co robi `taskwait`? Czym się różni od `barrier`?**
`taskwait` – bieżące zadanie czeka na zakończenie swoich BEZPOŚREDNICH dzieci; `barrier` – wszystkie wątki zespołu czekają na siebie nawzajem (i na wszystkie taski). `taskgroup` – czeka też na potomków (wnuki).

**19. Dlaczego w zadaniach rekurencyjnych potrzebny jest próg (cut-off)?**
Utworzenie zadania kosztuje (alokacja, kolejka, synchronizacja). Gdy podproblem jest mały, praca < narzut → program wolniejszy od sekwencyjnego. Poniżej progu wywołujemy wersję sekwencyjną.

**20. Prawo Amdahla?**
Przyspieszenie `S(T) = 1 / (f + (1-f)/T)`, gdzie `f` – część sekwencyjna. Przy `f=0.1` maksymalnie 10× niezależnie od liczby wątków.

**21. Jak zmierzyć czas? Dlaczego dwa wywołania?**
`omp_get_wtime()` zwraca sekundy od dowolnego punktu w przeszłości – sens ma tylko różnica `end - start`.

**22. Jak zmienić liczbę wątków?**
`OMP_NUM_THREADS` (środowisko), `omp_set_num_threads(n)` (funkcja, dla kolejnych regionów), `num_threads(n)` (klauzula, tylko dla tego regionu; najsilniejsza).

**23. Co daje `default(none)`?**
Wymusza jawne wypisanie zasięgu KAŻDEJ zmiennej – wyłapuje przypadkowe `shared`.

**24. Jaki jest efekt `nowait` w dwóch kolejnych pętlach?**
Wątek, który skończy pierwszą pętlę, od razu idzie do drugiej. Bezpieczne tylko, gdy druga pętla nie zależy od wyników cudzych iteracji pierwszej (np. te same `i` i `schedule(static)`).

**25. Co to jest `flush`?**
Wymusza spójny widok pamięci wspólnej (zapisuje/odczytuje zmienne z pamięci, nie z rejestru/cache wątku). Niejawny po `barrier`, wejściu/wyjściu `critical`, `ordered`, na końcu konstrukcji `parallel/for/sections/single`.

---

## B. Pułapki „co wypisze program” (rozwiązane w `10_cwiczenia_w_stylu_kolokwium/`)

| kod | wynik / wyjaśnienie |
|---|---|
| `x=5; #pragma omp parallel private(x) { x=1; }  printf(x)` | **5** – oryginał nietknięty |
| `#pragma omp parallel num_threads(4) { for(i<3) cnt++ (atomic) }` | **12** – brak `omp for` → każdy wątek robi wszystkie iteracje |
| to samo z `#pragma omp for` | **3** |
| `r=100; parallel for reduction(+:r) for(i<10) r+=1` | **110** |
| `omp_get_num_threads()` poza regionem | **1** |
| `#pragma omp parallel for` dla pętli z `break` | **błąd kompilacji** (pętla musi być kanoniczna) |
| `#pragma omp parallel for` + `for(j...)` wewnętrzna z `j` zadeklarowanym PRZED pętlą bez `private(j)` | wyścig o `j` – wynik zły |
| `#pragma omp for` poza `parallel` | działa jak sekwencyjny (jeden wątek, „orphaned”) |
| `schedule(static,1)` n=8, T=4 | wątek 0: 0,4; 1: 1,5; 2: 2,6; 3: 3,7 |
| `schedule(static)` n=8, T=4 | wątek 0: 0,1; 1: 2,3; 2: 4,5; 3: 6,7 |
| `sections` z 5 section i 3 wątkami | każdy `section` robi jeden wątek, niektóre wątki wykonają 2 sekcje |

---

## C. Szablony rozwiązań – które wzorce stosować

| zadanie | wzorzec |
|---|---|
| suma / iloczyn / średnia / norma / iloczyn skalarny / całka | `parallel for reduction(+:s)` (lub `*`) |
| max / min / max z abs | `reduction(max:m)` lub prywatne max + `critical` raz na wątek |
| „czy wszystkie” / „czy istnieje” | `reduction(&&:ok)` / `reduction(||:ok)` |
| licznik + minimalny indeks | `reduction(+:licznik) reduction(min:idx)` (idx = INT_MAX) |
| mnożenie macierzy / macierz·wektor | `parallel for` po zewnętrznym i, reszta pętli prywatna w ciele |
| różne funkcje niezależne | `parallel sections` lub `parallel`+`single`+`task` |
| rekurencja (sort, fib) | `parallel`+`single`, `task` na gałęzie, `taskwait`, **próg** |
| iteracje o nierównym koszcie | `schedule(dynamic, k)` / `guided` |
| iteracje o liniowo rosnącym koszcie | `schedule(static, 1)` |
| równanie ciepła / Jacobi / stencil | jeden `parallel`, pętla czasowa w środku, `omp for` na przestrzeni; bariera między krokami; wskaźniki ping-pong |
| Monte Carlo | prywatny generator (ziarno = baza + tid) + `reduction(+)` |
| redukcja ręczna | prywatna suma + `critical`/`atomic` na końcu / tablica sum / drzewo |

---

## D. Błędy w skrypcie prof. Stpiczyńskiego (wyłap na kolokwium!)

| gdzie | błąd | poprawka |
|---|---|---|
| Zad. 4.1 (str. 74) | „n (n ≤ 0)” | powinno być n ≥ 0 (n > 0) |
| 4.3.2, Listing 4.2 | `s` przy `reduction(+:s)` nieinicjowane przed regionem; a, b `shared` ale uzyskują wartość w main – działa, bo każdy wątek przypisuje s | `float s = 0;` |
| 4.4.1 (opis `schedule`) | ok; uwaga: `guided` – rozmiary kawałków malejące „wykładniczo” do minimum `rozmiar` | – |
| 4.5.1, `y ← y + Ax` | `for (j=0; i<n; j++)` – warunek na `i` | `j<n` |
| 4.6.3 (maksimum) | `if (a[i]<mim)` – literówka `mim` zamiast `min` | `min` |
| 4.6.3 (ostatni algorytm max) | `priv_max=a[0]` przed regionem, a `priv_max` jest `private` → w regionie wartość nieokreślona | inicjuj WEWNĄTRZ regionu |
| 4.7 | `omp_test_lock`: „jeśli blokada jest dostępna → zwraca zero” | w standardzie zwraca **≠0 gdy PRZEJĘTO** blokadę, 0 gdy zajęta |
| 4.7 | drugi z listy `omp_get_nested` podany jako „dynamiczne dopasowywanie” | powinno być `omp_get_dynamic` |
| Listing 4.4 (Jacobi) | w pętlach `for (j=0; i<i; j++)`, `for (j=i+1; i<n; j++)` – warunki na i, ciało `x_new[j]+=...` zamiast `x_new[i]`; `abs` na double; wyścig `x_old` w drugiej pętli | patrz `07_przyklady_ze_skryptu/01_jacobi.cpp` |
| Listing 4.6 (2-D) | μ = 0.4 przy warunku stabilności Δt ≤ h²/4 → μ ≤ 0.25 | μ = 0.2 |
| Listing 4.5 | wypisuje wyniki jako „wydanie wyników…”; `u_old[j]=20` wewnątrz regionu równoległego – OK | – |

---

## E. Mini-słownik

| pojęcie | znaczenie |
|---|---|
| fork-join | tworzenie zespołu i scalanie na końcu regionu |
| work-sharing | dzielenie pracy w ramach istniejącego zespołu (`for`, `sections`, `single`) |
| region równoległy | kod w bloku po `parallel` |
| orphaned directive | dyrektywa `for` itp. poza leksykalnym zasięgiem `parallel` (np. w funkcji) – działa w kontekście wywołującego regionu |
| speedup | `S = T_seq / T_par`; efektywność `E = S / T` |
| granularność | rozmiar pojedynczego zadania – zbyt drobna = narzut |
| wyścig danych | niesynchronizowany dostęp, ≥1 zapis |
| deadlock | wątki wzajemnie czekają na siebie |
| load balancing | równomierne obciążenie wątków |
