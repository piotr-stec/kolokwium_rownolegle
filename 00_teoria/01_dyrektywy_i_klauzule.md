# OpenMP – wszystkie dyrektywy i klauzule (ściąga do kolokwium)

Skrót: **bariera** = niejawna bariera na końcu konstrukcji.
Składnia: `#pragma omp dyrektywa klauzula1 klauzula2 ...` + instrukcja / blok strukturalny (jedno wejście, jedno wyjście – nie wolno `goto`/`break`/`return` wyskakiwać z bloku).

---

## 0. Model wykonania (skrypt 4.1)

```
 master ──────┬───────────────┬──────────── master
              │  fork         │ join (bariera)
              ├─ wątek 1 ─────┤
              ├─ wątek 2 ─────┤      ← region równoległy (#pragma omp parallel)
              └─ wątek 3 ─────┘
```
* Program startuje jednym wątkiem (**master**, numer 0).
* `parallel` → tworzy **zespół wątków** (fork). Na końcu **niejawna bariera** (join), dalej znów tylko master.
* Wątek, który trafi na *zagnieżdżony* `parallel`, domyślnie wykonuje go sam (zagnieżdżanie wyłączone, chyba że `omp_set_nested` / `omp_set_max_active_levels`).
* Numeracja wątków w zespole stała: 0..T-1.
* Pragmy są **ignorowane** przez kompilator bez OpenMP → program nadal działa sekwencyjnie. Funkcje `omp_*` wymagają `#ifdef _OPENMP` (zad. 4.17).

Kompilacja: `g++-16 -fopenmp -O2 plik.cpp -o plik` (na macOS z Homebrew), liczba wątków: `export OMP_NUM_THREADS=4`.

---

## 1. `parallel` – tworzenie regionu równoległego

```cpp
#pragma omp parallel [klauzule]
{ ... }                       // KAŻDY wątek wykonuje CAŁY blok
```
Klauzule (skrypt 4.3.1): `if(wyr)`, `num_threads(n)`, `private`, `firstprivate`, `shared`, `default(shared|none)`, `copyin`, `reduction(op:lista)`.

| klauzula | znaczenie |
|---|---|
| `if(wyr)` | jeśli `wyr == 0` → region wykona tylko 1 wątek (np. `if(n > 10000)` – nie opłaca się dla małych danych) |
| `num_threads(n)` | liczba wątków w TYM regionie (priorytet: `if` → `num_threads` → `omp_set_num_threads` → `OMP_NUM_THREADS`) |
| `shared(l)` | zmienne wspólne (domyślne dla zmiennych zadeklarowanych **przed** regionem) |
| `private(l)` | każdy wątek ma własną, **niezainicjowaną** kopię (śmieci!); po regionie wartość oryginału bez zmian |
| `firstprivate(l)` | jak `private`, ale kopia **zainicjowana** wartością z wątku głównego sprzed regionu |
| `default(shared/none)` | `none` = kompilator wymusza jawne wypisanie KAŻDEJ zmiennej (najlepsza praktyka, łapie błędy) |
| `copyin(l)` | kopiuje wartość zmiennej `threadprivate` mastera do kopii wątków |
| `reduction(op:l)` | patrz sekcja 6 |

**Zasięg zmiennych** (skrypt 4.3.2):
* zmienna zadeklarowana **poza** regionem → domyślnie `shared`,
* zmienna zadeklarowana **wewnątrz** bloku → automatycznie `private` (najczystszy sposób!),
* zmienna sterująca pętli `for` po `#pragma omp for` → automatycznie `private`,
* `lastprivate(l)` (tylko przy `for`/`sections`) – jak `private`, ale po pętli oryginał dostaje wartość z **ostatniej logicznie iteracji** (jak w kodzie sekwencyjnym).

---

## 2. Dzielenie pracy (work-sharing) – MUSZĄ być wewnątrz `parallel`

Wszystkie wątki zespołu muszą dojść do konstrukcji (inaczej deadlock na barierze).

### 2.1 `for`
```cpp
#pragma omp parallel
{
    #pragma omp for [klauzule]
    for (int i = 0; i < n; i++) { ... }
}
```
* iteracje są dzielone między wątki, **każda wykonana dokładnie raz**;
* pętla musi być **kanoniczna**: `for (int i = a; i < b; i += c)` – liczba obrotów znana przed startem, `i` typu całkowitego, **zakaz `break`**, brak modyfikacji `i` w ciele;
* iteratorowa zmienna pętli jest automatycznie prywatna;
* klauzule: `private, firstprivate, lastprivate, reduction, schedule, nowait, ordered, collapse(k)`;
* na końcu **bariera** (znosi ją `nowait`).

**`schedule(rodzaj[,rozmiar])`** (skrypt 4.4.1):

| rodzaj | jak dzieli | kiedy |
|---|---|---|
| `static` (bez rozmiaru) | ~równe, **ciągłe** bloki: wątek 0 dostaje `0..n/T-1`, wątek 1 kolejny blok… | iteracje o równym koszcie (najmniejszy narzut) |
| `static, k` | kawałki po `k` iteracji rozdawane **cyklicznie** (round-robin) | koszt iteracji rośnie/maleje w sposób przewidywalny (zad. 4.16), lub gdy ważna jest lokalność |
| `dynamic, k` | wolny wątek bierze kolejny kawałek `k` (domyślnie 1) z kolejki | iteracje o **nierównym, nieprzewidywalnym** koszcie; narzut na synchronizację kolejki |
| `guided, k` | jak dynamic, ale rozmiar kawałka maleje wykładniczo, aż do min. `k` | nierówny koszt, mniejszy narzut niż dynamic |
| `runtime` | decyduje zmienna środowiskowa `OMP_SCHEDULE` (np. `"dynamic,16"`) | eksperymenty bez rekompilacji |
| `auto` | decyduje kompilator/runtime | – |

Przykład podziału dla `n=16`, `T=4`:
```
static        : T0:0-3     T1:4-7     T2:8-11    T3:12-15
static,1      : T0:0,4,8,12   T1:1,5,9,13   T2:2,6,10,14   T3:3,7,11,15
static,2      : T0:0,1,8,9    T1:2,3,10,11   T2:4,5,12,13   T3:6,7,14,15
```

**`nowait`** – znosi barierę po `for`. Bezpieczne tylko, gdy następna pętla NIE zależy od wyników poprzedniej
(albo ten sam wątek przetwarza te same indeksy – `schedule(static)` w obu pętlach z tym samym `n`).

**`ordered`** – klauzula na `for` + dyrektywa `#pragma omp ordered` w ciele: ten fragment wykona się w kolejności iteracji jak sekwencyjnie (reszta ciała równolegle).

**`collapse(k)`** – skleja `k` zagnieżdżonych pętli (muszą być idealnie zagnieżdżone) w jedną przestrzeń iteracji – lepsze wyrównanie obciążenia przy małym `n` zewnętrznym.

### 2.2 `sections`
```cpp
#pragma omp parallel
{
    #pragma omp sections [klauzule]
    {
        #pragma omp section
        { /* blok 1 */ }
        #pragma omp section
        { /* blok 2 */ }
    }
}
```
* do pracy, której **nie da się zapisać pętlą** (różne funkcje – zad. 4.6);
* każdy `section` wykona **dokładnie jeden wątek**, przydział **zawsze dynamiczny**; jeden wątek może dostać kilka sekcji (gdy wątków < sekcji) – dlatego „algorytm nie powinien wymuszać osobnego wątku na funkcję”;
* klauzule: `private, firstprivate, lastprivate, reduction, nowait`; bariera na końcu.
* Ograniczenie: liczba sekcji ustalona w czasie kompilacji (do dynamicznej liczby zadań → `task`).

### 2.3 `single`
```cpp
#pragma omp single [private, firstprivate, copyprivate, nowait]
{ ... }
```
Blok wykonuje **dokładnie jeden (dowolny)** wątek, reszta czeka na **barierze** (chyba że `nowait`). Użycie: inicjalizacja, I/O, zerowanie wspólnej zmiennej (`res = 0` w Jacobim), a także **start tasków** (`parallel` → `single` → `task`).
`copyprivate(x)` – wątek, który wykonał `single`, rozsyła wartość `x` do prywatnych kopii pozostałych.

### 2.4 `parallel for`, `parallel sections` (skrypt 4.5)
Skróty, gdy w regionie jest tylko pętla / tylko sections. Klauzule = suma klauzul `parallel` i `for`/`sections`, **bez `nowait`** (po prostu nie ma sensu – i tak jest bariera kończąca region).

```cpp
#pragma omp parallel for shared(n,x,y,alpha) // AXPY
for (int i = 0; i < n; i++) y[i] += alpha * x[i];
```

---

## 3. Synchronizacja (skrypt 4.6)

| konstrukcja | działanie | uwagi |
|---|---|---|
| `barrier` | wszyscy czekają, aż wszyscy dotrą | każdy wątek zespołu MUSI ją wywołać; brak barier w `master` |
| `master` | blok wykonuje tylko wątek 0 | **bez bariery** na wejściu i wyjściu (inaczej niż `single`!) |
| `critical [(nazwa)]` | wzajemne wykluczanie – naraz 1 wątek | wszystkie `critical` **bez nazwy** to jedna wspólna blokada! Nazwane o różnych nazwach działają niezależnie |
| `atomic` | atomowa aktualizacja *jednej* zmiennej: `x op= expr`, `x++`, `x = x op expr` | szybsze od `critical` (instrukcja sprzętowa), chroni tylko zapis/odczyt `x` – `expr` liczone nieatomowo |
| `flush(lista)` | uzgodnienie widoku pamięci (rejestry/cache → pamięć) | niejawny po: barrier, wejściu/wyjściu `critical`, `ordered`, na wyjściu z `parallel/for/sections/single` |
| `ordered` | patrz `for ordered` | – |

**Zamki (locks)** – funkcje biblioteczne dla złożonych przypadków (skrypt 4.7):
`omp_init_lock`, `omp_set_lock` (czeka), `omp_unset_lock`, `omp_test_lock` (nie czeka; **zwraca ≠0 gdy się udało** w nowszym standardzie – w skrypcie opis odwrotny, uważaj!), `omp_destroy_lock`.

---

## 4. Taski (`task`) – dla rekurencji i nieregularnych struktur (zad. 16.11)

```cpp
#pragma omp parallel
{
    #pragma omp single          // jeden wątek generuje zadania, cały zespół je wykonuje
    {
        #pragma omp task shared(a) firstprivate(l,r)
        rekurencja(a, l, m);
        #pragma omp task
        rekurencja(a, m, r);
        #pragma omp taskwait    // czekaj na zakończenie WŁASNYCH dzieci
    }
}
```
* `task` – wycinek kodu pakowany w zadanie; wykona go dowolny wątek zespołu, **kiedyś** (nie od razu).
* **Domyślny zasięg zmiennych w tasku**: zmienne `shared` w otaczającym kontekście zostają `shared`, pozostałe (np. zmienne lokalne funkcji) → **`firstprivate`**. Dlatego rekurencyjne taski zwykle działają „same z siebie”.
* `taskwait` – czeka tylko na bezpośrednie dzieci bieżącego zadania (nie wnuki). `taskgroup` – czeka też na potomków.
* `if(wyr)` – gdy fałsz, zadanie jest wykonywane natychmiast przez wątek tworzący (**undeferred**), bez kolejkowania. `final(wyr)` – gdy prawda, wszystkie zadania-potomki też są „final” (wykonywane inline) → **to jest cut-off** (próg).
* `depend(in/out/inout: x)` – zależności między zadaniami; `priority(n)`; `untied`; `mergeable`.
* `taskloop [grainsize(n)|num_tasks(n)]` – pętla dzielona na taski (jak `for`, ale na tasach).
* `taskyield` – pozwala wątkowi przełączyć się na inny task.

**Zasada złotego kciuka (zadanie 16.11):** za dużo tasków → więcej czasu na zarządzanie niż praca.
Rozwiązanie: **próg (cut-off)** – poniżej pewnego rozmiaru podproblemu wywołuj wersję sekwencyjną
(`if (r - l > PROG) { task... } else { sekwencyjnie }` lub `task if(r-l > PROG)` / `final(...)`).

---

## 5. Biblioteka funkcji (skrypt 4.7)

| funkcja | opis |
|---|---|
| `omp_set_num_threads(n)` / `omp_get_num_threads()` | ustaw / odczytaj liczbę wątków (get **poza** regionem = 1!) |
| `omp_get_max_threads()` | ile wątków dostanie następny region |
| `omp_get_thread_num()` | numer wątku 0..T-1 |
| `omp_get_num_procs()` | liczba dostępnych procesorów |
| `omp_in_parallel()` | czy jesteśmy w regionie równoległym |
| `omp_set_nested / omp_get_nested` | zagnieżdżone regiony (przestarzałe → `omp_set_max_active_levels`) |
| `omp_set_dynamic / omp_get_dynamic` | dynamiczne dopasowanie liczby wątków (w trakcie regionu stała!) |
| `omp_get_wtime()` | czas w sekundach; wołać **dwa razy** i odjąć |
| `omp_init_lock`, `omp_set_lock`, … | blokady |

Zmienne środowiskowe: `OMP_NUM_THREADS`, `OMP_SCHEDULE`, `OMP_NESTED`, `OMP_DYNAMIC`.

---

## 6. Redukcja – `reduction(op:lista)`

Działanie:
1. każdy wątek dostaje **prywatną kopię** zainicjowaną **elementem neutralnym** operatora,
2. wątek liczy na swojej kopii,
3. na końcu kopie są łączone operatorem z oryginałem (wartość sprzed pętli też wchodzi do wyniku!).

| operator | wartość początkowa kopii |
|---|---|
| `+`  `-` `|` `^` `||` | 0 |
| `*` `&&` | 1 |
| `&` | ~0 (same jedynki) |
| `max` | najmniejsza możliwa wartość typu |
| `min` | największa możliwa wartość typu |

Dopuszczalne w skrypcie: `+ − * & | ^ && ||` (w OpenMP ≥ 3.1 także `max`, `min`).
Uwagi:
* operator `-` : kopie są łączone przez `+`! (zad. 4.5: `s -= 1.0/i` w pętli → wynik = –(suma)),
* zmienna z `reduction` **nie może** być jednocześnie `shared` ani `private`,
* typ musi pasować do operatora (`&&` na `bool/int`, `&` na całkowitych…),
* redukcja po tablicy (`reduction(+:tab[:n])`) – OpenMP ≥ 4.5.

**Redukcja bez klauzuli (zad. 4.9 / 9.11)** – cztery metody:
1. prywatna suma + `critical` / `atomic` / zamek na końcu (każdy wątek tylko RAZ wchodzi do sekcji krytycznej),
2. tablica sum częściowych `part[tid]` + sekwencyjne dodanie przez mastera,
3. **redukcja drzewiasta** – `log2(T)` kroków, w każdym połowa wartości dodaje drugą połowę: `a[i] += a[i + half]`.
4. NIGDY: `sum += a[i]` w `critical` wewnątrz pętli (poprawne, ale sekwencyjne = wolniej niż kod sekwencyjny).

---

## 7. Tabela: które klauzule przy której dyrektywie

| dyrektywa | private | firstprivate | lastprivate | shared | default | reduction | schedule | nowait | ordered | collapse | if | num_threads | copyin | copyprivate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `parallel` | ✔ | ✔ | | ✔ | ✔ | ✔ | | | | | ✔ | ✔ | ✔ | |
| `for` | ✔ | ✔ | ✔ | | | ✔ | ✔ | ✔ | ✔ | ✔ | | | | |
| `sections` | ✔ | ✔ | ✔ | | | ✔ | | ✔ | | | | | | |
| `single` | ✔ | ✔ | | | | | | ✔ | | | | | | ✔ |
| `parallel for` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✔ | ✔ | ✔ | ✔ | ✔ | |
| `parallel sections` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | ✘ | | | ✔ | ✔ | ✔ | |
| `task` | ✔ | ✔ | | ✔ | ✔ | | | | | | ✔ | | | |

## 8. Które konstrukcje mają niejawną barierę

| bariera na końcu | brak bariery |
|---|---|
| `parallel`, `for`, `sections`, `single` | `master`, `critical`, `atomic`, `task` (!), `section` |
| zniesiesz `nowait` (nie dla `parallel`) | `taskwait` / `barrier` – to sam jawny punkt synchronizacji |

> Pamiętaj: **koniec `parallel` ma ZAWSZE barierę** (też z taskami – przed końcem regionu wszystkie taski zostaną dokończone).
