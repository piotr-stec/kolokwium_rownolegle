// =============================================================================
// ZADANIE 4.1 – dwie pętle `omp for` w jednym bloku równoległym, schedule(static,5)
// =============================================================================
// TREŚĆ: wczytaj n, utwórz tablice a i b. W bloku równoległym:
//   pętla 1: a[i] = nr wątku, b[i] = losowa liczba z <0;10)
//   pętla 2: a[i] = a[i] + b[i]
// Podział pracy: omp for, schedule(static, 5). Po bloku wypisz obie tablice.
//
// KLUCZOWE PUNKTY (pytania z kolokwium!):
//  1. Jeden #pragma omp parallel + DWA #pragma omp for – region tworzymy RAZ
//     (taniej niż 2 × parallel for), a wątki są te same.
//  2. Między pętlami jest niejawna bariera. Czy można dać nowait? TAK – bo
//     obie pętle mają IDENTYCZNY schedule(static,5) i ten sam zakres, więc
//     wątek w pętli 2 dostaje DOKŁADNIE te same indeksy co w pętli 1
//     (gwarancja standardu dla schedule static z tym samym n i kwantem).
//     Bez jednakowego schedule static nowait byłoby błędem (wyścig).
//  3. rand() NIE jest bezpieczne wątkowo (wspólny stan) – w pracy produkcyjnej
//     użyj rand_r(&seed) z prywatnym ziarnem albo std::mt19937 na wątek.
//     Tu używamy prywatnego generatora, więc wynik jest poprawny.
//  4. UWAGA na literówkę w skrypcie: „n ≤ 0” powinno być „n ≥ 0 / n > 0”.
//
// Przykładowe wyjście dla n=16, T=4 (a = numer wątku + b):
//    a[0..4] - wątek 0, a[5..9] - wątek 1, a[10..14] - wątek 2, a[15] - wątek 3
// =============================================================================
#include <iostream>
#include <vector>
#include <cstdlib>
#include <omp.h>
using namespace std;

int main() {
    int n;
    if (!(cin >> n) || n <= 0) n = 23;      // domyślnie, gdy brak wejścia

    vector<int> a(n), b(n);
    vector<int> kto(n);                     // kto wykonał iterację w pętli 1

    #pragma omp parallel shared(a, b, kto, n)
    {
        // prywatny generator (xorshift) – każdy wątek inne ziarno → brak wyścigu
        unsigned int seed = 12345u + 7919u * omp_get_thread_num();
        auto losuj10 = [&seed]() {
            seed = seed * 1103515245u + 12345u;     // prosty LCG
            return (int)((seed >> 16) % 10);        // 0..9
        };

        #pragma omp for schedule(static, 5) nowait   // nowait OK – patrz punkt 2
        for (int i = 0; i < n; i++) {
            a[i] = omp_get_thread_num();    // 1) numer wątku
            b[i] = losuj10();               // 2) losowa z <0;10)
            kto[i] = a[i];
        }

        #pragma omp for schedule(static, 5)          // ten sam podział → te same i
        for (int i = 0; i < n; i++)
            a[i] = a[i] + b[i];
    }   // bariera + join

    // wypis tablic PO bloku (sekwencyjnie)
    cout << "a: "; for (int x : a) cout << x << ' ';
    cout << "\nb: "; for (int x : b) cout << x << ' ';
    cout << "\nwatek(i): "; for (int x : kto) cout << x << ' ';
    cout << endl;

    // samosprawdzenie: a[i] == kto[i] + b[i]
    bool ok = true;
    for (int i = 0; i < n; i++) ok &= (a[i] == kto[i] + b[i]);
    cout << (ok ? "OK: a[i] = watek + b[i]" : "BLAD") << endl;
    return ok ? 0 : 1;
}
