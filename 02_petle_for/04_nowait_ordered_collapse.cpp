// =============================================================================
// 04_nowait_ordered_collapse.cpp – klauzule dyrektywy FOR: nowait, ordered,
//                                  collapse, lastprivate, break (zakaz!)
// =============================================================================
#include <cstdio>
#include <vector>
#include <omp.h>
using namespace std;

int main() {
    omp_set_num_threads(4);

    // ---------------------------------------------------------------
    // (1) NOWAIT – wątek, który skończył pierwszą pętlę, idzie dalej
    //     (przykład ze skryptu). Poprawne tylko gdy 2. pętla nie czyta
    //     tego, co 1. pętla zapisała w CUDZYCH iteracjach.
    // ---------------------------------------------------------------
    const int n = 12;
    vector<int> a(n, 0), b(n, 0);
    #pragma omp parallel
    {
        #pragma omp for nowait schedule(static)
        for (int i = 0; i < n; i++) a[i] = i * 2;

        // b[i] zależy tylko od a[i] - ten sam i trafia do tego samego wątku
        // (schedule(static) + ten sam zakres) => nowait jest bezpieczne
        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) b[i] = a[i] + 1;
    }
    printf("nowait: b =");
    for (int x : b) printf(" %d", x);
    printf("\n");

    // KONTRPRZYKŁAD (NIE ROBIĆ): b[i] = a[n-1-i] + 1 z nowait => wyścig,
    // bo a[n-1-i] mógł policzyć inny, jeszcze niedokończony wątek.

    // ---------------------------------------------------------------
    // (2) ORDERED – ciało pętli równolegle, ale fragment ordered w kolejności
    //     iteracji (jak sekwencyjnie). Wymaga klauzuli ordered na `for`.
    // ---------------------------------------------------------------
    printf("\nordered (kolejnosc jak sekwencyjnie, ale 'praca' rownolegle):\n  ");
    #pragma omp parallel for ordered schedule(static, 1)
    for (int i = 0; i < 12; i++) {
        volatile double praca = 0;                 // „intensywne obliczenia” równolegle
        for (int k = 0; k < 100000 * (12 - i); k++) praca += k;
        #pragma omp ordered
        printf("%d ", i);                          // zawsze 0 1 2 ... 11
    }
    printf("\n");

    // ---------------------------------------------------------------
    // (3) COLLAPSE(2) – sklejenie dwóch pętli w jedną przestrzeń iteracji
    //     Gdy zewnętrzna pętla ma mało iteracji (tu 2), a wątków jest 4, bez
    //     collapse dwa wątki nic by nie robiły.
    // ---------------------------------------------------------------
    int zajete[4] = {0, 0, 0, 0};
    #pragma omp parallel for collapse(2) schedule(static) reduction(+ : zajete[:4])
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 8; j++)
            zajete[omp_get_thread_num()]++;        // ile iteracji na wątek
    printf("\ncollapse(2): iteracji na watek: %d %d %d %d (razem 16, rowno po 4)\n",
           zajete[0], zajete[1], zajete[2], zajete[3]);

    int zajete2[4] = {0, 0, 0, 0};
    #pragma omp parallel for schedule(static) reduction(+ : zajete2[:4])
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 8; j++)
            zajete2[omp_get_thread_num()]++;
    printf("bez collapse: iteracji na watek: %d %d %d %d (tylko 2 watki pracuja)\n",
           zajete2[0], zajete2[1], zajete2[2], zajete2[3]);

    // ---------------------------------------------------------------
    // (4) LASTPRIVATE – po pętli zmienna ma wartość z ostatniej iteracji
    // ---------------------------------------------------------------
    int ost = 0;
    #pragma omp parallel for lastprivate(ost)
    for (int i = 0; i < 100; i++) ost = i;
    printf("\nlastprivate: ost = %d (oczekiwane 99)\n", ost);

    // ---------------------------------------------------------------
    // (5) Czego NIE wolno w pętli omp for
    //     - break / return / goto wychodzące z pętli
    //     - zmiennej sterującej niecałkowitej (w OpenMP 2.x) i jej modyfikacji
    //     - niekanonicznej postaci (np. i = f(i))
    //     Zamiast `break` użyj flagi i `continue`, lub OpenMP 4.0 `cancel`.
    // ---------------------------------------------------------------
    // Poniżej: „szukanie pierwszego wystąpienia” bez break – patrz zad 4.15.
    return 0;
}
