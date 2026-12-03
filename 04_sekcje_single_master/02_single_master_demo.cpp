// =============================================================================
// 02_single_master_demo.cpp – single, master, masked, copyprivate, nowait, barrier
// =============================================================================
//            |  kto wykonuje        | bariera NA WEJŚCIU | bariera NA WYJŚCIU
// -----------+----------------------+--------------------+-----------------------
//  single    | dowolny JEDEN wątek  |       nie          | TAK (znosi nowait)
//  master    | tylko wątek 0        |       nie          | NIE
//  critical  | wszyscy, pojedynczo  |       nie          | nie
//  for       | wszyscy, podział     |       nie          | TAK (znosi nowait)
//
// Konsekwencja: po `master` reszta wątków NIE czeka. Jeśli inni potrzebują
// wyniku mastera → dodaj jawny `#pragma omp barrier`.
// =============================================================================
#include <cstdio>
#include <unistd.h>
#include <omp.h>

int main() {
    omp_set_num_threads(4);

    // ---- single: jeden wątek (dowolny), reszta czeka na barierze ----
    printf("--- single ---\n");
    #pragma omp parallel
    {
        #pragma omp single
        {
            printf("single wykonuje wątek %d (jeden z %d)\n",
                   omp_get_thread_num(), omp_get_num_threads());
        }   // bariera: wszyscy czekają na dokończenie
        // tu wszyscy już widzą skutki single
    }

    // ---- master: tylko wątek 0, BEZ bariery ----
    printf("--- master ---\n");
    int dane = 0;
    #pragma omp parallel shared(dane)
    {
        #pragma omp master
        {
            usleep(50000);
            dane = 123;              // master ustawia
        }
        // BEZ bariery: inne wątki mogą TU dotrzeć, zanim master skończy
        #pragma omp barrier          // z barierą – każdy wątek widzi dane = 123
        #pragma omp critical
        printf("wątek %d widzi dane = %d\n", omp_get_thread_num(), dane);
    }

    // ---- copyprivate: rozesłanie wartości z single do wszystkich wątków ----
    printf("--- single copyprivate ---\n");
    #pragma omp parallel
    {
        int x;                       // prywatne w każdym wątku
        #pragma omp single copyprivate(x)
        {
            x = 99;                  // jeden wątek ustawia → kopiowane do prywatnych x
        }
        #pragma omp critical
        printf("wątek %d: x = %d\n", omp_get_thread_num(), x);
    }

    // ---- single nowait: reszta nie czeka ----
    printf("--- single nowait ---\n");
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single nowait
        { usleep(200000); }          // jeden wątek „zajęty” 0.2 s
        // pozostałe wątki od razu przechodzą dalej
        #pragma omp critical
        printf("  wątek %d dotarł po %.3fs\n", omp_get_thread_num(), omp_get_wtime() - t0);
    }

    // ---- typowy wzorzec: parallel + single + inicjalizacja, potem praca ----
    printf("--- inicjalizacja w single, potem praca równoległa ---\n");
    const int n = 16;
    int tab[n];
    long suma = 0;
    #pragma omp parallel shared(tab, suma)
    {
        #pragma omp single
        {
            for (int i = 0; i < n; i++) tab[i] = i;   // inicjalizacja (np. I/O)
        }   // bariera → tablica gotowa dla wszystkich
        #pragma omp for reduction(+ : suma)
        for (int i = 0; i < n; i++) suma += tab[i];
    }
    printf("suma = %ld (oczekiwane 120)\n", suma);
    return suma == 120 ? 0 : 1;
}
