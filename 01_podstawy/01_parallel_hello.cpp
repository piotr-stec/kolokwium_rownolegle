// =============================================================================
// 01_parallel_hello.cpp  –  Listing 4.1 ze skryptu + klauzule dyrektywy PARALLEL
// =============================================================================
// CO TU JEST:
//   * #pragma omp parallel            – tworzy zespół wątków, KAŻDY wykonuje cały blok
//   * num_threads(n)                  – liczba wątków tylko dla tego regionu
//   * if(warunek)                     – warunkowa równoległość
//   * omp_get_thread_num / omp_get_num_threads / omp_in_parallel
//   * niejawna bariera na końcu regionu
//
// PYTANIA KOLOKWIALNE, KTÓRE TU WIDAĆ:
//   - Ile wynosi omp_get_num_threads() POZA regionem?            → 1
//   - Czy kolejność wypisywania "Hello" jest deterministyczna?    → NIE
//   - Co robi if(0)?                                              → blok wykona 1 wątek
// Kompilacja: g++-16 -fopenmp -O2 01_parallel_hello.cpp -o hello
// =============================================================================
#include <cstdio>
#include <omp.h>

int main() {
    printf("begin  (wątków poza regionem: %d, in_parallel=%d)\n",
           omp_get_num_threads(), omp_in_parallel());   // 1 oraz 0

    // ---- (1) Najprostszy region: każdy wątek wykonuje cały blok ----
    // iam, np zadeklarowane WEWNĄTRZ bloku => automatycznie prywatne.
    // (skrypt robi to przez private(np,iam) – to jest równoważne)
    #pragma omp parallel
    {
        int iam = omp_get_thread_num();
        int np  = omp_get_num_threads();
        printf("Hello from %d of %d\n", iam, np);
    }   // <- tu niejawna bariera: dalej idzie już tylko master

    // ---- (2) num_threads – dokładnie 3 wątki ----
    #pragma omp parallel num_threads(3)
    {
        printf("[num_threads(3)] wątek %d z %d\n",
               omp_get_thread_num(), omp_get_num_threads());
    }

    // ---- (3) if(...) – warunkowa równoległość ----
    // Gdy wyrażenie == 0, blok wykonuje wyłącznie master (zespół 1-osobowy).
    int n = 5;
    #pragma omp parallel if(n > 1000) num_threads(4)
    {
        #pragma omp critical      // żeby linie się nie mieszały
        printf("[if(n>1000)] wątek %d z %d (n=%d, za małe => 1 wątek)\n",
               omp_get_thread_num(), omp_get_num_threads(), n);
    }

    // ---- (4) omp_set_num_threads działa na NASTĘPNE regiony ----
    omp_set_num_threads(2);
    #pragma omp parallel
    {
        #pragma omp single   // single: tylko jeden wątek drukuje (patrz 04_sekcje_single_master)
        printf("[omp_set_num_threads(2)] w regionie jest %d wątków\n",
               omp_get_num_threads());
    }

    // ---- (5) Wątki wykonują blok RÓWNOLEGLE – demonstracja niedeterminizmu ----
    #pragma omp parallel num_threads(4)
    {
        for (int k = 0; k < 2; k++)
            printf("wątek %d krok %d\n", omp_get_thread_num(), k);
    }
    // Kolejność linii różni się między uruchomieniami (wyścig o stdout).

    printf("end\n");
    return 0;
}
