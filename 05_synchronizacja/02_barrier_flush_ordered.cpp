// =============================================================================
// 02_barrier_flush_ordered.cpp – barrier, nowait vs bariera, flush, ordered,
//                                 wzorzec producent–konsument i faza obliczeń
// =============================================================================
// barrier – wszyscy czekają. KAŻDY wątek zespołu musi do niej dotrzeć (inaczej DEADLOCK;
//           nie wolno barrier w if(thread_num==0), w critical, w for, w single, w master).
//
// Niejawne uzgodnienia pamięci (flush) – skrypt 4.6.5:
//   po barrier, wejście/wyjście critical, wejście/wyjście ordered,
//   wyjście z parallel / for / sections / single.
//
// Poniżej: dwufazowe obliczenie, w którym faza 2 potrzebuje WSZYSTKICH wyników fazy 1
// (stąd bariera – i dlatego `nowait` w fazie 1 byłby tu BŁĘDEM).
// =============================================================================
#include <cstdio>
#include <vector>
#include <unistd.h>
#include <omp.h>
using namespace std;

int main() {
    omp_set_num_threads(4);
    const int n = 12;

    // ---------- Faza 1: kwadraty; Faza 2: wygładzanie sąsiadami ----------
    vector<int> a(n), b(n, 0);
    #pragma omp parallel shared(a, b)
    {
        #pragma omp for schedule(static)          // niejawna bariera na końcu: OK
        for (int i = 0; i < n; i++) a[i] = i * i;
        // gdyby tu było nowait: wątek mógłby przejść dalej i czytać a[i+1],
        // które jeszcze liczy inny wątek → wyścig

        #pragma omp for schedule(static)
        for (int i = 1; i < n - 1; i++)
            b[i] = a[i - 1] + a[i] + a[i + 1];    // potrzebuje sąsiednich a[]
    }
    bool ok = true;
    for (int i = 1; i < n - 1; i++)
        ok &= (b[i] == (i - 1) * (i - 1) + i * i + (i + 1) * (i + 1));
    printf("dwie fazy z bariera: %s\n", ok ? "OK" : "BLAD");

    // ---------- jawna barrier: wszyscy dochodzą, potem wspólnie ruszają ----------
    printf("--- barrier ---\n");
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        usleep(50000 * (t + 1));                  // wątki kończą „pracę” w różnym czasie
        #pragma omp critical
        printf("  wątek %d skończył pracę po %.2fs\n", t, omp_get_wtime() - t0);

        #pragma omp barrier                       // czekamy na najwolniejszego

        #pragma omp critical
        printf("  wątek %d wystartował fazę 2 po %.2fs (wszyscy w tym samym momencie)\n",
               t, omp_get_wtime() - t0);
    }

    // ---------- flush + flaga (producent-konsument) – wzorzec z użyciem atomic ----------
    // Współczesny poprawny sposób: atomic read/write (daje też uzgodnienie pamięci).
    printf("--- producent/konsument z flaga ---\n");
    int dane = 0, flaga = 0;
    #pragma omp parallel num_threads(2) shared(dane, flaga)
    {
        if (omp_get_thread_num() == 0) {          // producent
            dane = 42;
            #pragma omp flush(dane)               // opublikuj dane...
            #pragma omp atomic write
            flaga = 1;                            // ...a potem flagę
            #pragma omp flush(flaga)
        } else {                                  // konsument
            int f = 0;
            while (!f) {
                #pragma omp atomic read
                f = flaga;
                #pragma omp flush(flaga)
            }
            #pragma omp flush(dane)
            printf("  konsument odebrał dane = %d\n", dane);
            ok &= (dane == 42);
        }
    }

    // ---------- ordered: kolejność jak sekwencyjnie ----------
    printf("--- ordered ---\n");
    printf("  ");
    #pragma omp parallel for ordered schedule(dynamic)
    for (int i = 0; i < 16; i++) {
        usleep(1000 * ((i * 7) % 5));             // różne czasy pracy
        #pragma omp ordered
        printf("%d ", i);                         // zawsze rosnąco
    }
    printf("\n");

    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
