// =============================================================================
// 01_schedule_demo.cpp – klauzula schedule: static / static,k / dynamic / guided
// =============================================================================
// Program drukuje, który wątek wykonał którą iterację – dzięki temu SAM widzisz
// różnicę w podziale pracy (to jest typowe pytanie: „który wątek wykona iterację i?”).
// Zawsze używamy 4 wątków i n = 16.
// =============================================================================
#include <cstdio>
#include <omp.h>

const int N = 16;
int wlasciciel[N];

void pokaz(const char* nazwa) {
    printf("%-22s: ", nazwa);
    for (int i = 0; i < N; i++) printf("%d ", wlasciciel[i]);
    printf("\n");
}

int main() {
    omp_set_num_threads(4);
    printf("Tabela: indeks iteracji -> numer wątku, który ją wykonał\n");
    printf("%-22s: ", "iteracja");
    for (int i = 0; i < N; i++) printf("%d ", i % 10);
    printf("\n\n");

    // static – ciągłe bloki po n/T
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) wlasciciel[i] = omp_get_thread_num();
    pokaz("static");                 // 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3

    // static,1 – cyklicznie po jednej
    #pragma omp parallel for schedule(static, 1)
    for (int i = 0; i < N; i++) wlasciciel[i] = omp_get_thread_num();
    pokaz("static,1");               // 0 1 2 3 0 1 2 3 ...

    // static,2 – cyklicznie po dwie (przykład ze skryptu: schedule(static,2))
    #pragma omp parallel for schedule(static, 2)
    for (int i = 0; i < N; i++) wlasciciel[i] = omp_get_thread_num();
    pokaz("static,2");               // 0 0 1 1 2 2 3 3 0 0 1 1 ...

    // static,5 – kwant z zadania 4.1
    #pragma omp parallel for schedule(static, 5)
    for (int i = 0; i < N; i++) wlasciciel[i] = omp_get_thread_num();
    pokaz("static,5 (zad.4.1)");     // 0 0 0 0 0 1 1 1 1 1 2 2 2 2 2 3

    // dynamic – kto wolny, ten bierze; nierówne iteracje => wynik NIEdeterministyczny
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < N; i++) {
        wlasciciel[i] = omp_get_thread_num();
        // iteracje o nierównym koszcie: parzyste „ciężkie”
        volatile double s = 0;
        for (int k = 0; k < (i % 2 == 0 ? 200000 : 2000); k++) s += k;
    }
    pokaz("dynamic,1 (losowo)");

    // guided – kawałki maleją: duże na początku, małe na końcu
    #pragma omp parallel for schedule(guided)
    for (int i = 0; i < N; i++) wlasciciel[i] = omp_get_thread_num();
    pokaz("guided");

    // runtime – wybór przez zmienną środowiskową
    // uruchom:  OMP_SCHEDULE="static,3" ./01_schedule_demo
    #pragma omp parallel for schedule(runtime)
    for (int i = 0; i < N; i++) wlasciciel[i] = omp_get_thread_num();
    pokaz("runtime (OMP_SCHEDULE)");

    // ---- wersja jak w skrypcie: wypisywanie z wnętrza regionu ----
    printf("\nPrzykład ze skryptu (static,2), n=8:\n");
    int iam, i;
    #pragma omp parallel private(iam, i) num_threads(2)
    {
        iam = omp_get_thread_num();
        #pragma omp for schedule(static, 2)
        for (i = 0; i < 8; i++) {
            #pragma omp critical
            printf("  Watek %d wykonuje %d\n", iam, i);
        }
    }
    return 0;
}
