// =============================================================================
// 02_fibonacci.cpp – KLASYCZNY przykład tasków: fib(n) z progiem (cut-off)
// =============================================================================
// fib(n) = fib(n-1) + fib(n-2) – dwa niezależne podproblemy → dwa taski + taskwait.
//
// PROBLEM (z zadania 16.11): fib jest „za drobne” – każde wywołanie to kilka
// instrukcji, a utworzenie zadania kosztuje ~setki ns. Bez progu program jest
// DUŻO WOLNIEJSZY niż sekwencyjny, bo traci czas na zarządzanie zadaniami.
//
// ROZWIĄZANIE – próg (cut-off): gdy n < PROG, liczymy zwykłą rekurencją sekwencyjną.
// Trzy sposoby zapisu progu:
//   (A) ręcznie:       if (n < PROG) return fib_seq(n);  …  task …
//   (B) klauzula if:   #pragma omp task if(n >= PROG)    – poniżej progu zadanie
//                      jest wykonywane od razu przez wątek tworzący (bez kolejki),
//                      ALE nadal powstaje obiekt „zadania” – narzut pozostaje
//   (C) final(...):    #pragma omp task final(n < PROG)  – gdy prawda, ZADANIE I
//                      WSZYSTKIE JEGO POTOMKI są wykonywane inline. Samo final NIE
//                      usuwa narzutu tworzenia zadań (w GCC nadal go widać) – dlatego
//                      łączymy je z omp_in_final() → przejście na kod sekwencyjny.
//   W praktyce (A) jest najprostsze i najszybsze – tak rób na kolokwium.
//
// Zmienne: wyniki x, y muszą być shared (task dostaje kopie firstprivate!), a przed
// użyciem trzeba `taskwait`.
// =============================================================================
#include <cstdio>
#include <initializer_list>
#include <omp.h>

long fib_seq(int n) { return n < 2 ? n : fib_seq(n - 1) + fib_seq(n - 2); }

// zbyt drobnoziarnista wersja (bez progu) – wolna!
long fib_bez_progu(int n) {
    if (n < 2) return n;
    long x, y;
    #pragma omp task shared(x)
    x = fib_bez_progu(n - 1);
    #pragma omp task shared(y)
    y = fib_bez_progu(n - 2);
    #pragma omp taskwait
    return x + y;
}

// (A) próg ręczny
long fib_A(int n, int prog) {
    if (n < prog) return fib_seq(n);
    long x, y;
    #pragma omp task shared(x) firstprivate(n, prog)
    x = fib_A(n - 1, prog);
    #pragma omp task shared(y) firstprivate(n, prog)
    y = fib_A(n - 2, prog);
    #pragma omp taskwait
    return x + y;
}

// (C) final – zadania poniżej progu wykonują się inline
long fib_C(int n, int prog) {
    if (n < 2) return n;
    if (omp_in_final()) return fib_seq(n);       // jesteśmy w zadaniu final → bez dalszych tasków
    long x, y;
    #pragma omp task shared(x) final(n < prog) firstprivate(n, prog)
    x = fib_C(n - 1, prog);
    #pragma omp task shared(y) final(n < prog) firstprivate(n, prog)
    y = fib_C(n - 2, prog);
    #pragma omp taskwait
    return x + y;
}

template <class F>
double uruchom(F f, long& wynik) {
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        wynik = f();
    }
    return omp_get_wtime() - t0;
}

int main() {
    const int n = 40, prog = 25;
    double t0 = omp_get_wtime();
    long ref = fib_seq(n);
    double ts = omp_get_wtime() - t0;
    printf("fib(%d) = %ld, sekwencyjnie: %.3fs\n", n, ref, ts);

    long r;
    double t;
    t = uruchom([&] { return fib_A(n, prog); }, r);
    printf("(A) próg=%d  : %ld  %.3fs  przysp. %.2fx %s\n", prog, r, t, ts / t, r == ref ? "OK" : "BLAD");
    bool ok = r == ref;

    t = uruchom([&] { return fib_C(n, prog); }, r);
    printf("(C) final    : %ld  %.3fs  przysp. %.2fx %s\n", r, t, ts / t, r == ref ? "OK" : "BLAD");
    ok &= r == ref;

    // bez progu – mniejsze n, bo inaczej trwa bardzo długo
    int m = 30;
    t0 = omp_get_wtime(); long refm = fib_seq(m); double tsm = omp_get_wtime() - t0;
    t = uruchom([&] { return fib_bez_progu(m); }, r);
    printf("bez progu n=%d: %.3fs vs sekwencyjnie %.3fs  → %.1fx WOLNIEJ  %s\n",
           m, t, tsm, t / tsm, r == refm ? "OK" : "BLAD");
    ok &= r == refm;

    // wpływ progu
    printf("\nWplyw progu (n=%d):\n", n);
    for (int p : {10, 20, 25, 30, 35}) {
        t = uruchom([&] { return fib_A(n, p); }, r);
        printf("  prog=%2d  %.3fs  %s\n", p, t, r == ref ? "" : "BLAD");
        ok &= r == ref;
    }
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
