// =============================================================================
// ZADANIE 4.8 / 26.10 – liczba π metodą Monte Carlo (wersja równoległa)
// =============================================================================
// Losujemy punkty (x,y) z kwadratu [0,1]². Ćwiartka koła o promieniu 1 ma pole π/4,
// kwadrat 1  =>  P(x²+y² ≤ 1) = π/4  =>  π ≈ 4 · (trafienia / wszystkie).
//
// PUŁAPKI (to jest sedno zadania):
//  1. rand() ma WSPÓLNY stan => wyścig + wąskie gardło (blokada wewnątrz libc),
//     program potrafi być WOLNIEJSZY niż sekwencyjny. Każdy wątek musi mieć
//     WŁASNY generator: rand_r(&seed) albo std::mt19937 (tu) z prywatnym ziarnem.
//  2. Ziarno musi być RÓŻNE dla wątków (np. baza + numer wątku), inaczej wszystkie
//     wątki losują te same punkty i wynik nie jest lepszy niż z jednego wątku.
//  3. Licznik trafień → reduction(+:trafienia) (zmienna lokalna wątku, brak wyścigu).
//  4. Typ licznika: long long (dla n ~ 1e10 int by się przepełnił).
//  5. Prywatny generator tworzymy W regionie równoległym (przed pętlą `omp for`),
//     a NIE w ciele pętli (tworzenie mt19937 jest drogie).
//
// Struktura: parallel { private generator;  omp for reduction(+) } – dlatego
// reduction dajemy już na `parallel` (kopie żyją w całym regionie) albo na `for`.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <random>
#include <omp.h>

double pi_monte_carlo(long long n, unsigned base_seed = 2024) {
    long long trafienia = 0;

    #pragma omp parallel reduction(+ : trafienia)
    {
        // prywatny generator – inne ziarno w każdym wątku
        std::mt19937_64 gen(base_seed + 7919ULL * omp_get_thread_num());
        std::uniform_real_distribution<double> U(0.0, 1.0);

        #pragma omp for schedule(static)
        for (long long i = 0; i < n; i++) {
            double x = U(gen);
            double y = U(gen);
            if (x * x + y * y <= 1.0) trafienia++;
        }
    }
    return 4.0 * (double)trafienia / (double)n;
}

// Wersja „zła” dla porównania w czasie – rand() współdzielone (NIE używać):
#include <cstdlib>
double pi_zle_rand(long long n) {
    long long trafienia = 0;
    #pragma omp parallel for reduction(+ : trafienia)
    for (long long i = 0; i < n; i++) {
        double x = (double)rand() / RAND_MAX;      // wspólny stan → wyścig, blokada
        double y = (double)rand() / RAND_MAX;
        if (x * x + y * y <= 1.0) trafienia++;
    }
    return 4.0 * (double)trafienia / (double)n;
}

int main() {
    const long long n = 40000000LL;                 // 4e7 – szybko, błąd ~ 5e-4

    double t0 = omp_get_wtime();
    double pi = pi_monte_carlo(n);
    double t1 = omp_get_wtime() - t0;
    printf("MC prywatne generatory: pi = %.6f  blad = %.2e  czas = %.3fs\n", pi, fabs(pi - M_PI), t1);

    omp_set_num_threads(1);
    t0 = omp_get_wtime();
    double pi1 = pi_monte_carlo(n);
    double t2 = omp_get_wtime() - t0;
    omp_set_num_threads(omp_get_num_procs());
    printf("MC (1 watek)          : pi = %.6f  czas = %.3fs  -> przyspieszenie %.2fx\n", pi1, t2, t2 / t1);

    t0 = omp_get_wtime();
    double pib = pi_zle_rand(n / 10);
    printf("rand() wspolne (n/10) : pi = %.6f  czas = %.3fs  <- NIE uzywac: wspolny stan rand() = wyscig, nieprzenosne\n",
           pib, omp_get_wtime() - t0);

    bool ok = fabs(pi - M_PI) < 5e-3;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
