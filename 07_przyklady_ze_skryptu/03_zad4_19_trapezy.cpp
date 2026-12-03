// =============================================================================
// ZADANIE 4.19 – całka ∫_{0.01}^{1} ( x + sin(1/x) ) dx metodą trapezów, równolegle
// =============================================================================
// Wzór:  T(h) = h · [ ½ f_0 + f_1 + ... + f_{n-1} + ½ f_n ],  h = (b-a)/n,  f_k = f(a + k h)
//
// Równoległa wersja: sumujemy punkty WEWNĘTRZNE f_1..f_{n-1} z reduction(+), końce
// (½f_0 + ½f_n) dodajemy osobno. Alternatywnie – każdy trapez osobno:
//        Σ_{k=0}^{n-1} h·(f_k + f_{k+1})/2   (dwa wywołania f na trapez – drożej).
//
// Wartość: ∫ x dx = (1 - 0.0001)/2 = 0.49995, a całka z sin(1/x) nie ma prostej postaci,
//   więc jako referencję bierzemy wynik z bardzo gęstą siatką (≈ 1.0039319).
// Funkcja mocno oscyluje blisko 0.01 (sin(1/x) przy x=0.01 ma okres ~0.0006)
//   → potrzeba gęstej siatki (n ~ 1e7+). To jest dobry przykład dużej, łatwej
//   do zrównoleglenia pracy.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <initializer_list>
#include <omp.h>

static inline double f(double x) { return x + sin(1.0 / x); }

double trapezy(double a, double b, long n) {
    double h = (b - a) / n;
    double suma = 0.5 * (f(a) + f(b));              // końce z wagą ½
    #pragma omp parallel for reduction(+ : suma) schedule(static)
    for (long k = 1; k < n; k++)
        suma += f(a + k * h);                       // punkty wewnętrzne z wagą 1
    return h * suma;
}

double trapezy_seq(double a, double b, long n) {
    double h = (b - a) / n, suma = 0.5 * (f(a) + f(b));
    for (long k = 1; k < n; k++) suma += f(a + k * h);
    return h * suma;
}

int main() {
    const double a = 0.01, b = 1.0;
    double ref = trapezy_seq(a, b, 200000000L);     // bardzo gęsta siatka – „prawda”
    printf("referencja (n=2e8, sekw.): %.12f\n", ref);

    for (long n : {1000L, 100000L, 10000000L, 100000000L}) {
        double t0 = omp_get_wtime();
        double r = trapezy(a, b, n);
        printf("n=%-10ld  T=%.12f  blad=%.2e  czas=%.3fs\n", n, r, fabs(r - ref), omp_get_wtime() - t0);
    }
    // porównanie czasu sekwencyjnego i równoległego dla tego samego n
    long n = 100000000L;
    double t0 = omp_get_wtime(); double rs = trapezy_seq(a, b, n); double ts = omp_get_wtime() - t0;
    t0 = omp_get_wtime(); double r = trapezy(a, b, n); double tp = omp_get_wtime() - t0;
    printf("n=1e8: sekw %.3fs, rown %.3fs, przyspieszenie %.2fx (T=%d)\n", ts, tp, ts / tp, omp_get_max_threads());

    bool ok = fabs(r - ref) < 1e-6 && fabs(rs - r) < 1e-9;   // rs użyte → kompilator nie wytnie pętli
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
