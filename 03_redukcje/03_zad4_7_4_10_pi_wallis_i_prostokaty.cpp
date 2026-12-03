// =============================================================================
// ZADANIE 4.7  – liczba π ze wzoru Wallisa:  π = 2 · Π_{n=1}^{∞} (2n)(2n) / ((2n-1)(2n+1))
// ZADANIE 4.10 – całka ∫_0^1 4/(1+x²) dx  (= π)  metodą prostokątów
// =============================================================================
// 4.7: iloczyn → reduction(*:iloczyn). Kopie prywatne startują od 1 (neutralny
//      element mnożenia), na końcu są mnożone.  Nieskończony iloczyn obcinamy do N
//      czynników. Zbieżność wolna (błąd ~ π/(4N)).
//
// 4.10: metoda prostokątów (punkt środkowy): h = 1/n,  Σ f((i+0.5)h) · h.
//       To klasyczny przykład reduction(+). Zbieżność O(h²) dla środka.
//       WAŻNE: zmienna x musi być PRYWATNA (zadeklarowana w pętli!), inaczej
//       wyścig danych – najczęstszy błąd na kolokwium.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <initializer_list>
#include <omp.h>

double piWallis(long N) {
    double iloczyn = 1.0;
    #pragma omp parallel for reduction(* : iloczyn)
    for (long n = 1; n <= N; n++) {
        double dn = (double)n;
        iloczyn *= (2 * dn) * (2 * dn) / ((2 * dn - 1) * (2 * dn + 1));
    }
    return 2.0 * iloczyn;
}

double calka_prostokaty(long n) {
    double h = 1.0 / n;
    double suma = 0.0;
    #pragma omp parallel for reduction(+ : suma)
    for (long i = 0; i < n; i++) {
        double x = (i + 0.5) * h;            // deklaracja WEWNĄTRZ pętli => prywatne
        suma += 4.0 / (1.0 + x * x);
    }
    return suma * h;
}

int main() {
    double w = piWallis(100000000L);
    double c = calka_prostokaty(100000000L);
    printf("pi (Wallis, 1e8 czynnikow) = %.10f  blad = %.2e\n", w, fabs(w - M_PI));
    printf("pi (calka prostokatow, 1e8) = %.12f  blad = %.2e\n", c, fabs(c - M_PI));

    // pomiar czasu: 1 wątek vs wszystkie
    for (int T : {1, omp_get_max_threads()}) {
        omp_set_num_threads(T);
        double t0 = omp_get_wtime();
        double r = calka_prostokaty(200000000L);
        printf("  T=%2d  czas=%.3fs  wynik=%.12f\n", T, omp_get_wtime() - t0, r);
    }
    bool ok = fabs(w - M_PI) < 1e-7 && fabs(c - M_PI) < 1e-10;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
