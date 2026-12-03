// =============================================================================
// Skrypt 4.8.2 – Równoległa metoda Jacobiego (Listing 4.4), POPRAWIONA
// =============================================================================
// Układ Ax = b, A diagonalnie dominująca. Iteracja Jacobiego:
//       x_new[i] = ( b[i] - Σ_{j≠i} a[i][j]·x_old[j] ) / a[i][i]
// Kryterium stopu (4.5): max_i |r_i| < eps,  r = b - A·x.
//
// STRUKTURA RÓWNOLEGŁA (jeden region parallel, pętla while WEWNĄTRZ – wątki żyją
// przez wszystkie iteracje, zamiast tworzyć je od nowa co iterację):
//
//   parallel {
//     while (res >= eps) {
//        omp for : liczy x_new (czyta x_old)          ← bariera (OK!)
//        single  : res = 0                            ← bariera
//        omp for : x_old = x_new, liczy r, rmax       ← nowait
//        critical: res = max(res, rmax)               ← wszyscy zaktualizowali res
//        barrier : res kompletne zanim sprawdzimy warunek while
//     }
//   }
//
// BŁĘDY W LISTINGU 4.4 ZE SKRYPTU (do wyłapania na kolokwium!):
//   1. `for (j=0; i<i; j++)` i `for (j=i+1; i<n; j++)` – literówki: warunki powinny
//      dotyczyć j (j<i oraz j<n), a w ciele jest x_new[j] zamiast sumy do x_new[i].
//   2. Druga pętla (listing: linie 24-32) w JEDNYM obrocie robi x_old[i]=x_new[i] oraz
//      liczy r[i] z CAŁEGO wektora x_old[j] (też cudzych indeksów, które inny wątek
//      może jeszcze nie zdążył przepisać) → WYŚCIG. Dlatego tu rozdzielone na dwie pętle
//      (kopiowanie, bariera, dopiero potem residuum).
//   3. abs() na double → fabs() (abs z <cstdlib> obcina do int!).
//   4. Warunek `while (res >= eps)` czytają wszystkie wątki: wynik `res` musi być
//      kompletny (bariera po critical), a `res = 0` w single (kolejna iteracja)
//      nie może wyprzedzić wątku, który jeszcze sprawdza warunek poprzedniej iteracji –
//      pilnuje tego bariera na końcu pierwszej pętli omp for + bariera po critical.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <omp.h>
using namespace std;

int main() {
    const int n = 1500;
    vector<vector<double>> a(n, vector<double>(n));
    vector<double> b(n), x_old(n, 0.0), x_new(n, 0.0), xs(n);

    // macierz diagonalnie dominująca; rozwiązanie wzorcowe xs[i] = 1
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int j = 0; j < n; j++) {
            a[i][j] = (i == j) ? 0 : 1.0 / (1 + abs(i - j));
            s += a[i][j];
        }
        a[i][i] = 2.0 * s + 1.0;             // |a_ii| > Σ|a_ij|
        xs[i] = 1.0;
    }
    for (int i = 0; i < n; i++) {
        b[i] = 0;
        for (int j = 0; j < n; j++) b[i] += a[i][j] * xs[j];
    }

    double res = 1.0e20, eps = 1.0e-10;
    int iteracje = 0;
    double t0 = omp_get_wtime();

    #pragma omp parallel default(none) shared(a, b, x_old, x_new, res, eps, iteracje, n)
    {
        while (res >= eps) {
            // --- (1) nowe przybliżenie z poprzedniego ---
            #pragma omp for schedule(static)           // bariera na końcu – potrzebna!
            for (int i = 0; i < n; i++) {
                double s = b[i];
                for (int j = 0; j < n; j++)
                    if (j != i) s -= a[i][j] * x_old[j];
                x_new[i] = s / a[i][i];
            }

            // --- (2) zerujemy res (jeden wątek); bariera na końcu single ---
            #pragma omp single
            {
                res = 0;
                iteracje++;
            }

            // --- (3) kopiowanie + residuum ---
            #pragma omp for schedule(static)           // bariera: x_old kompletny
            for (int i = 0; i < n; i++) x_old[i] = x_new[i];

            double rmax = 0;                           // lokalny max residuum wątku
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < n; i++) {
                double r = b[i];
                for (int j = 0; j < n; j++) r -= a[i][j] * x_old[j];
                if (fabs(r) > rmax) rmax = fabs(r);
            }

            // --- (4) łączymy lokalne maksima we wspólne res ---
            #pragma omp critical
            { if (res < rmax) res = rmax; }

            #pragma omp barrier      // res kompletne, zanim ktokolwiek sprawdzi while
        }
    }
    double dt = omp_get_wtime() - t0;

    double blad = 0;
    for (int i = 0; i < n; i++) blad = fmax(blad, fabs(x_old[i] - 1.0));
    printf("Jacobi: %d iteracji, residuum=%.2e, max|x-1|=%.2e, czas=%.3fs (T=%d)\n",
           iteracje, res, blad, dt, omp_get_max_threads());
    bool ok = blad < 1e-8;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
