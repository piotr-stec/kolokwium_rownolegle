// =============================================================================
// Skrypt 4.8.3 – Równanie przewodnictwa cieplnego 1-D (Listing 4.5) i 2-D (Listing 4.6)
// =============================================================================
// 1-D:  u_t = u_xx, schemat jawny:
//        u^{m+1}_j = u^m_j + μ (u^m_{j+1} - 2u^m_j + u^m_{j-1}),  μ = Δt/Δx²
//        stabilność: Δt ≤ ½ Δx²  (czyli μ ≤ 1/2; w skrypcie 0.4)
// 2-D:  u^{m+1}_{ij} = u^m_{ij} + μ (u_{i,j+1}+u_{i,j-1}+u_{i+1,j}+u_{i-1,j} - 4u_{ij}),
//        stabilność: Δt ≤ h²/4  (μ ≤ 1/4 !!! – skrypt bierze 0.4 → NIESTABILNE; tu 0.2)
//
// ZASADA ZRÓWNOLEGLENIA: jeden region `parallel` na całe obliczenie, w środku
// pętla po czasie m (wykonywana przez KAŻDY wątek – bo m jest prywatne!), a w niej
// dwie pętle `omp for`:
//   1) liczenie u_new z u_old   (bariera na końcu – kolejna pętla potrzebuje u_new)
//   2) kopiowanie u_old = u_new (bariera – następny krok czasowy czyta sąsiadów)
// Bariery są KONIECZNE – każdy punkt zależy od sąsiednich punktów, liczonych przez
// inne wątki w poprzedniej fazie. (nowait tu byłby błędem!)
//
// Ulepszenie: zamiast kopiować u_new→u_old, zamieniamy wskaźniki (ping-pong), co
// usuwa jedną pętlę i jedną barierę – pokazane w wersji 1-D „swap”.
//
// Obserwacja ze skryptu: na 8 rdzeniach 0.29 s, na 4 – 0.44 s, na 1 – 1.63 s.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <utility>
#include <omp.h>
using namespace std;

// ----------------------------- 1-D wersja ze skryptu -----------------------------
double ciepla1D(int n, int max_m, vector<double>& u_old, vector<double>& u_new) {
    double alpha = 0.0, beta = 10.0;
    double dx = 1.0 / (n + 1), dt = 0.4 * dx * dx, mu = dt / (dx * dx);     // μ = 0.4
    u_old.assign(n + 2, 0); u_new.assign(n + 2, 0);
    u_old[0] = u_new[0] = alpha;
    u_old[n + 1] = u_new[n + 1] = beta;

    double t0 = omp_get_wtime();
    #pragma omp parallel default(shared)
    {
        #pragma omp for schedule(static)
        for (int j = 1; j <= n; j++) u_old[j] = 20.0;             // warunek początkowy

        for (int m = 0; m < max_m; m++) {          // m deklarowane w pętli → prywatne
            #pragma omp for schedule(static)
            for (int j = 1; j <= n; j++)
                u_new[j] = u_old[j] + mu * (u_old[j + 1] - 2 * u_old[j] + u_old[j - 1]);
            #pragma omp for schedule(static)
            for (int j = 1; j <= n; j++) u_old[j] = u_new[j];
        }
    }
    return omp_get_wtime() - t0;
}

// ---------------- 1-D z wymianą wskaźników (jedna bariera na krok) ----------------
double ciepla1D_swap(int n, int max_m, vector<double>& wynik) {
    double alpha = 0.0, beta = 10.0;
    double dx = 1.0 / (n + 1), dt = 0.4 * dx * dx, mu = dt / (dx * dx);
    vector<double> A(n + 2, 20.0), B(n + 2, 20.0);
    A[0] = B[0] = alpha; A[n + 1] = B[n + 1] = beta;
    double *uo = A.data(), *un = B.data();         // współdzielone wskaźniki

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        for (int m = 0; m < max_m; m++) {
            #pragma omp for schedule(static)       // bariera na końcu
            for (int j = 1; j <= n; j++)
                un[j] = uo[j] + mu * (uo[j + 1] - 2 * uo[j] + uo[j - 1]);
            #pragma omp single                     // jeden wątek zamienia; bariera na końcu
            swap(uo, un);
        }
    }
    wynik.assign(uo, uo + n + 2);
    return omp_get_wtime() - t0;
}

// ----------------------------------- 2-D -----------------------------------
double ciepla2D(int n, int max_m, vector<vector<double>>& u) {
    double h = 1.0 / (n + 1);
    double mu = 0.2;                               // dt/h² ≤ 1/4
    vector<vector<double>> uo(n + 2, vector<double>(n + 2, 0.0)), un = uo;
    for (int i = 0; i <= n + 1; i++) uo[i][n + 1] = un[i][n + 1] = 10.0;   // brzeg y=1: 10
    (void)h;

    double t0 = omp_get_wtime();
    #pragma omp parallel default(shared)
    {
        for (int m = 0; m < max_m; m++) {
            #pragma omp for schedule(static)
            for (int i = 1; i <= n; i++)
                for (int j = 1; j <= n; j++)       // j zadeklarowane w pętli → prywatne
                    un[i][j] = uo[i][j] + mu * (uo[i][j + 1] + uo[i][j - 1] + uo[i + 1][j] +
                                                uo[i - 1][j] - 4 * uo[i][j]);
            #pragma omp for schedule(static)
            for (int i = 1; i <= n; i++)
                for (int j = 1; j <= n; j++) uo[i][j] = un[i][j];
        }
    }
    u = uo;
    return omp_get_wtime() - t0;
}

int main() {
    bool ok = true;

    // ---- 1-D ----
    const int n = 200000, max_m = 3000;
    const int T = omp_get_max_threads();           // respektuj OMP_NUM_THREADS
    vector<double> uo, un, w2;
    omp_set_num_threads(1);
    double t1 = ciepla1D(n, max_m, uo, un);
    vector<double> ref = uo;
    omp_set_num_threads(T);
    double tT = ciepla1D(n, max_m, uo, un);
    double tS = ciepla1D_swap(n, max_m, w2);
    double roznica = 0, roznica2 = 0;
    for (int j = 1; j <= n; j++) { roznica = fmax(roznica, fabs(uo[j] - ref[j])); }
    // wersja swap ma inny warunek początkowy na brzegach – porównujemy tylko wnętrze:
    for (int j = 1; j <= n; j++) roznica2 = fmax(roznica2, fabs(w2[j] - ref[j]));
    printf("1-D: T=1: %.3fs | T=%d: %.3fs (przysp. %.2fx) | swap: %.3fs\n",
           t1, T, tT, t1 / tT, tS);
    printf("     max|u_rown - u_sekw| = %.2e, swap = %.2e\n", roznica, roznica2);
    ok &= roznica < 1e-12 && roznica2 < 1e-12;

    // ---- 2-D ----
    vector<vector<double>> u1, uT;
    omp_set_num_threads(1);
    double s1 = ciepla2D(800, 400, u1);
    omp_set_num_threads(T);
    double sT = ciepla2D(800, 400, uT);
    double r2 = 0;
    for (int i = 0; i < 802; i++) for (int j = 0; j < 802; j++) r2 = fmax(r2, fabs(u1[i][j] - uT[i][j]));
    printf("2-D: T=1: %.3fs | T=%d: %.3fs (przysp. %.2fx), roznica=%.2e\n",
           s1, T, sT, s1 / sT, r2);
    ok &= r2 < 1e-12;

    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
