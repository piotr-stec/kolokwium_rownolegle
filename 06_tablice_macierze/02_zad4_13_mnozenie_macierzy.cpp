// =============================================================================
// ZADANIE 4.13 – void mnozMacierze(double A[], double B[], double C[],
//                                  int lwierszyA, int lkolumnA, int lkolumnB)
//                równoległe mnożenie macierzy (C = A·B), test + pomiary czasu dla
//                różnej liczby wątków.
// =============================================================================
// Macierze trzymamy w jednowymiarowych tablicach wierszami (row-major):
//     A[i*lkolumnA + l],  B[l*lkolumnB + j],  C[i*lkolumnB + j].
//
// Zrównoleglenie (skrypt Listing 4.3): zewnętrzna pętla po wierszach i.
//   * każdy wiersz C[i][*] liczy dokładnie jeden wątek → brak wyścigów,
//   * j, l prywatne (zadeklarowane w pętli),
//   * schedule(static) – koszt każdego wiersza jednakowy.
//
// WAŻNE – kolejność pętli i,l,j (zamiast i,j,l) jest ~kilka razy szybsza, bo
//   wewnętrzna pętla idzie po B i C wierszami (kolejne adresy w pamięci = cache!).
//   Oba warianty poniżej – porównaj czasy.
//
// collapse(2) na (i,j) przydaje się, gdy lwierszyA jest małe względem liczby wątków.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <omp.h>
using namespace std;

// wariant ze skryptu: i, j, l
void mnozMacierze_ijl(double A[], double B[], double C[], int lwA, int lkA, int lkB) {
    #pragma omp parallel for schedule(static) shared(A, B, C)
    for (int i = 0; i < lwA; i++)
        for (int j = 0; j < lkB; j++) {
            double s = 0;                        // lokalny akumulator – szybciej
            for (int l = 0; l < lkA; l++)
                s += A[(size_t)i * lkA + l] * B[(size_t)l * lkB + j];
            C[(size_t)i * lkB + j] = s;
        }
}

// wariant przyjazny cache: i, l, j (C musi być wyzerowane)
void mnozMacierze(double A[], double B[], double C[], int lwA, int lkA, int lkB) {
    #pragma omp parallel for schedule(static) shared(A, B, C)
    for (int i = 0; i < lwA; i++) {
        double* Ci = C + (size_t)i * lkB;
        for (int j = 0; j < lkB; j++) Ci[j] = 0;
        for (int l = 0; l < lkA; l++) {
            double a = A[(size_t)i * lkA + l];
            const double* Bl = B + (size_t)l * lkB;
            for (int j = 0; j < lkB; j++)
                Ci[j] += a * Bl[j];              // kolejne adresy → dobry dostęp do cache
        }
    }
}

// wariant collapse(2) – dla małego lwA
void mnozMacierze_collapse(double A[], double B[], double C[], int lwA, int lkA, int lkB) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < lwA; i++)
        for (int j = 0; j < lkB; j++) {
            double s = 0;
            for (int l = 0; l < lkA; l++)
                s += A[(size_t)i * lkA + l] * B[(size_t)l * lkB + j];
            C[(size_t)i * lkB + j] = s;
        }
}

int main() {
    const int n = 700;
    vector<double> A((size_t)n * n), B((size_t)n * n), C((size_t)n * n), R((size_t)n * n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            A[(size_t)i * n + j] = (i + j) % 7 + 1;
            B[(size_t)i * n + j] = (i * 2 + j) % 5 - 2;
        }

    // wynik referencyjny: sekwencyjnie
    omp_set_num_threads(1);
    double t0 = omp_get_wtime();
    mnozMacierze_ijl(A.data(), B.data(), R.data(), n, n, n);
    double tseq = omp_get_wtime() - t0;
    printf("sekwencyjnie (i,j,l), T=1 : %.3fs\n\n", tseq);

    printf("%-8s %-12s %-12s %-14s %s\n", "watki", "ijl [s]", "ilj [s]", "collapse [s]", "przysp.(ilj)");
    bool ok = true;
    double t_ilj1 = 0;
    for (int T : {1, 2, 4, 8}) {
        omp_set_num_threads(T);
        t0 = omp_get_wtime(); mnozMacierze_ijl(A.data(), B.data(), C.data(), n, n, n); double t1 = omp_get_wtime() - t0;
        for (size_t k = 0; k < C.size(); k++) ok &= fabs(C[k] - R[k]) < 1e-9;
        t0 = omp_get_wtime(); mnozMacierze(A.data(), B.data(), C.data(), n, n, n);     double t2 = omp_get_wtime() - t0;
        for (size_t k = 0; k < C.size(); k++) ok &= fabs(C[k] - R[k]) < 1e-9;
        t0 = omp_get_wtime(); mnozMacierze_collapse(A.data(), B.data(), C.data(), n, n, n); double t3 = omp_get_wtime() - t0;
        for (size_t k = 0; k < C.size(); k++) ok &= fabs(C[k] - R[k]) < 1e-9;
        if (T == 1) t_ilj1 = t2;
        printf("%-8d %-12.4f %-12.4f %-14.4f %.2fx\n", T, t1, t2, t3, t_ilj1 / t2);
    }
    printf("%s\n", ok ? "OK (wszystkie warianty zgodne z sekwencyjnym)" : "BLAD");
    return ok ? 0 : 1;
}
