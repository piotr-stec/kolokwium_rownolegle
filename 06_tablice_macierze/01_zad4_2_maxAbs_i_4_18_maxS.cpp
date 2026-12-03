// =============================================================================
// ZADANIE 4.2  – maksimum z wartości bezwzględnych elementów tablicy:  int maxAbs(int a[], int n)
// ZADANIE 4.18 – max_{0≤i<m} Σ_{j=0}^{n-1} |A_ij|  (maksymalna suma bezwzględna wiersza):
//                int maxS(int *A[], int m, int n)
// =============================================================================
// 4.2 – trzy rozwiązania:
//   (a) prywatne max + nowait + JEDNO critical na wątek   (wersja ze skryptu / z zajęć)
//   (b) reduction(max : m)                                (najkrócej, OpenMP ≥ 3.1)
//   (c) tablica maksimów częściowych                      (bez critical)
//
// Dlaczego priv_max = 0 jest poprawnym startem? Bo |x| ≥ 0 – zero jest „elementem
// neutralnym” dla max z wartości bezwzględnych. Dla zwykłego maksimum startujemy
// od INT_MIN lub od a[0].
//
// 4.18 – ZRÓWNOLEGLAMY PĘTLĘ PO WIERSZACH. Każdy wiersz sumujemy sekwencyjnie we
//   WŁASNEJ zmiennej `s` (prywatna – zadeklarowana w pętli), a potem max po wierszach
//   robi reduction(max). Zrównoleglenie wewnętrznej pętli byłoby gorsze (za mało pracy
//   na region równoległy, narzut tworzenia zespołu m razy).
//
// Dla nierównych wierszy lub małego m można dodać schedule(dynamic) lub collapse.
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <climits>
#include <omp.h>
using namespace std;

// --- (a) jak na zajęciach ---
int maxAbs_a(int a[], int n) {
    int m = 0;
    #pragma omp parallel
    {
        int priv_max = 0;
        #pragma omp for nowait
        for (int i = 0; i < n; i++) {
            int v = abs(a[i]);
            if (v > priv_max) priv_max = v;
        }
        #pragma omp critical
        {
            if (priv_max > m) m = priv_max;
        }
    }
    return m;
}

// --- (b) reduction(max) ---
int maxAbs_b(int a[], int n) {
    int m = 0;
    #pragma omp parallel for reduction(max : m)
    for (int i = 0; i < n; i++) {
        int v = abs(a[i]);
        if (v > m) m = v;
    }
    return m;
}

// --- (c) tablica częściowych, bez critical ---
int maxAbs_c(int a[], int n) {
    int T = omp_get_max_threads();
    vector<int> cz(T, 0);
    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        int lok = 0;
        #pragma omp for nowait
        for (int i = 0; i < n; i++) {
            int v = abs(a[i]);
            if (v > lok) lok = v;
        }
        cz[t] = lok;
    }
    int m = 0;
    for (int x : cz) if (x > m) m = x;
    return m;
}

// --- 4.18 ---
int maxS(int* A[], int m, int n) {
    int wynik = 0;                                   // sumy |.| są ≥ 0
    #pragma omp parallel for reduction(max : wynik) schedule(static)
    for (int i = 0; i < m; i++) {
        int s = 0;                                   // prywatna suma wiersza
        for (int j = 0; j < n; j++) s += abs(A[i][j]);
        if (s > wynik) wynik = s;
    }
    return wynik;
}

int main() {
    const int n = 10000000;
    vector<int> a(n);
    unsigned s = 7;
    for (int i = 0; i < n; i++) { s = s * 1664525u + 1013904223u; a[i] = (int)(s >> 12) % 100000 - 50000; }
    a[n / 4] = -123456;                              // |.| największy
    a[n / 2] = 123455;

    int r1 = maxAbs_a(a.data(), n), r2 = maxAbs_b(a.data(), n), r3 = maxAbs_c(a.data(), n);
    printf("maxAbs (a)=%d (b)=%d (c)=%d (oczekiwane 123456)\n", r1, r2, r3);

    // 4.18: macierz m × n
    const int m = 500, nn = 1000;
    vector<int*> A(m);
    for (int i = 0; i < m; i++) {
        A[i] = new int[nn];
        for (int j = 0; j < nn; j++) A[i][j] = (j % 2 ? -1 : 1);   // suma |.| wiersza = nn
    }
    A[123][5] = -1000;                               // ten wiersz ma sumę nn - 1 + 1000
    int r4 = maxS(A.data(), m, nn);
    printf("maxS = %d (oczekiwane %d)\n", r4, nn - 1 + 1000);
    for (int* p : A) delete[] p;

    bool ok = r1 == 123456 && r2 == 123456 && r3 == 123456 && r4 == nn - 1 + 1000;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
