// =============================================================================
// 03_maksimum_critical_i_nazwane.cpp – wszystkie warianty szukania MAX/MIN
//                                      (skrypt 4.6.3 – przykład z maksimum)
// =============================================================================
// W skrypcie pokazano „drabinę” rozwiązań – od najgorszego do najlepszego:
//
//  W1  critical wokół CAŁEGO if w pętli       – poprawne, ale działa sekwencyjnie
//  W2  „test-lock-test”: if ... { critical { if ... } }
//                                             – krytyczna tylko gdy jest szansa na update;
//                                               zewnętrzne porównanie jest równoległe
//                                               (wyścig w ZEWNĘTRZNYM odczycie jest
//                                               niegroźny, bo wewnątrz sprawdzamy ponownie)
//  W3  dwie nazwane sekcje (maximum/minimum)  – max i min nie blokują się wzajemnie
//  W4  prywatne max + JEDNO critical na końcu – NAJLEPSZY ręczny wariant (skrypt)
//  W5  reduction(max:m)                       – najkrócej (OpenMP ≥ 3.1)
//
// ZASADA: tyle krytycznych sekcji, ile wątków (T), a nie ile elementów (n).
// =============================================================================
#include <cstdio>
#include <vector>
#include <climits>
#include <cstdlib>
#include <omp.h>
using namespace std;

int W1(const vector<int>& a) {
    int n = a.size(), mx = a[0];
    #pragma omp parallel for
    for (int i = 1; i < n; i++) {
        #pragma omp critical
        if (a[i] > mx) mx = a[i];
    }
    return mx;
}

int W2(const vector<int>& a) {
    int n = a.size(), mx = a[0];
    #pragma omp parallel for
    for (int i = 1; i < n; i++)
        if (a[i] > mx) {                    // szybkie, równoległe odfiltrowanie
            #pragma omp critical
            if (a[i] > mx)                  // ponowne sprawdzenie – mx mógł się zmienić!
                mx = a[i];
        }
    return mx;
}

void W3(const vector<int>& a, int& mx, int& mn) {
    int n = a.size();
    mx = mn = a[0];
    #pragma omp parallel for
    for (int i = 1; i < n; i++) {
        if (a[i] > mx) {
            #pragma omp critical(maximum)   // nazwane – niezależne od (minimum)
            if (a[i] > mx) mx = a[i];
        }
        if (a[i] < mn) {
            #pragma omp critical(minimum)
            if (a[i] < mn) mn = a[i];
        }
    }
}

int W4(const vector<int>& a) {
    int n = a.size(), mx = a[0];
    #pragma omp parallel
    {
        int priv_max = a[0];                // prywatny maksimum (start: dowolny element!)
        #pragma omp for nowait
        for (int i = 0; i < n; i++)
            if (a[i] > priv_max) priv_max = a[i];
        #pragma omp critical                // raz na wątek
        if (priv_max > mx) mx = priv_max;
    }
    // Uwaga na błąd w skrypcie: tam priv_max jest na liście private (niezainicjowane
    // przez private) a linia `priv_max=a[0]` leży PRZED regionem – prywatna kopia
    // zawiera śmieci. Poprawnie: inicjalizacja WEWNĄTRZ regionu, jak wyżej.
    return mx;
}

int W5(const vector<int>& a) {
    int n = a.size(), mx = INT_MIN;
    #pragma omp parallel for reduction(max : mx)
    for (int i = 0; i < n; i++)
        mx = a[i] > mx ? a[i] : mx;         // lub mx = std::max(mx, a[i])
    return mx;
}

int main() {
    const int n = 20000000;
    vector<int> a(n);
    unsigned s = 1;
    for (int i = 0; i < n; i++) { s = s * 1664525u + 1013904223u; a[i] = (int)(s >> 8) % 1000000; }
    a[n / 3] = 1000001;                     // wiadomy max
    a[n / 2] = -5;                          // wiadomy min

    bool ok = true;
    auto t = [&](const char* nm, int r, int exp) {
        printf("%-44s = %d %s\n", nm, r, r == exp ? "OK" : "BLAD");
        ok &= (r == exp);
    };
    double t0 = omp_get_wtime();
    t("W2 test-lock-test", W2(a), 1000001);
    printf("   czas W2: %.3fs\n", omp_get_wtime() - t0);
    t0 = omp_get_wtime();
    t("W4 prywatne max + critical", W4(a), 1000001);
    printf("   czas W4: %.3fs\n", omp_get_wtime() - t0);
    t("W5 reduction(max)", W5(a), 1000001);
    int mx, mn;
    W3(a, mx, mn);
    t("W3 critical(maximum) max", mx, 1000001);
    t("W3 critical(minimum) min", mn, -5);

    vector<int> mala(a.begin(), a.begin() + 300000);
    mala[100] = 2000000;
    t0 = omp_get_wtime();
    t("W1 critical w petli (300000 elem.)", W1(mala), 2000000);
    printf("   czas W1: %.3fs  (uwaga: wolniejsze niz sekwencyjnie!)\n", omp_get_wtime() - t0);

    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
