// =============================================================================
// ZADANIE 4.4  – średnia arytmetyczna (reduction z operatorem +)
// ZADANIE 4.5  – wartość ciągu  -1 - 1/2 - 1/3 - ... - 1/n  (reduction z operatorem -)
// =============================================================================
// 4.4: sredniaArytm(a, n) = (Σ a[i]) / n   → reduction(+:suma)
//
// 4.5: Operator „-” w reduction jest SUBTELNY:
//   * kopie prywatne startują od 0 (element neutralny),
//   * wątek robi  priv -= 1.0/i  (czyli priv = -(suma swoich składników)),
//   * częściowe wyniki są łączone operatorem **+**, a nie „-”!
//     (wg specyfikacji OpenMP łączenie dla '-' to '+', inaczej wynik zależałby
//      od kolejności łączenia) → końcowo s = s_poczatkowe + Σ priv_t.
//   Dzięki temu wynik = - Σ 1/i, czyli dokładnie to, o co chodzi w zadaniu.
//
//   Wartość oczekiwana: -H_n (n-ta liczba harmoniczna), np. H_10 = 2.928968...
//
// UWAGA: sumowanie liczb zmiennoprzecinkowych równolegle zmienia kolejność dodawania
//   → ostatnie cyfry mogą się różnić od wersji sekwencyjnej (łączność nie
//   zachodzi dla double). Porównujemy z tolerancją, nigdy `==`.
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <omp.h>
using namespace std;

double sredniaArytm(double a[], int n) {
    double suma = 0.0;
    #pragma omp parallel for reduction(+ : suma)
    for (int i = 0; i < n; i++)
        suma += a[i];
    return suma / n;
}

double ciag(int n) {
    double s = 0.0;                          // wartość początkowa dochodzi do wyniku!
    #pragma omp parallel for reduction(- : s)
    for (int i = 1; i <= n; i++)
        s -= 1.0 / i;                        // s = -1 - 1/2 - ... - 1/n
    return s;
}

int main() {
    const int n = 1000000;
    vector<double> a(n);
    for (int i = 0; i < n; i++) a[i] = i + 1;        // 1..n, średnia = (n+1)/2

    double sr = sredniaArytm(a.data(), n);
    printf("sredniaArytm = %.6f (oczekiwane %.6f)\n", sr, (n + 1) / 2.0);

    double c = ciag(n);
    double seq = 0;
    for (int i = 1; i <= n; i++) seq -= 1.0 / i;
    printf("ciag(%d)  = %.12f\nsekwencyjnie= %.12f\nroznica     = %.3e\n", n, c, seq, fabs(c - seq));

    printf("ciag(10)  = %.9f (oczekiwane -2.928968254)\n", ciag(10));

    bool ok = fabs(sr - (n + 1) / 2.0) < 1e-6 && fabs(c - seq) < 1e-9 &&
              fabs(ciag(10) + 2.928968254) < 1e-8;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
