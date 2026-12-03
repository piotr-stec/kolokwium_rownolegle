// =============================================================================
// ZADANIE 4.11 – iloczyn skalarny  double iloczynSkal(double x[], double y[], int n)
// ZADANIE 4.12 – długość wektora    double dlugoscWektora(double x[], int n)
// =============================================================================
// 4.11: dot = Σ x[i]*y[i]  → parallel for + reduction(+:dot)   (DOT ze skryptu 4.5.1)
// 4.12: ||x|| = sqrt(Σ x[i]²) = sqrt(iloczynSkal(x,x,n))  – sqrt NA KOŃCU, sekwencyjnie!
//       (sqrt wewnątrz pętli i dodawanie pierwiastków byłoby BŁĘDNE matematycznie.)
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <omp.h>
using namespace std;

double iloczynSkal(double x[], double y[], int n) {
    double dot = 0.0;
    #pragma omp parallel for reduction(+ : dot) shared(x, y, n)
    for (int i = 0; i < n; i++)
        dot += x[i] * y[i];
    return dot;
}

double dlugoscWektora(double x[], int n) {
    return sqrt(iloczynSkal(x, x, n));
}

int main() {
    const int n = 10000000;
    vector<double> x(n), y(n);
    for (int i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }

    double d = iloczynSkal(x.data(), y.data(), n);
    double l = dlugoscWektora(x.data(), n);
    printf("x.y = %.1f   (oczekiwane %.1f)\n", d, 2.0 * n);
    printf("|x| = %.6f (oczekiwane %.6f)\n", l, sqrt((double)n));

    // wektor 3-4-5
    double v[2] = {3, 4};
    printf("|(3,4)| = %.3f (oczekiwane 5)\n", dlugoscWektora(v, 2));

    bool ok = d == 2.0 * n && fabs(l - sqrt((double)n)) < 1e-9 && fabs(dlugoscWektora(v, 2) - 5) < 1e-12;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
