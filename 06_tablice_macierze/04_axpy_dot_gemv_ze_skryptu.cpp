// =============================================================================
// Przykłady ze skryptu 4.5.1 – `parallel for`:  AXPY,  DOT,  GEMV
// =============================================================================
//  AXPY :  y ← y + α·x       – pętla bez zależności, shared(x,y), brak redukcji
//  DOT  :  dot ← yᵀx         – reduction(+:dot)
//  GEMV :  y ← y + A·x       – zrównoleglamy pętlę PO WIERSZACH, j prywatne
//
// BŁĄD DRUKARSKI W SKRYPCIE (GEMV):
//     for (j=0; i<n; j++)   ← powinno być   j<n   (warunek na i zamiast j)
//
// Zmienna j musi być PRYWATNA (private(j) lub deklaracja w pętli) – zmienna pętli
// zewnętrznej omp for jest prywatna automatycznie, wewnętrznej NIE (gdy zadeklarowana
// poza pętlą)! To klasyczny błąd na kolokwium (wyścig o j).
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <omp.h>
using namespace std;

int main() {
    const int n = 3000, m = 2000;
    vector<float> x(n, 1.0f), y(m, 0.0f);
    vector<float> a((size_t)m * n);
    float alpha = 2.0f;

    // ---------- AXPY ----------
    vector<float> xx(m, 1.0f), yy(m, 3.0f);
    #pragma omp parallel for shared(m, xx, yy, alpha)
    for (int i = 0; i < m; i++)
        yy[i] += alpha * xx[i];                 // 3 + 2*1 = 5
    printf("AXPY: yy[0]=%.1f yy[m-1]=%.1f (oczekiwane 5)\n", yy[0], yy[m - 1]);

    // ---------- DOT ----------
    float dot = 0;
    #pragma omp parallel for shared(xx, yy) reduction(+ : dot)
    for (int i = 0; i < m; i++)
        dot += yy[i] * xx[i];
    printf("DOT : %.1f (oczekiwane %.1f)\n", dot, 5.0f * m);

    // ---------- GEMV:  y ← y + A·x ----------
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) a[(size_t)i * n + j] = 1.0f;
    int j;                                        // zmienna wewnętrznej pętli – poza pętlą!
    #pragma omp parallel for shared(m, n, x, y, a) private(j)
    for (int i = 0; i < m; i++)
        for (j = 0; j < n; j++)                   // (w skrypcie literówka: i<n)
            y[i] += a[(size_t)i * n + j] * x[j];
    printf("GEMV: y[0]=%.1f y[m-1]=%.1f (oczekiwane %d)\n", y[0], y[m - 1], n);

    bool ok = yy[0] == 5 && fabs(dot - 5.0f * m) < 1 && y[0] == n && y[m - 1] == n;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
