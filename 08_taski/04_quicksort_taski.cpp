// =============================================================================
// 04_quicksort_taski.cpp – quicksort z taskami (drugi „dowolny algorytm rekurencyjny”)
// =============================================================================
// quicksort(l,r): partycja wokół pivota → [l,p) ≤ pivot ≤ (p,r) → dwa niezależne podproblemy.
//
// Różnice względem merge sorta:
//   * partycjonowanie jest sekwencyjne i jest pierwszą rzeczą w kroku – zadania
//     tworzymy PO partycji (nie ma taskwait – po rekurencji nic nie trzeba scalać!).
//   * brak taskwait → końcowa bariera `parallel` zakończy wszystkie zadania.
//   * nierówny podział (zły pivot) → nierówne zadania; pivot = mediana z 3.
//   * próg: poniżej PROG elementów rekurencja sekwencyjna (std::sort lub własny qs).
// =============================================================================
#include <cstdio>
#include <vector>
#include <algorithm>
#include <omp.h>
using namespace std;

static const int PROG = 10000;

int partycja(int* a, int l, int r) {          // [l,r) ; zwraca pozycję pivota
    int m = l + (r - l) / 2;
    // mediana z trzech → pivot
    if (a[m] < a[l]) swap(a[m], a[l]);
    if (a[r - 1] < a[l]) swap(a[r - 1], a[l]);
    if (a[r - 1] < a[m]) swap(a[r - 1], a[m]);
    int pivot = a[m];
    swap(a[m], a[r - 1]);
    int i = l;
    for (int j = l; j < r - 1; j++)
        if (a[j] < pivot) swap(a[i++], a[j]);
    swap(a[i], a[r - 1]);
    return i;
}

void qs_seq(int* a, int l, int r) {
    while (r - l > 1) {
        int p = partycja(a, l, r);
        qs_seq(a, l, p);
        l = p + 1;                            // eliminacja rekurencji ogonowej
    }
}

void qs_task(int* a, int l, int r) {
    if (r - l <= PROG) { qs_seq(a, l, r); return; }
    int p = partycja(a, l, r);
    #pragma omp task firstprivate(a, l, p)    // lewa część
    qs_task(a, l, p);
    #pragma omp task firstprivate(a, p, r)    // prawa część (bez p – pivot na miejscu)
    qs_task(a, p + 1, r);
    // brak taskwait – nic nie trzeba scalać; zakończenie zapewni bariera parallel
}

int main() {
    const int n = 10000000;
    vector<int> dane(n);
    unsigned s = 99;
    for (int i = 0; i < n; i++) { s = s * 1664525u + 1013904223u; dane[i] = (int)(s >> 4); }
    vector<int> ref = dane;
    sort(ref.begin(), ref.end());

    vector<int> a = dane;
    double t0 = omp_get_wtime();
    qs_seq(a.data(), 0, n);
    double ts = omp_get_wtime() - t0;
    bool ok = a == ref;
    printf("quicksort sekwencyjny: %.3fs %s\n", ts, a == ref ? "OK" : "BLAD");

    a = dane;
    t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single nowait             // nowait: reszta wątków od razu idzie po zadania
        qs_task(a.data(), 0, n);
    }
    double tp = omp_get_wtime() - t0;
    ok &= a == ref;
    printf("quicksort taski      : %.3fs %s, przyspieszenie %.2fx (T=%d)\n", tp, a == ref ? "OK" : "BLAD",
           ts / tp, omp_get_max_threads());
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
