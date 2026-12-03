// =============================================================================
// ZADANIE 16.11 – algorytm rekurencyjny (sortowanie) zrównoleglony TASKAMI OpenMP
//   „cel jest taki, żeby po zrównolegleniu program działał szybko. Prawdopodobnie
//    będzie potrzebne ograniczenie liczby tworzonych zadań (zbyt dużo tasków →
//    program więcej czasu traci na zarządzaniu zadaniami niż zyskuje na równoległości).”
// =============================================================================
// Sortowanie przez scalanie (merge sort):
//     sort(l,r): jeśli r-l < 2 → koniec;  m = środek;  sort(l,m);  sort(m,r);  scal(l,m,r)
//
// Dwa wywołania rekurencyjne są NIEZALEŻNE (różne zakresy tablicy) → każde jako task.
// `taskwait` – bo scal(l,m,r) potrzebuje obu posortowanych połówek.
//
// CO TRZEBA ZROBIĆ, ŻEBY BYŁO SZYBKO (to jest sedno zadania):
//   1. PRÓG ZADAŃ (cut-off): poniżej PROG elementów sortujemy sekwencyjnie – bez tasków.
//      Zbyt mały próg → miliony maleńkich zadań (narzut); zbyt duży → za mało
//      równoległości. Reguła praktyczna: PROG ≈ n / (kilkanaście × liczba wątków),
//      a dla merge sorta typowo 1e4–1e5.
//   2. Bufor pomocniczy ALOKUJEMY RAZ (nie `vector` w każdym scalaniu jak w wersji
//      z zajęć – to jest dominujący koszt!). Scalanie a → tmp → a.
//   3. Dla małych podtablic (≤ ~32) wstawianie (insertion sort) szybsze od rekurencji.
//   4. `#pragma omp parallel` + `#pragma omp single` – zespół wątków tworzymy RAZ,
//      na zewnątrz rekurencji. (Parallel wewnątrz rekurencji byłby katastrofą.)
//   5. Scalanie samo jest sekwencyjne (na górze drzewa to wąskie gardło – Amdahl);
//      można je zrównoleglić (podział przez „merge path”/binary search), ale to
//      wykracza poza zakres kolokwium.
//
// Zmienne: tablica a i bufor tmp są wskaźnikami (kopiowane do tasków), a dane, na
// które wskazują, są wspólne → poprawnie; l, r, m są firstprivate (domyślnie).
// =============================================================================
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <omp.h>
using namespace std;

static const int PROG = 20000;        // próg zadań: poniżej – sekwencyjnie
static const int MALE = 32;           // poniżej – insertion sort

void insertion(int* a, int l, int r) {
    for (int i = l + 1; i < r; i++) {
        int v = a[i], j = i - 1;
        while (j >= l && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

// scalanie a[l,m) i a[m,r) przez bufor tmp (ten sam zakres indeksów)
void scal(int* a, int* tmp, int l, int m, int r) {
    int i = l, j = m, k = l;
    while (i < m && j < r) tmp[k++] = (a[i] <= a[j]) ? a[i++] : a[j++];
    while (i < m) tmp[k++] = a[i++];
    while (j < r) tmp[k++] = a[j++];
    for (k = l; k < r; k++) a[k] = tmp[k];
}

void msort_seq(int* a, int* tmp, int l, int r) {
    if (r - l <= MALE) { insertion(a, l, r); return; }
    int m = l + (r - l) / 2;
    msort_seq(a, tmp, l, m);
    msort_seq(a, tmp, m, r);
    scal(a, tmp, l, m, r);
}

// --- równoległa wersja z progiem ---
void msort_task(int* a, int* tmp, int l, int r) {
    if (r - l <= PROG) {                          // poniżej progu: czysto sekwencyjnie
        msort_seq(a, tmp, l, r);
        return;
    }
    int m = l + (r - l) / 2;
    #pragma omp task shared(a, tmp) firstprivate(l, m)
    msort_task(a, tmp, l, m);
    #pragma omp task shared(a, tmp) firstprivate(m, r)
    msort_task(a, tmp, m, r);
    #pragma omp taskwait                          // poczekaj na obie połówki
    scal(a, tmp, l, m, r);
}

// --- wersja BEZ progu (do porównania, wolna) ---
void msort_task_bez_progu(int* a, int* tmp, int l, int r) {
    if (r - l <= 1) return;
    int m = l + (r - l) / 2;
    #pragma omp task shared(a, tmp)
    msort_task_bez_progu(a, tmp, l, m);
    #pragma omp task shared(a, tmp)
    msort_task_bez_progu(a, tmp, m, r);
    #pragma omp taskwait
    scal(a, tmp, l, m, r);
}

int main() {
    const int n = 8000000;
    vector<int> dane(n);
    unsigned s = 12345;
    for (int i = 0; i < n; i++) { s = s * 1664525u + 1013904223u; dane[i] = (int)(s >> 4); }

    vector<int> ref = dane;
    double t0 = omp_get_wtime();
    sort(ref.begin(), ref.end());
    printf("std::sort (1 wątek)        : %.3fs\n", omp_get_wtime() - t0);

    vector<int> a = dane, tmp(n);
    t0 = omp_get_wtime();
    msort_seq(a.data(), tmp.data(), 0, n);
    double tseq = omp_get_wtime() - t0;
    printf("merge sort sekwencyjny     : %.3fs  %s\n", tseq, a == ref ? "OK" : "BLAD");
    bool ok = a == ref;

    a = dane;
    t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        msort_task(a.data(), tmp.data(), 0, n);
    }
    double tpar = omp_get_wtime() - t0;
    printf("merge sort taski, prog=%d: %.3fs  przysp. %.2fx  %s  (T=%d)\n", PROG, tpar, tseq / tpar,
           a == ref ? "OK" : "BLAD", omp_get_max_threads());
    ok &= a == ref;

    // bez progu – mniejsze dane, i tak widać różnicę
    int m = 400000;
    vector<int> b(dane.begin(), dane.begin() + m), bref = b, btmp(m);
    sort(bref.begin(), bref.end());
    vector<int> b2 = b;
    t0 = omp_get_wtime(); msort_seq(b.data(), btmp.data(), 0, m); double tb_seq = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        msort_task_bez_progu(b2.data(), btmp.data(), 0, m);
    }
    double tb = omp_get_wtime() - t0;
    printf("n=%d bez progu: taski %.3fs vs sekw. %.3fs  → %.1fx %s\n", m, tb, tb_seq,
           tb / tb_seq, tb > tb_seq ? "WOLNIEJ (za dużo tasków!)" : "szybciej");
    ok &= b2 == bref;

    // wpływ progu (PROG stała, więc tylko komentarz): spróbuj 1000, 20000, 500000
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
