// =============================================================================
// ZADANIE 4.14 – bool czyRowne(int a[], int b[], int n)
//                czy wszystkie odpowiadające sobie elementy a i b są równe?
// ZADANIE 4.15 – int minIndeks(int a[], int M, int N, int wzor, int &liczba)
//                najwcześniejszy indeks wystąpienia `wzor` wśród a[M]..a[N];
//                przez `liczba` zwróć liczbę WSZYSTKICH wystąpień.
// =============================================================================
// 4.14 – rozwiązania:
//   (a) reduction(&& : rowne) – neutralny element dla && to true (kopie startują od 1)
//   (b) flaga + brak synchronizacji przy zapisie false. Zapis „rowne = false” przez
//       wiele wątków tej samej wartości jest w praktyce bezpieczny, ale formalnie to
//       wyścig → lepiej reduction lub atomic write.
//   (c) z wczesnym wyjściem: `break` NIE wolno w omp for → sprawdzamy flagę i robimy
//       `continue` (zaoszczędzi tylko porównania) albo OpenMP 4.0 `cancel for`
//       (wymaga OMP_CANCELLATION=true).
//
// 4.15 – dwie wielkości naraz:
//   * minimalny indeks  → reduction(min : idx) z wartością początkową INT_MAX
//   * liczba wystąpień → reduction(+ : licznik)
//   Obie redukcje w jednej pętli: reduction(min:idx) reduction(+:licznik).
//   Wynik: jeśli idx == INT_MAX, wzoru nie ma → zwracamy -1.
//   Zakres: M..N WŁĄCZNIE (jak w treści: a[M]..a[N]).
// =============================================================================
#include <cstdio>
#include <vector>
#include <climits>
#include <omp.h>
using namespace std;

bool czyRowne(int a[], int b[], int n) {
    bool rowne = true;
    #pragma omp parallel for reduction(&& : rowne)
    for (int i = 0; i < n; i++)
        rowne = rowne && (a[i] == b[i]);
    return rowne;
}

// wariant z `cancel`: wymaga OMP_CANCELLATION=true w środowisku
bool czyRowne_cancel(int a[], int b[], int n) {
    bool rowne = true;
    #pragma omp parallel
    {
        #pragma omp for
        for (int i = 0; i < n; i++) {
            if (a[i] != b[i]) {
                #pragma omp atomic write
                rowne = false;
                #pragma omp cancel for        // przerwij pętlę (jeśli cancellation włączone)
            }
            #pragma omp cancellation point for
        }
    }
    return rowne;
}

int minIndeks(int a[], int M, int N, int wzor, int& liczba) {
    int idx = INT_MAX;
    int licznik = 0;
    #pragma omp parallel for reduction(min : idx) reduction(+ : licznik) schedule(static)
    for (int i = M; i <= N; i++) {
        if (a[i] == wzor) {
            licznik++;
            if (i < idx) idx = i;
        }
    }
    liczba = licznik;
    return idx == INT_MAX ? -1 : idx;
}

int main() {
    const int n = 5000000;
    vector<int> a(n), b(n);
    for (int i = 0; i < n; i++) a[i] = b[i] = i % 1000;

    bool r1 = czyRowne(a.data(), b.data(), n);
    b[n - 7] = -1;
    bool r2 = czyRowne(a.data(), b.data(), n);
    bool r3 = czyRowne_cancel(a.data(), b.data(), n);
    printf("czyRowne: rowne=%d, po zmianie=%d, cancel=%d (oczekiwane 1,0,0)\n", r1, r2, r3);

    // minIndeks: wzor 7 występuje w i = 7, 1007, 2007, ...
    int liczba;
    int idx = minIndeks(a.data(), 0, n - 1, 7, liczba);
    printf("minIndeks(7, 0..n-1)   -> idx=%d, liczba=%d (oczekiwane 7, %d)\n", idx, liczba, n / 1000);
    int idx2 = minIndeks(a.data(), 100, 5000, 7, liczba);
    printf("minIndeks(7, 100..5000)-> idx=%d, liczba=%d (oczekiwane 1007, 4: i=1007,2007,3007,4007)\n", idx2, liczba);
    int idx3 = minIndeks(a.data(), 0, 100, 5000, liczba);
    printf("minIndeks(brak wzoru)  -> idx=%d, liczba=%d (oczekiwane -1, 0)\n", idx3, liczba);

    bool ok = r1 && !r2 && !r3 && idx == 7 && idx2 == 1007 && idx3 == -1 && liczba == 0;
    // sprawdź jeszcze liczbę dla drugiego wywołania
    int l2; minIndeks(a.data(), 100, 5000, 7, l2);
    ok = ok && l2 == 4;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
