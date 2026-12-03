// =============================================================================
// ZADANIE 4.3 – suma n liczb liczona przez DOKŁADNIE 4 wątki; reszta (n % 4)
//               dodawana przez wątek główny
// =============================================================================
// IDEA (bez reduction, ręczny podział – to zadanie ćwiczy omp_get_thread_num):
//   chunk = n / 4.  Wątek t sumuje a[t*chunk .. (t+1)*chunk).
//   Elementy a[4*chunk .. n) (ogon, 0..3 sztuki) dodaje wątek główny (master).
//
// POMYSŁY NA WYNIK:
//   a) reduction(+:suma)               – najkrócej (użyte poniżej)
//   b) prywatna suma + critical/atomic – zad. 4.9
//
// WAŻNE: num_threads(4) – prosimy o 4 wątki, ale OpenMP może dać mniej, jeśli
//   np. omp_set_dynamic(1) lub środowisko ogranicza. Dlatego sprawdzamy
//   omp_get_num_threads() i dzielimy według faktycznej liczby wątków
//   (wersja odporna) – a ogon dodaje master.
//
// Wejście: n, potem n liczb (gdy brak wejścia – generujemy 1..n).
// =============================================================================
#include <iostream>
#include <vector>
#include <omp.h>
using namespace std;

int main() {
    int n;
    if (!(cin >> n) || n <= 0) n = 1003;        // 1003 % 4 == 3 → ogon 3 elementy
    vector<long long> a(n);
    bool wczytano = true;
    for (int i = 0; i < n; i++)
        if (!(cin >> a[i])) { wczytano = false; break; }
    if (!wczytano) for (int i = 0; i < n; i++) a[i] = i + 1;   // 1..n

    const int T = 4;
    long long suma = 0;

    #pragma omp parallel num_threads(T) reduction(+ : suma)
    {
        int t  = omp_get_thread_num();
        int np = omp_get_num_threads();         // faktyczna liczba wątków (może być < 4)
        int chunk = n / np;                     // porcja na wątek

        // każdy wątek: swoja porcja [t*chunk, (t+1)*chunk)
        for (int i = t * chunk; i < (t + 1) * chunk; i++)
            suma += a[i];

        // ogon (n % np elementów) – dodaje wyłącznie wątek główny
        #pragma omp master                      // master: wątek 0, bez bariery
        {
            for (int i = np * chunk; i < n; i++)
                suma += a[i];
        }
    }

    cout << "suma = " << suma << endl;

    // test (dla danych 1..n): n(n+1)/2
    if (!wczytano) {
        long long exp = 1LL * n * (n + 1) / 2;
        cout << (suma == exp ? "OK" : "BLAD") << " (oczekiwane " << exp << ")" << endl;
        return suma == exp ? 0 : 1;
    }
    return 0;
}
