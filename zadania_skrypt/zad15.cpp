#include <iostream>
#include <omp.h>

using namespace std;

int minIndeks(int a[], int M, int N, int wzor, int &liczba) {
    int suma = 0;
    int min_idx = N + 1;
    int priv_min, i;

    #pragma omp parallel private(priv_min, i) shared(a, M, N, wzor, min_idx)
    {
        priv_min = N + 1;

        #pragma omp for reduction(+:suma) nowait
        for (i = M; i <= N; i++) {
            if (a[i] == wzor) {
                suma++;
                if (i < priv_min) {
                    priv_min = i;
                }
            }
        }

        #pragma omp critical
        {
            if (priv_min < min_idx) {
                min_idx = priv_min;
            }
        }
    }

    liczba = suma;
    if (min_idx == N + 1) {
        return -1;
    }
    return min_idx;
}

int main() {
    int n, M, N, wzor, liczba;
    cout << "Podaj rozmiar tablicy n: ";
    cin >> n;

    int a[n];
    cout << "Podaj elementy tablicy: ";
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    cout << "Podaj zakres indeksow M i N: ";
    cin >> M >> N;

    cout << "Podaj szukana wartosc wzor: ";
    cin >> wzor;

    int indeks = minIndeks(a, M, N, wzor, liczba);

    cout << "Najwczesniejszy indeks: " << indeks << endl;
    cout << "Liczba wystapien: " << liczba << endl;

    return 0;
}