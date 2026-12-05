#include <iostream>
#include <cstdlib>
#include <omp.h>

using namespace std;

int maxS(int *A[], int m, int n) {
    int max_val = 0;
    int priv_max, suma_wiersza, i, j;

    #pragma omp parallel private(priv_max, suma_wiersza, i, j) shared(A, m, n, max_val)
    {
        priv_max = 0;

        #pragma omp for nowait
        for (i = 0; i < m; i++) {
            suma_wiersza = 0;
            for (j = 0; j < n; j++) {
                suma_wiersza += abs(A[i][j]);
            }
            if (suma_wiersza > priv_max) {
                priv_max = suma_wiersza;
            }
        }

        #pragma omp critical
        {
            if (priv_max > max_val) {
                max_val = priv_max;
            }
        }
    }

    return max_val;
}

int main() {
    int m, n;
    cout << "Podaj liczbe wierszy m i kolumn n: ";
    cin >> m >> n;

    if (m <= 0 || n <= 0) {
        return 0;
    }

    int **A = new int*[m];
    for (int i = 0; i < m; i++) {
        A[i] = new int[n];
    }

    cout << "Podaj elementy macierzy:" << endl;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            cin >> A[i][j];
        }
    }

    cout << "Wynik maxS: " << maxS(A, m, n) << endl;

    for (int i = 0; i < m; i++) {
        delete[] A[i];
    }
    delete[] A;

    return 0;
}