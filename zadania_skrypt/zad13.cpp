#include <iostream>
#include <omp.h>

using namespace std;

void mnozMacierze(double A[], double B[], double C[], int lwierszyA, int lkolumnA, int lkolumnB) {
    int i, j, l;

    #pragma omp parallel for shared(A, B, C, lwierszyA, lkolumnA, lkolumnB) private(j, l) schedule(static)
    for (i = 0; i < lwierszyA; i++) {
        for (j = 0; j < lkolumnB; j++) {
            C[i * lkolumnB + j] = 0.0;
            for (l = 0; l < lkolumnA; l++) {
                C[i * lkolumnB + j] += A[i * lkolumnA + l] * B[l * lkolumnB + j];
            }
        }
    }
}

int main() {
    int n;
    cout << "Podaj rozmiar macierzy kwadratowej n (np. 1000): ";
    cin >> n;

    double *A = new double[n * n];
    double *B = new double[n * n];
    double *C = new double[n * n];

    for (int i = 0; i < n * n; i++) {
        A[i] = 1.0;
        B[i] = 2.0;
    }

    int watki[] = {1, 2, 4, 8};
    double start, end;

    for (int k = 0; k < 4; k++) {
        omp_set_num_threads(watki[k]);

        start = omp_get_wtime();
        mnozMacierze(A, B, C, n, n, n);
        end = omp_get_wtime();

        cout << "Liczba watkow: " << watki[k] << " | Czas: " << end - start << " s" << endl;
    }

    cout << "Przykladowy element C[0]: " << C[0] << endl;

    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}