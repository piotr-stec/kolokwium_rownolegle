#include <iostream>
#include <omp.h>

using namespace std;

int main() {
    int n = 40000;
    int i, j;
    double wynik = 0.0;
    double start, end;

    start = omp_get_wtime();
    #pragma omp parallel for private(j) schedule(static) reduction(+:wynik)
    for (i = 0; i < n; i++) {
        for (j = 0; j < i; j++) {
            wynik += 1.0 / (i + j + 1);
        }
    }
    end = omp_get_wtime();
    cout << "Czas schedule(static):    " << end - start << " s" << endl;

    wynik = 0.0;

    start = omp_get_wtime();
    #pragma omp parallel for private(j) schedule(static, 1) reduction(+:wynik)
    for (i = 0; i < n; i++) {
        for (j = 0; j < i; j++) {
            wynik += 1.0 / (i + j + 1);
        }
    }
    end = omp_get_wtime();
    cout << "Czas schedule(static, 1): " << end - start << " s" << endl;

    return 0;
}