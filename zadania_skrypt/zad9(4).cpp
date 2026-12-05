#include <iostream>
#include <omp.h>

using namespace std;

double srednia(double a[], int n) {
    if (n <= 0) {
        return 0.0;
    }

    double suma = 0.0;
    double priv_sum;
    int i;

    #pragma omp parallel private(priv_sum, i) shared(a, n, suma)
    {
        priv_sum = 0.0;

        #pragma omp for nowait
        for (i = 0; i < n; i++) {
            priv_sum += a[i];
        }

        #pragma omp critical
        {
            suma += priv_sum;
        }
    }

    return suma / n;
}

int main() {
    int n;
    cout << "Podaj rozmiar tablicy n: ";
    cin >> n;

    double a[n];
    cout << "Podaj elementy tablicy: ";
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    cout << "Srednia arytmetyczna: " << srednia(a, n) << endl;

    return 0;
}