#include <iostream>
#include <cmath>
#include <omp.h>

using namespace std;

double dlugoscWektora(double x[], int n) {
    double suma = 0.0;
    int i;

    #pragma omp parallel for shared(n, x) reduction(+:suma)
    for (i = 0; i < n; i++) {
        suma += x[i] * x[i];
    }

    return sqrt(suma);
}

int main() {
    int n;
    cout << "Podaj wymiar wektora n: ";
    cin >> n;

    double x[n];
    cout << "Podaj elementy wektora x: ";
    for (int i = 0; i < n; i++) {
        cin >> x[i];
    }

    cout << "Dlugosc wektora: " << dlugoscWektora(x, n) << endl;

    return 0;
}