#include <iostream>
#include <omp.h>

using namespace std;

double iloczynSkal(double x[], double y[], int n) {
    double dot = 0.0;
    int i;

    #pragma omp parallel for shared(n, x, y) reduction(+:dot)
    for (i = 0; i < n; i++) {
        dot += x[i] * y[i];
    }

    return dot;
}

int main() {
    int n;
    cout << "Podaj wymiar wektorow n: ";
    cin >> n;

    double x[n], y[n];
    cout << "Podaj elementy wektora x: ";
    for (int i = 0; i < n; i++) {
        cin >> x[i];
    }

    cout << "Podaj elementy wektora y: ";
    for (int i = 0; i < n; i++) {
        cin >> y[i];
    }

    cout << "Iloczyn skalarny: " << iloczynSkal(x, y, n) << endl;

    return 0;
}