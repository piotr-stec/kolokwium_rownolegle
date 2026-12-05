#include <iostream>
#include <cmath>
#include <omp.h>

using namespace std;

double f(double x) {
    return x + sin(1.0 / x);
}

int main() {
    int n, i;
    cout << "Podaj liczbe podprzedzialow n: ";
    cin >> n;

    double a = 0.01;
    double b = 1.0;
    double h = (b - a) / n;
    double suma = 0.0;
    double x;

    #pragma omp parallel for private(x) shared(a, h, n) reduction(+:suma)
    for (i = 1; i < n; i++) {
        x = a + i * h;
        suma += f(x);
    }

    double wynik = h * (0.5 * f(a) + suma + 0.5 * f(b));
    cout << "Wartosc calki: " << wynik << endl;

    return 0;
}