#include <iostream>
#include <omp.h>

using namespace std;

double f(double x) {
    return 4.0 / (1.0 + x * x);
}

double calkaProstokaty(int n) {
    if (n <= 0) {
        return 0.0;
    }

    double h = 1.0 / n;
    double suma = 0.0;
    double x;
    int i;

    #pragma omp parallel for private(x) shared(n, h) reduction(+:suma)
    for (i = 0; i < n; i++) {
        x = (i + 0.5) * h;
        suma += f(x);
    }

    return h * suma;
}

int main() {
    int n;
    cout << "Podaj liczbe przedzialow n: ";
    cin >> n;

    cout << "Wartosc calki: " << calkaProstokaty(n) << endl;

    return 0;
}