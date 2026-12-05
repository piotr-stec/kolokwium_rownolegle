#include <iostream>
#include <omp.h>

using namespace std;

double obliczCiag(int n) {
    if (n <= 0) {
        return 0.0;
    }

    double wynik = 0.0;
    int i;

    #pragma omp parallel for shared(n) reduction(-:wynik)
    for (i = 1; i <= n; i++) {
        wynik -= 1.0 / i;
    }

    return wynik;
}

int main() {
    int n;
    cout << "Podaj n: ";
    cin >> n;

    cout << "Wartosc ciagu: " << obliczCiag(n) << endl;

    return 0;
}