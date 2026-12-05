#include <iostream>
#include <cmath>
#include <omp.h>

using namespace std;

double maxAbs(double a[], int n) {
    double max_val = fabs(a[0]);
    double priv_max;
    int i;

    #pragma omp parallel private(priv_max, i) shared(a, n, max_val)
    {
        priv_max = fabs(a[0]);

        #pragma omp for nowait
        for (i = 0; i < n; i++) {
            if (fabs(a[i]) > priv_max) {
                priv_max = fabs(a[i]);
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
    int n;
    cout << "Podaj rozmiar tablicy n: ";
    cin >> n;

    double a[n];
    cout << "Podaj elementy tablicy: ";
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    cout << "Maksimum z wartosci bezwzglednych: " << maxAbs(a, n) << endl;

    return 0;
}