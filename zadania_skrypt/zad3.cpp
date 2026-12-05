#include <iostream>
#include <omp.h>

using namespace std;

int main() {
    int n, i;
    cout << "Podaj n: ";
    cin >> n;

    double a[n];
    cout << "Podaj " << n << " liczb: ";
    for (i = 0; i < n; i++) {
        cin >> a[i];
    }

    double suma = 0.0;
    int ile_rownolegle = n - (n % 4);

    #pragma omp parallel for num_threads(4) shared(a, ile_rownolegle) reduction(+:suma)
    for (i = 0; i < ile_rownolegle; i++) {
        suma += a[i];
    }

    for (i = ile_rownolegle; i < n; i++) {
        suma += a[i];
    }

    cout << "Suma: " << suma << endl;

    return 0;
}