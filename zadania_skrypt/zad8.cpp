#include <iostream>
#include <cstdlib>
#include <ctime>
#include <omp.h>

using namespace std;

double piMonteCarlo(int n) {
    int i, trafione = 0;
    double x, y;

    #pragma omp parallel for private(x, y) shared(n) reduction(+:trafione)
    for (i = 0; i < n; i++) {
        x = 2.0 * rand() / RAND_MAX - 1.0;
        y = 2.0 * rand() / RAND_MAX - 1.0;

        if (x * x + y * y <= 1.0) {
            trafione++;
        }
    }

    return 4.0 * trafione / n;
}

int main() {
    int n;
    cout << "Podaj liczbe losowanych punktow n: ";
    cin >> n;

    srand(time(NULL));
    cout << "Przyblizenie pi: " << piMonteCarlo(n) << endl;

    return 0;
}