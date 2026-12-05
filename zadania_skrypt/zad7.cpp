#include <iostream>
#include <omp.h>

using namespace std;

double piWallis(int n) {
    double iloczyn = 1.0;
    int i;

    #pragma omp parallel for shared(n) reduction(*:iloczyn)
    for (i = 1; i <= n; i++) {
        iloczyn *= ((2.0 * i) * (2.0 * i)) / ((2.0 * i - 1.0) * (2.0 * i + 1.0));
    }

    return 2.0 * iloczyn;
}

int main() {
    int n;
    cout << "Podaj liczbe wyrazow n: ";
    cin >> n;

    cout << "Przyblizenie pi: " << piWallis(n) << endl;

    return 0;
}