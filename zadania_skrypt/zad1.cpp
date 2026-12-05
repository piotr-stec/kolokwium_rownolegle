#include <iostream>
#include <cstdlib>
#include <ctime>
#include <omp.h>

using namespace std;

int main() {
    int n, i, iam;

    cout << "Podaj n: ";
    cin >> n;

    int a[n], b[n];
    srand(time(NULL));

    #pragma omp parallel private(iam, i)
    {
        iam = omp_get_thread_num();

        #pragma omp for schedule(static, 5)
        for (i = 0; i < n; i++) {
            a[i] = iam;
            b[i] = rand() % 10;
        }

        #pragma omp for schedule(static, 5)
        for (i = 0; i < n; i++) {
            a[i] += b[i];
        }
    }

    cout << "Tablica a: ";
    for (i = 0; i < n; i++) {
        cout << a[i] << " ";
    }
    cout << endl;

    cout << "Tablica b: ";
    for (i = 0; i < n; i++) {
        cout << b[i] << " ";
    }
    cout << endl;

    return 0;
}