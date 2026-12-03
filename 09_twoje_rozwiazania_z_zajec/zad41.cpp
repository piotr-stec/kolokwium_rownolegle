#include <iostream>
#include <vector>
#include <cstdlib>
#include <omp.h>
using namespace std;

int main() {
    int n;
    cin >> n;
    vector<int> a(n), b(n);

    #pragma omp parallel
    {
        #pragma omp for schedule(static, 5)
        for (int i = 0; i < n; i++) {
            a[i] = omp_get_thread_num();
            b[i] = rand() % 10;
        }

        #pragma omp for schedule(static, 5)
        for (int i = 0; i < n; i++) {
            a[i] = a[i] + b[i];
        }
    }

    cout << "a: ";
    for (int i = 0; i < n; i++) cout << a[i] << " ";
    cout << "\nb: ";
    for (int i = 0; i < n; i++) cout << b[i] << " ";
    cout << endl;
}