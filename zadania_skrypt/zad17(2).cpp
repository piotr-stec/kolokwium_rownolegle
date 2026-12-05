#include <iostream>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

float f(float x) {
    return sin(x);
}

int main() {
    int iam, np;
    float a = 0;
    float b = 1;
    float s = 0;

    #pragma omp parallel private(np, iam) shared(a, b) reduction(+:s)
    {
        #ifdef _OPENMP
            iam = omp_get_thread_num();
            np = omp_get_num_threads();
        #else
            iam = 0;
            np = 1;
        #endif

        float xa, xb, h;
        h = (b - a) / np;
        xa = a + iam * h;
        xb = xa + h;
        s = 0.5 * h * (f(xa) + f(xb));
    }

    cout << "Calka = " << s << endl;

    return 0;
}