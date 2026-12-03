#include <iostream>
#include <random>
#include <omp.h>
using namespace std;


double pi_4_8(long n){
    long punkty = 0;

    #pragma omp parallel reduction(+:punkty)
    {
        unsigned int seed = omp_get_thread_num();

        #pragma omp for
        for (long i = 0; i < n; i++) {
            double x = (double)rand_r(&seed) / RAND_MAX;
            double y = (double)rand_r(&seed) / RAND_MAX;
            if (x * x + y * y <= 1.0){
                punkty++;
            }   
        }
    }
    return 4.0 * punkty / n;
}

int main() {
    long long n = 10009898700;
    cout << "pi: " << pi_4_8(n) << endl;

}

