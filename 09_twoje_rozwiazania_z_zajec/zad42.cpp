#include <iostream>
#include <vector>
#include <cstdlib>
#include <omp.h>
using namespace std;

int maxAbs(int a[], int n) {
    int m = 0;
    
    #pragma omp parallel
    {
        int priv_max = 0; 
        
        #pragma omp for nowait
        for (int i = 0; i < n; i++) {
            int v = abs(a[i]);
            if (v > priv_max) {
                priv_max = v;
            }
        }
        
        #pragma omp critical 
        {
            if (priv_max > m){
                m = priv_max;
            }
        }
    }
    return m;
}
int main() {
    int n;
    cout << "Podaj rozmiar tablicy: ";
    cin >> n;

    vector<int> a(n);
    cout << "Podaj elementy: ";
    for (int i = 0; i < n; i++) cin >> a[i];

    cout << "Maksimum z wartosci bezwzglednych: "
         << maxAbs(a.data(), n) << endl;
}