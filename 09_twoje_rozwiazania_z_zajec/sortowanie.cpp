// kompilacja: g++-16 -fopenmp -O2 sortowanie.cpp -o sortowanie
#include <iostream>
#include <vector>
#include <omp.h>
using namespace std;

const int PROG = 10000; 

void scal(vector<int>& a, int lewo, int srodek, int prawo) {
    vector<int> pom;
    int i = lewo;
    int j = srodek;

    while (i < srodek && j < prawo) {
        if (a[i] <= a[j]) { pom.push_back(a[i]); i++; }
        else              { pom.push_back(a[j]); j++; }
    }
    while (i < srodek) { pom.push_back(a[i]); i++; }
    while (j < prawo)  { pom.push_back(a[j]); j++; }

    for (int k = 0; k < pom.size(); k++)
        a[lewo + k] = pom[k];
}

void merge_sort(vector<int>& a, int lewo, int prawo) {
    if (prawo - lewo < 2) return;
    int srodek = (lewo + prawo) / 2;

    if (prawo - lewo > PROG) {
        #pragma omp task shared(a)
        merge_sort(a, lewo, srodek);

        #pragma omp task shared(a)
        merge_sort(a, srodek, prawo);

        #pragma omp taskwait
    } else {
        merge_sort(a, lewo, srodek);
        merge_sort(a, srodek, prawo);
    }
    scal(a, lewo, srodek, prawo);
}

int main() {
    int n = 5000000;
    vector<int> a(n);
    for (int i = 0; i < n; i++){
        a[i] = rand();
    }
    vector<int> b = a;                

    int T = omp_get_max_threads();     

    double start = omp_get_wtime();
    merge_sort(b, 0, n);
    double t_sek = omp_get_wtime() - start;

    start = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        merge_sort(a, 0, n);
    }
    double t_rown = omp_get_wtime() - start;

    cout << "Watki: " << T << "\n";
    cout << "Czas sekwencyjny: " << t_sek << " s\n";
    cout << "Czas rownolegly:  " << t_rown << " s\n";
}