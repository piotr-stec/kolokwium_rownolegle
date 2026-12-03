#include <iostream>
#include <omp.h>
using namespace std;

bool f1() { return true; }
bool f2() { return true; }
bool f3() { return true; }
bool f4() { return true; }
bool f5() { return true; }

bool zad46() {
    bool f1_wynik, f2_wynik, f3_wynik, f4_wynik, f5_wynik;

    #pragma omp parallel sections
    {
        #pragma omp section
        f1_wynik = f1();
        #pragma omp section
        f2_wynik = f2();
        #pragma omp section
        f3_wynik = f3();
        #pragma omp section
        f4_wynik = f4();
        #pragma omp section
        f5_wynik = f5();
    }

    return f1_wynik && f2_wynik && f3_wynik && f4_wynik && f5_wynik;
}

int main() {
    if (zad46())
        cout << "funkcje wykonaly sie pomyslnie" << endl;
    else
        cout << "conajmniej jedna funkcja zawiodla" << endl;
}