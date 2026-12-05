#include <iostream>
#include <omp.h>

using namespace std;

bool f1() { return true; }
bool f2() { return true; }
bool f3() { return true; }
bool f4() { return true; }
bool f5() { return true; }

bool wykonajFunkcje() {
    bool wynik = true;

    #pragma omp parallel sections reduction(&&:wynik)
    {
        #pragma omp section
        {
            wynik = wynik && f1();
        }
        #pragma omp section
        {
            wynik = wynik && f2();
        }
        #pragma omp section
        {
            wynik = wynik && f3();
        }
        #pragma omp section
        {
            wynik = wynik && f4();
        }
        #pragma omp section
        {
            wynik = wynik && f5();
        }
    }

    return wynik;
}

int main() {
    if (wykonajFunkcje()) {
        cout << "Prawda" << endl;
    } else {
        cout << "Falsz" << endl;
    }

    return 0;
}