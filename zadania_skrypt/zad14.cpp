#include <iostream>
#include <omp.h>

using namespace std;

bool czyRowne(int a[], int b[], int n) {
    bool rowne = true;
    int i;

    #pragma omp parallel for shared(a, b, n) reduction(&&:rowne)
    for (i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            rowne = false;
        }
    }

    return rowne;
}

int main() {
    int n;
    cout << "Podaj rozmiar tablic n: ";
    cin >> n;

    int a[n], b[n];
    cout << "Podaj elementy tablicy a: ";
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    cout << "Podaj elementy tablicy b: ";
    for (int i = 0; i < n; i++) {
        cin >> b[i];
    }

    if (czyRowne(a, b, n)) {
        cout << "Tablice sa rowne" << endl;
    } else {
        cout << "Tablice nie sa rowne" << endl;
    }

    return 0;
}