#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <string.h>
#define N 20000
#define TAU 0.00001
#define EPSILON 0.0000001

int size;
int rank;
int* numOfRows;
int* indexes;

void fillPartVector(double* vector, int n){
    for (int i = 0; i < numOfRows[rank]; i++){
        vector[i] = n;
    }
}

void fillPartOfMatrix(double* matrix){
    for (int i = 0; i < numOfRows[rank]; i++){
        int shift = indexes[rank];
        for (int j = 0; j < N; j++) {
            matrix[N * i + j] = 1 + (i + shift == j);
        }
    }
}

void fillLengths(){
    for (int i = 0; i < size; i++){
        numOfRows[i] = (N / size) + (i < (N % size) ? 1: 0);
    }
}

void fillIndexes(){
    indexes[0] = 0;
    for (int i = 1 ; i < size; i++){
        indexes[i] = indexes[i - 1] + numOfRows[i - 1];
    }
}

void printPartVector(double* vector){
    printf("***\n");
    for (int i = 0; i < numOfRows[rank]; i++){
        printf("%.10f ", vector[i]);
    }
    printf("\n***\n");
}

void printPartOfMatrix(double* matrix){
    for (int i = 0; i < numOfRows[rank]; i++){
        for (int j = 0; j < N; j++) {
            printf("%f ", matrix[N * i + j]);
        }
        printf("\n");
    }
}

void partMatVecMult(const double *matrix, double *vec, double *result){
    for (int i = 0; i < numOfRows[rank]; i++){
        result[i] = 0;
    }
    double* vecCpy = (double *)malloc(numOfRows[0] * sizeof(double));
    memcpy(vecCpy, vec, sizeof(double) * numOfRows[0]);
    // делаем size сдвигов по кольцу
    for (int i = 0; i < size; i++){
        // идем по очереди по строкам частичной матрицы
        for (int j = 0; j < numOfRows[rank]; j++){
            // двигаемся по количеству элементов в каждом новом полученном векторе, при этом тк мы передаем
            // вектор вперед, то iй процесс получает вектор i-1ого, то есть индексы идут в обратную сторону по кольцу
            for (int k = 0; k < numOfRows[(rank - i + size) % size]; k++){
                // j * N - номер строки частичной матрицы, indexes[(rank - i + size) % size] + k]
                // отвечает за смещение по индексам строки относительно смещения по кольцу, k
                // отвечает за обход количества элементов равного количеству элементов в очередном vec
                result[j] += matrix[j * N + indexes[(rank - i + size) % size] + k] * vecCpy[k];
            }
        }
        MPI_Sendrecv_replace(vecCpy, numOfRows[0], MPI_DOUBLE, (rank + 1) % size, 0,
                             (rank - 1 + size) % size, MPI_ANY_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    free(vecCpy);
}

void vecSubtract(const double *vec1, const double *vec2, double *result) {
    for (int i = 0; i < numOfRows[rank]; i++){
        result[i] = vec1[i] - vec2[i];
    }
}

double computeNorm(const double *vec) {
    double partSum = 0;
    for (int i = 0; i < numOfRows[rank]; i++){
        partSum += vec[i] * vec[i];
    }
    double sum = 0;
    MPI_Allreduce(&partSum, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return sqrt(sum);
}

void updateAnswer(double* answer, const double* ax_b){
    for (int i = 0; i < numOfRows[rank]; i++){
        answer[i] -= TAU * ax_b[i];
    }
}

void solve(double* matrix, double* x, double* b){
    double* vec = (double *)malloc(numOfRows[rank] * sizeof(double));
    double normAXB = 1.0;
    double normB = computeNorm(b);
    while (normAXB / normB >= EPSILON){
        partMatVecMult(matrix, x, vec);
        vecSubtract(vec, b, vec);
        normAXB = computeNorm(vec);
        updateAnswer(x, vec);
    }
    free(vec);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    numOfRows = (int *)malloc(size * sizeof(int));
    fillLengths();

    indexes = (int *)malloc(size * sizeof(int));
    fillIndexes();

    double* b = (double *)malloc(numOfRows[rank] * sizeof(double));
    fillPartVector(b, N + 1);

    double* x = (double *)malloc(numOfRows[rank] * sizeof(double));
    fillPartVector(x, 0);

    double* matrix = (double*)malloc(N * numOfRows[rank] * sizeof(double));
    fillPartOfMatrix(matrix);

    double beg, end;
    beg = MPI_Wtime();
    solve(matrix, x, b);
    end = MPI_Wtime();

    printf("%lf \n", end - beg);
    free(matrix);
    free(x);
    free(b);
    MPI_Finalize();
    return 0;
}
