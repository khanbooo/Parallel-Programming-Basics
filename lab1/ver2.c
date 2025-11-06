#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <mpi.h>
#define N 20000
#define TAU 0.00001
#define EPSILON 0.0000001

int size;
int rank;
int* numOfRows;
int* indexes;

void fillVector(double* vector, int n){
    for (int i = 0; i < N; i++){
        vector[i] = n;
    }
}

void fillPartOfMatrix(double* matrix){
    for (int i = 0; i < numOfRows[rank]; i++){
        //
        int shift = indexes[rank];
        for (int j = 0; j < N; j++) {
            matrix[N * i + j] = 1 + (i + shift == j);
        }
    }
}

void fillLengths(){
    for (int i = 0; i < size; i++){
        // количество строк делим нацело на количество процессов и добавляем остаток
        // т.е. это количество строк матрицы для каждого процесса
        numOfRows[i] = (N / size) + (i < (N % size) ? 1: 0);
    }
}

void fillIndexes(){
    indexes[0] = 0;
    for (int i = 1 ; i < size; i++){
        // заполняем индексы начала матрицы для каждого процесса
        indexes[i] = indexes[i - 1] + numOfRows[i - 1];
    }
}

void printVector(double *vector){
    for (int i = 0; i < N; i++){
        printf("%.10f ", vector[i]);
    }
    printf("\n");
}

void printMatrix(double* matrix){
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            printf("%f ", matrix[N * i + j]);
        }
        printf("\n");
    }
}

void printPartOfMatrix(double* matrix){
    for (int i = 0; i < numOfRows[rank]; i++){
        for (int j = 0; j < N; j++) {
            printf("%f ", matrix[N * i + j]);
        }
        printf("\n");
    }
}

void partMatVecMult(const double *matrix, const double *vec, double *result){
    // перемножаем матрицу numOfRows[rank] X N на вектор длины N
    for (int i = 0; i < numOfRows[rank]; i++){
        double sum_i = 0;
        for (int j = 0; j < N; j++){
            sum_i += matrix[i * N + j] * vec[j];
        }
        result[i + indexes[rank]] = sum_i;
    }
}

void vecSubtract(const double *vec1, const double *vec2, double *result) {
    for (int i = 0; i < N; i++){
        result[i] = vec1[i] - vec2[i];
    }
}

double computeNorm(const double *vec) {
    double sum = 0;
    for (int i = 0; i < N; i++){
        sum += vec[i] * vec[i];
    }
    return sqrt(sum);
}

void updateAnswer(double* answer, const double* ax_b){
    for (int i = 0; i < N; i++){
        answer[i] -= TAU * ax_b[i];
    }
}

void solve(double* matrix, double* x, double* b){
    double* vec = (double *)malloc(N * sizeof(double));
    double normAXB = 1.0;
    double normB = computeNorm(b);
    while (normAXB / normB >= EPSILON){
        partMatVecMult(matrix, x, vec);
        double* vecCpy = (double* )malloc(N * sizeof(double));
        memcpy(vecCpy, vec, N * sizeof(double));
        MPI_Allgatherv(vecCpy + indexes[rank], numOfRows[rank], MPI_DOUBLE, vec,
                       numOfRows, indexes, MPI_DOUBLE, MPI_COMM_WORLD);
        free(vecCpy);
        vecSubtract(vec, b, vec);
        updateAnswer(x, vec);
        normAXB = computeNorm(vec);
    }
    free(vec);
}

int main(int argc, char** argv) {
    double* b = (double *)malloc(N * sizeof(double));
    fillVector(b, N + 1);

    double* x = (double *)malloc(N * sizeof(double));
    fillVector(x, 0);
    MPI_Init(&argc, &argv);

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    numOfRows = (int *)malloc(size * sizeof(int));
    fillLengths();

    indexes = (int *)malloc(size * sizeof(int));
    fillIndexes();

    double* matrix = (double*)malloc(N * numOfRows[rank] * sizeof(double));
    fillPartOfMatrix(matrix);

    double beg, end;
    beg = MPI_Wtime();
    solve(matrix, x, b);
    end = MPI_Wtime();

    printf("%lf \n", end - beg);
//    printVector(x);
    free(matrix);
    free(x);
    free(b);
    MPI_Finalize();
    return 0;
}