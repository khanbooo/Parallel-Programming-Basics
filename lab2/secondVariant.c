#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define N 4096
#define TAU 0.00001
#define EPSILON 0.0000001

void fillVector(double* vector, int n){
    for (int i = 0; i < N; i++){
        vector[i] = n;
    }
}

void fillMatrix(double* matrix){
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++) {
            matrix[N * i + j] = 1 + (i == j);
        }
    }
}

void printVector(double *vector){
    for (int i = 0; i < N; i++){
        printf("%f ", vector[i]);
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

void matVecMult(const double *matrix, const double *vec, double *result) {
    #pragma omp for
    for (int i = 0; i < N; i++){
        double sum_i = 0;
        for (int j = 0; j < N; j++){
            sum_i += matrix[i * N + j] * vec[j];
        }
        result[i] = sum_i;
    }
}

void vecSubtract(const double *vec1, const double *vec2, double *result) {
    #pragma omp for
    for (int i = 0; i < N; i++){
        result[i] = vec1[i] - vec2[i];
    }
}

void computeNorm(const double *vec, double* sum) {
    #pragma omp single
    *sum = 0;

    #pragma omp parallel for reduction(+:sum[0])
    for (int i = 0; i < N; i++){
        *sum += vec[i] * vec[i];
    }

    #pragma omp single
    *sum = sqrt(*sum);
}

void updateAnswer(double* answer, const double* ax_b){
    #pragma omp for
    for (int i = 0; i < N; i++){
        answer[i] -= TAU * ax_b[i];
    }
}

void solve(double* matrix, double* x, double* b) {
    double *vec = (double *) malloc(N * sizeof(double));
    double normAXB = 1.0;
    double normB;
    computeNorm(b, &normB);
    #pragma omp parallel num_threads(1)
    {
        while (normAXB / normB >= EPSILON) {
            matVecMult(matrix, x, vec);
            vecSubtract(vec, b, vec);
            computeNorm(vec, &normAXB);
            updateAnswer(x, vec);

        }
    }
}

int main() {
    double* b = (double *)malloc(N * sizeof(double));
    fillVector(b, N + 1);

    double* x = (double *)malloc(N * sizeof(double));
    fillVector(x, 0);

    double* matrix = (double*)malloc(N * N * sizeof(double));
    fillMatrix(matrix);

    struct timespec beg, end;
    clock_gettime(CLOCK_MONOTONIC, &beg);

    solve(matrix, x, b);

    clock_gettime(CLOCK_MONOTONIC, &end);
    double time = (double)(end.tv_sec - beg.tv_sec) + (double)(end.tv_nsec - beg.tv_nsec) / 1000000000;

    printf("%lf \n", time);

    free(matrix);
    free(x);
    free(b);
    return 0;
}
