#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <string.h>

#define N1 4000
#define N2 4000
#define N3 4000

#define P1 4
#define P2 4

#define DIMENSIONS 2


int size;
int rank;
int n[3]; // matrix size vector
int p[2]; // num of rows and columns

void initMatrix(double* matrix, int n1, int n2, double value){
    for (int i = 0; i < n1; i++){
        for (int j = 0; j < n2; j++){
            matrix[i * n1 + j] = value;
        }
    }
}
//
//void initMatrixA(double* matrix, int n1, int n2, double value){
//    matrix[0] = 1.0;
//    matrix[1] = 0.0;
//    matrix[2] = 2.0;
//    matrix[3] = 3.0;
//    matrix[4] = 1.0;
//    matrix[5] = 0.0;
//    matrix[6] = 0.0;
//    matrix[7] = 3.0;
//    matrix[8] = 3.0;
//    matrix[9] = 4.0;
//    matrix[10] = 2.0;
//    matrix[11] = 2.0;
//    matrix[12] = 1.0;
//    matrix[13] = 2.0;
//    matrix[14] = 5.0;
//    matrix[15] = 1.0;
//}
//
//void initMatrixB(double* matrix, int n1, int n2, double value){
//    matrix[0] = 4.0;
//    matrix[1] = 0.0;
//    matrix[2] = 2.0;
//    matrix[3] = 1.0;
//    matrix[4] = 2.0;
//    matrix[5] = 3.0;
//    matrix[6] = 2.0;
//    matrix[7] = 0.0;
//    matrix[8] = 1.0;
//    matrix[9] = 1.0;
//    matrix[10] = 0.0;
//    matrix[11] = 0.0;
//    matrix[12] = 1.0;
//    matrix[13] = 3.0;
//    matrix[14] = 4.0;
//    matrix[15] = 5.0;
//}


void printMatrix(double* matrix, int n1, int n2){
    for (int i = 0; i < n1; i++){
        for (int j = 0; j < n2; j++){
            printf("%f ", matrix[n2 * i + j]);
        }
        printf("\n");
    }
}

void init(double** A, double** B, double** C){
    n[0] = N1;
    n[1] = N2;
    n[2] = N3;

    p[0] = P1;
    p[1] = P2;

    *A = (double*)malloc(n[0] * n[1] * sizeof(double));
    *B = (double*)malloc(n[1] * n[2] * sizeof(double));
    *C = (double*)malloc(n[0] * n[2] * sizeof(double));

    initMatrix(*A, n[0], n[1], 1.0);
    initMatrix(*B, n[1], n[2], 1.0);
    initMatrix(*C, n[0], n[2], 0.0);
}

void matMatMult(double* A, double* B, double* C){
    double* subA;
    double* subB;
    double* subC;

    int periods[2] = {0, 0};

    MPI_Bcast(n, 3, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(p, 2, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Comm comm2D, comm1D[2];

    MPI_Cart_create(MPI_COMM_WORLD, DIMENSIONS, p, periods, 0, &comm2D);

    int rank2D;
    int coords2D[2];

    MPI_Comm_rank(comm2D, &rank2D);
//    printf("rank2D = %d\n", rank2D);
//    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Cart_coords(comm2D, rank2D, DIMENSIONS, coords2D);

    int remain_dims[2];
    for (int i = 0; i < 2; i++){
        for (int j = 0; j < 2; j++) {
            remain_dims[j] = i == j;
        }
        MPI_Cart_sub(comm2D, remain_dims, &comm1D[i]);
    }

    int nRows = n[0] / p[0];
    int nCols = n[2] / p[1];

    subA = (double*)malloc(nRows * n[1] * sizeof(double));
    subB = (double*)malloc(nCols * n[1] * sizeof(double));
    subC = (double*)malloc(nRows * nCols * sizeof(double));

    int blockLengths[2];
    int *countB, *displacementsB, *countC, *displacementsC;
    MPI_Datatype typeB, typeC, types[2];

    if (rank == 0){
        //derived type for B
        MPI_Type_vector(n[1], nCols, n[2], MPI_DOUBLE, &types[0]);
        long sizeOfMPIDouble;
        MPI_Type_extent(MPI_DOUBLE, &sizeOfMPIDouble);
        blockLengths[0] = 1;
        blockLengths[1] = 1;
        types[1] = MPI_UB;
        long* displacements = (long*)malloc(sizeof(long) * 2);
        displacements[0] = 0;
        displacements[1] = sizeOfMPIDouble * nCols;
        MPI_Type_create_struct(2, blockLengths, displacements, types, &typeB);
        MPI_Type_commit(&typeB);
        displacementsB = (int*)malloc(p[1] * sizeof(int));
        countB = (int*)malloc(p[1] * sizeof(int));

        for (int i = 0; i < p[1]; i++){
            displacementsB[i] = i;
            countB[i] = 1;
        }
        //derived type for C
        MPI_Type_vector(nRows, nCols, n[2], MPI_DOUBLE, &types[0]);
        MPI_Type_create_struct(2, blockLengths, displacements, types, &typeC);
        MPI_Type_commit(&typeC);

        displacementsC = (int*)malloc(p[0] * p[1] * sizeof(int));
        countC = (int*)malloc(p[0] * p[1] * sizeof(int));

        for (int i = 0; i < p[0]; i++){
            for (int j = 0; j < p[1]; j++){
                displacementsC[i * p[1] + j] = i * p[1] * nRows + j;
                countC[i * p[1] + j] = 1;
            }
        }
        free(displacements);
    }

    if (coords2D[1] == 0){
        MPI_Scatter(A, nRows * n[1], MPI_DOUBLE, subA, nRows * n[1], MPI_DOUBLE, 0, comm1D[0]);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (coords2D[0] == 0){
        MPI_Scatterv(B, countB, displacementsB, typeB, subB, n[1] * nCols, MPI_DOUBLE, 0, comm1D[1]);
    }

    MPI_Bcast(subA, nRows * n[1], MPI_DOUBLE, 0, comm1D[1]);
    MPI_Bcast(subB, nCols * n[1], MPI_DOUBLE, 0, comm1D[0]);

    for (int i = 0; i < nRows; i++){
        for (int j = 0; j < nCols; j++){
            subC[i * nCols + j] = 0.0;
            for (int k = 0; k < n[1]; k++){
                subC[i * nCols + j] = subC[i * nCols + j] + subA[i * n[1] + k] * subB[k * nCols + j];
            }
        }
    }

    MPI_Gatherv(subC, nRows * nCols, MPI_DOUBLE, C, countC, displacementsC, typeC, 0, comm2D);
    free(subA);
    free(subB);
    free(subC);

    MPI_Comm_free(&comm2D);
    for (int i = 0; i < 2; i++) {
        MPI_Comm_free(&comm1D[i]);
    }

    if (rank == 0){
        free(countB);
        free(countC);
        free(displacementsB);
        free(displacementsC);
        MPI_Type_free(&typeB);
        MPI_Type_free(&typeC);
        MPI_Type_free(&types[0]);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    double* A;
    double* B;
    double* C;

    int p1 = P1, p2 = P2;

    if (size % p1 != 0 || size % p2 != 0 || size != P1 * P2){
        printf("invalid size\n");
        return 0;
    }

    if (rank == 0){
        init(&A, &B, &C);
    }

    double beg, end;
    beg = MPI_Wtime();
    matMatMult(A, B, C);
    end = MPI_Wtime();


    if (rank == 0){
        printf("%lf \n", end - beg);
        free(A);
        free(B);
        free(C);
    }
    MPI_Finalize();
    return 0;
}