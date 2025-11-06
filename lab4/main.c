#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <string.h>
#include <stdbool.h>


const double EPSILON = 1e-8;
const double A = 1e5;

int Nx = 384, Ny = 384, Nz = 512;
double Dx = 2.0, Dy = 2.0, Dz = 2.0;
double Ox = -1.0, Oy = -1.0, Oz = -1.0;
double Hx, Hy, Hz;
double multiplier;

int size;
int rank;

double max(double a, double b){
    return a > b ? a : b;
}

double phi(double x, double y, double z){
    return x * x + y * y + z * z;
}

double rho(double x, double y, double z){
    return 6 - A * phi(x, y, z);
}

void createLinearCommunicator(MPI_Comm* comm1D){
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    int n_dims = 1;
    int dims[1] = {world_size};
    int periods[1] = {false};
    bool reorder = true;

    // указатель на comm1D
    MPI_Cart_create(MPI_COMM_WORLD, n_dims, dims, periods, reorder, comm1D);
}

void splitGrid(){
    Nz /= size;
    Dz /= size;
    Oz += rank * Dz;
    Hx = Dx / (Nx - 1);
    Hy = Dy / (Ny - 1);
    Hz = Dz / (Nz - 1);
    multiplier = 1 / (2 / (Hx * Hx) + 2 / (Hy * Hy) + 2 / (Hz * Hz) + A);
}

void initGrid(double (*grid)[Nx][Ny], bool has_neighbour_above, bool has_neighbour_below){
    for (int k = 0; k < Nz; k++){
        for (int i = 0; i < Nx; i++){
            for (int j = 0; j < Ny; j++){
                double x = Ox + i * Hx;
                double y = Oy + j * Hy;
                double z = Oz + k * Hz;

                if (i == 0 || i == Nx - 1 || j == 0 || j == Ny - 1
                    || k == 0 && !has_neighbour_below || k == Nz - 1 && !has_neighbour_above){
                    grid[k][i][j] = phi(x, y, z);
                }
                else{
                    grid[k][i][j] = 0.0;
                }
            }
        }
    }
}

void initBuffer(double (*buffer)[Nx][Ny]){
    for (int i = 1; i < Nx - 1; i++){
        for (int j = 1; j < Ny - 1; j++){
            double x = Ox + i * Hx;
            double y = Oy + j * Hy;

            buffer[0][i][j] = phi(x, y, Oz);
            buffer[1][i][j] = phi(x, y, Oz + Dz);
        }
    }
}

void exchangeBoundaries(double (*grid)[Nx][Ny], double (*buffer)[Nx][Ny], MPI_Comm comm, MPI_Request* request){
    int count = Nx * Ny;
    int sendcounts[2] = {count, count};
    int recvcounts[2] ={count, count};
    int sdispls[2] = {0, (Nz - 1) * count};
    int rdispls[2] = {0, count};

    MPI_Ineighbor_alltoallv(grid, sendcounts, sdispls, MPI_DOUBLE, buffer, recvcounts, rdispls, MPI_DOUBLE, comm, request);
}

void updateInnerValues(double (*curr)[Nx][Ny], double (*next)[Nx][Ny], double* delta){
    for (int k = 1; k < Nz - 1; k++){
        for (int i = 1; i < Nx - 1; i++){
            for (int j = 1; j < Ny - 1; j++){
                double x = Ox + i * Hx;
                double y = Oy + j * Hy;
                double z = Oz + k * Hz;

                next[k][i][j] = multiplier * (
                        (curr[k][i + 1][j] + curr[k][i - 1][j]) / (Hx * Hx) +
                        (curr[k][i][j + 1] + curr[k][i][j - 1]) / (Hy * Hy) +
                        (curr[k + 1][i][j] + curr[k - 1][i][j]) / (Hz * Hz) -
                        rho(x, y, z)
                );

                *delta = max(*delta, fabs(next[k][i][j] - curr[k][i][j]));
            }
        }
    }
}

void updateBoundaryValues(double (*curr)[Nx][Ny], double (*next)[Nx][Ny], double (*buffer)[Nx][Ny],
                          double* delta, bool has_neighbour_above, bool has_neighbour_below){
    for (int i = 1; i < Nx - 1; i++){
        for (int j = 1; j < Ny - 1; j++){
            double x = Ox + i * Hx;
            double y = Oy + j * Hy;

            if (has_neighbour_above){
                int k = Nz - 1;
                double z = Oz + k * Hz;
                next[k][i][j] = multiplier * (
                        (curr[k][i + 1][j] + curr[k][i - 1][j]) / (Hx * Hx) +
                        (curr[k][i][j + 1] + curr[k][i][j - 1]) / (Hy * Hy) +
                        (buffer[1][i][j] + curr[k - 1][i][j]) / (Hz * Hz) -
                        rho(x, y, z)
                );

                *delta = max(*delta, fabs(next[k][i][j] - curr[k][i][j]));
            }

            if (has_neighbour_below){
                int k = 0;
                double z = Oz + k * Hz;
                next[k][i][j] = multiplier * (
                        (curr[k][i + 1][j] + curr[k][i - 1][j]) / (Hx * Hx) +
                        (curr[k][i][j + 1] + curr[k][i][j - 1]) / (Hy * Hy) +
                        (curr[k + 1][i][j] + buffer[0][i][j]) / (Hz * Hz) -
                        rho(x, y, z)
                );

                *delta = max(*delta, fabs(next[k][i][j] - curr[k][i][j]));
            }
        }
    }
}

void solve(){
    MPI_Comm comm1D;
    createLinearCommunicator(&comm1D);

    double (*curr)[Nx][Ny] = malloc(sizeof(double[Nx][Ny][Nz]));
    double (*next)[Nx][Ny];
    double (*buffer)[Nx][Ny] = malloc(sizeof(double[Nx][Ny][2]));
    double delta;

    bool has_neighbour_above = (rank != 0);
    bool has_neighbour_below = (rank != (size - 1));

    splitGrid();
    initGrid(curr, has_neighbour_above, has_neighbour_below);
    initBuffer(buffer);

    do {
        delta = 0;
        next = malloc(sizeof(double[Nx][Ny][Nz]));

        updateBoundaryValues(curr, next, buffer, &delta, has_neighbour_above, has_neighbour_below);

        MPI_Request request;

        exchangeBoundaries(curr, buffer, comm1D, &request);





        updateInnerValues(curr, next, &delta);

        MPI_Wait(&request, MPI_STATUS_IGNORE);

        MPI_Allreduce(
                MPI_IN_PLACE, &delta, 1, MPI_DOUBLE, MPI_MAX, comm1D
        );

        free(curr);
        curr = next;
    } while(delta >= EPSILON);

    free(curr);
    free(buffer);

    MPI_Comm_free(&comm1D);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    double beg = MPI_Wtime();

    solve();

    double end = MPI_Wtime();
    printf("%lf\n", end - beg);

    MPI_Finalize();
    return 0;
}
