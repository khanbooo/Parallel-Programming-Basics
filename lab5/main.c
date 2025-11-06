#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>
#include <pthread.h>
#include <limits.h>

#define TAG_SIGNAL 11
#define TAG_SHARING 111

int SIGNAL_STOP = 10000;
int SIGNAL_SHARE = 10001;

int iterations = 3;
int num_of_tasks = 50;

int size;
int rank;

pthread_mutex_t mutex;
int tasks_left;
int* tasks;

void* balance(void* _) {
    int* tasks_to_share = malloc(num_of_tasks * sizeof(int));

    while (1) {
        MPI_Status status;
        int signal;

        MPI_Recv(&signal, 1, MPI_INT, MPI_ANY_SOURCE, TAG_SIGNAL, MPI_COMM_WORLD, &status);

        if (signal == SIGNAL_STOP) {
            break;
        }

        if (signal != SIGNAL_SHARE) {
            continue;
        }

        pthread_mutex_lock(&mutex);
        
        int amount_to_share = (int)((double)tasks_left / 2);

        if (amount_to_share != 0) {
            tasks_left = tasks_left - amount_to_share;
            memcpy(tasks_to_share, tasks + tasks_left, amount_to_share * sizeof(int));
        }

        pthread_mutex_unlock(&mutex);

        MPI_Send((amount_to_share == 0) ? NULL : tasks_to_share, amount_to_share, MPI_INT, status.MPI_SOURCE, TAG_SHARING, MPI_COMM_WORLD);
    }

    free(tasks_to_share);
    return NULL;
}

double doTask() {
    pthread_mutex_lock(&mutex);
    int value = tasks[--tasks_left];
    pthread_mutex_unlock(&mutex);

    double res = 0;
    for (int i = 0; i < value; ++i) {
        res += sqrt(i) * sqrt(i);
    }

    return res;
}

void askForTasks() {
    MPI_Status status;

    int shift = rand() % size;
    for (int i = 0; i < size; ++i) {
        int whoToAsk = (i + shift) % size;
        if (whoToAsk == rank) continue;

        MPI_Send(&SIGNAL_SHARE, 1, MPI_INT, whoToAsk, TAG_SIGNAL, MPI_COMM_WORLD);

        MPI_Recv(tasks, num_of_tasks, MPI_INT, whoToAsk, TAG_SHARING, MPI_COMM_WORLD, &status);

        int count;
        MPI_Get_count(&status, MPI_INT, &count);
        if (count) {
            pthread_mutex_lock(&mutex);
            tasks_left = count;
            pthread_mutex_unlock(&mutex);
            break;
        }
    }
}

void doTaskIteration() {
    for (int j = 0; j < iterations; ++j) {
        pthread_mutex_lock(&mutex);
        for (int i = 0; i < num_of_tasks; ++i) {
            tasks[tasks_left++] = rand() % 100 + 1;
        }
        pthread_mutex_unlock(&mutex);

        while (1) {
            while (tasks_left) {
                double taskResult = doTask();
            }
            askForTasks();

            if (!tasks_left) {
                break;
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    MPI_Send(&SIGNAL_STOP, 1, MPI_INT, rank, TAG_SIGNAL, MPI_COMM_WORLD);
}

int main(int argc, char** argv) {

    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided != MPI_THREAD_MULTIPLE) {
        return 1;
    }

    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    tasks = (int *)malloc(num_of_tasks * sizeof(int));
    tasks_left = 0;
    pthread_mutex_init(&mutex, NULL);

    double begin = MPI_Wtime();

    pthread_t balancing_thread;
    pthread_create(&balancing_thread,NULL,&balance,NULL);

    doTaskIteration();

    pthread_join(balancing_thread,NULL);

    double end = MPI_Wtime();
    printf("%d: %f\n", rank, end - begin);

    free(tasks);
    MPI_Finalize();
    return 0;
}
