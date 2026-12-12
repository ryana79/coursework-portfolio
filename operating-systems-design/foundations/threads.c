/*
* Names: Ryan Amir, Gian Cases
* Course: CS 416 Operating Systems Design
*/
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>

pthread_t t1, t2, t3, t4;
pthread_mutex_t mutex;
int x = 0;
int loop = 10000;

/* Counter Incrementer function:
 * This is the function that each thread will run which
 * increments the shared counter x by LOOP times.
 *
 * Your job is to implement the incrementing of x
 * such that update to the counter is sychronized across threads.
 *
 */
void *add_counter(void *arg) {

    int i;

    /* Add thread synchronizaiton logic in this function */

    for(i = 0; i < loop; i++){
        pthread_mutex_lock(&mutex);
        x = x + 1;
        pthread_mutex_unlock(&mutex);
    }

    return NULL;
}


/* Main function:
 * This is the main function that will run.
 *
 * Your job is to create four threads and have them
 * run the add_counter function().
 */
int main(int argc, char *argv[]) {

    char *end;
    long parsed;

    if(argc != 2){
        printf("Bad Usage: Must pass in a integer\n");
        exit(1);
    }

    errno = 0;
    parsed = strtol(argv[1], &end, 10);
    if (*end != '\0' || end == argv[1] || errno == ERANGE ||
        parsed > (long)INT_MAX / 4 || parsed < (long)INT_MIN / 4) {
        printf("Bad Usage: Must pass in a integer\n");
        exit(1);
    }
    loop = (int)parsed;

    printf("Going to run four threads to increment x up to %d\n", 4 * loop);

    /* Implement Code Here */
    /* Initialize mutex */
    if (pthread_mutex_init(&mutex, NULL) != 0) {
        perror("pthread_mutex_init");
        exit(1);
    }

    /* Create threads */
    if (pthread_create(&t1, NULL, add_counter, NULL) != 0 ||
        pthread_create(&t2, NULL, add_counter, NULL) != 0 ||
        pthread_create(&t3, NULL, add_counter, NULL) != 0 ||
        pthread_create(&t4, NULL, add_counter, NULL) != 0) {
        perror("pthread_create");
        exit(1);
    }

    /* Make sure to join the threads */
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    pthread_join(t4, NULL);

    /* Clean up mutex */
    pthread_mutex_destroy(&mutex);

    printf("The final value of x is %d\n", x);

    return 0;
}
