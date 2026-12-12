// File:	worker_t.h

// List all group member's name: Ryan Amir, Gian Cases

#ifndef WORKER_T_H
#define WORKER_T_H

#define _GNU_SOURCE

/* To use Linux pthread Library in Benchmark, you have to comment the USE_WORKERS macro */
#define USE_WORKERS 1

/* include lib header files that you need here: */
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <ucontext.h>

typedef uint worker_t;

/* Timer tick, in milliseconds. The grader changes this.
   10 means the running thread can be switched out every 10ms. */
#ifndef QUANTUM
#define QUANTUM 10
#endif

/* MLFQ rule 5. After this many quanta, every thread goes back to the top queue.
   This is S in the textbook. */
#ifndef MLFQ_S
#define MLFQ_S 40
#endif

/* 0 is highest. MLFQ only; PSJF ignores it. */
#define MLFQ_LEVELS 4

typedef enum {
	READY = 0,
	RUNNING,
	BLOCKED,
	FINISHED
} thread_state;

typedef struct TCB {
	worker_t tid;
	thread_state status;
	ucontext_t context;
	void *stack;
	int priority;
	int elapsed;          /* quanta this thread has run (PSJF) */
	int quanta_used;      /* quanta spent at the current MLFQ level */
	int nswitch;          /* times this thread was dispatched */
	int started;          /* 1 after the scheduler runs it once */
	long long arrive_us;
	void *retval;
	void *(*func)(void *);
	void *arg;
	struct TCB *joiner;   /* thread blocked in worker_join on us */
	struct TCB *next;
} tcb;

/* mutex struct definition */
typedef struct worker_mutex_t {
	volatile int locked;  /* 0 free, 1 taken. test-and-set target */
	int init;
	tcb *owner;
	tcb *wait_head;
	tcb *wait_tail;
} worker_mutex_t;

/* define your data structures here: */
// Feel free to add your own auxiliary data structures (linked list or queue etc...)

typedef struct {
	tcb *head;
	tcb *tail;
} tqueue;


/* Function Declarations: */

/* create a new thread */
int worker_create(worker_t * thread, pthread_attr_t * attr, void
    *(*function)(void*), void * arg);

/* give CPU pocession to other user level worker threads voluntarily */
int worker_yield();

/* terminate a thread */
void worker_exit(void *value_ptr);

/* wait for thread termination */
int worker_join(worker_t thread, void **value_ptr);

/* initial the mutex lock */
int worker_mutex_init(worker_mutex_t *mutex, const pthread_mutexattr_t
    *mutexattr);

/* aquire the mutex lock */
int worker_mutex_lock(worker_mutex_t *mutex);

/* release the mutex lock */
int worker_mutex_unlock(worker_mutex_t *mutex);

/* destroy the mutex */
int worker_mutex_destroy(worker_mutex_t *mutex);


/* Function to print global statistics. Do not modify this function.*/
void print_app_stats(void);

#ifdef USE_WORKERS
#define pthread_t worker_t
#define pthread_mutex_t worker_mutex_t
#define pthread_create worker_create
#define pthread_exit worker_exit
#define pthread_join worker_join
#define pthread_mutex_init worker_mutex_init
#define pthread_mutex_lock worker_mutex_lock
#define pthread_mutex_unlock worker_mutex_unlock
#define pthread_mutex_destroy worker_mutex_destroy
#endif

#endif
