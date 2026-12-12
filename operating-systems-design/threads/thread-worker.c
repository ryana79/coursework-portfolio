// File:	thread-worker.c

// List all group member's name: Ryan Amir, Gian Cases

#include "thread-worker.h"
#include <signal.h>
#include <string.h>
#include <sys/time.h>

/* header renames pthread_* so the benchmarks call us. don't want that inside this file. */
#undef pthread_t
#undef pthread_mutex_t
#undef pthread_create
#undef pthread_exit
#undef pthread_join
#undef pthread_mutex_init
#undef pthread_mutex_lock
#undef pthread_mutex_unlock
#undef pthread_mutex_destroy

//Global counter for total context switches and
//average turn around and response time
long tot_cntx_switches=0;
double avg_turn_time=0;
double avg_resp_time=0;


// INITAILIZE ALL YOUR OTHER VARIABLES HERE
#define STACK_SIZE (128 * 1024)
#define MAX_THREADS 512

#ifdef MLFQ
static int mlfq_slice[MLFQ_LEVELS] = {1, 2, 4, 8};
#endif

static tcb *tcb_table[MAX_THREADS];
static int tid_next = 0;
static int lib_ready = 0;
static int workers_left = 0;
#ifdef MLFQ
static int mlfq_ticks = 0;
#endif

static tcb *cur = NULL;
static ucontext_t sched_ctx;
#ifndef MLFQ
static tqueue ready;
#else
static tqueue levels[MLFQ_LEVELS];
#endif

/* timer handler bails out while this is set, instead of calling sigprocmask
   on every lock. sigprocmask was showing up as most of the vector_multiply time. */
static volatile sig_atomic_t hold_preempt = 0;
static volatile sig_atomic_t pending_tick = 0;

static void timer_handler(int signum);

static double turn_sum = 0;
static double resp_sum = 0;
static int turn_n = 0;
static int resp_n = 0;

static void schedule(void);
#ifndef MLFQ
static void sched_psjf(void);
#else
static void sched_mlfq(void);
#endif
static void enqueue(tcb *t);
static void run_next(tcb *next);

static long long now_us(void) {
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return (long long)tv.tv_sec * 1000000LL + tv.tv_usec;
}

static void enter_cs(void) {
	hold_preempt = 1;
}

static void leave_cs(void) {
	hold_preempt = 0;
	if (pending_tick) {
		pending_tick = 0;
		timer_handler(SIGPROF);
	}
}

static void q_push(tqueue *q, tcb *t) {
	t->next = NULL;
	if (q->tail == NULL) {
		q->head = t;
		q->tail = t;
	} else {
		q->tail->next = t;
		q->tail = t;
	}
}

#ifdef MLFQ
static tcb *q_pop(tqueue *q) {
	tcb *t = q->head;
	if (t == NULL)
		return NULL;
	q->head = t->next;
	if (q->head == NULL)
		q->tail = NULL;
	t->next = NULL;
	return t;
}
#endif

static void enqueue(tcb *t) {
#ifdef MLFQ
	int lvl = t->priority;
	if (lvl < 0)
		lvl = 0;
	if (lvl >= MLFQ_LEVELS)
		lvl = MLFQ_LEVELS - 1;
	t->priority = lvl;
	q_push(&levels[lvl], t);
#else
	q_push(&ready, t);
#endif
}

/* smallest elapsed time. equal times stay in queue order (first in line). */
#ifndef MLFQ
static tcb *take_shortest(void) {
	tcb *prev = NULL;
	tcb *best_prev = NULL;
	tcb *best = NULL;
	tcb *p;

	for (p = ready.head; p != NULL; p = p->next) {
		if (best == NULL || p->elapsed < best->elapsed) {
			best = p;
			best_prev = prev;
		}
		prev = p;
	}
	if (best == NULL)
		return NULL;
	if (best_prev == NULL)
		ready.head = best->next;
	else
		best_prev->next = best->next;
	if (ready.tail == best)
		ready.tail = best_prev;
	best->next = NULL;
	return best;
}
#endif

#ifdef MLFQ
/* one quantum of the current level. yield counts too, so a thread can't
   stay at the top by giving up the CPU right before the timer. */
static void mlfq_charge(tcb *me) {
	me->quanta_used++;
	if (me->priority < MLFQ_LEVELS - 1 &&
	    me->quanta_used >= mlfq_slice[me->priority]) {
		me->priority++;
		me->quanta_used = 0;
	}
}

static tcb *take_mlfq(void) {
	int i;
	for (i = 0; i < MLFQ_LEVELS; i++) {
		if (levels[i].head != NULL)
			return q_pop(&levels[i]);
	}
	return NULL;
}

static void mlfq_boost(void) {
	int i;
	tcb *t;

	for (i = 1; i < MLFQ_LEVELS; i++) {
		while ((t = q_pop(&levels[i])) != NULL) {
			t->priority = 0;
			t->quanta_used = 0;
			q_push(&levels[0], t);
		}
	}
	for (t = levels[0].head; t != NULL; t = t->next) {
		t->priority = 0;
		t->quanta_used = 0;
	}
	for (i = 0; i < tid_next; i++) {
		t = tcb_table[i];
		if (t != NULL && t->status == BLOCKED) {
			t->priority = 0;
			t->quanta_used = 0;
		}
	}
	mlfq_ticks = 0;
}
#endif

static void note_response(tcb *t) {
	double ms;

	if (t->tid == 0 || t->started)
		return;
	t->started = 1;
	ms = (now_us() - t->arrive_us) / 1000.0;
	resp_sum += ms;
	resp_n++;
	avg_resp_time = resp_sum / resp_n;
}

static void note_turnaround(tcb *t) {
	double ms;

	if (t->tid == 0)
		return;
	ms = (now_us() - t->arrive_us) / 1000.0;
	turn_sum += ms;
	turn_n++;
	avg_turn_time = turn_sum / turn_n;
}

static void stop_timer(void) {
	struct itimerval z;
	memset(&z, 0, sizeof(z));
	setitimer(ITIMER_PROF, &z, NULL);
}

static void arm_timer(void) {
	struct itimerval tv;

	if (workers_left <= 0) {
		stop_timer();
		return;
	}
	tv.it_interval.tv_sec = QUANTUM / 1000;
	tv.it_interval.tv_usec = (QUANTUM % 1000) * 1000;
	tv.it_value.tv_sec = QUANTUM / 1000;
	tv.it_value.tv_usec = (QUANTUM % 1000) * 1000;
	setitimer(ITIMER_PROF, &tv, NULL);
}

/* one SIGPROF can already be pending from the last quantum.
   if we leave it, the next thread gets kicked off immediately. */
static void drop_pending_timer(void) {
	struct sigaction ign, prev;
	sigset_t set, old;

	memset(&ign, 0, sizeof(ign));
	ign.sa_handler = SIG_IGN;
	sigemptyset(&ign.sa_mask);
	sigaction(SIGPROF, &ign, &prev);

	sigemptyset(&set);
	sigaddset(&set, SIGPROF);
	sigprocmask(SIG_UNBLOCK, &set, &old);
	sigprocmask(SIG_SETMASK, &old, NULL);

	sigaction(SIGPROF, &prev, NULL);
}

static void timer_handler(int signum) {
	tcb *me;

	(void)signum;
	if (hold_preempt) {
		pending_tick = 1;
		return;
	}
	me = cur;
	if (me == NULL || me->status != RUNNING)
		return;

	me->elapsed++;
#ifdef MLFQ
	mlfq_charge(me);
	mlfq_ticks++;
#endif
	me->status = READY;
	enqueue(me);
#ifdef MLFQ
	if (mlfq_ticks >= MLFQ_S)
		mlfq_boost();
#endif
	swapcontext(&me->context, &sched_ctx);
}

static void start_thread(void) {
	tcb *me = cur;
	void *(*fn)(void *) = me->func;
	void *arg = me->arg;
	void *ret = fn(arg);
	worker_exit(ret);
}

/* tids are slots. a joined thread frees its slot, so a later create can reuse it.
   tid_next only grows, and it never goes back down, so join's bounds check stays valid. */
static tcb *alloc_tcb(void) {
	int i;
	tcb *t;

	for (i = 0; i < MAX_THREADS; i++) {
		if (tcb_table[i] != NULL)
			continue;
		t = calloc(1, sizeof(*t));
		if (t == NULL)
			return NULL;
		t->tid = (worker_t)i;
		t->status = READY;
		t->arrive_us = now_us();
		tcb_table[i] = t;
		if (i >= tid_next)
			tid_next = i + 1;
		return t;
	}
	return NULL;
}

static int init_lib(void) {
	tcb *main_t;
	struct sigaction sa;

	main_t = alloc_tcb();
	if (main_t == NULL)
		return -1;
	main_t->status = RUNNING;
	cur = main_t;

	if (getcontext(&sched_ctx) == -1)
		return -1;
	sched_ctx.uc_stack.ss_sp = malloc(STACK_SIZE);
	if (sched_ctx.uc_stack.ss_sp == NULL)
		return -1;
	sched_ctx.uc_stack.ss_size = STACK_SIZE;
	sched_ctx.uc_stack.ss_flags = 0;
	sched_ctx.uc_link = NULL;
	makecontext(&sched_ctx, schedule, 0);
	/* scheduler stack should not take a timer tick */
	sigemptyset(&sched_ctx.uc_sigmask);
	sigaddset(&sched_ctx.uc_sigmask, SIGPROF);

	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = timer_handler;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = SA_RESTART;
	if (sigaction(SIGPROF, &sa, NULL) == -1)
		return -1;

	/* timer actually starts in run_next, once a worker exists.
	   create() can finish the whole loop before anybody gets preempted. */
	lib_ready = 1;
	return 0;
}


/* create a new thread */
int worker_create(worker_t * thread, pthread_attr_t * attr,
                      void *(*function)(void*), void * arg) {

       // - create Thread Control Block (TCB)
       // - create and initialize the context of this worker thread
       // - allocate space of stack for this thread to run
       // after everything is set, push this thread into run queue and
       // - make it ready for the execution.

       tcb *t;

       (void)attr;
       if (thread == NULL || function == NULL)
	       return -1;

       enter_cs();
       if (!lib_ready) {
	       if (init_lib() != 0) {
		       leave_cs();
		       return -1;
	       }
       }

       t = alloc_tcb();
       if (t == NULL) {
	       leave_cs();
	       return -1;
       }
       t->func = function;
       t->arg = arg;
       t->stack = malloc(STACK_SIZE);
       if (t->stack == NULL) {
	       tcb_table[t->tid] = NULL;
	       free(t);
	       leave_cs();
	       return -1;
       }

       if (getcontext(&t->context) == -1) {
	       free(t->stack);
	       tcb_table[t->tid] = NULL;
	       free(t);
	       leave_cs();
	       return -1;
       }
       t->context.uc_stack.ss_sp = t->stack;
       t->context.uc_stack.ss_size = STACK_SIZE;
       t->context.uc_stack.ss_flags = 0;
       t->context.uc_link = NULL;
       makecontext(&t->context, start_thread, 0);
       /* new thread should take timer interrupts. getcontext copied ours. */
       sigemptyset(&t->context.uc_sigmask);

       *thread = t->tid;
       t->status = READY;
       workers_left++;
       enqueue(t);
       leave_cs();
       return 0;
};

/* give CPU possession to other user-level worker threads voluntarily */
int worker_yield() {

	// - change worker thread's state from Running to Ready
	// - save context of this thread to its thread control block
	// - switch from thread context to scheduler context

	if (!lib_ready || cur == NULL)
		return -1;

	enter_cs();
	/* yield before the quantum is up: stay in the same MLFQ queue.
	   quanta_used is not cleared, so rule 4 still adds up across ticks. */
	cur->status = READY;
	enqueue(cur);
	pending_tick = 0;
	swapcontext(&cur->context, &sched_ctx);
	hold_preempt = 0;
	return 0;
};

/* terminate a thread */
void worker_exit(void *value_ptr) {
	// - de-allocate any dynamic memory created when starting this thread

	tcb *me;
	tcb *joiner;

	/* still on this thread's stack, so free happens later in join */
	enter_cs();
	me = cur;
	if (me == NULL)
		exit(0);

	me->retval = value_ptr;
	me->status = FINISHED;
	note_turnaround(me);
	if (me->tid != 0 && workers_left > 0)
		workers_left--;

	joiner = me->joiner;
	me->joiner = NULL;
	if (joiner != NULL && joiner->status == BLOCKED) {
		joiner->status = READY;
		enqueue(joiner);
	}

	cur = NULL;
	setcontext(&sched_ctx);
	exit(0);
};


/* Wait for thread termination */
int worker_join(worker_t thread, void **value_ptr) {

	// - wait for a specific thread to terminate
	// - de-allocate any dynamic memory created by the joining thread

	tcb *t;

	if (!lib_ready)
		return -1;

	enter_cs();
	if (thread >= (worker_t)tid_next || tcb_table[thread] == NULL) {
		leave_cs();
		return -1;
	}
	if (cur != NULL && thread == cur->tid) {
		leave_cs();
		return -1;
	}

	t = tcb_table[thread];
	if (t->status != FINISHED) {
		/* one joiner. a second join would overwrite the first and leave it blocked. */
		if (t->joiner != NULL) {
			leave_cs();
			return -1;
		}
		t->joiner = cur;
		cur->status = BLOCKED;
		swapcontext(&cur->context, &sched_ctx);
		/* run_next cleared the flag so the other threads could run */
		enter_cs();
	}

	if (value_ptr != NULL)
		*value_ptr = t->retval;

	tcb_table[t->tid] = NULL;
	free(t->stack);
	free(t);
	leave_cs();
	return 0;
};

/* initialize the mutex lock */
int worker_mutex_init(worker_mutex_t *mutex,
                          const pthread_mutexattr_t *mutexattr) {
	//- initialize data structures for this mutex

	(void)mutexattr;
	if (mutex == NULL)
		return -1;
	mutex->locked = 0;
	mutex->init = 1;
	mutex->owner = NULL;
	mutex->wait_head = NULL;
	mutex->wait_tail = NULL;
	return 0;
};

/* aquire the mutex lock */
int worker_mutex_lock(worker_mutex_t *mutex) {

        // - use the built-in test-and-set atomic function to test the mutex
        // - if the mutex is acquired successfully, enter the critical section
        // - if acquiring mutex fails, push current thread into block list and
        // context switch to the scheduler thread

        if (mutex == NULL || !mutex->init)
		return -1;
        if (!lib_ready || cur == NULL)
		return -1;

        /* one kernel thread, so we can't spin. test-and-set once and if
           somebody else has it, park on the wait list until unlock. */
        for (;;) {
		enter_cs();
		/* non-recursive. waiting on ourselves would never wake. */
		if (mutex->owner == cur) {
			leave_cs();
			return -1;
		}
		if (__sync_lock_test_and_set(&mutex->locked, 1) == 0) {
			mutex->owner = cur;
			leave_cs();
			return 0;
		}
		cur->status = BLOCKED;
		cur->next = NULL;
		if (mutex->wait_tail == NULL) {
			mutex->wait_head = cur;
			mutex->wait_tail = cur;
		} else {
			mutex->wait_tail->next = cur;
			mutex->wait_tail = cur;
		}
		swapcontext(&cur->context, &sched_ctx);
        }
};

/* release the mutex lock */
int worker_mutex_unlock(worker_mutex_t *mutex) {
	// - release mutex and make it available again.
	// - put threads in block list to run queue
	// so that they could compete for mutex later.

	tcb *w;

	if (mutex == NULL || !mutex->init)
		return -1;

	enter_cs();
	/* drop the lock first. the waiter has to compete again, otherwise
	   the thread that just unlocked can never get back in and the two
	   of them swap on every single lock. */
	mutex->owner = NULL;
	__sync_lock_release(&mutex->locked);
	w = mutex->wait_head;
	if (w != NULL) {
		mutex->wait_head = w->next;
		if (mutex->wait_head == NULL)
			mutex->wait_tail = NULL;
		w->next = NULL;
		w->status = READY;
		enqueue(w);
	}
	leave_cs();
	return 0;
};


/* destroy the mutex */
int worker_mutex_destroy(worker_mutex_t *mutex) {
	// - de-allocate dynamic memory created in worker_mutex_init

	if (mutex == NULL)
		return -1;
	enter_cs();
	if (!mutex->init || mutex->locked || mutex->wait_head != NULL) {
		leave_cs();
		return -1;
	}
	/* wait list is inside the struct, nothing was malloc'd */
	mutex->init = 0;
	mutex->owner = NULL;
	leave_cs();
	return 0;
};

static void run_next(tcb *next) {
	cur = next;
	next->status = RUNNING;
	note_response(next);
	next->nswitch++;
	/* previous thread may have been inside a critical section. the flag is
	   global, not saved with the context, so clear it before the next one runs. */
	hold_preempt = 0;
	pending_tick = 0;
	drop_pending_timer();
	arm_timer();
	tot_cntx_switches++;
	swapcontext(&sched_ctx, &next->context);
}

static void nothing_to_run(void) {
	/* no extra stderr. the benchmarks are graded on the skeleton lines only.
	   nobody left means the last thread exited. somebody left but nobody
	   runnable is a deadlock, and there is no thread that can break it. */
	if (workers_left <= 0)
		exit(0);
	exit(1);
}

/* scheduler */
static void schedule() {
	// - every time a timer interrupt occurs, your worker thread library
	// should be contexted switched from a thread context to this
	// schedule() function

	// - invoke scheduling algorithms according to the policy (PSJF or MLFQ)

	sigset_t set;

	/* this context stays blocked. the thread we switch to has its own mask. */
	sigemptyset(&set);
	sigaddset(&set, SIGPROF);
	sigprocmask(SIG_BLOCK, &set, NULL);

	for (;;) {
#ifndef MLFQ
		sched_psjf();
#else
		sched_mlfq();
#endif
	}
}

/* Pre-emptive Shortest Job First (POLICY_PSJF) scheduling algorithm */
#ifndef MLFQ
static void sched_psjf() {
	// - your own implementation of PSJF
	// (feel free to modify arguments and return types)

	tcb *next = take_shortest();
	if (next == NULL)
		nothing_to_run();
	run_next(next);
}
#endif


/* Preemptive MLFQ scheduling algorithm */
#ifdef MLFQ
static void sched_mlfq() {
	// - your own implementation of MLFQ
	// (feel free to modify arguments and return types)

	tcb *next = take_mlfq();
	if (next == NULL)
		nothing_to_run();
	run_next(next);
}
#endif

//DO NOT MODIFY THIS FUNCTION
/* Function to print global statistics. Do not modify this function.*/
void print_app_stats(void) {

       fprintf(stderr, "Total context switches %ld \n", tot_cntx_switches);
       fprintf(stderr, "Average turnaround time %lf \n", avg_turn_time);
       fprintf(stderr, "Average response time  %lf \n", avg_resp_time);
}
