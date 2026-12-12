/*
* Names: Ryan Amir, Gian Cases
* Course: CS 416 Operating Systems Design
*
* Build: gcc -m32 -g -O0 stack.c -o stack
*/
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

/* &signalno + 15 is saved eip (checked in gdb). movb $0x58,(%eax) is 3 bytes. */
#define EIP_WORD_OFFSET 15
#define FAULTING_INSN_LEN 3

/* Part 1 - Step 1 and 2: Do your tricks here
 * Your goal must be to change the stack frame of caller (main function)
 * such that you get to the line after "read_only_string[0] = 'X';"
 */
void signal_handle(int signalno) {

    printf("Handling segmentation fault!\n");

    /* Step 2: Handle segmentation fault and change the stack */
    int *ret_addr_loc = (int *)((&signalno) + EIP_WORD_OFFSET);
    *ret_addr_loc += FAULTING_INSN_LEN;
}

int main(int argc, char *argv[]) {

    char *read_only_string = "This text cannot be modified.";

    /* Step 1: Register signal handler first*/
    signal(SIGSEGV, signal_handle);

    read_only_string[0] = 'X';

    printf("Your stack manipulation worked !!!\n");

    return 0;
}
