[← All courses](https://github.com/ryana79/coursework-portfolio)　/　[Systems](https://github.com/ryana79/coursework-portfolio#systems)

# Operating Systems Design

**Rutgers CS 416 · Fall 2026 · Ryan Amir and Gian Cases**

Four C projects explore how an operating system shares the processor, translates addresses and stores files. The file system includes a test harness that runs without a kernel mount.

| Project | What to look for |
| --- | --- |
| 01 · [Systems fundamentals](foundations/) | A mutex protects a shared counter across four threads. Two smaller programs explore bitmaps and signal handling. |
| 02 · [User-level threads](threads/thread-worker.c) | A timer interrupts execution. The scheduler chooses the next runnable thread using preemptive shortest job first or a four-level feedback queue. |
| 03 · [Virtual memory](virtual-memory/my_vm.c) | A two-level page table maps 4 KiB pages. A 512-entry direct-mapped translation cache records hits and misses. |
| 04 · [RU File System](rufs/rufs.c) | Inode and block bitmaps track allocation. Files grow from direct to indirect blocks, and directory entries persist across remounts. |

## Try the file system

Use a C compiler and Make on macOS or Linux. The [self-test](rufs/selftest.c) calls the FUSE operations through a local stub. It recreates a file named `DISKFILE` in the working directory, so the commands below run it in a fresh temporary directory.

```sh
make -C rufs selftest
binary="$PWD/rufs/selftest"
(cd "$(mktemp -d)" && "$binary")
```

The checks cover nested directories, cross-block writes, indirect addressing, deletion, error handling and persistence. The portfolio version uses a standalone block adapter and layout headers in place of the course distribution. Its disk images are local to this demo. The original projects used Rutgers starter interfaces.

## Other builds

```sh
cc -pthread foundations/threads.c -o /tmp/cs416-counter
/tmp/cs416-counter 10000
cc foundations/bitops.c -o /tmp/cs416-bits
/tmp/cs416-bits
```

On Linux with GCC, glibc and 32-bit development libraries, build the two scheduler variants separately and the virtual memory library.

```sh
make -C threads SCHED=PSJF
make -C threads SCHED=MLFQ
make -C virtual-memory
```

The stack exercise depends on a specific 32-bit x86 signal frame and compiler layout. Treat it as a source example on other platforms.

[All coursework](../)
