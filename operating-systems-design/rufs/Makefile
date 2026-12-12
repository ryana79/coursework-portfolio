CC=gcc
CFLAGS=-g -Wall -D_FILE_OFFSET_BITS=64
LDFLAGS=-lfuse

OBJ=rufs.o block.o

%.o: %.c
	$(CC) -c $(CFLAGS) $< -o $@

rufs: $(OBJ)
	$(CC) $(OBJ) $(LDFLAGS) -o rufs

# Local helper/regression test without libfuse (macOS / any host)
selftest: rufs.c block.c selftest.c fuse_stub.h block.h rufs.h
	$(CC) $(CFLAGS) -DRUFS_SELFTEST rufs.c block.c selftest.c -o selftest

.PHONY: clean
clean:
	rm -f *.o rufs selftest DISKFILE
