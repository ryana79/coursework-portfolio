// Standalone portfolio adapter for the project's block device API.
#include "block.h"
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>

static FILE *image;
static void fail(const char *op) {
    perror(op);
    exit(EXIT_FAILURE);
}

void dev_init(const char *path) {
    image = fopen(path, "w+bx");
    if (!image || fseek(image, 32L * 1024 * 1024 - 1, SEEK_SET) ||
        fputc(0, image) == EOF) fail("create image");
}
int dev_open(const char *path) {
    image = fopen(path, "r+b");
    if (!image && errno != ENOENT) fail("open image");
    return image ? 0 : -1;
}
void dev_close(void) {
    if (image && fclose(image)) fail("close image");
    image = NULL;
}
static void seek_block(int index) {
    if (index < 0 || index >= 8192) {
        errno = EINVAL;
        fail("block outside image");
    }
    if (fseek(image, (long)index * BLOCK_SIZE, SEEK_SET)) fail("seek");
}
int bio_read(int index, void *dst) {
    seek_block(index);
    if (fread(dst, 1, BLOCK_SIZE, image) != BLOCK_SIZE) fail("read block");
    return BLOCK_SIZE;
}
int bio_write(int index, const void *src) {
    seek_block(index);
    if (fwrite(src, 1, BLOCK_SIZE, image) != BLOCK_SIZE) fail("write block");
    return BLOCK_SIZE;
}
