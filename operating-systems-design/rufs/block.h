#pragma once
enum { BLOCK_SIZE = 4096 };
void dev_init(const char *path);
int dev_open(const char *path);
void dev_close(void);
int bio_read(int index, void *dst);
int bio_write(int index, const void *src);
