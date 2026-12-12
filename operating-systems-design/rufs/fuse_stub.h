/* Minimal FUSE stubs so we can unit-test RUFS helpers on macOS without libfuse. */
#ifndef FUSE_STUB_H
#define FUSE_STUB_H

#include <sys/types.h>
#include <sys/stat.h>
#include <stdint.h>
#include <time.h>

struct fuse_conn_info {
	unsigned proto_major;
	unsigned proto_minor;
};

struct fuse_file_info {
	int flags;
	unsigned long fh;
};

typedef int (*fuse_fill_dir_t)(void *buf, const char *name,
			       const struct stat *stbuf, off_t off);

struct fuse_operations {
	void *(*init)(struct fuse_conn_info *conn);
	void (*destroy)(void *userdata);
	int (*getattr)(const char *path, struct stat *stbuf);
	int (*readdir)(const char *path, void *buf, fuse_fill_dir_t filler,
		       off_t offset, struct fuse_file_info *fi);
	int (*opendir)(const char *path, struct fuse_file_info *fi);
	int (*releasedir)(const char *path, struct fuse_file_info *fi);
	int (*mkdir)(const char *path, mode_t mode);
	int (*rmdir)(const char *path);
	int (*create)(const char *path, mode_t mode, struct fuse_file_info *fi);
	int (*open)(const char *path, struct fuse_file_info *fi);
	int (*read)(const char *path, char *buf, size_t size, off_t offset,
		    struct fuse_file_info *fi);
	int (*write)(const char *path, const char *buf, size_t size, off_t offset,
		     struct fuse_file_info *fi);
	int (*unlink)(const char *path);
	int (*truncate)(const char *path, off_t size);
	int (*flush)(const char *path, struct fuse_file_info *fi);
	int (*utimens)(const char *path, const struct timespec tv[2]);
	int (*release)(const char *path, struct fuse_file_info *fi);
};

/* Defined in selftest.c — drives the ops table directly. */
int fuse_main(int argc, char *argv[], const struct fuse_operations *op, void *user);

#endif
