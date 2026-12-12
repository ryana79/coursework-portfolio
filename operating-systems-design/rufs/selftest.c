/*
 * Local RUFS self-test (no real FUSE). Builds against fuse_stub.h and drives
 * the same fuse_operations table that the real mount path uses.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <assert.h>
#include <time.h>

#include "fuse_stub.h"

extern char diskfile_path[];

static const struct fuse_operations *g_ops = NULL;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
		tests_failed++; \
	} else { \
		printf("  ok: %s\n", msg); \
	} \
} while (0)

static int fill_count = 0;
static int filler_cb(void *buf, const char *name, const struct stat *st, off_t off)
{
	(void)buf; (void)st; (void)off;
	fill_count++;
	printf("    dirent: %s\n", name);
	return 0;
}

int fuse_main(int argc, char *argv[], const struct fuse_operations *op, void *user)
{
	struct fuse_conn_info conn;
	struct fuse_file_info fi;
	struct stat st;
	char buf[8192];
	char wbuf[4096];
	int rc, i, n;
	(void)argc;
	(void)argv;
	(void)user;

	g_ops = op;
	memset(&conn, 0, sizeof(conn));
	memset(&fi, 0, sizeof(fi));

	/* wipe any leftover disk from a previous run */
	unlink(diskfile_path);

	printf("== init / mkfs ==\n");
	op->init(&conn);

	printf("== getattr root ==\n");
	rc = op->getattr("/", &st);
	CHECK(rc == 0, "getattr(/) succeeds");
	CHECK(S_ISDIR(st.st_mode), "root is a directory");

	printf("== missing path ==\n");
	rc = op->getattr("/nope", &st);
	CHECK(rc == -ENOENT, "getattr missing -> -ENOENT");

	printf("== create + write + read (aligned) ==\n");
	rc = op->create("/file", 0644, &fi);
	CHECK(rc == 0, "create /file");
	for (i = 0; i < 16; i++) {
		memset(wbuf, 0x61 + i, 4096);
		n = op->write("/file", wbuf, 4096, (off_t)i * 4096, &fi);
		CHECK(n == 4096, "write 4K block");
	}
	rc = op->getattr("/file", &st);
	CHECK(rc == 0 && st.st_size == 16 * 4096, "file size after 16 writes");

	rc = op->open("/file", &fi);
	CHECK(rc == 0, "open /file");
	for (i = 0; i < 16; i++) {
		memset(buf, 0, 4096);
		n = op->read("/file", buf, 4096, (off_t)i * 4096, &fi);
		CHECK(n == 4096 && (unsigned char)buf[0] == (unsigned char)(0x61 + i),
		      "read back matching block");
	}

	printf("== unaligned write/read ==\n");
	rc = op->create("/ua", 0644, &fi);
	CHECK(rc == 0, "create /ua");
	memcpy(wbuf, "hello-unaligned-world!!", 23);
	n = op->write("/ua", wbuf, 23, 100, &fi);
	CHECK(n == 23, "unaligned write");
	memset(buf, 0, sizeof(buf));
	n = op->read("/ua", buf, 23, 100, &fi);
	CHECK(n == 23 && memcmp(buf, "hello-unaligned-world!!", 23) == 0,
	      "unaligned read matches");
	rc = op->getattr("/ua", &st);
	CHECK(rc == 0 && st.st_size == 123, "size covers hole+data");

	printf("== mkdir tree ==\n");
	rc = op->mkdir("/files", 0755);
	CHECK(rc == 0, "mkdir /files");
	rc = op->mkdir("/files", 0755);
	CHECK(rc == -EEXIST, "duplicate mkdir fails");
	for (i = 0; i < 100; i++) {
		char p[64];
		snprintf(p, sizeof(p), "/files/dir%d", i);
		rc = op->mkdir(p, 0755);
		if (rc != 0) {
			fprintf(stderr, "FAIL: mkdir %s -> %d\n", p, rc);
			tests_failed++;
			break;
		}
	}
	CHECK(i == 100, "100 subdirectories created");

	fill_count = 0;
	rc = op->readdir("/files", NULL, filler_cb, 0, &fi);
	CHECK(rc == 0 && fill_count >= 102, "readdir /files sees children + . ..");

	printf("== nested file ==\n");
	rc = op->create("/files/dir0/a.txt", 0644, &fi);
	CHECK(rc == 0, "create nested file");
	n = op->write("/files/dir0/a.txt", "abc", 3, 0, &fi);
	CHECK(n == 3, "write nested");
	memset(buf, 0, 8);
	n = op->read("/files/dir0/a.txt", buf, 3, 0, &fi);
	CHECK(n == 3 && memcmp(buf, "abc", 3) == 0, "read nested");

	printf("== large file via indirect pointers ==\n");
	rc = op->create("/big", 0644, &fi);
	CHECK(rc == 0, "create /big");
	/* 20 blocks > 16 direct => forces indirect */
	for (i = 0; i < 20; i++) {
		memset(wbuf, (char)(0x30 + (i % 10)), 4096);
		n = op->write("/big", wbuf, 4096, (off_t)i * 4096, &fi);
		CHECK(n == 4096, "indirect-range write");
	}
	memset(buf, 0, 4096);
	n = op->read("/big", buf, 4096, (off_t)19 * 4096, &fi);
	CHECK(n == 4096 && buf[0] == '9', "indirect-range read");

	printf("== unlink / rmdir ==\n");
	rc = op->unlink("/files/dir0/a.txt");
	CHECK(rc == 0, "unlink nested");
	rc = op->getattr("/files/dir0/a.txt", &st);
	CHECK(rc == -ENOENT, "unlinked file gone");
	rc = op->rmdir("/files/dir0");
	CHECK(rc == 0, "rmdir empty dir");
	rc = op->rmdir("/files");
	CHECK(rc == -ENOTEMPTY, "rmdir non-empty fails");
	rc = op->unlink("/file");
	CHECK(rc == 0, "unlink /file");
	rc = op->unlink("/ua");
	CHECK(rc == 0, "unlink /ua");
	rc = op->unlink("/big");
	CHECK(rc == 0, "unlink /big");

	printf("== recreate after unlink ==\n");
	rc = op->create("/file", 0644, &fi);
	CHECK(rc == 0, "recreate /file after unlink");

	printf("== destroy ==\n");
	op->destroy(NULL);

	/* remount persistence check */
	printf("== remount persistence ==\n");
	op->init(&conn);
	rc = op->getattr("/file", &st);
	CHECK(rc == 0, "file survives remount");
	rc = op->getattr("/files/dir1", &st);
	CHECK(rc == 0 && S_ISDIR(st.st_mode), "subdir survives remount");
	op->destroy(NULL);

	if (tests_failed == 0) {
		printf("\nALL SELFTESTS PASSED\n");
		return 0;
	}
	printf("\n%d CHECK(S) FAILED\n", tests_failed);
	return 1;
}
