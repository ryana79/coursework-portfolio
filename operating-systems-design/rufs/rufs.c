// List all group member's name: Ryan Amir, Gian Cases

#define FUSE_USE_VERSION 26

#ifdef RUFS_SELFTEST
#include "fuse_stub.h"
#else
#include <fuse.h>
#endif
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include <sys/time.h>
#include <libgen.h>
#include <limits.h>
#include <stdint.h>
#include <time.h>

#include "block.h"
#include "rufs.h"

char diskfile_path[PATH_MAX];

/* in-memory copy of the on-disk superblock */
static struct superblock *sb = NULL;

int get_avail_ino(void);
int get_avail_blkno(void);
int readi(uint16_t ino, struct inode *inode);
int writei(uint16_t ino, struct inode *inode);

#define ROOT_INO 0
#define DIRECT_PTRS 16
#define INDIRECT_PTRS 8
#define PTRS_PER_BLOCK ((int)(BLOCK_SIZE / sizeof(int)))

/* how many inodes / dirents fit in one disk block */
static int inodes_per_blk(void)
{
	return (int)(BLOCK_SIZE / sizeof(struct inode));
}

static int dirents_per_blk(void)
{
	return (int)(BLOCK_SIZE / sizeof(struct dirent));
}

static int inode_blk_count(void)
{
	int ipb = inodes_per_blk();
	return (MAX_INUM + ipb - 1) / ipb;
}

/* total usable data blocks given our 32MB disk layout */
static int usable_dnum(void)
{
	int total = (32 * 1024 * 1024) / BLOCK_SIZE;
	int d_start = 3 + inode_blk_count();
	int n = total - d_start;
	if (n > MAX_DNUM)
		n = MAX_DNUM;
	if (n < 0)
		n = 0;
	return n;
}

static void zero_inode_ptrs(struct inode *node)
{
	int i;
	for (i = 0; i < DIRECT_PTRS; i++)
		node->direct_ptr[i] = -1;
	for (i = 0; i < INDIRECT_PTRS; i++)
		node->indirect_ptr[i] = -1;
}

/* map a logical file block index -> absolute disk block, optionally allocate */
static int map_file_block(struct inode *node, int logical, int alloc)
{
	char block[BLOCK_SIZE];
	int *ptrs;
	int abs_blk;
	int slot;
	int off;
	int i;

	if (logical < 0)
		return -1;

	/* first 16 are direct */
	if (logical < DIRECT_PTRS) {
		if (node->direct_ptr[logical] >= 0)
			return node->direct_ptr[logical];
		if (!alloc)
			return -1;
		abs_blk = get_avail_blkno();
		if (abs_blk < 0)
			return -1;
		memset(block, 0, BLOCK_SIZE);
		bio_write(abs_blk, block);
		node->direct_ptr[logical] = abs_blk;
		return abs_blk;
	}

	/* single-level indirect */
	logical -= DIRECT_PTRS;
	slot = logical / PTRS_PER_BLOCK;
	off = logical % PTRS_PER_BLOCK;
	if (slot >= INDIRECT_PTRS)
		return -1;

	if (node->indirect_ptr[slot] < 0) {
		if (!alloc)
			return -1;
		abs_blk = get_avail_blkno();
		if (abs_blk < 0)
			return -1;
		memset(block, 0, BLOCK_SIZE);
		/* mark every pointer unused */
		ptrs = (int *)block;
		for (i = 0; i < PTRS_PER_BLOCK; i++)
			ptrs[i] = -1;
		bio_write(abs_blk, block);
		node->indirect_ptr[slot] = abs_blk;
	}

	bio_read(node->indirect_ptr[slot], block);
	ptrs = (int *)block;
	if (ptrs[off] >= 0)
		return ptrs[off];
	if (!alloc)
		return -1;

	abs_blk = get_avail_blkno();
	if (abs_blk < 0)
		return -1;
	{
		char z[BLOCK_SIZE];
		memset(z, 0, BLOCK_SIZE);
		bio_write(abs_blk, z);
	}
	ptrs[off] = abs_blk;
	bio_write(node->indirect_ptr[slot], block);
	return abs_blk;
}

/* free every data/indirect block owned by an inode and clear its pointers */
static void free_inode_blocks(struct inode *node)
{
	char block[BLOCK_SIZE];
	char bitmap[BLOCK_SIZE];
	int *ptrs;
	int i, j;
	int bit;

	bio_read(sb->d_bitmap_blk, bitmap);

	for (i = 0; i < DIRECT_PTRS; i++) {
		if (node->direct_ptr[i] >= 0) {
			bit = node->direct_ptr[i] - (int)sb->d_start_blk;
			if (bit >= 0 && bit < (int)sb->max_dnum)
				unset_bitmap((bitmap_t)bitmap, bit);
			node->direct_ptr[i] = -1;
		}
	}

	for (i = 0; i < INDIRECT_PTRS; i++) {
		if (node->indirect_ptr[i] < 0)
			continue;
		bio_read(node->indirect_ptr[i], block);
		ptrs = (int *)block;
		for (j = 0; j < PTRS_PER_BLOCK; j++) {
			if (ptrs[j] >= 0) {
				bit = ptrs[j] - (int)sb->d_start_blk;
				if (bit >= 0 && bit < (int)sb->max_dnum)
					unset_bitmap((bitmap_t)bitmap, bit);
			}
		}
		bit = node->indirect_ptr[i] - (int)sb->d_start_blk;
		if (bit >= 0 && bit < (int)sb->max_dnum)
			unset_bitmap((bitmap_t)bitmap, bit);
		node->indirect_ptr[i] = -1;
	}

	bio_write(sb->d_bitmap_blk, bitmap);
	node->size = 0;
}

/* seed a freshly allocated directory block with . and .. */
static int init_dir_block(int abs_blk, uint16_t self_ino, uint16_t parent_ino)
{
	char block[BLOCK_SIZE];
	struct dirent *ents;
	int i;
	int n = dirents_per_blk();

	memset(block, 0, BLOCK_SIZE);
	ents = (struct dirent *)block;
	for (i = 0; i < n; i++)
		ents[i].valid = 0;

	ents[0].ino = self_ino;
	ents[0].valid = 1;
	ents[0].len = 1;
	strcpy(ents[0].name, ".");

	ents[1].ino = parent_ino;
	ents[1].valid = 1;
	ents[1].len = 2;
	strcpy(ents[1].name, "..");

	return bio_write(abs_blk, block);
}

/*
 * Get available inode number from bitmap
 */
int get_avail_ino()
{
	char bitmap[BLOCK_SIZE];
	int i;

	bio_read(sb->i_bitmap_blk, bitmap);
	for (i = 0; i < (int)sb->max_inum; i++) {
		if (get_bitmap((bitmap_t)bitmap, i) == 0) {
			set_bitmap((bitmap_t)bitmap, i);
			bio_write(sb->i_bitmap_blk, bitmap);
			return i;
		}
	}
	return -1;
}

/*
 * Get available data block number from bitmap
 * Returns an absolute disk block number.
 */
int get_avail_blkno()
{
	char bitmap[BLOCK_SIZE];
	int i;

	bio_read(sb->d_bitmap_blk, bitmap);
	for (i = 0; i < (int)sb->max_dnum; i++) {
		if (get_bitmap((bitmap_t)bitmap, i) == 0) {
			set_bitmap((bitmap_t)bitmap, i);
			bio_write(sb->d_bitmap_blk, bitmap);
			return (int)sb->d_start_blk + i;
		}
	}
	return -1;
}

/*
 * inode operations
 */
int readi(uint16_t ino, struct inode *inode)
{
	char block[BLOCK_SIZE];
	int ipb = inodes_per_blk();
	int blk = (int)sb->i_start_blk + (ino / ipb);
	int idx = ino % ipb;

	bio_read(blk, block);
	memcpy(inode, ((struct inode *)block) + idx, sizeof(struct inode));
	return 0;
}

int writei(uint16_t ino, struct inode *inode)
{
	char block[BLOCK_SIZE];
	int ipb = inodes_per_blk();
	int blk = (int)sb->i_start_blk + (ino / ipb);
	int idx = ino % ipb;

	bio_read(blk, block);
	memcpy(((struct inode *)block) + idx, inode, sizeof(struct inode));
	bio_write(blk, block);
	return 0;
}

/*
 * directory operations
 */
int dir_find(uint16_t ino, const char *fname, size_t name_len, struct dirent *dirent_out)
{
	struct inode dir;
	char block[BLOCK_SIZE];
	struct dirent *ents;
	int i, j, n;
	(void)name_len;

	if (readi(ino, &dir) != 0 || !dir.valid)
		return -1;

	n = dirents_per_blk();
	for (i = 0; i < DIRECT_PTRS; i++) {
		if (dir.direct_ptr[i] < 0)
			continue;
		bio_read(dir.direct_ptr[i], block);
		ents = (struct dirent *)block;
		for (j = 0; j < n; j++) {
			if (ents[j].valid && strcmp(ents[j].name, fname) == 0) {
				*dirent_out = ents[j];
				return 0;
			}
		}
	}
	return -1;
}

int dir_add(struct inode dir_inode, uint16_t f_ino, const char *fname, size_t name_len)
{
	char block[BLOCK_SIZE];
	struct dirent *ents;
	struct dirent probe;
	int i, j, n;
	int free_i = -1, free_j = -1;
	int new_blk;

	if (name_len == 0 || name_len >= 208)
		return -ENAMETOOLONG;

	/* already present? */
	if (dir_find(dir_inode.ino, fname, name_len, &probe) == 0)
		return -EEXIST;

	n = dirents_per_blk();

	/* look for an invalid slot in an existing data block */
	for (i = 0; i < DIRECT_PTRS; i++) {
		if (dir_inode.direct_ptr[i] < 0)
			continue;
		bio_read(dir_inode.direct_ptr[i], block);
		ents = (struct dirent *)block;
		for (j = 0; j < n; j++) {
			if (!ents[j].valid) {
				free_i = i;
				free_j = j;
				goto found_slot;
			}
		}
	}

	/* need a new data block for more entries */
	for (i = 0; i < DIRECT_PTRS; i++) {
		if (dir_inode.direct_ptr[i] < 0) {
			new_blk = get_avail_blkno();
			if (new_blk < 0)
				return -ENOSPC;
			memset(block, 0, BLOCK_SIZE);
			ents = (struct dirent *)block;
			for (j = 0; j < n; j++)
				ents[j].valid = 0;
			bio_write(new_blk, block);
			dir_inode.direct_ptr[i] = new_blk;
			dir_inode.size += BLOCK_SIZE;
			free_i = i;
			free_j = 0;
			goto found_slot;
		}
	}
	return -ENOSPC;

found_slot:
	bio_read(dir_inode.direct_ptr[free_i], block);
	ents = (struct dirent *)block;
	ents[free_j].ino = f_ino;
	ents[free_j].valid = 1;
	ents[free_j].len = (uint16_t)name_len;
	memset(ents[free_j].name, 0, sizeof(ents[free_j].name));
	memcpy(ents[free_j].name, fname, name_len);
	ents[free_j].name[name_len] = '\0';
	bio_write(dir_inode.direct_ptr[free_i], block);

	/* bump mtime; link count for dirs is handled by callers */
	time(&dir_inode.vstat.st_mtime);
	writei(dir_inode.ino, &dir_inode);
	return 0;
}

int dir_remove(struct inode dir_inode, const char *fname, size_t name_len)
{
	char block[BLOCK_SIZE];
	struct dirent *ents;
	int i, j, n;
	(void)name_len;

	n = dirents_per_blk();
	for (i = 0; i < DIRECT_PTRS; i++) {
		if (dir_inode.direct_ptr[i] < 0)
			continue;
		bio_read(dir_inode.direct_ptr[i], block);
		ents = (struct dirent *)block;
		for (j = 0; j < n; j++) {
			if (ents[j].valid && strcmp(ents[j].name, fname) == 0) {
				ents[j].valid = 0;
				ents[j].ino = 0;
				ents[j].len = 0;
				ents[j].name[0] = '\0';
				bio_write(dir_inode.direct_ptr[i], block);
				time(&dir_inode.vstat.st_mtime);
				writei(dir_inode.ino, &dir_inode);
				return 0;
			}
		}
	}
	return -ENOENT;
}

/*
 * namei operation — walk path components starting at ino (usually root)
 */
int get_node_by_path(const char *path, uint16_t ino, struct inode *inode)
{
	char pathbuf[PATH_MAX];
	char *save = NULL;
	char *tok;
	struct dirent ent;
	uint16_t cur = ino;

	if (path == NULL || inode == NULL)
		return -1;

	/* root */
	if (strcmp(path, "/") == 0) {
		if (readi(ROOT_INO, inode) != 0 || !inode->valid)
			return -1;
		return 0;
	}

	strncpy(pathbuf, path, sizeof(pathbuf) - 1);
	pathbuf[sizeof(pathbuf) - 1] = '\0';

	tok = strtok_r(pathbuf, "/", &save);
	while (tok != NULL) {
		if (dir_find(cur, tok, strlen(tok), &ent) != 0)
			return -1;
		cur = ent.ino;
		tok = strtok_r(NULL, "/", &save);
	}

	if (readi(cur, inode) != 0 || !inode->valid)
		return -1;
	return 0;
}

/*
 * Make file system
 */
int rufs_mkfs()
{
	char block[BLOCK_SIZE];
	struct inode root;
	int root_data;
	int i;

	dev_init(diskfile_path);

	sb = (struct superblock *)malloc(BLOCK_SIZE);
	if (sb == NULL)
		return -1;
	memset(sb, 0, BLOCK_SIZE);

	sb->magic_num = MAGIC_NUM;
	sb->max_inum = MAX_INUM;
	sb->max_dnum = (uint16_t)usable_dnum();
	sb->i_bitmap_blk = 1;
	sb->d_bitmap_blk = 2;
	sb->i_start_blk = 3;
	sb->d_start_blk = 3 + inode_blk_count();

	memset(block, 0, BLOCK_SIZE);
	memcpy(block, sb, sizeof(struct superblock));
	bio_write(0, block);

	/* clear bitmaps */
	memset(block, 0, BLOCK_SIZE);
	bio_write(sb->i_bitmap_blk, block);
	bio_write(sb->d_bitmap_blk, block);

	/* wipe inode region so stale valid bits can't confuse us */
	memset(block, 0, BLOCK_SIZE);
	for (i = 0; i < inode_blk_count(); i++)
		bio_write((int)sb->i_start_blk + i, block);

	/* allocate root inode + its first data block */
	if (get_avail_ino() != ROOT_INO)
		return -1;
	root_data = get_avail_blkno();
	if (root_data < 0)
		return -1;

	memset(&root, 0, sizeof(root));
	zero_inode_ptrs(&root);
	root.ino = ROOT_INO;
	root.valid = 1;
	root.size = BLOCK_SIZE;
	root.type = S_IFDIR;
	root.link = 2;
	root.direct_ptr[0] = root_data;
	root.vstat.st_mode = S_IFDIR | 0755;
	root.vstat.st_nlink = 2;
	root.vstat.st_uid = getuid();
	root.vstat.st_gid = getgid();
	root.vstat.st_size = BLOCK_SIZE;
	root.vstat.st_blocks = 1;
	root.vstat.st_ino = ROOT_INO;
	time(&root.vstat.st_atime);
	time(&root.vstat.st_mtime);
	time(&root.vstat.st_ctime);

	init_dir_block(root_data, ROOT_INO, ROOT_INO);
	writei(ROOT_INO, &root);
	return 0;
}

/*
 * FUSE file operations
 */
static void *rufs_init(struct fuse_conn_info *conn)
{
	(void)conn;

	sb = (struct superblock *)malloc(BLOCK_SIZE);
	if (sb == NULL)
		return NULL;

	if (dev_open(diskfile_path) < 0) {
		/* first mount — format a fresh disk */
		free(sb);
		sb = NULL;
		if (rufs_mkfs() != 0)
			return NULL;
		return NULL;
	}

	/* remount — load existing superblock */
	bio_read(0, sb);
	if (sb->magic_num != MAGIC_NUM) {
		/* diskfile exists but isn't ours; reformat */
		dev_close();
		unlink(diskfile_path);
		free(sb);
		sb = NULL;
		rufs_mkfs();
	}
	return NULL;
}

static void rufs_destroy(void *userdata)
{
	(void)userdata;
	if (sb != NULL) {
		free(sb);
		sb = NULL;
	}
	dev_close();
}

static int rufs_getattr(const char *path, struct stat *stbuf)
{
	struct inode node;

	memset(stbuf, 0, sizeof(*stbuf));
	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;

	stbuf->st_uid = getuid();
	stbuf->st_gid = getgid();
	stbuf->st_ino = node.ino;
	stbuf->st_atime = node.vstat.st_atime;
	stbuf->st_mtime = node.vstat.st_mtime;
	stbuf->st_ctime = node.vstat.st_ctime;

	if (node.type == S_IFDIR) {
		stbuf->st_mode = S_IFDIR | 0755;
		stbuf->st_nlink = node.link;
		stbuf->st_size = node.size;
	} else {
		stbuf->st_mode = S_IFREG | 0644;
		stbuf->st_nlink = node.link ? node.link : 1;
		stbuf->st_size = node.size;
		stbuf->st_blocks = (node.size + BLOCK_SIZE - 1) / BLOCK_SIZE;
	}
	return 0;
}

static int rufs_opendir(const char *path, struct fuse_file_info *fi)
{
	struct inode node;
	(void)fi;

	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (node.type != S_IFDIR)
		return -ENOTDIR;
	return 0;
}

static int rufs_readdir(const char *path, void *buffer, fuse_fill_dir_t filler,
			off_t offset, struct fuse_file_info *fi)
{
	struct inode node;
	char block[BLOCK_SIZE];
	struct dirent *ents;
	int i, j, n;
	(void)offset;
	(void)fi;

	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (node.type != S_IFDIR)
		return -ENOTDIR;

	n = dirents_per_blk();
	for (i = 0; i < DIRECT_PTRS; i++) {
		if (node.direct_ptr[i] < 0)
			continue;
		bio_read(node.direct_ptr[i], block);
		ents = (struct dirent *)block;
		for (j = 0; j < n; j++) {
			if (ents[j].valid)
				filler(buffer, ents[j].name, NULL, 0);
		}
	}
	return 0;
}

static int rufs_mkdir(const char *path, mode_t mode)
{
	char p1[PATH_MAX], p2[PATH_MAX];
	char *dirpath;
	char *base;
	struct inode parent;
	struct inode child;
	struct dirent existing;
	int new_ino;
	int data_blk;
	(void)mode;

	strncpy(p1, path, sizeof(p1) - 1);
	p1[sizeof(p1) - 1] = '\0';
	strncpy(p2, path, sizeof(p2) - 1);
	p2[sizeof(p2) - 1] = '\0';
	dirpath = dirname(p1);
	base = basename(p2);

	if (base == NULL || base[0] == '\0' || strcmp(base, "/") == 0)
		return -EINVAL;

	if (get_node_by_path(dirpath, ROOT_INO, &parent) != 0)
		return -ENOENT;
	if (parent.type != S_IFDIR)
		return -ENOTDIR;
	if (dir_find(parent.ino, base, strlen(base), &existing) == 0)
		return -EEXIST;

	new_ino = get_avail_ino();
	if (new_ino < 0)
		return -ENOSPC;
	data_blk = get_avail_blkno();
	if (data_blk < 0) {
		/* roll back inode bit */
		char bitmap[BLOCK_SIZE];
		bio_read(sb->i_bitmap_blk, bitmap);
		unset_bitmap((bitmap_t)bitmap, new_ino);
		bio_write(sb->i_bitmap_blk, bitmap);
		return -ENOSPC;
	}

	memset(&child, 0, sizeof(child));
	zero_inode_ptrs(&child);
	child.ino = (uint16_t)new_ino;
	child.valid = 1;
	child.size = BLOCK_SIZE;
	child.type = S_IFDIR;
	child.link = 2;
	child.direct_ptr[0] = data_blk;
	child.vstat.st_mode = S_IFDIR | 0755;
	child.vstat.st_nlink = 2;
	child.vstat.st_uid = getuid();
	child.vstat.st_gid = getgid();
	child.vstat.st_size = BLOCK_SIZE;
	child.vstat.st_ino = new_ino;
	time(&child.vstat.st_atime);
	time(&child.vstat.st_mtime);
	time(&child.vstat.st_ctime);

	init_dir_block(data_blk, (uint16_t)new_ino, parent.ino);

	if (dir_add(parent, (uint16_t)new_ino, base, strlen(base)) != 0) {
		/* cleanup on failure */
		char bitmap[BLOCK_SIZE];
		bio_read(sb->d_bitmap_blk, bitmap);
		unset_bitmap((bitmap_t)bitmap, data_blk - (int)sb->d_start_blk);
		bio_write(sb->d_bitmap_blk, bitmap);
		bio_read(sb->i_bitmap_blk, bitmap);
		unset_bitmap((bitmap_t)bitmap, new_ino);
		bio_write(sb->i_bitmap_blk, bitmap);
		return -ENOSPC;
	}

	/* parent gains a subdirectory link */
	readi(parent.ino, &parent);
	parent.link++;
	parent.vstat.st_nlink = parent.link;
	time(&parent.vstat.st_mtime);
	writei(parent.ino, &parent);

	writei((uint16_t)new_ino, &child);
	return 0;
}

static int rufs_rmdir(const char *path)
{
	char p1[PATH_MAX], p2[PATH_MAX];
	char *dirpath;
	char *base;
	struct inode target;
	struct inode parent;
	char block[BLOCK_SIZE];
	char bitmap[BLOCK_SIZE];
	struct dirent *ents;
	int i, j, n;
	int empty = 1;

	strncpy(p1, path, sizeof(p1) - 1);
	p1[sizeof(p1) - 1] = '\0';
	strncpy(p2, path, sizeof(p2) - 1);
	p2[sizeof(p2) - 1] = '\0';
	dirpath = dirname(p1);
	base = basename(p2);

	if (strcmp(path, "/") == 0)
		return -EPERM;

	if (get_node_by_path(path, ROOT_INO, &target) != 0)
		return -ENOENT;
	if (target.type != S_IFDIR)
		return -ENOTDIR;

	/* directory must only contain . and .. */
	n = dirents_per_blk();
	for (i = 0; i < DIRECT_PTRS && empty; i++) {
		if (target.direct_ptr[i] < 0)
			continue;
		bio_read(target.direct_ptr[i], block);
		ents = (struct dirent *)block;
		for (j = 0; j < n; j++) {
			if (!ents[j].valid)
				continue;
			if (strcmp(ents[j].name, ".") != 0 &&
			    strcmp(ents[j].name, "..") != 0) {
				empty = 0;
				break;
			}
		}
	}
	if (!empty)
		return -ENOTEMPTY;

	if (get_node_by_path(dirpath, ROOT_INO, &parent) != 0)
		return -ENOENT;

	free_inode_blocks(&target);
	target.valid = 0;
	writei(target.ino, &target);

	bio_read(sb->i_bitmap_blk, bitmap);
	unset_bitmap((bitmap_t)bitmap, target.ino);
	bio_write(sb->i_bitmap_blk, bitmap);

	if (dir_remove(parent, base, strlen(base)) != 0)
		return -ENOENT;

	readi(parent.ino, &parent);
	if (parent.link > 2)
		parent.link--;
	parent.vstat.st_nlink = parent.link;
	time(&parent.vstat.st_mtime);
	writei(parent.ino, &parent);
	return 0;
}

static int rufs_releasedir(const char *path, struct fuse_file_info *fi)
{
	(void)path;
	(void)fi;
	return 0;
}

static int rufs_create(const char *path, mode_t mode, struct fuse_file_info *fi)
{
	char p1[PATH_MAX], p2[PATH_MAX];
	char *dirpath;
	char *base;
	struct inode parent;
	struct inode child;
	struct dirent existing;
	int new_ino;
	(void)mode;
	(void)fi;

	strncpy(p1, path, sizeof(p1) - 1);
	p1[sizeof(p1) - 1] = '\0';
	strncpy(p2, path, sizeof(p2) - 1);
	p2[sizeof(p2) - 1] = '\0';
	dirpath = dirname(p1);
	base = basename(p2);

	if (base == NULL || base[0] == '\0')
		return -EINVAL;

	if (get_node_by_path(dirpath, ROOT_INO, &parent) != 0)
		return -ENOENT;
	if (parent.type != S_IFDIR)
		return -ENOTDIR;
	if (dir_find(parent.ino, base, strlen(base), &existing) == 0)
		return -EEXIST;

	new_ino = get_avail_ino();
	if (new_ino < 0)
		return -ENOSPC;

	memset(&child, 0, sizeof(child));
	zero_inode_ptrs(&child);
	child.ino = (uint16_t)new_ino;
	child.valid = 1;
	child.size = 0;
	child.type = S_IFREG;
	child.link = 1;
	child.vstat.st_mode = S_IFREG | 0644;
	child.vstat.st_nlink = 1;
	child.vstat.st_uid = getuid();
	child.vstat.st_gid = getgid();
	child.vstat.st_size = 0;
	child.vstat.st_ino = new_ino;
	time(&child.vstat.st_atime);
	time(&child.vstat.st_mtime);
	time(&child.vstat.st_ctime);

	if (dir_add(parent, (uint16_t)new_ino, base, strlen(base)) != 0) {
		char bitmap[BLOCK_SIZE];
		bio_read(sb->i_bitmap_blk, bitmap);
		unset_bitmap((bitmap_t)bitmap, new_ino);
		bio_write(sb->i_bitmap_blk, bitmap);
		return -ENOSPC;
	}

	writei((uint16_t)new_ino, &child);
	return 0;
}

static int rufs_open(const char *path, struct fuse_file_info *fi)
{
	struct inode node;
	(void)fi;

	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (node.type != S_IFREG)
		return -EISDIR;
	return 0;
}

static int rufs_read(const char *path, char *buffer, size_t size, off_t offset,
		     struct fuse_file_info *fi)
{
	struct inode node;
	char block[BLOCK_SIZE];
	size_t done = 0;
	(void)fi;

	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (node.type != S_IFREG)
		return -EISDIR;
	if (offset < 0)
		return -EINVAL;
	if ((uint32_t)offset >= node.size || size == 0)
		return 0;
	if (offset + (off_t)size > (off_t)node.size)
		size = (size_t)(node.size - (uint32_t)offset);

	while (done < size) {
		int logical = (int)((offset + (off_t)done) / BLOCK_SIZE);
		int boff = (int)((offset + (off_t)done) % BLOCK_SIZE);
		size_t chunk = BLOCK_SIZE - boff;
		int abs_blk;

		if (chunk > size - done)
			chunk = size - done;

		abs_blk = map_file_block(&node, logical, 0);
		if (abs_blk < 0)
			memset(buffer + done, 0, chunk);
		else {
			bio_read(abs_blk, block);
			memcpy(buffer + done, block + boff, chunk);
		}
		done += chunk;
	}

	time(&node.vstat.st_atime);
	writei(node.ino, &node);
	return (int)done;
}

static int rufs_write(const char *path, const char *buffer, size_t size,
		      off_t offset, struct fuse_file_info *fi)
{
	struct inode node;
	char block[BLOCK_SIZE];
	size_t done = 0;
	(void)fi;

	if (size == 0)
		return 0;
	if (offset < 0)
		return -EINVAL;
	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (node.type != S_IFREG)
		return -EISDIR;

	while (done < size) {
		int logical = (int)((offset + (off_t)done) / BLOCK_SIZE);
		int boff = (int)((offset + (off_t)done) % BLOCK_SIZE);
		size_t chunk = BLOCK_SIZE - boff;
		int abs_blk;

		if (chunk > size - done)
			chunk = size - done;

		abs_blk = map_file_block(&node, logical, 1);
		if (abs_blk < 0)
			return done > 0 ? (int)done : -ENOSPC;

		if (boff != 0 || chunk != BLOCK_SIZE)
			bio_read(abs_blk, block);
		else
			memset(block, 0, BLOCK_SIZE);

		memcpy(block + boff, buffer + done, chunk);
		bio_write(abs_blk, block);
		done += chunk;
	}

	if ((uint32_t)(offset + (off_t)done) > node.size)
		node.size = (uint32_t)(offset + (off_t)done);
	node.vstat.st_size = node.size;
	time(&node.vstat.st_mtime);
	time(&node.vstat.st_ctime);
	writei(node.ino, &node);
	return (int)done;
}

static int rufs_unlink(const char *path)
{
	char p1[PATH_MAX], p2[PATH_MAX];
	char *dirpath;
	char *base;
	struct inode target;
	struct inode parent;
	char bitmap[BLOCK_SIZE];

	strncpy(p1, path, sizeof(p1) - 1);
	p1[sizeof(p1) - 1] = '\0';
	strncpy(p2, path, sizeof(p2) - 1);
	p2[sizeof(p2) - 1] = '\0';
	dirpath = dirname(p1);
	base = basename(p2);

	if (get_node_by_path(path, ROOT_INO, &target) != 0)
		return -ENOENT;
	if (target.type != S_IFREG)
		return -EISDIR;

	if (get_node_by_path(dirpath, ROOT_INO, &parent) != 0)
		return -ENOENT;

	free_inode_blocks(&target);
	target.valid = 0;
	writei(target.ino, &target);

	bio_read(sb->i_bitmap_blk, bitmap);
	unset_bitmap((bitmap_t)bitmap, target.ino);
	bio_write(sb->i_bitmap_blk, bitmap);

	if (dir_remove(parent, base, strlen(base)) != 0)
		return -ENOENT;
	return 0;
}

static int rufs_truncate(const char *path, off_t size)
{
	struct inode node;

	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (node.type != S_IFREG)
		return -EISDIR;

	/* simple truncate-to-zero used by creat/overwrite paths */
	if (size == 0) {
		free_inode_blocks(&node);
		node.size = 0;
		node.vstat.st_size = 0;
		time(&node.vstat.st_mtime);
		writei(node.ino, &node);
		return 0;
	}

	/* shrinking/growing mid-file isn't required; keep size consistent */
	if (size < 0)
		return -EINVAL;
	if ((uint32_t)size < node.size) {
		/* leave blocks allocated but report the new size */
		node.size = (uint32_t)size;
		node.vstat.st_size = node.size;
		time(&node.vstat.st_mtime);
		writei(node.ino, &node);
	}
	return 0;
}

static int rufs_release(const char *path, struct fuse_file_info *fi)
{
	(void)path;
	(void)fi;
	return 0;
}

static int rufs_flush(const char *path, struct fuse_file_info *fi)
{
	(void)path;
	(void)fi;
	return 0;
}

static int rufs_utimens(const char *path, const struct timespec tv[2])
{
	struct inode node;

	if (get_node_by_path(path, ROOT_INO, &node) != 0)
		return -ENOENT;
	if (tv != NULL) {
		node.vstat.st_atime = tv[0].tv_sec;
		node.vstat.st_mtime = tv[1].tv_sec;
		writei(node.ino, &node);
	}
	return 0;
}

static struct fuse_operations rufs_ope = {
	.init		= rufs_init,
	.destroy	= rufs_destroy,

	.getattr	= rufs_getattr,
	.readdir	= rufs_readdir,
	.opendir	= rufs_opendir,
	.releasedir	= rufs_releasedir,
	.mkdir		= rufs_mkdir,
	.rmdir		= rufs_rmdir,

	.create		= rufs_create,
	.open		= rufs_open,
	.read		= rufs_read,
	.write		= rufs_write,
	.unlink		= rufs_unlink,

	.truncate	= rufs_truncate,
	.flush		= rufs_flush,
	.utimens	= rufs_utimens,
	.release	= rufs_release
};

int main(int argc, char *argv[])
{
	int fuse_stat;

	getcwd(diskfile_path, PATH_MAX);
	strcat(diskfile_path, "/DISKFILE");

	fuse_stat = fuse_main(argc, argv, &rufs_ope, NULL);
	return fuse_stat;
}
