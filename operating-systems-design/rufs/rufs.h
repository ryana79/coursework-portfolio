// Portfolio layout for the RUFS demo. Use a fresh image on each platform.
#pragma once
#include <stdint.h>
#include <sys/stat.h>

enum { MAX_INUM = 1024, MAX_DNUM = 8192, MAGIC_NUM = 0x52414653 };
struct superblock {
    uint32_t magic_num, max_inum, max_dnum;
    uint32_t i_bitmap_blk, d_bitmap_blk, i_start_blk, d_start_blk;
};
struct inode {
    uint32_t ino, valid, size, type, link;
    struct stat vstat;
    int direct_ptr[16], indirect_ptr[8];
};
struct dirent {
    uint16_t ino, len, valid;
    char name[208];
};

typedef uint8_t *bitmap_t;
static inline int get_bitmap(bitmap_t map, unsigned index) {
    return (map[index >> 3] >> (index % 8)) & 1u;
}
static inline void set_bitmap(bitmap_t map, unsigned index) {
    map[index >> 3] |= (uint8_t)(1u << (index % 8));
}
static inline void unset_bitmap(bitmap_t map, unsigned index) {
    map[index >> 3] &= (uint8_t)~(1u << (index % 8));
}
