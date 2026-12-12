// List all group member's name: Ryan Amir, Gian Cases

#include "my_vm.h"
#include <sys/mman.h>

#define PTE_VALID 1UL

struct tlb tlb_store;

static unsigned char *raw_phys_alloc = NULL;
static unsigned char *phys_mem = NULL;
static pde_t *page_dir = NULL;
static unsigned char *phys_bitmap = NULL;
static unsigned char *virt_bitmap = NULL;

static unsigned long long pgsize_bytes = 0;
static unsigned long long max_mem_bytes = 0;
static unsigned long long phys_mem_bytes = 0;
static unsigned long long num_virt_pages = 0;
static unsigned long long num_phys_pages = 0;

static unsigned int offset_bits = 0;
static unsigned int pte_bits = 0;
static unsigned int pde_bits = 0;
static unsigned long pgdir_pages = 0;
static unsigned long pt_pages = 0;

static int vm_initialized = 0;

/* reentrant wrapper around a static mutex so nested internal calls
   (e.g. t_malloc -> page_map -> add_TLB) don't deadlock on self, while
   still linking cleanly when test.c is built without -lpthread */
static pthread_mutex_t vm_lock = PTHREAD_MUTEX_INITIALIZER;
static __thread int vm_lock_depth = 0;

static void lock_vm(void)
{
    if (vm_lock_depth == 0)
        pthread_mutex_lock(&vm_lock);
    vm_lock_depth++;
}

static void unlock_vm(void)
{
    vm_lock_depth--;
    if (vm_lock_depth == 0)
        pthread_mutex_unlock(&vm_lock);
}

/* bitmap helpers from project 1 (1 bit per page) */
static void set_bit_at_index(unsigned char *bitmap, unsigned long index)
{
    bitmap[index / 8UL] |= (unsigned char)(1U << (index % 8UL));
}

static void clear_bit_at_index(unsigned char *bitmap, unsigned long index)
{
    bitmap[index / 8UL] &= (unsigned char)~(1U << (index % 8UL));
}

static int get_bit_at_index(const unsigned char *bitmap, unsigned long index)
{
    return (bitmap[index / 8UL] >> (index % 8UL)) & 1;
}

static unsigned int compute_offset_bits(unsigned long long psize)
{
    unsigned int bits = 0;
    while (psize > 1ULL) {
        bits++;
        psize >>= 1;
    }
    return bits;
}

static void *pfn_to_pa(unsigned long pfn)
{
    unsigned long long byte_off = (unsigned long long)pfn * pgsize_bytes;
    return (void *)((uintptr_t)phys_mem + (uintptr_t)byte_off);
}

static int pa_to_pfn(void *pa, unsigned long *out_pfn)
{
    unsigned long long base = (unsigned long long)(uintptr_t)phys_mem;
    unsigned long long addr = (unsigned long long)(uintptr_t)pa;

    if (phys_mem == NULL || addr < base || (addr - base) >= phys_mem_bytes)
        return -1;

    *out_pfn = (unsigned long)((addr - base) / pgsize_bytes);
    return 0;
}

/* find `count` contiguous free physical frames and mark them used */
static int alloc_phys_frames(unsigned long count, unsigned long *out_start_pfn)
{
    unsigned long run = 0;
    unsigned long start = 0;
    unsigned long total = (unsigned long)num_phys_pages;
    unsigned long i = 0;

    if (count == 0 || count > total)
        return -1;

    while (i < total) {
        if (run == 0 && (i % 8UL == 0) && phys_bitmap[i / 8UL] == 0xFF) {
            i += 8UL;
            continue;
        }
        if (get_bit_at_index(phys_bitmap, i) == 0) {
            if (run == 0)
                start = i;
            run++;
            if (run == count) {
                for (unsigned long k = 0; k < count; k++)
                    set_bit_at_index(phys_bitmap, start + k);
                memset(pfn_to_pa(start), 0, (size_t)count * (size_t)pgsize_bytes);
                *out_start_pfn = start;
                return 0;
            }
        } else {
            run = 0;
        }
        i++;
    }
    return -1;
}

static unsigned long count_free_phys_frames(void)
{
    unsigned long free_cnt = 0;
    unsigned long total = (unsigned long)num_phys_pages;
    unsigned long full_bytes = total / 8UL;

    for (unsigned long b = 0; b < full_bytes; b++) {
        unsigned char byte = phys_bitmap[b];
        if (byte == 0xFF)
            continue;
        if (byte == 0x00) {
            free_cnt += 8UL;
            continue;
        }
        for (int bit = 0; bit < 8; bit++) {
            if (((byte >> bit) & 1U) == 0)
                free_cnt++;
        }
    }
    for (unsigned long i = full_bytes * 8UL; i < total; i++) {
        if (get_bit_at_index(phys_bitmap, i) == 0)
            free_cnt++;
    }
    return free_cnt;
}

static void invalidate_tlb_vpn(unsigned long vpn)
{
    unsigned int entries = (unsigned int)(TLB_ENTRIES);
    if (entries == 0)
        return;

    unsigned int idx = (unsigned int)(vpn % entries);
    if (tlb_store.entries[idx].valid && tlb_store.entries[idx].vpn == vpn) {
        tlb_store.entries[idx].valid = false;
        tlb_store.entries[idx].pa = NULL;
        tlb_store.entries[idx].vpn = 0;
    }
}

/*
Function responsible for allocating and setting your physical memory
*/
void set_physical_mem()
{
    lock_vm();
    if (vm_initialized) {
        unlock_vm();
        return;
    }

    pgsize_bytes = (unsigned long long)(PGSIZE);
    max_mem_bytes = (unsigned long long)(MAX_MEMSIZE);
    phys_mem_bytes = (unsigned long long)(MEMSIZE);

    offset_bits = compute_offset_bits(pgsize_bytes);
    unsigned int vpn_bits = 32U - offset_bits;
    pte_bits = (vpn_bits + 1U) / 2U;
    pde_bits = vpn_bits - pte_bits;

    num_virt_pages = max_mem_bytes / pgsize_bytes;
    num_phys_pages = phys_mem_bytes / pgsize_bytes;

    unsigned long long pd_bytes = (1ULL << pde_bits) * sizeof(pde_t);
    unsigned long long pt_bytes = (1ULL << pte_bits) * sizeof(pte_t);
    pgdir_pages = (unsigned long)((pd_bytes + pgsize_bytes - 1ULL) / pgsize_bytes);
    pt_pages = (unsigned long)((pt_bytes + pgsize_bytes - 1ULL) / pgsize_bytes);

    size_t alloc_bytes = (size_t)phys_mem_bytes;
    if (pgsize_bytes > 4096ULL)
        alloc_bytes += (size_t)pgsize_bytes;

    void *mapped = mmap(NULL, alloc_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) {
        mapped = malloc(alloc_bytes);
        if (mapped == NULL) {
            fprintf(stderr, "set_physical_mem: failed to allocate physical memory\n");
            unlock_vm();
            exit(EXIT_FAILURE);
        }
        memset(mapped, 0, alloc_bytes);
    }
    raw_phys_alloc = (unsigned char *)mapped;

    uintptr_t mask = (uintptr_t)(pgsize_bytes - 1ULL);
    uintptr_t aligned = ((uintptr_t)raw_phys_alloc + mask) & ~mask;
    phys_mem = (unsigned char *)aligned;

    size_t phys_bmap_bytes = (size_t)((num_phys_pages + 7ULL) / 8ULL);
    size_t virt_bmap_bytes = (size_t)((num_virt_pages + 7ULL) / 8ULL);

    phys_bitmap = (unsigned char *)calloc(phys_bmap_bytes, 1);
    virt_bitmap = (unsigned char *)calloc(virt_bmap_bytes, 1);
    if (phys_bitmap == NULL || virt_bitmap == NULL) {
        fprintf(stderr, "set_physical_mem: failed to allocate bitmaps\n");
        unlock_vm();
        exit(EXIT_FAILURE);
    }

    /* reserve virtual page 0 so t_malloc never hands back NULL (0x0) */
    set_bit_at_index(virt_bitmap, 0);

    /* place the outer page directory inside simulated physical memory */
    unsigned long pd_pfn = 0;
    if (alloc_phys_frames(pgdir_pages, &pd_pfn) != 0) {
        fprintf(stderr, "set_physical_mem: not enough frames for page directory\n");
        unlock_vm();
        exit(EXIT_FAILURE);
    }
    page_dir = (pde_t *)pfn_to_pa(pd_pfn);

    memset(&tlb_store, 0, sizeof(tlb_store));
    vm_initialized = 1;
    unlock_vm();
}

/*
 * Part 2: Add a virtual to physical page translation to the TLB.
 */
int add_TLB(void *va, void *pa)
{
    lock_vm();
    if (pa == NULL) {
        unlock_vm();
        return -1;
    }

    unsigned int off_bits = vm_initialized ? offset_bits : compute_offset_bits((unsigned long long)(PGSIZE));
    unsigned int entries = (unsigned int)(TLB_ENTRIES);
    if (entries == 0) {
        unlock_vm();
        return -1;
    }

    unsigned long vpn = (unsigned long)((uint32_t)(uintptr_t)va >> off_bits);
    unsigned int idx = (unsigned int)(vpn % entries);

    tlb_store.entries[idx].vpn = vpn;
    tlb_store.entries[idx].pa = (pte_t *)pa;
    tlb_store.entries[idx].valid = true;

    unlock_vm();
    return 0;
}

/*
 * Part 2: Check TLB for a valid translation.
 * Returns the physical page address.
 */
pte_t *check_TLB(void *va)
{
    lock_vm();
    unsigned int off_bits = vm_initialized ? offset_bits : compute_offset_bits((unsigned long long)(PGSIZE));
    unsigned int entries = (unsigned int)(TLB_ENTRIES);

    tlb_store.lookups++;
    if (entries == 0) {
        tlb_store.misses++;
        unlock_vm();
        return NULL;
    }

    unsigned long vpn = (unsigned long)((uint32_t)(uintptr_t)va >> off_bits);
    unsigned int idx = (unsigned int)(vpn % entries);

    if (tlb_store.entries[idx].valid && tlb_store.entries[idx].vpn == vpn) {
        pte_t *res = tlb_store.entries[idx].pa;
        unlock_vm();
        return res;
    }

    tlb_store.misses++;
    unlock_vm();
    return NULL;
}

bool check_in_tlb(void *va)
{
    return check_TLB(va) != NULL;
}

void put_in_tlb(void *va, void *pa)
{
    add_TLB(va, pa);
}

/*
 * Part 2: Print TLB miss rate.
 */
void print_TLB_missrate()
{
    double miss_rate = 0;

    lock_vm();
    if (tlb_store.lookups > 0)
        miss_rate = (double)tlb_store.misses / (double)tlb_store.lookups;
    unlock_vm();

    fprintf(stderr, "TLB miss rate %lf \n", miss_rate);
}

/*
The function takes a virtual address and page directories starting address and
performs translation to return the physical address
*/
pte_t *translate(pde_t *pgdir, void *va)
{
    lock_vm();
    if (pgdir == NULL) {
        unlock_vm();
        return NULL;
    }
    if (!vm_initialized)
        set_physical_mem();

    uint32_t vaddr = (uint32_t)(uintptr_t)va;
    uint32_t offset = vaddr & (uint32_t)(pgsize_bytes - 1ULL);

    /* check TLB before walking the two-level page table */
    pte_t *tlb_pa = check_TLB(va);
    if (tlb_pa != NULL) {
        pte_t *pa = (pte_t *)((unsigned char *)tlb_pa + offset);
        unlock_vm();
        return pa;
    }

    uint32_t vpn = vaddr >> offset_bits;
    uint32_t pte_idx = vpn & ((1U << pte_bits) - 1U);
    uint32_t pde_idx = (vpn >> pte_bits) & ((1U << pde_bits) - 1U);

    pde_t pde = pgdir[pde_idx];
    if ((pde & PTE_VALID) == 0) {
        unlock_vm();
        return NULL;
    }

    pte_t *pt = (pte_t *)(uintptr_t)(pde & ~PTE_VALID);
    pte_t pte = pt[pte_idx];
    if ((pte & PTE_VALID) == 0) {
        unlock_vm();
        return NULL;
    }

    void *frame_pa = (void *)(uintptr_t)(pte & ~PTE_VALID);
    add_TLB(va, frame_pa);

    pte_t *pa = (pte_t *)((unsigned char *)frame_pa + offset);
    unlock_vm();
    return pa;
}

/*
The function takes a page directory address, virtual address, physical address
as an argument, and sets a page table entry. This function will walk the page
directory to see if there is an existing mapping for a virtual address. If the
virtual address is not present, then a new entry will be added
*/
int page_map(pde_t *pgdir, void *va, void *pa)
{
    lock_vm();
    if (!vm_initialized)
        set_physical_mem();

    if (pgdir == NULL || pa == NULL) {
        unlock_vm();
        return -1;
    }

    uint32_t vaddr = (uint32_t)(uintptr_t)va;
    uint32_t vpn = vaddr >> offset_bits;
    uint32_t pte_idx = vpn & ((1U << pte_bits) - 1U);
    uint32_t pde_idx = (vpn >> pte_bits) & ((1U << pde_bits) - 1U);

    if ((pgdir[pde_idx] & PTE_VALID) == 0) {
        unsigned long pt_pfn = 0;
        if (alloc_phys_frames(pt_pages, &pt_pfn) != 0) {
            unlock_vm();
            return -1;
        }
        void *pt_pa = pfn_to_pa(pt_pfn);
        pgdir[pde_idx] = (pde_t)((uintptr_t)pt_pa | PTE_VALID);
    }

    pte_t *pt = (pte_t *)(uintptr_t)(pgdir[pde_idx] & ~PTE_VALID);
    if ((pt[pte_idx] & PTE_VALID) != 0) {
        unlock_vm();
        return 0;
    }

    void *frame_pa = (void *)((uintptr_t)pa & ~(uintptr_t)PTE_VALID);
    unsigned long target_pfn = 0;
    if (pa_to_pfn(pa, &target_pfn) == 0) {
        frame_pa = pfn_to_pa(target_pfn);
        set_bit_at_index(phys_bitmap, target_pfn);
    }
    if ((unsigned long long)vpn < num_virt_pages)
        set_bit_at_index(virt_bitmap, vpn);

    pt[pte_idx] = (pte_t)((uintptr_t)frame_pa | PTE_VALID);

    /* compulsory TLB miss on mapping a new page (FAQ #14) */
    (void)check_TLB(va);
    add_TLB(va, frame_pa);

    unlock_vm();
    return 0;
}

/*Function that gets the next available page
*/
void *get_next_avail(int num_pages)
{
    lock_vm();
    if (!vm_initialized)
        set_physical_mem();

    if (num_pages <= 0 || (unsigned long long)num_pages >= num_virt_pages) {
        unlock_vm();
        return NULL;
    }

    unsigned long needed = (unsigned long)num_pages;
    unsigned long total = (unsigned long)num_virt_pages;
    unsigned long run = 0;
    unsigned long start = 1;
    unsigned long i = 1;

    while (i < total) {
        if (run == 0 && (i % 8UL == 0) && virt_bitmap[i / 8UL] == 0xFF) {
            i += 8UL;
            continue;
        }
        if (get_bit_at_index(virt_bitmap, i) == 0) {
            if (run == 0)
                start = i;
            run++;
            if (run == needed) {
                void *va = (void *)(uintptr_t)(start << offset_bits);
                unlock_vm();
                return va;
            }
        } else {
            run = 0;
        }
        i++;
    }

    unlock_vm();
    return NULL;
}

/* Function responsible for allocating pages
and used by the benchmark
*/
void *t_malloc(unsigned int num_bytes)
{
    if (num_bytes == 0)
        return NULL;

    lock_vm();
    if (!vm_initialized)
        set_physical_mem();

    unsigned long long pages_ull = ((unsigned long long)num_bytes + pgsize_bytes - 1ULL) / pgsize_bytes;
    if (pages_ull == 0 || pages_ull >= num_virt_pages || pages_ull > num_phys_pages) {
        unlock_vm();
        return NULL;
    }

    unsigned long num_pages = (unsigned long)pages_ull;
    void *base_va = get_next_avail((int)num_pages);
    if (base_va == NULL) {
        unlock_vm();
        return NULL;
    }

    unsigned long start_vpn = (unsigned long)((uint32_t)(uintptr_t)base_va >> offset_bits);

    /* count any second-level page tables we will also have to allocate */
    unsigned long extra_pt_frames = 0;
    unsigned long prev_pde_idx = ~0UL;
    for (unsigned long i = 0; i < num_pages; i++) {
        unsigned long vpn = start_vpn + i;
        unsigned long pde_idx = (vpn >> pte_bits) & ((1UL << pde_bits) - 1UL);
        if (pde_idx != prev_pde_idx) {
            if ((page_dir[pde_idx] & PTE_VALID) == 0)
                extra_pt_frames += pt_pages;
            prev_pde_idx = pde_idx;
        }
    }

    if (count_free_phys_frames() < num_pages + extra_pt_frames) {
        unlock_vm();
        return NULL;
    }

    for (unsigned long i = 0; i < num_pages; i++) {
        unsigned long pfn = 0;
        if (alloc_phys_frames(1, &pfn) != 0) {
            unlock_vm();
            return NULL;
        }
        unsigned long vpn = start_vpn + i;
        void *va = (void *)(uintptr_t)(vpn << offset_bits);
        set_bit_at_index(virt_bitmap, vpn);
        if (page_map(page_dir, va, pfn_to_pa(pfn)) != 0) {
            clear_bit_at_index(virt_bitmap, vpn);
            clear_bit_at_index(phys_bitmap, pfn);
            unlock_vm();
            return NULL;
        }
    }

    unlock_vm();
    return base_va;
}

/* Responsible for releasing one or more memory pages using virtual address (va)
*/
void t_free(void *va, int size)
{
    lock_vm();
    if (!vm_initialized || va == NULL || size <= 0) {
        fprintf(stderr, "t_free: invalid address or size\n");
        unlock_vm();
        return;
    }

    uint32_t start_addr = (uint32_t)(uintptr_t)va;
    unsigned long long num_pages_ull = ((unsigned long long)(unsigned int)size + pgsize_bytes - 1ULL) / pgsize_bytes;
    unsigned long start_vpn = (unsigned long)(start_addr >> offset_bits);
    unsigned long long end_vpn_ull = (unsigned long long)start_vpn + num_pages_ull - 1ULL;

    if (start_vpn == 0 || end_vpn_ull >= num_virt_pages) {
        fprintf(stderr, "t_free: address range out of bounds\n");
        unlock_vm();
        return;
    }

    unsigned long end_vpn = (unsigned long)end_vpn_ull;

    /* first verify every page in the range is actually allocated */
    for (unsigned long vpn = start_vpn; vpn <= end_vpn; vpn++) {
        if (get_bit_at_index(virt_bitmap, vpn) == 0) {
            fprintf(stderr, "t_free: attempting to free unallocated page (vpn %lu)\n", vpn);
            unlock_vm();
            return;
        }
        uint32_t pte_idx = (uint32_t)vpn & ((1U << pte_bits) - 1U);
        uint32_t pde_idx = ((uint32_t)vpn >> pte_bits) & ((1U << pde_bits) - 1U);
        if ((page_dir[pde_idx] & PTE_VALID) == 0) {
            fprintf(stderr, "t_free: missing page directory entry for vpn %lu\n", vpn);
            unlock_vm();
            return;
        }
        pte_t *pt = (pte_t *)(uintptr_t)(page_dir[pde_idx] & ~PTE_VALID);
        if ((pt[pte_idx] & PTE_VALID) == 0) {
            fprintf(stderr, "t_free: missing page table entry for vpn %lu\n", vpn);
            unlock_vm();
            return;
        }
    }

    /* now release physical frames, virtual pages, PTEs, and TLB entries */
    for (unsigned long vpn = start_vpn; vpn <= end_vpn; vpn++) {
        uint32_t pte_idx = (uint32_t)vpn & ((1U << pte_bits) - 1U);
        uint32_t pde_idx = ((uint32_t)vpn >> pte_bits) & ((1U << pde_bits) - 1U);
        pte_t *pt = (pte_t *)(uintptr_t)(page_dir[pde_idx] & ~PTE_VALID);
        void *frame_pa = (void *)(uintptr_t)(pt[pte_idx] & ~PTE_VALID);
        unsigned long pfn = 0;

        pt[pte_idx] = 0;
        if (pa_to_pfn(frame_pa, &pfn) == 0)
            clear_bit_at_index(phys_bitmap, pfn);
        clear_bit_at_index(virt_bitmap, vpn);
        invalidate_tlb_vpn(vpn);
    }

    unlock_vm();
}

static int check_va_range_allocated(uint32_t start_addr, int size)
{
    unsigned long long end_addr = (unsigned long long)start_addr + (unsigned long long)(unsigned int)size - 1ULL;
    if (end_addr >= max_mem_bytes)
        return -1;

    unsigned long start_vpn = (unsigned long)(start_addr >> offset_bits);
    unsigned long end_vpn = (unsigned long)(end_addr >> offset_bits);
    if (start_vpn == 0)
        return -1;

    for (unsigned long vpn = start_vpn; vpn <= end_vpn; vpn++) {
        if (get_bit_at_index(virt_bitmap, vpn) == 0)
            return -1;
    }
    return 0;
}

/* The function copies data pointed by "val" to physical
 * memory pages using virtual address (va)
 * The function returns 0 if the put is successfull and -1 otherwise.
*/
int put_value(void *va, void *val, int size)
{
    lock_vm();
    if (!vm_initialized || va == NULL || val == NULL || size <= 0) {
        fprintf(stderr, "put_value: invalid arguments or unallocated memory\n");
        unlock_vm();
        return -1;
    }

    uint32_t cur_va = (uint32_t)(uintptr_t)va;
    uint32_t first_off = cur_va & (uint32_t)(pgsize_bytes - 1ULL);

    /* fast path when the write stays inside one page */
    if ((unsigned long long)first_off + (unsigned long long)(unsigned int)size <= pgsize_bytes) {
        if (cur_va < pgsize_bytes || get_bit_at_index(virt_bitmap, cur_va >> offset_bits) == 0) {
            fprintf(stderr, "put_value: access to unallocated virtual address 0x%x\n", cur_va);
            unlock_vm();
            return -1;
        }
        pte_t *pa = translate(page_dir, va);
        if (pa == NULL) {
            fprintf(stderr, "put_value: translation failed for 0x%x\n", cur_va);
            unlock_vm();
            return -1;
        }
        memcpy(pa, val, (size_t)size);
        unlock_vm();
        return 0;
    }

    if (check_va_range_allocated(cur_va, size) != 0) {
        fprintf(stderr, "put_value: range starting at 0x%x not allocated\n", cur_va);
        unlock_vm();
        return -1;
    }

    size_t remaining = (size_t)size;
    const unsigned char *src = (const unsigned char *)val;
    while (remaining > 0) {
        uint32_t off = cur_va & (uint32_t)(pgsize_bytes - 1ULL);
        size_t chunk = (size_t)(pgsize_bytes - off);
        if (chunk > remaining)
            chunk = remaining;

        pte_t *pa = translate(page_dir, (void *)(uintptr_t)cur_va);
        if (pa == NULL) {
            fprintf(stderr, "put_value: translation failed at 0x%x\n", cur_va);
            unlock_vm();
            return -1;
        }
        memcpy(pa, src, chunk);
        src += chunk;
        cur_va += (uint32_t)chunk;
        remaining -= chunk;
    }

    unlock_vm();
    return 0;
}

/*Given a virtual address, this function copies the contents of the page to val*/
void get_value(void *va, void *val, int size)
{
    lock_vm();
    if (!vm_initialized || va == NULL || val == NULL || size <= 0) {
        fprintf(stderr, "get_value: invalid arguments or unallocated memory\n");
        unlock_vm();
        return;
    }

    uint32_t cur_va = (uint32_t)(uintptr_t)va;
    uint32_t first_off = cur_va & (uint32_t)(pgsize_bytes - 1ULL);

    if ((unsigned long long)first_off + (unsigned long long)(unsigned int)size <= pgsize_bytes) {
        if (cur_va < pgsize_bytes || get_bit_at_index(virt_bitmap, cur_va >> offset_bits) == 0) {
            fprintf(stderr, "get_value: access to unallocated virtual address 0x%x\n", cur_va);
            unlock_vm();
            return;
        }
        pte_t *pa = translate(page_dir, va);
        if (pa == NULL) {
            fprintf(stderr, "get_value: translation failed for 0x%x\n", cur_va);
            unlock_vm();
            return;
        }
        memcpy(val, pa, (size_t)size);
        unlock_vm();
        return;
    }

    if (check_va_range_allocated(cur_va, size) != 0) {
        fprintf(stderr, "get_value: range starting at 0x%x not allocated\n", cur_va);
        unlock_vm();
        return;
    }

    size_t remaining = (size_t)size;
    unsigned char *dst = (unsigned char *)val;
    while (remaining > 0) {
        uint32_t off = cur_va & (uint32_t)(pgsize_bytes - 1ULL);
        size_t chunk = (size_t)(pgsize_bytes - off);
        if (chunk > remaining)
            chunk = remaining;

        pte_t *pa = translate(page_dir, (void *)(uintptr_t)cur_va);
        if (pa == NULL) {
            fprintf(stderr, "get_value: translation failed at 0x%x\n", cur_va);
            unlock_vm();
            return;
        }
        memcpy(dst, pa, chunk);
        dst += chunk;
        cur_va += (uint32_t)chunk;
        remaining -= chunk;
    }

    unlock_vm();
}

/*
This function receives two matrices mat1 and mat2 as an argument with size
argument representing the number of rows and columns. After performing matrix
multiplication, copy the result to answer.
*/
void mat_mult(void *mat1, void *mat2, int size, void *answer)
{
    int val_size = sizeof(int);
    int i, j, k;

    if (mat1 == NULL || mat2 == NULL || answer == NULL || size <= 0)
        return;

    for (i = 0; i < size; i++) {
        for (j = 0; j < size; j++) {
            unsigned int a = 0, b = 0, c = 0;
            for (k = 0; k < size; k++) {
                unsigned int address_a = (unsigned int)(uintptr_t)mat1 + ((unsigned int)i * (unsigned int)size * (unsigned int)val_size) + ((unsigned int)k * (unsigned int)val_size);
                unsigned int address_b = (unsigned int)(uintptr_t)mat2 + ((unsigned int)k * (unsigned int)size * (unsigned int)val_size) + ((unsigned int)j * (unsigned int)val_size);
                get_value((void *)(uintptr_t)address_a, &a, sizeof(int));
                get_value((void *)(uintptr_t)address_b, &b, sizeof(int));
                c += (a * b);
            }
            unsigned int address_c = (unsigned int)(uintptr_t)answer + ((unsigned int)i * (unsigned int)size * (unsigned int)val_size) + ((unsigned int)j * (unsigned int)val_size);
            put_value((void *)(uintptr_t)address_c, (void *)&c, sizeof(int));
        }
    }
}
