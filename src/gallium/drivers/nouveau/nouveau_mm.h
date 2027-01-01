#ifndef __NOUVEAU_MM_H__
#define __NOUVEAU_MM_H__

union nouveau_bo_config;
struct nouveau_mman;

/* What a slab has parts for; beyond that there is a BO of its own. */
#define NOUVEAU_MM_MAX_SIZE (1u << 21)

/* Since a resource can be migrated, we need to decouple allocations from
 * them. This struct is linked with fences for delayed freeing of allocs.
 */
struct nouveau_mm_allocation {
   void *priv;
   uint32_t offset;
   bool gpu_wrote; /* or nobody knows: what nouveau_mm_allocate says */
   uint64_t freed_at;
   struct nouveau_mm_allocation *next;
};

extern struct nouveau_mman *
nouveau_mm_create(struct nouveau_device *, uint32_t domain,
                  union nouveau_bo_config *);

extern void
nouveau_mm_destroy(struct nouveau_mman *);

extern void
nouveau_mm_set_free_limit(struct nouveau_mman *, uint64_t bytes);

/* The GPU's L2 cache is not written back at the end of its work but at the
 * beginning of the next submission. Memory it wrote, given to another buffer
 * before that, would get the old contents over what the CPU put there. With
 * this, such memory is free only after a submission later than its release.
 */
extern void
nouveau_mm_set_write_back(struct nouveau_mman *, const uint64_t *submissions);

extern void
nouveau_mm_written_back(struct nouveau_mman *, uint64_t submission);

extern struct nouveau_mm_allocation *
nouveau_mm_allocate(struct nouveau_mman *, uint32_t size,
                    struct nouveau_bo **, uint32_t *offset);

extern void
nouveau_mm_free(struct nouveau_mm_allocation *);

extern void
nouveau_mm_free_work(void *);

#endif // __NOUVEAU_MM_H__
