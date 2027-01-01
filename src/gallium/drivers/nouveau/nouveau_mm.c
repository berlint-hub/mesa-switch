
#include <inttypes.h>

#include "util/simple_mtx.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/list.h"

#include "nouveau_winsys.h"
#include "nouveau_screen.h"
#include "nouveau_mm.h"

/* TODO: Higher orders can waste a lot of space for npot size buffers, should
 * add an extra cache for such buffer objects.
 *
 * HACK: Max order == 21 to accommodate TF2's 1.5 MiB, frequently reallocated
 * vertex buffer (VM flush (?) decreases performance dramatically).
 */

#define MM_MIN_ORDER 7 /* >= 6 to not violate ARB_map_buffer_alignment */
#define MM_MAX_ORDER 21

#define MM_NUM_BUCKETS (MM_MAX_ORDER - MM_MIN_ORDER + 1)

#define MM_MIN_SIZE (1 << MM_MIN_ORDER)
#define MM_MAX_SIZE (1 << MM_MAX_ORDER)
static_assert(MM_MAX_SIZE == NOUVEAU_MM_MAX_SIZE, "what nouveau_mm.h says");

struct mm_bucket {
   struct list_head free;
   struct list_head used;
   struct list_head full;
   int num_free;
   simple_mtx_t lock;
};

struct nouveau_mman {
   struct nouveau_device *dev;
   struct mm_bucket bucket[MM_NUM_BUCKETS];
   uint32_t domain;
   union nouveau_bo_config config;
   uint64_t allocated;
   uint64_t free_limit;    /* of what is kept in slabs nobody uses, 0 for all */
   uint64_t free_bytes;    /* and what that is now, counted with a limit only */
   uint32_t free_clock;
   /* Parts the GPU wrote, until its cache is written back. */
   const uint64_t *submissions;
   simple_mtx_t unwritten_lock;
   struct nouveau_mm_allocation *unwritten_head;
   struct nouveau_mm_allocation *unwritten_tail;
};

struct mm_slab {
   struct list_head head;
   struct nouveau_bo *bo;
   struct nouveau_mman *cache;
   int order;
   int count;
   int free;
   uint32_t unused_since;  /* free_clock then */
   uint32_t bits[0];
};

static int
mm_slab_alloc(struct mm_slab *slab)
{
   int i, n, b;

   if (slab->free == 0)
      return -1;

   for (i = 0; i < (slab->count + 31) / 32; ++i) {
      b = ffs(slab->bits[i]) - 1;
      if (b >= 0) {
         n = i * 32 + b;
         assert(n < slab->count);
         slab->free--;
         slab->bits[i] &= ~(1u << b);
         return n;
      }
   }
   return -1;
}

static inline void
mm_slab_free(struct mm_slab *slab, int i)
{
   assert(i < slab->count);
   slab->bits[i / 32] |= 1u << (i % 32);
   slab->free++;
   assert(slab->free <= slab->count);
}

static inline int
mm_get_order(uint32_t size)
{
   int s = __builtin_clz(size) ^ 31;

   if (size > (1 << s))
      s += 1;
   return s;
}

static struct mm_bucket *
mm_bucket_by_order(struct nouveau_mman *cache, int order)
{
   if (order > MM_MAX_ORDER)
      return NULL;
   return &cache->bucket[MAX2(order, MM_MIN_ORDER) - MM_MIN_ORDER];
}

static struct mm_bucket *
mm_bucket_by_size(struct nouveau_mman *cache, unsigned size)
{
   return mm_bucket_by_order(cache, mm_get_order(size));
}

/* size of bo allocation for slab with chunks of (1 << chunk_order) bytes */
static inline uint32_t
mm_default_slab_size(unsigned chunk_order)
{
   static const int8_t slab_order[MM_MAX_ORDER - MM_MIN_ORDER + 1] =
   {
      12, 12, 13, 14, 14, 17, 17, 17, 17, 19, 19, 20, 21, 22, 22
   };

   assert(chunk_order <= MM_MAX_ORDER && chunk_order >= MM_MIN_ORDER);

   return 1 << slab_order[chunk_order - MM_MIN_ORDER];
}

static int
mm_slab_new(struct nouveau_mman *cache, struct mm_bucket *bucket, int chunk_order)
{
   struct mm_slab *slab;
   int words, ret;
   const uint32_t size = mm_default_slab_size(chunk_order);

   simple_mtx_assert_locked(&bucket->lock);

   words = ((size >> chunk_order) + 31) / 32;
   assert(words);

   slab = MALLOC(sizeof(struct mm_slab) + words * 4);
   if (!slab)
      return PIPE_ERROR_OUT_OF_MEMORY;

   memset(&slab->bits[0], ~0, words * 4);

   slab->bo = NULL;

   ret = nouveau_bo_new(cache->dev, cache->domain, 0, size, &cache->config,
                        &slab->bo);
   if (ret) {
      FREE(slab);
      return PIPE_ERROR_OUT_OF_MEMORY;
   }

   list_inithead(&slab->head);

   slab->cache = cache;
   slab->order = chunk_order;
   slab->count = slab->free = size >> chunk_order;
   slab->unused_since = 0;

   assert(bucket == mm_bucket_by_order(cache, chunk_order));
   list_add(&slab->head, &bucket->free);

   p_atomic_add(&cache->allocated, size);
   if (cache->free_limit)
      p_atomic_add(&cache->free_bytes, size);

   if (nouveau_mesa_debug)
      debug_printf("MM: new slab, total memory = %"PRIu64" KiB\n",
                   cache->allocated / 1024);

   return PIPE_OK;
}

/* @return token to identify slab or NULL if we just allocated a new bo */
struct nouveau_mm_allocation *
nouveau_mm_allocate(struct nouveau_mman *cache,
                    uint32_t size, struct nouveau_bo **bo, uint32_t *offset)
{
   struct mm_bucket *bucket;
   struct mm_slab *slab;
   struct nouveau_mm_allocation *alloc;
   int ret;

   bucket = mm_bucket_by_size(cache, size);
   if (!bucket) {
      ret = nouveau_bo_new(cache->dev, cache->domain, 0, size, &cache->config,
                           bo);
      if (ret)
         debug_printf("bo_new(%x, %x): %i\n",
                      size, cache->config.nv50.memtype, ret);

      *offset = 0;
      return NULL;
   }

   alloc = MALLOC_STRUCT(nouveau_mm_allocation);
   if (!alloc) {
      *bo = NULL;
      *offset = 0;
      return NULL;
   }

   simple_mtx_lock(&bucket->lock);
   if (!list_is_empty(&bucket->used)) {
      slab = list_entry(bucket->used.next, struct mm_slab, head);
   } else {
      if (list_is_empty(&bucket->free)) {
         ret = mm_slab_new(cache, bucket,
                           MAX2(mm_get_order(size), MM_MIN_ORDER));
         if (ret) {
            simple_mtx_unlock(&bucket->lock);
            FREE(alloc);
            *bo = NULL;
            *offset = 0;
            return NULL;
         }
      }
      slab = list_entry(bucket->free.next, struct mm_slab, head);

      list_del(&slab->head);
      list_add(&slab->head, &bucket->used);
      if (cache->free_limit)
         p_atomic_add(&cache->free_bytes,
                      -(int64_t)mm_default_slab_size(slab->order));
   }

   *offset = mm_slab_alloc(slab) << slab->order;

   nouveau_bo_ref(slab->bo, bo);

   if (slab->free == 0) {
      list_del(&slab->head);
      list_add(&slab->head, &bucket->full);
   }
   simple_mtx_unlock(&bucket->lock);

   alloc->offset = *offset;
   alloc->priv = (void *)slab;
   alloc->gpu_wrote = true;
   alloc->next = NULL;

   return alloc;
}

/* Gives back the slab nobody needed for the longest time, of whatever size its
 * parts are: what loading a level left must not take the place of what playing
 * it needs. True when there is still more than the limit.
 */
static bool
mm_give_back_oldest(struct nouveau_mman *cache)
{
   struct mm_bucket *oldest = NULL;
   struct mm_slab *slab = NULL;
   uint32_t since = 0;
   uint64_t left;
   int i;

   for (i = 0; i < MM_NUM_BUCKETS; ++i) {
      struct mm_bucket *bucket = &cache->bucket[i];

      simple_mtx_lock(&bucket->lock);
      if (!list_is_empty(&bucket->free)) {
         slab = list_entry(bucket->free.prev, struct mm_slab, head);
         if (!oldest || (int32_t)(slab->unused_since - since) < 0) {
            oldest = bucket;
            since = slab->unused_since;
         }
      }
      simple_mtx_unlock(&bucket->lock);
   }
   if (!oldest)
      return false;

   slab = NULL;
   left = 0;
   simple_mtx_lock(&oldest->lock);
   if (!list_is_empty(&oldest->free)) {
      slab = list_entry(oldest->free.prev, struct mm_slab, head);
      list_del(&slab->head);

      const uint32_t size = mm_default_slab_size(slab->order);
      p_atomic_add(&cache->allocated, -(int64_t)size);
      left = p_atomic_add_return(&cache->free_bytes, -(int64_t)size);
   }
   simple_mtx_unlock(&oldest->lock);
   if (!slab)
      return false;   /* in use again, and no longer counted */

   nouveau_bo_ref(NULL, &slab->bo);
   FREE(slab);
   return left > cache->free_limit;
}

static void
mm_free_now(struct nouveau_mm_allocation *alloc)
{
   struct mm_slab *slab = (struct mm_slab *)alloc->priv;
   struct nouveau_mman *cache = slab->cache;
   struct mm_bucket *bucket = mm_bucket_by_order(cache, slab->order);
   bool over = false;

   simple_mtx_lock(&bucket->lock);
   mm_slab_free(slab, alloc->offset >> slab->order);

   if (slab->free == slab->count) {
      const uint32_t size = mm_default_slab_size(slab->order);

      list_del(&slab->head);
      if (cache->free_limit) {
         /* The next one is taken from the front, so the last of the list is
          * the one that was not needed for the longest time.
          */
         slab->unused_since = p_atomic_inc_return(&cache->free_clock);
         list_add(&slab->head, &bucket->free);
         over = p_atomic_add_return(&cache->free_bytes, size) >
                cache->free_limit;
      } else {
         list_addtail(&slab->head, &bucket->free);
      }
   } else
   if (slab->free == 1) {
      list_del(&slab->head);
      list_addtail(&slab->head, &bucket->used);
   }
   simple_mtx_unlock(&bucket->lock);

   while (over)
      over = mm_give_back_oldest(cache);
   FREE(alloc);
}

void
nouveau_mm_free(struct nouveau_mm_allocation *alloc)
{
   struct nouveau_mman *cache = ((struct mm_slab *)alloc->priv)->cache;

   if (!cache->submissions || !alloc->gpu_wrote) {
      mm_free_now(alloc);
      return;
   }

   alloc->next = NULL;
   simple_mtx_lock(&cache->unwritten_lock);
   alloc->freed_at = p_atomic_read(cache->submissions);
   if (cache->unwritten_tail)
      cache->unwritten_tail->next = alloc;
   else
      cache->unwritten_head = alloc;
   cache->unwritten_tail = alloc;
   simple_mtx_unlock(&cache->unwritten_lock);
}

void
nouveau_mm_set_write_back(struct nouveau_mman *cache,
                          const uint64_t *submissions)
{
   if (cache)
      cache->submissions = submissions;
}

void
nouveau_mm_written_back(struct nouveau_mman *cache, uint64_t submission)
{
   if (!cache || !p_atomic_read(&cache->unwritten_head))
      return;

   for (;;) {
      struct nouveau_mm_allocation *alloc;

      simple_mtx_lock(&cache->unwritten_lock);
      alloc = cache->unwritten_head;
      if (alloc && alloc->freed_at < submission) {
         cache->unwritten_head = alloc->next;
         if (!alloc->next)
            cache->unwritten_tail = NULL;
      } else {
         alloc = NULL;
      }
      simple_mtx_unlock(&cache->unwritten_lock);

      if (!alloc)
         return;
      mm_free_now(alloc);
   }
}

void
nouveau_mm_free_work(void *data)
{
   nouveau_mm_free(data);
}

struct nouveau_mman *
nouveau_mm_create(struct nouveau_device *dev, uint32_t domain,
                  union nouveau_bo_config *config)
{
   struct nouveau_mman *cache = MALLOC_STRUCT(nouveau_mman);
   int i;

   if (!cache)
      return NULL;

   cache->dev = dev;
   cache->domain = domain;
   cache->config = *config;
   cache->allocated = 0;
   cache->free_limit = 0;
   cache->free_bytes = 0;
   cache->free_clock = 0;
   cache->submissions = NULL;
   cache->unwritten_head = NULL;
   cache->unwritten_tail = NULL;
   simple_mtx_init(&cache->unwritten_lock, mtx_plain);

   for (i = 0; i < MM_NUM_BUCKETS; ++i) {
      list_inithead(&cache->bucket[i].free);
      list_inithead(&cache->bucket[i].used);
      list_inithead(&cache->bucket[i].full);
      simple_mtx_init(&cache->bucket[i].lock, mtx_plain);
   }

   return cache;
}

/* Before anything is allocated. Of the slabs nobody uses so many bytes are
 * kept at most and the others are given back, instead of all kept for good.
 */
void
nouveau_mm_set_free_limit(struct nouveau_mman *cache, uint64_t bytes)
{
   if (cache)
      cache->free_limit = bytes;
}

static inline void
nouveau_mm_free_slabs(struct list_head *head)
{
   struct mm_slab *slab, *next;

   LIST_FOR_EACH_ENTRY_SAFE(slab, next, head, head) {
      list_del(&slab->head);
      nouveau_bo_ref(NULL, &slab->bo);
      FREE(slab);
   }
}

void
nouveau_mm_destroy(struct nouveau_mman *cache)
{
   int i;

   if (!cache)
      return;

   nouveau_mm_written_back(cache, UINT64_MAX);

   for (i = 0; i < MM_NUM_BUCKETS; ++i) {
      if (!list_is_empty(&cache->bucket[i].used) ||
          !list_is_empty(&cache->bucket[i].full))
         debug_printf("WARNING: destroying GPU memory cache "
                      "with some buffers still in use\n");

      nouveau_mm_free_slabs(&cache->bucket[i].free);
      nouveau_mm_free_slabs(&cache->bucket[i].used);
      nouveau_mm_free_slabs(&cache->bucket[i].full);
      simple_mtx_destroy(&cache->bucket[i].lock);
   }
   simple_mtx_destroy(&cache->unwritten_lock);

   FREE(cache);
}
