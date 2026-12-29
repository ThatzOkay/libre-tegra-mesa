/*
 * Copyright (c) 2016-2017 Dmitry Osipenko <digetx@gmail.com>
 * Copyright (C) 2012-2013 NVIDIA Corporation.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS\n", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 * Authors:
 *    Arto Merilainen <amerilainen@nvidia.com>
 */

#include "drm-uapi/tegra_drm.h"
#include "util/set.h"
#include "util/os_time.h"
#include "util/u_dynarray.h"
#include <linux/errno.h>
#include <linux/types.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include <assert.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>

#include "host1x01_hardware.h"
#include "hw_host1x01_uclass.h"
#include "tegra_private.h"
#include "tegra.h"
#include "grate_common.h"
#include "grate_device.h"
#include "grate_bo.h"
#include "grate_stream.h"
#include "grate_prof.h"

/*
 * grate_stream_create(channel)
 *
 * Create a stream for given channel. This function preallocates several
 * command buffers for later usage to improve performance. Streams are
 * used for generating command buffers opcode by opcode using
 * grate_stream_push().
 */

int
grate_stream_create(struct grate_device *drm,
                    struct drm_tegra_channel *channel,
                    struct grate_stream *stream,
                    uint32_t words_num, bool batching)
{
   int ret = 0;
   stream->status    = GRATE_STREAM_FREE;
   stream->channel   = channel;
   stream->num_words = words_num;
   stream->batching  = batching;
   util_dynarray_init(&stream->batch_bos, NULL);

   ret = drm_tegra_syncpoint_new(stream->channel, &stream->syncpt);
   if (ret < 0) {
      fprintf(stderr, "%s: drm_tegra_syncpoint_new() failed %d\n", __func__, ret);
      return ret;
   }

   return ret;
}

/*
 * grate_stream_destroy(stream)
 *
 * Destroy the given stream object. All resrouces are released.
 */

void
grate_stream_destroy(struct grate_stream *stream)
{
   if (!stream)
      return;

   if (stream->batch_serial)
      grate_stream_flush(stream, false);
   util_dynarray_fini(&stream->batch_bos);
   for (unsigned i = 0; i < GRATE_STATE_GROUPS; i++) {
      free(stream->state_groups[i].words);
      free(stream->state_groups[i].relocs);
   }
   drm_tegra_job_free(stream->job);
   drm_tegra_syncpoint_free(stream->syncpt);
}

/*
 * grate_stream_flush(stream, fence)
 *
 * Send the current contents of stream buffer. The stream must be
 * synchronized correctly (we cannot send partial streams). If
 * pointer to fence is given, the fence will contain the syncpoint value
 * that is reached when operations in the buffer are finished.
 */

/* Drop the open job without submitting it. */
static void
stream_drop_job(struct grate_stream *stream)
{
   util_dynarray_foreach(&stream->batch_bos, struct grate_bo *, item) {
      (*item)->open_batch = 0;
      grate_bo_unref(*item);
   }
   util_dynarray_clear(&stream->batch_bos);
   stream->batch_serial = 0;

   drm_tegra_job_free(stream->job);

   stream->job = NULL;
   stream->status = GRATE_STREAM_FREE;
}

static int
stream_flush_locked(struct grate_stream *stream, bool wait)
{
   int result = 0;

   if (!stream)
      return -1;

   /* Reflushing is fine */
   if (stream->status == GRATE_STREAM_FREE)
      return 0;

   /* Detach first: the submit waits for BOs, and a wait must not come back
    * here to submit this job again. */
   struct grate_device *drm = stream->channel->drm;
   if (drm->batch_stream == stream)
      drm->batch_stream = NULL;

   /* Return error if stream is constructed badly */
   if (stream->status != GRATE_STREAM_READY) {
      result = -1;
      goto cleanup;
   }

   unsigned job_words = stream->pushbuf->ptr - stream->pushbuf->start;

   GRATE_PROF_ENTER(GRATE_PROF_SUBMIT);
   result = drm_tegra_job_submit(stream->job, NULL);
   GRATE_PROF_LEAVE();
   if (grate_prof_sync && result == 0) {
      /* GRATE_PROF=2: wait for each job, so the drain row is GPU time */
      int64_t start = os_time_get_nano();

      drm_tegra_channel_drain(stream->channel);
      if (grate_prof_jobs)
         fprintf(stderr, "grate-job: ch %p words %u bos %u gpu %.3f ms\n",
                 (void *)stream->channel, job_words,
                 util_dynarray_num_elements(&stream->batch_bos,
                                            struct grate_bo *),
                 (os_time_get_nano() - start) / 1e6);
   }
   if (result != 0) {
      grate_loge("drm_tegra_job_submit() failed %d\n", result);
      result = -1;
      goto cleanup;
   }

   if (wait) {
      result = drm_tegra_job_wait(stream->job, 1000000);
      if (result != 0) {
         grate_loge("drm_tegra_job_wait() failed %d\n", result);
         result = -1;
      }
   }

cleanup:
   assert(result == 0);

   stream_drop_job(stream);

   return result;
}

int
grate_stream_flush(struct grate_stream *stream, bool wait)
{
   if (!stream)
      return -1;

   struct grate_device *drm = stream->channel->drm;

   pthread_mutex_lock(&drm->stream_lock);
   int ret = stream_flush_locked(stream, wait);
   pthread_mutex_unlock(&drm->stream_lock);
   return ret;
}

/*
 * grate_stream_commit(stream)
 *
 * Submit the open job once it holds about as much as one half of NVIDIA's
 * 32 KB push buffer (NvRmStreamInitParamsSetDefaults), or enough relocations
 * to fill the kernel's patch tables. GRATE_BATCH_WORDS overrides the word
 * limit; 0 submits after every draw.
 */

static int
stream_commit_locked(struct grate_stream *stream)
{
   static int max_words = -1;

   if (max_words < 0) {
      const char *env = getenv("GRATE_BATCH_WORDS");
      max_words = env ? atoi(env) : GRATE_BATCH_MAX_WORDS;
   }

   if (stream->status != GRATE_STREAM_READY)
      return 0;
   if (!stream->batching ||
       (unsigned)(stream->pushbuf->ptr - stream->pushbuf->start) >=
          (unsigned)max_words ||
       stream->job->num_buffers >= GRATE_BATCH_MAX_RELOCS)
      return grate_stream_flush(stream, false);
   return 0;
}

int
grate_stream_commit(struct grate_stream *stream)
{
   struct grate_device *drm = stream->channel->drm;

   pthread_mutex_lock(&drm->stream_lock);
   int ret = stream_commit_locked(stream);
   pthread_mutex_unlock(&drm->stream_lock);
   return ret;
}

unsigned
grate_stream_open_relocs(const struct grate_stream *stream)
{
   /* a draw reads this while it builds, too: it must not read as empty */
   if (!stream->batching || (stream->status != GRATE_STREAM_READY &&
                             stream->status != GRATE_STREAM_CONSTRUCT))
      return 0;
   return stream->job->num_buffers;
}

/*
 * grate_stream_reserve(stream, relocs)
 *
 * Like NVIDIA's NvRmStreamBegin, ask for room before the draw is recorded: a
 * draw cannot be split, and a job over GRATE_BATCH_MAX_RELOCS relocations is
 * refused by the kernel.
 */

static int
stream_reserve_locked(struct grate_stream *stream, unsigned relocs)
{
   if (!stream->batching || stream->status != GRATE_STREAM_READY)
      return 0;
   if (relocs > GRATE_BATCH_MAX_RELOCS) {
      grate_loge("a draw needs %u relocations, the kernel takes %u\n", relocs,
                 GRATE_BATCH_MAX_RELOCS);
      return -1;
   }
   if (grate_stream_open_relocs(stream) + relocs > GRATE_BATCH_MAX_RELOCS)
      return grate_stream_flush(stream, false);
   return 0;
}

int
grate_stream_reserve(struct grate_stream *stream, unsigned relocs)
{
   struct grate_device *drm = stream->channel->drm;

   pthread_mutex_lock(&drm->stream_lock);
   int ret = stream_reserve_locked(stream, relocs);
   pthread_mutex_unlock(&drm->stream_lock);
   return ret;
}

struct grate_state_mark
grate_stream_state_begin(struct grate_stream *stream, uint32_t *ptr)
{
   struct grate_state_mark mark = {ptr, stream->job ? stream->job->num_buffers : 0};
   return mark;
}

bool
grate_stream_state_end(struct grate_stream *stream, unsigned group,
                       struct grate_state_mark mark, uint32_t **ptrp)
{
   static int mask = -1;
   struct grate_state_group *g;
   unsigned nwords = *ptrp - mark.ptr;
   unsigned nrelocs, i;

   if (mask < 0) {
      const char *env = getenv("GRATE_STATE_DIFF");
      mask = env ? strtol(env, NULL, 16) : 0xfff;
   }
   if (!(mask & (1 << group)) || !stream->batching || !stream->batch_serial)
      return false;

   if (stream->state_serial != stream->batch_serial) {
      for (i = 0; i < GRATE_STATE_GROUPS; i++)
         stream->state_groups[i].valid = false;
      stream->state_serial = stream->batch_serial;
   }

   g = &stream->state_groups[group];
   nrelocs = stream->job->num_buffers - mark.relocs;

   if (g->valid && g->nwords == nwords && g->nrelocs == nrelocs &&
       !memcmp(g->words, mark.ptr, nwords * 4)) {
      bool same = true;
      for (i = 0; i < nrelocs; i++) {
         const struct drm_tegra_submit_buf *b =
            &stream->job->buffers[mark.relocs + i];
         const struct grate_state_reloc *r = &g->relocs[i];
         if (b->mapping != r->mapping || b->flags != r->flags ||
             b->reloc.shift != r->shift ||
             b->reloc.target_offset != r->target_offset ||
             b->reloc.gather_offset_words - (mark.ptr - stream->pushbuf->start) !=
                r->rel_word) {
            same = false;
            break;
         }
      }
      if (same) {
         *ptrp = mark.ptr;
         stream->job->num_buffers = mark.relocs;
         return true;
      }
   }

   /* remember what this draw wrote */
   free(g->words);
   free(g->relocs);
   g->words = nwords ? malloc(nwords * 4) : NULL;
   g->relocs = nrelocs ? malloc(nrelocs * sizeof(*g->relocs)) : NULL;
   if ((nwords && !g->words) || (nrelocs && !g->relocs)) {
      free(g->words);
      free(g->relocs);
      g->words = NULL;
      g->relocs = NULL;
      g->valid = false;
      return false;
   }
   if (nwords)
      memcpy(g->words, mark.ptr, nwords * 4);
   for (i = 0; i < nrelocs; i++) {
      const struct drm_tegra_submit_buf *b =
         &stream->job->buffers[mark.relocs + i];
      g->relocs[i] = (struct grate_state_reloc){
         .mapping = b->mapping,
         .flags = b->flags,
         .shift = b->reloc.shift,
         .rel_word = b->reloc.gather_offset_words -
                     (mark.ptr - stream->pushbuf->start),
         .target_offset = b->reloc.target_offset,
      };
   }
   g->nwords = nwords;
   g->nrelocs = nrelocs;
   g->valid = true;
   return false;
}

/*
 * grate_stream_wait_last(stream, ptrp)
 *
 * When the open job already holds a draw, make host1x wait for the job's
 * last sync point increment: a SETCLASS to the host1x class with a write
 * of 0 to WAIT_SYNCPT (reg 0x8), which the kernel patches into a wait for
 * the increments so far, then back to the engine class. Same as NVIDIA's
 * NvRmStreamPushWaitLast. GRATE_BATCH_NOWAIT=1 leaves it out.
 */

void
grate_stream_wait_last(struct grate_stream *stream, uint32_t **ptrp)
{
   if (!stream->batching || *ptrp == stream->pushbuf->start ||
       getenv("GRATE_BATCH_NOWAIT"))
      return;

   *(*ptrp)++ = host1x_opcode_setclass(1, 0x8, 1);
   *(*ptrp)++ = 0;
   *(*ptrp)++ = host1x_opcode_setclass(stream->channel->class, 0, 0);
}

/*
 * grate_stream_begin(stream)
 *
 * This function verifies that the current buffer has enough room for holding
 * the whole stream (this is computed using num_words and num_relocs). The
 * function blocks until the stream buffer is ready for use.
 */

static int
stream_begin_locked(struct grate_stream *stream, uint32_t **ptrp)
{
   int ret;

   if (!stream) {
      grate_loge("No stream\n");
      return -1;
   }

   /* Another channel may use what the open job writes, and its own job
    * must come after it. */
   struct grate_device *drm = stream->channel->drm;
   if (drm->batch_stream && drm->batch_stream != stream) {
      ret = grate_stream_flush(drm->batch_stream, false);
      if (ret < 0)
         return ret;
   }

   /* Continue the open job */
   if (stream->batching && stream->status == GRATE_STREAM_READY) {
      ret = drm_tegra_pushbuf_begin(stream->pushbuf, stream->num_words, ptrp);
      if (ret != 0) {
         grate_loge("drm_tegra_pushbuf_prepare() failed %d\n", ret);
         return -1;
      }
      stream->status = GRATE_STREAM_CONSTRUCT;
      return 0;
   }

   /* check stream and its state */
   if (stream->status != GRATE_STREAM_FREE) {
      grate_loge("Stream status isn't FREE\n");
      return -1;
   }

   ret = drm_tegra_job_new(stream->channel, &stream->job);
   if (ret != 0) {
      grate_loge("drm_tegra_job_new() failed %d\n", ret);
      return -1;
   }

   ret = drm_tegra_job_get_pushbuf(stream->job, &stream->pushbuf);
   if (ret != 0) {
      grate_loge("drm_tegra_job_get_pushbuf() failed %d\n", ret);
      drm_tegra_job_free(stream->job);
      return -1;
   }

   ret = drm_tegra_pushbuf_begin(stream->pushbuf, stream->num_words, ptrp);
   if (ret != 0) {
      grate_loge("drm_tegra_pushbuf_prepare() failed %d\n", ret);
      drm_tegra_job_free(stream->job);
      return -1;
   }

   stream->status = GRATE_STREAM_CONSTRUCT;
   if (stream->batching) {
      stream->batch_serial = ++drm->batch_serial;
      if (!stream->batch_serial)
         stream->batch_serial = ++drm->batch_serial;
      drm->batch_stream = stream;
   }

   return 0;
}

/* The device lock stays held until grate_stream_end() (or
 * grate_stream_abort()); an error releases it. */
int
grate_stream_begin(struct grate_stream *stream, uint32_t **ptrp)
{
   if (!stream) {
      grate_loge("No stream\n");
      return -1;
   }

   struct grate_device *drm = stream->channel->drm;

   pthread_mutex_lock(&drm->stream_lock);
   int ret = stream_begin_locked(stream, ptrp);
   if (ret != 0)
      pthread_mutex_unlock(&drm->stream_lock);
   return ret;
}

static int
__grate_stream_get_channel_mapping(struct grate_stream *stream,
                                   struct grate_bo *bo,
                                   uint32_t flags,
                                   struct drm_tegra_mapping **mapping)
{
   struct drm_tegra_mapping* bo_mapping = NULL;
   int ret = 0;
   if (!stream || !bo || !mapping) {
       assert(0);
       return -EINVAL;
   }
   assert((flags & !DRM_TEGRA_CHANNEL_MAP_READ_WRITE) == 0);
   assert((flags & DRM_TEGRA_CHANNEL_MAP_READ_WRITE) != 0);

   util_dynarray_foreach(&bo->channel_maps, struct drm_tegra_mapping *, mapping) {
      if ((*mapping)->channel == stream->channel) {
         uint32_t mapping_flags = (*mapping)->flags;
         if (mapping_flags == flags) {
            bo_mapping = *mapping;
         }
      }
   }
  
   if (!bo_mapping) {
      ret = drm_tegra_channel_map(stream->channel, bo, flags, &bo_mapping);
      if (ret < 0) {
         stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
         grate_loge("drm_tegra_channel_map() failed: %d\n", ret);
         return ret;
      }
      
      util_dynarray_append_typed(&bo->channel_maps, struct drm_tegra_mapping *, bo_mapping);
   }
   
   if (ret == 0)
      *mapping = bo_mapping;

   if (ret == 0 && stream->batching && bo->open_batch != stream->batch_serial) {
      bo->open_batch = stream->batch_serial;
      util_dynarray_append_typed(&stream->batch_bos, struct grate_bo *,
                                 grate_bo_ref(bo));
   }

   return ret;
}

/*
 * grate_stream_push_reloc(stream, h, offset)
 *
 * Push a memory reference to the stream.
 */

static int
push_reloc(struct grate_stream *stream, uint32_t **ptrp,
           struct grate_bo *bo, unsigned offset, uint32_t flags)
{
   int ret;
   struct drm_tegra_mapping *mapping = NULL;
   
   ret = __grate_stream_get_channel_mapping(stream, bo, DRM_TEGRA_CHANNEL_MAP_READ_WRITE, &mapping);
   if (ret < 0)
      return ret;

   ret = drm_tegra_pushbuf_relocate(stream->pushbuf, ptrp, mapping, 
                                    offset, 0, flags);
   if (ret < 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      grate_loge("drm_tegra_pushbuf_relocate() failed %d\n", ret);
      return ret;
   }

   return ret;
}

int
grate_stream_push_reloc(struct grate_stream *stream, uint32_t **ptrp,
                        struct grate_bo *bo, unsigned offset)
{
   return push_reloc(stream, ptrp, bo, offset, 0);
}

int
grate_stream_push_read_reloc(struct grate_stream *stream, uint32_t **ptrp,
                             struct grate_bo *bo, unsigned offset)
{
   return push_reloc(stream, ptrp, bo, offset, DRM_TEGRA_RELOC_READ_ONLY);
}

int grate_stream_push_sync_cond(struct grate_stream *stream, uint32_t **ptrp,
                                enum drm_tegra_sync_cond cond)
{
   int ret;

   assert(stream && stream->status == GRATE_STREAM_CONSTRUCT);

   ret = drm_tegra_pushbuf_sync_cond(stream->pushbuf, ptrp, stream->syncpt, cond);
   if (ret < 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
   }
   
   return ret;
}

/*
 * grate_stream_end(stream)
 *
 * Mark end of stream. This function pushes last syncpoint increment for
 * marking end of stream.
 */
 
static int
stream_end_locked(struct grate_stream *stream, uint32_t **ptrp)
{
   int ret;

   if (!(stream && stream->status == GRATE_STREAM_CONSTRUCT)) {
      grate_loge("Stream status isn't CONSTRUCT\n");
      return -1;
   }
   
   ret = grate_stream_push_sync_cond(stream, ptrp, DRM_TEGRA_SYNC_COND_OP_DONE);
   if (ret < 0) {
      grate_loge("grate_stream_push_sync_cond() failed: %d\n", ret);
      return ret;
   }
   
   if (*ptrp >= stream->pushbuf->end) {
      grate_loge("pushbuf ptr overflow %p pushbuf end %p\n", *ptrp, stream->pushbuf->end);
      return 1;
   }
   assert(stream->pushbuf->start < *ptrp);

   if (stream->batching) {
      /* the job's words end here; the next draw appends after them */
      stream->pushbuf->ptr = *ptrp;
      ret = 0;
   } else {
      ret = drm_tegra_pushbuf_end(stream->pushbuf, *ptrp);
   }
   *ptrp = 0;
   if (ret != 0) {
      stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
      grate_loge("drm_tegra_pushbuf_sync() failed %d\n", ret);
      return -1;
   }

   stream->status = GRATE_STREAM_READY;

   return 0;
}

int
grate_stream_end(struct grate_stream *stream, uint32_t **ptrp)
{
   /* only a stream in CONSTRUCT holds the device lock, from its begin */
   const bool open = stream && stream->status == GRATE_STREAM_CONSTRUCT;
   struct grate_device *drm = open ? stream->channel->drm : NULL;
   int ret = stream_end_locked(stream, ptrp);

   if (open)
      pthread_mutex_unlock(&drm->stream_lock);
   return ret;
}

/*
 * grate_stream_abort(stream, relocs_before, drop_job)
 *
 * Give up a draw after grate_stream_begin(), without grate_stream_end(): the
 * relocations it added go, the words were never committed, and the state
 * the draw cached was never sent. With drop_job, or when the draw opened
 * the job, the job goes too. Releases the device lock.
 */

void
grate_stream_abort(struct grate_stream *stream, unsigned relocs_before,
                   bool drop_job)
{
   if (!stream || stream->status != GRATE_STREAM_CONSTRUCT)
      return;

   struct grate_device *drm = stream->channel->drm;

   if (stream->batching && !drop_job &&
       stream->pushbuf->ptr != stream->pushbuf->start) {
      stream->job->num_buffers = relocs_before;
      stream->state_serial = 0;
      stream->status = GRATE_STREAM_READY;
   } else {
      if (drm->batch_stream == stream)
         drm->batch_stream = NULL;
      stream_drop_job(stream);
   }

   pthread_mutex_unlock(&drm->stream_lock);
}

/*
 * grate_reloc (variable, handle, offset)
 *
 * This function creates a reloc allocation. The function should be used in
 * conjunction with grate_stream_push_words.
 */

struct grate_reloc
grate_reloc(const void *var_ptr, struct grate_bo *bo,
            uint32_t offset, uint32_t var_offset)
{
   struct grate_reloc reloc = {var_ptr, bo, offset, var_offset};
   return reloc;
}

/*
 * grate_stream_push_words(stream, addr, words, ...)
 *
 * Push words from given address to stream. The function takes
 * reloc structs as its argument. You can generate the structs with grate_reloc
 * function.
 */

int grate_stream_push_words(struct grate_stream *stream, uint32_t **ptrp, const uint32_t *src_buf,
                            unsigned src_words, int num_relocs, ...)
{
   struct grate_reloc reloc_arg;
   struct drm_tegra_mapping *mapping;
   va_list ap;
   uint32_t *pushbuf_ptr;
   int ret = 0;

   if (!(stream && stream->status == GRATE_STREAM_CONSTRUCT)) {
      grate_loge("Stream status isn't CONSTRUCT\n");
      return -1;
   }

   /* Copy the contents */
   memcpy(*ptrp, src_buf, src_words * sizeof(uint32_t));

   /* Copy relocs */
   va_start(ap, num_relocs);
   for (; num_relocs; num_relocs--) {
      reloc_arg = va_arg(ap, struct grate_reloc);

      pushbuf_ptr = *ptrp + (reloc_arg.var_offset / sizeof(uint32_t));

      mapping = NULL;
      ret = __grate_stream_get_channel_mapping(stream, reloc_arg.bo, DRM_TEGRA_CHANNEL_MAP_READ_WRITE, &mapping);
      if (ret < 0)
         break;

      ret = drm_tegra_pushbuf_relocate(stream->pushbuf,
                                       &pushbuf_ptr, mapping,
                                       reloc_arg.offset, 0, 0);
      if (ret != 0) {
         stream->status = GRATE_STREAM_CONSTRUCTION_FAILED;
         grate_loge("__grate_stream_get_channel_mapping() failed %d\n", ret);
         break;
      }
   }
   va_end(ap);

   *ptrp += src_words;

   return ret ? -1 : 0;
}
