/*
 * Copyright (c) 2016 Dmitry Osipenko <digetx@gmail.com>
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
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 * Authors:
 *	Arto Merilainen <amerilainen@nvidia.com>
 */

#ifndef GRATE_STREAM_H_
#define GRATE_STREAM_H_

#include <stdint.h>

#include <stdbool.h>
#include "tegra.h"
#include "util/u_dynarray.h"

#define GRATE_PUSHBUF_WORD(ptr, value) *(ptr)++ = (value)

enum grate_stream_status {
   GRATE_STREAM_FREE,
   GRATE_STREAM_CONSTRUCT,
   GRATE_STREAM_CONSTRUCTION_FAILED,
   GRATE_STREAM_READY,
};

#define GRATE_BATCH_MAX_WORDS 4096
/* The kernel rejects a submit with more relocations than this
 * (DRM_TEGRA_BO_TABLE_MAX_ENTRIES_NUM); one reloc is one slot, even for a
 * buffer that was relocated before. */
#define GRATE_BATCH_MAX_RELOCS 64

/* One group of state words of a draw (render targets, textures, ...) as it
 * was emitted into the open job, with its relocations, so the next draw of
 * the same job can leave it out when it would write the same thing. */
#define GRATE_STATE_GROUPS 12

struct grate_state_reloc {
   uint32_t mapping, flags, shift, rel_word;
   uint64_t target_offset;
};

struct grate_state_group {
   bool valid;
   unsigned nwords, nrelocs;
   uint32_t *words;
   struct grate_state_reloc *relocs;
};

struct grate_state_mark {
   uint32_t *ptr;
   unsigned relocs;
};

struct grate_stream {
   enum grate_stream_status status;

   struct drm_tegra_job *job;
   struct drm_tegra_channel *channel;
   struct drm_tegra_syncpoint *syncpt;

   struct drm_tegra_pushbuf *pushbuf;

   int num_words;

   /* A batching stream keeps its job open across draws, like NVIDIA's
    * NvRmStream: the job is submitted when it is full, or when the CPU or
    * another channel needs what the GPU has not been given yet. */
   bool batching;
   uint32_t batch_serial;           /* 0 when no job is open */
   struct util_dynarray batch_bos;  /* the BOs of the open job, referenced */

   /* what the open job has written per state group, valid for state_serial */
   uint32_t state_serial;
   struct grate_state_group state_groups[GRATE_STATE_GROUPS];
};

struct grate_reloc {
   const void *addr;
   struct grate_bo *bo;
   uint32_t offset;
   unsigned var_offset;
};

/* Stream operations */
int
grate_stream_create(struct grate_device *drm,
                    struct drm_tegra_channel *channel,
                    struct grate_stream *stream,
                    uint32_t words_num, bool batching);
void
grate_stream_destroy(struct grate_stream *stream);

int
grate_stream_begin(struct grate_stream *stream, uint32_t **ptrp);

int
grate_stream_end(struct grate_stream *stream, uint32_t **ptrp);

int
grate_stream_flush(struct grate_stream *stream, bool wait);

/* Give up a draw after grate_stream_begin(): see grate_stream.c. */
void
grate_stream_abort(struct grate_stream *stream, unsigned relocs_before,
                   bool drop_job);

/* After the draw's grate_stream_end(): submit the open job if it is full. */
int
grate_stream_commit(struct grate_stream *stream);

/* The relocations in the open job, 0 when there is none. */
unsigned
grate_stream_open_relocs(const struct grate_stream *stream);

/* Leave out a state group that the open job already holds unchanged. Call
 * grate_stream_state_begin() before emitting the group and
 * grate_stream_state_end() after: it returns true when the group was the
 * same as the draw before in this job and has been taken out again (words
 * and relocations). The groups in GRATE_STATE_DIFF (hex mask, default fff = all)
 * take part. */
struct grate_state_mark
grate_stream_state_begin(struct grate_stream *stream, uint32_t *ptr);
bool
grate_stream_state_end(struct grate_stream *stream, unsigned group,
                       struct grate_state_mark mark, uint32_t **ptrp);

/* After grate_stream_begin(): wait for the open job's last increment before
 * the next draw writes state. */
void
grate_stream_wait_last(struct grate_stream *stream, uint32_t **ptrp);

/* Before grate_stream_begin(): submit the open job if a draw with this many
 * relocations would not fit it. */
int
grate_stream_reserve(struct grate_stream *stream, unsigned relocs);

/* for a buffer the GPU only reads */
int
grate_stream_push_read_reloc(struct grate_stream *stream, uint32_t **ptrp,
                             struct grate_bo *bo, unsigned offset);

int
grate_stream_push_reloc(struct grate_stream *stream, uint32_t **ptrp,
                        struct grate_bo *bo, unsigned offset);

int
grate_stream_push_sync_cond(struct grate_stream *stream, uint32_t **ptrp,
                            enum drm_tegra_sync_cond cond);

struct grate_reloc
grate_reloc(const void *var_ptr, struct grate_bo *bo,
            uint32_t offset, uint32_t var_offset);

int
grate_stream_push_words(struct grate_stream *stream, uint32_t **ptrp, const uint32_t *src_buf,
                        unsigned src_words, int num_relocs, ...);

#endif
