/*
 * Copyright © 2012, 2013 Thierry Reding
 * Copyright © 2013 Erik Faye-Lund
 * Copyright © 2014 NVIDIA Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <assert.h>

#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include <util/os_mman.h>
#include <util/u_atomic.h>
#include <util/macros.h>

#include <xf86drm.h>

#include "drm-uapi/tegra_drm.h"

#include "tegra.h"
#include "grate_common.h"
#include "grate_device.h"
#include "grate_bo.h"
#include <time.h>
#include "grate_stream.h"

static void grate_bo_free(struct grate_bo *bo)
{
    struct grate_device *drm = bo->drm;

    grate_bo_logd(bo, "");

    if (bo->map)
        munmap(bo->map, bo->size);

    drmCloseBufferHandle(drm->fd, bo->handle);
    
    util_dynarray_foreach(&bo->channel_maps, struct drm_tegra_mapping *, mapping) {
       drm_tegra_channel_unmap(*mapping);
    }
    util_dynarray_fini(&bo->channel_maps);

    //Clear BO as GEM handles are reused and we are not removing from bo_map
    memset(bo, 0, sizeof(*bo));
}

static void grate_bo_prepare(struct grate_bo *bo)
{
   p_atomic_set(&bo->refcnt, 1);
   util_dynarray_init(&bo->channel_maps, NULL);
}

struct grate_bo *grate_bo_alloc(struct grate_device *drm, uint32_t size, uint32_t flags)
{
    struct drm_tegra_gem_create args;
    struct grate_bo *bo;
    int err;

    if (!drm || size == 0)
        return NULL;

    memset(&args, 0, sizeof(args));
    args.flags = flags;
    args.size = size;

    err = drmCommandWriteRead(drm->fd, DRM_TEGRA_GEM_CREATE, &args,
                              sizeof(args));
    if (err < 0) {
        grate_loge("failed size %u bytes flags 0x%08X err %d (%s)\n",
           size, flags, err, strerror(-err));
        return NULL;
    }
    
    pthread_mutex_lock(&drm->bo_map_lock);
    bo = grate_lookup_bo(drm, args.handle);
    pthread_mutex_unlock(&drm->bo_map_lock);
    if (!bo) {
       grate_loge("failed to allocate bo slot in the bo_map array");
       drmCloseBufferHandle(drm->fd, bo->handle);
       return NULL;
    }
    
    /* Fresh handle */
    assert(!memcmp(bo, &((struct grate_bo){}), sizeof(*bo)));

    bo->handle = args.handle;
    bo->drm = drm;
    bo->size = args.size;
    bo->flags = flags;

    grate_bo_prepare(bo);

    grate_bo_logd(bo, "");

    return bo;
}

struct grate_bo *grate_bo_ref(struct grate_bo *bo)
{
   if (bo) {
      grate_bo_loge(bo, "");
      ASSERTED int count = p_atomic_inc_return(&bo->refcnt);
      assert(count != 1);
   }

    return bo;
}

void grate_bo_unref(struct grate_bo *bo)
{
   if (!bo)
      return;

   struct grate_device *drm = bo->drm;
   int refcnt = p_atomic_dec_return(&bo->refcnt);
   assert(refcnt >= 0);

   /* Don't return to cache if there are still references */
   if (refcnt)
      return;

   pthread_mutex_lock(&drm->bo_map_lock);

   /* Someone might have imported this BO while we were waiting for the
    * lock, let's make sure it's still not referenced before freeing it.
    */
   if (p_atomic_read(&bo->refcnt) == 0) {
      grate_bo_logd(bo, "");
      grate_bo_free(bo);
   }
   
   pthread_mutex_unlock(&drm->bo_map_lock);
}

int
grate_bo_get_handle(struct grate_bo *bo, uint32_t *handle)
{
    if (!bo || !handle)
        return -EINVAL;

    *handle = bo->handle;

    return 0;
}

/* Who is about to wait (set by the caller, used once): for GRATE_BO_WAIT_LOG */
const char *grate_bo_wait_why;

#define GRATE_WAIT_WHYS 12

static struct {
   const char *why;
   unsigned count, flushed, blocked_waits;
   unsigned long long blocked_us, flush_us, bytes;
} wait_log[GRATE_WAIT_WHYS];

static unsigned long long
wait_now_us(void)
{
   struct timespec ts;

   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (unsigned long long)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static void
wait_log_report(void)
{
   for (unsigned i = 0; i < GRATE_WAIT_WHYS && wait_log[i].why; i++) {
      fprintf(stderr,
              "grate-bowait: %-20s %5u waits, %5u flushed the open job (%llu us), "
              "%5u blocked on the GPU (%llu us), avg size %llu\n",
              wait_log[i].why, wait_log[i].count, wait_log[i].flushed,
              wait_log[i].flush_us, wait_log[i].blocked_waits,
              wait_log[i].blocked_us, wait_log[i].bytes / wait_log[i].count);
   }
   fprintf(stderr, "grate-bowait: --\n");
   memset(wait_log, 0, sizeof(wait_log));
}

/* The draws that use the BO may still sit in the open job. Another thread
 * can be building it: the lock waits for its draw to end. */
static int
submit_open_job(struct grate_bo *bo, bool *flushed)
{
   struct grate_stream *batch;

   pthread_mutex_lock(&bo->drm->stream_lock);
   batch = bo->drm->batch_stream;
   if (bo->open_batch && batch && batch->batch_serial == bo->open_batch) {
      if (batch->status != GRATE_STREAM_READY) {
         pthread_mutex_unlock(&bo->drm->stream_lock);
         grate_bo_loge(bo, "wait on a BO of the job being built\n");
         return -EBUSY;
      }
      int err = grate_stream_flush(batch, false);
      if (err) {
         pthread_mutex_unlock(&bo->drm->stream_lock);
         return err;
      }
      if (flushed)
         *flushed = true;
   }
   pthread_mutex_unlock(&bo->drm->stream_lock);
   return 0;
}

int
grate_bo_submit(struct grate_bo *bo)
{
   return submit_open_job(bo, NULL);
}

/* Wait for the kernel's fences of a shared BO: a dma-buf polls writable once
 * every job using it, of any process, has finished. */
static int
wait_shared(struct grate_bo *bo)
{
   struct pollfd pfd = { .events = POLLOUT };
   int ret;

   ret = drmPrimeHandleToFD(bo->drm->fd, bo->handle, DRM_CLOEXEC, &pfd.fd);
   if (ret < 0)
      return ret;

   do {
      ret = poll(&pfd, 1, 1000);
   } while (ret < 0 && errno == EINTR);
   close(pfd.fd);

   if (ret < 0)
      return -errno;
   return ret ? 0 : -ETIMEDOUT;
}

bool
grate_bo_busy(struct grate_bo *bo)
{
   struct grate_stream *batch;
   bool open;

   pthread_mutex_lock(&bo->drm->stream_lock);
   batch = bo->drm->batch_stream;
   open = bo->open_batch && batch && batch->batch_serial == bo->open_batch;
   pthread_mutex_unlock(&bo->drm->stream_lock);

   return open || (bo->pending_channel &&
                   drm_tegra_fence_wait(&bo->pending, 0, "busy") != 0);
}

int
grate_bo_wait(struct grate_bo *bo)
{
   static int logging = -1;
   const char *why = grate_bo_wait_why ? grate_bo_wait_why : "other";
   unsigned long long t0 = 0, t1 = 0, t2 = 0;
   bool flushed = false, blocked = false;
   int ret = 0;

   grate_bo_wait_why = NULL;
   if (logging < 0)
      logging = getenv("GRATE_BO_WAIT_LOG") != NULL;
   if (logging)
      t0 = wait_now_us();

   ret = submit_open_job(bo, &flushed);
   if (ret)
      return ret;
   if (logging)
      t1 = wait_now_us();
   if (bo->pending_channel) {
      blocked = true;
      ret = drm_tegra_fence_wait(&bo->pending, 1000000000UL, "bo");
   }
   if (!ret && bo->shared)
      ret = wait_shared(bo);

   if (logging) {
      static unsigned long long last_report;
      unsigned i;

      t2 = wait_now_us();
      for (i = 0; i < GRATE_WAIT_WHYS - 1 && wait_log[i].why &&
                  strcmp(wait_log[i].why, why); i++)
         ;
      wait_log[i].why = why;
      wait_log[i].count++;
      wait_log[i].bytes += bo->size;
      if (flushed) {
         wait_log[i].flushed++;
         wait_log[i].flush_us += t1 - t0;
      }
      if (blocked) {
         wait_log[i].blocked_waits++;
         wait_log[i].blocked_us += t2 - t1;
      }
      if (!last_report)
         last_report = t2;
      if (t2 - last_report > 2000000) {
         wait_log_report();
         last_report = t2;
      }
   }
   return ret;
}

int grate_bo_map(struct grate_bo *bo, void **ptr)
{
   int wait_err = grate_bo_wait(bo);
   if (wait_err)
      return wait_err;
   return grate_bo_map_nosync(bo, ptr);
}

/* Map without waiting for the GPU: for ranges the GPU does not use. */
int grate_bo_map_nosync(struct grate_bo *bo, void **ptr)
{
   struct grate_device *drm = bo->drm;

   if (!bo->map) {
      struct drm_tegra_gem_mmap args;
      int err;

      memset(&args, 0, sizeof(args));
      args.handle = bo->handle;

      err = drmCommandWriteRead(drm->fd, DRM_TEGRA_GEM_MMAP, &args,
                                sizeof(args));
      if (err < 0) {
         grate_bo_loge(bo, "failed get mapping offset err %d (%s)\n", err,
                       strerror(-err));
         return -errno;
      }

      bo->offset = args.offset;

      bo->map = os_mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED,
                        drm->fd, bo->offset);
      if (bo->map == MAP_FAILED) {
         grate_bo_loge(bo, "failed to map offset 0x%llX err %d (%s)\n",
                       args.offset, -errno, strerror(errno));
         bo->map = NULL;
         return -errno;
      }

      grate_bo_logd(bo, "success\n");
   }

    if (ptr)
        *ptr = bo->map;

    return 0;
}

int grate_bo_unmap(struct grate_bo *bo)
{
    if (!bo)
        return -EINVAL;

    if (!bo->map)
        return 0;

    /*
     * Keep the CPU mapping of buffers up to 16 MiB until the buffer is
     * freed (grate_bo_free() unmaps it), as other drivers do. Mapping and
     * unmapping on every transfer cost a GEM_MMAP ioctl, an mmap, a page
     * fault per page touched and a TLB flush for each texture or vertex
     * upload, which was most of the CPU time of 2D games streaming a frame
     * per frame (ScummVM). Bigger buffers are still unmapped, to spare the
     * 32-bit address space.
     */
    if (bo->size <= 16 * 1024 * 1024)
        return 0;

    grate_bo_logd(bo, "\n");

    /* Small buffers stay mapped (grate_bo_free unmaps them): a map costs
     * two syscalls and the streaming uploads map the same buffer per draw.
     */
    if (bo->size <= GRATE_BO_KEEP_MAPPED)
        return 0;

    if (munmap(bo->map, bo->size))
        return -errno;

    bo->map = NULL;

    return 0;
}

int grate_bo_export(struct grate_bo *bo, uint32_t flags)
{
   int submit_err = grate_bo_submit(bo);
   if (submit_err)
      return submit_err;
   int fd, err;

   /* DRM_RDWR: the importer (e.g. the compositor) needs to be able to
    * write through this fd too, not just read it -- without it, CPU
    * access to an imported scanout buffer (cursor updates, clears) fails.
    * Ported from grate-surface-rt-48283c9.patch (github.com/grate-driver/
    * mesa#19), which added the same flag at the old drm_tegra_bo_to_dmabuf()
    * call site before that wrapper was folded into this file.
    */
   flags |= DRM_CLOEXEC | DRM_RDWR;

   err = drmPrimeHandleToFD(bo->drm->fd, bo->handle, flags, &fd);
   if (err < 0) {
      grate_bo_loge(bo, "failed err %d strerror(%s)\n", err, strerror(-err));
      return err;
   }

   bo->shared = true;

    return fd;
}

/* off_t, not ssize_t: on a 32-bit build with large-file support, lseek()'s
 * return is 64-bit, and a DMA-BUF (unlike a regular GEM BO fd) has no
 * imposed upper bound on that -- truncating it into ssize_t here would
 * silently wrap before the caller ever gets a chance to range-check it
 * against bo->size's uint32_t. See the overflow check at the grate_bo_import()
 * call site. Ported from grate-surface-rt-48283c9.patch (github.com/
 * grate-driver/mesa#19); this file's own version of that patch's fix.
 */
static off_t
fd_get_size(int fd)
{
   off_t size;

   size = lseek(fd, 0, SEEK_END);
   if (size <= 0)
      return -errno;

   if (lseek(fd, 0, SEEK_SET) != 0)
      return -errno;

   return size;
}

struct grate_bo*
grate_bo_import(struct grate_device *drm, int fd)
{
   struct grate_bo *bo;
   off_t size;
   int err;
   unsigned gem_handle;

   pthread_mutex_lock(&drm->bo_map_lock);

   err = drmPrimeFDToHandle(drm->fd, fd, &gem_handle);
   if (err < 0) {
      grate_loge("drmPrimeFDToHandle err %d strerror(%s)\n", err, strerror(-err));
      pthread_mutex_unlock(&drm->bo_map_lock);
      return NULL;
   }

   bo = grate_lookup_bo(drm, gem_handle);

   if (!bo->size) {
      size = fd_get_size(fd);
      if (size < 0) {
         grate_loge("fd_get_size err %d strerror(%s)\n", (int) size, strerror((int) -size));
         goto error;
      }
      if ((uint64_t)size > UINT32_MAX) {
         grate_loge("fd_get_size %lld overflows bo->size (uint32_t)\n",
                    (long long)size);
         goto error;
      }

      bo->drm = drm;
      bo->size = (uint32_t) size;
      bo->handle = gem_handle;

      grate_bo_prepare(bo);
   } else {
      /* bo->refcnt == 0 can happen if the BO
       * was being released but grate_bo_import() acquired the
       * lock before grate_bo_unref(). In that case, refcnt
       * is 0 and we can't use grate_bo_ref() directly, we
       * have to re-initialize the refcnt().
       * Note that grate_bo_unref() checks
       * refcnt value just after acquiring the lock to
       * make sure the object is not freed if grate_bo_import()
       * acquired it in the meantime.
       */
      if (p_atomic_read(&bo->refcnt) == 0)
         p_atomic_set(&bo->refcnt, 1);
      else
         grate_bo_ref(bo);
   }
   bo->shared = true;
   bo->imported = true;
   pthread_mutex_unlock(&drm->bo_map_lock);
   
   assert(bo->drm != NULL && "post-condition");

   return bo;
   
error:
   memset(bo, 0, sizeof(*bo));
   pthread_mutex_unlock(&drm->bo_map_lock);
   return NULL;
}
