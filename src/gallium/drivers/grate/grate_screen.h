#ifndef GRATE_SCREEN_H
#define GRATE_SCREEN_H

#include "pipe/p_screen.h"
#include "util/slab.h"
#include "util/u_inlines.h"
#include "drm/tegra.h"

struct grate_device;

extern uint32_t grate_debug;

#define GRATE_DEBUG_UNIMPLEMENTED 0x1
#define GRATE_DEBUG_TGSI 0x2
#define GRATE_DEBUG_TRACE 0x4

/* The jobs a flush left on the GPU: the last one per channel, like the
 * fence NVIDIA's NvRmStreamFlush keeps for the next flush to wait on. */
struct grate_fence {
   struct pipe_reference reference;
   unsigned count;
   struct drm_tegra_fence jobs[2];
};

struct grate_screen {
   struct pipe_screen base;

   struct slab_parent_pool transfer_pool;

   int fd;
   struct grate_device *drm;
};

static inline struct grate_screen *
grate_screen(struct pipe_screen *screen)
{
   return (struct grate_screen *)screen;
}

struct pipe_screen *
grate_screen_create(int fd);

#endif
