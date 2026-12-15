/*
 * GRATE_PROF=1 profiler, see grate_prof.h.
 *
 * Scopes nest and are timed exclusively: a scope's time does not include the
 * scopes inside it, so the lines of the report add up to the time spent in
 * the driver. What is left of the wall clock is the application, the state
 * tracker and the compositor. A report goes to stderr about once a second.
 *
 * The state is per thread: a compositor or shell renders from several
 * threads, and one shared scope stack mixes their times (a thread blocked in
 * a flush would be booked to whatever scope another thread had open). Each
 * thread reports its own windows, the header line ends with its tid.
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_state.h"
#include "util/os_time.h"

#include "grate_prof.h"

bool grate_prof_on;
bool grate_prof_sync;
bool grate_prof_jobs;

#define MAX_DEPTH 8

struct scope {
   enum grate_prof_id id;
   int64_t start;
   int64_t child;
};

static __thread struct {
   struct scope stack[MAX_DEPTH];
   unsigned depth;
   int64_t self[GRATE_PROF_COUNT];
   uint64_t calls[GRATE_PROF_COUNT];
   int64_t window_start;
   uint64_t frames;
   uint64_t draws;
   uint64_t vertices;
   unsigned tid;
} prof;

static const char *const names[GRATE_PROF_COUNT] = {
   [GRATE_PROF_DRAW] = "draw (checks, indices)",
   [GRATE_PROF_TEXTURES] = "prepare textures",
   [GRATE_PROF_STREAM] = "stream begin",
   [GRATE_PROF_STATE] = "state build",
   [GRATE_PROF_SUBMIT] = "job submit",
   [GRATE_PROF_WAIT_BO] = "wait for BO",
   [GRATE_PROF_WAIT_DRAIN] = "wait for GPU (drain)",
   [GRATE_PROF_BLIT] = "blit",
   [GRATE_PROF_CLEAR] = "clear",
   [GRATE_PROF_MAP] = "map/unmap/upload",
   [GRATE_PROF_COMPILE] = "shader compile",
   [GRATE_PROF_FLUSH] = "flush (other)",
};

void
grate_prof_init(void)
{
   const char *env = getenv("GRATE_PROF");

   if (!env || !*env || env[0] == '0')
      return;
   grate_prof_on = true;
   grate_prof_sync = env[0] == '2' || env[0] == '3';
   grate_prof_jobs = env[0] == '3';
}

static void
report(int64_t now)
{
   double wall = (now - prof.window_start) / 1e9;
   int64_t in_driver = 0;
   double frames = prof.frames ? prof.frames : 1;

   for (unsigned i = 0; i < GRATE_PROF_COUNT; i++)
      in_driver += prof.self[i];

   fprintf(stderr,
           "grate-prof: %.2f s  %.1f fps  %" PRIu64 " draws (%.0f/frame)  "
           "%" PRIu64 " vertices  tid %u\n",
           wall, prof.frames / wall, prof.draws, prof.draws / frames,
           prof.vertices, prof.tid);
   fprintf(stderr, "grate-prof:   %-24s %9s %7s %9s\n", "", "ms/frame",
           "%wall", "calls");
   for (unsigned i = 0; i < GRATE_PROF_COUNT; i++) {
      if (!prof.calls[i])
         continue;
      fprintf(stderr, "grate-prof:   %-24s %9.3f %6.1f%% %9" PRIu64 "\n",
              names[i], prof.self[i] / 1e6 / frames,
              100.0 * prof.self[i] / (wall * 1e9), prof.calls[i]);
   }
   fprintf(stderr, "grate-prof:   %-24s %9.3f %6.1f%%\n",
           "driver total", in_driver / 1e6 / frames,
           100.0 * in_driver / (wall * 1e9));
   fprintf(stderr, "grate-prof:   %-24s %9.3f %6.1f%%\n",
           "outside driver (app/st)", (wall * 1e9 - in_driver) / 1e6 / frames,
           100.0 * (1.0 - in_driver / (wall * 1e9)));

   for (unsigned i = 0; i < GRATE_PROF_COUNT; i++) {
      prof.self[i] = 0;
      prof.calls[i] = 0;
   }
   prof.frames = prof.draws = prof.vertices = 0;
   prof.window_start = now;
}

void
grate_prof_enter(enum grate_prof_id id)
{
   if (prof.depth >= MAX_DEPTH)
      return;
   if (!prof.tid) {
      prof.tid = syscall(SYS_gettid);
      prof.window_start = os_time_get_nano();
   }
   struct scope *s = &prof.stack[prof.depth++];

   s->id = id;
   s->child = 0;
   s->start = os_time_get_nano();
}

void
grate_prof_leave(void)
{
   if (!prof.depth)
      return;
   int64_t now = os_time_get_nano();
   struct scope *s = &prof.stack[--prof.depth];
   int64_t elapsed = now - s->start;

   prof.self[s->id] += elapsed - s->child;
   prof.calls[s->id]++;
   if (prof.depth)
      prof.stack[prof.depth - 1].child += elapsed;
   else if (now - prof.window_start >= 1000000000)
      report(now);
}

void
grate_prof_count_draw(unsigned vertices)
{
   prof.draws++;
   prof.vertices += vertices;
}

/* Scoped wrappers around the context entry points. */

static struct pipe_context orig;

static void
w_draw_vbo(struct pipe_context *pipe, const struct pipe_draw_info *info,
           unsigned drawid_offset,
           const struct pipe_draw_indirect_info *indirect,
           const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   if (num_draws)
      grate_prof_count_draw(draws[0].count);
   grate_prof_enter(GRATE_PROF_DRAW);
   orig.draw_vbo(pipe, info, drawid_offset, indirect, draws, num_draws);
   grate_prof_leave();
}

static void
w_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
        unsigned flags)
{
   grate_prof_enter(GRATE_PROF_FLUSH);
   orig.flush(pipe, fence, flags);
   grate_prof_leave();
   if (flags & PIPE_FLUSH_END_OF_FRAME)
      prof.frames++;
}

static void
w_blit(struct pipe_context *pipe, const struct pipe_blit_info *info)
{
   grate_prof_enter(GRATE_PROF_BLIT);
   orig.blit(pipe, info);
   grate_prof_leave();
}

static void
w_clear(struct pipe_context *pipe, unsigned buffers,
        uint32_t color_clear_mask, uint8_t stencil_clear_mask,
        const struct pipe_scissor_state *scissor,
        const union pipe_color_union *color, double depth, unsigned stencil)
{
   grate_prof_enter(GRATE_PROF_CLEAR);
   orig.clear(pipe, buffers, color_clear_mask, stencil_clear_mask, scissor,
              color, depth, stencil);
   grate_prof_leave();
}

static void
w_clear_render_target(struct pipe_context *pipe, struct pipe_surface *dst,
                      const union pipe_color_union *color, unsigned dstx,
                      unsigned dsty, unsigned width, unsigned height,
                      bool render_condition_enabled)
{
   grate_prof_enter(GRATE_PROF_CLEAR);
   orig.clear_render_target(pipe, dst, color, dstx, dsty, width, height,
                            render_condition_enabled);
   grate_prof_leave();
}

static void
w_clear_depth_stencil(struct pipe_context *pipe, struct pipe_surface *dst,
                      unsigned clear_flags, double depth, unsigned stencil,
                      unsigned dstx, unsigned dsty, unsigned width,
                      unsigned height, bool render_condition_enabled)
{
   grate_prof_enter(GRATE_PROF_CLEAR);
   orig.clear_depth_stencil(pipe, dst, clear_flags, depth, stencil, dstx, dsty,
                            width, height, render_condition_enabled);
   grate_prof_leave();
}

static void *
w_buffer_map(struct pipe_context *pipe, struct pipe_resource *res,
             unsigned level, unsigned usage, const struct pipe_box *box,
             struct pipe_transfer **out)
{
   grate_prof_enter(GRATE_PROF_MAP);
   void *ret = orig.buffer_map(pipe, res, level, usage, box, out);
   grate_prof_leave();
   return ret;
}

static void *
w_texture_map(struct pipe_context *pipe, struct pipe_resource *res,
              unsigned level, unsigned usage, const struct pipe_box *box,
              struct pipe_transfer **out)
{
   grate_prof_enter(GRATE_PROF_MAP);
   void *ret = orig.texture_map(pipe, res, level, usage, box, out);
   grate_prof_leave();
   return ret;
}

static void
w_buffer_unmap(struct pipe_context *pipe, struct pipe_transfer *transfer)
{
   grate_prof_enter(GRATE_PROF_MAP);
   orig.buffer_unmap(pipe, transfer);
   grate_prof_leave();
}

static void
w_texture_unmap(struct pipe_context *pipe, struct pipe_transfer *transfer)
{
   grate_prof_enter(GRATE_PROF_MAP);
   orig.texture_unmap(pipe, transfer);
   grate_prof_leave();
}

static void
w_buffer_subdata(struct pipe_context *pipe, struct pipe_resource *res,
                 unsigned usage, unsigned offset, unsigned size,
                 const void *data)
{
   grate_prof_enter(GRATE_PROF_MAP);
   orig.buffer_subdata(pipe, res, usage, offset, size, data);
   grate_prof_leave();
}

static void
w_texture_subdata(struct pipe_context *pipe, struct pipe_resource *res,
                  unsigned level, unsigned usage, const struct pipe_box *box,
                  const void *data, unsigned stride, uintptr_t layer_stride)
{
   grate_prof_enter(GRATE_PROF_MAP);
   orig.texture_subdata(pipe, res, level, usage, box, data, stride,
                        layer_stride);
   grate_prof_leave();
}

static void *
w_create_fs_state(struct pipe_context *pipe,
                  const struct pipe_shader_state *templ)
{
   grate_prof_enter(GRATE_PROF_COMPILE);
   void *ret = orig.create_fs_state(pipe, templ);
   grate_prof_leave();
   return ret;
}

static void *
w_create_vs_state(struct pipe_context *pipe,
                  const struct pipe_shader_state *templ)
{
   grate_prof_enter(GRATE_PROF_COMPILE);
   void *ret = orig.create_vs_state(pipe, templ);
   grate_prof_leave();
   return ret;
}

void
grate_prof_wrap_context(struct pipe_context *pipe)
{
   if (!grate_prof_on)
      return;

   /* every context has the same entry points: keep the first, unwrapped set */
   if (!orig.draw_vbo)
      orig = *pipe;
   pipe->draw_vbo = w_draw_vbo;
   pipe->flush = w_flush;
   pipe->blit = w_blit;
   pipe->clear = w_clear;
   pipe->clear_render_target = w_clear_render_target;
   pipe->clear_depth_stencil = w_clear_depth_stencil;
   pipe->buffer_map = w_buffer_map;
   pipe->texture_map = w_texture_map;
   pipe->buffer_unmap = w_buffer_unmap;
   pipe->texture_unmap = w_texture_unmap;
   pipe->buffer_subdata = w_buffer_subdata;
   pipe->texture_subdata = w_texture_subdata;
   pipe->create_fs_state = w_create_fs_state;
   pipe->create_vs_state = w_create_vs_state;
}
