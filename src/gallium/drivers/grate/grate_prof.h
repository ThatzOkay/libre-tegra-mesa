/*
 * GRATE_PROF=1: a per-second report of where the driver spends its time.
 * Off by default; when off the cost is one predictable branch per scope.
 */
#ifndef GRATE_PROF_H
#define GRATE_PROF_H

#include <stdbool.h>

struct pipe_context;

enum grate_prof_id {
   GRATE_PROF_DRAW,        /* draw_vbo itself: checks, pivot, index upload */
   GRATE_PROF_TEXTURES,    /* grate_prepare_textures */
   GRATE_PROF_STREAM,      /* grate_stream_begin: job and pushbuf setup */
   GRATE_PROF_STATE,       /* grate_init_state + grate_emit_state */
   GRATE_PROF_SUBMIT,      /* grate_stream_flush: submit ioctl, gather copy */
   GRATE_PROF_WAIT_BO,     /* fence wait for a BO (map, cross-channel use) */
   GRATE_PROF_WAIT_DRAIN,  /* fence wait for a whole channel (flush, 128 jobs) */
   GRATE_PROF_BLIT,
   GRATE_PROF_CLEAR,
   GRATE_PROF_MAP,         /* transfer map/unmap and sub-data uploads */
   GRATE_PROF_COMPILE,     /* create_fs_state / create_vs_state */
   GRATE_PROF_FLUSH,       /* context flush outside the drain wait */
   GRATE_PROF_COUNT
};

extern bool grate_prof_on;
extern bool grate_prof_sync;
extern bool grate_prof_jobs; /* GRATE_PROF=3: also one line per job */

void grate_prof_init(void);
void grate_prof_enter(enum grate_prof_id id);
void grate_prof_leave(void);
void grate_prof_count_draw(unsigned vertices);
void grate_prof_wrap_context(struct pipe_context *pcontext);

#define GRATE_PROF_ENTER(id) do { \
   if (grate_prof_on) \
      grate_prof_enter(id); \
} while (0)

#define GRATE_PROF_LEAVE() do { \
   if (grate_prof_on) \
      grate_prof_leave(); \
} while (0)

#endif /* GRATE_PROF_H */
