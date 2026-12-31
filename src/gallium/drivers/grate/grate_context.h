#ifndef GRATE_CONTEXT_H
#define GRATE_CONTEXT_H

#include "util/slab.h"

#include "pipe/p_context.h"
#include "pipe/p_state.h"

#include "grate_common.h"
#include "grate_device.h"
#include "grate_state.h"
#include "grate_stream.h"
#include "tgr_3d.xml.h"

#include "fp/blend.h"

/* Hardware surface slot of the stencil plane (slot 0 is depth, colour output
 * 0 is slot 1 and output i > 0 is slot i + 4, like the Windows driver). */
#define GRATE_STENCIL_SLOT 2

struct grate_framebuffer_state {
   struct pipe_framebuffer_state base;
   int num_rts;
   struct grate_bo *rt_bos[REG_TGR3D_GLOBAL_SURFDESC_LENGTH];
   uint32_t rt_params[REG_TGR3D_GLOBAL_SURFDESC_LENGTH];
   uint32_t rt_offsets[REG_TGR3D_GLOBAL_SURFDESC_LENGTH];
   uint32_t rt_mask;
   /* The bound depth buffer has a stencil plane, bound as surface
    * STENCIL_SLOT. */
   bool has_stencil;
   /* colour target 0 is written with red and blue swapped */
   bool swap_rb;
};

struct grate_channel {
   struct grate_context *context;
   struct grate_stream stream;
};

struct grate_context {
   struct pipe_context base;

   struct grate_device *drm;
   /* per vertex buffer, set for the current draw when the buffer is shadowed:
    * the upload holding the range, and what to add to an offset into it */
   struct {
      struct pipe_resource *resource;
      unsigned delta;
   } vb_upload[PIPE_MAX_ATTRIBS];

   struct grate_bo *spill_bo;
   unsigned spill_size;
   /* the registers of the pixels in flight between the epochs of a
    * fragment program, see emit_epochs() */
   struct grate_bo *pixel_spill_bo;
   /* the fragment constants of the draws, one slice per draw (see
    * emit_epochs()): a ring, so a draw never writes what the GPU reads */
   struct grate_bo *const_ring_bo;
   unsigned const_ring_offset;
   struct grate_channel *gr2d;
   struct grate_channel *gr3d;

   struct grate_framebuffer_state framebuffer;

   struct slab_child_pool transfer_pool;

   struct grate_vertex_state *vs;
   struct grate_vertexbuf_state vbs;
   struct pipe_constant_buffer constant_buffer[PIPE_MAX_CONSTANT_BUFFERS]; // ??, stolen from other drivers but no idea

   uint32_t blend_key; /* grate_fp_blend_key(), 0 = not blending */
   struct pipe_blend_color blend_color;

   /* Dual-source blending is drawn in passes, see fp/blend.h. */
   bool blend_dual;
   struct grate_fp_dual_plan dual_plan;
   uint32_t dual_keys[GRATE_FP_DUAL_MAX_PASSES];
   unsigned dual_pass; /* 1-based pass being drawn, 0 = none */

   struct grate_zsa_state *zsa;
   struct pipe_stencil_ref stencil_ref;
   struct grate_rasterizer_state *rast;

   struct grate_vertex_shader_state *vshader;
   struct grate_fragment_shader_state *fshader;

   struct pipe_sampler_view *sampler_views[16];
   struct pipe_sampler_state *samplers[16];
   bool warned_sampler;

   struct pipe_scissor_state scissor;
   uint32_t no_scissor[3];
   uint32_t viewport[10];
   float viewport_z_scale, viewport_z_translate;
   /* viewport rectangle in framebuffer pixels, for the scissor */
   int viewport_minx, viewport_miny, viewport_maxx, viewport_maxy;
   bool has_viewport;
   uint32_t guardband[4];
   bool y_invert;
};

static inline struct grate_context *
grate_context(struct pipe_context *context)
{
   return (struct grate_context *)context;
}

struct pipe_context *
grate_screen_context_create(struct pipe_screen *pscreen,
                            void *priv, unsigned flags);

#endif
