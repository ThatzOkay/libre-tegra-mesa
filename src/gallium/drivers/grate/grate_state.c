#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "util/format/u_format.h"
#include "util/u_bitcast.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_framebuffer.h"
#include "util/u_prim.h"

#include "grate_compiler.h"
#include "grate_bo.h"
#include "grate_common.h"
#include "grate_context.h"
#include "grate_program.h"
#include "grate_resource.h"
#include "grate_state.h"
#include "fp/blend.h"
#include "pipe/p_shader_tokens.h"

#include "host1x01_hardware.h"

static void
grate_set_sample_mask(struct pipe_context *pcontext,
                      unsigned int sample_mask)
{
   grate_unimplemented();
}

static void
grate_set_constant_buffer(struct pipe_context *pcontext, enum mesa_shader_stage shader,
                          uint index, const struct pipe_constant_buffer *buffer)
{
   struct grate_context *context = grate_context(pcontext);

   assert(index == 0);
   assert(!buffer || buffer->user_buffer);

   util_copy_constant_buffer(&context->constant_buffer[shader], buffer);
}

/*
 * The render target formats name their channels in the opposite order to
 * the texture formats: B8G8R8A8 memory is the R8G8B8A8 render target and
 * the B8G8R8A8 texture. The 16-bit formats have no such twin. Their render
 * target codes B5G6R5, B5G5R5A1 and B4G4R4A4 write the right layout but
 * with red and blue swapped (measured, tools/deqp/fbo16.c: A4B4G4R4, the
 * texture code of B4G4R4A4 memory, scrambled the channels), so the program
 * stores them swapped (grate_fp_output.swap_rb).
 */
static unsigned
grate_rt_format(unsigned texture_format, bool *swap_rb)
{
   *swap_rb = true;
   switch (texture_format) {
   case TGR3D_SURF_FORMAT_B5G6R5:
      return TGR3D_SURF_FORMAT_B5G6R5;
   case TGR3D_SURF_FORMAT_B5G5R5A1:
      return TGR3D_SURF_FORMAT_B5G5R5A1;
   case TGR3D_SURF_FORMAT_A4B4G4R4:
      return TGR3D_SURF_FORMAT_B4G4R4A4;
   default:
      *swap_rb = false;
      return texture_format;
   }
}

static void
grate_add_render_target(struct grate_context *context,
                        const struct pipe_surface *ref, unsigned int slot,
                        bool stencil_plane)
{
   if (!ref->texture) {
      fprintf(stderr, "%s: texture at %p null!", __func__, ref);
      assert(0);
      return;
   }
   if (slot >= REG_TGR3D_GLOBAL_SURFDESC_LENGTH) {
      fprintf(stderr, "%s: Reached max render targets!", __func__);
      assert(0);
      return;
   }
   struct grate_resource *res = grate_resource(ref->texture);
   uint32_t rt_params;

   /* The S8 plane that follows the depth plane in the same buffer, or the
    * whole buffer of a stencil-only format. */
   const bool stencil_only = stencil_plane && !res->stencil_offset;

   if (stencil_plane) {
      rt_params = TGR3D_GLOBAL_SURFDESC_SURF_FORMAT(TGR3D_SURF_FORMAT_S8);
      rt_params |= TGR3D_GLOBAL_SURFDESC_ARRAY_STRIDE(
         stencil_only ? res->level_pitch[ref->level] : res->stencil_pitch);
   } else {
      bool swap_rb;
      rt_params = TGR3D_GLOBAL_SURFDESC_SURF_FORMAT(
         grate_rt_format(res->format, &swap_rb));
      if (slot == 1)
         context->framebuffer.swap_rb = swap_rb;
      rt_params |=
         TGR3D_GLOBAL_SURFDESC_ARRAY_STRIDE(res->level_pitch[ref->level]);
   }
   rt_params |= TGR3D_GLOBAL_SURFDESC_STRUCTURE(res->tiled);

   context->framebuffer.rt_params[slot] = rt_params;
   context->framebuffer.rt_bos[slot] = res->bo;
   context->framebuffer.rt_offsets[slot] =
      stencil_plane && !stencil_only ? res->stencil_offset
                                     : res->level_offset[ref->level];
   context->framebuffer.rt_mask |= 1u << slot;
   context->framebuffer.num_rts =
      MAX2(context->framebuffer.num_rts, slot + 1);
}

static void
grate_set_framebuffer_state(struct pipe_context *pcontext,
                            const struct pipe_framebuffer_state *framebuffer)
{
   struct grate_context *context = grate_context(pcontext);
   struct pipe_framebuffer_state *cso = &context->framebuffer.base;
   context->framebuffer.rt_mask = 0;
   context->framebuffer.num_rts = 0;
   context->framebuffer.has_stencil = false;
   context->framebuffer.swap_rb = false;

   util_copy_framebuffer_state(cso, framebuffer);

   /* Slot 0 is the fixed depth target. Keep colour output i at i + 1,
    * even without depth, matching the fragment compiler's DW stores.
    */
   for (unsigned int i = 0; i < framebuffer->nr_cbufs; i++) {
      if (framebuffer->cbufs[i].texture)
         grate_add_render_target(context, &framebuffer->cbufs[i], i + 1,
                                 false);
   }
   
   if (framebuffer->zsbuf.texture) {
      /* A stencil-only buffer (GL_STENCIL_INDEX8) is only the stencil
       * target: bound as the depth target too, its stencil test never
       * ran. */
      const bool stencil_only =
         !util_format_has_depth(
            util_format_description(framebuffer->zsbuf.format));

      if (!stencil_only)
         grate_add_render_target(context, &framebuffer->zsbuf, 0, false);

      if (stencil_only ||
          grate_resource(framebuffer->zsbuf.texture)->stencil_offset) {
         /* Windows puts colour output n > 0 at slot n + 4 to keep slot 2 for
          * stencil; we use n + 1, so a second colour buffer would share the
          * slot. OpenGL ES 2 has one colour buffer: give up stencil rather
          * than corrupt it. */
         if (framebuffer->nr_cbufs > GRATE_STENCIL_SLOT - 1 &&
             framebuffer->cbufs[GRATE_STENCIL_SLOT - 1].texture) {
            fprintf(stderr, "GRATE: stencil is not available with more than "
                            "one colour buffer\n");
         } else {
            grate_add_render_target(context, &framebuffer->zsbuf,
                                    GRATE_STENCIL_SLOT, true);
            context->framebuffer.has_stencil = true;
         }
      }
   }

   /* prepare the scissor-registers for the non-scissor case */
   context->no_scissor[0]  = host1x_opcode_incr(REG_TGR3D_SU_SCISSOR_X, 2);
   context->no_scissor[1]  = TGR3D_SU_SCISSOR_X_MIN(0);
   context->no_scissor[1] |= TGR3D_SU_SCISSOR_X_MAX(framebuffer->width);
   context->no_scissor[2]  = TGR3D_SU_SCISSOR_Y_MIN(0);
   context->no_scissor[2] |= TGR3D_SU_SCISSOR_Y_MAX(framebuffer->height);
}

static void
grate_set_polygon_stipple(struct pipe_context *pcontext,
                          const struct pipe_poly_stipple *stipple)
{
   grate_unimplemented();
}

static void
grate_set_scissor_states(struct pipe_context *pcontext,
                         unsigned start_slot,
                         unsigned num_scissors,
                         const struct pipe_scissor_state * scissors)
{
   assert(start_slot == 0 && num_scissors == 1);
   grate_context(pcontext)->scissor = scissors[0];
}

static void
grate_set_viewport_states(struct pipe_context *pcontext,
                          unsigned start_slot,
                          unsigned num_viewports,
                          const struct pipe_viewport_state *viewports)
{
   struct grate_context *context = grate_context(pcontext);
   /* 2.0f ** -21, exact in float -- powf() isn't a compile-time constant
    * expression in standard C; GCC accepts it as an extension, clang
    * doesn't. */
   static const float zeps = 0x1p-21f;
   unsigned int hw_scale;

   if (context->drm->soc_id == DRM_TEGRA_SOC_T114)
      hw_scale = 0xFFFFFF;
   else
      hw_scale = 0xFFFFF;

   assert(num_viewports == 1);
   assert(start_slot == 0);

   context->viewport_z_scale = viewports[0].scale[2];
   context->viewport_z_translate = viewports[0].translate[2];
   context->viewport[0] = host1x_opcode_incr(REG_TGR3D_SU_VIEWPORT_X, 6);
   context->viewport[1] = u_bitcast_f2u(viewports[0].translate[0] * 16.0f);
   context->viewport[2] = u_bitcast_f2u(viewports[0].translate[1] * 16.0f);
   /* The depth range, scaled into [0, 1 - 2 * zeps] for the setup unit (the
    * hardware depth stays below 1.0). It can be reversed (near > far) or
    * empty (near == far); the depth unit kills outside [QR_Z_MIN, QR_Z_MAX],
    * which are the smaller and the larger end of the range as given, rounded
    * outwards (0 and 0xfffff for the full range). */
   const float near = viewports[0].translate[2] - viewports[0].scale[2];
   const float far = viewports[0].translate[2] + viewports[0].scale[2];
   const float shrink = 1.0f - 2.0f * zeps;
   context->viewport[3] = u_bitcast_f2u((near + far) * 0.5f * shrink);
   context->viewport[4] = u_bitcast_f2u(viewports[0].scale[0] * 16.0f);
   context->viewport[5] = u_bitcast_f2u(viewports[0].scale[1] * 16.0f);
   context->viewport[6] = u_bitcast_f2u((far - near) * 0.5f * shrink);

   const float z_min = CLAMP(MIN2(near, far), 0.0f, 1.0f);
   const float z_max = CLAMP(MAX2(near, far), 0.0f, 1.0f);
   context->viewport[7] = host1x_opcode_incr(REG_TGR3D_QR_Z_MIN, 2);
   context->viewport[8] = (uint32_t)floorf(z_min * hw_scale);
   context->viewport[9] = MIN2((uint32_t)ceilf(z_max * hw_scale), hw_scale);

   assert(viewports[0].scale[0] >= 0.0f);
   float max_x = fabs(viewports[0].translate[0]);
   float max_y = fabs(viewports[0].translate[1]);
   float scale_x = viewports[0].scale[0];
   float scale_y = fabs(viewports[0].scale[1]);
   context->guardband[0] = host1x_opcode_incr(REG_TGR3D_SU_GUARDBAND_W, 3);
   context->guardband[1] = u_bitcast_f2u((3967 - max_x) / scale_x);
   context->guardband[2] = u_bitcast_f2u((3967 - max_y) / scale_y);
   /* The setup unit clips against the depth guard band: 1.0 is the near
    * and far planes. (6.99 let primitives through that cross them, and the
    * depth unit kills what is outside only while the depth test is on.) */
   context->guardband[3] = u_bitcast_f2u(1.0f);

   context->y_invert = viewports[0].scale[1] < 0.0f;

   /* The guard band lets the hardware rasterize far outside the viewport
    * instead of clipping to it, so the pixels outside the viewport have to
    * be cut by the scissor (see emit_scissor()). Without it, a primitive
    * that is bigger than its viewport, such as the single oversized
    * triangle DOSBox Staging and others draw for a letterboxed image,
    * spills over the borders. */
   context->viewport_minx = floorf(viewports[0].translate[0] - scale_x);
   context->viewport_maxx = ceilf(viewports[0].translate[0] + scale_x);
   context->viewport_miny = floorf(viewports[0].translate[1] - scale_y);
   context->viewport_maxy = ceilf(viewports[0].translate[1] + scale_y);
   context->has_viewport = true;
}

static void
grate_set_vertex_buffers(struct pipe_context *pcontext,
                         unsigned count,
                         const struct pipe_vertex_buffer *buffer)
{
   struct grate_context *context = grate_context(pcontext);
   struct grate_vertexbuf_state *vbs = &context->vbs;

   util_set_vertex_buffers_mask(vbs->vb, &vbs->enabled, buffer, count);
   vbs->count = util_last_bit(vbs->enabled);
}


static void
grate_set_sampler_views(struct pipe_context *pctx, mesa_shader_stage shader,
                        unsigned start_slot, unsigned num_views,
                        unsigned unbind_num_trailing_slots,
                        struct pipe_sampler_view **views)
{
   struct grate_context *ctx = grate_context(pctx);
   assert(shader == MESA_SHADER_FRAGMENT);
   assert(start_slot + num_views + unbind_num_trailing_slots <= 16);
   for (unsigned i = 0; i < num_views; i++)
      pipe_sampler_view_reference(&ctx->sampler_views[start_slot + i],
                                  views ? views[i] : NULL);
   for (unsigned i = 0; i < unbind_num_trailing_slots; i++)
      pipe_sampler_view_reference(
         &ctx->sampler_views[start_slot + num_views + i], NULL);
}

static void
grate_set_blend_color(struct pipe_context *pctx,
                      const struct pipe_blend_color *blend_color)
{
   /* Written with every draw that blends with it (emit_program). */
   grate_context(pctx)->blend_color = *blend_color;
}

static void
grate_set_stencil_ref(struct pipe_context *pctx,
                      const struct pipe_stencil_ref stencil_ref)
{
   /* Emitted with every draw (emit_stencil_state). */
   grate_context(pctx)->stencil_ref = stencil_ref;
}

static void
grate_fp_state_bind(struct pipe_context *pctx, void *hwcso)
{
   grate_unimplemented();
}

static void
grate_vp_state_bind(struct pipe_context *pctx, void *hwcso)
{
   grate_unimplemented();
}

void
grate_context_state_init(struct pipe_context *pcontext)
{
   pcontext->set_blend_color = grate_set_blend_color;
   pcontext->set_stencil_ref = grate_set_stencil_ref;
   pcontext->bind_fs_state = grate_fp_state_bind;
   pcontext->bind_vs_state = grate_vp_state_bind;
   pcontext->set_sample_mask = grate_set_sample_mask;
   pcontext->set_constant_buffer = grate_set_constant_buffer;
   pcontext->set_framebuffer_state = grate_set_framebuffer_state;
   pcontext->set_polygon_stipple = grate_set_polygon_stipple;
   pcontext->set_scissor_states = grate_set_scissor_states;
   pcontext->set_viewport_states = grate_set_viewport_states;
   pcontext->set_sampler_views = grate_set_sampler_views;
   pcontext->set_vertex_buffers = grate_set_vertex_buffers;
}

static void *
grate_create_blend_state(struct pipe_context *pcontext,
                         const struct pipe_blend_state *template)
{
   struct pipe_blend_state *so = CALLOC_STRUCT(pipe_blend_state);
   if (!so)
      return NULL;

   *so = *template;

   return so;
}

static void
grate_bind_blend_state(struct pipe_context *pcontext, void *so)
{
   const struct pipe_blend_state *blend = so;
   struct grate_context *ctx = grate_context(pcontext);
   const struct pipe_rt_blend_state *rt = blend ? &blend->rt[0] : NULL;

   ctx->blend_key = 0;
   ctx->blend_dual = false;
   if (rt && !blend->independent_blend_enable && !blend->logicop_enable) {
      if (grate_fp_blend_is_dual(rt)) {
         ctx->blend_dual = grate_fp_blend_dual_plan(rt, &ctx->dual_plan);
         for (unsigned i = 0;
              ctx->blend_dual && i < ctx->dual_plan.num_passes; i++) {
            ctx->dual_keys[i] =
               grate_fp_blend_key(&ctx->dual_plan.pass[i].rt);
            ctx->blend_dual = ctx->dual_keys[i] != 0;
         }
      } else {
         ctx->blend_key = grate_fp_blend_key(rt);
      }
   }

   if (rt && rt->blend_enable && !ctx->blend_key && !ctx->blend_dual) {
      grate_loge("unsupported blend state: rgb func %u src %u dst %u, "
                 "alpha func %u src %u dst %u, logicop %u\n",
                 rt->rgb_func, rt->rgb_src_factor, rt->rgb_dst_factor,
                 rt->alpha_func, rt->alpha_src_factor, rt->alpha_dst_factor,
                 blend->logicop_enable);
   }
}

static void
grate_delete_blend_state(struct pipe_context *pcontext, void *so)
{
   FREE(so);
}

void
grate_context_blend_init(struct pipe_context *pcontext)
{
   pcontext->create_blend_state = grate_create_blend_state;
   pcontext->bind_blend_state = grate_bind_blend_state;
   pcontext->delete_blend_state = grate_delete_blend_state;
}

static void *
grate_create_sampler_state(struct pipe_context *pcontext,
            const struct pipe_sampler_state *template)
{
   struct pipe_sampler_state *so = CALLOC_STRUCT(pipe_sampler_state);
   if (!so)
      return NULL;

   *so = *template;

   return so;
}

static void
grate_bind_sampler_states(struct pipe_context *pcontext,
                          enum mesa_shader_stage shader,
                          unsigned start_slot, unsigned num_samplers,
                          void **samplers)
{
   struct grate_context *ctx = grate_context(pcontext);
   assert(shader == MESA_SHADER_FRAGMENT);
   assert(start_slot + num_samplers <= 16);
   for (unsigned i = 0; i < num_samplers; i++)
      ctx->samplers[start_slot + i] = samplers ? samplers[i] : NULL;
}

static void
grate_delete_sampler_state(struct pipe_context *pcontext, void *so)
{
   FREE(so);
}

static struct pipe_sampler_view *
grate_create_sampler_view(struct pipe_context *pcontext,
                          struct pipe_resource *resource,
                          const struct pipe_sampler_view *template)
{
   struct pipe_sampler_view *so = CALLOC_STRUCT(pipe_sampler_view);
   if (!so)
      return NULL;

   *so = *template;
   so->texture = NULL;
   pipe_resource_reference(&so->texture, resource);
   pipe_reference_init(&so->reference, 1);
   so->context = pcontext;

   return so;
}

static void
grate_sampler_view_destroy(struct pipe_context *pcontext,
                           struct pipe_sampler_view *pview)
{
   pipe_resource_reference(&pview->texture, NULL);
   FREE(pview);
}

void
grate_context_sampler_init(struct pipe_context *pcontext)
{
   grate_trace();
   pcontext->create_sampler_state = grate_create_sampler_state;
   pcontext->bind_sampler_states = grate_bind_sampler_states;
   pcontext->delete_sampler_state = grate_delete_sampler_state;
   pcontext->create_sampler_view = grate_create_sampler_view;
   pcontext->sampler_view_destroy = grate_sampler_view_destroy;
   pcontext->sampler_view_release = u_default_sampler_view_release;
}

static int
grate_cull_face(int cull_face, bool front_ccw)
{
   switch (cull_face) {
   case PIPE_FACE_NONE:
      return TGR3D_CULL_NONE;

   case PIPE_FACE_FRONT:
      return front_ccw ? TGR3D_CULL_POS : TGR3D_CULL_NEG;

   case PIPE_FACE_BACK:
      return front_ccw ? TGR3D_CULL_NEG : TGR3D_CULL_POS;

   case PIPE_FACE_FRONT_AND_BACK:
      return TGR3D_CULL_BOTH;

   default:
      UNREACHABLE("unknown cull_face");
   }
}

static void *
grate_create_rasterizer_state(struct pipe_context *pcontext,
                              const struct pipe_rasterizer_state *template)
{
   struct grate_rasterizer_state *so = CALLOC_STRUCT(grate_rasterizer_state);
   if (!so)
      return NULL;

   so->base = *template;

   so->draw_params = TGR3D_IDX_SET_PRIM_FLAT_VTX(!template->flatshade_first);

   /* normal (FBOs). The state tracker flips front_ccw for them, since
    * their y axis is the other way round; the hardware takes the winding
    * on screen, which flips with it, so culling uses !front_ccw here as
    * well (with glCullFace(GL_BACK), an FBO kept the back faces and
    * dropped the front ones: glmark2's desktop scene drew nothing). */
   so->cull_face[0] = TGR3D_SU_PARAM_FRONT_FACE(!template->front_ccw);
   so->cull_face[0] |= TGR3D_SU_PARAM_CULL(grate_cull_face(template->cull_face,
                                           !template->front_ccw));

   /* y-inverted */
   so->cull_face[1] = TGR3D_SU_PARAM_FRONT_FACE(template->front_ccw);
   so->cull_face[1] |= TGR3D_SU_PARAM_CULL(grate_cull_face(template->cull_face,
                                           !template->front_ccw));

   return so;
}

static void
grate_bind_rasterizer_state(struct pipe_context *pcontext, void *so)
{
   grate_context(pcontext)->rast = so;
}

static void
grate_delete_rasterizer_state(struct pipe_context *pcontext, void *so)
{
   FREE(so);
}

void
grate_context_rasterizer_init(struct pipe_context *pcontext)
{
   grate_trace();
   pcontext->create_rasterizer_state = grate_create_rasterizer_state;
   pcontext->bind_rasterizer_state = grate_bind_rasterizer_state;
   pcontext->delete_rasterizer_state = grate_delete_rasterizer_state;
}

static int
grate_compare_func(enum pipe_compare_func func)
{
   switch (func) {
   case PIPE_FUNC_NEVER: return TGR3D_FUNC_NEVER;
   case PIPE_FUNC_LESS: return TGR3D_FUNC_LESS;
   case PIPE_FUNC_EQUAL: return TGR3D_FUNC_EQUAL;
   case PIPE_FUNC_LEQUAL: return TGR3D_FUNC_LEQUAL;
   case PIPE_FUNC_GREATER: return TGR3D_FUNC_GREATER;
   case PIPE_FUNC_NOTEQUAL: return TGR3D_FUNC_NOTEQUAL;
   case PIPE_FUNC_GEQUAL: return TGR3D_FUNC_GEQUAL;
   case PIPE_FUNC_ALWAYS: return TGR3D_FUNC_ALWAYS;
   default: UNREACHABLE("unknown pipe_compare_func");
   }
}

static void *
grate_create_zsa_state(struct pipe_context *pcontext,
                       const struct pipe_depth_stencil_alpha_state *template)
{
   struct grate_context *context = grate_context(pcontext);
   struct grate_zsa_state *so = CALLOC_STRUCT(grate_zsa_state);
   grate_trace();
   if (!so)
      return NULL;

   so->base = *template;

   uint32_t depth_test = 0;
   depth_test |= TGR3D_QR_Z_TEST_Z_FUNC(grate_compare_func(template->depth_func));
   depth_test |= TGR3D_QR_Z_TEST_Z_ENABLE(template->depth_enabled);
   depth_test |= TGR3D_QR_Z_TEST_QRAST_FB_WRITE(template->depth_writemask);
   depth_test |= TGR3D_QR_Z_TEST_Z_CLAMP(TGR3D_Z_CLAMP_KILL);

   so->commands[0] = host1x_opcode_incr(REG_TGR3D_QR_Z_TEST, 1);
   so->commands[1] = depth_test;
   so->num_commands = 2;

   if (context->drm->soc_id == DRM_TEGRA_SOC_T114) {
      so->commands[2] = host1x_opcode_incr(0xe45, 1);
      so->commands[3] = depth_test;
      so->num_commands = 4;
   }

   return so;
}

static void
grate_bind_zsa_state(struct pipe_context *pcontext, void *so)
{
   grate_context(pcontext)->zsa = so;
}

static void
grate_delete_zsa_state(struct pipe_context *pcontext, void *so)
{
   FREE(so);
}

void
grate_context_zsa_init(struct pipe_context *pcontext)
{
   grate_trace();
   pcontext->create_depth_stencil_alpha_state = grate_create_zsa_state;
   pcontext->bind_depth_stencil_alpha_state = grate_bind_zsa_state;
   pcontext->delete_depth_stencil_alpha_state = grate_delete_zsa_state;
}

/*
 * Note: this does not include the stride, which needs to be mixed in later
 **/
static uint32_t
attrib_mode(const struct pipe_vertex_element *e)
{
   const struct util_format_description *desc = util_format_description(e->src_format);
   const int c = util_format_get_first_non_void_channel(e->src_format);
   uint32_t type, format;

   assert(!desc->is_mixed);
   assert(c >= 0);

   switch (desc->channel[c].type) {
   case UTIL_FORMAT_TYPE_UNSIGNED:
   case UTIL_FORMAT_TYPE_SIGNED:
      switch (desc->channel[c].size) {
      case 8:
         type = TGR3D_ATTR_FMT_U8;
         break;

      case 16:
         type = TGR3D_ATTR_FMT_U16;
         break;

      case 32:
         type = TGR3D_ATTR_FMT_U32;
         break;

      default:
         UNREACHABLE("invalid channel-size");
      }

      if (desc->channel[c].type == UTIL_FORMAT_TYPE_SIGNED)
         type += 2;

      if (desc->channel[c].normalized)
         type += 1;

      break;

   case UTIL_FORMAT_TYPE_FIXED:
      assert(desc->channel[c].size == 32);
      type = TGR3D_ATTR_FMT_X32;
      break;

   case UTIL_FORMAT_TYPE_FLOAT:
      assert(desc->channel[c].size == 32); /* TODO: float16 ? */
      type = TGR3D_ATTR_FMT_F32;
      break;

   default:
      UNREACHABLE("invalid channel-type");
   }

   format  = TGR3D_IDX_ATTRIBUTE_MODE_ATTR_FMT(type);
   format |= TGR3D_IDX_ATTRIBUTE_MODE_ATTR_SIZE(desc->nr_channels);
   return format;
}

static void *
grate_create_vertex_state(struct pipe_context *pcontext, unsigned int count,
                          const struct pipe_vertex_element *elements)
{
   unsigned int i;
   uint16_t mask = 0;
   struct grate_vertex_state *vtx = CALLOC_STRUCT(grate_vertex_state);
   if (!vtx)
      return NULL;

   for (i = 0; i < count; ++i) {
      const struct pipe_vertex_element *src = elements + i;
      struct grate_vertex_element *dst = vtx->elements + i;
      dst->attrib = attrib_mode(src);
      dst->buffer_index = src->vertex_buffer_index;
      dst->offset = src->src_offset;
      dst->stride = src->src_stride;
      mask |= 1 << i;
   }

   vtx->num_elements = count;
   vtx->mask = mask;

   return vtx;
}

static void
grate_bind_vertex_state(struct pipe_context *pcontext, void *so)
{
   grate_context(pcontext)->vs = so;
}

static void
grate_delete_vertex_state(struct pipe_context *pcontext, void *so)
{
   FREE(so);
}

static void
emit_attribs(struct grate_context *context, uint32_t **ptrp)
{
   unsigned int i;
   struct grate_stream *stream = &context->gr3d->stream;

   assert(context->vs);

   for (i = 0; i < context->vs->num_elements; ++i) {
      const struct pipe_vertex_buffer *vb;
      const struct grate_vertex_element *e = context->vs->elements + i;
      const struct grate_resource *r;

      assert(e->buffer_index < context->vbs.count);
      vb = context->vbs.vb + e->buffer_index;
      assert(!vb->is_user_buffer);
      r = grate_resource(vb->buffer.resource);

      uint32_t attrib = e->attrib;
      assert(e->stride < 1 << 24);
      attrib |= TGR3D_IDX_ATTRIBUTE_MODE_ATTR_STRIDE(e->stride);

      GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(REG_TGR3D_IDX_ATTRIBUTE_BASE(i), 2));
      grate_stream_push_read_reloc(stream, ptrp, r->bo, vb->buffer_offset + e->offset);
      GRATE_PUSHBUF_WORD(*ptrp, attrib);
   }
}

static void
emit_render_targets(struct grate_context *context, uint32_t **ptrp)
{
   unsigned int i;
   struct grate_stream *stream = &context->gr3d->stream;
   const struct grate_framebuffer_state *fb = &context->framebuffer;

   /* Emit only populated slots: slot 0 is absent for colour-only draws,
    * and Gallium may also leave holes among the colour attachments.
    */
   for (i = 0; i < fb->num_rts; ++i) {
      if (!(fb->rt_mask & (1u << i)))
         continue;

      GRATE_PUSHBUF_WORD(*ptrp,
                         host1x_opcode_incr(REG_TGR3D_GLOBAL_SURFDESC(i), 1));
      GRATE_PUSHBUF_WORD(*ptrp, fb->rt_params[i]);
      GRATE_PUSHBUF_WORD(*ptrp,
                         host1x_opcode_incr(REG_TGR3D_GLOBAL_SURFADDR(i), 1));
      grate_stream_push_reloc(stream, ptrp, fb->rt_bos[i], fb->rt_offsets[i]);
   }

   if (context->fshader->info.num_spill_slots) {
      GRATE_PUSHBUF_WORD(
         *ptrp, host1x_opcode_incr(
                   REG_TGR3D_GLOBAL_SURFDESC(GRATE_FP_SPILL_SURFACE), 1));
      GRATE_PUSHBUF_WORD(
         *ptrp, TGR3D_GLOBAL_SURFDESC_SURF_FORMAT(TGR3D_SURF_FORMAT_P128) |
                   TGR3D_GLOBAL_SURFDESC_ARRAY_STRIDE(GRATE_FP_SPILL_STRIDE));
      GRATE_PUSHBUF_WORD(
         *ptrp, host1x_opcode_incr(
                   REG_TGR3D_GLOBAL_SURFADDR(GRATE_FP_SPILL_SURFACE), 1));
      grate_stream_push_reloc(stream, ptrp, context->spill_bo, 0);
   }
   uint32_t enable = fb->rt_mask;
   if (fb->base.zsbuf.texture && context->zsa &&
       (context->zsa->base.depth_enabled ||
        (fb->has_stencil && context->zsa->base.stencil[0].enabled)))
      enable |= TGR3D_DW_ST_ENABLE_Z_TEST(TGR3D_STATE_ENABLED);

   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(REG_TGR3D_DW_ST_ENABLE, 1));
   GRATE_PUSHBUF_WORD(*ptrp, enable);
}

static void
emit_scissor(struct grate_context *context, uint32_t **ptrp)
{
   /* Gallium scissor coordinates already use the framebuffer's orientation;
    * do not invert them again for a negative viewport Y scale. The
    * viewport rectangle is in the same space. The scissor is always the
    * framebuffer, cut to the viewport (the guard band does not clip, see
    * grate_set_viewport_states()) and to the scissor state when enabled.
    */
   int width = context->framebuffer.base.width;
   int height = context->framebuffer.base.height;
   int minx = 0, miny = 0, maxx = width, maxy = height;

   if (context->has_viewport) {
      minx = MAX2(context->viewport_minx, 0);
      miny = MAX2(context->viewport_miny, 0);
      maxx = MIN2(context->viewport_maxx, width);
      maxy = MIN2(context->viewport_maxy, height);
   }

   if (context->rast->base.scissor) {
      const struct pipe_scissor_state *s = &context->scissor;
      minx = MAX2(minx, (int)s->minx);
      miny = MAX2(miny, (int)s->miny);
      maxx = MIN2(maxx, (int)s->maxx);
      maxy = MIN2(maxy, (int)s->maxy);
   }
   maxx = MAX2(maxx, 0);
   maxy = MAX2(maxy, 0);
   minx = MIN2(minx, maxx);
   miny = MIN2(miny, maxy);

   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(REG_TGR3D_SU_SCISSOR_X, 2));
   GRATE_PUSHBUF_WORD(*ptrp, TGR3D_SU_SCISSOR_X_MIN(minx) |
                                TGR3D_SU_SCISSOR_X_MAX(maxx));
   GRATE_PUSHBUF_WORD(*ptrp, TGR3D_SU_SCISSOR_Y_MIN(miny) |
                                TGR3D_SU_SCISSOR_Y_MAX(maxy));
}

static void
emit_viewport(struct grate_context *context, uint32_t **ptrp)
{
   struct grate_stream *stream = &context->gr3d->stream;
   grate_stream_push_words(stream, ptrp, context->viewport, 10, 0);
}

static void
emit_guardband(struct grate_context *context, uint32_t **ptrp)
{
   struct grate_stream *stream = &context->gr3d->stream;
   grate_stream_push_words(stream, ptrp, context->guardband, 4, 0);
}

static void
emit_zsa_state(struct grate_context *context, uint32_t **ptrp)
{
   struct grate_stream *stream = &context->gr3d->stream;
   grate_stream_push_words(stream, ptrp, context->zsa->commands, context->zsa->num_commands, 0);
}

/* Gallium stencil op to the hardware's 3-bit code. Same order as the Windows
 * driver's D3D mapping: zero, keep, replace, increment (clamp), decrement
 * (clamp), invert, increment (wrap), decrement (wrap). */
static uint32_t
grate_stencil_op(enum pipe_stencil_op op)
{
   switch (op) {
   case PIPE_STENCIL_OP_ZERO:
      return 0;
   case PIPE_STENCIL_OP_KEEP:
      return 1;
   case PIPE_STENCIL_OP_REPLACE:
      return 2;
   case PIPE_STENCIL_OP_INCR:
      return 3;
   case PIPE_STENCIL_OP_DECR:
      return 4;
   case PIPE_STENCIL_OP_INVERT:
      return 5;
   case PIPE_STENCIL_OP_INCR_WRAP:
      return 6;
   case PIPE_STENCIL_OP_DECR_WRAP:
      return 7;
   default:
      UNREACHABLE("unknown pipe_stencil_op");
   }
}

/* Stencil test and operations, emitted on every draw after
 * grate_init_state()'s defaults. The test is disabled when the framebuffer
 * has no stencil plane or the application does not use it. */
static void
emit_stencil_state(struct grate_context *context, uint32_t **ptrp)
{
   const struct pipe_depth_stencil_alpha_state *zsa =
      context->zsa ? &context->zsa->base : NULL;
   bool enabled =
      context->framebuffer.has_stencil && zsa && zsa->stencil[0].enabled;

   /* One-sided stencil uses the front state for both faces. */
   const struct pipe_stencil_state *face[2] = {
      zsa ? &zsa->stencil[0] : NULL,
      zsa ? (zsa->stencil[1].enabled ? &zsa->stencil[1] : &zsa->stencil[0])
          : NULL,
   };

   uint32_t test[2], op[2];
   for (unsigned i = 0; i < 2; i++) {
      if (enabled) {
         test[i] =
            face[i]->valuemask | (grate_compare_func(face[i]->func) << 8);
         op[i] = grate_stencil_op(face[i]->fail_op) |
                 (grate_stencil_op(face[i]->zfail_op) << 3) |
                 (grate_stencil_op(face[i]->zpass_op) << 6) |
                 ((uint32_t)face[i]->writemask << 9) |
                 ((uint32_t)context->stencil_ref.ref_value[i] << 17);
      } else {
         test[i] = 0xff | (TGR3D_FUNC_ALWAYS << 8);
         op[i] = 0;
      }
   }

   uint32_t ctrl = TGR3D_QR_S_CTRL_S_SURF_PTR(GRATE_STENCIL_SLOT) |
                   TGR3D_QR_S_CTRL_S_ENABLE(enabled) |
                   TGR3D_QR_S_CTRL_QRAST_FB_WRITE(TGR3D_STATE_ENABLED);

   GRATE_PUSHBUF_WORD(*ptrp,
                      host1x_opcode_incr(REG_TGR3D_QR_S_TEST_FRONT, 3));
   GRATE_PUSHBUF_WORD(*ptrp, test[0]);
   GRATE_PUSHBUF_WORD(*ptrp, test[1]);
   GRATE_PUSHBUF_WORD(*ptrp, ctrl);
   GRATE_PUSHBUF_WORD(
      *ptrp, host1x_opcode_incr(REG_TGR3D_GLOBAL_S_OPERATION_FRONT, 2));
   GRATE_PUSHBUF_WORD(*ptrp, op[0]);
   GRATE_PUSHBUF_WORD(*ptrp, op[1]);
}

static void
emit_vs_uniforms(struct grate_context *context, uint32_t **ptrp)
{
   struct grate_stream *stream = &context->gr3d->stream;
   struct pipe_constant_buffer *constbuf = &context->constant_buffer[MESA_SHADER_VERTEX];
   unsigned num_imm = context->vshader ? context->vshader->num_immediates : 0;
   unsigned user_words = 0;

   if (constbuf->user_buffer != NULL) {
      assert(constbuf->buffer_size % sizeof(uint32_t) == 0);
      user_words = constbuf->buffer_size / 4;
   }

   /* one block from slot 0: the shader's immediates, then the application's
    * uniforms; see grate_compiler.h */
   unsigned len = num_imm * 4 + user_words;
   if (len == 0)
      return;

   assert(len <= 256 * 4);

   GRATE_PUSHBUF_WORD(*ptrp,
                      host1x_opcode_imm(REG_TGR3D_VPE_CONST_OFFSET, 0));
   GRATE_PUSHBUF_WORD(*ptrp,
                      host1x_opcode_nonincr(REG_TGR3D_VPE_CONST_DATA, len));
   if (num_imm)
      grate_stream_push_words(stream, ptrp, context->vshader->immediates[0],
                              num_imm * 4, 0);
   if (user_words)
      grate_stream_push_words(stream, ptrp, constbuf->user_buffer, user_words,
                              0);
}

/* Tegra fragment constants are sign:1 exponent:6 mantissa:13 (bias 31).
 * Flush values below the normalized range rather than wrapping the exponent.
 */
static uint32_t
fragment_fp20(float value)
{
   uint32_t bits = fui(value);
   unsigned exponent = (bits >> 23) & 0xff;
   uint32_t sign = (bits >> 12) & 0x80000;
   if (exponent == 0xff)
      return sign | 0x7e000 | ((bits & 0x7fffff) ? 1 : 0);
   int adjusted = (int)exponent - 127 + 31;
   if (adjusted <= 0)
      return 0;
   if (adjusted >= 63)
      return sign | 0x7e000;
   return sign | ((uint32_t)adjusted << 13) | ((bits & 0x7fffff) >> 10);
}


/* The value of a constant the driver supplies, see GRATE_FP_DRIVER_WORD_BASE */
static float
grate_fp_driver_constant(const struct grate_context *context, int word)
{
   switch (word) {
   case GRATE_FP_DRIVER_Z_SCALE:
      return context->viewport_z_scale;
   case GRATE_FP_DRIVER_Z_OFFSET:
      return context->viewport_z_translate;
   /* The facing register is 2^-31 (the smallest FP20 value) on the faces
    * of one winding and 0 on the others. Which of them are front depends
    * on the orientation of the render target (grate-facing-test, with
    * glFrontFace CCW and CW, into a pbuffer and an FBO): the program
    * takes register * scale + offset, +0.5 on front faces and -0.5 on
    * back ones. */
   case GRATE_FP_DRIVER_FACE_SCALE:
      return context->y_invert ? 2147483648.0f : -2147483648.0f;
   case GRATE_FP_DRIVER_FACE_OFFSET:
      return context->y_invert ? -0.5f : 0.5f;
   default:
      return 0.0f;
   }
}

static void
emit_fs_uniforms(struct grate_context *context, uint32_t **ptrp)
{
   const struct grate_fp_info *info = &context->fshader->info;
   const struct pipe_constant_buffer *cb =
      &context->constant_buffer[MESA_SHADER_FRAGMENT];
   if (!info->num_constants)
      return;
   /* The advertised uniform buffer is logical storage. Only referenced
    * scalar words occupy the physical bank, alongside shader immediates.
    */
   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(0x820, info->num_constants));
   for (unsigned i = 0; i < info->num_constants; i++) {
      float value = info->constants[i].immediate;
      int word = info->constants[i].word;
      if (word >= GRATE_FP_DRIVER_WORD_BASE) {
         value = grate_fp_driver_constant(context, word);
      } else if (word >= 0) {
         assert(cb->user_buffer &&
                ((unsigned)word + 1) * sizeof(float) <= cb->buffer_size);
         memcpy(&value,
                (const uint8_t *)cb->user_buffer + word * sizeof(float),
                sizeof(value));
      }
      GRATE_PUSHBUF_WORD(*ptrp, fragment_fp20(value));
   }
}

/*
 * A fragment program of more than one epoch, like NVIDIA's driver runs it:
 * the sequencer takes its commands as (even, odd) pairs of registers,
 * PSEQ_COMMAND_EVEN(n) at 0x520 + 2n and PSEQ_COMMAND_ODD(n) at 0x521 + 2n.
 * Each epoch is three pairs: a DMA of its constant packet (the even word
 * is the packet's length in words, the odd word the address), a DMA of its
 * program block (0x10000000 | length in words, address) and the command
 * that runs it (0x20002000 | steps, or 0x20004000 | steps for the last
 * epoch). A last pair, 0x40000000 | (-pairs & 31), ends the list when
 * there is room. The odd slots are relocations; the commands without an
 * address write their even slot only (the kernel treats every word written
 * to an odd slot as a relocation). The sequencer keeps the registers of
 * the pixels in flight between the epochs in the pixel spill buffer.
 *
 * The Tegra 30 has two pixel pipelines that take alternate swaths of a draw
 * (GSHIM_WRITE_MASK, see grate_draw_vbo()). Each needs a spill region of
 * its own: NVIDIA's driver writes GLOBAL_SPILLSURFADDR once for every pipe,
 * with the write mask selecting it. With one address broadcast to both,
 * the pipes overwrite each other's spilled pixels: whole batches of the
 * pixels in flight are lost, and a job that follows a finished one can hang
 * the engine.
 */
#define GRATE_PIXEL_SPILL_SIZE (1 << 20) /* per pixel pipeline */
#define GRATE_CONST_RING_SIZE (256 * 1024)
#define GRATE_CONST_SLICE_ALIGN 64

static int
emit_epochs(struct grate_context *context, struct grate_fp_epochs *epochs,
            uint32_t **ptrp)
{
   struct grate_stream *stream = &context->gr3d->stream;
   const struct pipe_constant_buffer *cb =
      &context->constant_buffer[MESA_SHADER_FRAGMENT];
   unsigned const_offset[GRATE_FP_MAX_EPOCHS];
   void *map;

   if (!epochs->program_bo) {
      epochs->program_bo =
         grate_bo_alloc(context->drm, epochs->program_bytes, 0);
      if (!epochs->program_bo || grate_bo_map(epochs->program_bo, &map))
         return -ENOMEM;
      memcpy(map, epochs->program, epochs->program_bytes);

      epochs->constant_bytes = 0;
      for (unsigned i = 0; i < epochs->count; i++)
         epochs->constant_bytes +=
            (1 + epochs->epoch[i].num_constants) * sizeof(uint32_t);
   }
   if (!context->pixel_spill_bo) {
      context->pixel_spill_bo =
         grate_bo_alloc(context->drm, 2 * GRATE_PIXEL_SPILL_SIZE, 0);
      if (!context->pixel_spill_bo)
         return -ENOMEM;
   }

   /* The constants change with the uniforms, so every draw writes a slice
    * of its own from the ring.
    */
   unsigned slice = align(epochs->constant_bytes, GRATE_CONST_SLICE_ALIGN);
   if (!context->const_ring_bo) {
      context->const_ring_bo =
         grate_bo_alloc(context->drm, GRATE_CONST_RING_SIZE, 0);
      if (!context->const_ring_bo)
         return -ENOMEM;
   }
   if (context->const_ring_offset + slice > GRATE_CONST_RING_SIZE) {
      /* Start a new ring: the draws that read the old one keep it alive,
       * and the CPU does not wait (this runs inside a draw, whose job
       * cannot be submitted yet). */
      grate_bo_unref(context->const_ring_bo);
      context->const_ring_bo =
         grate_bo_alloc(context->drm, GRATE_CONST_RING_SIZE, 0);
      context->const_ring_offset = 0;
      if (!context->const_ring_bo)
         return -ENOMEM;
   }
   if (grate_bo_map_nosync(context->const_ring_bo, &map))
      return -EIO;
   unsigned base = context->const_ring_offset;
   context->const_ring_offset += slice;
   uint32_t *packet = (uint32_t *)((uint8_t *)map + base);
   for (unsigned i = 0; i < epochs->count; i++) {
      const struct grate_fp_epoch *epoch = &epochs->epoch[i];

      const_offset[i] = (uint8_t *)packet - (uint8_t *)map;
      *packet++ = host1x_opcode_incr(0x820 + epoch->const_bank,
                                     epoch->num_constants);
      for (unsigned j = 0; j < epoch->num_constants; j++) {
         float value = epoch->constants[j].immediate;
         int word = epoch->constants[j].word;
         if (word >= GRATE_FP_DRIVER_WORD_BASE) {
            value = grate_fp_driver_constant(context, word);
         } else if (word >= 0) {
            value = 0;
            if (cb->user_buffer &&
                ((unsigned)word + 1) * sizeof(float) <= cb->buffer_size)
               memcpy(&value,
                      (const uint8_t *)cb->user_buffer + word * sizeof(float),
                      sizeof(value));
         }
         *packet++ = fragment_fp20(value);
      }
   }

   for (unsigned pipe = 0; pipe < 2; pipe++) {
      GRATE_PUSHBUF_WORD(
         *ptrp,
         host1x_opcode_imm(REG_TGR3D_GSHIM_WRITE_MASK,
                           pipe ? TGR3D_GSHIM_WRITE_MASK_GPU_B(
                                     TGR3D_STATE_ENABLED)
                                : TGR3D_GSHIM_WRITE_MASK_GPU_A(
                                     TGR3D_STATE_ENABLED)));
      GRATE_PUSHBUF_WORD(
         *ptrp, host1x_opcode_incr(REG_TGR3D_GLOBAL_SPILLSURFADDR, 1));
      grate_stream_push_reloc(stream, ptrp, context->pixel_spill_bo,
                              pipe * GRATE_PIXEL_SPILL_SIZE);
   }
   GRATE_PUSHBUF_WORD(
      *ptrp,
      host1x_opcode_imm(REG_TGR3D_GSHIM_WRITE_MASK,
                        TGR3D_GSHIM_WRITE_MASK_GPU_A(TGR3D_STATE_ENABLED) |
                           TGR3D_GSHIM_WRITE_MASK_GPU_B(
                              TGR3D_STATE_ENABLED)));

   unsigned slot = 0;
   for (unsigned i = 0; i < epochs->count; i++) {
      const struct grate_fp_epoch *epoch = &epochs->epoch[i];

      GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(
                                   REG_TGR3D_PSEQ_COMMAND_EVEN(slot++), 2));
      GRATE_PUSHBUF_WORD(*ptrp, 1 + epoch->num_constants);
      grate_stream_push_read_reloc(stream, ptrp, context->const_ring_bo,
                              const_offset[i]);

      GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(
                                   REG_TGR3D_PSEQ_COMMAND_EVEN(slot++), 2));
      GRATE_PUSHBUF_WORD(*ptrp, 0x10000000 | epoch->prog_words);
      grate_stream_push_read_reloc(stream, ptrp, epochs->program_bo,
                              epoch->prog_offset);

      GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(
                                   REG_TGR3D_PSEQ_COMMAND_EVEN(slot++), 1));
      GRATE_PUSHBUF_WORD(*ptrp, (i + 1 == epochs->count ? 0x20004000
                                                          : 0x20002000) |
                                   epoch->steps);
   }
   if (slot < 16) {
      GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(
                                   REG_TGR3D_PSEQ_COMMAND_EVEN(slot), 1));
      GRATE_PUSHBUF_WORD(*ptrp, 0x40000000 | (-slot & 31));
   }
   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_imm(REG_TGR3D_PSEQ_PC, 0));

   return 0;
}

static void
emit_shader(struct grate_stream *stream, uint32_t **ptrp,
            const struct grate_shader_blob *blob)
{
   grate_stream_push_words(stream, ptrp, blob->commands, blob->num_commands, 0);
}

/* The link table entry `src` with its VC row (the vertex export) replaced by
 * the export of the vertex program that has the link key. Without a key, or
 * when the vertex program does not write the varying (undefined in GL), the
 * entry keeps the export the fragment compiler picked. */
static uint32_t
link_src(const struct grate_vertex_shader_state *vs, uint32_t src,
         uint16_t key)
{
   if (key == GRATE_LINK_KEY_NONE)
      return src;
   /* gl_PointCoord: the setup unit makes s and t across the point in the
    * first two components (no vertex export has it) */
   if (key == GRATE_LINK_KEY(TGSI_SEMANTIC_PCOORD, 0))
      return (src & ~(TGR3D_SU_INST_EVEN_P0_POINT__MASK |
                      TGR3D_SU_INST_EVEN_P1_POINT__MASK)) |
             TGR3D_SU_INST_EVEN_P0_POINT(TGR3D_POINT_S) |
             TGR3D_SU_INST_EVEN_P1_POINT(TGR3D_POINT_T);
   for (unsigned i = 0; i < GRATE_VP_MAX_EXPORTS; i++) {
      if (vs->export_key[i] == key)
         return (src & ~TGR3D_SU_INST_EVEN_VC_ROW__MASK) |
                TGR3D_SU_INST_EVEN_VC_ROW(i);
   }
   return src;
}

/* The fragment program of the draw and its epochs: the blend variant when
 * the blend state has one. blend_constant (optional) tells whether that
 * variant reads the blend colour. */
static struct grate_fp_epochs *
fragment_program(struct grate_context *context,
                 const struct grate_shader_blob **fragment,
                 bool *blend_constant)
{
   struct grate_fp_epochs *epochs = context->fshader->info.epochs;

   *fragment = &context->fshader->blob;
   if (blend_constant)
      *blend_constant = false;
   if (context->blend_key && context->framebuffer.base.nr_cbufs == 1) {
      const uint32_t key =
         context->fshader->output.swap_rb
            ? grate_fp_blend_key_swap_rb(context->blend_key)
            : context->blend_key;
      const struct grate_blend_variant *blended =
         grate_fragment_blend_variant(context->fshader, key);
      if (blended) {
         *fragment = &blended->blob;
         if (blended->epochs)
            epochs = blended->epochs;
         if (blend_constant)
            *blend_constant = grate_fp_blend_uses_constant(key);
      }
   }
   return epochs;
}

static void
emit_program(struct grate_context *context, uint32_t **ptrp)
{
   struct grate_stream *stream = &context->gr3d->stream;
   uint32_t cull_face_linker_setup;

   emit_shader(stream, ptrp, &context->vshader->blob);
   const struct grate_shader_blob *fragment;
   bool blend_constant;
   const bool swap_rb = context->fshader->output.swap_rb;
   struct grate_fp_epochs *epochs =
      fragment_program(context, &fragment, &blend_constant);
   emit_shader(stream, ptrp, fragment);
   if (blend_constant) {
      /* storage order B, G, R, A, see fp/blend.c (R, G, B, A when the
       * target swaps them) */
      static const unsigned bgra[4] = {2, 1, 0, 3}, rgba[4] = {0, 1, 2, 3};
      const unsigned *channel = swap_rb ? rgba : bgra;
      const float *c = context->blend_color.color;
      GRATE_PUSHBUF_WORD(
         *ptrp, host1x_opcode_incr(0x820 + GRATE_FP_BLEND_INV_CONST_SLOT, 4));
      for (unsigned p = 0; p < 4; p++)
         GRATE_PUSHBUF_WORD(
            *ptrp, fragment_fp20(1.0f - CLAMP(c[channel[p]], 0.0f, 1.0f)));
      GRATE_PUSHBUF_WORD(
         *ptrp, host1x_opcode_incr(0x820 + GRATE_FP_BLEND_CONST_SLOT, 4));
      for (unsigned p = 0; p < 4; p++)
         GRATE_PUSHBUF_WORD(
            *ptrp, fragment_fp20(CLAMP(c[channel[p]], 0.0f, 1.0f)));
   }
   if (epochs && emit_epochs(context, epochs, ptrp))
      grate_loge("cannot set up the epochs of the fragment program\n");

   cull_face_linker_setup = TGR3D_SU_PARAM_SUBPIX_XOFF(0x38) |
                            TGR3D_SU_PARAM_SUBPIX_YOFF(0x38) |
                            TGR3D_SU_PARAM_TRANSPOSE_XY(TGR3D_STATE_DISABLED) |
                            TGR3D_SU_PARAM_CLIP_ENABLE(TGR3D_STATE_ENABLED);

   /* depends on cull-face */
   cull_face_linker_setup |= context->rast->cull_face[context->y_invert];

   /* depends on linking */
   struct grate_fp_info *info = &context->fshader->info;
   const unsigned num_insts = info->num_inputs + info->num_dup_inputs;
   cull_face_linker_setup |= TGR3D_SU_PARAM_LAST_INST(0 < num_insts ?
                                                      (num_insts - 1) : 0);

   uint32_t linker_insts[3 + num_insts * 2];
   linker_insts[0] = host1x_opcode_incr(REG_TGR3D_SU_PARAM, 1);
   linker_insts[1] = cull_face_linker_setup;
   linker_insts[2] = host1x_opcode_incr(REG_TGR3D_SU_INST_EVEN(0), num_insts * 2);

   for (int i = 0; i < info->num_inputs; ++i) {
      linker_insts[3 + i * 2] =
         link_src(context->vshader, info->inputs[i].src, info->inputs[i].key);
      linker_insts[3 + i * 2 + 1] = info->inputs[i].dst;
   }
   /* the second link of the varyings that also fill columns 2 and 3 */
   for (unsigned i = 0; i < info->num_dup_inputs; ++i) {
      linker_insts[3 + (info->num_inputs + i) * 2] =
         link_src(context->vshader, info->dup_inputs[i].src,
                  info->dup_inputs[i].key);
      linker_insts[3 + (info->num_inputs + i) * 2 + 1] = info->dup_inputs[i].dst;
   }

   if (context->rast->base.flatshade && info->color_input >= 0)
      linker_insts[3 + info->color_input * 2 + 1] |= 0xf << 16;

   grate_stream_push_words(stream, ptrp, linker_insts, ARRAY_SIZE(linker_insts), 0);
}

/* Complete CPU copies before beginning a command stream: mapping waits for
 * earlier GPU users, including users of the previous sampler copy.
 */
bool
grate_prepare_textures(struct grate_context *ctx)
{
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->sampler_views); i++) {
      struct pipe_sampler_view *view = ctx->sampler_views[i];
      /* GL leaves textures bound to units the program does not sample (a
       * cube map of an earlier draw, say): only the program's units count */
      if (!view || !ctx->samplers[i] ||
          !(ctx->fshader->samplers_used & BITFIELD_BIT(i)))
         continue;
      if ((view->target != PIPE_TEXTURE_2D &&
           view->target != PIPE_TEXTURE_CUBE) ||
          view->u.tex.first_level ||
          grate_pixel_format(view->format) < 0) {
         if (!ctx->warned_sampler) {
            grate_loge("unsupported sampler view; skipping draw\n");
            ctx->warned_sampler = true;
         }
         return false;
      }

      struct grate_resource *res = grate_resource(view->texture);
      if (res->tiled)
         return false;
      if (res->b.last_level)
         continue;
      unsigned row_bytes =
         res->b.width0 * util_format_get_blocksize(res->b.format);
      bool pot = util_is_power_of_two_or_zero(res->b.width0) &&
                 util_is_power_of_two_or_zero(res->b.height0);
      unsigned pitch = align(row_bytes, pot ? 16 : 64);
      if (res->pitch == pitch ||
          (res->b.height0 == 1 && res->pitch >= row_bytes))
         continue;
      /* the copy below is one layer: a cube map gets the sampler's pitch
       * when it is created (grate_resource_create()) */
      if (res->pitch < row_bytes || res->b.target == PIPE_TEXTURE_CUBE)
         return false;
      if (!res->sampler_bo)
         res->sampler_bo =
            grate_bo_alloc(ctx->drm, pitch * res->b.height0, 0);
      if (!res->sampler_bo)
         return false;

      void *src, *dst;
      grate_bo_wait_why = "tex-detile src";
      if (grate_bo_map(res->bo, &src))
         return false;
      if (grate_bo_map(res->sampler_bo, &dst)) {
         grate_bo_unmap(res->bo);
         return false;
      }
      for (unsigned y = 0; y < res->b.height0; y++)
         memcpy((uint8_t *)dst + y * pitch,
                (uint8_t *)src + res->level_offset[0] + y * res->pitch,
                row_bytes);
      grate_bo_unmap(res->bo);
      grate_bo_unmap(res->sampler_bo);
   }
   return true;
}

/* Linear 2D textures, using NVIDIA's level layout and 4-bit fractional LOD. */
static void
emit_textures(struct grate_context *ctx, uint32_t **ptrp)
{
   struct grate_stream *stream = &ctx->gr3d->stream;
   uint32_t *ptr = *ptrp;
   for (unsigned i = 0; i < 16; i++) {
      struct pipe_sampler_view *view = ctx->sampler_views[i];
      struct pipe_sampler_state *sampler = ctx->samplers[i];
      if (!view || !sampler || !(ctx->fshader->samplers_used & BITFIELD_BIT(i)))
         continue;
      struct grate_resource *res = grate_resource(view->texture);
      /* The emulated Z24 formats are Z16NL (+ S8) underneath, which a
       * texture fetch does not decode: such a texture can be a framebuffer
       * attachment, but sampling it reads the raw codes. */
      if (grate_format_is_emulated_z24(res->b.format)) {
         static bool warned;
         if (!warned)
            fprintf(stderr, "grate: sampling a 24-bit depth texture is not "
                            "supported, the values are wrong\n");
         warned = true;
      }
      bool pot_layout = util_is_power_of_two_or_zero(res->b.width0) &&
                        util_is_power_of_two_or_zero(res->b.height0);
      if (grate_debug & GRATE_DEBUG_TRACE)
         fprintf(stderr,
                 "GRATE sampler: %s view %s swizzle=%u,%u,%u,%u size=%ux%u "
                 "pitch=%u format=%u\n",
                 util_format_name(res->b.format),
                 util_format_name(view->format), view->swizzle_r,
                 view->swizzle_g, view->swizzle_b, view->swizzle_a,
                 res->b.width0, res->b.height0, res->pitch, res->format);
      /* Texture channels follow GL order, independently of the framebuffer
       * store's BGRA packing. Use the view's format for reinterpretation. */
      unsigned texture_format = grate_pixel_format(view->format);
      switch (view->format) {
      case PIPE_FORMAT_B8G8R8A8_UNORM:
         texture_format = TGR3D_SURF_FORMAT_B8G8R8A8;
         break;
      case PIPE_FORMAT_B8G8R8X8_UNORM:
         texture_format = TGR3D_SURF_FORMAT_B8G8R8X8;
         break;
      case PIPE_FORMAT_R8G8B8A8_UNORM:
         texture_format = TGR3D_SURF_FORMAT_R8G8B8A8;
         break;
      case PIPE_FORMAT_R8G8B8X8_UNORM:
         texture_format = TGR3D_SURF_FORMAT_R8G8B8X8;
         break;
      default:
         break;
      }
      uint32_t lo = TGR3D_TEX_TEXDESC_LO_SURF_FORMAT(texture_format);
      /* Border and mirror-clamp modes degrade to clamp-to-edge. */
      if (sampler->wrap_s != PIPE_TEX_WRAP_REPEAT &&
          sampler->wrap_s != PIPE_TEX_WRAP_MIRROR_REPEAT)
         lo |= 2;
      if (sampler->wrap_s == PIPE_TEX_WRAP_MIRROR_REPEAT)
         lo |= TGR3D_TEX_TEXDESC_LO_MIRROR_S(TGR3D_STATE_ENABLED);
      if (sampler->wrap_t != PIPE_TEX_WRAP_REPEAT &&
          sampler->wrap_t != PIPE_TEX_WRAP_MIRROR_REPEAT)
         lo |= 1;
      if (sampler->wrap_t == PIPE_TEX_WRAP_MIRROR_REPEAT)
         lo |= TGR3D_TEX_TEXDESC_LO_MIRROR_T(TGR3D_STATE_ENABLED);
      if (sampler->min_img_filter == PIPE_TEX_FILTER_LINEAR)
         lo |= TGR3D_TEX_TEXDESC_LO_LERP_MIN;
      if (sampler->mag_img_filter == PIPE_TEX_FILTER_LINEAR)
         lo |= TGR3D_TEX_TEXDESC_LO_LERP_MAG;
      bool mipmaps = sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE;
      /* No TRILINEAR_OPT: it blends two levels only near the switch from
       * one to the next ("brilinear"), which GL's LINEAR_MIPMAP_* does not
       * allow. */
      if (mipmaps && sampler->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR)
         lo |= TGR3D_TEX_TEXDESC_LO_LERP_MIP;
      unsigned last = MIN2(view->u.tex.last_level, res->b.last_level);
      float min_lod = CLAMP(sampler->min_lod, 0.0f, 255.0f / 16);
      float max_lod = CLAMP(MIN2(sampler->max_lod, (float)last),
                            0.0f, 255.0f / 16);
      unsigned lod_min = mipmaps ? (unsigned)(min_lod * 16) : 0;
      unsigned lod_max = mipmaps ? (unsigned)(max_lod * 16) : 0;
      uint32_t hi = 0;
      if (pot_layout) {
         hi |= TGR3D_TEX_TEXDESC_HI_LOG2_WIDTH(util_logbase2(res->b.width0));
         hi |=
            TGR3D_TEX_TEXDESC_HI_LOG2_HEIGHT(util_logbase2(res->b.height0));
         hi |= TGR3D_TEX_TEXDESC_HI_LOD_MIN(lod_min) |
               TGR3D_TEX_TEXDESC_HI_LOD_MAX(lod_max);
         if (!mipmaps) {
            hi |= TGR3D_TEX_TEXDESC_HI_LOD_MAX(1);
            if (!res->b.last_level)
               hi |= TGR3D_TEX_TEXDESC_HI_BASE_LEVEL_ONLY(
                  TGR3D_STATE_ENABLED);
         }
      } else {
         /* NVIDIA's normal NPOT path clamps outside [0,1], even for a
          * repeat sampler. Keep its limitation rather than wrap at the
          * wrong power-of-two boundary.
          */
         lo |= 3;
         hi |= 0xc0 | TGR3D_TEX_TEXDESC_HI_WIDTH(res->b.width0) |
               TGR3D_TEX_TEXDESC_HI_HEIGHT(res->b.height0);
      }
      GRATE_PUSHBUF_WORD(ptr,
                         host1x_opcode_incr(REG_TGR3D_TEX_TEXADDR(i), 1));
      grate_stream_push_read_reloc(stream, &ptr,
                              res->sampler_bo ? res->sampler_bo : res->bo,
                              res->sampler_bo ? 0 : res->level_offset[0]);
      if (res->b.target == PIPE_TEXTURE_CUBE) {
         /* The program fetches a cube map as a 2D array of its six faces
          * (grate_nir_lower_cube()): the third coordinate is the layer,
          * floored and clamped to [0, ARRAY_MAX]; the layers follow each
          * other 1K-aligned (measured on the tablet). The
          * CUBEMAP bit only maps the coordinates from [-1, 1], with t
          * flipped; it does not pick the face. Within a face GL clamps. */
         lo |= 3;
         hi |= TGR3D_TEX_TEXDESC_HI_ARRAY_MAX(5);
      }
      GRATE_PUSHBUF_WORD(ptr,
                         host1x_opcode_incr(REG_TGR3D_TEX_TEXDESC_LO(i), 2));
      GRATE_PUSHBUF_WORD(ptr, lo);
      GRATE_PUSHBUF_WORD(ptr, hi);
      if (!pot_layout) {
         uint32_t aux = TGR3D_TEX_TEXDESC_NPOT_AUX_LOD_MIN(lod_min) |
                        TGR3D_TEX_TEXDESC_NPOT_AUX_LOD_MAX(lod_max);
         aux |= TGR3D_TEX_TEXDESC_NPOT_AUX_LOG2_WIDTH(
            util_logbase2_ceil(res->b.width0));
         aux |= TGR3D_TEX_TEXDESC_NPOT_AUX_LOG2_HEIGHT(
            util_logbase2_ceil(res->b.height0));
         /* Without mipmaps the LOD is clamped to level 0. BASE_LEVEL_ONLY
          * is set only for cube maps: with it, an NPOT texture is always
          * filtered with the magnification filter (measured), even 8x
          * minified, but without it the faces of an NPOT cube map (an
          * array) are fetched at the wrong place. */
         if (!mipmaps) {
            aux |= TGR3D_TEX_TEXDESC_NPOT_AUX_LOD_MAX(1);
            if (res->b.target == PIPE_TEXTURE_CUBE)
               aux |= TGR3D_TEX_TEXDESC_NPOT_AUX_BASE_LEVEL_ONLY(
                  TGR3D_STATE_ENABLED);
         }
         GRATE_PUSHBUF_WORD(
            ptr, host1x_opcode_incr(REG_TGR3D_TEX_TEXDESC_NPOT_AUX(i), 1));
         GRATE_PUSHBUF_WORD(ptr, aux);
      }
   }
   *ptrp = ptr;
}

/* SU_LINE_WIDTH_2 is half the width of a line, in pixels (the draw setup
 * writes 0.5 for one-pixel lines). */
static void
emit_line_width(struct grate_context *context, uint32_t **ptrp)
{
   float width = MAX2(context->rast->base.line_width, 1.0f);

   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(REG_TGR3D_SU_LINE_WIDTH_2, 1));
   GRATE_PUSHBUF_WORD(*ptrp, u_bitcast_f2u(width * 0.5f));
}

/* Polygon offset, as NVIDIA's driver writes it: SU_ZFACTOR is the slope
 * factor as a float, SU_ZBIAS the constant term as a 22-bit signed integer
 * in 1/16 of a Z16 step. One unit is one Z16 step; for Z16NL (the emulated
 * Z24 formats), whose steps are up to 64 of those sixteenths near z = 0, it
 * is 128 of them, the scale NVIDIA's driver uses for one of its depth
 * formats (16 is too little there, measured). */
void
grate_emit_polygon_offset(struct grate_context *context,
                          enum mesa_prim prim, uint32_t **ptrp)
{
   const struct pipe_rasterizer_state *r = &context->rast->base;
   const struct pipe_framebuffer_state *fb = &context->framebuffer.base;
   enum mesa_prim reduced = u_reduced_prim(prim);
   bool on = reduced == MESA_PRIM_TRIANGLES ? r->offset_tri
             : reduced == MESA_PRIM_LINES   ? r->offset_line
                                            : r->offset_point;
   float units = on ? r->offset_units : 0.0f;
   float factor = on ? r->offset_scale : 0.0f;
   float scale = fb->zsbuf.texture &&
                       grate_format_is_emulated_z24(fb->zsbuf.format)
                    ? 128.0f
                    : 16.0f;
   int bias = (int)CLAMP(units * scale, -0x200000, 0x1fffff);

   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(REG_TGR3D_SU_ZBIAS, 2));
   GRATE_PUSHBUF_WORD(*ptrp, TGR3D_SU_ZBIAS_VAL(bias));
   GRATE_PUSHBUF_WORD(*ptrp, u_bitcast_f2u(factor));
}

/* Points take their size from the vertex export of gl_PointSize (its x),
 * or are one pixel wide when the vertex program does not write it. */
static void
emit_point_size(struct grate_context *context, uint32_t **ptrp)
{
   const uint16_t key = GRATE_LINK_KEY(TGSI_SEMANTIC_PSIZE, 0);
   uint32_t param = 0x00000105; /* the draw setup's fixed size */

   for (unsigned i = 0; i < GRATE_VP_MAX_EXPORTS; i++) {
      if (context->vshader->export_key[i] == key) {
         param = TGR3D_SU_POINT_PARAM_VTX_OFFS(i) |
                 TGR3D_SU_POINT_PARAM_ATTR_COMP(TGR3D_ATTR_COMP_X) |
                 TGR3D_SU_POINT_PARAM_POINT_SIZE_MODE(
                    TGR3D_POINT_SIZE_MODE_PSIZE);
         break;
      }
   }

   GRATE_PUSHBUF_WORD(*ptrp, host1x_opcode_incr(REG_TGR3D_SU_POINT_PARAM, 2));
   GRATE_PUSHBUF_WORD(*ptrp, param);
   GRATE_PUSHBUF_WORD(*ptrp, u_bitcast_f2u(0.5f)); /* SU_POINT_WIDTH_2 */
}

/* The relocations grate_emit_state() pushes for the current state: the
 * kernel takes at most 64 per job, and the batching stream submits the open
 * job before a draw that would not fit (see grate_stream_reserve()). Keep in
 * step with the grate_stream_push_reloc() calls of the emit_* functions. */
unsigned
grate_emit_state_relocs(struct grate_context *context)
{
   const struct grate_framebuffer_state *fb = &context->framebuffer;
   const struct grate_shader_blob *fragment;
   unsigned relocs = context->vs->num_elements;

   for (unsigned i = 0; i < fb->num_rts; i++)
      if (fb->rt_mask & (1u << i))
         relocs++;

   if (context->fshader->info.num_spill_slots)
      relocs++;

   /* the pixel spill buffer of the two pipes, and per epoch the constants
    * and the program */
   struct grate_fp_epochs *epochs = fragment_program(context, &fragment, NULL);
   if (epochs)
      relocs += 2 + 2 * epochs->count;

   for (unsigned i = 0; i < 16; i++)
      if (context->sampler_views[i] && context->samplers[i])
         relocs++;

   return relocs;
}

/* a state group that the open job already holds is left out, see
 * grate_stream_state_end() */
#define EMIT_GROUP(group, call)                                         \
   do {                                                                 \
      struct grate_stream *stream_ = &context->gr3d->stream;           \
      struct grate_state_mark mark_ =                                   \
         grate_stream_state_begin(stream_, *ptrp);                      \
      call;                                                             \
      grate_stream_state_end(stream_, group, mark_, ptrp);              \
   } while (0)

void
grate_emit_state(struct grate_context *context, uint32_t **ptrp)
{
   emit_point_size(context, ptrp);
   EMIT_GROUP(1, emit_render_targets(context, ptrp));
   emit_line_width(context, ptrp);
   EMIT_GROUP(2, emit_viewport(context, ptrp));
   EMIT_GROUP(3, emit_guardband(context, ptrp));
   EMIT_GROUP(4, emit_scissor(context, ptrp));
   EMIT_GROUP(5, emit_zsa_state(context, ptrp));
   EMIT_GROUP(6, emit_stencil_state(context, ptrp));
   EMIT_GROUP(7, emit_attribs(context, ptrp));
   EMIT_GROUP(8, emit_vs_uniforms(context, ptrp));
   EMIT_GROUP(9, emit_fs_uniforms(context, ptrp));
   EMIT_GROUP(10, emit_program(context, ptrp));
   EMIT_GROUP(11, emit_textures(context, ptrp));
}

void
grate_context_vbo_init(struct pipe_context *pcontext)
{
   grate_trace();
   pcontext->create_vertex_elements_state = grate_create_vertex_state;
   pcontext->bind_vertex_elements_state = grate_bind_vertex_state;
   pcontext->delete_vertex_elements_state = grate_delete_vertex_state;
}
