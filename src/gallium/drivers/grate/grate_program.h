#ifndef GRATE_PROGRAM_H
#define GRATE_PROGRAM_H

#include "pipe/p_context.h"
#include "pipe/p_state.h"

#include "grate_compiler.h"

/* uniform words a refused fragment program may be specialised on */
#define GRATE_FS_MAX_INLINE 8
/* uniform variants kept per program; the oldest goes beyond that */
#define GRATE_FS_MAX_UNIFORM_VARIANTS 16

struct nir_shader;

struct grate_shader_blob {
   uint32_t *commands;
   int num_commands;
};

struct grate_vertex_shader_state {
   struct pipe_shader_state base;
   struct grate_shader_blob blob;
   uint16_t output_mask;
   uint16_t export_key[GRATE_VP_MAX_EXPORTS]; /* see assign_exports() */
   uint32_t
      immediates[GRATE_VP_MAX_IMMEDIATES]
                [4]; /* uploaded with the uniforms, see emit_vs_uniforms() */
   unsigned num_immediates;
};

/* The fragment program with the blend stage for one blend state appended. */
struct grate_blend_variant {
   struct grate_blend_variant *next;
   uint32_t key; /* see grate_fp_blend_key() */
   struct grate_shader_blob blob;
   /* For a program of more than one epoch: its epochs with the blend stage
    * in the last one, like NVIDIA's. NULL for a program of one epoch. */
   struct grate_fp_epochs *epochs;
};

struct grate_fragment_shader_state {
   struct pipe_shader_state base;
   struct grate_shader_blob blob;
   unsigned num_fp_instrs;
   unsigned num_alu_instrs;
   struct grate_blend_variant *variants;
   struct grate_fp_info info;
   /* the texture units the program samples (TGSI samplers declared) */
   uint32_t samplers_used;

   /* Dual-source blending: the programs of the passes, compiled from the
    * same tokens (see grate_fragment_dual_variant()). */
   struct grate_fp_output output;
   struct grate_fragment_shader_state *dual_variants;
   struct grate_fragment_shader_state *next_dual;

   /* A program the compiler refused, whose branches, loop bounds or
    * selects depend on uniforms only: its NIR, and the uniform words that
    * are inlined into the variants compiled for their current values (see
    * grate_fragment_uniform_variant()). In a variant, inline_values is the
    * key and failed is set if that variant was refused too. */
   struct nir_shader *inline_nir;
   unsigned num_inline;
   uint16_t inline_dw[GRATE_FS_MAX_INLINE];
   uint32_t inline_values[GRATE_FS_MAX_INLINE];
   bool failed;
   unsigned num_uniform_variants;
   struct grate_fragment_shader_state *uniform_variants;
   struct grate_fragment_shader_state *next_uniform;
};

struct grate_fragment_shader_state *
grate_fragment_uniform_variant(struct grate_context *context,
                               struct grate_fragment_shader_state *shader);

struct grate_context;

struct grate_fragment_shader_state *
grate_fragment_dual_variant(struct grate_context *context,
                            struct grate_fragment_shader_state *shader,
                            const struct grate_fp_output *output);

const struct grate_blend_variant *
grate_fragment_blend_variant(struct grate_fragment_shader_state *shader,
                             uint32_t key);

void
grate_context_program_init(struct pipe_context *pcontext);

#endif
