#ifndef GRATE_FP_BLEND_H
#define GRATE_FP_BLEND_H

#include <stdint.h>

#include "pipe/p_state.h"

#include "grate_compiler.h"

/* Blend epilogue of the fragment program, see blend.c. */

#define GRATE_FP_BLEND_MAX_PACKETS 3

/* The first of the four slots of the scalar constant bank (registers 32-63)
 * that hold the blend constant, in storage order B, G, R, A, and of the four
 * that hold one minus it (the 1 - x operand modifier does not work on an
 * FP20 constant). Slots 16 and 24 are left alone: they are the quad exchange
 * registers of a program with derivatives. A program whose constants reach
 * GRATE_FP_BLEND_INV_CONST_SLOT cannot use the constant factors. */
#define GRATE_FP_BLEND_INV_CONST_SLOT 20
#define GRATE_FP_BLEND_CONST_SLOT 28

/**
 * Packs the blend state of render target 0 into a 32-bit key that names one
 * epilogue. Returns 0 when nothing needs doing (blending off and every
 * channel written), or when the state uses an equation or factor the
 * epilogue cannot express yet.
 */
uint32_t grate_fp_blend_key(const struct pipe_rt_blend_state *rt);

/**
 * The key for a target written with red and blue swapped (the program
 * stores them swapped, and the destination reads back swapped): the red
 * and blue bits of the colormask trade places. The blend constant is
 * loaded swapped by the caller.
 */
uint32_t grate_fp_blend_key_swap_rb(uint32_t key);

/** True if the epilogue of key reads the blend constant. */
bool grate_fp_blend_uses_constant(uint32_t key);

/**
 * Builds the ALU packets of the epilogue for a key from
 * grate_fp_blend_key(), for a colour in R2/R3 of register row `row` (the
 * destination is read into R0/R1 of that row). Writes 8 words per packet to
 * words and returns the
 * number of packets (at most GRATE_FP_BLEND_MAX_PACKETS), or 0 for a key
 * that is not valid.
 */
unsigned grate_fp_blend_alu(uint32_t key, unsigned row,
                            uint32_t words[GRATE_FP_BLEND_MAX_PACKETS * 8]);

/**
 * Dual-source blending (GL_EXT_blend_func_extended), where factors come from
 * the fragment program's second output, src1:
 *
 *    out = src0 * Fs + dst * Fd         with Fs, Fd made of src1
 *
 * The epilogue cannot hold src0, src1 and the destination at once (a
 * per-pixel value in a global register does not survive the destination
 * read, and R0-R3 hold eight FX10 values), so the draw is split in
 * passes that each blend one colour, which is exact as long as the
 * fragments of one draw do not overlap:
 *
 *    pass dst:  colour = src1,           blend ZERO, Fd'      -> dst * Fd
 *    pass src:  colour = src0 * Fs(src1), blend ONE, ONE      -> + src0 * Fs
 *
 * where Fd' is Fd written with the colour (SRC1_COLOR -> SRC_COLOR).
 */
#define GRATE_FP_DUAL_MAX_PASSES 2

struct grate_fp_dual_pass {
   struct grate_fp_output output; /* what the fragment program stores */
   struct pipe_rt_blend_state rt; /* how that colour is blended */
};

struct grate_fp_dual_plan {
   unsigned num_passes;
   struct grate_fp_dual_pass pass[GRATE_FP_DUAL_MAX_PASSES];
};

/** True if a factor of the state comes from src1. */
bool grate_fp_blend_is_dual(const struct pipe_rt_blend_state *rt);

/**
 * Splits a dual-source state of render target 0 in passes. Returns false
 * for a combination that has no such split (the caller logs the state).
 */
bool grate_fp_blend_dual_plan(const struct pipe_rt_blend_state *rt,
                              struct grate_fp_dual_plan *plan);

#endif
