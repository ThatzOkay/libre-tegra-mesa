#ifndef GRATE_COMPILER_H
#define GRATE_COMPILER_H

#include "util/list.h"

#include <stdint.h>
#include <stdbool.h>

struct tgsi_parse_context;
struct tgsi_full_instruction;

/*
 * Constant RAM layout of a vertex program. Immediates (TGSI_FILE_IMMEDIATE)
 * come first: immediate i is vec4 slot i. The application's uniforms
 * (TGSI_FILE_CONSTANT) follow: uniform k is vec4 slot num_immediates + k.
 * Both are uploaded as one block starting at slot 0 (see emit_vs_uniforms()).
 * A write to REG_TGR3D_VPE_CONST_OFFSET with a non-zero index was found not
 * to move the upload position (2026-10-31, on hardware: data written after it
 * still landed in slot 0), so everything must start at offset 0, and the
 * layout has to be known when the program is compiled; this is why the
 * immediates are put first and the uniforms moved up, and not the other way
 * round.
 */
#define GRATE_VP_MAX_IMMEDIATES 32

/* Logical uniforms are compacted into the scalar FP20 constant bank. */
#define GRATE_FP_MAX_CONSTANTS 32
/* Constants a program may use before it is split into epochs of at most
 * GRATE_FP_MAX_CONSTANTS each. */
#define GRATE_FP_MAX_LOGICAL_CONSTANTS 192
#define GRATE_FP_LOGICAL_WORDS         (GRATE_FP_MAX_LOGICAL_CONSTANTS / 32)
/* The source index of logical constant n: the bank registers R32-R63 for the
 * first 32. The others only exist until split_into_epochs() gives them a
 * bank slot, and are numbered past every register the ALU reads, because
 * 32 + n would be the comparison results (R64-R71) and gl_FragCoord (R72,
 * R73) from n = 32 on. */
#define GRATE_FP_HIGH_CONSTANTS 256

static inline unsigned
grate_fp_constant_index(unsigned n)
{
   return n < 32 ? 32 + n : GRATE_FP_HIGH_CONSTANTS + n - 32;
}

/* The logical constant a source index reads, or -1 for a register. */
static inline int
grate_fp_constant_id(unsigned index)
{
   if (index >= 32 && index < 64)
      return index - 32;
   if (index >= GRATE_FP_HIGH_CONSTANTS &&
       index < GRATE_FP_HIGH_CONSTANTS + GRATE_FP_MAX_LOGICAL_CONSTANTS - 32)
      return index - GRATE_FP_HIGH_CONSTANTS + 32;
   return -1;
}

/* Constants the driver supplies, not the application: a constant whose word is
 * GRATE_FP_DRIVER_WORD_BASE + n takes the value of driver constant n when the
 * bank is uploaded (grate_state.c). 0: the viewport's depth scale, 1: its depth
 * translate (what gl_FragCoord.z needs), 2 and 3: the scale and the offset
 * that make the facing register positive on front faces and negative on back
 * ones (gl_FrontFacing). */
#define GRATE_FP_DRIVER_WORD_BASE 0x1c000 /* vec4 index 0x7000: a TGSI register index has 16 bits */
#define GRATE_FP_DRIVER_Z_SCALE   (GRATE_FP_DRIVER_WORD_BASE + 0)
#define GRATE_FP_DRIVER_Z_OFFSET  (GRATE_FP_DRIVER_WORD_BASE + 1)
#define GRATE_FP_DRIVER_FACE_SCALE  (GRATE_FP_DRIVER_WORD_BASE + 2)
#define GRATE_FP_DRIVER_FACE_OFFSET (GRATE_FP_DRIVER_WORD_BASE + 3)
#define GRATE_FP_UNIFORM_COMPONENTS 256

/* Vertex exports (VPE output registers, the VC rows of the setup unit's
 * link table): 0 is the position, and there are 16 of them. */
#define GRATE_VP_MAX_EXPORTS 16

/* The link key of a varying: its TGSI semantic name and index. Vertex and
 * fragment programs are compiled apart, so the link table is resolved by key
 * at draw time (see emit_program() in grate_state.c). 0: no key. */
#define GRATE_LINK_KEY(name, index) ((uint16_t)((((name) + 1) << 8) | (index)))
#define GRATE_LINK_KEY_NONE 0

/* Open IF and BGNLOOP constructs of a vertex program, see vp/tgsi.c */
#define GRATE_VP_MAX_CF_DEPTH 16

struct grate_vp_cf {
   bool is_loop;
   bool has_else;
   unsigned label_a; /* IF: the else part (or ENDIF), loop: the top */
   unsigned label_b; /* IF: ENDIF once there is an ELSE, loop: the end */
};

struct grate_vp_shader {
   struct list_head instructions;
   struct grate_vp_cf cf[GRATE_VP_MAX_CF_DEPTH];
   unsigned cf_depth;
   unsigned num_labels;
   unsigned
      addr_lane; /* lane the last ARL loaded: where relative reads look */
   unsigned temp_base; /* 1 with an ARL: r0 is its destination, the program's
                          temporaries start at r1 */
   uint16_t output_mask;
   /* the export of every TGSI output, and the link key of every export */
   uint8_t output_export[GRATE_VP_MAX_EXPORTS];
   uint16_t export_key[GRATE_VP_MAX_EXPORTS];
   uint32_t immediates[GRATE_VP_MAX_IMMEDIATES]
                      [4]; /* raw 32-bit words, slot i of the immediates */
   unsigned num_immediates;
   unsigned num_temps; /* TGSI temporaries declared; scratch temporaries start
                          here */
   bool failed; /* the program cannot be compiled: refuse the shader */
};

struct grate_bo;

/* A fragment program of more than one epoch, in NVIDIA's scheme: every
 * epoch is a block of register writes (the program of up to 64 steps, the
 * resets of the instruction offsets and the like) that the sequencer loads
 * by DMA from a program buffer, plus a packet of fragment constants that it
 * loads by DMA from a constant buffer, and the epochs run one after the
 * other with their accumulators kept between them. The program buffer holds
 * the blocks; the constant buffer is rewritten for every draw from the
 * uniforms. */
#define GRATE_FP_MAX_EPOCHS 5

struct grate_fp_epoch {
   unsigned prog_offset; /* byte offset of the block in the program buffer */
   unsigned prog_words;  /* length of the block in words */
   unsigned steps;       /* instructions of this epoch */
   unsigned packets;     /* ALU packets of this epoch */
   unsigned const_bank;  /* first bank slot of the constant packet */
   unsigned num_constants;
   struct {
      int word; /* -1 for an immediate */
      float immediate;
   } constants[GRATE_FP_MAX_CONSTANTS];
};

struct grate_fp_epochs {
   unsigned count;
   struct grate_fp_epoch epoch[GRATE_FP_MAX_EPOCHS];
   uint32_t *program; /* the blocks, uploaded on first use */
   unsigned program_bytes;
   struct grate_bo *program_bo;
   unsigned constant_bytes;
};

struct grate_fp_info {
   /* src selects the vertex export in its VC_ROW field; key is the link key
    * of the varying, which replaces that export at draw time */
   struct {
      uint32_t src;
      uint32_t dst;
      uint16_t key;
   } inputs[16];
   int num_inputs;
   int color_input;
   int max_tram_row;
   /* A varying of which the fragment program reads x and y only is linked a
    * second time into the same tram row, columns 2 and 3 (a second setup
    * instruction with the same source): var2/var3 of that row read the same
    * x/y as var0/var1, so an interpolation can write R2/R3 as well as R0/R1.
    * NVIDIA's compiler allocates such a varying twice (tram row allocator of
    * libcgdrv.so); dup_rows has a bit for every tram row done this way. */
   struct {
      uint32_t src;
      uint32_t dst;
      uint16_t key;
   } dup_inputs[8];
   unsigned num_dup_inputs;
   uint32_t dup_rows;
   /* Scalar hardware constants: uniforms point into TGSI constant buffer 0;
    * immediates share the same 32-entry FP20 bank. */
   struct {
      int word; /* -1 for an immediate */
      float immediate;
   } constants[GRATE_FP_MAX_LOGICAL_CONSTANTS];
   unsigned num_constants;
   /* Register rows (groups of four registers R4k..R4k+3) the program needs,
    * 1 to 4: GLOBAL_PIX_ATTR.NUM_ROWS + 1. Set by grate_tgsi_to_fp(). */
   unsigned num_rows;
   unsigned num_spill_slots;
   /* Not NULL for a program of more than one epoch, which owns it. */
   struct grate_fp_epochs *epochs;
};

/* NUM_QID - 1 of the register file for a program of 1 to 4 register rows,
 * the numbers of NVIDIA's driver for a capacity of 0x12c. */
static inline unsigned
grate_fp_max_qid(unsigned rows)
{
   static const unsigned max_qid_for_rows[] = {0, (0x12c - 1) >> 2,
                                               (0x12c - 1) >> 3,
                                               (0x12c - 1) / 12,
                                               (0x12c - 1) >> 4};
   return max_qid_for_rows[rows];
}

/* vec4 immediates of the TGSI program; their values are scalar constants,
 * so a program that has more than fits the constants anyway */
#define GRATE_FP_MAX_IMMEDIATES 64
#define GRATE_FP_MAX_TEMPS      64
/* Temporaries that live within one TGSI instruction (staging of varyings and
 * scratch sums) come after the declared ones. */
#define GRATE_FP_STAGE_TEMPS    3
#define GRATE_FP_MAX_SPILLS     256
/* P128 elements, four pixels per quad, and 19 quad IDs at four rows. */
#define GRATE_FP_SPILL_SURFACE 4
#define GRATE_FP_SPILL_STRIDE  (16 * 4 * 19)

struct grate_fp_shader {
   unsigned num_temporaries;
   /* Encoded scalar locations: register[6:0], FX10 bit 8, high half bit 9;
    * -1 is absent and -2-slot names an FP20 scalar in the spill surface.
    * The extra virtual temporary is reserved for interpolation staging. */
   int temp_src[GRATE_FP_MAX_TEMPS + GRATE_FP_STAGE_TEMPS][4];
   int temp_dst[GRATE_FP_MAX_TEMPS + GRATE_FP_STAGE_TEMPS][4];
   /* A clean backing slot remains valid after a reload until this
    * virtual component is overwritten or dies. */
   int spill_slot[GRATE_FP_MAX_TEMPS + GRATE_FP_STAGE_TEMPS][4];
   uint8_t occupied[72];
   uint8_t claimed[72];
   uint8_t reusable[72];
   bool spilling;
   /* DDX/DDY use the quad exchange registers r32, r40, r48 and r56, which
    * the constants must not occupy. */
   bool uses_derivatives;
   /* index of the TGSI system value with the POSITION semantic (gl_FragCoord), -1 none */
   int position_sysval;
   /* index of the fragment input with the POSITION semantic (gl_FragCoord), -1 none; it
    * is not a varying: the inputs after it are numbered one lower */
   int position_input;
   /* index of the fragment input with the FACE semantic (gl_FrontFacing), -1
    * none; not a varying either: the inputs after it are numbered one lower */
   int face_input;
   /* the link key of every fragment input (after the gl_FragCoord shift) */
   uint16_t input_key[16];
   bool register_pressure;
   const struct tgsi_full_instruction *current_instruction;
   const struct tgsi_full_instruction *code_start;
   const struct tgsi_full_instruction *code_end;
   uint8_t pinned[72];
   bool spill_used[GRATE_FP_MAX_SPILLS];
   bool spill_fx10[GRATE_FP_MAX_SPILLS];
   bool late_rows;
   bool texture_rows;
   /* the value being allocated lives across an SFU op, which needs rows R0-R3
    * for its operand and result: keep it out of them */
   bool avoid_rows;
   /* the TGSI had a MAD */
   bool has_mad;

   bool allocation_failed;
   float immediates[GRATE_FP_MAX_IMMEDIATES][4];
   unsigned num_immediates;
   struct list_head fp_instructions;
   struct list_head alu_instructions;
   struct list_head mfu_instructions;
   struct grate_fp_info info;
};

/**
 * Which fragment output a fragment program stores as its colour. Dual-source
 * blending (fp/blend.c) splits a draw into passes that each store one value
 * computed from the shader's two outputs, src0 (output 0) and src1
 * (output 1).
 */
enum grate_fp_output_mode {
   /* output 0, as the application wrote it */
   GRATE_FP_OUTPUT_SRC0,
   /* output 1 */
   GRATE_FP_OUTPUT_SRC1,
   /* output 0 * factor(output 1), see grate_fp_dual_factor */
   GRATE_FP_OUTPUT_SRC0_TIMES_FACTOR,
};

/* A blend factor made of src1 (the second fragment output). */
enum grate_fp_dual_factor {
   GRATE_FP_DUAL_ZERO,
   GRATE_FP_DUAL_ONE,
   GRATE_FP_DUAL_SRC1_COLOR,
   GRATE_FP_DUAL_INV_SRC1_COLOR,
   GRATE_FP_DUAL_SRC1_ALPHA,
   GRATE_FP_DUAL_INV_SRC1_ALPHA,
};

struct grate_fp_output {
   enum grate_fp_output_mode mode;
   /* GRATE_FP_OUTPUT_SRC0_TIMES_FACTOR: the factor of the colour channels
    * and of the alpha channel */
   enum grate_fp_dual_factor factor[2];
   /* store blue in red and red in blue: a 16-bit render target is written
    * with red and blue swapped (see grate_rt_swaps_red_blue()) */
   bool swap_rb;
};

void
grate_tgsi_to_vp(struct grate_vp_shader *vp, struct tgsi_parse_context *tgsi);

void grate_tgsi_to_fp(struct grate_fp_shader *fp,
                      struct tgsi_parse_context *tgsi,
                      const struct grate_fp_output *output, bool spilling, bool split_mad);

#endif
