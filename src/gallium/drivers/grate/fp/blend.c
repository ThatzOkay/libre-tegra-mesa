#include <string.h>

#include "util/macros.h"

#include "blend.h"
#include "fpir.h"

/*
 * The 3D unit has no blender. A blended fragment program is the application's
 * program plus one more sequencer instruction that reads the destination
 * pixel into R0/R1, and a few ALU packets that combine it with the colour the
 * application left in R2/R3. Both hold FX10 values, two per register.
 *
 * The packets work on storage positions, not channels:
 *
 *    position  0    1    2    3
 *    channel   B    G    R    A
 *    register  R2   R2   R3   R3     (low, high, low, high half)
 *
 * and the same position in R0/R1 is the destination value. One ALU slot
 * computes A * B + C, and optionally + C * D, but D has to be a half of the
 * same register as C. That gives two shapes per position:
 *
 *    plain (source factor ONE or ZERO):
 *       out = dst * Fd + src                       one packet
 *    general:
 *       G = src * Fs  (into global register 16 + position)
 *       out = dst * Fd + G                         packet, nop, packet
 *
 * The nop is the latency gap the compiler's own output stage leaves between
 * a computation and the instruction that stores it.
 *
 * To extend this:
 *
 *  - A factor built from values that can already be read (for example
 *    INV_DST_ALPHA) is one row in blend_factors[].
 *  - A new value (like the second fragment output of dual-source blending)
 *    is a member of enum blend_value and a case in blend_value_operand();
 *    the epilogue also has to make that value readable in a register that
 *    survives the destination read. The blend constant and one minus it
 *    are in slots of the scalar constant bank (GRATE_FP_BLEND_CONST_SLOT,
 *    GRATE_FP_BLEND_INV_CONST_SLOT), which the draw writes when the key
 *    uses them.
 *  - SRC_ALPHA_SATURATE, f = min(As, 1 - Ad), is a source factor that is
 *    not a value that can be read: it is computed first, and so is the
 *    destination term, because the products of a slot are A * B and C * D
 *    with D next to C, and src and f are not next to each other:
 *       H = dst * Fd  (global register 16 + position, if Fd is not ONE
 *                      or ZERO)
 *       f             (global register 16 + a position without H)
 *       out = src * f + H (or dst, or 0)           packet, nop, packet
 *    The alpha factor is ONE then, or a separate one, the same shape with
 *    src * Fs. When every position needs H, f has no slot in the first
 *    packet: it is computed in the second one, and the last reads it from
 *    the forwarding register of its slot (R24), as a step holds at most
 *    three packets.
 *  - A new equation is a row in blend_funcs[] if it is a signed sum of the
 *    two products. MIN and MAX (which ignore the factors) are the ALU's
 *    MIN and MAX ops, a branch of their own in grate_fp_blend_alu().
 *
 * Whatever is not in a table makes grate_fp_blend_key() return 0, and the
 * caller logs the complete state, so nothing is drawn wrongly without a
 * trace.
 */

enum blend_value {
   BLEND_VALUE_ZERO,
   BLEND_VALUE_ONE,
   BLEND_VALUE_SRC_COLOR,
   BLEND_VALUE_SRC_ALPHA,
   BLEND_VALUE_DST_COLOR,
   BLEND_VALUE_DST_ALPHA,
   BLEND_VALUE_CONST_COLOR,
   BLEND_VALUE_CONST_ALPHA,
};

static const struct {
   enum pipe_blendfactor factor;
   enum blend_value value;
   bool invert; /* the factor is 1 - value */
} blend_factors[] = {
   {PIPE_BLENDFACTOR_ZERO, BLEND_VALUE_ZERO, false},
   {PIPE_BLENDFACTOR_ONE, BLEND_VALUE_ONE, false},
   {PIPE_BLENDFACTOR_SRC_COLOR, BLEND_VALUE_SRC_COLOR, false},
   {PIPE_BLENDFACTOR_INV_SRC_COLOR, BLEND_VALUE_SRC_COLOR, true},
   {PIPE_BLENDFACTOR_SRC_ALPHA, BLEND_VALUE_SRC_ALPHA, false},
   {PIPE_BLENDFACTOR_INV_SRC_ALPHA, BLEND_VALUE_SRC_ALPHA, true},
   {PIPE_BLENDFACTOR_DST_COLOR, BLEND_VALUE_DST_COLOR, false},
   {PIPE_BLENDFACTOR_INV_DST_COLOR, BLEND_VALUE_DST_COLOR, true},
   {PIPE_BLENDFACTOR_DST_ALPHA, BLEND_VALUE_DST_ALPHA, false},
   {PIPE_BLENDFACTOR_INV_DST_ALPHA, BLEND_VALUE_DST_ALPHA, true},
   {PIPE_BLENDFACTOR_CONST_COLOR, BLEND_VALUE_CONST_COLOR, false},
   {PIPE_BLENDFACTOR_INV_CONST_COLOR, BLEND_VALUE_CONST_COLOR, true},
   {PIPE_BLENDFACTOR_CONST_ALPHA, BLEND_VALUE_CONST_ALPHA, false},
   {PIPE_BLENDFACTOR_INV_CONST_ALPHA, BLEND_VALUE_CONST_ALPHA, true},
};

static const struct {
   enum pipe_blend_func func;
   bool negate_dst_term; /* result = src * Fs - dst * Fd */
   bool negate_src_term; /* result = dst * Fd - src * Fs */
} blend_funcs[] = {
   {PIPE_BLEND_ADD, false, false},
   {PIPE_BLEND_SUBTRACT, true, false},
   {PIPE_BLEND_REVERSE_SUBTRACT, false, true},
};

/* Bit layout of the key. */
#define KEY_VALID            (1u << 31)
#define KEY_RGB_FUNC_SHIFT   0
#define KEY_ALPHA_FUNC_SHIFT 3
#define KEY_RGB_SRC_SHIFT    6
#define KEY_RGB_DST_SHIFT    11
#define KEY_ALPHA_SRC_SHIFT  16
#define KEY_ALPHA_DST_SHIFT  21
#define KEY_COLORMASK_SHIFT  26
#define KEY_FUNC_MASK        0x7
#define KEY_FACTOR_MASK      0x1f
#define KEY_COLORMASK_MASK   0xf

/* The colormask bit of each storage position: B, G, R, A. */
static const unsigned position_mask_bit[4] = {0x4, 0x2, 0x1, 0x8};

static struct fp_alu_src_operand
src_zero(void)
{
   struct fp_alu_src_operand src = {
      .index = 31,
      .datatype = FP_DATATYPE_FIXED10,
   };

   return src;
}

static struct fp_alu_src_operand
src_one(void)
{
   struct fp_alu_src_operand src = {
      .index = 31,
      .datatype = FP_DATATYPE_FIXED10,
      .sub_reg_select_high = true,
   };

   return src;
}

/* Where a blend value of storage position p is read from. */
static struct fp_alu_src_operand
blend_value_operand(enum blend_value value, unsigned p)
{
   struct fp_alu_src_operand src = {.datatype = FP_DATATYPE_FIXED10};

   switch (value) {
   case BLEND_VALUE_ZERO:
      return src_zero();
   case BLEND_VALUE_ONE:
      return src_one();
   case BLEND_VALUE_SRC_COLOR:
      src.index = 2 + p / 2;
      src.sub_reg_select_high = p & 1;
      return src;
   case BLEND_VALUE_SRC_ALPHA:
      src.index = 3;
      src.sub_reg_select_high = true;
      return src;
   case BLEND_VALUE_DST_COLOR:
      src.index = p / 2;
      src.sub_reg_select_high = p & 1;
      return src;
   case BLEND_VALUE_DST_ALPHA:
      src.index = 1;
      src.sub_reg_select_high = true;
      return src;
   case BLEND_VALUE_CONST_COLOR:
   case BLEND_VALUE_CONST_ALPHA:
      /* the scalar constant bank, one FP20 value per storage position */
      src.index = 32 + GRATE_FP_BLEND_CONST_SLOT +
                  (value == BLEND_VALUE_CONST_ALPHA ? 3 : p);
      src.datatype = FP_DATATYPE_FP20;
      return src;
   }
   UNREACHABLE("invalid blend value");
}

/* Operand for a blend factor; false if the factor is not in the table. */
static bool
blend_factor_operand(enum pipe_blendfactor factor, unsigned p,
                     struct fp_alu_src_operand *src)
{
   for (unsigned i = 0; i < ARRAY_SIZE(blend_factors); i++) {
      if (blend_factors[i].factor != factor)
         continue;

      *src = blend_value_operand(blend_factors[i].value, p);
      if (blend_factors[i].invert &&
          (blend_factors[i].value == BLEND_VALUE_CONST_COLOR ||
           blend_factors[i].value == BLEND_VALUE_CONST_ALPHA)) {
         /* 1 - constant is in the bank too */
         src->index += GRATE_FP_BLEND_INV_CONST_SLOT - GRATE_FP_BLEND_CONST_SLOT;
      } else if (blend_factors[i].invert) {
         /* 1 - x, as the premultiplied epilogue always did it */
         src->minus_one = true;
         src->negate = true;
      }
      return true;
   }
   return false;
}

static bool
factor_is_constant(enum pipe_blendfactor factor)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_CONST_COLOR:
   case PIPE_BLENDFACTOR_INV_CONST_COLOR:
   case PIPE_BLENDFACTOR_CONST_ALPHA:
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA:
      return true;
   default:
      return false;
   }
}

bool
grate_fp_blend_uses_constant(uint32_t key)
{
   if (!(key & KEY_VALID))
      return false;

   return factor_is_constant((key >> KEY_RGB_SRC_SHIFT) & KEY_FACTOR_MASK) ||
          factor_is_constant((key >> KEY_RGB_DST_SHIFT) & KEY_FACTOR_MASK) ||
          factor_is_constant((key >> KEY_ALPHA_SRC_SHIFT) & KEY_FACTOR_MASK) ||
          factor_is_constant((key >> KEY_ALPHA_DST_SHIFT) & KEY_FACTOR_MASK);
}

/* MIN and MAX ignore the factors: out = min(src, dst), one ALU op */
static bool
func_is_minmax(enum pipe_blend_func func)
{
   return func == PIPE_BLEND_MIN || func == PIPE_BLEND_MAX;
}

static bool
blend_func_supported(enum pipe_blend_func func)
{
   if (func_is_minmax(func))
      return true;
   for (unsigned i = 0; i < ARRAY_SIZE(blend_funcs); i++) {
      if (blend_funcs[i].func == func)
         return true;
   }
   return false;
}

uint32_t
grate_fp_blend_key(const struct pipe_rt_blend_state *rt)
{
   struct fp_alu_src_operand probe;

   /* Without blending only the colormask matters, and only when it
    * protects a channel: that is "src * 1 + dst * 0" with the protected
    * channels kept.
    */
   if (!rt->blend_enable) {
      if ((rt->colormask & KEY_COLORMASK_MASK) == KEY_COLORMASK_MASK)
         return 0;

      return KEY_VALID | PIPE_BLEND_ADD << KEY_RGB_FUNC_SHIFT |
             PIPE_BLEND_ADD << KEY_ALPHA_FUNC_SHIFT |
             PIPE_BLENDFACTOR_ONE << KEY_RGB_SRC_SHIFT |
             PIPE_BLENDFACTOR_ZERO << KEY_RGB_DST_SHIFT |
             PIPE_BLENDFACTOR_ONE << KEY_ALPHA_SRC_SHIFT |
             PIPE_BLENDFACTOR_ZERO << KEY_ALPHA_DST_SHIFT |
             (rt->colormask & KEY_COLORMASK_MASK) << KEY_COLORMASK_SHIFT;
   }

   if (!blend_func_supported(rt->rgb_func) ||
       !blend_func_supported(rt->alpha_func))
      return 0;

   /* the factors of MIN and MAX do not matter: one key for all */
   enum pipe_blendfactor rgb_src = rt->rgb_src_factor;
   enum pipe_blendfactor rgb_dst = rt->rgb_dst_factor;
   enum pipe_blendfactor alpha_src = rt->alpha_src_factor;
   enum pipe_blendfactor alpha_dst = rt->alpha_dst_factor;
   if (func_is_minmax(rt->rgb_func))
      rgb_src = rgb_dst = PIPE_BLENDFACTOR_ONE;
   if (func_is_minmax(rt->alpha_func))
      alpha_src = alpha_dst = PIPE_BLENDFACTOR_ONE;

   for (unsigned p = 0; p < 4; p++) {
      bool alpha = p == 3;
      enum pipe_blendfactor src = alpha ? alpha_src : rgb_src;
      enum pipe_blendfactor dst = alpha ? alpha_dst : rgb_dst;

      if ((src != PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE &&
           !blend_factor_operand(src, p, &probe)) ||
          !blend_factor_operand(dst, p, &probe))
         return 0;
   }

   uint32_t key = KEY_VALID | rt->rgb_func << KEY_RGB_FUNC_SHIFT |
          rt->alpha_func << KEY_ALPHA_FUNC_SHIFT |
          rgb_src << KEY_RGB_SRC_SHIFT |
          rgb_dst << KEY_RGB_DST_SHIFT |
          alpha_src << KEY_ALPHA_SRC_SHIFT |
          alpha_dst << KEY_ALPHA_DST_SHIFT |
          (rt->colormask & KEY_COLORMASK_MASK) << KEY_COLORMASK_SHIFT;

   /* not every combination with SRC_ALPHA_SATURATE fits the packets */
   uint32_t words[GRATE_FP_BLEND_MAX_PACKETS * 8];
   return grate_fp_blend_alu(key, 0, words) ? key : 0;
}

uint32_t
grate_fp_blend_key_swap_rb(uint32_t key)
{
   uint32_t red = PIPE_MASK_R << KEY_COLORMASK_SHIFT;
   uint32_t blue = PIPE_MASK_B << KEY_COLORMASK_SHIFT;

   if (!(key & KEY_VALID))
      return key;
   return (key & ~(red | blue)) | ((key & red) ? blue : 0) |
          ((key & blue) ? red : 0);
}

/* Move the operands that name R0-R3 to the registers of row `row`. */
static void
blend_to_row(struct fp_alu_instr *instr, unsigned row)
{
   if (instr->dst.index < 4)
      instr->dst.index += row * 4;
   for (unsigned k = 0; k < 4; k++)
      if (instr->src[k].index < 4)
         instr->src[k].index += row * 4;
}

unsigned
grate_fp_blend_alu(uint32_t key, unsigned row,
                   uint32_t words[GRATE_FP_BLEND_MAX_PACKETS * 8])
{
   struct fp_alu_instr packets[GRATE_FP_BLEND_MAX_PACKETS][4] = {{{0}}};
   struct fp_alu_src_operand fs[4], fd[4];
   enum pipe_blend_func func[4];
   bool general = false, general_at[4] = {false}, saturate[4] = {false};
   bool any_saturate = false;
   unsigned num_packets;
   unsigned colormask = (key >> KEY_COLORMASK_SHIFT) & KEY_COLORMASK_MASK;

   if (!(key & KEY_VALID))
      return 0;

   for (unsigned p = 0; p < 4; p++) {
      bool alpha = p == 3;
      enum pipe_blendfactor src_factor =
         (key >> (alpha ? KEY_ALPHA_SRC_SHIFT : KEY_RGB_SRC_SHIFT)) &
         KEY_FACTOR_MASK;
      enum pipe_blendfactor dst_factor =
         (key >> (alpha ? KEY_ALPHA_DST_SHIFT : KEY_RGB_DST_SHIFT)) &
         KEY_FACTOR_MASK;

      func[p] = (key >> (alpha ? KEY_ALPHA_FUNC_SHIFT : KEY_RGB_FUNC_SHIFT)) &
                KEY_FUNC_MASK;

      /* A channel the colormask protects keeps the destination. */
      if (!(colormask & position_mask_bit[p])) {
         src_factor = PIPE_BLENDFACTOR_ZERO;
         dst_factor = PIPE_BLENDFACTOR_ONE;
         func[p] = PIPE_BLEND_ADD;
      }

      /* min(As, 1 - Ad) for RGB, 1 for alpha */
      if (src_factor == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE &&
          !func_is_minmax(func[p])) {
         if (alpha) {
            src_factor = PIPE_BLENDFACTOR_ONE;
         } else {
            saturate[p] = any_saturate = true;
            src_factor = PIPE_BLENDFACTOR_ONE; /* fs[p] is not used */
         }
      }

      if (!blend_factor_operand(src_factor, p, &fs[p]) ||
          !blend_factor_operand(dst_factor, p, &fd[p]))
         return 0;

      general_at[p] = !func_is_minmax(func[p]) &&
                      src_factor != PIPE_BLENDFACTOR_ONE &&
                      src_factor != PIPE_BLENDFACTOR_ZERO;
      general |= general_at[p];
   }

   /* With SRC_ALPHA_SATURATE the source term of every position is the
    * A * B of the last packet: src * f, or src * Fs for a separate alpha
    * factor. The destination term is the C: dst, 0, or H = dst * Fd from the
    * first packet, where f takes a slot too. */
   bool need_h[4] = {false};
   unsigned f_slot = 4, f_packet = 0, f_reg = 0;
   if (any_saturate) {
      for (unsigned p = 0; p < 4; p++)
         need_h[p] = (saturate[p] || general_at[p]) && fd[p].index != 31;
      for (unsigned p = 0; p < 4 && f_slot == 4; p++)
         if (!need_h[p])
            f_slot = p;
      /* Every position needs H: f goes in the second packet, and the last
       * one reads it as the forwarded result of that slot (R24 + slot; a
       * step has at most three packets) */
      if (f_slot == 4) {
         f_slot = 0;
         f_packet = 1;
         f_reg = 24 + f_slot;
      } else {
         f_reg = 16 + f_slot;
      }
      num_packets = 3;
      general = false;

      for (unsigned p = 0; p < 4; p++) {
         packets[0][p] = packets[1][p] = (struct fp_alu_instr){
            .op = FP_ALU_OP_MAD,
            .dst = {.index = 31},
            .src = {src_zero(), src_one(), src_zero(), src_one()},
         };
         /* H = dst * Fd */
         if (need_h[p])
            packets[0][p] = (struct fp_alu_instr){
               .op = FP_ALU_OP_MAD,
               .dst =
                  {
                     .index = 16 + p,
                     .write_low_sub_reg = true,
                     .write_high_sub_reg = true,
                  },
               .src =
                  {
                     blend_value_operand(BLEND_VALUE_DST_COLOR, p),
                     fd[p],
                     src_zero(),
                     {.index = 0, .datatype = FP_DATATYPE_FIXED10},
                  },
            };
      }
      /* f = min(1 * (1 - Ad), As): the second value of MIN is the third
       * source, and 1 - x is the form of an inverted factor (the second
       * source) */
      struct fp_alu_src_operand inv_dst_alpha;
      blend_factor_operand(PIPE_BLENDFACTOR_INV_DST_ALPHA, 3, &inv_dst_alpha);
      packets[f_packet][f_slot] = (struct fp_alu_instr){
         .op = FP_ALU_OP_MIN,
         .dst =
            {
               .index = f_packet ? 20 : f_reg,
               .write_low_sub_reg = true,
               .write_high_sub_reg = true,
            },
         .src = {src_one(), inv_dst_alpha,
                 blend_value_operand(BLEND_VALUE_SRC_ALPHA, 3), src_one()},
      };
   } else if (general) {
      for (unsigned p = 0; p < 4; p++) {
         /* G = src * Fs */
         packets[0][p] = (struct fp_alu_instr){
            .op = FP_ALU_OP_MAD,
            .dst =
               {
                  .index = 16 + p,
                  .write_low_sub_reg = true,
                  .write_high_sub_reg = true,
               },
            .src =
               {
                  blend_value_operand(BLEND_VALUE_SRC_COLOR, p),
                  fs[p],
                  src_zero(),
                  {.index = 0, .datatype = FP_DATATYPE_FIXED10},
               },
         };

         /* nop */
         packets[1][p] = (struct fp_alu_instr){
            .op = FP_ALU_OP_MAD,
            .dst = {.index = 31},
            .src = {src_zero(), src_one(), src_zero(), src_one()},
         };
      }
      num_packets = 3;
   } else {
      num_packets = 1;
   }

   for (unsigned p = 0; p < 4; p++) {
      struct fp_alu_src_operand dst_term =
         blend_value_operand(BLEND_VALUE_DST_COLOR, p);
      struct fp_alu_src_operand src_term;
      struct fp_alu_instr *out = &packets[num_packets - 1][p];

      if (saturate[p] || (any_saturate && general_at[p])) {
         /* out = src * (f or Fs) + (H, dst or 0) */
         struct fp_alu_src_operand src_value =
            blend_value_operand(BLEND_VALUE_SRC_COLOR, p);
         struct fp_alu_src_operand factor =
            saturate[p] ? (struct fp_alu_src_operand){
                             .index = f_reg,
                             .datatype = FP_DATATYPE_FP20,
                          }
                        : fs[p];
         struct fp_alu_src_operand dst_value =
            need_h[p]                   ? (struct fp_alu_src_operand){
                                             .index = 16 + p,
                                             .datatype = FP_DATATYPE_FP20,
                                          }
            : fd[p].sub_reg_select_high ? dst_term
                                        : src_zero();

         for (unsigned i = 0; i < ARRAY_SIZE(blend_funcs); i++) {
            if (blend_funcs[i].func != func[p])
               continue;
            dst_value.negate = blend_funcs[i].negate_dst_term;
            src_value.negate = blend_funcs[i].negate_src_term;
         }
         *out = (struct fp_alu_instr){
            .op = FP_ALU_OP_MAD,
            .dst =
               {
                  .index = 2 + p / 2,
                  .write_low_sub_reg = !(p & 1),
                  .write_high_sub_reg = p & 1,
                  .saturate = true,
               },
            .src = {src_value, factor, dst_value, src_one()},
         };
         continue;
      }

      if (func_is_minmax(func[p])) {
         /* min(src * 1, dst): the second value is the third source, like
          * the compiler's MIN and MAX */
         *out = (struct fp_alu_instr){
            .op = func[p] == PIPE_BLEND_MIN ? FP_ALU_OP_MIN : FP_ALU_OP_MAX,
            .dst =
               {
                  .index = 2 + p / 2,
                  .write_low_sub_reg = !(p & 1),
                  .write_high_sub_reg = p & 1,
                  .saturate = true,
               },
            .src = {blend_value_operand(BLEND_VALUE_SRC_COLOR, p), src_one(),
                    dst_term, src_one()},
         };
         continue;
      }

      if (general) {
         src_term = (struct fp_alu_src_operand){
            .index = 16 + p,
            .datatype = FP_DATATYPE_FP20,
         };
      } else if (fs[p].index == 31 && !fs[p].sub_reg_select_high) {
         src_term = src_zero();
      } else {
         src_term = blend_value_operand(BLEND_VALUE_SRC_COLOR, p);
      }

      for (unsigned i = 0; i < ARRAY_SIZE(blend_funcs); i++) {
         if (blend_funcs[i].func != func[p])
            continue;
         dst_term.negate = blend_funcs[i].negate_dst_term;
         src_term.negate = blend_funcs[i].negate_src_term;
      }

      *out = (struct fp_alu_instr){
         .op = FP_ALU_OP_MAD,
         .dst =
            {
               .index = 2 + p / 2,
               .write_low_sub_reg = !(p & 1),
               .write_high_sub_reg = p & 1,
               .saturate = true,
            },
         .src = {dst_term, fd[p], src_term, src_one()},
      };

      /* An rD on the same register as rC switches on the second product
       * (see grate_fp_pack_alu()).
       */
      if (out->src[2].index == out->src[3].index)
         out->src[3].index = 0;
   }

   for (unsigned i = 0; i < num_packets; i++) {
      for (unsigned p = 0; p < 4; p++) {
         blend_to_row(&packets[i][p], row);
         grate_fp_pack_alu(words + i * 8 + p * 2, &packets[i][p]);
      }
   }

   return num_packets;
}

static bool
factor_is_dual(enum pipe_blendfactor factor)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_SRC1_COLOR:
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
      return true;
   default:
      return false;
   }
}

bool
grate_fp_blend_is_dual(const struct pipe_rt_blend_state *rt)
{
   return rt->blend_enable && (factor_is_dual(rt->rgb_src_factor) ||
                               factor_is_dual(rt->alpha_src_factor) ||
                               factor_is_dual(rt->rgb_dst_factor) ||
                               factor_is_dual(rt->alpha_dst_factor));
}

/* The factors a pass may use, one row each. `colour` and `alpha` are how
 * the factor reads when the colour channels / the alpha channel are blended
 * against the stored colour (src1 is stored as the colour in the dst pass).
 */
static const struct {
   enum pipe_blendfactor factor;
   enum grate_fp_dual_factor dual;
   enum pipe_blendfactor colour;
   enum pipe_blendfactor alpha;
} dual_factors[] = {
   {PIPE_BLENDFACTOR_ZERO, GRATE_FP_DUAL_ZERO, PIPE_BLENDFACTOR_ZERO,
    PIPE_BLENDFACTOR_ZERO},
   {PIPE_BLENDFACTOR_ONE, GRATE_FP_DUAL_ONE, PIPE_BLENDFACTOR_ONE,
    PIPE_BLENDFACTOR_ONE},
   {PIPE_BLENDFACTOR_SRC1_COLOR, GRATE_FP_DUAL_SRC1_COLOR,
    PIPE_BLENDFACTOR_SRC_COLOR, PIPE_BLENDFACTOR_SRC_ALPHA},
   {PIPE_BLENDFACTOR_INV_SRC1_COLOR, GRATE_FP_DUAL_INV_SRC1_COLOR,
    PIPE_BLENDFACTOR_INV_SRC_COLOR, PIPE_BLENDFACTOR_INV_SRC_ALPHA},
   {PIPE_BLENDFACTOR_SRC1_ALPHA, GRATE_FP_DUAL_SRC1_ALPHA,
    PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_SRC_ALPHA},
   {PIPE_BLENDFACTOR_INV_SRC1_ALPHA, GRATE_FP_DUAL_INV_SRC1_ALPHA,
    PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA},
};

static bool
dual_factor_lookup(enum pipe_blendfactor factor, unsigned *index)
{
   for (unsigned i = 0; i < ARRAY_SIZE(dual_factors); i++) {
      if (dual_factors[i].factor == factor) {
         *index = i;
         return true;
      }
   }
   return false;
}

bool
grate_fp_blend_dual_plan(const struct pipe_rt_blend_state *rt,
                         struct grate_fp_dual_plan *plan)
{
   unsigned src_rgb, src_alpha, dst_rgb, dst_alpha;

   memset(plan, 0, sizeof(*plan));

   /* Only sums: both passes add their term. */
   if (rt->rgb_func != PIPE_BLEND_ADD || rt->alpha_func != PIPE_BLEND_ADD)
      return false;

   if (!dual_factor_lookup(rt->rgb_src_factor, &src_rgb) ||
       !dual_factor_lookup(rt->alpha_src_factor, &src_alpha) ||
       !dual_factor_lookup(rt->rgb_dst_factor, &dst_rgb) ||
       !dual_factor_lookup(rt->alpha_dst_factor, &dst_alpha))
      return false;

   /* dst * Fd, unless Fd is one */
   if (dual_factors[dst_rgb].factor != PIPE_BLENDFACTOR_ONE ||
       dual_factors[dst_alpha].factor != PIPE_BLENDFACTOR_ONE) {
      struct grate_fp_dual_pass *pass = &plan->pass[plan->num_passes++];

      pass->output.mode = GRATE_FP_OUTPUT_SRC1;
      pass->rt = *rt;
      pass->rt.rgb_func = pass->rt.alpha_func = PIPE_BLEND_ADD;
      pass->rt.rgb_src_factor = pass->rt.alpha_src_factor =
         PIPE_BLENDFACTOR_ZERO;
      pass->rt.rgb_dst_factor = dual_factors[dst_rgb].colour;
      pass->rt.alpha_dst_factor = dual_factors[dst_alpha].alpha;
   }

   /* + src0 * Fs, unless Fs is zero */
   if (dual_factors[src_rgb].factor != PIPE_BLENDFACTOR_ZERO ||
       dual_factors[src_alpha].factor != PIPE_BLENDFACTOR_ZERO) {
      struct grate_fp_dual_pass *pass = &plan->pass[plan->num_passes++];

      pass->output.mode = GRATE_FP_OUTPUT_SRC0_TIMES_FACTOR;
      pass->output.factor[0] = dual_factors[src_rgb].dual;
      pass->output.factor[1] = dual_factors[src_alpha].dual;
      pass->rt = *rt;
      pass->rt.rgb_func = pass->rt.alpha_func = PIPE_BLEND_ADD;
      pass->rt.rgb_src_factor = pass->rt.alpha_src_factor =
         PIPE_BLENDFACTOR_ONE;
      pass->rt.rgb_dst_factor = pass->rt.alpha_dst_factor =
         PIPE_BLENDFACTOR_ONE;
   }

   return true;
}
