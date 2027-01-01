/*
 * A fragment program layout like NVIDIA's: a list scheduler over single ALU
 * slot operations and unit operations (interpolation or SFU, fetch, output
 * write) that puts a unit operation on any step (it works on the register row
 * step % rows), allocates the registers while it schedules, and packs several
 * operations into one ALU packet.
 *
 * It takes the program the emitter wrote (registers allocated for units on R0
 * to R3 of row 0, one TGSI instruction per step), splits it into values (one
 * value per register write), and schedules the operations again. The result
 * replaces align_to_rows() only if grate_fp_layout_signature() says it does
 * the same as the original; otherwise the caller keeps the old layout.
 *
 * Rules (docs/grate-alu-latency.md): a unit operation on step s uses the row
 * s % rows and acts before the ALU packets of the step; an ALU result is
 * visible two packets later or in a later round; a round is `rows` steps; the
 * first step of every round holds an ALU packet; a step holds at most three
 * packets; the output write sits on the first step of the last round.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/macros.h"
#include "util/u_memory.h"

#include "fp/fpir.h"
#include "fp/layout.h"
#include "grate_compiler.h"

#define L2_MAX_OPS   512
#define L2_MAX_DEFS  1024
#define L2_MAX_STEPS 64
#define L2_SRCS 4 /* A, B, C and the old value of a conditional destination */

enum l2_kind { L2_ALU, L2_MFU, L2_TEX, L2_DW };

struct l2_def {
   unsigned width;      /* 2: FP20 in a whole register, 1: one half */
   int tie_k, tie_half; /* row-relative register and half; -1 when free */
   bool pair_rel;       /* tie_k is 0/1 within the register pair of its class
                           (cls_pair): a value of a fetch */
   int cls;             /* class of the unit operations tied to it */
   int writer;
   int uses_left;
   bool written;
   int step;
   int64_t issue;
   int64_t last_read; /* position of the last read, issue when none */
   int64_t land;      /* position from which a read in its round sees it */
   int64_t start;     /* earliest moment it may change its register */
   int last_reader;   /* operation of the last read */
   int reg, half;     /* assigned location, -1 when none */
   int fixed_reg,
      fixed_half; /* a pinned comparison register (R64..R71), -1 when none */
   int readers[16];
   unsigned num_readers;
   bool reg_free;  /* every use is a forward: the slot writes R31 */
   bool dead;      /* folded away */
   int interp_key; /* tram row << 3 | variable, for an interpolated value,
                      else -1 */
   bool quad;      /* a write to the quad exchange port r32: no register, read
                      back as r32/r40/r48/r56 at a fixed distance */
   bool detached;  /* the copy of an interpolated value (see s->detach) */
};

struct l2_op {
   enum l2_kind kind;
   struct fp_alu_instr alu;
   int src_def[L2_SRCS];
   int fwd[3]; /* slot of the packet before that supplies source k as R24-R27,
                  -1 none */
   int pre[24]; /* operations that must be placed before this one */
   unsigned num_pre;
   int dst_def;
   const struct fp_mfu_instr *mfu;
   uint32_t tex;
   struct fp_dw_instr dw;
   int in[4];
   unsigned num_in;
   int out[4];
   unsigned num_out;
   int cls;
   int orig;
   int height;
   bool placed;
   bool paired; /* an interpolation made for one fetch: goes on its step */
   unsigned pair_mask; /* register pairs a fetch may use: 1 R0/R1, 2 R2/R3
                          (only with dyn_pair, else pair_mask is the pair) */
   bool tex_hi;        /* a fetch of fixed pair: R2/R3 instead of R0/R1 */
   bool tex_layer;     /* an array fetch: also reads the layer, in R2 */
   bool dead;   /* folded away */
   /* the terms of a sum go into one packet, see l2_fuse_sums(): the leader
    * takes slot 0 and its mates the slots after it */
   int leader; /* the leader of a mate, else -1 */
   int mates[2];
   unsigned num_mates;
   int step, packet, slot;
};

struct l2 {
   unsigned rows;
   struct l2_op ops[L2_MAX_OPS];
   unsigned num_ops;
   struct l2_def defs[L2_MAX_DEFS];
   unsigned num_defs;
   int cls_parent[L2_MAX_OPS];
   int cls_row[L2_MAX_OPS];
   int cls_pair[L2_MAX_OPS]; /* register pair (0, 1) of a fetch's class, -1 */
   /* schedule: packets per step, and the slot operations of every packet */
   bool sums;         /* put the terms of a sum into one packet */
   unsigned num_sums; /* sums there are to fuse, fused or not */
   unsigned steps;
   unsigned step_packets[L2_MAX_STEPS];
   int64_t step_first[L2_MAX_STEPS];
   int step_mfu[L2_MAX_STEPS];
   int step_tex[L2_MAX_STEPS];
   int packet_op[L2_MAX_STEPS][3][4];
   int64_t total_packets;
   bool verbose;
   unsigned folded; /* copies removed */
   /* copy every interpolated value into a free register right after the
    * interpolation: the interpolation unit writes the registers of a row,
    * and a value that stays there for the whole program keeps a fetch from
    * using that row */
   bool detach;
   /* the copy of an interpolated value that feeds a fetch becomes an
    * interpolation of its own (NVIDIA interpolates the coordinates again for
    * every fetch), which the scheduler puts on the fetch's step */
   bool reinterp;
   /* with reinterp: a fetch picks R0/R1 or R2/R3 when its class gets its
    * row, else it keeps R2/R3 */
   bool dyn_pair;
   uint32_t dup_rows; /* grate_fp_info.dup_rows: var2/var3 alias var0/var1 */
   bool nodup;        /* candidate: lay out as if no row were linked twice */
   bool prop; /* candidate: readers of a copy read its source instead */
   unsigned num_propped; /* copies removed that way */
   struct fp_mfu_instr synth_mfu[64];
   unsigned num_synth;
   /* an operation may only be scheduled when fewer than this many operations
    * that came before it in the program are still waiting */
   unsigned window;
   /* a program with more constants than the bank holds is split into passes
    * between rounds: the most constants one round may read, 0 for no limit */
   unsigned round_constants;
   bool deriv;
   uint32_t round_bits[L2_MAX_STEPS][GRATE_FP_LOGICAL_WORDS];
};

static bool alu_is_plain_copy(const struct fp_alu_instr *a);
static unsigned l2_fold_copies(struct l2 *s);
static unsigned l2_cse_interp(struct l2 *s);
static unsigned l2_fuse_sums(struct l2 *s);

static int
cls_find(struct l2 *s, int a)
{
   while (s->cls_parent[a] != a)
      a = s->cls_parent[a] = s->cls_parent[s->cls_parent[a]];
   return a;
}

static void
cls_union(struct l2 *s, int a, int b)
{
   a = cls_find(s, a);
   b = cls_find(s, b);
   if (a != b)
      s->cls_parent[b] = a;
}

/* ---- extraction ---- */

static int
new_def(struct l2 *s, unsigned width, int writer)
{
   if (s->num_defs >= L2_MAX_DEFS)
      return -1;
   struct l2_def *d = &s->defs[s->num_defs];
   memset(d, 0, sizeof(*d));
   d->width = width;
   d->tie_k = d->tie_half = -1;
   d->cls = -1;
   d->writer = writer;
   d->reg = d->half = -1;
   d->fixed_reg = d->fixed_half = -1;
   d->interp_key = -1;
   return s->num_defs++;
}

static bool
tie(struct l2 *s, int def, int op, int k, int half)
{
   struct l2_def *d = &s->defs[def];
   if (d->tie_k >= 0 && (d->tie_k != k || d->tie_half != half))
      return false;
   d->tie_k = k;
   d->tie_half = half;
   if (d->cls >= 0)
      cls_union(s, d->cls, op);
   else
      d->cls = op;
   return true;
}

/* the definitions the halves of a register hold, -1 when never written */
struct l2_cur {
   int def[48];
   int quad; /* the last write to the quad exchange port, -1 none */
};

/* R0-R15, then R64-R71 */
static int
cur_slot(unsigned reg)
{
   if (reg < 16)
      return reg;
   if (reg >= 64 && reg < 72)
      return 16 + (reg - 64);
   return -1;
}

static int
cur_get(const struct l2_cur *c, unsigned reg, unsigned half)
{
   int sl = cur_slot(reg);
   return sl < 0 ? -1 : c->def[sl * 2 + half];
}

static int
cur_fp20(const struct l2_cur *c, unsigned reg)
{
   int a = cur_get(c, reg, 0), b = cur_get(c, reg, 1);
   return a == b ? a : -2;
}

/* An operation that copies the FP20 value of def src (a MAD src * 1 + 0, as
 * the emitter writes them) into a new value; returns the new value. The
 * operation is appended to the program, so it must be called where the
 * emitter would have written the copy. */
static int
l2_new_copy(struct l2 *s, int src, bool *ok)
{
   *ok = false;
   if (s->num_ops >= L2_MAX_OPS)
      return -1;
   int ci = s->num_ops;
   struct l2_op *c = &s->ops[ci];
   memset(c, 0, sizeof(*c));
   c->kind = L2_ALU;
   c->orig = ci;
   c->cls = -1;
   s->cls_parent[ci] = ci;
   s->cls_row[ci] = -1;
   s->cls_pair[ci] = -1;
   c->alu.op = FP_ALU_OP_MAD;
   c->alu.condition = FP_CONDITION_ALWAYS;
   c->alu.scale = FP_SCALE_NONE;
   c->alu.dst.write_low_sub_reg = c->alu.dst.write_high_sub_reg = true;
   c->alu.src[0].datatype = FP_DATATYPE_FP20;
   c->alu.src[1].datatype = FP_DATATYPE_FIXED10;
   c->alu.src[1].index = 31;
   c->alu.src[1].sub_reg_select_high = true;
   c->alu.src[2].datatype = FP_DATATYPE_FIXED10;
   c->alu.src[2].index = 31;
   c->alu.src[3].index = 31;
   c->src_def[0] = src;
   c->src_def[1] = c->src_def[2] = c->src_def[3] = -1;
   int nd = new_def(s, 2, ci);
   if (nd < 0)
      return -1;
   struct l2_def *sd = &s->defs[src];
   if (sd->num_readers >= 16)
      return -1;
   sd->readers[sd->num_readers++] = ci;
   c->dst_def = nd;
   s->defs[nd].detached = true;
   s->num_ops++;
   *ok = true;
   return nd;
}

static bool
l2_extract(struct l2 *s, const struct grate_fp_shader *fp)
{
   s->dup_rows = s->nodup ? 0 : fp->info.dup_rows;
   unsigned num_packets = list_length(&fp->alu_instructions);
   unsigned num_mfus = list_length(&fp->mfu_instructions);
   const struct fp_alu_instr_packet **pk =
      calloc(num_packets + 1, sizeof(*pk));
   const struct fp_mfu_instr **mf = calloc(num_mfus + 1, sizeof(*mf));
   if (!pk || !mf) {
      free(pk);
      free(mf);
      return false;
   }
   unsigned i = 0;
   list_for_each_entry (struct fp_alu_instr_packet, p, &fp->alu_instructions,
                        link)
      pk[i++] = p;
   i = 0;
   list_for_each_entry (struct fp_mfu_instr, m, &fp->mfu_instructions, link)
      mf[i++] = m;

   struct l2_cur cur;
   memset(&cur, 0xff, sizeof(cur));
   const bool deriv = fp->uses_derivatives;
   bool ok = true;
   bool have_dw = false;
   /* the value stored under each spill slot, so that a reload can read it */
   struct {
      unsigned key;
      int def;
   } mem[256];
   unsigned num_mem = 0;

#define NEWOP(k_)                                                            \
   ({                                                                        \
      if (s->num_ops >= L2_MAX_OPS) {                                        \
         ok = false;                                                         \
         break;                                                              \
      }                                                                      \
      struct l2_op *o_ = &s->ops[s->num_ops];                                \
      memset(o_, 0, sizeof(*o_));                                            \
      o_->kind = (k_);                                                       \
      o_->orig = s->num_ops;                                                 \
      o_->cls = s->num_ops;                                                  \
      o_->dst_def = -1;                                                      \
      o_->leader = -1;                                                       \
      s->cls_parent[s->num_ops] = s->num_ops;                                \
      s->cls_row[s->num_ops] = -1;                                           \
      s->cls_pair[s->num_ops] = -1;                                          \
      o_;                                                                    \
   })

   list_for_each_entry (struct fp_instr, instr, &fp->fp_instructions, link) {
      if (instr->pseq && !instr->spill_load) {
         ok = false;
         break;
      }
      int reload_def = -1;
      if (instr->spill_load) {
         unsigned key = (instr->pseq & 0xffff) >> 6;
         for (unsigned k = 0; k < num_mem; k++)
            if (mem[k].key == key)
               reload_def = mem[k].def;
         if (reload_def < 0) {
            ok = false;
            break;
         }
      }
      if (instr->dw.enable && instr->dw.spill) {
         /* a spill store: remember the value, the store itself goes away */
         if (instr->alu_sched.num_instructions != 1 || num_mem >= 256) {
            ok = false;
            break;
         }
         const struct fp_alu_instr *a =
            &pk[instr->alu_sched.address]->slots[0];
         int d;
         if (a->src[0].index >= 16) {
            ok = false;
            break;
         }
         d =
            a->src[0].datatype == FP_DATATYPE_FIXED10
               ? cur_get(&cur, a->src[0].index, a->src[0].sub_reg_select_high)
               : cur_fp20(&cur, a->src[0].index);
         if (d < 0) {
            ok = false;
            break;
         }
         unsigned key = instr->dw.spill_args >> 4, k;
         for (k = 0; k < num_mem && mem[k].key != key; k++)
            ;
         mem[k].key = key;
         mem[k].def = d;
         if (k == num_mem)
            num_mem++;
         continue;
      }
      if (instr->mfu_sched.num_instructions) {
         const struct fp_mfu_instr *m = mf[instr->mfu_sched.address];
         bool sfu = m->sfu.op != FP_SFU_OP_NOP && m->sfu.reg < 4;
         bool var = false;
         for (unsigned k = 0; k < 4; k++)
            var |= m->var[k].op != FP_VAR_OP_NOP;
         if ((sfu && var) || (!sfu && !var) || (sfu && m->sfu.reg > 3)) {
            /* a step with an interpolation helper only: nothing to move */
            if (!sfu && !var)
               continue;
            ok = false;
            break;
         }
         struct l2_op *op = NEWOP(L2_MFU);
         op->mfu = m;
         int oi = s->num_ops++;
         if (sfu) {
            int din = cur_fp20(&cur, m->sfu.reg);
            if (din < 0) {
               ok = false;
               break;
            }
            op->in[op->num_in++] = din;
            if (!tie(s, din, oi, m->sfu.reg, -1)) {
               ok = false;
               break;
            }
            int dout = new_def(s, 2, oi);
            if (dout < 0 || !tie(s, dout, oi, m->sfu.reg, -1)) {
               ok = false;
               break;
            }
            op->out[op->num_out++] = dout;
            cur.def[m->sfu.reg * 2] = cur.def[m->sfu.reg * 2 + 1] = dout;
         } else {
            for (unsigned k = 0; k < 4; k++) {
               if (m->var[k].op == FP_VAR_OP_NOP)
                  continue;
               if (m->var[k].op != FP_VAR_OP_FP20) {
                  ok = false;
                  break;
               }
               int d = new_def(s, 2, oi);
               if (d < 0 || !tie(s, d, oi, k, -1)) {
                  ok = false;
                  break;
               }
               s->defs[d].interp_key = (m->var[k].tram_row << 3) | k;
               op->out[op->num_out++] = d;
               cur.def[k * 2] = cur.def[k * 2 + 1] = d;
            }
            if (!ok)
               break;
            if (s->detach && !s->reinterp) {
               for (unsigned k = 0; k < 4 && ok; k++) {
                  if (m->var[k].op == FP_VAR_OP_NOP)
                     continue;
                  int src = cur.def[k * 2];
                  int nd = l2_new_copy(s, src, &ok);
                  if (!ok)
                     break;
                  cur.def[k * 2] = cur.def[k * 2 + 1] = nd;
               }
               if (!ok)
                  break;
            }
         }
      }
      if (instr->tex & (1 << 10)) {
         /* An array fetch was right on the tablet with one row of
          * registers only: with two (shaders.random.texture.fragment.10)
          * the image was wrong though the evaluator found the layout equal
          * to the sequential program. */
         if ((instr->tex & 0x10) || (instr->tex_layer && s->rows != 1)) {
            ok = false;
            break;
         }
         struct l2_op *op = NEWOP(L2_TEX);
         op->tex = instr->tex;
         op->tex_layer = instr->tex_layer;
         int oi = s->num_ops++;
         /* The interpolation unit reads lane k of the varying for register
          * k, so a fetch whose coordinates are interpolated again can use
          * R2/R3 (TEX_INST_DATA 0x430) only for a varying linked into
          * columns 2/3 as well (grate_fp_info.dup_rows); otherwise it has to
          * use R0/R1. The other fetches may use R2/R3 */
         unsigned mask = 1;
         bool either = false;
         /* A biased fetch (bit 12) reads the bias from R3 with the
          * coordinates in R0/R1: it keeps that pair */
         const bool bias = instr->tex & (1 << 12);
         /* An array fetch (a lowered cube map) also reads the layer, from
          * R2 with the coordinates in R0/R1: it keeps that pair. */
         if (s->reinterp && !instr->tex_layer && !bias) {
            bool again = false, all_dup = true;
            unsigned direct = 0;
            for (unsigned k = 0; k < 2; k++) {
               int d = cur_fp20(&cur, k);
               if (d < 0)
                  continue;
               const struct l2_op *w = &s->ops[s->defs[d].writer];
               int key = s->defs[d].interp_key;
               if (key < 0 && w->kind == L2_ALU && w->src_def[0] >= 0 &&
                   w->src_def[1] < 0 && w->src_def[2] < 0 &&
                   alu_is_plain_copy(&w->alu))
                  key = s->defs[w->src_def[0]].interp_key;
               if (key < 0)
                  continue;
               again = true;
               direct++;
               all_dup &= (key >> 3) < 32 && (s->dup_rows >> (key >> 3) & 1);
            }
            /* with dyn_pair the scheduler picks the pair of the class
             * (cls_pair), else it is fixed here */
            mask = again && !all_dup ? 1 : (s->dyn_pair ? 3 : 2);
            /* The fetch at the base coordinate itself (no offset added)
             * needs no ALU operation, so it goes on the first step, and its
             * result then waits in its row until the accumulation reaches
             * it. On R2/R3 that holds the row against the other fetches for
             * several rounds, and the program needs a round more. Either
             * pair is valid for it (the varying is linked twice); NVIDIA
             * also mixes TEX_INST_DATA 0x400 (R0/R1) and 0x430 (R2/R3) in
             * one program. */
            if (!s->dyn_pair && again && all_dup && direct == 2) {
               mask = 3;
               either = true;
            }
         }
         op->pair_mask = mask;
         const bool rel =
            (s->dyn_pair || either) && !instr->tex_layer && !bias;
         const unsigned fixed = rel ? 0 : (mask == 2);
         op->tex_hi = fixed;
         for (unsigned k = 0; k < 2; k++) {
            int d = cur_fp20(&cur, k);
            if (d >= 0 && (s->defs[d].detached ||
                           (s->reinterp && s->defs[d].interp_key >= 0))) {
               /* the fetch gets its own copy: the long-lived value must not
                * sit in the fetch's registers */
               d = l2_new_copy(s, d, &ok);
               if (!ok)
                  break;
               s->defs[d].detached = false;
            }
            if (d < 0 || !tie(s, d, oi, 2 * fixed + k, -1)) {
               ok = false;
               break;
            }
            s->defs[d].pair_rel = rel;
            op->in[op->num_in++] = d;
         }
         if (ok && instr->tex_layer) {
            int d = cur_fp20(&cur, 2);
            if (d >= 0 && s->defs[d].detached) {
               d = l2_new_copy(s, d, &ok);
               if (ok)
                  s->defs[d].detached = false;
            }
            if (!ok || d < 0 || !tie(s, d, oi, 2, -1))
               ok = false;
            else
               op->in[op->num_in++] = d;
         }
         if (ok && bias) {
            int d = cur_fp20(&cur, 3);
            if (d >= 0 && s->defs[d].detached) {
               d = l2_new_copy(s, d, &ok);
               if (ok)
                  s->defs[d].detached = false;
            }
            if (!ok || d < 0 || !tie(s, d, oi, 3, -1))
               ok = false;
            else
               op->in[op->num_in++] = d;
         }
         if (!ok)
            break;
         for (unsigned c = 0; c < 4; c++) {
            int d = new_def(s, 1, oi);
            /* the fetch is rebuilt in place (bit 5 clear): the result
             * overwrites the coordinates' register pair */
            if (d < 0 || !tie(s, d, oi, 2 * fixed + c / 2, c % 2)) {
               ok = false;
               break;
            }
            s->defs[d].pair_rel = rel;
            op->out[op->num_out++] = d;
            cur.def[(2 + c / 2) * 2 + c % 2] = d;
         }
         if (!ok)
            break;
      }
      for (unsigned p = 0; p < instr->alu_sched.num_instructions && ok; p++) {
         unsigned address = instr->alu_sched.address + p;
         if (address >= num_packets) {
            ok = false;
            break;
         }
         struct pend {
            int op;
            unsigned reg, half_lo, half_hi;
            int def;
         } pending[4];
         unsigned npend = 0;
         for (unsigned sl = 0; sl < 4 && ok; sl++) {
            const struct fp_alu_instr *a = &pk[address]->slots[sl];
            if (!a->dst.write_low_sub_reg && !a->dst.write_high_sub_reg)
               continue;
            bool pinned = a->dst.index >= 64 && a->dst.index < 72;
            /* a kill: the written value is not kept in a register */
            bool kill = a->dst.index == GRATE_FP_KILL_REGISTER &&
                        a->condition == FP_CONDITION_ALWAYS &&
                        a->dst.write_low_sub_reg && a->dst.write_high_sub_reg;
            bool quad = deriv && a->dst.index == 32 &&
                        a->condition == FP_CONDITION_ALWAYS &&
                        a->dst.write_low_sub_reg && a->dst.write_high_sub_reg;
            if ((a->dst.index >= 16 && a->dst.index != 31 && !pinned &&
                 !quad && !kill) ||
                (a->condition != FP_CONDITION_ALWAYS && !pinned) ||
                (pinned &&
                 a->dst.write_low_sub_reg == a->dst.write_high_sub_reg)) {
               ok = false;
               break;
            }
            struct l2_op *op = NEWOP(L2_ALU);
            op->alu = *a;
            int oi = s->num_ops++;
            op->cls = -1;
            op->src_def[3] = -1;
            for (unsigned k = 0; k < 3; k++) {
               const struct fp_alu_src_operand *src = &a->src[k];
               op->src_def[k] = -1;
               if (src->index >= 24 && src->index <= 27) {
                  ok = false;
                  break;
               }
               if (reload_def >= 0 && src->index == 12) {
                  op->src_def[k] = reload_def;
                  continue;
               }
               if (deriv && src->index >= 32 && src->index < 64 &&
                   src->index % 8 == 0) {
                  /* a pixel of the quad published by the last r32 write */
                  if (cur.quad < 0) {
                     ok = false;
                     break;
                  }
                  op->src_def[k] = cur.quad;
                  continue;
               }
               if (src->index >= 16 && cur_slot(src->index) < 0)
                  continue;
               int d;
               if (src->datatype == FP_DATATYPE_FIXED10) {
                  d = cur_get(&cur, src->index, src->sub_reg_select_high);
               } else {
                  d = cur_fp20(&cur, src->index);
                  if (d >= 0 && s->defs[d].width != 2)
                     d = -2;
               }
               if (d < 0) {
                  ok = false;
                  break;
               }
               op->src_def[k] = d;
            }
            if (!ok)
               break;
            /* a conditional write keeps the old value when it does not
             * happen, so the old value is an operand */
            if (a->condition != FP_CONDITION_ALWAYS) {
               int old = cur_get(&cur, a->dst.index,
                                 a->dst.write_low_sub_reg ? 0 : 1);
               op->src_def[3] = old;
            }
            for (unsigned k = 0; k < 4; k++) {
               int d = op->src_def[k];
               if (d < 0)
                  continue;
               struct l2_def *def = &s->defs[d];
               if (def->num_readers >= 16) {
                  ok = false;
                  break;
               }
               def->readers[def->num_readers++] = oi;
            }
            if (!ok)
               break;
            if (a->dst.index != 31 && !kill) {
               unsigned width =
                  a->dst.write_low_sub_reg && a->dst.write_high_sub_reg ? 2
                                                                        : 1;
               int d = new_def(s, width, oi);
               if (d < 0) {
                  ok = false;
                  break;
               }
               if (pinned) {
                  s->defs[d].fixed_reg = a->dst.index;
                  s->defs[d].fixed_half = a->dst.write_low_sub_reg ? 0 : 1;
               }
               s->defs[d].quad = quad;
               op->dst_def = d;
               pending[npend].op = oi;
               pending[npend].reg = a->dst.index;
               pending[npend].half_lo = a->dst.write_low_sub_reg;
               pending[npend].half_hi = a->dst.write_high_sub_reg;
               pending[npend].def = d;
               npend++;
            }
         }
         /* the slots of a packet read before any of them writes */
         for (unsigned n = 0; n < npend && ok; n++) {
            if (s->defs[pending[n].def].quad) {
               /* the next value may only be published once every read of the
                * one it replaces is placed */
               struct l2_op *w = &s->ops[pending[n].op];
               if (cur.quad >= 0) {
                  const struct l2_def *pd = &s->defs[cur.quad];
                  w->pre[w->num_pre++] = pd->writer;
                  for (unsigned r = 0; r < pd->num_readers; r++)
                     if (pd->readers[r] != pending[n].op && w->num_pre < 24)
                        w->pre[w->num_pre++] = pd->readers[r];
                  if (w->num_pre >= 24) {
                     ok = false;
                     break;
                  }
               }
               cur.quad = pending[n].def;
               continue;
            }
            int sl = cur_slot(pending[n].reg);
            if (sl < 0) {
               ok = false;
               break;
            }
            if (s->defs[pending[n].def].fixed_reg >= 0) {
               /* a pinned register is written again: the write must come
                * after the write and every read of the value it replaces */
               int prev = cur.def[sl * 2 + (pending[n].half_lo ? 0 : 1)];
               struct l2_op *w = &s->ops[pending[n].op];
               if (prev >= 0) {
                  const struct l2_def *pd = &s->defs[prev];
                  if (pd->writer != pending[n].op)
                     w->pre[w->num_pre++] = pd->writer;
                  for (unsigned r = 0; r < pd->num_readers; r++)
                     if (pd->readers[r] != pending[n].op && w->num_pre < 24)
                        w->pre[w->num_pre++] = pd->readers[r];
                  if (w->num_pre >= 24) {
                     ok = false;
                     break;
                  }
               }
            }
            if (pending[n].half_lo)
               cur.def[sl * 2] = pending[n].def;
            if (pending[n].half_hi)
               cur.def[sl * 2 + 1] = pending[n].def;
         }
      }
      if (!ok)
         break;
      if (instr->dw.enable && !instr->dw.spill) {
         if (have_dw) {
            ok = false;
            break;
         }
         have_dw = true;
         struct l2_op *op = NEWOP(L2_DW);
         op->dw = instr->dw;
         int oi = s->num_ops++;
         unsigned regs = instr->dw.src_regs == FP_DW_REGS_R2_R3 ? 2 : 0;
         for (unsigned r = 0; r < 2 && ok; r++)
            for (unsigned h = 0; h < 2 && ok; h++) {
               int d = cur.def[(regs + r) * 2 + h];
               if (d < 0) {
                  ok = false;
                  break;
               }
               bool dup = false;
               for (unsigned n = 0; n < op->num_in; n++)
                  dup |= op->in[n] == d;
               int half = s->defs[d].width == 2 ? -1 : (int)h;
               if (!tie(s, d, oi, regs + r, half)) {
                  ok = false;
                  break;
               }
               if (!dup)
                  op->in[op->num_in++] = d;
            }
         if (!ok)
            break;
      }
   }
#undef NEWOP
   free(pk);
   free(mf);
   if (ok && !have_dw)
      ok = false;
   if (ok && !getenv("GRATE_LAYOUT_NOCSE"))
      l2_cse_interp(s);
   if (ok && !getenv("GRATE_LAYOUT_NOFOLD"))
      s->folded = l2_fold_copies(s);
   if (ok)
      s->num_sums = l2_fuse_sums(s);
   return ok;
}

/* A multiply-add that can be a term of a sum done in one packet */
static bool
l2_is_term(const struct l2 *s, const struct l2_op *op)
{
   return op->kind == L2_ALU && !op->dead && op->alu.op == FP_ALU_OP_MAD &&
          op->alu.condition == FP_CONDITION_ALWAYS &&
          !op->alu.dst.saturate && op->alu.scale == FP_SCALE_NONE &&
          !op->num_mates && op->leader < 0 && op->dst_def >= 0 &&
          !s->defs[op->dst_def].quad && s->defs[op->dst_def].fixed_reg < 0;
}

/* The addend of a plain multiply: the zero source */
static bool
l2_no_addend(const struct l2_op *op)
{
   const struct fp_alu_src_operand *c = &op->alu.src[2];
   return op->src_def[2] < 0 && c->index == 31 &&
          c->datatype == FP_DATATYPE_FIXED10 && !c->sub_reg_select_high &&
          !c->negate && !c->minus_one;
}

/* a.x * b.x + a.y * b.y + a.z * b.z is a multiply and a chain of
 * multiply-adds, each adding to the one before. The hardware adds the
 * products of one packet: with the accumulate bit on slots 1 and 2, slot 0
 * holds the sum of its own result and their products, not their addends
 * (measured on T30; NVIDIA's compiler builds its dot products this way). So
 * make a chain of up to three that starts with a multiply one packet: the
 * last one leads, the others only write the discard register. */
static unsigned
l2_fuse_sums(struct l2 *s)
{
   unsigned found = 0;
   for (int i = s->num_ops - 1; i >= 0; i--) {
      struct l2_op *lead = &s->ops[i];
      if (!l2_is_term(s, lead))
         continue;
      /* the terms below the leader, the nearest first */
      int terms[2];
      unsigned n = 0;
      const struct l2_op *last = lead;
      while (n < 2) {
         const struct fp_alu_src_operand *c = &last->alu.src[2];
         const int d = last->src_def[2];
         if (d < 0 || c->negate || c->absolute_value || c->scale_by_two ||
             c->minus_one)
            break;
         const int w = s->defs[d].writer;
         const struct l2_op *term = &s->ops[w];
         if (s->defs[d].num_readers != 1 || s->defs[d].tie_k >= 0 ||
             !l2_is_term(s, term) || term->dst_def != d)
            break;
         terms[n++] = w;
         last = term;
      }
      while (n && !l2_no_addend(&s->ops[terms[n - 1]]))
         n--;
      found += n;
      if (!n || !s->sums)
         continue;

      struct l2_op *above = lead;
      for (unsigned k = 0; k < n; k++) {
         struct l2_op *term = &s->ops[terms[k]];
         const struct fp_alu_src_operand *c = &above->alu.src[2];
         const int d = above->src_def[2];
         /* how the addend was read, before it goes */
         if (c->datatype != FP_DATATYPE_FIXED10)
            term->alu.accumulate = FP_ACCUMULATE_WHOLE;
         else if (s->defs[d].width == 1)
            term->alu.accumulate = FP_ACCUMULATE_ONE_HALF;
         else
            term->alu.accumulate = c->sub_reg_select_high
                                      ? FP_ACCUMULATE_HIGH
                                      : FP_ACCUMULATE_LOW;
         above->alu.src[2] = (struct fp_alu_src_operand){
            .index = 31,
            .datatype = FP_DATATYPE_FIXED10,
         };
         above->src_def[2] = -1;
         s->defs[d].num_readers = 0;
         s->defs[d].dead = true;
         term->dst_def = -1;
         term->alu.dst = (struct fp_alu_dst_operand){
            .index = 31,
            .write_low_sub_reg = true,
            .write_high_sub_reg = true,
         };
         term->leader = i;
         lead->mates[lead->num_mates++] = terms[k];
         above = term;
      }
   }
   return found;
}

/* The same varying component interpolated twice is the same value: later
 * readers read the first one, as NVIDIA's compiler does (one interpolation of
 * all four channels into R0-R3, then plain register reads). A variable
 * interpolated by an operation that then has nothing left to do goes away. */
static unsigned
l2_cse_interp(struct l2 *s)
{
   int first[256];
   unsigned removed = 0;

   memset(first, 0xff, sizeof(first));
   for (unsigned d = 0; d < s->num_defs; d++) {
      struct l2_def *y = &s->defs[d];
      if (y->interp_key < 0 || y->interp_key >= 256 || y->dead)
         continue;
      if (first[y->interp_key] < 0) {
         first[y->interp_key] = d;
         continue;
      }
      int xd = first[y->interp_key];
      bool used = false;
      for (unsigned i = 0; i < s->num_ops; i++) {
         struct l2_op *op = &s->ops[i];
         if (op->dead)
            continue;
         if (op->kind == L2_ALU) {
            for (unsigned k = 0; k < L2_SRCS; k++)
               if (op->src_def[k] == (int)d) {
                  op->src_def[k] = xd;
                  used = true;
               }
         } else {
            for (unsigned k = 0; k < op->num_in; k++)
               if (op->in[k] == (int)d) {
                  op->in[k] = xd;
                  used = true;
                  /* the unit now reads the first value: it sits on that
                   * value's row */
                  tie(s, xd, i, y->tie_k, y->tie_half);
               }
         }
      }
      (void)used;
      removed++;
   }
   /* an interpolation none of whose variables is the first one is not needed */
   for (unsigned i = 0; i < s->num_ops; i++) {
      struct l2_op *op = &s->ops[i];
      if (op->kind != L2_MFU || op->num_out == 0 || op->dead)
         continue;
      bool needed = false;
      for (unsigned k = 0; k < op->num_out; k++) {
         const struct l2_def *d = &s->defs[op->out[k]];
         needed |=
            first[d->interp_key >= 0 && d->interp_key < 256 ? d->interp_key
                                                            : 0] ==
            op->out[k];
      }
      /* an SFU result is not an interpolation: keep operations with none */
      bool all_interp = true;
      for (unsigned k = 0; k < op->num_out; k++)
         all_interp &= s->defs[op->out[k]].interp_key >= 0;
      if (all_interp && !needed) {
         op->dead = true;
         op->placed = true;
         removed++;
      }
   }
   return removed;
}

/* ---- folding copies ---- */

static bool
alu_is_plain_copy(const struct fp_alu_instr *a)
{
   const struct fp_alu_src_operand *s = a->src;
   return a->op == FP_ALU_OP_MAD && a->scale == FP_SCALE_NONE &&
          !a->dst.saturate && a->condition == FP_CONDITION_ALWAYS &&
          !s[0].negate && !s[0].absolute_value && !s[0].minus_one &&
          !s[0].scale_by_two && s[1].index == 31 &&
          s[1].sub_reg_select_high && !s[1].negate && !s[1].absolute_value &&
          !s[1].minus_one && !s[1].scale_by_two && s[2].index == 31 &&
          !s[2].sub_reg_select_high && !s[2].negate && !s[2].absolute_value &&
          !s[2].minus_one && !s[2].scale_by_two;
}

/* A copy whose source value has no other use is not needed: the slot that
 * computes the source writes the copy's destination instead. The conversion
 * between FP20 and an FX10 half happens in the write either way. Returns the
 * number of copies removed. */
static unsigned
l2_fold_copies(struct l2 *s)
{
   unsigned removed = 0;
   unsigned uses[L2_MAX_DEFS] = {0};

   for (unsigned i = 0; i < s->num_ops; i++) {
      const struct l2_op *op = &s->ops[i];
      unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
      for (unsigned k = 0; k < n; k++) {
         int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
         if (d >= 0)
            uses[d]++;
      }
   }
   for (unsigned c = 0; c < s->num_ops; c++) {
      struct l2_op *cp = &s->ops[c];
      if (cp->kind != L2_ALU || cp->dead || cp->dst_def < 0 ||
          !alu_is_plain_copy(&cp->alu) || cp->src_def[0] < 0 ||
          cp->src_def[1] >= 0 || cp->src_def[2] >= 0 || cp->src_def[3] >= 0)
         continue;
      struct l2_def *x = &s->defs[cp->src_def[0]];
      struct l2_def *y = &s->defs[cp->dst_def];
      /* the quad exchange has its own timing: leave those copies alone */
      if (x->quad || y->quad)
         continue;
      /* a copy of a value several copies read: compute the value again in
       * the copy's place (NVIDIA does the same for the coordinates of a fetch;
       * one operation either way, but no wait for a producer packet) */
      if (s->detach && uses[cp->src_def[0]] > 1 && x->tie_k < 0 &&
          x->fixed_reg < 0 && !x->dead && y->fixed_reg < 0 && !y->quad &&
          y->width == x->width && x->writer < (int)c) {
         struct l2_op *p = &s->ops[x->writer];
         bool can =
            p->kind == L2_ALU && !p->dead && p->dst_def == cp->src_def[0] &&
            p->alu.condition == FP_CONDITION_ALWAYS && p->src_def[3] < 0 &&
            p->num_pre == 0 &&
            (x->width == 2 ? cp->alu.src[0].datatype == FP_DATATYPE_FP20
                           : cp->alu.src[0].datatype == FP_DATATYPE_FIXED10);
         for (unsigned k = 0; k < 3 && can; k++) {
            int sd = p->src_def[k];
            if (sd >= 0 &&
                (s->defs[sd].quad || s->defs[sd].num_readers >= 16))
               can = false;
         }
         if (can) {
            const int xd = cp->src_def[0];
            cp->alu = p->alu;
            for (unsigned k = 0; k < L2_SRCS; k++) {
               cp->src_def[k] = p->src_def[k];
               if (p->src_def[k] >= 0) {
                  struct l2_def *sd = &s->defs[p->src_def[k]];
                  sd->readers[sd->num_readers++] = c;
                  uses[p->src_def[k]]++;
               }
            }
            uses[xd]--;
            if (uses[xd] == 0) {
               for (unsigned k = 0; k < L2_SRCS; k++)
                  if (p->src_def[k] >= 0) {
                     uses[p->src_def[k]]--;
                     p->src_def[k] = -1;
                  }
               x->dead = true;
               p->dead = true;
               p->placed = true;
               p->dst_def = -1;
            }
            removed++;
            continue;
         }
      }
      if (uses[cp->src_def[0]] != 1 || x->tie_k >= 0 || x->fixed_reg >= 0 ||
          y->fixed_reg >= 0 || y->width > x->width || x->dead)
         continue;
      struct l2_op *p = &s->ops[x->writer];
      if (p->kind != L2_ALU || p->dead || p->dst_def != cp->src_def[0] ||
          p->alu.condition != FP_CONDITION_ALWAYS)
         continue;
      /* the copy must read the value in its own format */
      const struct fp_alu_src_operand *src = &cp->alu.src[0];
      if (x->width == 2 ? src->datatype != FP_DATATYPE_FP20
                        : src->datatype != FP_DATATYPE_FIXED10)
         continue;
      /* the producer must come first in the program, so that no other
       * ordering (pinned registers) is disturbed */
      if (x->writer > (int)c)
         continue;
      p->dst_def = cp->dst_def;
      y->writer = x->writer;
      x->dead = true;
      cp->dead = true;
      cp->placed = true;
      cp->dst_def = -1;
      cp->src_def[0] = -1;
      removed++;
   }
   /* a copy of an interpolated value that feeds a fetch: interpolate it
    * again into the fetch's register instead (NVIDIA does) */
   for (unsigned c = 0; s->reinterp && c < s->num_ops; c++) {
      struct l2_op *cp = &s->ops[c];
      if (cp->kind != L2_ALU || cp->dead || cp->dst_def < 0 ||
          !alu_is_plain_copy(&cp->alu) || cp->src_def[0] < 0 ||
          cp->src_def[1] >= 0 || cp->src_def[2] >= 0 || cp->src_def[3] >= 0)
         continue;
      const int id = cp->src_def[0];
      struct l2_def *x = &s->defs[id];
      struct l2_def *y = &s->defs[cp->dst_def];
      if (x->interp_key < 0 || x->tie_k < 0 || x->width != 2 || x->dead ||
          y->tie_k < 0 || y->width != 2 || y->quad || y->fixed_reg >= 0 ||
          s->ops[x->writer].kind != L2_MFU || s->ops[x->writer].dead ||
          !s->ops[x->writer].mfu || cp->alu.src[0].datatype != FP_DATATYPE_FP20)
         continue;
      const struct l2_op *m = &s->ops[x->writer];
      /* register k of the interpolation reads lane k of the varying (lane k
       * and k + 2 give the same value on a duplicated row): the coordinate
       * must come from the lane it ends up in */
      const bool dup_row = (x->interp_key >> 3) < 32 &&
                           (s->dup_rows >> (x->interp_key >> 3) & 1);
      if (dup_row ? (x->tie_k & 1) != (y->tie_k & 1) : x->tie_k != y->tie_k)
         continue;
      /* a fixed pair of R2/R3 needs a duplicated row */
      if (y->tie_k > 1 && !dup_row)
         continue;
      /* an interpolation can write R2/R3 only for a varying linked into
       * columns 2/3 as well: the fetch keeps R0/R1 otherwise */
      if (y->pair_rel && !dup_row) {
         for (unsigned j = 0; j < s->num_ops; j++)
            if (s->ops[j].kind == L2_TEX &&
                cls_find(s, s->ops[j].cls) == cls_find(s, y->cls))
               s->ops[j].pair_mask &= 1;
      }
      /* the other coordinate of the same fetch shares the operation */
      int sib = -1;
      for (unsigned j = 0; j < c && sib < 0; j++) {
         struct l2_op *o = &s->ops[j];
         if (o->kind == L2_MFU && !o->dead && o->mfu >= s->synth_mfu &&
             o->mfu < s->synth_mfu + ARRAY_SIZE(s->synth_mfu) &&
             o->num_out < 4 && o->mfu->var[y->tie_k].op == FP_VAR_OP_NOP &&
             cls_find(s, s->defs[o->out[0]].cls) == cls_find(s, y->cls))
            sib = j;
      }
      if (sib < 0 && s->num_synth >= ARRAY_SIZE(s->synth_mfu))
         continue;
      const int yd = cp->dst_def;
      if (sib >= 0) {
         struct l2_op *o = &s->ops[sib];
         ((struct fp_mfu_instr *)o->mfu)->var[y->tie_k] =
            m->mfu->var[x->tie_k];
         o->out[o->num_out++] = yd;
         tie(s, yd, sib, y->tie_k, y->tie_half);
         y->writer = sib;
         cp->dead = true;
         cp->placed = true;
      } else {
         struct fp_mfu_instr *n = &s->synth_mfu[s->num_synth++];
         *n = *m->mfu;
         for (unsigned k = 0; k < 4; k++)
            n->var[k].op = FP_VAR_OP_NOP;
         n->var[y->tie_k] = m->mfu->var[x->tie_k];
         cp->kind = L2_MFU;
         cp->paired = true;
         cp->mfu = n;
         cp->num_in = 0;
         cp->out[0] = yd;
         cp->num_out = 1;
         cp->cls = c;
         tie(s, yd, c, y->tie_k, y->tie_half);
      }
      cp->src_def[0] = -1;
      cp->dst_def = -1;
      y->interp_key = -1;
      uses[id]--;
      removed++;
   }
   /* a copy whose source cannot be folded into the slot that computes it (a
    * fetch result, an interpolation): the readers of the copy read the source
    * itself, as NVIDIA's code does (the first tap of a blur is added to the
    * second one straight from the fetch registers). The source stays in its
    * register for the later reads; the scheduler already keeps a unit from
    * overwriting a register that is still to be read. */
   for (unsigned c = 0; s->prop && c < s->num_ops; c++) {
      struct l2_op *cp = &s->ops[c];
      if (cp->kind != L2_ALU || cp->dead || cp->dst_def < 0 ||
          !alu_is_plain_copy(&cp->alu) || cp->src_def[0] < 0 ||
          cp->src_def[1] >= 0 || cp->src_def[2] >= 0 || cp->src_def[3] >= 0)
         continue;
      const int xi = cp->src_def[0], yi = cp->dst_def;
      struct l2_def *x = &s->defs[xi];
      struct l2_def *y = &s->defs[yi];
      if (xi == yi || x->quad || y->quad || x->dead || y->dead ||
          x->fixed_reg >= 0 || y->fixed_reg >= 0 || y->tie_k >= 0 ||
          x->width != y->width || y->num_readers == 0 ||
          x->num_readers + y->num_readers > 16 ||
          cp->alu.src[0].datatype !=
             (x->width == 2 ? FP_DATATYPE_FP20 : FP_DATATYPE_FIXED10))
         continue;
      /* every reader is an ALU slot that reads y as an ordinary source in
       * the format of x */
      bool ok = true;
      for (unsigned r = 0; r < y->num_readers && ok; r++) {
         const struct l2_op *o = &s->ops[y->readers[r]];
         if (o->kind != L2_ALU || o->dead) {
            ok = false;
            break;
         }
         for (unsigned k = 0; k < L2_SRCS && ok; k++) {
            if (o->src_def[k] != yi)
               continue;
            if (k == 3 ||
                o->alu.src[k].datatype !=
                   (x->width == 2 ? FP_DATATYPE_FP20 : FP_DATATYPE_FIXED10))
               ok = false;
         }
      }
      if (!ok)
         continue;
      for (unsigned r = 0; r < y->num_readers; r++) {
         struct l2_op *o = &s->ops[y->readers[r]];
         for (unsigned k = 0; k < L2_SRCS; k++)
            if (o->src_def[k] == yi)
               o->src_def[k] = xi;
         x->readers[x->num_readers++] = y->readers[r];
      }
      uses[xi] += uses[yi] - 1;
      uses[yi] = 0;
      y->num_readers = 0;
      y->dead = true;
      cp->dead = true;
      cp->placed = true;
      cp->dst_def = -1;
      cp->src_def[0] = -1;
      s->num_propped++;
      removed++;
   }
   /* an interpolation nothing reads any more */
   if (s->reinterp) {
      for (unsigned i = 0; i < s->num_ops; i++) {
         struct l2_op *op = &s->ops[i];
         if (op->kind != L2_MFU || op->dead || op->num_out == 0)
            continue;
         bool used = false;
         for (unsigned k = 0; k < op->num_out; k++)
            used |= s->defs[op->out[k]].interp_key < 0 || uses[op->out[k]];
         if (!used) {
            op->dead = true;
            op->placed = true;
         }
      }
   }
   return removed;
}

/* ---- scheduling ---- */

static bool
visible(const struct l2 *s, int def, int64_t g, unsigned step,
        bool unit_reader)
{
   const struct l2_def *d = &s->defs[def];
   if (!d->written)
      return false;
   bool earlier_round = (unsigned)(d->step / s->rows) < step / s->rows;
   if (d->quad) {
      /* the value of the quad port only lives exactly two packets after the
       * write, inside one round (docs/grate-derivatives.md; NVIDIA's code
       * always reads it there, and a read across the round boundary gave
       * zeros on hardware: grate-derivative-test, linear) */
      if (unit_reader)
         return false;
      return g == d->issue + 2 && d->step / s->rows == step / s->rows;
   }
   if (unit_reader) {
      /* a unit reads at the start of its round: only earlier rounds, or
       * another unit's write on the same step (experiments d1-d4) */
      return earlier_round ||
             (s->ops[d->writer].kind != L2_ALU && d->step == (int)step);
   }
   if (s->ops[d->writer].kind != L2_ALU)
      return true;
   return earlier_round || g >= d->issue + 2;
}

/* Source k of an ALU operation can come from the packet right before it: the
 * producer sits in the previous packet of the same round and the value has
 * the format that packet's slot wrote (docs/grate-alu-latency.md). Returns
 * the slot, or -1. */
static int
fwd_slot(const struct l2 *s, const struct l2_op *op, unsigned k, int64_t g,
         unsigned step)
{
   if (op->kind != L2_ALU || k >= 3 || op->src_def[k] < 0)
      return -1;
   const struct l2_def *d = &s->defs[op->src_def[k]];
   if (getenv("GRATE_LAYOUT_NOFWD"))
      return -1;
   if (getenv("GRATE_LAYOUT_FWD_SAME_STEP") &&
       s->defs[op->src_def[k]].step != (int)step)
      return -1;
   if (!d->written || d->quad || s->ops[d->writer].kind != L2_ALU)
      return -1;
   const struct l2_op *p = &s->ops[d->writer];
   if (!p->placed || d->issue != g - 1 ||
       (unsigned)(d->step / s->rows) != step / s->rows)
      return -1;
   const struct fp_alu_src_operand *src = &op->alu.src[k];
   if (d->width == 2 ? src->datatype != FP_DATATYPE_FP20
                     : src->datatype != FP_DATATYPE_FIXED10)
      return -1;
   return p->slot;
}

static bool
ops_ready(const struct l2 *s, const struct l2_op *op, int64_t g,
          unsigned step)
{
   for (unsigned i = 0; i < op->num_pre; i++)
      if (!s->ops[op->pre[i]].placed)
         return false;
   unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
   for (unsigned k = 0; k < n; k++) {
      int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
      if (d >= 0 && !visible(s, d, g, step, op->kind != L2_ALU) &&
          fwd_slot(s, op, k, g, step) < 0)
         return false;
   }
   return true;
}

static void
place_reads(struct l2 *s, struct l2_op *op, int64_t g, int op_index)
{
   unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
   for (unsigned k = 0; k < n; k++) {
      int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
      if (d < 0)
         continue;
      struct l2_def *def = &s->defs[d];
      def->uses_left--;
      if (g >= def->last_read) {
         def->last_read = g;
         def->last_reader = op_index;
      }
   }
}

static bool
unit_row_ok(struct l2 *s, const struct l2_op *op, unsigned step)
{
   int row = s->cls_row[cls_find(s, op->cls)];
   if (getenv("GRATE_LAYOUT_ROW0") && step % s->rows)
      return false;
   return row < 0 || (unsigned)row == step % s->rows;
}

/* The register of a tied value within its row: tie_k, plus two when its class
 * (the fetch it belongs to) uses the R2/R3 pair. Class ocls is taken to use
 * pair opair, whatever cls_pair says. */
static int
def_k(struct l2 *s, const struct l2_def *d, int ocls, int opair)
{
   if (!d->pair_rel)
      return d->tie_k;
   int cls = cls_find(s, d->cls);
   int pair = cls == ocls ? opair : s->cls_pair[cls];
   return d->tie_k + (pair > 0 ? 2 : 0);
}

/* The register pairs class cls may use. */
static unsigned
class_pair_mask(struct l2 *s, int cls)
{
   unsigned mask = 0;
   for (unsigned i = 0; i < s->num_ops; i++)
      if (s->ops[i].kind == L2_TEX && !s->ops[i].dead &&
          cls_find(s, s->ops[i].cls) == cls)
         mask = mask ? mask & s->ops[i].pair_mask : s->ops[i].pair_mask;
   return mask ? mask : 1;
}

/* Would the tied values of class cls collide with a live or reserved value of
 * another class if the class used this row and register pair? */
static bool
class_row_conflict(struct l2 *s, int cls, unsigned row, int pair)
{
   for (unsigned a = 0; a < s->num_defs; a++) {
      const struct l2_def *d = &s->defs[a];
      if (d->tie_k < 0 || cls_find(s, d->cls) != cls ||
          s->ops[d->writer].dead)
         continue;
      for (unsigned b = 0; b < s->num_defs; b++) {
         const struct l2_def *e = &s->defs[b];
         if (b == a || s->ops[e->writer].dead ||
             def_k(s, e, cls, pair) != def_k(s, d, cls, pair))
            continue;
         int ecls = cls_find(s, e->cls);
         if (ecls == cls || s->cls_row[ecls] != (int)row)
            continue;
         bool halves =
            d->tie_half < 0 || e->tie_half < 0 || d->tie_half == e->tie_half;
         if (!halves)
            continue;
         /* live, or promised to its row and not written yet */
         if (!e->written || e->uses_left > 0)
            return true;
      }
   }
   return false;
}

/* A unit operation writes its row registers at the start of its round, before
 * any ALU packet of the round: the previous value of such a register must
 * have no read at or after that moment (rs is the position of the first
 * packet of the round), and no other value tied to it may be waiting. */
static bool
unit_loc_conflict(struct l2 *s, const struct l2_op *op, unsigned row,
                  int64_t rs)
{
   int cls = cls_find(s, op->cls);

   for (unsigned a = 0; a < s->num_defs; a++) {
      const struct l2_def *d = &s->defs[a];
      if (d->tie_k < 0 || cls_find(s, d->cls) != cls ||
          s->ops[d->writer].dead)
         continue;
      /* only what this unit writes */
      bool writes = false;
      for (unsigned k = 0; k < op->num_out; k++)
         writes |= op->out[k] == (int)a;
      if (!writes)
         continue;
      for (unsigned b = 0; b < s->num_defs; b++) {
         const struct l2_def *e = &s->defs[b];
         if (b == a || s->ops[e->writer].dead ||
             def_k(s, e, -1, 0) != def_k(s, d, -1, 0))
            continue;
         int ecls = cls_find(s, e->cls);
         if (ecls == cls || s->cls_row[ecls] != (int)row)
            continue;
         if (!(d->tie_half < 0 || e->tie_half < 0 ||
               d->tie_half == e->tie_half))
            continue;
         if (!e->written || e->uses_left > 0 || e->last_read >= rs)
            return true;
      }
   }
   return false;
}

/* Give class cls the row and a register pair, when some pair of its mask does
 * not collide with the values of the other classes there. */
static bool
class_assign(struct l2 *s, int cls, unsigned row, unsigned step)
{
   unsigned mask = class_pair_mask(s, cls);
   const char *po = getenv("GRATE_LAYOUT_PAIRORDER");
   const int mode = po ? atoi(po) : 0;
   for (int i = 0; i < 2; i++) {
      /* 0: R0/R1 first, 1: R2/R3 first, 2: the pair of the round parity,
       * 3: the other one */
      int pair = mode == 0 ? i
                 : mode == 1 ? 1 - i
                 : mode == 2 ? ((step / s->rows) & 1) ^ i
                             : ((step / s->rows + 1) & 1) ^ i;
      if (!(mask >> pair & 1) || class_row_conflict(s, cls, row, pair))
         continue;
      s->cls_row[cls] = row;
      s->cls_pair[cls] = pair;
      return true;
   }
   return false;
}

/* Place a unit operation (MFU or fetch) on step. */
static bool
place_unit(struct l2 *s, struct l2_op *op, unsigned step, int64_t gfirst)
{
   if (!unit_row_ok(s, op, step) || !ops_ready(s, op, gfirst, step))
      return false;
   int cls = cls_find(s, op->cls);
   if (s->cls_row[cls] < 0) {
      if (!class_assign(s, cls, step % s->rows, step))
         return false;
   }
   if (unit_loc_conflict(s, op, step % s->rows, gfirst))
      return false;
   place_reads(s, op, gfirst, op->orig);
   for (unsigned k = 0; k < op->num_out; k++) {
      struct l2_def *d = &s->defs[op->out[k]];
      d->written = true;
      d->step = step;
      d->issue = gfirst;
      d->land = gfirst;
      d->last_read = gfirst;
   }
   op->placed = true;
   op->step = step;
   return true;
}

static void
l2_limit_constants(struct l2 *s, const struct grate_fp_shader *fp)
{
   s->deriv = fp->uses_derivatives;
   if (fp->info.num_constants > GRATE_FP_MAX_CONSTANTS)
      s->round_constants = GRATE_FP_MAX_CONSTANTS - (s->deriv ? 4 : 0);
}

/* The constants the round of step would read with op added; false when the
 * bank cannot hold them */
static bool
round_takes_constants(const struct l2 *s, const struct l2_op *op,
                      unsigned step, uint32_t *bits)
{
   unsigned count = 0;

   memcpy(bits, s->round_bits[step / s->rows],
          sizeof(s->round_bits[0]));
   for (unsigned i = 0; i < L2_SRCS; i++) {
      int id = grate_fp_constant_id(op->alu.src[i].index);
      /* with derivatives the reads of r32, r40, ... are the quad exchange */
      if (id >= 0 && !(s->deriv && id % 8 == 0))
         bits[id / 32] |= 1u << (id % 32);
   }
   for (unsigned i = 0; i < GRATE_FP_LOGICAL_WORDS; i++)
      count += util_bitcount(bits[i]);
   return count <= s->round_constants;
}

static bool
place_alu(struct l2 *s, struct l2_op *op, unsigned step, int64_t g,
          unsigned packet, unsigned slot)
{
   uint32_t bits[GRATE_FP_LOGICAL_WORDS];

   if (!ops_ready(s, op, g, step))
      return false;
   if (s->round_constants && !round_takes_constants(s, op, step, bits))
      return false;
   /* the reads of a quad write need the packet two after it in the same round */
   if (op->dst_def >= 0 && s->defs[op->dst_def].quad &&
       step % s->rows == s->rows - 1)
      return false;
   if (op->dst_def >= 0 && s->defs[op->dst_def].tie_k >= 0) {
      int cls = cls_find(s, s->defs[op->dst_def].cls);
      if (s->cls_row[cls] < 0) {
         /* an interpolation of the class chooses the row, it goes first */
         /* the unit that uses it goes on the next step or one after it */
         bool found = false;
         for (unsigned j = 0; j < s->rows && !found; j++)
            if ((!getenv("GRATE_LAYOUT_ROW0") ||
                 (step + 1 + j) % s->rows == 0) &&
                class_assign(s, cls, (step + 1 + j) % s->rows,
                             step + 1 + j))
               found = true;
         if (!found)
            return false;
      }
   }
   for (unsigned k = 0; k < 3; k++) {
      op->fwd[k] = -1;
      if (op->src_def[k] >= 0 && !visible(s, op->src_def[k], g, step, false))
         op->fwd[k] = fwd_slot(s, op, k, g, step);
   }
   place_reads(s, op, g, op->orig);
   if (op->dst_def >= 0) {
      struct l2_def *d = &s->defs[op->dst_def];
      d->written = true;
      d->step = step;
      d->issue = g;
      d->land = g + 2;
      d->last_read = g + 2;
   }
   if (s->round_constants)
      memcpy(s->round_bits[step / s->rows], bits, sizeof(bits));
   op->placed = true;
   op->step = step;
   op->packet = packet;
   op->slot = slot;
   return true;
}

/* An operation that reads the quad port has to go at the one packet where the
 * value lives: it comes before the others */
static int
op_priority(const struct l2 *s, const struct l2_op *op, int64_t g,
            unsigned step)
{
   int bonus = 0;
   if (op->kind == L2_ALU)
      for (unsigned k = 0; k < 3; k++)
         if (op->src_def[k] >= 0 && s->defs[op->src_def[k]].quad &&
             visible(s, op->src_def[k], g, step, false))
            bonus = 1000;
   return op->height + bonus;
}

/* The first operation of a sum in program order, else the operation itself:
 * the scheduling window counts from it */
static unsigned
first_term(const struct l2 *s, unsigned i)
{
   unsigned first = i;
   for (unsigned m = 0; m < s->ops[i].num_mates; m++)
      first = MIN2(first, (unsigned)s->ops[i].mates[m]);
   return first;
}

/* A sum needs the first free slot, and all its terms ready */
static bool
terms_ready(const struct l2 *s, const struct l2_op *op, int64_t g,
            unsigned step, unsigned np)
{
   if (!ops_ready(s, op, g, step))
      return false;
   if (op->num_mates && np)
      return false;
   for (unsigned m = 0; m < op->num_mates; m++)
      if (!ops_ready(s, &s->ops[op->mates[m]], g, step))
         return false;
   return true;
}

static bool
reads_quad(const struct l2 *s, const struct l2_op *op)
{
   if (op->kind != L2_ALU)
      return false;
   for (unsigned k = 0; k < 3; k++)
      if (op->src_def[k] >= 0 && s->defs[op->src_def[k]].quad)
         return true;
   return false;
}

static bool
writes_quad(const struct l2 *s, const struct l2_op *op)
{
   return op->kind == L2_ALU && op->dst_def >= 0 &&
          s->defs[op->dst_def].quad;
}

/* NVIDIA never writes the quad port in a packet that reads it (a write in the
 * packet of a read gave zeros on hardware: grate-derivative-test, uniforms) */
static bool
quad_packet_conflict(const struct l2 *s, const struct l2_op *op,
                     const int *picked, unsigned np)
{
   for (unsigned i = 0; i < np; i++) {
      const struct l2_op *o = &s->ops[picked[i]];
      if ((writes_quad(s, op) && reads_quad(s, o)) ||
          (reads_quad(s, op) && writes_quad(s, o)))
         return true;
   }
   return false;
}

static void
compute_heights(struct l2 *s)
{
   for (int i = s->num_ops - 1; i >= 0; i--) {
      struct l2_op *op = &s->ops[i];
      int h = 1;
      for (unsigned j = i + 1; j < s->num_ops; j++) {
         const struct l2_op *c = &s->ops[j];
         unsigned n = c->kind == L2_ALU ? L2_SRCS : c->num_in;
         for (unsigned k = 0; k < n; k++) {
            int d = c->kind == L2_ALU ? c->src_def[k] : c->in[k];
            if (d >= 0 && s->defs[d].writer == i)
               h = MAX2(h, c->height + 1);
         }
      }
      op->height = h;
   }
}

static unsigned
first_waiting(const struct l2 *s)
{
   for (unsigned i = 0; i < s->num_ops; i++)
      if (!s->ops[i].placed && s->ops[i].kind != L2_DW)
         return i;
   return s->num_ops;
}

static bool
l2_reinterp_changes(const struct l2 *s)
{
   if (s->num_synth)
      return true;
   for (unsigned i = 0; i < s->num_ops; i++)
      if (s->ops[i].kind == L2_TEX &&
          (s->ops[i].tex_hi || s->ops[i].pair_mask == 3))
         return true;
   return false;
}

/* A fetch could go on step if its inputs are visible, or are written by an
 * interpolation made for it that can go on the same step: that one is
 * returned in *mfu (-1 when none is needed). */
static bool
tex_ready_with_mfu(struct l2 *s, const struct l2_op *op, int64_t g,
                   unsigned step, int *mfu)
{
   *mfu = -1;
   for (unsigned i = 0; i < op->num_pre; i++)
      if (!s->ops[op->pre[i]].placed)
         return false;
   for (unsigned k = 0; k < op->num_in; k++) {
      int d = op->in[k];
      if (d < 0 || visible(s, d, g, step, true))
         continue;
      int w = s->defs[d].writer;
      const struct l2_op *wo = &s->ops[w];
      if (wo->kind != L2_MFU || wo->placed || !wo->paired ||
          (*mfu >= 0 && *mfu != w) || !unit_row_ok(s, wo, step) ||
          !ops_ready(s, wo, g, step))
         return false;
      *mfu = w;
   }
   return true;
}

static bool
l2_schedule(struct l2 *s)
{
   /* DW tie: the output is read from the row of the step that holds the
    * output write; GRATE_LAYOUT_DWROW0 pins it to row 0 */
   for (unsigned i = 0; i < s->num_ops; i++)
      if (s->ops[i].kind == L2_DW && getenv("GRATE_LAYOUT_DWROW0"))
         s->cls_row[cls_find(s, s->ops[i].cls)] = 0;
   for (unsigned d = 0; d < s->num_defs; d++) {
      s->defs[d].uses_left = 0;
      s->defs[d].written = false;
      s->defs[d].reg = s->defs[d].half = -1;
   }
   for (unsigned i = 0; i < s->num_ops; i++) {
      struct l2_op *op = &s->ops[i];
      op->placed = op->dead;
      op->fwd[0] = op->fwd[1] = op->fwd[2] = -1;
      unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
      for (unsigned k = 0; k < n; k++) {
         int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
         if (d >= 0)
            s->defs[d].uses_left++;
      }
   }
   compute_heights(s);
   memset(s->round_bits, 0, sizeof(s->round_bits));
   if (getenv("GRATE_LAYOUT_DIAG"))
      fprintf(
         stderr,
         "DIAG schedule rows %u window %u detach %d reinterp %d nodup %d "
         "prop %d dyn %d ops %u\n",
         s->rows, s->window, s->detach, s->reinterp, s->nodup, s->prop,
         s->dyn_pair, s->num_ops);
   s->total_packets = 0;
   s->steps = 0;
   memset(s->step_packets, 0, sizeof(s->step_packets));
   for (unsigned i = 0; i < L2_MAX_STEPS; i++)
      s->step_mfu[i] = s->step_tex[i] = -1;
   memset(s->packet_op, 0xff, sizeof(s->packet_op));

   unsigned remaining = 0;
   for (unsigned i = 0; i < s->num_ops; i++)
      remaining += s->ops[i].kind != L2_DW && !s->ops[i].dead;
   unsigned idle = 0;
   unsigned last_busy_step = 0;

   for (unsigned t = 0; remaining && t < L2_MAX_STEPS - s->rows; t++) {
      int64_t gfirst = s->total_packets;
      s->step_first[t] = gfirst;
      bool progress = false;

      /* Unit operations first, the best of each kind. All units of a round
       * act at its start, before every ALU packet of the round, so the
       * units of all the steps of a round are chosen when the round starts:
       * the ALU packets of its first steps can already read their results
       * (docs/grate-alu-latency.md, experiments ix_*). */
      const bool early = !getenv("GRATE_LAYOUT_UNITS_LATE");
      /* the units of the later steps of a round were chosen at its start */
      const bool chosen = early && t % s->rows != 0;
      const unsigned last_unit_step = early ? t + s->rows - 1 : t;
      for (unsigned tt = t; !chosen && tt <= last_unit_step; tt++) {
         /* the fetch of the step first, with the interpolation made for it */
         if (s->reinterp && tt - t < s->rows) {
            int bt = -1, bm = -1;
            for (unsigned i = 0; i < s->num_ops; i++) {
               struct l2_op *op = &s->ops[i];
               int m;
               if (op->placed || op->kind != L2_TEX ||
                   i >= first_waiting(s) + s->window ||
                   !unit_row_ok(s, op, tt) ||
                   !tex_ready_with_mfu(s, op, gfirst, tt, &m))
                  continue;
               if (bt < 0 || op->height > s->ops[bt].height) {
                  bt = i;
                  bm = m;
               }
            }
            if (bt >= 0 && bm >= 0 &&
                place_unit(s, &s->ops[bm], tt,
                           s->step_first[t - t % s->rows])) {
               s->step_mfu[tt] = bm;
               remaining--;
               progress = true;
            }
         }
         for (int kind = L2_MFU; kind <= L2_TEX; kind++) {
            int best = -1;
            if (kind == L2_MFU && s->step_mfu[tt] >= 0)
               continue;
            for (unsigned i = 0; i < s->num_ops; i++) {
               struct l2_op *op = &s->ops[i];
               if (op->placed || (int)op->kind != kind || op->paired)
                  continue;
               if (i >= first_waiting(s) + s->window)
                  continue;
               if (!unit_row_ok(s, op, tt) || !ops_ready(s, op, gfirst, tt))
                  continue;
               if (best < 0 || op->height > s->ops[best].height)
                  best = i;
            }
            if (best >= 0 && place_unit(s, &s->ops[best], tt,
                                        s->step_first[t - t % s->rows])) {
               if (kind == L2_MFU)
                  s->step_mfu[tt] = best;
               else
                  s->step_tex[tt] = best;
               remaining--;
               progress = true;
            }
         }
      }

      /* ALU packets */
      for (unsigned p = 0; p < 3; p++) {
         int64_t g = s->total_packets;
         int picked[4];
         unsigned np = 0;
         while (np < 4) {
            int best = -1;
            for (unsigned i = 0; i < s->num_ops; i++) {
               struct l2_op *op = &s->ops[i];
               if (op->placed || op->kind != L2_ALU || op->leader >= 0)
                  continue;
               if (first_term(s, i) >= first_waiting(s) + s->window &&
                   !reads_quad(s, op))
                  continue;
               if (!terms_ready(s, op, g, t, np))
                  continue;
               if (best < 0 || op_priority(s, op, g, t) >
                                  op_priority(s, &s->ops[best], g, t))
                  best = i;
            }
            /* try the best candidates in order until one is placed */
            bool placed = false;
            while (best >= 0) {
               if (!quad_packet_conflict(s, &s->ops[best], picked, np) &&
                   place_alu(s, &s->ops[best], t, g, p, np)) {
                  picked[np++] = best;
                  for (unsigned m = 0; m < s->ops[best].num_mates; m++) {
                     const int mate = s->ops[best].mates[m];
                     if (!place_alu(s, &s->ops[mate], t, g, p, np))
                        return false;
                     picked[np++] = mate;
                  }
                  placed = true;
                  break;
               }
               /* no free location for it now: look at the next candidate */
               int next = -1;
               for (unsigned i = 0; i < s->num_ops; i++) {
                  struct l2_op *op = &s->ops[i];
                  if (op->placed || op->kind != L2_ALU || (int)i == best ||
                      op->leader >= 0)
                     continue;
                  if (first_term(s, i) >= first_waiting(s) + s->window &&
                      !reads_quad(s, op))
                     continue;
                  if (!terms_ready(s, op, g, t, np))
                     continue;
                  int pi = op_priority(s, op, g, t),
                      pb = op_priority(s, &s->ops[best], g, t);
                  if (pb < pi || (pb == pi && (int)i < best))
                     continue;
                  if (next < 0 || pi > op_priority(s, &s->ops[next], g, t))
                     next = i;
               }
               best = next;
            }
            if (!placed)
               break;
         }
         if (np) {
            for (unsigned k = 0; k < np; k++) {
               s->packet_op[t][p][k] = picked[k];
               s->ops[picked[k]].slot = k;
               remaining--;
            }
            s->step_packets[t]++;
            s->total_packets++;
            progress = true;
            continue;
         }
         /* nothing could go: a bubble if an operation only waits for the
          * latency of an earlier packet of this round */
         bool waiting = false;
         /* a read of the quad port that is due in the packet after this one
          * needs an empty packet here, even at the start of a step or the end
          * of a round (the write may have been the last packet of a step) */
         for (unsigned i = 0; i < s->num_ops && !waiting; i++) {
            struct l2_op *op = &s->ops[i];
            if (op->placed || !reads_quad(s, op))
               continue;
            if (ops_ready(s, op, g + 1, p < 2 ? t : t + 1) &&
                !ops_ready(s, op, g, t))
               waiting = true;
         }
         if (waiting) {
            s->step_packets[t]++;
            s->total_packets++;
            continue;
         }
         if (p < 2 && (t + 1) % s->rows != 0 && s->step_packets[t] > 0)
            for (unsigned i = 0; i < s->num_ops && !waiting; i++) {
               struct l2_op *op = &s->ops[i];
               if (op->placed || op->kind == L2_DW)
                  continue;
               if (ops_ready(s, op, g + 1, t) && !ops_ready(s, op, g, t))
                  waiting = true;
            }
         if (waiting) {
            s->step_packets[t]++;
            s->total_packets++;
            continue;
         }
         break;
      }

      if (getenv("GRATE_LAYOUT_DIAG")) {
         /* why the waiting ALU operations are not placed on this step */
         unsigned cnt[8] = {0};
         static const char *names[8] = {
            "ready-but-refused", "producer-ALU-unplaced",
            "producer-unit-unplaced", "unit-result-same-round",
            "ALU-latency", "outside-window", "pre-unplaced", "other"};
         const int64_t g = s->total_packets;
         const unsigned first = first_waiting(s);
         for (unsigned i = 0; i < s->num_ops; i++) {
            const struct l2_op *op = &s->ops[i];
            if (op->placed || op->kind != L2_ALU)
               continue;
            int r = 0;
            bool pre = false;
            for (unsigned k = 0; k < op->num_pre; k++)
               pre |= !s->ops[op->pre[k]].placed;
            if (pre)
               r = 6;
            for (unsigned k = 0; k < 3 && !r; k++) {
               int d = op->src_def[k];
               if (d < 0)
                  continue;
               const struct l2_def *def = &s->defs[d];
               if (!def->written)
                  r = s->ops[def->writer].kind == L2_ALU ? 1 : 2;
               else if (!visible(s, d, g, t, false))
                  r = s->ops[def->writer].kind == L2_ALU
                         ? 4
                         : (def->step / (int)s->rows == (int)(t / s->rows)
                               ? 3
                               : 7);
            }
            if (!r && i >= first + s->window)
               r = 5;
            cnt[r]++;
         }
         fprintf(stderr, "DIAG step %2u: packets %u mfu %d tex %d |", t,
                 s->step_packets[t], s->step_mfu[t] >= 0, s->step_tex[t] >= 0);
         for (unsigned r = 0; r < 8; r++)
            if (cnt[r])
               fprintf(stderr, " %s %u,", names[r], cnt[r]);
         fprintf(stderr, "\n");
      }

      /* a unit operation that waits for the packet before the next step */
      if (s->step_packets[t] && s->step_packets[t] < 3 &&
          (t + 1) % s->rows != 0) {
         bool waiting = false;
         for (unsigned i = 0; i < s->num_ops && !waiting; i++) {
            struct l2_op *op = &s->ops[i];
            if (op->placed || (op->kind != L2_MFU && op->kind != L2_TEX))
               continue;
            if (unit_row_ok(s, op, t + 1) &&
                !ops_ready(s, op, s->total_packets, t + 1) &&
                ops_ready(s, op, s->total_packets + 1, t + 1))
               waiting = true;
         }
         if (waiting) {
            s->step_packets[t]++;
            s->total_packets++;
         }
      }

      s->steps = t + 1;
      if (progress) {
         idle = 0;
         last_busy_step = t;
      } else if (++idle > 2 * s->rows + 4) {
         if (s->verbose) {
            fprintf(stderr,
                    "GRATE LAYOUT2: rows %u stuck at step %u, %u ops left:\n",
                    s->rows, t, remaining);
            for (unsigned i = 0; i < s->num_ops; i++) {
               const struct l2_op *op = &s->ops[i];
               if (op->placed || op->kind == L2_DW)
                  continue;
               unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
               fprintf(stderr, "   op %u kind %d cls_row %d:", i, op->kind,
                       s->cls_row[cls_find(s, op->cls)]);
               for (unsigned k = 0; k < n; k++) {
                  int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
                  if (d >= 0)
                     fprintf(stderr, " in def%d(%s)", d,
                             s->defs[d].written ? "written" : "NOT written");
               }
               if (op->kind == L2_ALU && op->dst_def >= 0) {
                  const struct l2_def *d = &s->defs[op->dst_def];
                  fprintf(stderr, " out def%d tie k%d h%d w%u", op->dst_def,
                          d->tie_k, d->tie_half, d->width);
               }
               fprintf(stderr, "\n");
            }
         }
         return false;
      }
      (void)last_busy_step;
   }
   if (remaining)
      return false;

   if (getenv("GRATE_LAYOUT_DIAG"))
      /* every fetch: its row and step, and where what computes its
       * coordinates went (op, kind, step, packet) */
      for (unsigned i = 0; i < s->num_ops; i++) {
         const struct l2_op *op = &s->ops[i];
         if (op->kind != L2_TEX || op->dead)
            continue;
         fprintf(stderr, "DIAG fetch op%u row %d step %d <-", i,
                 s->cls_row[cls_find(s, op->cls)], op->step);
         for (unsigned k = 0; k < op->num_in; k++) {
            const int w = s->defs[op->in[k]].writer;
            fprintf(stderr, " [op%d kind %d step %d pk %d]", w,
                    s->ops[w].kind, s->ops[w].step, s->ops[w].packet);
         }
         fprintf(stderr, "\n");
      }

   /* the output write: every other operation is placed; it goes in the round
    * of the last step that does something, on the step whose row holds the
    * output (it fires at the end of the round and reads that row) */
   unsigned last = 0;
   for (unsigned t = 0; t < s->steps; t++)
      if (s->step_packets[t] || s->step_mfu[t] >= 0 || s->step_tex[t] >= 0)
         last = t;
   unsigned dw_step = last - last % s->rows;
   for (unsigned i = 0; i < s->num_ops; i++) {
      struct l2_op *op = &s->ops[i];
      if (op->kind != L2_DW)
         continue;
      for (unsigned k = 0; k < op->num_in; k++)
         if (!s->defs[op->in[k]].written)
            return false;
      /* the output write reads the registers of the row of its step */
      const int row = s->cls_row[cls_find(s, op->cls)];
      op->step = dw_step + (row > 0 ? row : 0);
      op->placed = true;
   }
   s->steps = dw_step + s->rows;
   if (s->steps > L2_MAX_STEPS)
      return false;
   /* every round starts with an ALU packet */
   for (unsigned t = 0; t < s->steps; t += s->rows)
      if (!s->step_packets[t]) {
         s->step_packets[t] = 1;
         s->total_packets++;
      }
   /* recompute the first packet positions */
   int64_t g = 0;
   for (unsigned t = 0; t < s->steps; t++) {
      s->step_first[t] = g;
      g += s->step_packets[t];
   }
   return true;
}

/* ---- register allocation on the finished schedule ---- */

struct l2_occ {
   int64_t land, end;
   int def;
};

static bool
occ_fits(const struct l2 *s, const struct l2_occ *occ, unsigned n, int def,
         int64_t land, int64_t end)
{
   const struct l2_def *nd = &s->defs[def];
   for (unsigned i = 0; i < n; i++) {
      if (land > occ[i].end || end < occ[i].land)
         continue;
      /* an SFU reads and writes the same register at the same moment */
      const struct l2_def *od = &s->defs[occ[i].def];
      if (land == occ[i].end && od->last_reader == nd->writer &&
          s->ops[nd->writer].kind != L2_ALU && end >= land)
         continue;
      return false;
   }
   return true;
}

static bool
l2_allocate(struct l2 *s)
{
   static struct l2_occ occ[48][128];
   unsigned nocc[48] = {0};
   unsigned regs = s->rows * 4;

   /* a value that is only read through forwards needs no register */
   {
      unsigned uses[L2_MAX_DEFS] = {0}, fwds[L2_MAX_DEFS] = {0};
      for (unsigned i = 0; i < s->num_ops; i++) {
         const struct l2_op *op = &s->ops[i];
         unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
         for (unsigned k = 0; k < n; k++) {
            int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
            if (d < 0)
               continue;
            uses[d]++;
            if (op->kind == L2_ALU && k < 3 && op->fwd[k] >= 0)
               fwds[d]++;
         }
      }
      for (unsigned d = 0; d < s->num_defs; d++) {
         struct l2_def *def = &s->defs[d];
         def->reg_free =
            !def->dead && !def->quad && def->width == 2 && def->tie_k < 0 &&
            def->fixed_reg < 0 && uses[d] > 0 && uses[d] == fwds[d] &&
            s->ops[def->writer].kind == L2_ALU &&
            s->ops[def->writer].alu.condition == FP_CONDITION_ALWAYS;
      }
   }

   /* final positions of everything */
   int64_t total = 0;
   for (unsigned t = 0; t < s->steps; t++)
      total += s->step_packets[t];
   for (unsigned d = 0; d < s->num_defs; d++) {
      struct l2_def *def = &s->defs[d];
      const struct l2_op *w = &s->ops[def->writer];
      /* a unit acts at the start of its round */
      def->issue = w->kind == L2_ALU
                      ? s->step_first[w->step] + w->packet
                      : s->step_first[w->step - w->step % s->rows];
      /* a round boundary completes the pending writes of the round before it
       * (experiment dxa), so a result lands at the end of its round at the
       * latest */
      int64_t round_end =
         (unsigned)((w->step / s->rows + 1) * s->rows) < s->steps
            ? s->step_first[(w->step / s->rows + 1) * s->rows]
            : total;
      def->land =
         w->kind == L2_ALU ? MIN2(def->issue + 2, round_end) : def->issue;
      /* a round boundary lets a later round see it before it lands */
      def->start = w->kind == L2_ALU ? def->issue + 1 : def->issue;
      def->last_read = def->land;
      def->last_reader = -1;
   }
   for (unsigned i = 0; i < s->num_ops; i++) {
      const struct l2_op *op = &s->ops[i];
      int64_t g = op->kind == L2_ALU
                     ? s->step_first[op->step] + op->packet
                     : s->step_first[op->step - op->step % s->rows];
      unsigned n = op->kind == L2_ALU ? L2_SRCS : op->num_in;
      for (unsigned k = 0; k < n; k++) {
         int d = op->kind == L2_ALU ? op->src_def[k] : op->in[k];
         if (d < 0)
            continue;
         struct l2_def *def = &s->defs[d];
         int64_t at = op->kind == L2_DW ? total + 2 : g;
         if (at >= def->last_read) {
            def->last_read = at;
            def->last_reader = i;
         }
      }
   }

   if (s->verbose) {
      /* half-registers live at each packet, to compare with NVIDIA's code */
      unsigned maxlive = 0, at = 0;
      for (int64_t g = 0; g < total; g++) {
         unsigned live = 0;
         for (unsigned d = 0; d < s->num_defs; d++) {
            const struct l2_def *def = &s->defs[d];
            if (def->dead || def->quad || def->reg_free || !def->written ||
                s->ops[def->writer].dead)
               continue;
            if (def->start <= g && g <= def->last_read)
               live += def->width;
         }
         if (live > maxlive) {
            maxlive = live;
            at = g;
         }
      }
      fprintf(stderr,
              "GRATE LAYOUT2: rows %u: %lld packets, at most %u.%u registers "
              "live (packet %u)\n",
              s->rows, (long long)total, maxlive / 2, (maxlive % 2) * 5, at);
      if (getenv("GRATE_LAYOUT_LIVE")) {
         /* what is live at the peak: class counts and every value */
         unsigned cat[6] = {0};
         static const char *cn[6] = {"fetch coordinate (ALU, tied)",
                                     "fetch result", "interpolation",
                                     "base/other tied", "untied ALU value",
                                     "other"};
         for (unsigned d = 0; d < s->num_defs; d++) {
            const struct l2_def *def = &s->defs[d];
            if (def->dead || def->quad || def->reg_free || !def->written ||
                s->ops[def->writer].dead)
               continue;
            if (!(def->start <= at && at <= def->last_read))
               continue;
            const struct l2_op *w = &s->ops[def->writer];
            int c = w->kind == L2_TEX ? 1
                    : w->kind == L2_MFU ? (w->paired ? 0 : 2)
                    : def->tie_k >= 0 ? (def->pair_rel ? 0 : 3)
                    : w->kind == L2_ALU ? 4 : 5;
            cat[c] += def->width;
            fprintf(stderr,
                    "   live def%-4u w%u %-28s writer op%-3d [%lld..%lld] "
                    "tie %d%s\n",
                    d, def->width, cn[c], def->writer, (long long)def->start,
                    (long long)def->last_read, def->tie_k,
                    def->pair_rel ? " rel" : "");
         }
         for (unsigned c = 0; c < 6; c++)
            if (cat[c])
               fprintf(stderr, "   => %-28s %u.%u registers\n", cn[c],
                       cat[c] / 2, (cat[c] % 2) * 5);
      }
   }

   /* tied and pinned values first, they have no choice */
   for (unsigned d = 0; d < s->num_defs; d++) {
      struct l2_def *def = &s->defs[d];
      if ((def->tie_k < 0 && def->fixed_reg < 0) || s->ops[def->writer].dead)
         continue;
      unsigned reg, half;
      if (def->fixed_reg >= 0) {
         reg = def->fixed_reg;
         half = def->fixed_half;
         if (!def->written)
            return false;
      } else {
         int row = s->cls_row[cls_find(s, def->cls)];
         if (row < 0 || !def->written) {
            if (s->verbose)
               fprintf(stderr,
                       "GRATE LAYOUT2: tied value def%d (writer op %d kind "
                       "%d) has row %d written %d\n",
                       d, def->writer, s->ops[def->writer].kind, row,
                       def->written);
            return false;
         }
         reg = row * 4 + def_k(s, def, -1, 0);
         half = def->tie_half < 0 ? 0 : def->tie_half;
      }
      for (unsigned h = 0; h < 2; h++) {
         if (def->width == 1 && h != half)
            continue;
         unsigned loc = reg < 16 ? reg * 2 + h : 32 + (reg - 64) * 2 + h;
         if (!occ_fits(s, occ[loc], nocc[loc], d, def->start,
                       def->last_read)) {
            if (s->verbose) {
               fprintf(
                  stderr,
                  "GRATE LAYOUT2: tied value def%d (writer op %d kind %d, "
                  "interp key %d, [%lld..%lld]) cannot have r%u; there:",
                  d, def->writer, s->ops[def->writer].kind, def->interp_key,
                  (long long)def->start, (long long)def->last_read, reg);
               for (unsigned i = 0; i < nocc[loc]; i++)
                  fprintf(stderr,
                          " def%d(writer op %d kind %d key %d [%lld..%lld])",
                          occ[loc][i].def, s->defs[occ[loc][i].def].writer,
                          s->ops[s->defs[occ[loc][i].def].writer].kind,
                          s->defs[occ[loc][i].def].interp_key,
                          (long long)occ[loc][i].land,
                          (long long)occ[loc][i].end);
               fprintf(stderr, "\n");
            }
            return false;
         }
         occ[loc][nocc[loc]++] =
            (struct l2_occ){def->start, def->last_read, (int)d};
      }
      def->reg = reg;
      def->half = def->width == 2 ? 0 : half;
   }
   /* the others, in the order they are written */
   bool done[L2_MAX_DEFS] = {false};
   for (unsigned n = 0; n < s->num_defs; n++) {
      int pick = -1;
      for (unsigned d = 0; d < s->num_defs; d++) {
         if (done[d] || s->defs[d].tie_k >= 0 || s->defs[d].fixed_reg >= 0 ||
             s->defs[d].reg_free || s->defs[d].dead || s->defs[d].quad)
            continue;
         if (pick < 0 || s->defs[d].land < s->defs[pick].land)
            pick = d;
      }
      if (pick < 0)
         break;
      done[pick] = true;
      struct l2_def *def = &s->defs[pick];
      bool placed = false;
      /* the register that was free the longest */
      int best_loc = -1;
      int64_t best_gap = -1;
      for (unsigned r = 0; r < regs && !placed; r++) {
         for (unsigned h = 0; h < (def->width == 2 ? 1u : 2u); h++) {
            bool fits = true;
            int64_t last_end = -1;
            for (unsigned hh = 0; hh < 2; hh++) {
               if (def->width == 1 && hh != h)
                  continue;
               unsigned loc = r * 2 + hh;
               if (!occ_fits(s, occ[loc], nocc[loc], pick, def->start,
                             def->last_read)) {
                  fits = false;
                  break;
               }
               for (unsigned i = 0; i < nocc[loc]; i++)
                  if (occ[loc][i].end < def->start)
                     last_end = MAX2(last_end, occ[loc][i].end);
            }
            if (!fits)
               continue;
            int64_t gap = def->start - last_end;
            if (best_loc < 0 || gap < best_gap) { /* best fit */
               best_loc = r * 2 + h;
               best_gap = gap;
            }
         }
      }
      if (best_loc < 0) {
         if (s->verbose)
            fprintf(
               stderr,
               "GRATE LAYOUT2: no register for def%d (%lld..%lld) with %u\n",
               pick, (long long)def->start, (long long)def->last_read, regs);
         if (s->verbose && getenv("GRATE_LAYOUT_LIVE")) {
            /* who holds each register while the value needs one */
            for (unsigned r = 0; r < 16; r++) {
               fprintf(stderr, "   r%-2u:", r);
               for (unsigned h = 0; h < 2; h++)
                  for (unsigned i = 0; i < nocc[r * 2 + h]; i++) {
                     const struct l2_occ *o = &occ[r * 2 + h][i];
                     if (o->land > def->last_read || o->end < def->start)
                        continue;
                     const struct l2_def *od = &s->defs[o->def];
                     const struct l2_op *w = &s->ops[od->writer];
                     fprintf(stderr, " %c%d%c[%lld..%lld]",
                             w->kind == L2_TEX   ? 'R'
                             : w->kind == L2_MFU ? 'I'
                             : od->tie_k >= 0    ? 'T'
                                                 : 'U',
                             o->def, h ? 'h' : 'l', (long long)o->land,
                             (long long)o->end);
                  }
               fprintf(stderr, "\n");
            }
         }
         return false;
      }
      def->reg = best_loc / 2;
      def->half = def->width == 2 ? 0 : best_loc % 2;
      for (unsigned hh = 0; hh < 2; hh++) {
         if (def->width == 1 && hh != (unsigned)def->half)
            continue;
         unsigned loc = def->reg * 2 + hh;
         if (nocc[loc] >= 128)
            return false;
         occ[loc][nocc[loc]++] =
            (struct l2_occ){def->start, def->last_read, pick};
      }
   }
   return true;
}

/* ---- rebuilding the program ---- */

static void
rewrite_src(const struct l2 *s, struct fp_alu_src_operand *src, int def)
{
   if (def < 0)
      return;
   const struct l2_def *d = &s->defs[def];
   if (d->quad) /* r32/r40/r48/r56 stay as the emitter wrote them */
      return;
   src->index = d->reg;
   if (d->width == 1) {
      src->datatype = FP_DATATYPE_FIXED10;
      src->sub_reg_select_high = d->half;
   }
}

static bool
l2_rebuild(struct l2 *s, struct grate_fp_shader *fp,
           struct list_head *old_steps, struct list_head *old_alus,
           struct list_head *old_mfus)
{
   list_inithead(&fp->fp_instructions);
   list_inithead(&fp->alu_instructions);
   list_inithead(&fp->mfu_instructions);
   unsigned address = 0;
   for (unsigned t = 0; t < s->steps; t++) {
      struct fp_instr *instr = CALLOC_STRUCT(fp_instr);
      if (!instr)
         return false;
      list_inithead(&instr->link);
      if (s->step_mfu[t] >= 0) {
         struct fp_mfu_instr *copy = CALLOC_STRUCT(fp_mfu_instr);
         if (!copy)
            return false;
         const struct l2_op *mop = &s->ops[s->step_mfu[t]];
         *copy = *mop->mfu;
         /* an interpolation made for a fetch of the R2/R3 pair writes
          * var2/var3 */
         if (mop->paired && mop->num_out && s->defs[mop->out[0]].pair_rel &&
             s->cls_pair[cls_find(s, mop->cls)] == 1)
            for (unsigned k = 0; k < 2; k++) {
               copy->var[k + 2] = copy->var[k];
               copy->var[k].op = FP_VAR_OP_NOP;
            }
         list_inithead(&copy->link);
         instr->mfu_sched.address = list_length(&fp->mfu_instructions);
         instr->mfu_sched.num_instructions = 1;
         list_addtail(&copy->link, &fp->mfu_instructions);
      }
      if (s->step_tex[t] >= 0)
         {
            const struct l2_op *top = &s->ops[s->step_tex[t]];
            const bool hi = s->defs[top->out[0]].pair_rel
                               ? s->cls_pair[cls_find(s, top->cls)] == 1
                               : top->tex_hi;
            instr->tex = (top->tex & ~0x30u) | (hi ? 0x30u : 0);
            instr->tex_layer = top->tex_layer;
         }
      for (unsigned i = 0; i < s->num_ops; i++)
         if (s->ops[i].kind == L2_DW && s->ops[i].step == (int)t)
            instr->dw = s->ops[i].dw;
      instr->alu_sched.address = address;
      instr->alu_sched.num_instructions = s->step_packets[t];
      for (unsigned p = 0; p < s->step_packets[t]; p++) {
         struct fp_alu_instr_packet *packet =
            CALLOC_STRUCT(fp_alu_instr_packet);
         if (!packet)
            return false;
         list_inithead(&packet->link);
         for (unsigned sl = 0; sl < 4; sl++)
            for (unsigned k = 0; k < 4; k++)
               packet->slots[sl].src[k].index = 31;
         for (unsigned sl = 0; sl < 4; sl++) {
            int oi = p < 3 ? s->packet_op[t][p][sl] : -1;
            if (oi < 0)
               continue;
            const struct l2_op *op = &s->ops[oi];
            struct fp_alu_instr *a = &packet->slots[sl];
            *a = op->alu;
            for (unsigned k = 0; k < 3; k++) {
               rewrite_src(s, &a->src[k], op->src_def[k]);
               if (op->fwd[k] >= 0) {
                  const struct l2_def *d = &s->defs[op->src_def[k]];
                  a->src[k].index = 24 + op->fwd[k];
                  a->src[k].datatype =
                     d->width == 2 ? FP_DATATYPE_FP20 : FP_DATATYPE_FIXED10;
                  a->src[k].sub_reg_select_high = d->width == 2 ? 0 : d->half;
               }
            }
            if (op->dst_def >= 0 && !s->defs[op->dst_def].quad) {
               const struct l2_def *d = &s->defs[op->dst_def];
               a->dst.index = d->reg_free ? 31 : d->reg;
               a->dst.write_low_sub_reg = d->width == 2 || d->half == 0;
               a->dst.write_high_sub_reg = d->width == 2 || d->half == 1;
            }
         }
         list_addtail(&packet->link, &fp->alu_instructions);
         address++;
      }
      list_addtail(&instr->link, &fp->fp_instructions);
   }
   (void)old_steps;
   (void)old_alus;
   (void)old_mfus;
   return true;
}

static void
free_lists(struct list_head *steps, struct list_head *alus,
           struct list_head *mfus)
{
   list_for_each_entry_safe (struct fp_instr, i, steps, link) {
      list_del(&i->link);
      FREE(i);
   }
   list_for_each_entry_safe (struct fp_alu_instr_packet, p, alus, link) {
      list_del(&p->link);
      FREE(p);
   }
   list_for_each_entry_safe (struct fp_mfu_instr, m, mfus, link) {
      list_del(&m->link);
      FREE(m);
   }
}

void
grate_fp_ir_free(struct list_head *steps, struct list_head *alus,
                 struct list_head *mfus)
{
   free_lists(steps, alus, mfus);
}

bool
grate_fp_ir_clone(const struct grate_fp_shader *fp, struct list_head *steps,
                  struct list_head *alus, struct list_head *mfus)
{
   list_inithead(steps);
   list_inithead(alus);
   list_inithead(mfus);
   list_for_each_entry (struct fp_instr, i, &fp->fp_instructions, link) {
      struct fp_instr *c = CALLOC_STRUCT(fp_instr);
      if (!c)
         goto fail;
      *c = *i;
      list_inithead(&c->link);
      list_addtail(&c->link, steps);
   }
   list_for_each_entry (struct fp_alu_instr_packet, p, &fp->alu_instructions,
                        link) {
      struct fp_alu_instr_packet *c = CALLOC_STRUCT(fp_alu_instr_packet);
      if (!c)
         goto fail;
      *c = *p;
      list_inithead(&c->link);
      list_addtail(&c->link, alus);
   }
   list_for_each_entry (struct fp_mfu_instr, m, &fp->mfu_instructions, link) {
      struct fp_mfu_instr *c = CALLOC_STRUCT(fp_mfu_instr);
      if (!c)
         goto fail;
      *c = *m;
      list_inithead(&c->link);
      list_addtail(&c->link, mfus);
   }
   return true;
fail:
   free_lists(steps, alus, mfus);
   return false;
}

/* The scheduler state is static: one layout at a time. */
static simple_mtx_t l2_mutex = SIMPLE_MTX_INITIALIZER;

static bool l2_layout(struct grate_fp_shader *fp, uint64_t seq_signature,
                      bool verbose, unsigned old_steps, unsigned old_packets);

bool
grate_fp_layout_nvidia(struct grate_fp_shader *fp, uint64_t seq_signature,
                       bool verbose, unsigned old_steps, unsigned old_packets)
{
   simple_mtx_lock(&l2_mutex);
   bool ok = l2_layout(fp, seq_signature, verbose, old_steps, old_packets);
   simple_mtx_unlock(&l2_mutex);
   return ok;
}

static bool
l2_layout(struct grate_fp_shader *fp, uint64_t seq_signature, bool verbose,
          unsigned old_steps, unsigned old_packets)
{
   static struct l2 storage;
   struct l2 *s = &storage;
   static const unsigned windows[] = {1,  2,  3,  4,  5,  6,  7,  8,  10, 12,
                                      14, 16, 20, 24, 28, 32, 40, 56, 1000};
   struct cand {
      unsigned rows, window, steps, packets;
      bool prop, detach, reinterp, dyn_pair, nodup, sums;
   } cands[2 * 28 * ARRAY_SIZE(windows)];
   unsigned num_cands = 0;

   /* the quad exchange needs three register rows, as in NVIDIA's code */
   for (unsigned rows = fp->uses_derivatives ? 3 : 1; rows <= 4; rows++) {
      for (unsigned w = 0; w < 2 * 7 * ARRAY_SIZE(windows); w++) {
         const unsigned group = w / ARRAY_SIZE(windows) % 7;
         const bool sums = w < 7 * ARRAY_SIZE(windows);
         /* groups 4 and 6 are +reinterp laid out as if no row were linked
          * twice (what the program did before the duplicate link worked): it
          * packs better for some programs; groups 5 and 6 also propagate the
          * copies that cannot be folded */
         const bool nodup = group == 4 || group == 6;
         if (nodup && !fp->info.dup_rows)
            continue;
         memset(s, 0, sizeof(*s));
         s->rows = rows;
         l2_limit_constants(s, fp);
         s->nodup = nodup;
         s->prop = group >= 5;
         s->detach = group >= 1;
         s->reinterp = group >= 2;
         s->dyn_pair = group == 3;
         s->window = windows[w % ARRAY_SIZE(windows)];
         s->verbose = verbose && getenv("GRATE_LAYOUT_VERBOSE");
         s->sums = sums && !getenv("GRATE_LAYOUT_NOSUM");
         if (!l2_extract(s, fp)) {
            if (verbose)
               fprintf(stderr, "GRATE LAYOUT2: cannot extract the program\n");
            /* an array fetch is refused with more than one row only */
            if (s->detach || rows > 1)
               continue;
            return false;
         }
         /* nothing to propagate: the same program as the candidate without
          * +prop */
         if (s->prop && !s->num_propped)
            continue;
         /* without sums to fuse, the second half repeats the first */
         if (!sums && !s->num_sums)
            continue;
         /* nothing to re-interpolate and no fetch in R2/R3: the same
          * program as the +detach candidate, unless copies were propagated,
          * and then one group of those is enough (compile time) */
         if (s->reinterp && (!s->prop || s->nodup) && !l2_reinterp_changes(s))
            continue;
         if (!l2_schedule(s)) {
            if (verbose)
               fprintf(stderr,
                       "GRATE LAYOUT2: rows %u window %u: no schedule\n",
                       rows, windows[w % ARRAY_SIZE(windows)]);
            continue;
         }
         if (!l2_allocate(s)) {
            if (verbose)
               fprintf(stderr,
                       "GRATE LAYOUT2: rows %u window %u: no registers\n",
                       rows, windows[w % ARRAY_SIZE(windows)]);
            continue;
         }
         cands[num_cands++] =
            (struct cand){rows,        windows[w % ARRAY_SIZE(windows)],
                          s->steps,    (unsigned)s->total_packets,
                          s->prop,     s->detach,
                          s->reinterp, s->dyn_pair,
                          s->nodup,    s->sums};
      }
   }
   /* best first: fewest steps, then packets, then rows */
   for (unsigned a = 0; a < num_cands; a++)
      for (unsigned b = a + 1; b < num_cands; b++)
         if (cands[b].steps < cands[a].steps ||
             (cands[b].steps == cands[a].steps &&
              (cands[b].packets < cands[a].packets ||
               (cands[b].packets == cands[a].packets &&
                cands[b].rows < cands[a].rows)))) {
            struct cand t = cands[a];
            cands[a] = cands[b];
            cands[b] = t;
         }

   if (verbose && getenv("GRATE_LAYOUT_LIST"))
      for (unsigned c = 0; c < num_cands; c++)
         fprintf(stderr,
                 "GRATE LAYOUT2 cand: rows %u window %u%s%s%s: %u steps, %u "
                 "packets\n",
                 cands[c].rows, cands[c].window,
                 cands[c].prop ? " +prop" : "",
                 cands[c].detach ? " +detach" : "",
                 cands[c].reinterp ? (cands[c].dyn_pair ? " +dynpair"
                                      : cands[c].nodup  ? " +reinterp-nodup"
                                                        : " +reinterp")
                                   : "",
                 cands[c].steps, cands[c].packets);
   const char *only = getenv("GRATE_LAYOUT_ONLY");
   unsigned only_rows = 0, only_window = 0, only_reinterp = 9;
   if (only)
      sscanf(only, "%u,%u,%u", &only_rows, &only_window, &only_reinterp);
   for (unsigned c = 0; c < num_cands; c++) {
      /* one epoch only: the epoch splitter has never seen these layouts */
      if (cands[c].packets > 64 || cands[c].steps > 64)
         continue;
      if (!only &&
          (cands[c].steps > old_steps || (cands[c].steps == old_steps &&
                                          cands[c].packets >= old_packets))) {
         if (verbose)
            fprintf(stderr,
                    "GRATE LAYOUT2: no candidate beats the old layout (%u "
                    "steps, %u packets)\n",
                    old_steps, old_packets);
         return false;
      }
      /* third field: 0 none, 1 reinterp (fetches keep R2/R3), 3 reinterp
       * with a pair per class */
      if (only && only_reinterp < 9 &&
          (cands[c].reinterp ? (cands[c].dyn_pair ? 3u
                                : cands[c].nodup  ? 4u
                                                  : 1u)
                             : 0u) != only_reinterp)
         continue;
      if (only && (cands[c].rows != only_rows ||
                   (only_window && cands[c].window != only_window)))
         continue;
      memset(s, 0, sizeof(*s));
      s->rows = cands[c].rows;
      l2_limit_constants(s, fp);
      s->window = cands[c].window;
      s->detach = cands[c].detach;
      s->reinterp = cands[c].reinterp;
      s->dyn_pair = cands[c].dyn_pair;
      s->nodup = cands[c].nodup;
      s->prop = cands[c].prop;
      s->sums = cands[c].sums;
      if (!l2_extract(s, fp) || !l2_schedule(s) || !l2_allocate(s))
         continue;

      struct list_head old_steps, old_alus, old_mfus;
      list_replace(&fp->fp_instructions, &old_steps);
      list_replace(&fp->alu_instructions, &old_alus);
      list_replace(&fp->mfu_instructions, &old_mfus);
      unsigned old_rows = fp->info.num_rows;
      fp->info.num_rows = cands[c].rows;
      bool ok = l2_rebuild(s, fp, &old_steps, &old_alus, &old_mfus);
      const bool rebuilt = ok;
      bool evaluated = false;
      uint64_t sig = 0;
      const char *why = NULL;
      if (ok) {
         evaluated = grate_fp_layout_signature(fp, false, &sig, &why);
         ok = evaluated && sig == seq_signature;
      }
      if (!ok && !why)
         why = !rebuilt ? "the rebuild failed" : "the signature differs";
      if (verbose)
         fprintf(
            stderr,
            "GRATE LAYOUT2: rows %u window %u%s%s, %u steps, %u packets: "
            "%s%s%s\n",
            cands[c].rows, cands[c].window, cands[c].prop ? " +prop" : "",
            cands[c].reinterp ? (cands[c].dyn_pair ? " +dynpair"
                                 : cands[c].nodup  ? " +reinterp-nodup"
                                                   : " +reinterp")
            : cands[c].detach ? " +detach"
                              : "",
            cands[c].steps, cands[c].packets,
            ok ? "validated" : "REJECTED by the evaluator",
            !ok && why ? ": " : "", !ok && why ? why : "");
      if (ok) {
         free_lists(&old_steps, &old_alus, &old_mfus);
         return true;
      }
      free_lists(&fp->fp_instructions, &fp->alu_instructions,
                 &fp->mfu_instructions);
      list_replace(&old_steps, &fp->fp_instructions);
      list_replace(&old_alus, &fp->alu_instructions);
      list_replace(&old_mfus, &fp->mfu_instructions);
      fp->info.num_rows = old_rows;
   }
   return false;
}
