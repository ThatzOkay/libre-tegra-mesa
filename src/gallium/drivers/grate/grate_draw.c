#include <stdio.h>
#include <math.h>

#include "pipe/p_state.h"
#include "util/u_bitcast.h"
#include "util/u_draw.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_prim.h"
#include "util/u_upload_mgr.h"
#include "util/u_vbuf.h"

#include "grate_common.h"
#include "grate_context.h"
#include "grate_bo.h"
#include "grate_draw.h"
#include "grate_prof.h"
#include "grate_program.h"
#include "grate_resource.h"
#include "grate_state.h"
#include "grate_device.h"

#include "host1x01_hardware.h"

static int
grate_primitive_type(enum mesa_prim mode)
{
   switch (mode) {
   case MESA_PRIM_POINTS:
      return TGR3D_PRIM_TYPE_POINTS;

   case MESA_PRIM_LINES:
      return TGR3D_PRIM_TYPE_LINES;

   case MESA_PRIM_LINE_LOOP:
      return TGR3D_PRIM_TYPE_LINE_LOOP;

   case MESA_PRIM_LINE_STRIP:
      return TGR3D_PRIM_TYPE_LINE_STRIP;

   case MESA_PRIM_TRIANGLES:
      return TGR3D_PRIM_TYPE_TRIS;

   case MESA_PRIM_TRIANGLE_STRIP:
      return TGR3D_PRIM_TYPE_TRI_STRIP;

   case MESA_PRIM_TRIANGLE_FAN:
      return TGR3D_PRIM_TYPE_TRI_FAN;

   default:
      UNREACHABLE("unexpected enum pipe_prim_type");
   }
}

static int
grate_init_state(struct grate_context *context, uint32_t **ptrp)
{
   enum drm_tegra_soc_id soc_id = context->drm->soc_id;
   uint32_t *ptr = *ptrp;

   /* Tegra114 specific stuff */
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xe44, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0x807, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc00, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc01, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc02, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc03, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc30, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc31, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc32, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc33, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc40, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc41, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc42, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc43, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc50, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc51, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc52, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xc53, 0x0000));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(0xe70, 0x0010));
   for (int i = 0; i < 16; i++)
      GRATE_PUSHBUF_WORD(ptr, 0x00000000);

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xe80, 0x0f00));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xe84, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xe85, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xe86, 0x0000));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0xe87, 0x0000));

   /* Tegra30 specific stuff */
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_TIMESTAMP_CTL, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_TIMESTAMP_LOW, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_TIMESTAMP_HIGH, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_PIXEL_COUNT_CTRL, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_PIXEL_COUNT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_WRITE_MASK,
                                               TGR3D_GSHIM_WRITE_MASK_GPU_A(TGR3D_STATE_ENABLED) |
                                               TGR3D_GSHIM_WRITE_MASK_GPU_B(TGR3D_STATE_ENABLED)));

   /*
    * 0x75x should be written after REG_TGR3D_GSHIM_WRITE_MASK, otherwise non-pow2
    * textures are corrupted. Reason is unknown. Looks like
    * combination of REG_TGR3D_TEX_TEXDESC_NPOT_AUX(*) register bits affects the texture size.
    *
    * The REG_TGR3D_TEX_TEXDESC_NPOT_AUX(*) registers contain garbage after machine's power-off,
    * but values are retained on soft reboot.
    */
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_TEX_TEXDESC_NPOT_AUX(0),
                                                      REG_TGR3D_TEX_TEXDESC_NPOT_AUX_LENGTH));
   for (int i = 0; i < REG_TGR3D_TEX_TEXDESC_NPOT_AUX_LENGTH; i++)
      GRATE_PUSHBUF_WORD(ptr, 0x00000000);

   /*
    * Tegra114 has additional texture descriptors. The order may
    * be important,hence it's placed in a middle of T30 regs until
    * we'll know that this is unnecessary.
    */
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(0x770, 0x0030)); // TODO: no reg
   for (int i = 0; i < 16 + 2 * 16; i++)
      GRATE_PUSHBUF_WORD(ptr, 0x00000000);

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0x7e0, 0x0001)); // TODO: no reg
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0x7e1, 0x0000)); // TODO: no reg

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_READ_SELECT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_ENABLE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_STALL(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_STALL(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_WAIT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_WAIT(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_COMB(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_COMB(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_HWR_WAIT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_HWR_XFER, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_SYNCPT_WAIT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_STAT_SYNCPT_WAIT(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_DLB_CONTROL, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_DLB_RANGE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_DLB_TRIGGER, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GSHIM_DEBUG0, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_MEMORY_OUTPUT_READS, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_HORIZONTAL_SWATH_RENDERING, 0));

   /* Common stuff */
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_CLK_COUNT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_CLK_COUNT(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_XFER_COUNT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_XFER_COUNT(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_WAIT_COUNT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_WAIT_COUNT(1), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_EN_COUNT(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_CTL_STAT_EN_COUNT(1), 0));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_IDX_ATTR_MASK, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_IDX_SET_PRIM, 0));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_IDX_IDX_CTL,
                                               TGR3D_IDX_IDX_CTL_VAR_IBUF_SIZE |
                                               TGR3D_IDX_IDX_CTL_VAR_OBUF_SIZE |
                                               TGR3D_IDX_IDX_CTL_LATE_BINDING));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_IDX_IDX_STAT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_IDX_NV_MCCIF_FIFOCTRL_RO, 0));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_VPE_MODE, 5));
   // TODO: document/convert these values
   GRATE_PUSHBUF_WORD(ptr, 0x00000011); // REG_TGR3D_VPE_MODE
   GRATE_PUSHBUF_WORD(ptr, 0x0000ffff); // REG_TGR3D_VPE_TIMEOUT
   GRATE_PUSHBUF_WORD(ptr, 0x00ff0000); // REG_TGR3D_VPE_CONST_READ_LIMIT
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_VPE_BRANCHBITS
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_VPE_START

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_VPE_GEOM_STALL, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_VPE_VPE_CTRL, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_VPE_VPE_DEBUG,
                                               TGR3D_VPE_VPE_DEBUG_VPE_DEBUG_IBUF_SIZE |
                                               TGR3D_VPE_VPE_DEBUG_VPE_DEBUG_OBUF_SIZE));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_SU_INST_EVEN(0), 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_SU_INST_EVEN(1), 0));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_SU_PARAM, 25));
   // TODO: document/convert these values
   GRATE_PUSHBUF_WORD(ptr, 0xb8e00000); // REG_TGR3D_SU_PARAM
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_SU_ZBIAS
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_SU_ZFACTOR
   GRATE_PUSHBUF_WORD(ptr, 0x00000105); // REG_TGR3D_SU_POINT_PARAM
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.5f)); // REG_TGR3D_SU_POINT_WIDTH_2
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(1.0f)); // REG_TGR3D_SU_POINT_MAX_S
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(1.0f)); // REG_TGR3D_SU_POINT_MAX_T
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.0f)); // REG_TGR3D_SU_POINT_MIN_S
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.0f)); // REG_TGR3D_SU_POINT_MIN_T
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_SU_LINE_PARAM
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.5f)); // REG_TGR3D_SU_LINE_WIDTH_2
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(1.0f)); // REG_TGR3D_SU_LINE_MAX_ATTR_W
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_SU_LINE_MIN_ATTR_W
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_SU_SCISSOR_X
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_SU_SCISSOR_Y
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.0f)); // REG_TGR3D_SU_VIEWPORT_X
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.0f)); // REG_TGR3D_SU_VIEWPORT_Y
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.5f - powf(2.0, -21))); // REG_TGR3D_SU_VIEWPORT_Z
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.0f)); // REG_TGR3D_SU_VIEWPORT_W
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.0f)); // REG_TGR3D_SU_VIEWPORT_H
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(0.5f - powf(2.0, -21))); // REG_TGR3D_SU_VIEWPORT_D
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(1.0f)); // REG_TGR3D_SU_GUARDBAND_W
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(1.0f)); // REG_TGR3D_SU_GUARDBAND_H
   GRATE_PUSHBUF_WORD(ptr, u_bitcast_f2u(1.0f)); // REG_TGR3D_SU_GUARDBAND_D
   GRATE_PUSHBUF_WORD(ptr, 0x00000205); // REG_TGR3D_SU_UCPLANE

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_SU_CLKEN_OVERRIDE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_SU_CLIP_CLKEN_OVERRIDE, 0));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_QR_S_TEST_FRONT, 20));
   GRATE_PUSHBUF_WORD(ptr, TGR3D_QR_S_TEST_FRONT_S_MASK(0xff) |
                                   TGR3D_QR_S_TEST_FRONT_S_FUNC(0x07)); // REG_TGR3D_QR_S_TEST_FRONT
   GRATE_PUSHBUF_WORD(ptr, TGR3D_QR_S_TEST_BACK_S_MASK(0xff) |
                                   TGR3D_QR_S_TEST_BACK_S_FUNC(0x07)); // REG_TGR3D_QR_S_TEST_BACK
   GRATE_PUSHBUF_WORD(ptr, 0x00000040); // REG_TGR3D_QR_S_CTRL
   GRATE_PUSHBUF_WORD(ptr, 0x00000310); // REG_TGR3D_QR_Z_TEST
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_Z_MIN
   GRATE_PUSHBUF_WORD(ptr, 0x000fffff); // REG_TGR3D_QR_Z_MAX
   GRATE_PUSHBUF_WORD(ptr, 0x00000001); // REG_TGR3D_QR_RAST_OPERATION
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_RAST_SCISSOR_SNAP
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_RAST_SCISSOR_MIN
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_RAST_SCISSOR_MAX
   GRATE_PUSHBUF_WORD(ptr, 0x1fff1fff); // REG_TGR3D_QR_RAST_BBOX_MIN
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_RAST_BBOX_MAX
   GRATE_PUSHBUF_WORD(ptr, 0x00000006); // REG_TGR3D_QR_SB_OPERATION
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_QRAST_CLKEN_OVERRIDE
   GRATE_PUSHBUF_WORD(ptr, 0x00000008); // REG_TGR3D_QR_VCAA_OPERATION
   GRATE_PUSHBUF_WORD(ptr, 0x00000048); // REG_TGR3D_QR_OUTPUT_TO_SHADER
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_QRAST_DEBUG
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_QRAST_LIMITS
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_PIXEL_COUNT_CTRL
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_QR_PIXEL_COUNT

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_FLUSH, 0));

   if (soc_id == DRM_TEGRA_SOC_T114)
      GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_CTL | 0x2200,
                                                TGR3D_PSEQ_CTL_MERGE_SPAN_STARTS |
                                                TGR3D_PSEQ_CTL_MERGE_REGISTERS |
                                                TGR3D_PSEQ_CTL_REMOVE_KILLED_PIXELS));
   else
      GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_CTL,
                                                TGR3D_PSEQ_CTL_MERGE_SPAN_STARTS |
                                                TGR3D_PSEQ_CTL_MERGE_REGISTERS |
                                                TGR3D_PSEQ_CTL_REMOVE_KILLED_PIXELS));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_TIMEOUT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_PC, 0));

   /*
    * Clear the sequencer commands. Only the even slots are written: the
    * kernel treats every word written to an odd slot as the relocation of
    * a DMA address.
    */
   for (int i = 0; i < 16; i++) {
      GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(
                                REG_TGR3D_PSEQ_COMMAND_EVEN(i), 1));
      GRATE_PUSHBUF_WORD(ptr, 0);
   }

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_INST_OFFSET, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_DBG_X, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_DBG_Y, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_DBG_CTL, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_QUAD_ID, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_PSEQ_DWR_IF_STATE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_AT_CLKEN_OVERRIDE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_TEX_COLORKEY, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_TEX_TEXCTL,
                                               TGR3D_TEX_TEXCTL_TEXTURE_CACHE_EN(TGR3D_STATE_ENABLED)));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_TEX_CLKEN_OVERRIDE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_TEX_NV_MCCIF_FIFOCTRL_RO, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_LOGIC_OP, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_DW_ST_ENABLE, 0));

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_FDC_CONTROL, 13));
   /* Clears use gr2d, which does not invalidate gr3d's framebuffer/depth
    * cache. Invalidate before drawing so depth tests see the cleared surface.
    */
   GRATE_PUSHBUF_WORD(ptr, 0x00000e00 | TGR3D_FDC_CONTROL_INVALIDATE);
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_FDC_STATUS
   GRATE_PUSHBUF_WORD(ptr, 0x000001ff); // REG_TGR3D_FDC_MAX_QZ_LINES
   GRATE_PUSHBUF_WORD(ptr, 0x000001ff); // REG_TGR3D_FDC_MAX_QV_LINES
   GRATE_PUSHBUF_WORD(ptr, 0x000001ff); // REG_TGR3D_FDC_MAX_QS_LINES
   GRATE_PUSHBUF_WORD(ptr, 0x00000030); // REG_TGR3D_FDC_MAX_PS_LINES
   GRATE_PUSHBUF_WORD(ptr, 0x00000020); // REG_TGR3D_FDC_MAX_Q_LINES
   GRATE_PUSHBUF_WORD(ptr, 0x000001ff); // REG_TGR3D_FDC_MAX_Q_P_LINES
   GRATE_PUSHBUF_WORD(ptr, 0x00000100); // REG_TGR3D_FDC_FLUSH_CTL
   GRATE_PUSHBUF_WORD(ptr, 0x0f0f0f0f); // REG_TGR3D_FDC_L1_TIMEOUT
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_FDC_INSTRUMENT
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_FDC_CLKEN_OVERRIDE
   GRATE_PUSHBUF_WORD(ptr, 0x00000000); // REG_TGR3D_FDC_NV_MCCIF_FIFOCTRL_RO

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_PIX_ATTR, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_TRI_ATTR, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_INST_OFFSET, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_INSTRUMENT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_DITHER_TABLE, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_FLUSH, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_S_OPERATION_FRONT, 0));
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(REG_TGR3D_GLOBAL_S_OPERATION_BACK, 0));

   if (soc_id == DRM_TEGRA_SOC_T114) {
      GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0x41a, 0xa00));
      GRATE_PUSHBUF_WORD(ptr, host1x_opcode_imm(0x416, 0x140));
   }

   *ptrp = ptr;

   return 0;
}

static void
grate_release_shadow_uploads(struct grate_context *context)
{
   for (unsigned i = 0; i < PIPE_MAX_ATTRIBS; i++)
      pipe_resource_reference(&context->vb_upload[i].resource, NULL);
}

/*
 * Copy what the draw reads of every shadowed vertex buffer into the upload
 * buffer. Must run before the draw's job is opened.
 */
static bool
grate_upload_shadow_vertices(struct grate_context *context,
                             const struct pipe_draw_info *info,
                             const struct pipe_draw_start_count_bias *draw)
{
   const struct grate_vertex_state *vs = context->vs;
   unsigned first = 0, last = 0;
   bool have_range = false;

   /* one copy per buffer: the bindings of an interleaved array share it */
   for (unsigned i = 0; i < vs->num_elements; i++) {
      const unsigned index = vs->elements[i].buffer_index;
      struct pipe_resource *buffer = context->vbs.vb[index].buffer.resource;
      const struct grate_resource *r = grate_resource(buffer);
      unsigned lo = UINT_MAX, hi = 0, out;
      struct pipe_resource *upload = NULL;

      if (!r->shadow || context->vb_upload[index].resource)
         continue;

      if (!have_range) {
         if (info->index_size) {
            u_vbuf_get_minmax_index(&context->base, info, draw, &first, &last);
            first += draw->index_bias;
            last += draw->index_bias;
         } else {
            first = draw->start;
            last = draw->start + draw->count - 1;
         }
         have_range = true;
      }

      for (unsigned j = i; j < vs->num_elements; j++) {
         const struct grate_vertex_element *e = vs->elements + j;
         const struct pipe_vertex_buffer *vb =
            context->vbs.vb + e->buffer_index;

         if (vb->buffer.resource != buffer)
            continue;
         const unsigned base = vb->buffer_offset + e->offset;
         lo = MIN2(lo, base + first * e->stride);
         hi = MAX2(hi, base + last * e->stride + e->size);
      }

      /* keep the alignment of the elements: copy from a multiple of 16 */
      lo &= ~15u;
      hi = MIN2(hi, r->b.width0);
      if (lo >= hi) {
         grate_loge("draw reads past the end of a vertex buffer\n");
         return false;
      }

      /* out >= lo, so that the address of vertex 0 stays in the upload */
      u_upload_data_ref(context->base.stream_uploader, lo, hi - lo, 16,
                        (const uint8_t *)r->shadow + lo, &out, &upload);
      if (!upload)
         return false;

      for (unsigned j = i; j < vs->num_elements; j++) {
         const unsigned other = vs->elements[j].buffer_index;

         if (context->vbs.vb[other].buffer.resource != buffer)
            continue;
         pipe_resource_reference(&context->vb_upload[other].resource, upload);
         context->vb_upload[other].delta = out - lo;
      }
      pipe_resource_reference(&upload, NULL);
   }

   return true;
}

static void grate_draw_vbo(struct pipe_context *pcontext,
                           const struct pipe_draw_info *info,
                           unsigned drawid_offset,
                           const struct pipe_draw_indirect_info *indirect,
                           const struct pipe_draw_start_count_bias *draws,
                           unsigned num_draws);

/* Keep the existing draw-count limit. Strip segments share their last
 * vertices; fans also need their original anchor, and loops must close only
 * once, after the last segment. Rebuild indices for those two cases.
 */
#define GRATE_MAX_DRAW_COUNT 2047

static unsigned
grate_split_index(const void *indices, unsigned size, unsigned index)
{
   switch (size) {
   case 1:
      return ((const uint8_t *)indices)[index];
   case 2:
      return ((const uint16_t *)indices)[index];
   case 4:
      return ((const uint32_t *)indices)[index];
   default:
      return index;
   }
}

static bool
grate_draw_pivot(struct pipe_context *pcontext,
                 const struct pipe_draw_info *info,
                 const struct pipe_draw_start_count_bias *draw,
                 unsigned *pivot)
{
   *pivot = draw->start;
   if (!info->index_size ||
       (info->mode != MESA_PRIM_TRIANGLE_FAN &&
        info->mode != MESA_PRIM_LINE_LOOP))
      return true;

   /* PIVOT_VTX names a vertex, not a position in the index buffer. Read
    * before beginning the stream, since a resource map may wait for the GPU.
    */
   if (info->has_user_indices) {
      *pivot = grate_split_index(info->index.user, info->index_size,
                                 draw->start);
      return true;
   }

   uint64_t offset = (uint64_t)draw->start * info->index_size;
   if (offset + info->index_size > info->index.resource->width0) {
      grate_loge("pivot index is outside the index buffer\n");
      return false;
   }
   struct pipe_transfer *transfer;
   const void *indices = pipe_buffer_map_range(
      pcontext, info->index.resource, offset, info->index_size, PIPE_MAP_READ,
      &transfer);
   if (!indices) {
      grate_loge("could not map the pivot index\n");
      return false;
   }
   *pivot = grate_split_index(indices, info->index_size, 0);
   pipe_buffer_unmap(pcontext, transfer);
   return true;
}

static void
grate_split_draw(struct pipe_context *pcontext,
                 const struct pipe_draw_info *info, unsigned drawid_offset,
                 const struct pipe_draw_start_count_bias *draw)
{
   struct pipe_draw_start_count_bias part = *draw;
   unsigned count = draw->count;
   unsigned limit = GRATE_MAX_DRAW_COUNT;
   unsigned overlap = 0;

   switch (info->mode) {
   case MESA_PRIM_POINTS:
      break;
   case MESA_PRIM_LINES:
      count -= count % 2;
      limit -= limit % 2;
      break;
   case MESA_PRIM_TRIANGLES:
      count -= count % 3;
      limit -= limit % 3;
      break;
   case MESA_PRIM_LINE_STRIP:
      overlap = 1;
      break;
   case MESA_PRIM_TRIANGLE_STRIP:
      /* Restart each strip on an even triangle to preserve winding. */
      limit &= ~1u;
      overlap = 2;
      break;
   case MESA_PRIM_TRIANGLE_FAN:
   case MESA_PRIM_LINE_LOOP: {
      struct pipe_draw_info indexed = *info;
      struct pipe_transfer *transfer = NULL;
      const void *indices = info->index_size ? info->index.user : NULL;
      uint32_t batch[GRATE_MAX_DRAW_COUNT];
      bool fan = info->mode == MESA_PRIM_TRIANGLE_FAN;
      uint64_t cursor = fan ? 1 : 0;
      uint64_t end = (uint64_t)count + !fan;

      if (info->index_size && !info->has_user_indices) {
         indices = pipe_buffer_map(pcontext, info->index.resource,
                                   PIPE_MAP_READ, &transfer);
         if (!indices) {
            grate_loge("could not map indices to split draw\n");
            return;
         }
      }

      indexed.mode = fan ? MESA_PRIM_TRIANGLE_FAN : MESA_PRIM_LINE_STRIP;
      indexed.index_size = sizeof(batch[0]);
      indexed.has_user_indices = true;
      indexed.index.user = batch;
      part.start = 0;

      while (cursor < end) {
         unsigned n = 0;
         if (fan)
            batch[n++] = grate_split_index(indices, info->index_size,
                                           draw->start);
         while (n < limit && cursor < end) {
            unsigned vertex = cursor == count ? 0 : cursor;
            batch[n++] = grate_split_index(indices, info->index_size,
                                           draw->start + vertex);
            cursor++;
         }
         part.count = n;
         grate_draw_vbo(pcontext, &indexed, drawid_offset, NULL, &part, 1);
         if (cursor < end)
            cursor--;
      }

      if (transfer)
         pipe_buffer_unmap(pcontext, transfer);
      return;
   }
   default:
      grate_loge("cannot split primitive type %u\n", info->mode);
      return;
   }

   while (count) {
      part.count = MIN2(count, limit);
      grate_draw_vbo(pcontext, info, drawid_offset, NULL, &part, 1);
      if (part.count == count)
         break;
      part.start += part.count - overlap;
      count -= part.count - overlap;
   }
}

/**
 * Draws with a dual-source blend state: once per pass of the plan (see
 * fp/blend.h), with the program variant and the blend of that pass.
 */
static void
grate_draw_dual(struct pipe_context *pcontext,
                const struct pipe_draw_info *info, unsigned drawid_offset,
                const struct pipe_draw_indirect_info *indirect,
                const struct pipe_draw_start_count_bias *draws,
                unsigned num_draws)
{
   struct grate_context *context = grate_context(pcontext);
   struct grate_fragment_shader_state *fshader = context->fshader;

   for (unsigned i = 0; i < context->dual_plan.num_passes; i++) {
      struct grate_fp_output output = context->dual_plan.pass[i].output;
      output.swap_rb = context->framebuffer.swap_rb;
      struct grate_fragment_shader_state *variant =
         grate_fragment_dual_variant(context, fshader, &output);

      if (!variant)
         continue;

      context->fshader = variant;
      context->blend_key = context->dual_keys[i];
      context->dual_pass = i + 1;
      grate_draw_vbo(pcontext, info, drawid_offset, indirect, draws,
                     num_draws);
   }

   context->fshader = fshader;
   context->blend_key = 0;
   context->dual_pass = 0;
}

static bool
draws_to_imported_bo(const struct grate_context *context)
{
   const struct pipe_framebuffer_state *fb = &context->framebuffer.base;

   for (unsigned i = 0; i < fb->nr_cbufs; i++) {
      if (fb->cbufs[i].texture &&
          grate_resource(fb->cbufs[i].texture)->bo->imported)
         return true;
   }
   return false;
}

static void
grate_draw_vbo(struct pipe_context *pcontext,
               const struct pipe_draw_info *info,
               unsigned drawid_offset,
               const struct pipe_draw_indirect_info *indirect,
               const struct pipe_draw_start_count_bias *draws,
               unsigned num_draws)
{
   int err;
   uint32_t value;
   struct grate_context *context = grate_context(pcontext);
   struct grate_stream *stream = &context->gr3d->stream;
   uint32_t *ptr;

   if (!num_draws)
      return;

   if (indirect) {
      util_draw_indirect(pcontext, info, drawid_offset, indirect);
      return;
   }

   if (num_draws > 1) {
      util_draw_multi(pcontext, info, drawid_offset, indirect, draws, num_draws);
      return;
   }

   if (!indirect && (!draws[0].count || !info->instance_count))
      return;

   /* A shader that failed to compile is never created, so the state tracker
    * binds none. Skip the draw instead of dereferencing it. */
   if (!context->vshader || !context->fshader) {
      if (grate_debug & GRATE_DEBUG_UNIMPLEMENTED)
         mesa_logw("GRATE: draw skipped, no %s (%u vertices, %u instances)\n",
                   !context->vshader ? "vertex program" : "fragment program",
                   draws[0].count, info->instance_count);
      return;
   }

   /* A program refused as it stands is drawn with the variant that has
    * the current values of its deciding uniforms inlined. */
   if (context->fshader->inline_nir) {
      struct grate_fragment_shader_state *fshader = context->fshader;
      struct grate_fragment_shader_state *variant =
         grate_fragment_uniform_variant(context, fshader);

      if (!variant)
         return;
      context->fshader = variant;
      grate_draw_vbo(pcontext, info, drawid_offset, indirect, draws,
                     num_draws);
      context->fshader = fshader;
      return;
   }

   if (context->blend_dual && !context->dual_pass) {
      grate_draw_dual(pcontext, info, drawid_offset, indirect, draws,
                      num_draws);
      return;
   }

   /* A target written with red and blue swapped takes the program variant
    * that stores them swapped (the dual-source passes ask for it above). */
   if (context->framebuffer.swap_rb != context->fshader->output.swap_rb) {
      struct grate_fragment_shader_state *fshader = context->fshader;
      const struct grate_fp_output output = {
         .mode = GRATE_FP_OUTPUT_SRC0,
         .swap_rb = context->framebuffer.swap_rb,
      };
      struct grate_fragment_shader_state *variant =
         grate_fragment_dual_variant(context, fshader, &output);

      if (!variant)
         return;
      context->fshader = variant;
      grate_draw_vbo(pcontext, info, drawid_offset, indirect, draws,
                     num_draws);
      context->fshader = fshader;
      return;
   }

   if (context->rast->base.scissor &&
       (context->scissor.minx >= context->scissor.maxx ||
        context->scissor.miny >= context->scissor.maxy ||
        context->scissor.minx >= context->framebuffer.base.width ||
        context->scissor.miny >= context->framebuffer.base.height))
      return;

   if (draws[0].count > GRATE_MAX_DRAW_COUNT) {
      grate_split_draw(pcontext, info, drawid_offset, draws);
      return;
   }

   unsigned pivot;
   if (!grate_draw_pivot(pcontext, info, draws, &pivot))
      return;

   GRATE_PROF_ENTER(GRATE_PROF_TEXTURES);
   bool textures_ok = grate_prepare_textures(context);
   GRATE_PROF_LEAVE();
   if (!textures_ok)
      return;

   if (!grate_upload_shadow_vertices(context, info, draws)) {
      grate_release_shadow_uploads(context);
      return;
   }

   /* user indices and shadowed index buffers go through the upload buffer */
   struct pipe_resource *index_buffer = NULL;
   unsigned index_offset = 0;
   const bool upload_indices =
      info->index_size &&
      (info->has_user_indices ||
       grate_resource(info->index.resource)->shadow);

   if (upload_indices) {
      const unsigned first_byte = draws->start * info->index_size;
      const uint8_t *indices =
         info->has_user_indices
            ? info->index.user
            : grate_resource(info->index.resource)->shadow;

      u_upload_data_ref(pcontext->stream_uploader, 0,
                        draws->count * info->index_size, 64,
                        indices + first_byte, &index_offset, &index_buffer);
      if (!index_buffer) {
         grate_loge("could not upload the indices\n");
         grate_release_shadow_uploads(context);
         return;
      }
   } else if (info->index_size) {
      index_buffer = info->index.resource;
      index_offset = draws->start * info->index_size;
   }

   GRATE_PROF_ENTER(GRATE_PROF_STREAM);
   const unsigned reloc_bound =
      grate_emit_state_relocs(context) + (info->index_size ? 1 : 0);
   err = grate_stream_reserve(stream, reloc_bound);
   if (err < 0) {
      GRATE_PROF_LEAVE();
      grate_loge("grate_stream_reserve() failed: %d\n", err);
      if (upload_indices)
         pipe_resource_reference(&index_buffer, NULL);
      grate_release_shadow_uploads(context);
      return;
   }
   err = grate_stream_begin(stream, &ptr);
   GRATE_PROF_LEAVE();
   if (err < 0) {
      grate_loge("grate_stream_begin() failed: %d\n", err);
      if (upload_indices)
         pipe_resource_reference(&index_buffer, NULL);
      grate_release_shadow_uploads(context);
      return;
   }
   /* the device lock is ours from here: no other thread flushes this job or
    * starts another one until grate_stream_end() */
   const unsigned relocs_before = grate_stream_open_relocs(stream);

   /*
    * A draw that follows another in the same job starts rewriting the
    * state while that one still runs, which hangs the 3D engine. Like
    * NVIDIA's NvRmStreamPushWaitLast, make host1x wait for the job's last
    * sync point increment (WAIT_SYNCPT, reg 0x8 of the host1x class, data
    * 0), then return to the 3D class. The kernel patches the threshold.
    */
   grate_stream_wait_last(stream, &ptr);

   /*
    * The state needs to be re-initialized on each draw since tegra doesn't
    * support context switching in a good way, hardware is optimized for
    * uploading.
    */
   GRATE_PROF_ENTER(GRATE_PROF_STATE);
   {
      struct grate_state_mark mark =
         grate_stream_state_begin(stream, ptr);
      grate_init_state(context, &ptr);
      grate_stream_state_end(stream, 0, mark, &ptr);
   }
   grate_emit_state(context, &ptr);
   grate_emit_polygon_offset(context, info->mode, &ptr);
   GRATE_PROF_LEAVE();

   uint16_t out_mask = context->vshader->output_mask;
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_IDX_ATTR_MASK, 1));
   GRATE_PUSHBUF_WORD(ptr, ((uint32_t)context->vs->mask << 16) | out_mask);

   unsigned offset = 0;
   if (info->index_size > 0) {
      GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_IDX_INDEX_BASE, 1));
      grate_stream_push_read_reloc(stream, &ptr, grate_resource(index_buffer)->bo, index_offset);
   } else
      offset = draws->start;

   unsigned index_size;
   switch (info->index_size) {
   case 0:
      index_size = 0;
      break;

   case 1:
      index_size = 1;
      break;

   case 2:
      index_size = 2;
      break;

   case 4:
      index_size = 3;
      break;

   default:
      UNREACHABLE("invalid index_size");
   }

   /* Tegra30 has two pixel pipelines. Assign alternating horizontal swaths
    * to GPU A (even) and GPU B (odd), as in libgrate's draw setup. Leaving
    * both at the common reset value can corrupt depth-tested face interiors.
    * Restore broadcast writes before emitting the remaining draw state.
    */
   if (context->drm->soc_id == DRM_TEGRA_SOC_T30) {
      GRATE_PUSHBUF_WORD(ptr,
                         host1x_opcode_imm(REG_TGR3D_GSHIM_WRITE_MASK, 1));
      GRATE_PUSHBUF_WORD(
         ptr,
         host1x_opcode_imm(REG_TGR3D_GLOBAL_HORIZONTAL_SWATH_RENDERING, 1));
      GRATE_PUSHBUF_WORD(ptr,
                         host1x_opcode_imm(REG_TGR3D_GSHIM_WRITE_MASK, 2));
      GRATE_PUSHBUF_WORD(
         ptr,
         host1x_opcode_imm(REG_TGR3D_GLOBAL_HORIZONTAL_SWATH_RENDERING, 3));
      GRATE_PUSHBUF_WORD(ptr,
                         host1x_opcode_imm(REG_TGR3D_GSHIM_WRITE_MASK, 3));
   }

   /* draw params */
   value  = TGR3D_IDX_SET_PRIM_DRAW_MODE(index_size);
   value |= context->rast->draw_params;
   value |= TGR3D_IDX_SET_PRIM_PRIM_TYPE(grate_primitive_type(info->mode));
   value |= TGR3D_IDX_SET_PRIM_PIVOT_VTX(pivot);
   value |= TGR3D_IDX_SET_PRIM_INVALIDATE_DMACACHE;
   value |= TGR3D_IDX_SET_PRIM_INVALIDATE_VTXCACHE;

   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_IDX_SET_PRIM, 1));
   GRATE_PUSHBUF_WORD(ptr, value);
   
   err = grate_stream_push_sync_cond(stream, &ptr, DRM_TEGRA_SYNC_COND_RD_DONE);
   if (err < 0) {
      grate_loge("grate_stream_push_sync_cond() failed: %d\n", err);
      /* the sync point count of the job is unknown now: drop it */
      grate_stream_abort(stream, relocs_before, true);
      if (upload_indices)
         pipe_resource_reference(&index_buffer, NULL);
      grate_release_shadow_uploads(context);
      return;
   }

   unsigned count = draws[0].count;
   value  = TGR3D_IDX_DRAW_PRIM_VTX_COUNT(count - 1);
   value |= TGR3D_IDX_DRAW_PRIM_START_VTX(offset);
   GRATE_PUSHBUF_WORD(ptr, host1x_opcode_incr(REG_TGR3D_IDX_DRAW_PRIM, 1));
   GRATE_PUSHBUF_WORD(ptr, value);

   grate_stream_end(stream, &ptr);

   /* BO maps, cross-channel use and context flush wait on the recorded fences.
    * Consecutive draws on this channel can therefore run without CPU waits.
    */
   /* the reservation above is what keeps a batched job under the kernel's
    * limit: say so when the count of grate_emit_state_relocs() is too low */
   if (stream->batching &&
       grate_stream_open_relocs(stream) - relocs_before > reloc_bound)
      grate_loge("draw used %u relocations, reserved %u\n",
                 grate_stream_open_relocs(stream) - relocs_before,
                 reloc_bound);

   /* A buffer from elsewhere can be handed on without any call that reaches
    * the driver (Chromium commits its dma-bufs with no flush in between), and
    * an unsubmitted draw has no fence for the reader to wait on. */
   if (draws_to_imported_bo(context))
      err = grate_stream_flush(stream, false);
   else
      err = grate_stream_commit(stream);
   if (err < 0)
      grate_loge("submit after draw failed: %d\n", err);

   if (upload_indices)
      pipe_resource_reference(&index_buffer, NULL);
   grate_release_shadow_uploads(context);
}

void
grate_context_draw_init(struct pipe_context *pcontext)
{
   pcontext->draw_vbo = grate_draw_vbo;
}
