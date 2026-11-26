/**
 * @file cla_dense_layer_shared.h
 * @brief Data and tasks shared between the C28x CPU and the CLA.
 *
 * @copyright
 * Copyright (C) 2013-2024 Texas Instruments Incorporated - http://www.ti.com/
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 *   Redistributions of source code must retain the above copyright
 *   notice, this list of conditions and the following disclaimer.
 *
 *   Redistributions in binary form must reproduce the above copyright
 *   notice, this list of conditions and the following disclaimer in the
 *   documentation and/or other materials provided with the
 *   distribution.
 *
 *   Neither the name of Texas Instruments Incorporated nor the names of
 *   its contributors may be used to endorse or promote products derived
 *   from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#ifndef _CLA_SQRT_SHARED_H_
#define _CLA_SQRT_SHARED_H_

#include "F2837xD_Cla_defines.h"
#include <stdint.h>
#include "definitions.h"

#ifdef __cplusplus
extern "C" {
#endif

extern uint16_t cla_count_param;                  /**< Task input count. */
extern uint16_t cla_offset_param;                 /**< Task input offset. */
extern float fResult[NUM_CLASSES];                /**< Output logits. */
extern const int16_t weight [DENSE_LAYER_WEIGHTS]; /**< Dense weights (CLA copy). */
extern const int16_t fc_bias [NUM_CLASSES];       /**< Dense bias. */
extern float weight_1 [200];
extern float weight_2 [200];

extern int16_t input_image[];        /**< Network input (MFCC features). */
extern const int16_t conv1_weights[];
extern const int16_t conv1_bias[];
extern const int16_t conv2_weights[];
extern const int16_t conv2_bias[];
extern int16_t workspace[];          /**< Pool1/pool2 scratch buffer. */

/** @brief CLA task 1: the CLA stages, or only conv1+pool1 when split. */
__interrupt void Cla1Task1();
#include "cla_pipeline_config.h"

/* One split point: the stages before it run on the C28x, the ones after it
   on the CLA. The four placements are none, S3, S2-S3 and S1-S3 on the CLA;
   a stage on the C28x after one on the CLA is not supported. */
#if (CLA_STAGE_CONV1_POOL1 && !CLA_STAGE_CONV2_POOL2) || \
    (CLA_STAGE_CONV2_POOL2 && !CLA_STAGE_DENSE)
#error "cla_pipeline_config.h: the CLA stages must be the last ones (none, S3, S2-S3 or S1-S3)"
#endif

/** S3 runs in a task of its own only when it is the one stage on the CLA. */
#define CLA_TASK3_USED  (!CLA_SINGLE_TASK && CLA_STAGE_DENSE && !CLA_STAGE_CONV2_POOL2)

#if !CLA_SINGLE_TASK && CLA_STAGE_CONV2_POOL2
/** @brief CLA task 2: S2, and S3 when it is on the CLA too. */
__interrupt void Cla1Task2();
#endif
#if CLA_TASK3_USED
/** @brief CLA task 3: S3 alone. */
__interrupt void Cla1Task3();
#endif

/**
 * Split placement with two pool1 buffers (S1 on the C28x, S2 and S3 in one
 * CLA task, Cla1Task2). The C28x writes window n+1's S1 output into one
 * buffer while the CLA reads window n's from the other, so S1 overlaps S2-S3
 * and the CLA result is read on the next call, as in the single-task mode.
 * 0: the C28x waits for the CLA after each window (sequential).
 */
#ifndef SPLIT_DOUBLE_BUFFER
#define SPLIT_DOUBLE_BUFFER 1
#endif
#define SPLIT_DB_ACTIVE  (SPLIT_DOUBLE_BUFFER && !CLA_SINGLE_TASK && \
                          !CLA_STAGE_CONV1_POOL1 && CLA_STAGE_CONV2_POOL2 && \
                          CLA_STAGE_DENSE)
#if SPLIT_DB_ACTIVE
extern int16_t pool1_b[];             /**< Second pool1 buffer. */
extern volatile uint16_t pool1_sel;   /**< Buffer the CLA reads: 0 workspace, 1 pool1_b. */
#endif

#ifdef __cplusplus
}
#endif

#endif
