/*
 * Copyright © 2020 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "main/glthread_marshal.h"
#include "dispatch.h"

uint32_t
_mesa_unmarshal_GetIntegerv(struct gl_context *ctx,
                            const struct marshal_cmd_GetIntegerv *restrict cmd)
{
   UNREACHABLE("never executed");
   return 0;
}

void GLAPIENTRY
_mesa_marshal_GetIntegerv(GLenum pname, GLint *p)
{
   GET_CURRENT_CONTEXT(ctx);

   /* This will generate GL_INVALID_OPERATION, as it should. */
   if (ctx->GLThread.inside_begin_end)
      goto sync;

   /* TODO: Use get_hash_params.py to return values for items containing:
    * - CONST(
    * - CONTEXT_[A-Z]*(Const
    */

   switch (pname) {
   case GL_ACTIVE_TEXTURE:
      *p = GL_TEXTURE0 + ctx->GLThread.ActiveTexture;
      return;
   case GL_ARRAY_BUFFER_BINDING:
      *p = ctx->GLThread.CurrentArrayBufferName;
      return;
   case GL_ATTRIB_STACK_DEPTH:
      *p = ctx->GLThread.AttribStackDepth;
      return;
   case GL_CLIENT_ACTIVE_TEXTURE:
      *p = GL_TEXTURE0 + ctx->GLThread.ClientActiveTexture;
      return;
   case GL_CLIENT_ATTRIB_STACK_DEPTH:
      *p = ctx->GLThread.ClientAttribStackTop;
      return;
   case GL_CURRENT_PROGRAM:
      *p = ctx->GLThread.CurrentProgram;
      return;
   case GL_DRAW_INDIRECT_BUFFER_BINDING:
      *p = ctx->GLThread.CurrentDrawIndirectBufferName;
      return;
   case GL_DRAW_FRAMEBUFFER_BINDING:
      *p = ctx->GLThread.CurrentDrawFramebuffer;
      return;
   case GL_READ_FRAMEBUFFER_BINDING:
      *p = ctx->GLThread.CurrentReadFramebuffer;
      return;
   case GL_PIXEL_PACK_BUFFER_BINDING:
      *p = ctx->GLThread.CurrentPixelPackBufferName;
      return;
   case GL_PIXEL_UNPACK_BUFFER_BINDING:
      *p = ctx->GLThread.CurrentPixelUnpackBufferName;
      return;
   case GL_QUERY_BUFFER_BINDING:
      *p = ctx->GLThread.CurrentQueryBufferName;
      return;

   case GL_MATRIX_MODE:
      *p = ctx->GLThread.MatrixMode;
      return;
   case GL_CURRENT_MATRIX_STACK_DEPTH_ARB:
      *p = ctx->GLThread.MatrixStackDepth[ctx->GLThread.MatrixIndex] + 1;
      return;
   case GL_MODELVIEW_STACK_DEPTH:
      *p = ctx->GLThread.MatrixStackDepth[M_MODELVIEW] + 1;
      return;
   case GL_PROJECTION_STACK_DEPTH:
      *p = ctx->GLThread.MatrixStackDepth[M_PROJECTION] + 1;
      return;
   case GL_TEXTURE_STACK_DEPTH:
      *p = ctx->GLThread.MatrixStackDepth[M_TEXTURE0 + ctx->GLThread.ActiveTexture] + 1;
      return;

   case GL_VERTEX_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_POS)) != 0;
      return;
   case GL_NORMAL_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_NORMAL)) != 0;
      return;
   case GL_COLOR_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_COLOR0)) != 0;
      return;
   case GL_SECONDARY_COLOR_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_COLOR1)) != 0;
      return;
   case GL_FOG_COORD_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_FOG)) != 0;
      return;
   case GL_INDEX_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_COLOR_INDEX)) != 0;
      return;
   case GL_EDGE_FLAG_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_EDGEFLAG)) != 0;
      return;
   case GL_TEXTURE_COORD_ARRAY:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled &
            (1 << (VERT_ATTRIB_TEX0 + ctx->GLThread.ClientActiveTexture))) != 0;
      return;
   case GL_POINT_SIZE_ARRAY_OES:
      *p = (ctx->GLThread.CurrentVAO->UserEnabled & (1 << VERT_ATTRIB_POINT_SIZE)) != 0;
      return;
   }

sync:
   _mesa_glthread_finish_before(ctx, "GetIntegerv");
   CALL_GetIntegerv(ctx->Dispatch.Current, (pname, p));
}

uint32_t
_mesa_unmarshal_GetFloatv(struct gl_context *ctx,
                          const struct marshal_cmd_GetFloatv *restrict cmd)
{
   UNREACHABLE("never executed");
   return 0;
}

void GLAPIENTRY
_mesa_marshal_GetFloatv(GLenum pname, GLfloat *p)
{
   GET_CURRENT_CONTEXT(ctx);
   struct glthread_state *glthread = &ctx->GLThread;
   const int depth = glthread->MatrixStackDepth[M_MODELVIEW];
   const bool modelview = pname == GL_MODELVIEW_MATRIX && p &&
                          ctx->API == API_OPENGL_COMPAT &&
                          !glthread->ModelviewGivenUp &&
                          !glthread->AsyncGetDisabled &&
                          !glthread->inside_begin_end;

   if (modelview && glthread->ModelviewFollowed &&
       glthread->ModelviewKnown & BITFIELD_BIT(depth)) {
      memcpy(p, glthread->Modelview[depth].m, 16 * sizeof(GLfloat));
      return;
   }

   _mesa_glthread_finish_before(ctx, "GetFloatv");
   CALL_GetFloatv(ctx->Dispatch.Current, (pname, p));

   /* The next one is answered from here. */
   if (modelview) {
      if (!glthread->ModelviewFollowed) {
         glthread->ModelviewFollowed = true;
         glthread->ModelviewKnown = 0;
      }
      _math_matrix_loadf(&glthread->Modelview[depth], p);
      glthread->ModelviewKnown |= BITFIELD_BIT(depth);
   }
}

uint32_t
_mesa_unmarshal_GetError(struct gl_context *ctx,
                         const struct marshal_cmd_GetError *restrict cmd)
{
   UNREACHABLE("never executed");
   return 0;
}

/* Quake 2's engine asks at the end of every frame, and OpenSceneGraph (OpenMW)
 * after every one of a frame's render stages, only to print what they are
 * told, and waited here for all of it to be run: a fifth of the time of
 * OpenMW's drawing thread. A program that asks in every frame, and has been
 * told of no error for GLTHREAD_ERROR_FREE_FRAMES of them, is told what is
 * known by now: an error in what has not been run yet is what a later call
 * returns, and then it waits again. So does the first one after a call an
 * answer may be wanted about at once (_mesa_glthread_note_probed).
 */
GLenum GLAPIENTRY
_mesa_marshal_GetError(void)
{
   GET_CURRENT_CONTEXT(ctx);
   struct glthread_state *glthread = &ctx->GLThread;

   glthread->ErrorCalls++;
   if (!glthread->ErrorProbed && !glthread->AsyncGetDisabled &&
       !glthread->inside_begin_end &&
       glthread->ErrorFreeFrames >= GLTHREAD_ERROR_FREE_FRAMES &&
       p_atomic_read_relaxed(&ctx->ErrorValue) == GL_NO_ERROR)
      return GL_NO_ERROR;

   _mesa_glthread_finish_before(ctx, "GetError");
   const GLenum error = CALL_GetError(ctx->Dispatch.Current, ());

   glthread->ErrorProbed = false;
   if (error != GL_NO_ERROR)
      glthread->ErrorFreeFrames = 0;
   return error;
}

/* What matrix.c does to the context's matrix. */
static GLmatrix *
known_modelview(struct gl_context *ctx)
{
   const int depth = ctx->GLThread.MatrixStackDepth[M_MODELVIEW];

   return ctx->GLThread.ModelviewKnown & BITFIELD_BIT(depth) ?
          &ctx->GLThread.Modelview[depth] : NULL;
}

void
_mesa_glthread_modelview_do_load(struct gl_context *ctx, const GLfloat *m)
{
   const int depth = ctx->GLThread.MatrixStackDepth[M_MODELVIEW];

   if (m)
      _math_matrix_loadf(&ctx->GLThread.Modelview[depth], m);
   else
      _math_matrix_set_identity(&ctx->GLThread.Modelview[depth]);
   ctx->GLThread.ModelviewKnown |= BITFIELD_BIT(depth);
}

void
_mesa_glthread_modelview_do_multiply(struct gl_context *ctx, const GLfloat *m)
{
   GLmatrix *top = known_modelview(ctx);

   if (top && m)
      _math_matrix_mul_floats(top, m);
}

void
_mesa_glthread_modelview_do_rotate(struct gl_context *ctx, GLfloat angle,
                                   GLfloat x, GLfloat y, GLfloat z)
{
   GLmatrix *top = known_modelview(ctx);

   if (top && angle != 0.0F)
      _math_matrix_rotate(top, angle, x, y, z);
}

void
_mesa_glthread_modelview_do_scale(struct gl_context *ctx, GLfloat x,
                                  GLfloat y, GLfloat z)
{
   GLmatrix *top = known_modelview(ctx);

   if (top)
      _math_matrix_scale(top, x, y, z);
}

void
_mesa_glthread_modelview_do_translate(struct gl_context *ctx, GLfloat x,
                                      GLfloat y, GLfloat z)
{
   GLmatrix *top = known_modelview(ctx);

   if (top)
      _math_matrix_translate(top, x, y, z);
}

/* TODO: Implement glGetBooleanv etc. if needed */
