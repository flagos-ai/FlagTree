/*
 * Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
 * All Rights Reserved.
 *
 *    Licensed under the Apache License, Version 2.0 (the "License"); you may
 *    not use this file except in compliance with the License. You may obtain
 *    a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *    License for the specific language governing permissions and limitations
 *    under the License.
 */

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "Dialect/TritonILUVATARGPU/Utility/PipelinerUtility.h"

namespace mlir::triton::gpu::iluvatar {

namespace {

DotOperandEncodingAttr findTcuDotOperandEncoding(Value val) {
  SmallVector<Value> checklist{val};
  DenseSet<Operation *> map;
  while (!checklist.empty()) {
    Value cur = checklist.pop_back_val();
    for (Operation *user : cur.getUsers()) {
      if (!map.insert(user).second)
        continue;
      if (user->getNumResults() != 1)
        continue;
      if (auto ret = dyn_cast<RankedTensorType>(user->getResult(0).getType()))
        if (auto dot = dyn_cast<DotOperandEncodingAttr>(ret.getEncoding()))
          return dot;
      if (isa<ConvertLayoutOp, LocalAllocOp, LocalLoadOp, MemDescIndexOp,
              MemDescReshapeOp, triton::TransOp, MemDescTransOp>(user))
        checklist.push_back(user->getResult(0));
    }
  }
  return {};
}

} // namespace

bool isCorexSmeLoad(Operation *op) {
  auto loadOp = dyn_cast<triton::LoadOp>(op);
  if (!loadOp)
    return false;
  auto type = dyn_cast<RankedTensorType>(loadOp.getType());
  if (!type)
    return false;
  auto encoding = dyn_cast<BlockedEncodingAttr>(type.getEncoding());
  return encoding && encoding.getIsSme();
}

SharedEncodingTrait getCorexTcuSharedEncoding(Operation *loadOp) {
  auto ty = dyn_cast<RankedTensorType>(loadOp->getResultTypes()[0]);
  if (!ty)
    return {};
  auto dotEnc = findTcuDotOperandEncoding(loadOp->getResult(0));
  if (!dotEnc)
    return {};
  return SwizzledSharedEncodingAttr::get(
      ty.getContext(), dotEnc, ty.getShape(), getOrder(ty),
      getCTALayout(ty.getEncoding()), ty.getElementTypeBitWidth());
}

} // namespace mlir::triton::gpu::iluvatar
