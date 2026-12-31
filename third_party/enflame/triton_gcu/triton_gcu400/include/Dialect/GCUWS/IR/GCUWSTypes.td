/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef GCUWS_TYPES
#define GCUWS_TYPES

include "GCUWSDialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"

class GCUWS_TypeDef<string name, string _mnemonic, list<Trait> traits = []>
    : TypeDef<GCUWS_Dialect, name, traits> {
  let mnemonic = _mnemonic;
}

def GCUWS_PipelineType : GCUWS_TypeDef<"Pipeline", "pipeline", []> {
  let summary = "Pipeline controller";
  let parameters = (ins
    "unsigned":$stage_count,
    "unsigned":$producer_count,
    "unsigned":$consumer_count,
    "AddressSpaceAttr":$address_space,
    "bool":$inner_barrier
  );
  let builders = [
    TypeBuilder<(ins
      "unsigned":$stage_count,
      "unsigned":$producer_count,
      "unsigned":$consumer_count,
      "AddressSpaceAttr":$address_space
    ), [{
      return $_get($_ctxt, stage_count, producer_count, consumer_count,
                   address_space, /*inner_barrier=*/true);
    }]>
  ];
  let assemblyFormat = [{
    `<` $stage_count `,` $producer_count `,` $consumer_count  `,` $address_space `,` $inner_barrier `>`
  }];
}

#endif // GCUWS_TYPES
