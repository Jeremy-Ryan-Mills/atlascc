// A named linalg.matmul (40x100 @ 100x70) and a linalg.generic contraction with a transposed B (40x100 @ (70x100)^T).
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<40x100xf32>, tensor<100x70xf32>, tensor<70x100xf32>) -> (tensor<40x70xf32>, tensor<40x70xf32>)}> ({
  ^bb0(%x: tensor<40x100xf32>, %w: tensor<100x70xf32>, %wt: tensor<70x100xf32>):
    %zero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
    %empty = "tensor.empty"() : () -> tensor<40x70xf32>
    %init = "linalg.fill"(%zero, %empty) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%in: f32, %out: f32):
      "linalg.yield"(%in) : (f32) -> ()
    }) : (f32, tensor<40x70xf32>) -> tensor<40x70xf32>
    %y = "linalg.matmul"(%x, %w, %init) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: f32, %b: f32, %acc: f32):
      %p = "arith.mulf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%acc, %p) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) : (tensor<40x100xf32>, tensor<100x70xf32>, tensor<40x70xf32>) -> tensor<40x70xf32>
    %z = "linalg.generic"(%x, %wt, %init) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: f32, %b: f32, %acc: f32):
      %p = "arith.mulf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%p, %acc) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) : (tensor<40x100xf32>, tensor<70x100xf32>, tensor<40x70xf32>) -> tensor<40x70xf32>
    "func.return"(%y, %z) : (tensor<40x70xf32>, tensor<40x70xf32>) -> ()
  }) : () -> ()
}) : () -> ()
