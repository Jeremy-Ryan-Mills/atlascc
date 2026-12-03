// softmax over the last dim of 4x16, decomposed as model2MLIR does: max, subtract, exp, sum, divide.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<4x16xf32>) -> tensor<4x16xf32>}> ({
  ^bb0(%x: tensor<4x16xf32>):
    %ninf = "arith.constant"() <{value = -3.40282347E+38 : f32}> : () -> f32
    %zero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
    %mi = "tensor.splat"(%ninf) : (f32) -> tensor<4xf32>
    %max = "linalg.reduce"(%x, %mi) <{dimensions = array<i64: 1>}> ({
    ^bb0(%in: f32, %acc: f32):
      %m = "arith.maximumf"(%in, %acc) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%m) : (f32) -> ()
    }) : (tensor<4x16xf32>, tensor<4xf32>) -> tensor<4xf32>
    %e1 = "tensor.empty"() : () -> tensor<4x16xf32>
    %sub = "linalg.generic"(%x, %max, %e1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: f32, %b: f32, %o: f32):
      %d = "arith.subf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%d) : (f32) -> ()
    }) : (tensor<4x16xf32>, tensor<4xf32>, tensor<4x16xf32>) -> tensor<4x16xf32>
    %e2 = "tensor.empty"() : () -> tensor<4x16xf32>
    %exp = "linalg.generic"(%sub, %e2) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%a: f32, %o: f32):
      %v = "math.exp"(%a) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%v) : (f32) -> ()
    }) : (tensor<4x16xf32>, tensor<4x16xf32>) -> tensor<4x16xf32>
    %zi = "tensor.splat"(%zero) : (f32) -> tensor<4xf32>
    %sum = "linalg.reduce"(%exp, %zi) <{dimensions = array<i64: 1>}> ({
    ^bb0(%in: f32, %acc: f32):
      %s = "arith.addf"(%in, %acc) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) : (tensor<4x16xf32>, tensor<4xf32>) -> tensor<4xf32>
    %e3 = "tensor.empty"() : () -> tensor<4x16xf32>
    %div = "linalg.generic"(%exp, %sum, %e3) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: f32, %b: f32, %o: f32):
      %q = "arith.divf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%q) : (f32) -> ()
    }) : (tensor<4x16xf32>, tensor<4xf32>, tensor<4x16xf32>) -> tensor<4x16xf32>
    "func.return"(%div) : (tensor<4x16xf32>) -> ()
  }) : () -> ()
}) : () -> ()
