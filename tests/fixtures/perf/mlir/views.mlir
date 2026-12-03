// Views: a transpose, a collapse_shape, a slice and a broadcast generic, read by two elementwise ops.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2x4x8xf32>, tensor<8xf32>) -> (tensor<2x8xf32>, tensor<2x8x4xf32>)}> ({
  ^bb0(%x: tensor<2x4x8xf32>, %b: tensor<8xf32>):
    %te = "tensor.empty"() : () -> tensor<2x8x4xf32>
    %t = "linalg.transpose"(%x, %te) <{permutation = array<i64: 0, 2, 1>}> ({
    ^bb0(%in: f32, %out: f32):
      "linalg.yield"(%in) : (f32) -> ()
    }) : (tensor<2x4x8xf32>, tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
    %c = "tensor.collapse_shape"(%x) <{reassociation = [[0, 1], [2]]}> : (tensor<2x4x8xf32>) -> tensor<8x8xf32>
    %s = "tensor.extract_slice"(%c) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 2, 8>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> : (tensor<8x8xf32>) -> tensor<2x8xf32>
    %be = "tensor.empty"() : () -> tensor<2x8xf32>
    %bb = "linalg.generic"(%b, %be) <{indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%in: f32, %out: f32):
      "linalg.yield"(%in) : (f32) -> ()
    }) : (tensor<8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %ye = "tensor.empty"() : () -> tensor<2x8xf32>
    %y = "linalg.generic"(%s, %bb, %ye) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%p: f32, %q: f32, %o: f32):
      %v = "arith.addf"(%p, %q) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%v) : (f32) -> ()
    }) : (tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %ze = "tensor.empty"() : () -> tensor<2x8x4xf32>
    %z = "linalg.generic"(%t, %ze) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%p: f32, %o: f32):
      %v = "math.exp"(%p) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      "linalg.yield"(%v) : (f32) -> ()
    }) : (tensor<2x8x4xf32>, tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
    "func.return"(%y, %z) : (tensor<2x8xf32>, tensor<2x8x4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
