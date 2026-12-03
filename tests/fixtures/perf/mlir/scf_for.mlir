// A top-level scf.for running an elementwise add 4 times, and row sums of 4x64 written as loops in an all-parallel
// body (model2MLIR's CPU order): 4 chunks of 16 summed in an inner loop whose bounds are (i, i + 16), then combined.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<8xf32>, tensor<8xf32>, tensor<4x64xf32>) -> (tensor<8xf32>, tensor<4xf32>)}> ({
  ^bb0(%x: tensor<8xf32>, %w: tensor<8xf32>, %r: tensor<4x64xf32>):
    %c0 = "arith.constant"() <{value = 0 : index}> : () -> index
    %c1 = "arith.constant"() <{value = 1 : index}> : () -> index
    %c4 = "arith.constant"() <{value = 4 : index}> : () -> index
    %acc = "scf.for"(%c0, %c4, %c1, %x) ({
    ^bb0(%i: index, %t: tensor<8xf32>):
      %e = "tensor.empty"() : () -> tensor<8xf32>
      %y = "linalg.generic"(%t, %w, %e) <{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
      ^bb0(%a: f32, %b: f32, %o: f32):
        %s = "arith.addf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
        "linalg.yield"(%s) : (f32) -> ()
      }) : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
      "scf.yield"(%y) : (tensor<8xf32>) -> ()
    }) : (index, index, index, tensor<8xf32>) -> tensor<8xf32>
    %e2 = "tensor.empty"() : () -> tensor<4xf32>
    %sums = "linalg.generic"(%e2) <{indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
    ^bb0(%o: f32):
      %row = "linalg.index"() <{dim = 0 : i64}> : () -> index
      %zero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %k0 = "arith.constant"() <{value = 0 : index}> : () -> index
      %k1 = "arith.constant"() <{value = 1 : index}> : () -> index
      %k16 = "arith.constant"() <{value = 16 : index}> : () -> index
      %k64 = "arith.constant"() <{value = 64 : index}> : () -> index
      %p = "scf.for"(%k0, %k64, %k16, %zero) ({
      ^bb0(%i: index, %a: f32):
        %hi = "arith.addi"(%i, %k16) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
        %q = "scf.for"(%i, %hi, %k1, %zero) ({
        ^bb0(%j: index, %b: f32):
          %v = "tensor.extract"(%r, %row, %j) : (tensor<4x64xf32>, index, index) -> f32
          %n = "arith.addf"(%b, %v) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
          "scf.yield"(%n) : (f32) -> ()
        }) : (index, index, index, f32) -> f32
        %m = "arith.addf"(%a, %q) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
        "scf.yield"(%m) : (f32) -> ()
      }) : (index, index, index, f32) -> f32
      "linalg.yield"(%p) : (f32) -> ()
    }) : (tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%acc, %sums) : (tensor<8xf32>, tensor<4xf32>) -> ()
  }) : () -> ()
}) : () -> ()
