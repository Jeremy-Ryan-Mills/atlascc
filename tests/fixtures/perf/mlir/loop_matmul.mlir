// A 2x8 @ 8x6 matmul written as loops in an all-parallel body, like model2MLIR's bit-exact CPU matmul: two math.fma
// per iteration on tensor.extract operands, with flush-to-zero of the accumulator through its bits.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2x8xf32>, tensor<8x6xf32>) -> tensor<2x6xf32>}> ({
  ^bb0(%A: tensor<2x8xf32>, %B: tensor<8x6xf32>):
    %e = "tensor.empty"() : () -> tensor<2x6xf32>
    %y = "linalg.generic"(%e) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
    ^bb0(%o: f32):
      %i = "linalg.index"() <{dim = 0 : i64}> : () -> index
      %j = "linalg.index"() <{dim = 1 : i64}> : () -> index
      %zero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
      %expmask = "arith.constant"() <{value = 2139095040 : i32}> : () -> i32
      %signmask = "arith.constant"() <{value = -2147483648 : i32}> : () -> i32
      %z32 = "arith.constant"() <{value = 0 : i32}> : () -> i32
      %c0 = "arith.constant"() <{value = 0 : index}> : () -> index
      %c1 = "arith.constant"() <{value = 1 : index}> : () -> index
      %c2 = "arith.constant"() <{value = 2 : index}> : () -> index
      %c8 = "arith.constant"() <{value = 8 : index}> : () -> index
      %acc = "scf.for"(%c0, %c8, %c2, %zero) ({
      ^bb0(%k: index, %a: f32):
        %k1 = "arith.addi"(%k, %c1) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
        %x0 = "tensor.extract"(%A, %i, %k) : (tensor<2x8xf32>, index, index) -> f32
        %w0 = "tensor.extract"(%B, %k, %j) : (tensor<8x6xf32>, index, index) -> f32
        %f0 = "math.fma"(%x0, %w0, %a) <{fastmath = #arith.fastmath<none>}> : (f32, f32, f32) -> f32
        %bits = "arith.bitcast"(%f0) : (f32) -> i32
        %ex = "arith.andi"(%bits, %expmask) : (i32, i32) -> i32
        %isz = "arith.cmpi"(%ex, %z32) <{predicate = 0 : i64}> : (i32, i32) -> i1
        %sg = "arith.andi"(%bits, %signmask) : (i32, i32) -> i32
        %sel = "arith.select"(%isz, %sg, %bits) : (i1, i32, i32) -> i32
        %ftz = "arith.bitcast"(%sel) : (i32) -> f32
        %x1 = "tensor.extract"(%A, %i, %k1) : (tensor<2x8xf32>, index, index) -> f32
        %w1 = "tensor.extract"(%B, %k1, %j) : (tensor<8x6xf32>, index, index) -> f32
        %f1 = "math.fma"(%x1, %w1, %ftz) <{fastmath = #arith.fastmath<none>}> : (f32, f32, f32) -> f32
        "scf.yield"(%f1) : (f32) -> ()
      }) : (index, index, index, f32) -> f32
      "linalg.yield"(%acc) : (f32) -> ()
    }) : (tensor<2x6xf32>) -> tensor<2x6xf32>
    "func.return"(%y) : (tensor<2x6xf32>) -> ()
  }) : () -> ()
}) : () -> ()
