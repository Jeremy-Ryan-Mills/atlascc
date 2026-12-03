// exp(-(x * b + b)) on 4x8 with a broadcast f32 bias: per element 2 binary, 1 unary, 1 transcendental.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<4x8xbf16>, tensor<8xf32>) -> tensor<4x8xbf16>}> ({
  ^bb0(%x: tensor<4x8xbf16>, %b: tensor<8xf32>):
    %e = "tensor.empty"() : () -> tensor<4x8xbf16>
    %y = "linalg.generic"(%x, %b, %e) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: bf16, %c: f32, %o: bf16):
      %af = "arith.extf"(%a) : (bf16) -> f32
      %m = "arith.mulf"(%af, %c) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%m, %c) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %n = "arith.negf"(%s) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      %ex = "math.exp"(%n) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      %t = "arith.truncf"(%ex) : (f32) -> bf16
      "linalg.yield"(%t) : (bf16) -> ()
    }) : (tensor<4x8xbf16>, tensor<8xf32>, tensor<4x8xbf16>) -> tensor<4x8xbf16>
    "func.return"(%y) : (tensor<4x8xbf16>) -> ()
  }) : () -> ()
}) : () -> ()
