// linalg.batch_matmul (3 x 40x100 @ 3 x 100x70); not an xDSL-registered op, so it parses unregistered.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<3x40x100xbf16>, tensor<3x100x70xbf16>) -> tensor<3x40x70xf32>}> ({
  ^bb0(%a: tensor<3x40x100xbf16>, %b: tensor<3x100x70xbf16>):
    %zero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
    %init = "tensor.splat"(%zero) : (f32) -> tensor<3x40x70xf32>
    %c = "linalg.batch_matmul"(%a, %b, %init) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%x: bf16, %y: bf16, %acc: f32):
      %xf = "arith.extf"(%x) : (bf16) -> f32
      %yf = "arith.extf"(%y) : (bf16) -> f32
      %p = "arith.mulf"(%xf, %yf) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%acc, %p) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) : (tensor<3x40x100xbf16>, tensor<3x100x70xbf16>, tensor<3x40x70xf32>) -> tensor<3x40x70xf32>
    "func.return"(%c) : (tensor<3x40x70xf32>) -> ()
  }) : () -> ()
}) : () -> ()
