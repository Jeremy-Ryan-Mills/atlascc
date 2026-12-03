// A conv_2d_nchw_fchw (2x3x9x9, 16 filters 3x3) and a depthwise_conv_2d_nhwc_hwc (1x9x9x8, 3x3 per channel).
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2x3x9x9xf32>, tensor<16x3x3x3xf32>, tensor<1x9x9x8xf32>, tensor<3x3x8xf32>) -> (tensor<2x16x7x7xf32>, tensor<1x7x7x8xf32>)}> ({
  ^bb0(%x: tensor<2x3x9x9xf32>, %w: tensor<16x3x3x3xf32>, %d: tensor<1x9x9x8xf32>, %dw: tensor<3x3x8xf32>):
    %zero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32
    %i1 = "tensor.splat"(%zero) : (f32) -> tensor<2x16x7x7xf32>
    %y = "linalg.conv_2d_nchw_fchw"(%x, %w, %i1) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: f32, %b: f32, %acc: f32):
      %p = "arith.mulf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%acc, %p) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} : (tensor<2x3x9x9xf32>, tensor<16x3x3x3xf32>, tensor<2x16x7x7xf32>) -> tensor<2x16x7x7xf32>
    %i2 = "tensor.splat"(%zero) : (f32) -> tensor<1x7x7x8xf32>
    %z = "linalg.depthwise_conv_2d_nhwc_hwc"(%d, %dw, %i2) <{operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%a: f32, %b: f32, %acc: f32):
      %p = "arith.mulf"(%a, %b) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %s = "arith.addf"(%acc, %p) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      "linalg.yield"(%s) : (f32) -> ()
    }) {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} : (tensor<1x9x9x8xf32>, tensor<3x3x8xf32>, tensor<1x7x7x8xf32>) -> tensor<1x7x7x8xf32>
    "func.return"(%y, %z) : (tensor<2x16x7x7xf32>, tensor<1x7x7x8xf32>) -> ()
  }) : () -> ()
}) : () -> ()
