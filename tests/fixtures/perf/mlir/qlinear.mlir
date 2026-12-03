// Atlas source ops as model2MLIR emits them: a quantized linear in layer 0 and quantized attention in layer 1.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<1x8x64xbf16>, tensor<32x64xi8>, tensor<i32>, tensor<1x2x8x16xbf16>, tensor<1x2x12x16xi8>, tensor<1x2x1x1xi32>, tensor<1x2x16x12xi8>, tensor<1x2x1x1xi32>) -> (tensor<1x8x32xbf16>, tensor<1x2x8x16xf32>), arg_attrs = [{prov.arg_kind = "input", prov.arg_name = "x"}, {prov.arg_kind = "buffer", prov.arg_name = "w_codes"}, {prov.arg_kind = "buffer", prov.arg_name = "w_exp"}, {prov.arg_kind = "input", prov.arg_name = "q"}, {prov.arg_kind = "input", prov.arg_name = "k_codes"}, {prov.arg_kind = "input", prov.arg_name = "k_exp"}, {prov.arg_kind = "input", prov.arg_name = "vt_codes"}, {prov.arg_kind = "input", prov.arg_name = "v_exp"}]}> ({
  ^bb0(%x: tensor<1x8x64xbf16>, %w: tensor<32x64xi8>, %we: tensor<i32>, %q: tensor<1x2x8x16xbf16>, %kc: tensor<1x2x12x16xi8>, %ke: tensor<1x2x1x1xi32>, %vt: tensor<1x2x16x12xi8>, %ve: tensor<1x2x1x1xi32>):
    %xc, %xe = "atlas.quantize_act"(%x) {m2m.literal.mode = "\22dynamic\22", prov.aten = "atlas.quantize_act.default", prov.fqn = "model.layers.0.proj"} : (tensor<1x8x64xbf16>) -> (tensor<1x8x64xi8>, tensor<i32>)
    %y = "atlas.qlinear"(%xc, %xe, %w, %we) {m2m.literal.bias = "null", prov.aten = "atlas.qlinear.default", prov.fqn = "model.layers.0.proj"} : (tensor<1x8x64xi8>, tensor<i32>, tensor<32x64xi8>, tensor<i32>) -> tensor<1x8x32xbf16>
    %qc, %qe = "atlas.quantize_act"(%q) {m2m.literal.mode = "\22static\22", prov.fqn = "model.layers.1.attn"} : (tensor<1x2x8x16xbf16>) -> (tensor<1x2x8x16xi8>, tensor<1x2x1x1xi32>)
    %s = "atlas.qk_matmul"(%qc, %qe, %kc, %ke) {prov.fqn = "model.layers.1.attn"} : (tensor<1x2x8x16xi8>, tensor<1x2x1x1xi32>, tensor<1x2x12x16xi8>, tensor<1x2x1x1xi32>) -> tensor<1x2x8x12xf32>
    %pc, %pe = "atlas.quantize_act"(%s) {m2m.literal.mode = "\22dynamic\22", prov.fqn = "model.layers.1.attn"} : (tensor<1x2x8x12xf32>) -> (tensor<1x2x8x12xi8>, tensor<1x2x1x1xi32>)
    %o = "atlas.pv_matmul"(%pc, %pe, %vt, %ve) {m2m.literal.pop_shift = "2", prov.fqn = "model.layers.1.attn"} : (tensor<1x2x8x12xi8>, tensor<1x2x1x1xi32>, tensor<1x2x16x12xi8>, tensor<1x2x1x1xi32>) -> tensor<1x2x8x16xf32>
    "func.return"(%y, %o) : (tensor<1x8x32xbf16>, tensor<1x2x8x16xf32>) -> ()
  }) : () -> ()
}) : () -> ()
