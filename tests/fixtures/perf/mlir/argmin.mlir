// min with index over the last dim of 2x50 (aten.min.dim): compare + select into a value and an index accumulator.
"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2x50xi64>) -> (tensor<2xi64>, tensor<2xi64>)}> ({
  ^bb0(%x: tensor<2x50xi64>):
    %big = "arith.constant"() <{value = 9223372036854775807 : i64}> : () -> i64
    %vi = "tensor.splat"(%big) : (i64) -> tensor<2xi64>
    %ii = "tensor.splat"(%big) : (i64) -> tensor<2xi64>
    %v, %k = "linalg.generic"(%x, %vi, %ii) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 1, 2>}> ({
    ^bb0(%a: i64, %m: i64, %n: i64):
      %li = "linalg.index"() <{dim = 1 : i64}> : () -> index
      %lc = "arith.index_cast"(%li) : (index) -> i64
      %lt = "arith.cmpi"(%a, %m) <{predicate = 2 : i64}> : (i64, i64) -> i1
      %eq = "arith.cmpi"(%a, %m) <{predicate = 0 : i64}> : (i64, i64) -> i1
      %first = "arith.cmpi"(%lc, %n) <{predicate = 6 : i64}> : (i64, i64) -> i1
      %tie = "arith.andi"(%eq, %first) : (i1, i1) -> i1
      %take = "arith.ori"(%lt, %tie) : (i1, i1) -> i1
      %nv = "arith.select"(%take, %a, %m) : (i1, i64, i64) -> i64
      %nk = "arith.select"(%take, %lc, %n) : (i1, i64, i64) -> i64
      "linalg.yield"(%nv, %nk) : (i64, i64) -> ()
    }) : (tensor<2x50xi64>, tensor<2xi64>, tensor<2xi64>) -> (tensor<2xi64>, tensor<2xi64>)
    "func.return"(%v, %k) : (tensor<2xi64>, tensor<2xi64>) -> ()
  }) : () -> ()
}) : () -> ()
