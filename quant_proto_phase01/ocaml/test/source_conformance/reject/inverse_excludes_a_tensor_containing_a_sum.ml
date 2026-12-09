open Qpl_surface
module Src = Source
let gq = Src.Ground_sum.of_ground Src.Ground.q
let gs = Src.Ground_sum.plus gq gq
let _ = Src.Op.undist_right
  (Src.Ground_sum.of_ground (Src.Ground.tensor Src.Ground.q gs)) gq gq
