open Qpl_surface
module Src = Source
let gq = Src.Ground_sum.of_ground Src.Ground.q
let _ = Src.Op.undist_left (Src.P.plus Src.P.q Src.P.q) gq gq
