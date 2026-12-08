open Qpl_surface
module Src = Source

(* the family's result C needs ground evidence; a sum has only P evidence *)
let bad =
  Src.Family.run (Src.Family.port Src.Ground.q Src.q Src.q)
    ~result:(Src.P.plus Src.P.q Src.P.q)
