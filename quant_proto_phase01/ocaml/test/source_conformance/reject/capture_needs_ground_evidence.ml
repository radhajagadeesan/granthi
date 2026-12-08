open Qpl_surface
module Src = Source

(* a P witness at the capture's P site is insufficient evidence *)
let bad = Src.capture Src.P.q Src.q Src.Ground.q
