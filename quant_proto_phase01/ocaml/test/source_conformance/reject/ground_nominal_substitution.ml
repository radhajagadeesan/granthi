open Qpl_surface
module Src = Source
module D = Src.Datatype

module Spec = struct
  type tail = D.n2
  let name = "SameSpelling"
  let labels = D.("A" @: "B" @: "C" @: VNil)
end

module First = D.Make (Spec) ()
module Second = D.Make (Spec) ()

(* same width, same labels, a different nominal identity *)
let bad : First.t Src.Ground.t = Second.ground
