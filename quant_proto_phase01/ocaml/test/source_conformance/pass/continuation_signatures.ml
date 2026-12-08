open Qpl_surface
module Src = Source
module D = Src.Datatype

(** The sealed continuation interface: ground evidence, the capture, the
    family descriptor, and a declared datatype's own ground witness. *)

module Spec = struct
  type tail = D.n2
  let name = "Three"
  let labels = D.("A" @: "B" @: "C" @: VNil)
end

module Three = D.Make (Spec) ()

let ground_three : Three.t Src.Ground.t = Three.ground
let ground_pair : (Src.q, Three.t) Src.tensor Src.Ground.t =
  Src.Ground.tensor Src.Ground.q Three.ground
let as_p : (Src.q, Three.t) Src.tensor Src.P.t = Src.Ground.to_p ground_pair
let as_s : (Src.q, Three.t) Src.tensor Src.S.t = Src.Ground.to_s ground_pair

let d :
    (((Three.t, (Src.q, Src.q) Src.lolli) Src.lolli, Src.qbool) Src.lolli,
     (Three.t, ((Src.q, Src.q) Src.lolli, Src.qbool) Src.lolli) Src.tensor)
      Src.op =
  Src.capture Three.ground (Src.S.lolli Src.q Src.q) Src.Ground.qbool

let shape =
  Src.Family.both
    (Src.Family.port Src.Ground.q Src.q (Src.S.lolli Src.q Src.q))
    (Src.Family.port Three.ground Src.qbool Src.q)

let family = Src.Family.run shape ~result:Src.Ground.qbool

(* the run's domain pairs the provider tree with a client over the stripped
   interfaces; its codomain is C ⊗ Ktree in the descriptor's association *)
let _ :
    (_,
     (Src.qbool, ((Src.q, Src.q) Src.lolli, Src.q) Src.tensor) Src.tensor)
      Src.op =
  family
