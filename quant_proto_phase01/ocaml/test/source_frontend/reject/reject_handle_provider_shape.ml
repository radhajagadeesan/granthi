(* A provider has type A ⊸ (B ⊗ K); an endomorphism has no extra to export. *)

open Qpl_surface.Source

let%source bad (u : (q, q) lolli) (a : q) =
  let%handle f = u in
  f a

let _ = bad
