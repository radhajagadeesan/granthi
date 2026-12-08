(* Every leaf of a nested split pattern is consumed. *)

open Qpl_surface.Source

let%source bad (p : (q, (q, q) tensor) tensor) =
  let (a, (b, c)) = split p in
  (a, b)

let _ = bad
