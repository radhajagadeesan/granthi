(* The leaves of a nested split pattern are distinct linear variables. *)

open Qpl_surface.Source

let%source bad (p : (q, (q, q) tensor) tensor) =
  let (a, (a, b)) = split p in
  (a, b)

let _ = bad
