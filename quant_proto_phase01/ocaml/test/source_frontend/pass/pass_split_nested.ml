(* Canary: nested split patterns project a nested tensor through nested
   sealed eliminations; the body may reorder the leaves. *)

open Qpl_surface.Source

let%source regroup (p : (q, ((q, q) tensor, q) tensor) tensor) =
  let (a, ((b, c), d)) = split p in
  ((d, c), (b, a))

let _ = regroup
