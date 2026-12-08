(* let%handle is not recursive: a provider cannot name its own interface. *)

open Qpl_surface.Source

let%source bad (u : (q, (q, q) tensor) lolli) (a : q) =
  let%handle rec f = u in
  f a

let _ = bad
