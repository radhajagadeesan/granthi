(* A handle binder names one interface; patterns are not interfaces. *)

open Qpl_surface.Source

let%source bad (u : (q, (q, q) tensor) lolli) (a : q) =
  let%handle (f, g) = u in
  f a

let _ = bad
